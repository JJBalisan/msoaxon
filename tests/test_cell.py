"""msoaxon.Cell: a cell from its sections, as a Multi goes (#622).

Each result is compared with the same compartments written by hand for
_general.General, or with a number worked out here. A protocol that is
given no criterion takes a Cell's own, 23.5 mV; a Multi and a Two keep
10 mV.
"""

import contextlib
import copy
import dataclasses
import inspect
import math
import pickle
import re
import types
import warnings

import general_cells as cells
import numpy as np
import pytest
import test_spike_base as base

import msoaxon
from msoaxon import (
    _bisect,
    _cell,
    _common,
    _dispatch,
    _general_cell,
    _parts,
    chains,
    channels,
    coincidence,
    initiation,
    models,
    populations,
    resonance,
    somatic,
    synaptic,
    trains,
)

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")

F = cells.FILES
SOMA = {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}
AXON = {"role": "axon", "L": 30.0, "diam": 1.0, "nseg": 3, "parent": 1}
DEND = {"role": "dendrite", "L": 50.0, "diam": 2.0, "nseg": 5, "parent": 1}
GIVEN = {
    "sections": [SOMA, AXON],
    "Ra": 150.0,
    "cm": 1.0,
    "g_pas": 5e-5,
    "e_pas": -68.0,
    "channels": [
        {"channel": F["na"], "gbar": 0.4, "role": "axon"},
        {"channel": F["na"], "gbar": 0.02, "role": "soma"},
        {"channel": F["klt"], "gbar": 0.015},
    ],
    "ena": 69.0,
    "ek": -90.0,
    "v0": -68.0,
    "node": 4,
}
STEP = ("step", 5.0, 10.0, 300.0, 20.0)


def small(**changes):
    return msoaxon.Cell(**{**GIVEN, **changes})


@pytest.fixture(autouse=True)
def _built_anew():
    _cell.built.cache_clear()
    yield
    _cell.built.cache_clear()


def half_ohm(length, diam):
    """The axial resistance of half a cylinder [Ohm], Ra 150 Ohm cm."""
    return 150.0 * (length * 1e-4 / 2) / (math.pi * (diam * 1e-4) ** 2 / 4)


def by_hand(**changes):
    """GIVEN's compartments as _general.General takes them."""
    soma, axon = half_ohm(20.0, 20.0), half_ohm(10.0, 1.0)
    data = {
        "cap": [0.01] * 4,  # 1 uF/cm^2
        "sa": [math.pi * 400.0] + [math.pi * 10.0] * 3,
        "g_lk": [5e-4] * 4,  # 5e-5 S/cm^2
        "vlk": [-68.0] * 4,
        "parent": [0, 1, 2],
        "child": [1, 2, 3],
        "g_ax": [1 / (soma + axon), 1 / (2 * axon), 1 / (2 * axon)],
        "channels": [
            {"channel": "na", "density": {1: 4.0, 2: 4.0, 3: 4.0}},
            {"channel": "na", "density": {0: 0.2}},
            {"channel": "klt", "density": dict.fromkeys(range(4), 0.15)},
        ],
        "e_na_mv": 69.0,
        "e_k_mv": -90.0,
        "rest_mv": -68.0,
    }
    return _general_cell.Cell({**data, **changes}, F, 4)


def test_the_class_is_the_package_s_and_a_cell_of_models():
    assert "Cell" in msoaxon.__all__
    assert msoaxon.Cell.__module__ == "msoaxon"
    cell = small()
    assert isinstance(cell, models.Cell)
    for old in (msoaxon.Multi(), msoaxon.Two()):
        assert isinstance(old, models.Cell)


def test_a_cell_runs_as_the_compartments_it_describes():
    t, x = msoaxon.run(small(), *STEP)
    want = msoaxon.run(by_hand(), *STEP)
    assert np.array_equal(t, want[0])
    assert np.allclose(x, want[1], rtol=1e-9, atol=1e-9)
    assert (x[:, 3] - x[0, 3]).max() > 80.0  # it fires


def test_its_numbers_are_in_the_units_it_names():
    data, files = _cell.built(small(celsius=25.0))
    want = by_hand().data
    for key in ("cap", "sa", "g_lk", "vlk", "g_ax"):
        assert np.allclose(data[key], want[key], rtol=1e-12), key
    assert data["parent"].tolist() == [0, 1, 2]
    assert data["child"].tolist() == [1, 2, 3]
    for mine, theirs in zip(data["channels"], want["channels"], strict=True):
        assert mine["channel"] == theirs["channel"]
        assert mine["density"] == pytest.approx(theirs["density"])
    assert (data["e_na_mv"], data["e_k_mv"]) == (69.0, -90.0)
    assert (data["rest_mv"], data["temperature_c"]) == (-68.0, 25.0)
    assert files == {"na": F["na"], "klt": F["klt"]}


def test_a_colder_cell_is_slower_as_the_same_compartments_are():
    t, x = msoaxon.run(small(celsius=25.0), *STEP)
    want = msoaxon.run(by_hand(temperature_c=25.0), *STEP)[1]
    assert np.allclose(x, want, rtol=1e-9, atol=1e-9)
    warm = msoaxon.run(small(), *STEP)
    assert t[x[:, 3].argmax()] > warm[0][warm[1][:, 3].argmax()] + 0.05


def test_one_number_per_compartment_is_taken_for_each_passive_value():
    cell = small(
        Ra=[150.0] * 4,
        cm=(1.0, 1.0, 1.0, 1.0),
        g_pas=np.full(4, 5e-5),
        e_pas=[-68.0] * 4,
    )
    assert np.array_equal(
        msoaxon.run(cell, *STEP)[1], msoaxon.run(small(), *STEP)[1]
    )
    lower = small(e_pas=[-68.0, -70.0, -70.0, -70.0])
    assert _cell.built(lower)[0]["vlk"].tolist() == [-68.0, -70.0, -70.0, -70.0]


def test_g_is_the_whole_conductance_of_each_compartment_in_ns():
    area = math.pi * 10.0  # of one compartment of the axon [um^2]
    channels = [
        {"channel": F["na"], "g": 4.0 * area, "role": "axon"},
        {"channel": F["klt"], "g": [30.0, 6.0, 0.0, 6.0]},
    ]
    placed = _cell.built(small(channels=channels))[0]["channels"]
    assert placed[0]["density"] == pytest.approx({1: 4.0, 2: 4.0, 3: 4.0})
    assert placed[1]["density"] == pytest.approx(
        {0: 30.0 / (math.pi * 400.0), 1: 6.0 / area, 3: 6.0 / area}
    )


def test_a_rule_gives_the_mean_over_a_compartment_or_its_middle():
    # the dendrite's compartments begin 10 um from the soma's middle and
    # are 10 um long: the step at 36 um is inside the third
    rule = {"rule": "step", "gbar": 1e-3, "gbar_far": 3e-3, "at": 36.0}
    found = {}
    for take in ("mean", "centre"):
        entry = {"channel": F["ih"], "role": "dendrite"}
        entry["gbar"] = rule if take == "mean" else {**rule, "take": take}
        cell = small(sections=[SOMA, DEND, AXON], channels=[entry], node=1)
        found[take] = _cell.built(cell)[0]["channels"][0]["density"]
    assert sorted(found["mean"]) == [1, 2, 3, 4, 5]  # the dendrite only
    mean = [0.01, 0.01, 0.6 * 0.01 + 0.4 * 0.03, 0.03, 0.03]
    assert list(found["mean"].values()) == pytest.approx(mean)
    centre = [0.01, 0.01, 0.01, 0.03, 0.03]
    assert list(found["centre"].values()) == pytest.approx(centre)


def test_a_version_of_a_file_is_the_cell_s_choice():
    scott = [{"channel": F["na"], "gbar": 0.4, "version": "scott_2010"}]
    placed = _cell.built(small(channels=scott))[0]["channels"]
    assert placed[0]["version"] == "scott_2010"
    assert "version" not in _cell.built(small())[0]["channels"][0]


def test_equal_cells_are_equal_and_hash_alike():
    a = small()
    b = small(sections=(dict(SOMA), dict(AXON)), Ra=np.float64(150.0))
    assert a == b
    assert hash(a) == hash(b)
    assert len({a, b, small(node=3)}) == 2
    assert a != small(v0=-67.0)
    assert a != small(channels=GIVEN["channels"][:2])


def test_a_cell_survives_a_pickle_a_copy_and_its_repr():
    cell = small()
    again = pickle.loads(pickle.dumps(cell))  # noqa: S301
    assert again == cell
    assert hash(again) == hash(cell)
    assert copy.deepcopy(cell) == cell
    assert repr(cell).startswith("Cell(sections=(")
    passive = small(channels=[], ena=None, ek=None)
    assert eval(repr(passive), {"Cell": msoaxon.Cell}) == passive  # noqa: S307
    assert dataclasses.replace(cell, node=2).node == 2


def test_a_cell_keeps_its_own_copy_of_what_it_was_given():
    soma, entry = dict(SOMA), {"channel": F["klt"], "gbar": [0.015] * 4}
    sections, passive = [soma, dict(AXON)], [5e-5] * 4
    cell = small(sections=sections, channels=[entry], g_pas=passive)
    want = msoaxon.run(cell, *STEP)[1]
    soma["L"] = 40.0
    sections.pop()
    entry["gbar"][0] = 1.0
    passive[0] = 1.0
    assert np.array_equal(msoaxon.run(cell, *STEP)[1], want)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cell.node = 2


def test_a_mapping_of_any_kind_is_taken_at_any_depth():
    rule = types.MappingProxyType({"rule": "constant", "gbar": 0.015})
    entry = types.MappingProxyType({"channel": F["klt"], "gbar": rule})
    sections = [types.MappingProxyType(SOMA), types.MappingProxyType(AXON)]
    cell = small(sections=sections, channels=[entry])
    assert cell == small(channels=[{"channel": F["klt"], "gbar": dict(rule)}])
    assert _cell.built(cell)[0]["channels"][0]["density"] == pytest.approx(
        dict.fromkeys(range(4), 0.15)
    )


REFUSED = [
    ({"sections": []}, ValueError, "sections"),
    ({"sections": "soma"}, TypeError, "sections must be a list of dicts"),
    ({"sections": [3]}, TypeError, r"section 1 must be a dict"),
    (
        {"sections": [{**SOMA, "length": 1.0}]},
        ValueError,
        "unknown key 'length'",
    ),
    ({"sections": [SOMA, {**AXON, "nseg": 0}]}, ValueError, r"section 2"),
    (
        {"sections": [SOMA, {**AXON, "L": -1.0}]},
        ValueError,
        r"section 2: L",
    ),
    ({"Ra": 0.0}, ValueError, "Ra"),
    ({"cm": -1.0}, ValueError, "cm"),
    ({"cm": "1"}, TypeError, "cm"),
    ({"g_pas": 0.0}, ValueError, "g_pas must be above 0 in every compartment"),
    ({"g_pas": [5e-5, 5e-5]}, ValueError, "g_pas must have one number per"),
    ({"e_pas": [-68.0] * 3}, ValueError, "e_pas must have one number per"),
    ({"e_pas": math.nan}, ValueError, "e_pas"),
    ({"v0": 60.0}, ValueError, "v0"),
    ({"v0": True}, TypeError, "v0"),
    ({"node": 5}, ValueError, "node must be a compartment of the cell, 1 to 4"),
    ({"node": 1.5}, ValueError, "node"),
    ({"tol": 0.0}, ValueError, "tol"),
    ({"celsius": 80.0}, ValueError, "celsius"),
    ({"ena": 500.0}, ValueError, "ena"),
    ({"ena": None}, ValueError, "ena"),
    ({"channels": {"channel": F["na"]}}, TypeError, "channels must be a list"),
    ({"channels": [{"gbar": 1.0}]}, ValueError, r"channel 1: channel is"),
    ({"channels": [{"channel": F["na"]}]}, ValueError, "needs one of gbar"),
    (
        {"channels": [{"channel": F["na"], "gbar": 1.0, "g": 1.0}]},
        ValueError,
        "needs one of gbar",
    ),
    (
        {"channels": [{"channel": F["na"], "gbar": 1.0, "role": "hillock"}]},
        ValueError,
        "no section has the role 'hillock'. The cell's roles are axon, soma",
    ),
    (
        {"channels": [{"channel": F["na"], "gbar": -1.0}]},
        ValueError,
        r"channel 1: the density of compartment 1 must be 0 or above",
    ),
    (
        {"channels": [{"channel": F["na"], "gbar": 0.0}]},
        ValueError,
        r"channel 1 puts the channel in no compartment",
    ),
    (
        {
            "channels": [
                {"channel": F["na"], "gbar": {"rule": "ramp", "gbar": 1}}
            ]
        },
        ValueError,
        r"channel 1: gbar: rule",
    ),
    (
        {"channels": [{"channel": F["na"], "gbar": 1.0, "version": "none"}]},
        ValueError,
        "none",
    ),
    ({"channels": [{"channel": 3, "gbar": 1.0}]}, TypeError, "channel must be"),
    (
        {"channels": [{"channel": F["na"], "gbar": 1.0, "density": 1.0}]},
        ValueError,
        "unknown key 'density'. The keys are channel, g, gbar, role, version",
    ),
    (
        {
            "channels": [
                {"channel": F["klt"], "gbar": 1.0},
                {
                    "channel": dataclasses.replace(F["kht"], name="klt"),
                    "gbar": 1.0,
                },
            ]
        },
        ValueError,
        r"channel 2: another channel file of this cell is named 'klt'",
    ),
]


@pytest.mark.parametrize(("changes", "error", "text"), REFUSED)
def test_a_cell_that_is_not_as_described_is_refused_when_it_is_made(
    changes, error, text
):
    with pytest.raises(error, match=text):
        small(**changes)


def test_every_argument_is_a_keyword():
    with pytest.raises(TypeError):
        msoaxon.Cell([SOMA], 150.0, 1.0, 5e-5, -68.0, -68.0)
    params = inspect.signature(msoaxon.Cell).parameters.values()
    assert {p.kind for p in params} == {inspect.Parameter.KEYWORD_ONLY}


def test_a_name_is_one_of_the_package_s_channels(monkeypatch):
    named = [
        {**entry, "channel": entry["channel"].name}
        for entry in GIVEN["channels"]
    ]
    assert [entry["channel"] for entry in named] == ["na", "na", "klt"]
    cell = small(channels=named)
    assert np.array_equal(
        msoaxon.run(cell, *STEP)[1], msoaxon.run(small(), *STEP)[1]
    )
    # the files are msoaxon.channels', read when the cell is built
    data, files = _cell.built(cell)
    assert files == {"na": channels.get("na"), "klt": channels.get("klt")}
    seen = []
    monkeypatch.setattr(
        channels, "get", lambda name: seen.append(name) or F[name]
    )
    _cell.built.cache_clear()
    small(channels=named)
    assert seen == ["na", "na", "klt"]
    with pytest.raises(ValueError) as refused:
        small(channels=[{"channel": "kx", "gbar": 1.0}])
    assert str(refused.value) == (
        "channel 1: msoaxon ships no channel 'kx': it has "
        f"{', '.join(channels.names())}. Your own file: "
        "msoaxon.channels.load(path)"
    )


def test_batch_part_saves_a_cell(tmp_path):
    both = [small(), small(node=3)]
    for k in range(2):
        msoaxon.batch_part(
            somatic.rheobase_current, both, tmp_path / "parts", k, 2, workers=1
        )
    rows = msoaxon.join_batch(tmp_path / "parts")
    assert [row["error"] for row in rows] == [None, None]
    assert [row["node"] for row in rows] == [4, 3]
    want = [somatic.rheobase_current(cell) for cell in both]
    assert [row["value"] for row in rows] == want
    # a row holds the cell's fields as they were, its channel files too
    for row, cell in zip(rows, both, strict=True):
        assert row["channels"] == cell.channels
        gates = row["channels"][0][0][1].version().gates
        assert type(gates) is type(F["na"].version().gates)
    with pytest.raises(ValueError):  # other cells than the folder's
        msoaxon.batch_part(
            somatic.rheobase_current,
            [small(v0=-67.0), both[1]],
            *(tmp_path / "parts", 0, 2),
            workers=1,
        )


# --- the criterion of a protocol that is given none -------------------------


@pytest.fixture
def heights(monkeypatch):
    """The criteria [mV] that reach a run's stop or a count of crossings."""
    seen = []
    stops, crossings = _common._stops, trains.crossing_times

    def stop(column, stop_on_spike, *rest):
        seen.append(stop_on_spike)
        return stops(column, stop_on_spike, *rest)

    def count(*args, criterion=_common.FACTOR, **kw):
        seen.append(criterion)
        return crossings(*args, criterion=criterion, **kw)

    monkeypatch.setattr(_common, "_stops", stop)
    monkeypatch.setattr(trains, "crossing_times", count)
    # the walk's calls give HALF: as the default, they give none
    monkeypatch.setattr(base, "HALF", _common.FACTOR)
    return seen


# these find a height of the cell from a search at the default, or give
# the criterion back
RELATIVE = ("coincidence.axon_spike_height", "coincidence.spike_criterion")


@pytest.mark.filterwarnings("ignore::msoaxon.StimulusWarning")
@pytest.mark.parametrize("name", [*base.WALK, *base.LATER])
def test_a_protocol_that_is_given_no_criterion_takes_the_cell_s(heights, name):
    cell = _general_cell.Cell(cells.small(), F, 1)
    found = {**base.WALK, **base.LATER}[name](cell)
    given = {height for height in heights if height is not None}
    if name in RELATIVE:
        assert 23.5 in given | {found}
    else:
        assert given == {23.5}, name


@pytest.mark.parametrize("name", ["somatic.rheobase_current", "chains.Chain"])
@pytest.mark.parametrize("cell", [msoaxon.Multi(), msoaxon.Two()])
def test_a_multi_and_a_two_keep_the_papers_ten_mv(heights, name, cell):
    base.WALK[name](cell)
    assert {height for height in heights if height is not None} == {10.0}


def test_a_criterion_of_ten_that_the_caller_gave_is_ten(heights):
    somatic.rheobase_current(small(), criterion=10.0)
    assert {height for height in heights if height is not None} == {10.0}


def test_a_cell_s_default_is_the_criterion_of_23_5_mv():
    cell = small()
    found = somatic.rheobase_current(cell)
    assert found == somatic.rheobase_current(cell, criterion=23.5)
    assert found != somatic.rheobase_current(cell, criterion=10.0)
    pair = coincidence.coincident_threshold(cell, 0.1)
    assert pair == coincidence.coincident_threshold(cell, 0.1, criterion=23.5)


def test_the_default_of_a_signature_is_still_the_number_ten():
    for fn in (somatic.rheobase_current, coincidence.coincident_threshold):
        default = inspect.signature(fn).parameters["criterion"].default
        assert default == 10.0
        assert repr(default) == "10.0"
        assert isinstance(default, float)
    assert somatic.FACTOR == coincidence.FACTOR == _common.FACTOR
    again = pickle.loads(pickle.dumps(_common.FACTOR))  # noqa: S301
    assert again is _common.FACTOR
    assert copy.deepcopy([_common.FACTOR])[0] is _common.FACTOR
    assert type(_common.FACTOR * 1.0) is float


def test_a_pool_worker_takes_the_cell_s_default_too():
    # a cell that drifts 18 mV with no input: a spike by 10 mV, none by 23.5
    low = _general_cell.Cell(cells.small(rest_mv=-76.0), F, 3)
    links = [chains.Link("a", name, delay=1.0, strength=1.0) for name in "cd"]
    found = {}
    for given in ({}, {"criterion": 23.5}, {"criterion": 10.0}):
        rates = populations.Population(
            {"c": low, "d": low},
            {"c": "left", "d": "right"},
            [base.FIBRES],
            links,
        ).run(20.0, workers=2, **given)
        found[given.get("criterion")] = [
            len(train.times_ms) for train in rates.spikes
        ]
    assert found[None] == found[23.5] == [0, 0]
    assert found[10.0] == [1, 1]


def test_the_private_cell_takes_a_nested_mapping_of_any_kind():
    data = cells.small()
    data["channels"] = [
        types.MappingProxyType(
            {**entry, "density": types.MappingProxyType(entry["density"])}
        )
        for entry in data["channels"]
    ]
    cell = _general_cell.Cell(types.MappingProxyType(data), F, 3)
    want = _general_cell.Cell(cells.small(), F, 3)
    assert np.array_equal(
        msoaxon.run(cell, *STEP)[1], msoaxon.run(want, *STEP)[1]
    )


# --- review c622: what a cell is given --------------------------------------


def test_the_marked_default_is_saved_and_comes_back_as_itself(tmp_path):
    assert _parts._unpack(_parts._pack(_common.FACTOR)) is _common.FACTOR
    msoaxon.batch_part(
        somatic.rheobase_current,
        [msoaxon.Two()],
        *(tmp_path / "parts", 0, 1),
        workers=1,
        criterion=_common.FACTOR,
    )
    (row,) = msoaxon.join_batch(tmp_path / "parts")
    assert row["error"] is None
    assert row["value"] == somatic.rheobase_current(msoaxon.Two())


@pytest.mark.parametrize("cell", [msoaxon.Multi(), msoaxon.Two()])
def test_the_height_of_a_multi_or_a_two_is_a_plain_ten(cell):
    height = models._height(cell, _common.FACTOR)
    assert (type(height), height) == (float, 10.0)
    assert models._height(small(), _common.FACTOR) == 23.5
    assert models._code(_common.FACTOR) == "10.0"


def test_a_ten_that_the_caller_gave_a_cell_is_in_the_message():
    drifting = small(v0=-88.0)  # rises more than 10 mV with no input
    somatic.rheobase_current(drifting)
    with pytest.raises(msoaxon.FiresWithoutInputError) as caught:
        somatic.rheobase_current(drifting, criterion=10.0)
    assert ", criterion=10.0)" in str(caught.value)
    with pytest.raises(msoaxon.FiresWithoutInputError) as caught:
        coincidence.coincident_threshold(drifting, 0.1, criterion=10.0)
    assert "delay=0.1, criterion=10.0)" in str(caught.value)


def test_a_ten_that_the_caller_gave_a_multi_is_its_default_still():
    assert coincidence._is_default(_common.FACTOR, _common.FACTOR)
    multi = models._resolve(msoaxon.Multi())
    assert coincidence._own_height(multi, 10.0)
    assert coincidence._own_height(multi, 10)
    assert not coincidence._own_height(multi, 23.5)
    cell = models._resolve(small())
    assert coincidence._own_height(cell, 23.5)
    assert not coincidence._own_height(cell, 10.0)


def _klt(**given):
    return [{"channel": F["klt"], **given}]


# (a cell that is taken, the same with True for 1 or False for 0)
BOOLS = [
    ({"g_pas": 1.0}, {"g_pas": True}),
    ({}, {"sections": [{**SOMA, "nseg": True}, AXON]}),
    ({}, {"sections": [SOMA, {**AXON, "parent": True}]}),
    (
        {"sections": [{**SOMA, "L": 1.0}, AXON]},
        {"sections": [{**SOMA, "L": True}, AXON]},
    ),
    ({"channels": _klt(gbar=1.0)}, {"channels": _klt(gbar=True)}),
    (
        {"channels": _klt(g=[1.0, 0.0, 0.0, 0.0])},
        {"channels": _klt(g=[True, False, False, False])},
    ),
    (
        {"g_pas": {"rule": "constant", "gbar": 1.0}},
        {"g_pas": {"rule": "constant", "gbar": True}},
    ),
    ({"Ra": 1.0}, {"Ra": True}),
    ({"celsius": 1.0}, {"celsius": True}),
    ({"node": 1}, {"node": True}),
]


@pytest.mark.parametrize(("good", "bad"), BOOLS)
def test_a_bool_is_no_number_of_a_cell_whatever_was_built_before(good, bad):
    with pytest.warns() if "Ra" in good else contextlib.nullcontext():
        taken = small(**good)
    assert _cell.built.cache_info().currsize == 1
    with pytest.raises(TypeError):
        small(**bad)
    assert taken == small(**good)


def test_one_and_one_point_nought_are_not_built_as_each_other():
    small()
    with pytest.raises((TypeError, ValueError)):
        small(sections=[SOMA, {**AXON, "nseg": 3.5}])
    kinds = _cell._kinds(small(sections=[{**SOMA, "nseg": 1.0}, AXON]))
    assert kinds != _cell._kinds(small())


@pytest.mark.parametrize(
    ("name", "value", "kind"),
    [
        ("v0", -68.0, float),
        ("ena", 69.0, float),
        ("ek", -90.0, float),
        ("celsius", 35.0, float),
        ("tol", 1e-7, float),
        ("node", 4, int),
    ],
)
def test_a_number_in_an_array_or_of_numpy_is_the_number(name, value, kind):
    want = small(**{name: value})
    for given in (np.array(value), np.float32(value), np.int16(value)):
        if kind is float and given.dtype.kind != "f" and value != int(value):
            continue
        cell = small(**{name: given})
        assert type(getattr(cell, name)) in (float, int)
        assert hash(cell) is not None
        if float(given) == value:
            assert cell == want
    assert type(small(**{name: np.array(value)}).__getattribute__(name)) is kind


MASKED = [
    {"g_pas": np.ma.masked_array([5e-5] * 4, mask=[True, False, False, False])},
    {"g_pas": np.ma.masked_array(5e-5, mask=True)},
    {"g_pas": np.ma.masked_array([5e-5] * 4)},
    {
        "channels": [
            {
                "channel": F["klt"],
                "gbar": np.ma.masked_array([0.015] * 4, mask=[1, 0, 0, 0]),
            }
        ]
    },
    {"sections": [{**SOMA, "L": np.ma.masked_array(20.0, mask=True)}, AXON]},
    {"Ra": np.ma.masked_array([150.0] * 4, mask=[True, False, False, False])},
    {"e_pas": np.ma.masked_array(-68.0, mask=True)},
    {"v0": np.ma.masked_array(-68.0, mask=True)},
    {"celsius": np.ma.masked_array(35.0, mask=True)},
    {"tol": np.ma.masked_array(1e-7, mask=True)},
    {"node": np.ma.masked_array(4, mask=True)},
    {"ena": np.ma.masked_array(69.0, mask=True)},
]


@pytest.mark.parametrize("changes", MASKED)
def test_a_masked_array_is_refused(changes):
    (name,) = changes
    name = {"sections": "section 1", "channels": "channel 1"}.get(name, name)
    with pytest.raises((TypeError, ValueError), match=f"{name}.*masked"):
        small(**changes)


def test_g_takes_no_rule_and_says_what_is_below_nought_in_ns():
    rule = {"rule": "constant", "gbar": 100.0}
    with pytest.raises(TypeError, match=r"channel 1: g must be one num"):
        small(channels=[{"channel": F["klt"], "g": rule}])
    with pytest.raises(ValueError, match=r"channel 1: g: .*-5\.0 nS"):
        small(channels=[{"channel": F["klt"], "g": -5.0}])


def test_a_density_that_is_given_is_checked_where_the_role_leaves_it_out():
    entry = {"channel": F["na"], "gbar": [-999.0, 0.4, 0.4, 0.4]}
    with pytest.raises(ValueError, match="compartment 1 must be 0 or above"):
        small(channels=[{**entry, "role": "axon"}])
    with pytest.raises(ValueError, match="finite"):
        small(channels=[{**entry, "gbar": [math.inf, 0.4, 0.4, 0.4]}])
    whole = [0.0, 1.0, 1.0, 1.0]
    with pytest.raises(ValueError, match=r"g: .*compartment 1 .*-1\.0 nS"):
        small(
            channels=[
                {"channel": F["na"], "g": [-1.0, 1, 1, 1], "role": "axon"}
            ]
        )
    small(channels=[{"channel": F["na"], "g": whole, "role": "axon"}])


def test_a_rule_is_asked_only_where_its_role_is():
    # below 0 in the soma alone, which the role leaves out
    rule = {"rule": "line", "gbar": -0.001, "slope": 0.0002}
    sections = [SOMA, DEND]
    entry = {"channel": F["klt"], "gbar": rule, "role": "dendrite"}
    cell = small(sections=sections, channels=[entry], node=1)
    density = _cell.built(cell)[0]["channels"][0]["density"]
    assert sorted(density) == [1, 2, 3, 4, 5]
    middles = 10.0 + 10.0 * np.arange(5) + 5.0
    want = 10.0 * (-0.001 + 0.0002 * middles)
    assert [density[k] for k in range(1, 6)] == pytest.approx(want)
    with pytest.raises(ValueError, match=r"channel 1: gbar"):
        small(sections=sections, channels=[{**entry, "role": None}], node=1)


def test_a_channel_twice_in_one_compartment_is_refused():
    twice = [{"channel": F["na"], "gbar": 0.2, "role": "axon"}] * 2
    text = (
        r"channel 2: the channel na is in compartment 2 already, by "
        r"channel 1\. Give one entry per place"
    )
    with pytest.raises(ValueError, match=text):
        small(channels=twice)
    with pytest.raises(ValueError, match="na is in compartment 2 already"):
        small(channels=[twice[0], {"channel": F["na"], "gbar": 0.02}])
    small()  # the axon and the soma: two places


CELLS_WORDS = [
    ({"Ra": 0.0}, "Ra must be above 0 in every compartment"),
    ({"Ra": [150.0, 150.0]}, "Ra must have one number per compartment: 4"),
    ({"cm": -1.0}, "cm must be above 0 in every compartment"),
    (
        {"channels": [{"channel": F["na"], "gbar": 0.4, "version": "nope"}]},
        r"channel 1: na has no version 'nope'",
    ),
    (
        {"channels": [{"channel": F["klt"], "g": 1e-6}] * 65},
        "channels must be a list of at most 64 dicts, got 65",
    ),
]


@pytest.mark.parametrize(("changes", "text"), CELLS_WORDS)
def test_a_message_is_in_the_words_of_a_cell(changes, text):
    with pytest.raises(ValueError, match=text) as caught:
        small(**changes)
    for private in ("cylinders", "gbar_lk", "cell:", "[0]"):
        assert private not in str(caught.value)


def test_a_warning_is_in_the_words_of_a_cell():
    with pytest.warns(UserWarning) as caught:
        small(g_pas=20.0)
    (text,) = [str(w.message) for w in caught if "S/cm^2" in str(w.message)]
    assert text.startswith("g_pas of compartment 1 is 20.0 S/cm^2, outside")
    assert "cylinders" not in text
    assert "gbar_lk" not in text
    with pytest.warns(UserWarning, match=r"gbar_lk of part 1 .*cylinders\(\)"):
        msoaxon.multi.cylinders(
            parents=[], L=[20.0], diam=[20.0], Ra=150.0, cm=1.0, gbar_lk=20.0
        )


def test_a_run_s_keyword_of_a_multi_is_not_said_to_be_the_cell_s():
    text = "unexpected keyword argument 'model_type': a Cell has no model_type"
    with pytest.raises(TypeError, match=text) as caught:
        msoaxon.run(small(), *STEP, model_type="passive")
    assert "_simulate" not in str(caught.value)
    with pytest.raises(TypeError, match=r"as in Cell\(v0=-60.0\)"):
        msoaxon.run(small(), *STEP, v0=-60.0)


def test_a_class_derived_from_cell_is_told_of_cell(tmp_path):
    class Mine(msoaxon.Cell):
        pass

    with pytest.raises(TypeError, match="must be Cell itself, not a subclass"):
        msoaxon.batch_part(
            somatic.rheobase_current,
            [Mine(**GIVEN)],
            *(tmp_path / "parts", 0, 1),
            workers=1,
        )


def test_a_cell_s_copy_of_a_channel_file_is_its_own():
    file = copy.deepcopy(F["klt"])
    cell = small(channels=[{"channel": file, "gbar": 0.015}])
    kept = copy.deepcopy(file)
    want = msoaxon.run(cell, *STEP)[1]
    object.__setattr__(file, "name", "other")
    object.__setattr__(file, "default", "none")
    (held,) = [dict(entry)["channel"] for entry in cell.channels]
    assert held is not file
    assert held == kept
    _cell.built.cache_clear()
    assert np.array_equal(msoaxon.run(cell, *STEP)[1], want)


# --- review f22a: a Cell's messages in a Cell's words ------------------------


def test_a_cell_that_fires_alone_is_advised_what_a_cell_has():
    searches = (
        lambda: somatic.rheobase_current(small(v0=-55.0)),  # a spike alone
        lambda: coincidence.coincident_threshold(small(v0=-55.0), 0.1),
        lambda: somatic.rheobase_current(small(v0=-88.0), criterion=10.0),
    )
    for search in searches:
        with pytest.raises(msoaxon.FiresWithoutInputError) as caught:
            search()
        text = str(caught.value)
        assert (
            'give the cell hold="offset", or the v0 that it settles at' in text
        )
        for others in ("rebalance_rest", "Multi(", "membrane", "KLT"):
            assert others not in text


FIRE_ALONE = {  # the protocols whose error names no call (review f22c)
    "ap_amplitude": lambda c: somatic.ap_amplitude(c, 500.0),
    "sine_threshold": lambda c: resonance.sine_threshold_current(c, 200.0),
    "train_threshold": lambda c: resonance.epsg_train_threshold_conductance(
        c, 200.0
    ),
    "sine_scan": lambda c: resonance.spike_resonance_scan(
        c, freqs=[200.0], workers=1
    ),
    "train_scan": lambda c: resonance.epsg_resonance_scan(
        c, freqs=[200.0], workers=1
    ),
    "rheobase": somatic.rheobase_current,
    "pair": lambda c: coincidence.coincident_threshold(c, 0.1),
    "window": lambda c: coincidence.coincidence_window(c, 0.03, threshold=10.0),
    "edges": lambda c: coincidence.coincidence_window_edges(
        c, 0.03, events=synaptic.PairSource(), reference=(0.0, 10.0)
    ),
    "response": lambda c: _dispatch.response(
        *(c, "EPSGpair", 5.0, 5.0, 10.0, 20.0), factor=23.5, check_quiet=True
    ),
}


# these look at the 5 ms before the input only: a held cell leaves its rest
# too slowly to fire in them
EARLY = ("ap_amplitude", "window", "edges", "response")


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.filterwarnings("ignore::msoaxon.UnstableRestWarning")
@pytest.mark.parametrize(
    ("name", "hold"),
    [(name, None) for name in FIRE_ALONE]
    + [(name, "offset") for name in FIRE_ALONE if name not in EARLY],
)
def test_every_protocol_advises_a_cell_that_fires_alone(name, hold):
    """In a Cell's words, and never the hold that the cell has."""
    extra = {} if hold is None else {"hold": hold}
    cell = msoaxon.Cell(
        sections=[
            {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1},
            {
                "role": "axon",
                "L": 30.0,
                "diam": 1.0,
                "nseg": 3,
                "parent": 1,
            },
        ],
        channels=[
            {"channel": "na", "gbar": 0.4, "role": "axon"},
            {"channel": "na", "gbar": 0.02, "role": "soma"},
            {"channel": "klt", "gbar": 0.015},
            {"channel": "ih", "gbar": 0.002},
        ],
        **{"Ra": 150.0, "cm": 1.0, "g_pas": 5e-5, "e_pas": -68.0},
        **{"v0": -50.0, "ena": 69.0, "ek": -90.0, "node": 4},
        **extra,
    )
    with pytest.raises(msoaxon.FiresWithoutInputError) as caught:
        FIRE_ALONE[name](cell)
    advice = {
        None: 'give the cell hold="offset", or the v0 that it settles at.',
        "offset": "give the cell a v0 that it stays at.",
    }[hold]
    assert advice in str(caught.value)
    assert "rebalance_rest" not in str(caught.value)


# ap_amplitude takes a Multi that is not at rest, as it always did
@pytest.mark.parametrize("name", [n for n in FIRE_ALONE if n != "ap_amplitude"])
def test_every_protocol_keeps_the_advice_of_a_multi(name):
    """The words it had: a Multi that fires alone is told of its own."""
    cell = msoaxon.Multi(v0=-50.0)
    with pytest.raises(msoaxon.FiresWithoutInputError) as caught:
        FIRE_ALONE[name](cell)
    assert _bisect.REST_HINT in str(caught.value)


def test_a_multi_that_fires_alone_keeps_its_advice():
    error = f"the cell fires with no input. {_bisect.REST_HINT}"
    assert _dispatch.named("f", msoaxon.Multi(), error).endswith(
        'as in Multi(membrane={..., "rebalance_rest": True}).'
    )
    assert "rebalance_rest" not in _dispatch.named("f", small(), error)


IN_WORDS = [
    ({"sections": [3]}, TypeError, "section 1 must be a dict"),
    ({"sections": [SOMA, {**AXON, "nseg": 0}]}, ValueError, "section 2: nseg"),
    ({"sections": [SOMA, {**AXON, "L": -1.0}]}, ValueError, "section 2: L"),
    (
        {"sections": [{**SOMA, "length": 1.0}]},
        ValueError,
        "section 1: unknown key 'length'",
    ),
    (
        {"channels": [{"gbar": 1.0}]},
        ValueError,
        "channel 1: channel is missing",
    ),
    (
        {"ena": None},
        ValueError,
        "channel 1: na is a channel of the ion na, so the cell needs ena",
    ),
    (
        {"channels": [{"channel": F["na"]}]},
        ValueError,
        "channel 1 needs one of gbar",
    ),
    (
        {"channels": [{"channel": F["na"], "gbar": -1.0}]},
        ValueError,
        "channel 1: the density of compartment 1 must be 0 or above",
    ),
    (
        {"channels": [GIVEN["channels"][0]] * 2},
        ValueError,
        "channel 2: the channel na is in compartment 2 already, by channel 1. ",
    ),
    (
        {
            "channels": [
                {"channel": F["na"], "gbar": {"rule": "ramp", "gbar": 1}}
            ]
        },
        ValueError,
        "channel 1: gbar: rule",
    ),
]


@pytest.mark.parametrize(("changes", "error", "text"), IN_WORDS)
def test_an_entry_is_named_in_words_and_counted_from_one(changes, error, text):
    with pytest.raises(error) as caught:
        small(**changes)
    assert text in str(caught.value)
    assert not re.search(r"(sections|channels)\[", str(caught.value))


def test_true_is_no_number_and_nought_is_not_offered_for_it():
    with pytest.raises(TypeError) as caught:
        small(sections=[SOMA, {**AXON, "parent": True}])
    assert "section 2: True is no number" in str(caught.value)
    assert "1 or 0" not in str(caught.value)


def test_what_is_a_multi_s_alone_is_said_in_good_english():
    with pytest.raises(ValueError, match="^morph is only for a Multi: "):
        msoaxon.run(small(), *STEP, morph=msoaxon.multi.LUMPED)
    both = {"morph": msoaxon.multi.LUMPED, "mem": msoaxon.multi.membrane(-68.0)}
    with pytest.raises(ValueError, match="^mem, morph are only for a Multi: "):
        msoaxon.run(small(), *STEP, **both)


# --- review f22b: a resolved Cell is of the Cell's kind -----------------------


def test_a_resolved_cell_is_of_the_cell_s_kind():
    kind = models._of(small())
    assert type(kind) is _general_cell._CellKind
    resolved = models._resolve(small())
    assert models._of(resolved) is kind
    assert resolved.model == "general"  # batch's `model` column, as saved
    again = pickle.loads(pickle.dumps(resolved))  # noqa: S301
    assert models._of(again) is kind  # in a pool worker too
    # the private general cell keeps its own
    private = _general_cell.Cell(cells.small(), F, 3)
    assert type(models._of(private)) is _general_cell._GeneralKind
    assert models._of(models._resolve(private)) is models._of(private)


# --- review f22b: the public FACTOR is the plain number -----------------------


def test_the_public_factor_is_the_plain_number_ten():
    for module in (coincidence, somatic, resonance):
        assert type(module.FACTOR) is float
        assert module.FACTOR == 10.0
    # so it means 10 mV to a Cell, as the number does: only the private
    # default of a signature means that no criterion was given
    assert models._height(small(), somatic.FACTOR) == 10.0
    assert models._height(small(), _common.FACTOR) == 23.5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        named = somatic.rheobase_current(small(), criterion=somatic.FACTOR)
        assert named == somatic.rheobase_current(small(), criterion=10.0)
        assert named != somatic.rheobase_current(small())
    for fn in (
        somatic.rheobase_current,
        somatic.step_response,
        coincidence.coincident_threshold,
        coincidence.coincident_threshold_curve,
    ):
        default = inspect.signature(fn).parameters["criterion"].default
        assert default is _common.FACTOR


# --- the words of a message: a Cell is "a Cell" -------------------------------

SAID_OF_A_CELL = {
    "no axon": (
        initiation.initiation_fractions,
        TypeError,
        "^initiation_fractions needs a Multi: a Cell has no Morphology",
    ),
    "no gNa2": (
        lambda c: coincidence.calibrated_gna2(c, 30.0),
        TypeError,
        "^calibrated_gna2 needs a Two: a Cell has no gNa2 to calibrate",
    ),
    "a membrane": (
        lambda c: msoaxon.run(c, *STEP, mem=msoaxon.multi.membrane(-68.0)),
        ValueError,
        "^mem is only for a Multi: a Cell holds its own shape and channels",
    ),
    "a morphology": (
        lambda c: msoaxon.run(c, *STEP, morph=msoaxon.multi.LUMPED),
        ValueError,
        "^morph is only for a Multi: a Cell holds its own shape and channels",
    ),
}


@pytest.mark.parametrize("name", SAID_OF_A_CELL)
def test_a_refusal_calls_a_cell_a_cell(name):
    call, error, said = SAID_OF_A_CELL[name]
    with pytest.raises(error, match=said) as caught:
        call(small())
    assert "general cell" not in str(caught.value)


def test_a_warning_calls_a_cell_a_cell():
    with pytest.warns(msoaxon.NotAtRestWarning) as seen:
        msoaxon.run(small(), *STEP)
    (said,) = {str(w.message) for w in seen}
    assert said.startswith("a Cell starts away from its rest: with no input")
    assert "general cell" not in said


@pytest.mark.parametrize("given", [123, "multi", None])
def test_what_is_no_cell_is_told_the_three_kinds(given):
    said = f"^cell must be a Multi, a Two or a Cell, got {given!r}"
    with pytest.raises(TypeError, match=said):
        msoaxon.run(given, *STEP)
    with pytest.raises(TypeError, match=said):
        models._of(given)
    with pytest.raises(TypeError, match=said):
        models._resolve(given)
