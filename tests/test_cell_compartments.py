"""A Cell of whole compartments: capacitances and conductances as given.

Cell(compartments=[{cap_pf, g_leak_ns, e_leak_mv}], links=[{from, to,
g_ns}], channels=[{channel, version, g}]) stands in place of sections.
It has no shape: nothing is cut, and nothing is per area. The tests
hold it to its own equations: a passive cell's exact solution, the same
cell written as sections, and the charge that an input brings.
"""

import copy
import pickle
import warnings

import numpy as np
import pytest
import test_cell as made
import test_cell_rest as rest

import msoaxon
from msoaxon import (
    _cell,
    chains,
    initiation,
    populations,
    somatic,
    trains,
)

# the two examples of the form, with channels that msoaxon ships
ONE = {
    "compartments": [{"cap_pf": 25.0, "g_leak_ns": 15.0, "e_leak_mv": -77.5}],
    "links": [],
    "channels": [
        {"channel": "klt", "g": [190.0]},
        {"channel": "ih_khurana_2011", "version": "paper", "g": [70.0]},
    ],
    "ek": -106.0,
    "v0": -58.0,
}
TWO = {
    "compartments": [
        {"cap_pf": 30.09, "g_leak_ns": 16.47, "e_leak_mv": -57.92},
        {"cap_pf": 14.44, "g_leak_ns": 3.94, "e_leak_mv": -60.47},
    ],
    "links": [{"from": 1, "to": 2, "g_ns": 56.36}],
    "channels": [
        {"channel": "klt", "g": [208.65, 52.16]},
        {"channel": "ih", "g": [76.87, 19.22]},
        {"channel": "kht", "g": [0.0, 100.0]},
        {"channel": "na", "version": "scott_2010", "g": [0.0, 3000.0]},
    ],
    "ena": 55.0,
    "ek": -106.0,
    "v0": -58.0,
    "node": 2,
}
# a passive cell: two compartments at the rest of both
E = -65.0
CAP, LEAK, LINK = (30.0, 12.0), (10.0, 2.0), 40.0
PASSIVE = {
    "compartments": [
        {"cap_pf": c, "g_leak_ns": g, "e_leak_mv": E}
        for c, g in zip(CAP, LEAK, strict=True)
    ],
    "links": [{"from": 1, "to": 2, "g_ns": LINK}],
    "v0": E,
    "tol": 1e-10,
}
START, STOP, PA, T_END = 2.0, 12.0, 100.0, 20.0
FIBRES = trains.Train("a", "fibres", (5.0, 5.2, 12.0))


@pytest.fixture(autouse=True)
def _built_anew():
    _cell.built.cache_clear()
    yield


def cell(given=TWO, **changes):
    return msoaxon.Cell(**{**given, **changes})


def quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def step(given, node=1, **kw):
    kw = {"max_step": 0.01, **kw}
    return quiet(
        lambda: msoaxon.run(
            given, "step", START, STOP, PA, T_END, input_node=node, **kw
        )
    )


def exact(t, node):
    """The passive cell's voltages [mV] with PA into compartment `node`.

    C dV/dt = -A (V - E) + I: two equations with constant numbers, solved
    by the eigenvectors of C^-1 A. pF, nS, mV, ms and pA fit as they are.
    """
    a = np.diag(LEAK) + LINK * np.array([[1.0, -1.0], [-1.0, 1.0]])
    m = a / np.array(CAP)[:, None]
    rates, vectors = np.linalg.eig(m)
    into = np.zeros(2)
    into[node - 1] = PA
    steady = np.linalg.solve(a, into)  # the rise that the step ends at

    def decay(start, dt):
        modes = np.linalg.solve(vectors, start)
        return (np.exp(-np.outer(dt, rates)) * modes) @ vectors.T

    on = np.clip(t - START, 0.0, STOP - START)
    rise = steady - decay(steady, on)  # from 0 towards steady
    at_stop = steady - decay(steady, np.array([STOP - START]))[0]
    after = decay(at_stop, np.clip(t - STOP, 0.0, None))
    return E + np.where((t > STOP)[:, None], after, rise)


def as_compartments(sections_cell, **changes):
    """A cell of sections, written out as the compartments it is run as."""
    data, _ = _cell.built(sections_cell)
    sa = np.asarray(data["sa"])
    n = len(sa)
    listed = []
    for pairs, entry in zip(
        sections_cell.channels, data["channels"], strict=True
    ):
        g = np.zeros(n)
        for k, density in entry["density"].items():
            g[k] = density * sa[k]
        kept = {"channel": dict(pairs)["channel"], "g": g.tolist()}
        if "version" in entry:
            kept["version"] = entry["version"]
        listed.append(kept)
    given = {
        "compartments": [
            {
                "cap_pf": float(data["cap"][k] * sa[k]),
                "g_leak_ns": float(data["g_lk"][k] * sa[k]),
                "e_leak_mv": float(sections_cell.e_pas),
            }
            for k in range(n)
        ],
        "links": [
            {"from": int(p) + 1, "to": int(c) + 1, "g_ns": float(g) * 1e9}
            for p, c, g in zip(
                data["parent"], data["child"], data["g_ax"], strict=True
            )
        ],
        "channels": listed,
        "ena": sections_cell.ena,
        "ek": sections_cell.ek,
        "v0": sections_cell.v0,
        "node": sections_cell.node,
        "tol": sections_cell.tol,
        "hold": sections_cell.hold,
    }
    return msoaxon.Cell(**{**given, **changes})


# --- what it is ---------------------------------------------------------------


@pytest.mark.parametrize("given", [ONE, TWO], ids=["one", "two"])
def test_the_two_examples_build_and_run(given):
    own = cell(given)
    n = len(given["compartments"])
    t, x = quiet(lambda: msoaxon.run(own, "step", 5.0, 10.0, 200.0, 20.0))
    assert t[-1] == 20.0
    assert np.isfinite(x).all()
    assert x.shape[1] > n  # the voltages, then the gates
    assert np.all(x[0, :n] == -58.0)
    assert (x[:, 0] - x[0, 0]).max() > 1.0  # the step moves the soma
    assert np.isfinite(quiet(lambda: somatic.rheobase_current(cell(TWO))))


@pytest.mark.parametrize("node", [1, 2])
def test_a_passive_cell_of_two_compartments_is_its_exact_solution(node):
    t, x = step(cell(PASSIVE), node)
    want = exact(t, node)
    assert np.abs(x[:, :2] - want).max() < 1e-6  # [mV], of a rise of mV
    assert (want.max(axis=0) - E).min() > 1.0
    # the input is whole in the compartment that input_node names: the
    # other one rises less, whichever it is
    assert np.argmax(want.max(axis=0)) == node - 1


def test_a_cell_of_sections_written_as_compartments_is_the_same_cell():
    sections = made.small(tol=1e-9, hold="offset")
    whole = as_compartments(sections)
    run = ("step", 5.0, 10.0, 300.0, 20.0)
    (t, x), (u, y) = (
        quiet(lambda c=c: msoaxon.run(c, *run, max_step=0.01))
        for c in (sections, whole)
    )
    assert y.shape[1] == x.shape[1]  # the same compartments and gates
    assert (x[:, 3] - x[0, 3]).max() > 50.0  # with a spike in the axon
    grid = np.linspace(0.0, 20.0, 2001)
    for k in range(x.shape[1]):
        a, b = np.interp(grid, t, x[:, k]), np.interp(grid, u, y[:, k])
        assert np.abs(a - b).max() < 1e-4 * max(1.0, np.abs(a).max())
    ours, theirs = (
        quiet(lambda c=c: somatic.rheobase_current(c))
        for c in (sections, whole)
    )
    assert theirs == pytest.approx(ours, rel=1e-6)


@pytest.mark.parametrize("node", [1, 2, 3])
def test_the_charge_of_an_input_is_the_charge_the_cell_gains(node):
    # three passive compartments in a row; what the leaks pass and what
    # the capacitances hold is what the step brought, wherever it entered
    cap, leak = np.array([30.0, 12.0, 5.0]), np.array([10.0, 2.0, 1.0])
    own = cell(
        PASSIVE,
        compartments=[
            {"cap_pf": c, "g_leak_ns": g, "e_leak_mv": E}
            for c, g in zip(cap, leak, strict=True)
        ],
        links=[
            {"from": 1, "to": 2, "g_ns": 40.0},
            {"from": 3, "to": 2, "g_ns": 7.0},
        ],
    )
    t, x = step(own, node, max_step=0.002)
    held = cap @ (x[-1, :3] - x[0, :3])  # [pF mV] = [pA ms]
    passed = np.trapezoid((x[:, :3] - E) @ leak, t)
    assert held + passed == pytest.approx(PA * (STOP - START), rel=1e-5)


def test_the_direction_and_the_order_of_the_links_do_not_matter():
    three = [
        {"cap_pf": c, "g_leak_ns": g, "e_leak_mv": E}
        for c, g in ((30.0, 10.0), (12.0, 2.0), (5.0, 1.0))
    ]
    a, b = {"from": 1, "to": 2, "g_ns": 40.0}, {"from": 2, "to": 3, "g_ns": 7.0}
    turned = {"from": 3, "to": 2, "g_ns": 7.0}
    base = step(cell(PASSIVE, compartments=three, links=[a, b]), 3)
    for links in ([a, turned], [turned, a], [b, {**a, "from": 2, "to": 1}]):
        again = step(cell(PASSIVE, compartments=three, links=links), 3)
        assert np.array_equal(again[0], base[0])
        assert np.array_equal(again[1], base[1])


def test_equal_cells_are_equal_and_hash_alike_and_survive_a_pickle():
    a, b = cell(), cell(compartments=tuple(TWO["compartments"]))
    assert a == b
    assert hash(a) == hash(b)
    assert a != cell(node=1)
    assert a != cell(links=[{"from": 1, "to": 2, "g_ns": 56.0}])
    again = pickle.loads(pickle.dumps(a))  # noqa: S301
    assert again == a
    assert hash(again) == hash(a)
    assert copy.deepcopy(a) == a
    assert eval(repr(a), {"Cell": msoaxon.Cell}) == a  # noqa: S307
    assert a.sections is None
    assert made.small().compartments is None


# --- its rest -----------------------------------------------------------------


def test_a_start_that_is_no_rest_warns_and_a_hold_makes_it_one():
    run = ("step", 5.0, 10.0, 0.0, 50.0)  # no input
    with pytest.warns(msoaxon.NotAtRestWarning, match="^a Cell starts away"):
        msoaxon.run(cell(), *run)
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.NotAtRestWarning)
        warnings.simplefilter("ignore", msoaxon.UnstableRestWarning)
        _, x = msoaxon.run(cell(ONE, hold="offset"), *run)
    assert np.abs(x[:, 0] + 58.0).max() < 1e-6


def test_an_unstable_rest_warns_as_for_sections():
    whole = as_compartments(rest.strong(hold="offset"))
    seen = rest.kinds_of(whole)
    assert [kind for kind, _ in seen] == [msoaxon.UnstableRestWarning]
    assert seen == rest.kinds_of(rest.strong(hold="offset"))


def test_a_hold_needs_a_leak_and_says_so_in_the_cell_s_words():
    bare = [{"cap_pf": 25.0, "g_leak_ns": 0.0, "e_leak_mv": -77.5}]
    cell(ONE, compartments=bare)  # the channels give it a rest
    with pytest.raises(ValueError, match="a larger g_leak_ns") as caught:
        cell(ONE, compartments=bare, hold="offset")
    assert "g_pas" not in str(caught.value)


# --- where a cell goes --------------------------------------------------------


def test_batch_batch_part_a_chain_and_a_population_take_it(tmp_path):
    both = [cell(), cell(node=1)]
    want = [quiet(lambda c=c: somatic.rheobase_current(c)) for c in both]
    rows = quiet(
        lambda: msoaxon.batch(somatic.rheobase_current, both, workers=2)
    )
    assert [row["value"] for row in rows] == want
    assert [row["model"] for row in rows] == ["general", "general"]
    for k in range(2):
        quiet(
            lambda k=k: msoaxon.batch_part(
                somatic.rheobase_current,
                both,
                *(tmp_path / "parts", k, 2),
                workers=1,
            )
        )
    saved = msoaxon.join_batch(tmp_path / "parts")
    assert [row["value"] for row in saved] == want
    assert [row["compartments"] for row in saved] == [
        c.compartments for c in both
    ]
    assert [row["links"] for row in saved] == [c.links for c in both]
    assert [row["sections"] for row in saved] == [None, None]
    link = [chains.Link("a", "c", delay=1.0, strength=400.0)]
    run = quiet(
        lambda: chains.Chain({"a": FIBRES, "c": both[0]}, link).run(20.0)
    )
    rates = quiet(
        lambda: populations.Population(
            {"c": both[0]}, {"c": "left"}, [FIBRES], link
        ).run(20.0, workers=1)
    )
    assert rates.spikes[0].times_ms == run["c"].train.times_ms


def test_the_scaling_by_area_is_refused_since_it_has_no_area():
    run = ("step", START, STOP, PA, T_END)
    with pytest.raises(ValueError, match="a cell of compartments has no area"):
        msoaxon.run(cell(), *run, input_scaling="area")
    # "none" is what it does anyway, and a cell of sections takes "area"
    t, x = quiet(lambda: msoaxon.run(cell(), *run, input_scaling="none"))
    u, y = quiet(lambda: msoaxon.run(cell(), *run))
    assert np.array_equal(t, u) and np.array_equal(x, y)
    quiet(lambda: msoaxon.run(made.small(), *run, input_scaling="area"))


@pytest.mark.parametrize("value", ["bogus", 123, True])
def test_a_scaling_that_is_none_is_refused_as_for_sections(value):
    # not as a scaling by area, which it is not (review d622)
    said = []
    for one in (cell(), made.small()):
        with pytest.raises(ValueError) as caught:
            msoaxon.run(one, "step", 5.0, 10.0, 20.0, 1.0, input_scaling=value)
        said.append(str(caught.value))
    assert said[0] == said[1]
    assert said[0].startswith("input_scaling must be 'area'")


@pytest.mark.parametrize("name", ["compartments", "links"])
def test_a_shape_from_a_file_takes_no_field_of_this_form(name, tmp_path):
    missing = tmp_path / "none.swc"  # refused before the file is read
    with pytest.raises(TypeError, match=f"from_swc.. takes no {name}"):
        msoaxon.Cell.from_swc(missing, v0=-65.0, **{name: TWO[name]})


def test_a_function_that_needs_a_shape_refuses_it():
    with pytest.raises(TypeError, match="needs a Multi: a Cell has no Morph"):
        initiation.initiation_fractions(cell())


# --- what is refused ----------------------------------------------------------

C1 = TWO["compartments"][0]
L1 = TWO["links"][0]
THREE = [*TWO["compartments"], C1]
NO_CHANNELS = {"channels": [], "ena": None, "ek": None}
REFUSED = {
    "no compartment": (
        {"compartments": [], "links": []},
        ValueError,
        "compartments must be a list of 1 to 100000 dicts, got 0",
    ),
    "no list": ({"compartments": C1}, TypeError, "compartments must be a list"),
    "no dict": (
        {"compartments": [3.0, C1]},
        TypeError,
        "compartment 1 must be a dict",
    ),
    "a field missing": (
        {"compartments": [C1, {"cap_pf": 1.0, "g_leak_ns": 1.0}]},
        ValueError,
        "compartment 2: e_leak_mv is missing",
    ),
    "a section's field": (
        {"compartments": [C1, {**C1, "diam": 2.0}]},
        ValueError,
        "compartment 2: unknown key 'diam'. The keys are cap_pf, e_leak_mv, "
        "g_leak_ns",
    ),
    "an axial diameter": (
        {"compartments": [C1, {**C1, "axial_diam": [1.0, 1.0]}]},
        ValueError,
        "compartment 2: unknown key 'axial_diam'",
    ),
    "no capacitance": (
        {"compartments": [C1, {**C1, "cap_pf": 0.0}]},
        ValueError,
        "compartment 2: cap_pf must be above 0, got 0.0",
    ),
    "a leak below 0": (
        {"compartments": [{**C1, "g_leak_ns": -1.0}, C1]},
        ValueError,
        "compartment 1: g_leak_ns must be 0 or above, got -1.0",
    ),
    "no number": (
        {"compartments": [C1, {**C1, "e_leak_mv": float("nan")}]},
        ValueError,
        "compartment 2: e_leak_mv must be one finite number",
    ),
    "true": (
        {"compartments": [C1, {**C1, "cap_pf": True}]},
        TypeError,
        "compartment 2: True is no number",
    ),
    "a list in a field": (
        {"compartments": [C1, {**C1, "cap_pf": [1.0, 2.0]}]},
        (TypeError, ValueError),
        "compartment 2: cap_pf must be one finite number",
    ),
    "no links": (
        {"links": None},
        TypeError,
        "a cell of compartments needs links: a list of dicts, which is "
        "empty for a cell of one compartment",
    ),
    "a link's unknown key": (
        {"links": [{**L1, "g": 1.0}]},
        ValueError,
        "link 1: unknown key 'g'. The keys are from, g_ns, to",
    ),
    "a link's field missing": (
        {"links": [{"from": 1, "to": 2}]},
        ValueError,
        "link 1: g_ns is missing",
    ),
    "a link to no compartment": (
        {"links": [{**L1, "to": 3}]},
        ValueError,
        "link 1: to must be a compartment of the cell, 1 to 2, got 3",
    ),
    "a link from no whole number": (
        {"links": [{**L1, "from": 1.5}]},
        (TypeError, ValueError),
        "link 1: from",
    ),
    "a link to itself": (
        {"links": [{**L1, "to": 1}]},
        ValueError,
        "link 1: from and to are both compartment 1: a link is between two",
    ),
    "a link of nothing": (
        {"links": [{**L1, "g_ns": 0.0}]},
        ValueError,
        "link 1: g_ns must be above 0, got 0.0",
    ),
    "a pair linked twice": (
        {"links": [L1, {"from": 2, "to": 1, "g_ns": 1.0}]},
        ValueError,
        "link 2: compartments 1 and 2 are linked already, by link 1. Add "
        "the two conductances up",
    ),
    "two cells": (
        {"compartments": THREE, "links": [L1], **NO_CHANNELS},
        ValueError,
        "compartment 3 cannot be reached from compartment 1 through the "
        "links: a cell is one piece",
    ),
    "a loop": (
        {
            "compartments": THREE,
            "links": [
                L1,
                {"from": 2, "to": 3, "g_ns": 1.0},
                {"from": 3, "to": 1, "g_ns": 1.0},
            ],
            **NO_CHANNELS,
        },
        ValueError,
        "link 3 closes a loop: compartments 3 and 1 are joined already "
        "through the other links. A cell of compartments is a tree",
    ),
    "a density": (
        {"channels": [{"channel": "klt", "gbar": 0.01}]},
        ValueError,
        "channel 1: gbar is a density, and a whole compartment has no area. "
        "Give g, the conductance of each compartment",
    ),
    "a role": (
        {"channels": [{"channel": "klt", "g": [1.0, 1.0], "role": "soma"}]},
        ValueError,
        "channel 1: role is of a section: a whole compartment has none",
    ),
    "one g for all": (
        {"channels": [{"channel": "klt", "g": 1.0}]},
        (TypeError, ValueError),
        "channel 1: g must be a list of one number for each compartment, 2",
    ),
    "a g too short": (
        {"channels": [{"channel": "klt", "g": [1.0]}]},
        ValueError,
        "channel 1: g must be a list of one number for each compartment, 2",
    ),
    "a rule": (
        {
            "channels": [
                {"channel": "klt", "g": {"rule": "constant", "gbar": 1}}
            ]
        },
        (TypeError, ValueError),
        "channel 1: g must be a list of one number for each compartment, 2",
    ),
    "a g below 0": (
        {"channels": [{"channel": "klt", "g": [1.0, -2.0]}]},
        ValueError,
        "channel 1: g: the conductance of compartment 2 must be 0 or above, "
        "got -2.0 nS",
    ),
    "a channel nowhere": (
        {"channels": [{"channel": "klt", "g": [0.0, 0.0]}]},
        ValueError,
        "channel 1 puts the channel in no compartment",
    ),
    "a compartment with no rest": (
        {
            "compartments": [C1, {**C1, "g_leak_ns": 0.0}],
            "channels": [{"channel": "klt", "g": [5.0, 0.0]}],
        },
        ValueError,
        "compartment 2 has no leak and no channel, so it has no rest of its "
        "own: give it a g_leak_ns above 0, or a channel",
    ),
    "no such node": (
        {"node": 3},
        ValueError,
        "node must be a compartment of the cell, 1 to 2, got 3",
    ),
    "no such hold": ({"hold": "clamp"}, ValueError, "hold must be None or"),
    "sections too": (
        {"sections": [made.SOMA]},
        ValueError,
        "sections was given beside compartments: a cell is of sections "
        "(with Ra, cm, g_pas and e_pas) or of compartments (with links), "
        "not of both",
    ),
    "neither": (
        {"compartments": None, "links": None},
        ValueError,
        "a Cell needs sections or compartments",
    ),
}
REFUSED.update(
    {
        f"{name} too": (
            {name: 1.0},
            ValueError,
            f"{name} was given beside compartments: a cell is of sections",
        )
        for name in ("Ra", "cm", "g_pas", "e_pas")
    }
)


@pytest.mark.parametrize("name", REFUSED)
def test_a_cell_that_is_not_as_described_is_refused(name):
    changes, error, said = REFUSED[name]
    with pytest.raises(error) as caught:
        cell(**changes)
    assert said in str(caught.value)


@pytest.mark.parametrize("name", ["compartments", "links"])
def test_a_cell_of_sections_takes_no_field_of_the_other_form(name):
    value = TWO[name]
    with pytest.raises(ValueError) as caught:
        made.small(**{name: value})
    if name == "links":
        assert "links is of a cell of compartments" in str(caught.value)
    else:
        assert "sections was given beside compartments" in str(caught.value)


@pytest.mark.parametrize("name", ["Ra", "cm", "g_pas", "e_pas"])
def test_a_cell_of_sections_still_needs_its_passive_numbers(name):
    given = {k: v for k, v in made.GIVEN.items() if k != name}
    with pytest.raises(TypeError, match=f"missing .*'{name}'"):
        msoaxon.Cell(**given)
