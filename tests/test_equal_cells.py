"""Equal settings give equal cells, and share caches; others don't (#282)."""

import copy
import dataclasses
import itertools
import pickle
import warnings

import numpy as np
import pytest
from scipy import sparse

from msoaxon import Multi, _solve, coincidence, models, multi

# every builder argument, at a value that is not its default
AXON = {
    "internode_length": 120.0,
    "diameter": 0.9,
    "node_length": 2.0,
    "ais_length": 25.0,
    "ais_start": 4.0,
    "myelin_cap": 0.02,
    "internode_scale": np.linspace(1.0, 0.5, 21),
    "node_scale": 1.5,
    "hold_ld": True,
    "hillock_klt": False,
}
# and its number of nodes (#640), apart: a scale for each pair of the
# default chain, as above, does not fit another number of them
LONGER = {"n_nodes": 30}
DENDRITES = {
    "length": 150.0,
    "diameter": 4.0,
    "n_seg": 4,
    "klt_lambda": 60.0,
    "conserve_totals": False,
    "dendrite_ra": 200.0,
}
# those of membrane() that reach the leak klt_to_leak builds, where the rest
# it is built at is not uniform
LEAK = {"klt_to_leak": "chord", "rebalance_rest": True, "axon_rest": -64.0}
MEMBRANE = {
    "soma_klt_scale": 0.5,
    "ais_klt_scale": 0.5,
    "soma_na_vhalf": -70.0,
    "klt_to_leak": "slope",
    "axon_rest": -66.0,
    "ih_density_scale": 2.0,
    "ih_vhalf": -85.0,
    "na_act_vhalf": -44.0,
    "na_act_slope": 10.0,
    "temperature": 33.0,
    "soma_m_density": 0.5,
    "ais_m_density": 0.5,
    "node_m_density": 0.5,
    "ais_cap_scale": 1.5,
    "ais_leak_scale": 1.5,
}


def leaky(**kw):
    return multi.membrane(-68.0, **{**LEAK, **kw})


BUILDS = {
    "dendrites": multi.with_dendrites,
    "axon": lambda: multi.with_axon(**AXON),
    "longer axon": lambda: multi.with_axon(**LONGER),
}


@pytest.mark.parametrize("name", BUILDS)
def test_equal_settings_give_equal_cells(name):
    a, b = BUILDS[name](), BUILDS[name]()
    copies = [b, pickle.loads(pickle.dumps(a)), copy.deepcopy(a)]  # noqa: S301
    for other in copies:
        assert a is not other
        assert a == other and hash(a) == hash(other)
        one, two = Multi(morph=a), Multi(morph=other)
        assert one == two and hash(one) == hash(two)
        assert len({one, two}) == 1
    one = Multi(morph=a, membrane={"soma_klt_scale": 0.5})
    assert pickle.loads(pickle.dumps(one)) == one  # noqa: S301


def test_the_number_types_do_not_matter():
    a = multi.with_dendrites(length=200, n_seg=np.int64(5))
    assert a == multi.with_dendrites(length=200.0, n_seg=5)


def as_type(kind, settings):
    """settings with each float, and array of them, converted by kind."""
    return {
        name: kind(value) if isinstance(value, float | np.ndarray) else value
        for name, value in settings.items()
    }


def as_python(settings):
    """The same values as Python numbers."""
    return {
        name: float(value) if np.ndim(value) == 0 and np.size(value) else value
        for name, value in settings.items()
        if not isinstance(value, bool | int | str | multi.Morphology)
    }


KINDS = [np.float16, np.float32, np.float64, np.longdouble, np.asarray]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    ("build", "settings"),
    [
        (multi.with_axon, AXON),
        (multi.with_dendrites, DENDRITES),
        (leaky, MEMBRANE),
        (
            lambda **kw: leaky(**kw, morph=multi.with_dendrites()),
            {"dendrite_klt_scale": 0.3, "dendrite_kht_scale": 0.054},
        ),
        (multi.with_axon, LONGER),
    ],
    ids=["axon", "dendrites", "leak", "channels", "longer axon"],
)
def test_equal_numbers_of_any_type_give_the_same_contents(
    build, settings, kind
):
    """The arrays were computed in the type given, under one key."""
    for some in [settings, *({k: v} for k, v in settings.items())]:
        given = as_type(kind, some)
        a, b = build(**given), build(**{**given, **as_python(given)})
        assert multi._contents(a) == multi._contents(b)
        if isinstance(a, multi.Morphology):
            assert a == b and hash(a) == hash(b)


def test_numpy_integers_and_bools_are_numbers_too():
    for build, kw in (
        (multi.with_dendrites, {"length": 150, "n_seg": 4}),
        (multi.with_axon, {"internode_length": 120, "diameter": 1}),
    ):
        flag = "hold_ld" if build is multi.with_axon else "conserve_totals"
        a = build(**{k: np.int16(v) for k, v in kw.items()}, **{flag: np.True_})
        b = build(
            **{k: float(v) for k, v in kw.items() if k != "n_seg"},
            **{k: v for k, v in kw.items() if k == "n_seg"},
            **{flag: True},
        )
        assert contents(a) == contents(b) and a == b


@pytest.mark.parametrize("kind", [np.float16, np.float32, np.longdouble])
def test_a_membrane_does_not_depend_on_the_number_type(kind):
    given = as_type(kind, {"v0": -60.3, **MEMBRANE, "rebalance_rest": True})
    a, b = (
        multi.membrane(**kw) for kw in (given, {**given, **as_python(given)})
    )
    assert multi._contents(a) == multi._contents(b)
    for name in ("g_na", "g_klt", "na_vhalf", "vlk", "g_m"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_a_lower_precision_setting_does_not_get_another_cells_cache(
    fresh_quiet_cache,
):
    def run(**kw):
        mem = multi.membrane(-60.0, morph=multi.with_dendrites(**kw))
        t, x = multi.mso_axon(
            *("EPSGpair", 5, 5, 40, 3, "active-full", 8, -60.0, 1), mem=mem
        )
        return np.interp(np.linspace(0, 8, 81), t, x[:, 0])

    want = run(length=np.float16(200), diameter=np.float16(5))
    _solve.clear_quiet_cache()
    plain = run(length=200.0, diameter=5.0)
    got = run(length=np.float16(200), diameter=np.float16(5))
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got, plain)


def contents(morph):
    """Everything in a morphology but its key."""
    return [
        x.tobytes() if isinstance(x, np.ndarray) else x
        for f in dataclasses.fields(morph)
        if f.name not in ("key", "jac")
        for x in [getattr(morph, f.name)]
    ]


@pytest.mark.parametrize(
    ("build", "changes"),
    [
        (multi.with_axon, AXON),
        (lambda **kw: multi.with_axon(**{"ais_start": 4.0, **kw}), AXON),
        (multi.with_dendrites, DENDRITES),
        (multi.with_axon, {**LONGER, "ais_start": 4.0}),
    ],
    ids=["axon", "hillock", "dendrites", "longer axon"],
)
def test_different_settings_give_different_cells(build, changes):
    built = [build()] + [build(**{k: v}) for k, v in changes.items()]
    for a, b in itertools.combinations(built, 2):
        assert (a == b) == (contents(a) == contents(b))
        assert (Multi(morph=a) == Multi(morph=b)) == (a == b)


def test_the_builders_have_no_other_argument():
    for build, named in (
        (multi.with_axon, {**AXON, **LONGER}),
        (multi.with_dendrites, DENDRITES),
    ):
        assert set(build.__annotations__) - {"return"} == set(named)


@pytest.mark.parametrize("field", ["g_lk", "cap", "labels", "chain"])
def test_a_changed_copy_that_kept_its_key_is_not_equal(field):
    a = multi.with_dendrites()
    value = getattr(a, field)
    changed = {
        "labels": [*value[:-1], "tip"] if field == "labels" else None,
        "chain": True,
    }.get(field)
    if changed is None:
        changed = value * 2
    b = dataclasses.replace(a, **{field: changed})
    assert b.key == a.key
    assert a != b and Multi(morph=a) != Multi(morph=b)
    assert dataclasses.replace(a) == a


def test_a_morphology_is_not_equal_to_something_else():
    assert multi.LUMPED != "lumped"


@pytest.mark.parametrize(
    "make",
    [
        multi.with_axon,
        lambda: multi.with_axon(hillock_klt=False),
        lambda: dataclasses.replace(multi.LUMPED, key="my own"),
        lambda: dataclasses.replace(
            multi.LUMPED, parent=multi.LUMPED.parent.astype(np.int32)
        ),
    ],
    ids=["with_axon", "no hillock", "own key", "int32"],
)
def test_the_key_and_the_way_it_was_built_do_not_count(fresh_quiet_cache, make):
    """Equal by contents alone (#322), in every cache."""
    a, b = multi.LUMPED, make()
    assert a is not b and a == b and hash(a) == hash(b)
    assert Multi(morph=a) == Multi(morph=b)
    models._membrane.cache_clear()
    knobs = {"soma_klt_scale": 0.5}
    one, two = (
        models._resolve(Multi(morph=m, membrane=knobs))[3]["mem"]
        for m in (a, b)
    )
    assert one is two
    kinds = [{"morph": a}, {"morph": b}]
    keys = {
        coincidence._height_key("multi", 3, -68.0, (0.1, 0.18), kw)
        for kw in kinds
    }
    assert len(keys) == 1
    for kw in kinds:
        multi.mso_axon(
            *("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1), **kw
        )
    assert _solve.quiet_cache_len() == 1


@pytest.mark.parametrize(
    "field", ["sa", "cap", "g_lk", "parent", "g_ax", "labels", "lateral", "jac"]
)
def test_one_bit_makes_another_cell(field):
    a = multi.with_dendrites()
    value = getattr(a, field)
    if field == "labels":
        new = (*value[:-1], "tip")
    elif field == "jac":
        new = value.copy()
        new.data = np.r_[value.data[:-1], 2.0]
    elif value.dtype.kind == "i":
        new = np.r_[value[:-1], value[-1] - 1]
    else:
        new = np.r_[value[:-1], np.nextafter(value[-1], np.inf)]
    b = dataclasses.replace(a, **{field: new})
    assert a.key == b.key and a != b


def test_equal_cells_share_a_membrane_with_the_same_contents():
    models._membrane.cache_clear()
    knobs = {"soma_klt_scale": 0.5}
    a, b = (Multi(morph=multi.with_dendrites(), membrane=knobs) for _ in "ab")
    one, two = (models._resolve(c)[3]["mem"] for c in (a, b))
    assert one is two
    fresh = multi.membrane(-68.0, morph=b.morph, **knobs)
    np.testing.assert_array_equal(one.g_klt, fresh.g_klt)


def leakier_copy(kind):
    """(the mso_axon keyword, a cell, a copy of it that kept its key)."""
    if kind == "morph":
        cell = multi.with_dendrites()
        copied = dataclasses.replace(cell, g_lk=cell.g_lk * 2)
    else:
        cell = multi.membrane(-68.0)
        copied = dataclasses.replace(cell, vlk=cell.vlk + 3.0)
    return cell, copied


@pytest.mark.parametrize("kind", ["morph", "mem"])
def test_a_copy_that_kept_its_key_gets_its_own_pre_stimulus_run(
    fresh_quiet_cache, kind
):
    """It was given the original's, up to 0.24 mV off (#294)."""

    def run(x):
        return multi.mso_axon(
            *("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1),
            **{kind: x},
        )

    cell, copied = leakier_copy(kind)
    want = run(copied)
    _solve.clear_quiet_cache()
    run(cell)
    for got, expected in zip(run(copied), want, strict=True):
        np.testing.assert_array_equal(got, expected)
    assert _solve.quiet_cache_len() == 2


TWO_GATE = multi.KHURANA_2011_H["ih_two_gate"]
# the cell's h settings of #248 and #246, and those of its copy
H_SETTINGS = {
    "reversal": ({}, {"ih_reversal": -60.0}),
    "axon curve": ({}, {"ih_axon_curve": (-50.0, 5.0)}),
    "fast share": (
        {"ih_two_gate": TWO_GATE},
        {"ih_two_gate": TWO_GATE._replace(fast_share=0.1)},
    ),
    "fast tau": (
        {"ih_two_gate": TWO_GATE},
        {
            "ih_two_gate": TWO_GATE._replace(
                fast=TWO_GATE.fast._replace(num=100.0)
            )
        },
    ),
    "slow tau": (
        {"ih_two_gate": TWO_GATE},
        {
            "ih_two_gate": TWO_GATE._replace(
                slow=TWO_GATE.slow._replace(num=1000.0)
            )
        },
    ),
}


@pytest.mark.parametrize("setting", H_SETTINGS)
def test_a_copy_with_other_h_settings_gets_its_own_pre_stimulus_run(
    fresh_quiet_cache, setting
):
    """All but the settings is equal, the starting state too."""

    def run(x):
        return multi.mso_axon(
            *("step", 5, 15, 3000, 3, "active-full", 20, -68.0, 1),
            mem=x,
        )

    of_cell, of_copy = H_SETTINGS[setting]
    cell = multi.membrane(-68.0, **of_cell)
    copied = multi.membrane(-68.0, **of_copy)
    np.testing.assert_array_equal(
        *(multi.initial_state(x.morph, x, -68.0) for x in (cell, copied))
    )
    want = run(copied)
    _solve.clear_quiet_cache()
    run(cell)
    for got, expected in zip(run(copied), want, strict=True):
        np.testing.assert_array_equal(got, expected)
    assert _solve.quiet_cache_len() == 2


def test_equal_cells_built_separately_share_a_pre_stimulus_run(
    fresh_quiet_cache,
):
    for _ in range(2):
        morph = multi.with_dendrites()
        for kw in (
            {"morph": morph},
            {"mem": multi.membrane(-68.0, morph=morph)},
            {"morph": pickle.loads(pickle.dumps(morph))},  # noqa: S301
        ):
            multi.mso_axon(
                *("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1),
                **kw,
            )
            assert _solve.quiet_cache_len() == 1


@pytest.mark.parametrize("kind", ["morph", "mem"])
def test_a_copy_that_kept_its_key_gets_its_own_spike_height(kind):
    def key(x):
        return coincidence._height_key(
            "multi", 3, -68.0, (0.1, 0.18), {kind: x}
        )

    cell, copied = leakier_copy(kind)
    again, _ = leakier_copy(kind)
    assert key(cell) == key(again) != key(copied)
    if kind == "mem":  # a membrane brings its morphology
        morph = dataclasses.replace(cell.morph, g_ax=cell.morph.g_ax * 2)
        assert key(cell) != key(dataclasses.replace(cell, morph=morph))


def test_a_copy_that_kept_its_key_gets_its_own_stability_verdict(monkeypatch):
    """The unstable rest of the copy (#128) went without its warning."""
    monkeypatch.setattr(multi, "_STABILITY", {})
    rest = {"rebalance_rest": True, "axon_rest": -64.0}
    cell = multi.LUMPED
    copied = dataclasses.replace(cell, g_na=cell.g_na * 2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        multi.membrane(-60.0, morph=cell, **rest)
    with pytest.warns(multi.UnstableRestWarning):
        multi.membrane(-60.0, morph=copied, **rest)


class Slotted(multi.Morphology):
    """A subclass with a slot of its own, which copies have to keep."""

    __slots__ = ("tag",)


@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class Generated(multi.Membrane):
    """A subclass with the __getstate__ that dataclasses writes."""


def fields_of(x):
    return {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}


def aliased(cell, name):
    """(a copy of cell, a writable view of the array it was given)."""
    a = getattr(cell, name).copy()
    return dataclasses.replace(cell, **{name: a}), a[:]


def unpickled(x):
    # protocol 5, the default from Python 3.14, keeps read-only arrays read-only
    return pickle.loads(pickle.dumps(x, protocol=4))  # noqa: S301


CELLS = {
    "morph": multi.with_dendrites,
    "mem": lambda: multi.membrane(-68.0),
    "rebalanced": lambda: multi.membrane(
        -60.0, rebalance_rest=True, axon_rest=-64.0, ais_m_density=0.5
    ),
    "slots": lambda: Generated(**fields_of(multi.membrane(-68.0))),
}
HOW = {
    "built": lambda x: x,
    "replace": dataclasses.replace,
    "copy": copy.copy,
    "deepcopy": copy.deepcopy,
    "pickle": unpickled,
}


def arrays_of(x):
    """(name, array) of every array in a bundle, its pattern's too."""
    for name, value in fields_of(x).items():
        parts = value if isinstance(value, tuple) else (value,)
        if sparse.issparse(value):
            parts = (value.data, value.indices, value.indptr)
        for a in parts:
            if isinstance(a, np.ndarray):
                yield name, a


@pytest.mark.parametrize("kind", CELLS)
@pytest.mark.parametrize("how", HOW)
def test_no_array_of_a_cell_can_be_changed(kind, how):
    """Threads share cells, and the caches go by the contents."""
    cell = HOW[how](CELLS[kind]())
    multi._contents(cell)
    arrays = list(arrays_of(cell))
    assert len(arrays) >= 8
    for name, a in arrays:
        with pytest.raises(ValueError, match="read-only"):
            a[...] = 0
        with pytest.raises(ValueError, match="cannot set WRITEABLE"):
            a.flags.writeable = True
        assert a.dtype.kind in "fi", name


@pytest.mark.parametrize(
    ("kind", "name"), [("morph", "g_lk"), ("morph", "sa"), ("mem", "vlk")]
)
def test_a_change_to_the_array_given_does_not_reach_the_cell(kind, name):
    cell, view = aliased(CELLS[kind](), name)
    before = multi._contents(cell)
    view *= 2
    assert multi._contents(cell) == before


def test_the_labels_cannot_be_changed():
    """They place the AIS scales, the rests and the M current."""
    given = list(multi.LUMPED.labels)
    morph = dataclasses.replace(multi.LUMPED, labels=given)
    given[2] = "node"
    assert morph.labels == multi.LUMPED.labels
    with pytest.raises(TypeError):
        morph.labels[2] = "node"


def test_a_membrane_cell_is_built_once():
    cell = Multi(membrane={"soma_klt_scale": 0.5})
    mem = models._resolve(cell)[3]["mem"]
    assert models._resolve(cell)[3]["mem"] is mem


def test_a_subclass_keeps_its_own_state_when_copied():
    cell = Slotted(**fields_of(multi.LUMPED))
    object.__setattr__(cell, "tag", "mine")
    for make in (copy.copy, copy.deepcopy, unpickled):
        assert make(cell).tag == "mine"
        assert multi._contents(make(cell)) == multi._contents(cell)


def test_a_membrane_is_not_run_on_a_copy_with_other_contents():
    """The two keys are equal; the run mixed the cells' densities."""
    cell, copied = leakier_copy("morph")
    mem = multi.membrane(-68.0, morph=cell)
    args = ("EPSGpair", 1, 1, 40, 3, "active-full", 2, -68.0, 1)
    with pytest.raises(ValueError, match="built for a different morphology"):
        multi.mso_axon(*args, morph=copied, mem=mem)
    other_type = dataclasses.replace(cell, parent=cell.parent.astype(np.int32))
    for same in (cell, multi.with_dendrites(), other_type):
        multi.mso_axon(*args, morph=same, mem=mem)


def changed(x):
    """A field's value, changed a little."""
    if x is None:
        return np.ones(3)
    if isinstance(x, str):
        return "tip"
    if isinstance(x, tuple):
        return (*x[:-1], changed(x[-1]))
    if isinstance(x, multi.Morphology):
        return dataclasses.replace(x, sa=changed(x.sa))
    if isinstance(x, bool):
        return not x
    if isinstance(x, np.ndarray):
        return np.r_[x[:-1], x[-1] + 1]
    return x * 2 if sparse.issparse(x) else x + 1


def test_every_field_counts_in_the_contents():
    mem = multi.membrane(
        -60.0, rebalance_rest=True, axon_rest=-64.0, ais_m_density=0.5
    )

    def contents(x):
        return multi._contents(x)

    for cell in (multi.LUMPED, multi.with_dendrites(), mem):
        assert contents(dataclasses.replace(cell)) == contents(cell)
        for field in dataclasses.fields(cell):
            if field.name in ("key", "settings"):
                continue  # no run reads them
            new = changed(getattr(cell, field.name))
            if field.name in multi._INDICES:  # compartment numbers
                new = new.astype(int)
            if field.name in ("lateral", "medial"):
                # a dendrite is a compartment after the soma (#648)
                new = np.where((new < 2) | (new > cell.n), 2, new)
            copied = dataclasses.replace(cell, **{field.name: new})
            assert contents(copied) != contents(cell), field.name
            hash(contents(copied))


def test_the_spike_heights_are_bounded(monkeypatch):
    """Their keys hold the cells' arrays, so a long scan would add up."""
    monkeypatch.setattr(coincidence, "_HEIGHTS", {})
    monkeypatch.setattr(coincidence, "_HEIGHTS_SIZE", 2)
    heights = [
        coincidence._spike_height(
            models._Resolved("two", -68.0, 3, {"gNa2": g})
        )
        for g in (2600.0, 2800.0, 3000.0)
    ]
    assert list(coincidence._HEIGHTS.values()) == heights[1:]


@dataclasses.dataclass(frozen=True, eq=False)
class Annotated(multi.Morphology):
    """A subclass with an unhashable field no run reads."""

    metadata: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class GeneratedEq(multi.Morphology):
    """A subclass whose own == compares arrays, and raises."""


class Label(str):
    """A label that can't be hashed."""

    __slots__ = ()
    __hash__ = None


def test_a_subclass_still_runs(fresh_quiet_cache):
    """Its extra fields, its labels and its == are its own business."""

    def run(**kw):
        return multi.mso_axon(
            *("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1),
            **kw,
        )

    parts = fields_of(multi.LUMPED)
    want = run()
    mem = multi.membrane(-68.0, morph=GeneratedEq(**parts))
    labels = [Label(x) for x in parts["labels"]]
    for kw in (
        {"morph": Annotated(**parts, metadata={"by": "me"})},
        {"morph": dataclasses.replace(multi.LUMPED, labels=labels)},
        {"morph": GeneratedEq(**parts), "mem": mem},
    ):
        for got, expected in zip(run(**kw), want, strict=True):
            np.testing.assert_array_equal(got, expected)
    # the pattern of a run with the M current is cached: no hash is needed
    with_m = multi.membrane(-68.0, morph=mem.morph, ais_m_density=0.01)
    multi._M_JAC.clear()
    multi.jac_sparsity(mem.morph, with_m)
    (kept,) = multi._M_JAC.values()
    multi.jac_sparsity(multi.LUMPED, with_m)
    assert list(multi._M_JAC.values()) == [kept]


@pytest.mark.parametrize("knobs", [{}, {"soma_m_density": 0.05}])
def test_a_changed_sparsity_pattern_changes_no_other(knobs):
    """It was the cached one: later Jacobians lost their diagonal."""
    mem = multi.membrane(-68.0, rebalance_rest=True, **knobs)
    want = multi.rest_jacobian(mem)[0]
    pattern = multi.jac_sparsity(mem.morph, mem)
    pattern.setdiag(0)
    pattern.eliminate_zeros()
    pattern.data[:] = 7.0
    assert pattern.nnz < multi.jac_sparsity(mem.morph, mem).nnz
    np.testing.assert_array_equal(multi.rest_jacobian(mem)[0], want)


@pytest.mark.parametrize("form", ["coo", "csr", "lil"])
def test_a_jac_in_another_format_still_runs(fresh_quiet_cache, form):
    cell = dataclasses.replace(
        multi.LUMPED, jac=multi.LUMPED.jac.asformat(form)
    )
    args = ("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1)
    want = multi.mso_axon(*args)
    for got, expected in zip(
        multi.mso_axon(*args, morph=cell), want, strict=True
    ):
        np.testing.assert_array_equal(got, expected)
    assert multi._contents(cell) == multi._contents(multi.LUMPED)


def test_a_pattern_and_its_transpose_differ():
    """As CSC and CSR the two have the same three arrays."""
    upper = sparse.csc_array(np.triu(np.ones((3, 3))))
    other = sparse.csr_array(upper.T)
    np.testing.assert_array_equal(upper.indices, other.indices)
    a, b = (
        multi._contents(dataclasses.replace(multi.LUMPED, jac=x))
        for x in (upper, other)
    )
    assert a != b


def test_the_stability_verdict_counts_the_jac(monkeypatch):
    """rest_jacobian reads it."""
    monkeypatch.setattr(multi, "_STABILITY", {})
    asked = []
    monkeypatch.setattr(
        multi, "_instability", lambda mem, *_: asked.append(mem)
    )
    full = sparse.csc_array(np.ones(multi.LUMPED.jac.shape))
    for cell in (
        multi.LUMPED,
        multi.LUMPED,
        dataclasses.replace(multi.LUMPED, jac=full),
    ):
        multi.membrane(-68.0, morph=cell, rebalance_rest=True, axon_rest=-64.0)
    assert len(asked) == 2


@dataclasses.dataclass(frozen=True, eq=False)
class ByKey(multi.Morphology):
    """A subclass whose == and hash go by the key alone."""

    def __eq__(self, other):
        return isinstance(other, multi.Morphology) and self.key == other.key

    def __hash__(self):
        return hash(self.key)


def test_a_cell_keeps_its_membrane_whatever_its_morphology_s_eq():
    models._membrane.cache_clear()
    a = ByKey(**fields_of(multi.LUMPED))
    b = dataclasses.replace(a, g_lk=a.g_lk * 2)
    knobs = {"soma_klt_scale": 0.5}
    for morph in (a, b):
        mem = models._resolve(Multi(morph=morph, membrane=knobs))[3]["mem"]
        assert mem.morph is morph
        assert multi._contents(mem) == multi._contents(
            multi.membrane(-68.0, morph=morph, **knobs)
        )
