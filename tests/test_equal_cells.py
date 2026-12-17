"""Equal settings give equal cells, and share caches; others don't (#282)."""

import copy
import dataclasses
import itertools
import pickle
import warnings

import numpy as np
import pytest
from scipy import sparse

from msoaxon import Multi, _fast, _solve, coincidence, models, multi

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
    return multi.membrane(-68.0, **{**LEAK, **kw}).morph


BUILDS = {
    "dendrites": multi.with_dendrites,
    "axon": lambda: multi.with_axon(**AXON),
    "leak": leaky,
    "ais scales": lambda: multi.membrane(-68.0, ais_cap_scale=1.5).morph,
    "channels": lambda: multi.membrane(-68.0, ih_density_scale=2.0).morph,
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
    ],
    ids=["axon", "dendrites", "leak", "channels"],
)
def test_equal_numbers_of_any_type_give_the_same_contents(
    build, settings, kind
):
    """The arrays were computed in the type given, under one key."""
    for some in [settings, *({k: v} for k, v in settings.items())]:
        given = as_type(kind, some)
        a, b = build(**given), build(**{**given, **as_python(given)})
        assert contents(a) == contents(b)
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
    assert a.key == b.key and a.morph_key == b.morph_key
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
        (leaky, MEMBRANE),
    ],
    ids=["axon", "hillock", "dendrites", "leak"],
)
def test_different_settings_give_different_cells(build, changes):
    built = [build()] + [build(**{k: v}) for k, v in changes.items()]
    for a, b in itertools.combinations(built, 2):
        if contents(a) != contents(b):
            assert a.key != b.key
            assert a != b and Multi(morph=a) != Multi(morph=b)


def test_the_builders_have_no_other_argument():
    for build, named in (
        (multi.with_axon, AXON),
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
    assert multi.with_axon() != multi.LUMPED  # same arrays, other settings


def test_equal_cells_share_a_membrane_with_the_same_contents():
    models._membrane.cache_clear()
    knobs = {"soma_klt_scale": 0.5}
    a, b = (Multi(morph=multi.with_dendrites(), membrane=knobs) for _ in "ab")
    one, two = (models._args(c)[3]["mem"] for c in (a, b))
    assert one is two
    fresh = multi.membrane(-68.0, morph=b.morph, **knobs)
    np.testing.assert_array_equal(one.g_klt, fresh.g_klt)


def test_the_leak_of_another_rest_is_not_served_from_the_cache(
    fresh_quiet_cache,
):
    """klt_to_leak's leak depends on rebalance_rest, which its key lacked."""

    def run(morph):
        t, x = multi.mso_axon(
            *("EPSGpair", 5, 5, 40, 3, "active-full", 8, -62.0, 1), morph=morph
        )
        return np.interp(np.linspace(0, 8, 81), t, x[:, 0])

    plain, balanced = (
        multi.membrane(-62.0, klt_to_leak="chord", rebalance_rest=r).morph
        for r in (False, True)
    )
    want = run(balanced)
    _solve.clear_quiet_cache()
    run(plain)
    np.testing.assert_array_equal(run(balanced), want)


MODES = ["exact"] + [
    pytest.param(
        mode,
        marks=pytest.mark.skipif(
            not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
        ),
    )
    for mode in ("fast", "native")
]


def leakier_copy(kind):
    """(the mso_axon keyword, a cell, a copy of it that kept its key)."""
    if kind == "morph":
        cell = multi.with_dendrites()
        copied = dataclasses.replace(cell, g_lk=cell.g_lk * 2)
    else:
        cell = multi.membrane(-68.0)
        copied = dataclasses.replace(cell, vlk=cell.vlk + 3.0)
    assert copied.key == cell.key
    return cell, copied


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("kind", ["morph", "mem"])
def test_a_copy_that_kept_its_key_gets_its_own_pre_stimulus_run(
    fresh_quiet_cache, kind, mode
):
    """It was given the original's, up to 0.24 mV off (#294)."""

    def run(x):
        return multi.mso_axon(
            *("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1),
            mode=mode,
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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("setting", H_SETTINGS)
def test_a_copy_with_other_h_settings_gets_its_own_pre_stimulus_run(
    fresh_quiet_cache, setting, mode
):
    """All but the settings is equal: the key and the starting state too."""

    def run(x):
        return multi.mso_axon(
            *("step", 5, 15, 3000, 3, "active-full", 20, -68.0, 1),
            mode=mode,
            mem=x,
        )

    of_cell, of_copy = H_SETTINGS[setting]
    cell = multi.membrane(-68.0, **of_cell)
    copied = dataclasses.replace(multi.membrane(-68.0, **of_copy), key=cell.key)
    np.testing.assert_array_equal(
        *(multi.initial_state(x.morph, x, -68.0) for x in (cell, copied))
    )
    want = run(copied)
    _solve.clear_quiet_cache()
    run(cell)
    for got, expected in zip(run(copied), want, strict=True):
        np.testing.assert_array_equal(got, expected)
    assert _solve.quiet_cache_len() == 2


@pytest.mark.parametrize("mode", MODES)
def test_equal_cells_built_separately_share_a_pre_stimulus_run(
    fresh_quiet_cache, mode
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
                mode=mode,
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
        morph = dataclasses.replace(cell.morph, g_lk=cell.morph.g_lk * 2)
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


def relabelled(morph):
    morph.labels[2] = "node"


def doubled(a):
    a *= 2


def raised(a):
    a += 3.0


def aliased_morph():
    """A view taken before the morphology was built stays writable."""
    cell = multi.with_dendrites()
    g_lk = cell.g_lk.copy()
    alias = g_lk[:]
    return dataclasses.replace(cell, g_lk=g_lk), lambda: doubled(alias)


def aliased_membrane():
    mem = multi.membrane(-68.0)
    vlk = mem.vlk.copy()
    alias = vlk[:]
    return dataclasses.replace(mem, vlk=vlk), lambda: raised(alias)


def copied(how, make):
    """An unpickled or deep-copied array is writable."""

    def build():
        cell = how(make())
        a = cell.g_lk if isinstance(cell, multi.Morphology) else cell.vlk
        a.flags.writeable = True  # it already is in some numpy versions
        return cell, lambda: raised(a) if a[0] < 0 else doubled(a)

    return build


def unpickled(x):
    # protocol 5, the default from Python 3.14, keeps read-only arrays read-only
    return pickle.loads(pickle.dumps(x, protocol=4))  # noqa: S301


CHANGED = {
    "alias-morph": aliased_morph,
    "alias-mem": aliased_membrane,
    "pickle-morph": copied(unpickled, multi.with_dendrites),
    "pickle-mem": copied(unpickled, lambda: multi.membrane(-68.0)),
    "deepcopy-morph": copied(copy.deepcopy, multi.with_dendrites),
    "slots-mem": copied(
        copy.deepcopy, lambda: Generated(**fields_of(multi.membrane(-68.0)))
    ),
}


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("build", CHANGED.values(), ids=CHANGED)
def test_a_bundle_changed_after_a_run_gets_fresh_results(
    fresh_quiet_cache, monkeypatch, build, mode
):
    """The caches go by the contents at the time of the run."""
    monkeypatch.setattr(coincidence, "_HEIGHTS", {})
    cell, change = build()
    kw = {"morph" if isinstance(cell, multi.Morphology) else "mem": cell}

    def run():
        return multi.mso_axon(
            *("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1),
            mode=mode,
            **kw,
        )

    def key():
        return coincidence._height_key(
            "multi", 3, -68.0, (0.1, 0.18), {**kw, "mode": mode}
        )

    before, old_key = run(), key()
    change()
    got = run()
    _solve.clear_quiet_cache()
    want = run()
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b)
    assert key() != old_key
    assert len(before[0]) != len(got[0]) or (before[1] != got[1]).any()


def test_a_membrane_cell_follows_its_morphology():
    """Multi builds its membrane once per contents, not per object."""
    g_klt = multi.LUMPED.g_klt.copy()
    alias = g_klt[:]
    cell = Multi(
        morph=dataclasses.replace(multi.LUMPED, g_klt=g_klt),
        membrane={"soma_klt_scale": 0.5},
    )
    mem = models._args(cell)[3]["mem"]
    assert models._args(cell)[3]["mem"] is mem
    alias *= 2
    new = models._args(cell)[3]["mem"]
    np.testing.assert_array_equal(new.g_klt, 2 * mem.g_klt)


def test_a_changed_label_counts(fresh_quiet_cache):
    """Labels place the AIS scales, the rests and the M current."""
    morph = multi.with_dendrites()
    knobs = {"morph": morph, "membrane": {"ais_klt_scale": 2.0}}
    before = models._args(Multi(**knobs))[3]["mem"]
    mem = multi.membrane(-68.0, morph=morph)
    args = ("EPSGpair", 1, 1, 40, 3, "active-full", 2, -68.0, 1)
    multi.mso_axon(*args, morph=morph, mem=mem)
    relabelled(morph)
    after = models._args(Multi(**knobs))[3]["mem"]
    assert after.g_klt[2] == before.g_klt[2] / 2
    multi.mso_axon(*args, morph=morph, mem=mem)  # the pair still belongs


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
    if isinstance(x, tuple):
        return (*x[:-1], changed(x[-1]))
    if isinstance(x, list):
        return [*x[:-1], "tip"]
    if isinstance(x, multi.Morphology):
        return dataclasses.replace(x, cap=changed(x.cap))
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
        return multi._contents(x, jac=True)

    for cell in (multi.LUMPED, multi.with_dendrites(), mem):
        assert contents(dataclasses.replace(cell)) == contents(cell)
        for field in dataclasses.fields(cell):
            if field.name in ("key", "morph_key"):
                continue  # in the cache keys themselves
            new = changed(getattr(cell, field.name))
            copied = dataclasses.replace(cell, **{field.name: new})
            assert contents(copied) != contents(cell), field.name
            hash(contents(copied))


def test_the_spike_heights_are_bounded(monkeypatch):
    """Their keys hold the cells' arrays, so a long scan would add up."""
    monkeypatch.setattr(coincidence, "_HEIGHTS", {})
    monkeypatch.setattr(coincidence, "_HEIGHTS_SIZE", 2)
    heights = [
        coincidence.spike_height("two", model_kw={"gNa2": g})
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


@pytest.mark.parametrize("mode", MODES)
def test_a_subclass_still_runs(fresh_quiet_cache, mode):
    """Its extra fields, its labels and its == are its own business."""

    def run(**kw):
        return multi.mso_axon(
            *("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1),
            mode=mode,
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


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("form", ["coo", "csr", "lil"])
def test_a_jac_in_another_format_still_runs(fresh_quiet_cache, form, mode):
    cell = dataclasses.replace(
        multi.LUMPED, jac=multi.LUMPED.jac.asformat(form)
    )
    args = ("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1)
    want = multi.mso_axon(*args, mode=mode)
    for got, expected in zip(
        multi.mso_axon(*args, mode=mode, morph=cell), want, strict=True
    ):
        np.testing.assert_array_equal(got, expected)
    assert multi._contents(cell, jac=True) == multi._contents(
        multi.LUMPED, jac=True
    )


def test_a_pattern_and_its_transpose_differ():
    """As CSC and CSR the two have the same three arrays."""
    upper = sparse.csc_matrix(np.triu(np.ones((3, 3))))
    other = sparse.csr_matrix(upper.T)
    np.testing.assert_array_equal(upper.indices, other.indices)
    a, b = (
        multi._contents(dataclasses.replace(multi.LUMPED, jac=x), jac=True)
        for x in (upper, other)
    )
    assert a != b


def test_the_stability_verdict_counts_the_jac(monkeypatch):
    """rest_jacobian reads it."""
    monkeypatch.setattr(multi, "_STABILITY", {})
    monkeypatch.setattr(multi, "_STABILITY_OF", {})
    asked = []
    monkeypatch.setattr(
        multi, "_instability", lambda mem, *_: asked.append(mem)
    )
    full = sparse.csc_matrix(np.ones(multi.LUMPED.jac.shape))
    for cell in (
        multi.LUMPED,
        multi.LUMPED,
        dataclasses.replace(multi.LUMPED, jac=full),
    ):
        multi.membrane(-68.0, morph=cell, rebalance_rest=True, axon_rest=-64.0)
    assert len(asked) == 2
