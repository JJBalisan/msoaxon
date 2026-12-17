"""Equal settings give equal cells, and share caches; others don't (#282)."""

import copy
import dataclasses
import itertools
import multiprocessing
import pickle
import warnings
from concurrent import futures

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


COPIES = {
    "pickle": lambda x: pickle.loads(pickle.dumps(x)),  # noqa: S301
    "deepcopy": copy.deepcopy,
    "copy": copy.copy,
}


def arrays(x):
    """Every array a morphology or a membrane holds."""
    if isinstance(x, np.ndarray):
        return [x]
    if sparse.issparse(x):
        return [x.data, x.indices, x.indptr]
    if isinstance(x, multi.Morphology | multi.Membrane):
        x = tuple(getattr(x, f.name) for f in dataclasses.fields(x))
    return [a for y in x for a in arrays(y)] if isinstance(x, tuple) else []


def bundle(kind):
    """A morphology or a membrane with every array set, its digest known."""
    cell = multi.with_dendrites()
    if kind == "mem":
        cell = multi.membrane(-68.0, morph=cell, **LEAK, ais_m_density=0.5)
    assert len(cell.digest) == 16
    return cell


def is_protected(x):
    """No array can be written, none through its base, no digest is held."""
    fresh = "digest" not in vars(x)
    for a in arrays(x):
        with pytest.raises(ValueError, match="read-only"):
            a[:] *= 2
        assert a.base is None or not multi._has_writable_base(a)
    return fresh


@pytest.mark.parametrize("make", COPIES.values(), ids=COPIES)
@pytest.mark.parametrize("kind", ["morph", "mem"])
def test_a_copy_is_read_only_and_makes_its_own_digest(kind, make):
    """Its arrays were writable, under the digest of the original (#294)."""
    cell = bundle(kind)
    copied = make(cell)
    assert is_protected(copied)
    assert copied.digest == cell.digest


@pytest.mark.parametrize("kind", ["morph", "mem"])
def test_a_copy_in_a_spawned_worker_is_read_only_too(kind):
    cell = bundle(kind)
    with futures.ProcessPoolExecutor(
        1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        assert pool.submit(is_protected, cell).result()


def test_a_bundle_does_not_share_an_array_that_stays_writable():
    """Writing to the base changed the cell under its digest."""
    cell = multi.with_dendrites()
    base = np.tile(cell.g_lk, 2)
    jac = cell.jac.copy()
    parts = {k: getattr(jac, k).copy() for k in ("data", "indices", "indptr")}
    for name, a in parts.items():
        setattr(jac, name, a[:])
    viewed = dataclasses.replace(cell, g_lk=base[: cell.n], jac=jac)
    assert is_protected(viewed) and viewed.digest == cell.digest
    base *= 2
    parts["data"][:] = 0.0
    assert dataclasses.replace(viewed).digest == cell.digest
    assert jac.data.flags.writeable  # the caller's own

    mem = multi.membrane(-68.0, morph=cell, **LEAK)
    gates = np.array(mem.y0_gates)
    viewed = dataclasses.replace(mem, y0_gates=tuple(gates))
    assert is_protected(viewed) and viewed.digest == mem.digest
    gates[:] = 0.0
    assert dataclasses.replace(viewed).digest == mem.digest


def test_building_again_copies_nothing():
    cell = multi.with_dendrites()
    again = dataclasses.replace(cell)
    for a, b in zip(arrays(cell), arrays(again), strict=True):
        assert a is b


def test_a_membrane_is_not_run_on_a_copy_with_other_contents():
    """The two keys are equal; the run mixed the cells' densities."""
    cell, copied = leakier_copy("morph")
    mem = multi.membrane(-68.0, morph=cell)
    args = ("EPSGpair", 1, 1, 40, 3, "active-full", 2, -68.0, 1)
    with pytest.raises(ValueError, match="built for a different morphology"):
        multi.mso_axon(*args, morph=copied, mem=mem)
    for same in (cell, multi.with_dendrites()):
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


def test_every_field_counts_in_the_digest():
    mem = multi.membrane(
        -60.0, rebalance_rest=True, axon_rest=-64.0, ais_m_density=0.5
    )
    for cell in (multi.LUMPED, multi.with_dendrites(), mem):
        assert dataclasses.replace(cell).digest == cell.digest
        for field in dataclasses.fields(cell):
            if field.name in ("key", "morph_key"):
                continue  # in the cache keys themselves
            new = changed(getattr(cell, field.name))
            copied = dataclasses.replace(cell, **{field.name: new})
            assert copied.digest != cell.digest, field.name
