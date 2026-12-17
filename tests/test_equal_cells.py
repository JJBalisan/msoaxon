"""Equal settings give equal cells: morphologies compare by key (#282)."""

import copy
import dataclasses
import itertools
import pickle

import numpy as np
import pytest

from msoaxon import Multi, _solve, models, multi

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
