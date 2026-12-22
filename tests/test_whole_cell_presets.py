"""The whole-cell h and KHT presets of MSO cells (#246), off by default."""

import dataclasses
import math

import against_reference
import numpy as np
import pytest
from against_reference import (
    assert_same_run,
    multi_rates,
    multi_reference,
    two_rates,
    two_reference,
)

import msoaxon
from msoaxon import (
    _common,
    _dispatch,
    _fast,
    constants as C,
    multi,
    synaptic,
    two,
)

needs_ext = pytest.mark.skipif(
    not _fast.available(), reason="needs the msoaxon-core extension"
)

H = ("BAUMANN_2013_VENTRAL_H", "KHURANA_2012_H", "KO_2016_H")
PRESETS = (*H, "NABEL_2019_KHT")
V = np.array([-110.0, -80.0, -68.0, -58.0, -30.0])
REST = -60.0

# the curves as the papers print them, written out apart from constants.py
A_INF = {
    "BAUMANN_2013_VENTRAL_H": lambda v: 1 / (1 + np.exp(0.095 * (v + 75.5))),
    "KHURANA_2012_H": lambda v: 1 / (1 + np.exp((v + 60) / 7.5)),
    "KO_2016_H": lambda v: 1 / (1 + np.exp((v + 65.7) / 8.7)),
}
# in the axon, where it is another
A_INF_AXON = A_INF | {"KO_2016_H": lambda v: 1 / (1 + np.exp((v + 64.4) / 10))}


def _tau_a(name, v):
    """The (last) h gate's time constant at 35 C; Ko's is the default one."""
    if name == "KHURANA_2012_H":  # the slow gate of Khurana et al 2011 (#248)
        a = -56 * (v + 59) / (np.exp(-(v + 59) / 0.8) - 1)
        return 1e6 / (a + 0.24 * np.exp(-(v - 68) / 16))
    q = 3 ** ((32 - 35) / 10)
    if name == "BAUMANN_2013_VENTRAL_H":
        return q * (65 + 292 * np.exp(-((v + 62.5) ** 2) / 722))
    return q * (79 + 417 * np.exp(-((v + 61.5) ** 2) / 800))


def _x_inf(v):
    """Nabel et al 2019's gate as printed; the current takes its square."""
    return 1 / (1 + np.exp(-(v + 44.9) / 30))


def _state(mem, v, gate):
    """A state with every V at v and every gate at `gate`."""
    n = mem.morph.n
    return np.concatenate([np.full(n, v), np.full((mem.blocks - 1) * n, gate)])


def _multi_args(mem, stim="none"):
    s = _common.stimulus(stim, 5.0, 5.2, 60.0, 12.0, synaptic.SynParams())
    return stim, s, 1, (True,) * 6, mem, mem.morph


@pytest.mark.parametrize("name", H)
def test_h_gate_follows_the_published_curve(name):
    mem = multi.membrane(REST, **getattr(multi, name))
    P = two.get_params(REST, 3, 1, "active-full", **getattr(two, name))
    none = _common.stimulus("none", 0, 0, 0, 1, synaptic.SynParams())
    for v in V:
        soma, axon = (
            (a_inf[name](v) - 0.25) / _tau_a(name, v)
            for a_inf in (A_INF, A_INF_AXON)
        )
        d = multi_rates(0.0, _state(mem, v, 0.25), *_multi_args(mem))
        want = [soma] + [axon] * 44
        np.testing.assert_allclose(d[-multi.N :], want, rtol=1e-12)
        x = [v, v, *[0.25] * (two.initial_state(P).size - 2)]
        got = two_rates(0.0, np.array(x), P, "none", none)[-2:]
        np.testing.assert_allclose(got, [soma, axon], rtol=1e-12)


def test_kht_follows_nabel():
    """The gate, its time constant and the squared current, both models."""
    mem = multi.membrane(REST, **multi.NABEL_2019_KHT)
    old = multi.membrane(REST, rebalance_rest=True)
    kw = {"gKHT": 20.0, "gKHT2": 7.0}
    P = two.get_params(REST, 3, 1, "active-full", **kw, **two.NABEL_2019_KHT)
    i_rest = _x_inf(REST) ** 2 * (REST + 90)
    np.testing.assert_allclose([P.IKHT0, P.IKHT0_2], [20 * i_rest, 7 * i_rest])
    none = _common.stimulus("none", 0, 0, 0, 1, synaptic.SynParams())
    for v in V:
        rate = (_x_inf(v) - 0.25) / 0.8
        x = _state(mem, v, 0.25)
        d = multi_rates(0.0, x, *_multi_args(mem))
        np.testing.assert_allclose(d[3 * multi.N : 4 * multi.N], rate)
        # against the default's g p (V - E_K), with the same leak
        lk = dataclasses.replace(old, vlk=mem.vlk)
        dv = d[0] - multi_rates(0.0, x, *_multi_args(lk))[0]
        want = (0.1 * 0.25 - 0.005449 * 0.25**2) * (v + 90) / multi.CAP[0]
        assert dv == pytest.approx(want, rel=1e-6)
        x = np.array([v, v, *[0.25] * 12])
        d = np.array(two_rates(0.0, x, P, "none", none))
        np.testing.assert_allclose(d[[8, 13]], rate)
        off = dataclasses.replace(P, gKHT=0.0, IKHT0=0.0)
        soma = (d[0] - two_rates(0.0, x, off, "none", none)[0]) * P.cap1
        want = P.IKHT0 - 20 * 0.0625 * (v + 90)
        assert soma == pytest.approx(want, rel=1e-6, abs=1e-6)


@pytest.mark.old_modes
def test_the_settled_stops_copy_of_the_voltage_rows_has_nabels_gate():
    mem = multi.membrane(REST, **multi.NABEL_2019_KHT)
    kw = {"gKHT": 20.0, "gKHT2": 7.0}
    P = two.get_params(REST, 3, 1, "active-full", **kw, **two.NABEL_2019_KHT)
    none = _common.stimulus("none", 0, 0, 0, 1, synaptic.SynParams())
    for v in V:
        x = np.array([v, v, *[0.25] * 12])
        d = two._rhs(0.0, x, P, "none", none)
        assert two._dv(0.0, x, P, "none", none) == list(d[:2])
        x = _state(mem, v, 0.25)
        dv = multi._dv(0.0, x, "none", None, 1, mem, mem.morph)
        full = multi._rhs(0.0, x, *_multi_args(mem))
        np.testing.assert_array_equal(dv, full[: multi.N])


def test_two_kht_default_is_still_its_share_of_the_resting_conductance():
    P = two.get_params(REST, 3, 1, "active-full", **two.NABEL_2019_KHT)
    share = P.gKHT * _x_inf(REST) ** 2 / P.gTot1
    assert share == pytest.approx(C.KHT_FRAC[0], rel=1e-12)


@pytest.mark.parametrize(
    ("v0", "klt1", "h1", "r1"),
    [(-68.0, 0.5766, 0.3707, 9.5), (-58.0, 0.5506, 0.3447, 6.2)],
)
def test_two_takes_nabels_density_only_with_room_for_it(v0, klt1, h1, r1):
    """What PYTHON.md says a user has to change for gKHT = 47.7 nS."""
    g = C.G_KHT_NABEL_2019 * C.SA[0]
    assert g == pytest.approx(47.7, abs=0.05)
    args = (v0, 3, 1, "active-full")
    kw = {**two.NABEL_2019_KHT, "gKHT": 47.7}
    # each is the largest value that works, to the digits printed
    for bad in ({}, {"klt1": klt1 + 1e-4}, {"h1": h1 + 1e-4}, {"r1": r1 + 0.1}):
        with pytest.raises(ValueError, match="negative leak conductance"):
            two.get_params(*args, **kw, **bad)
    for good in ({"klt1": klt1}, {"h1": h1}, {"r1": r1}):
        assert two.get_params(*args, **kw, **good).gKHT == 47.7


@pytest.mark.parametrize(
    "kw",
    [
        {"kht_slope": 0.01},  # the open fraction underflows to 0
        {"kht_slope": 0.1},  # 4e-196: a finite 1e195 nS
        {"kht_vhalf": 80.0, "kht_slope": 10.0, "kht_power": 2},  # 1e-13
    ],
)
def test_two_rejects_a_kht_gate_shut_at_rest(kw):
    args = (-68.0, 3, 1, "active-full")
    with pytest.raises(ValueError, match="kht_slope=.* the KHT gate shut"):
        two.get_params(*args, **kw)
    # nothing is divided by the open fraction if gKHT is given
    P = two.get_params(*args, gKHT=50.0, **kw)
    assert P.gKHT == 50.0 and np.isfinite([P.IKHT0, P.glk1]).all()


def test_the_dendrites_kht_ignores_the_somas_density():
    """Nabel's density everywhere, and the leak reversals the PR gives."""
    mem = multi.membrane(
        -68.0,
        morph=multi.with_dendrites(),
        dendrite_kht_scale=0.05449,
        **multi.NABEL_2019_KHT,
    )
    np.testing.assert_allclose(mem.morph.g_kht[multi.N :], 0.005449)
    vlk = mem.vlk[multi.N :]
    assert (vlk.min(), vlk.max()) == pytest.approx((-42.27, -29.11), abs=0.005)


def test_kht_tau_follows_the_temperature():
    mem = multi.membrane(
        REST, temperature=25.0, q10=3.0, **multi.NABEL_2019_KHT
    )
    d = multi_rates(0.0, _state(mem, -44.9, 0.1), *_multi_args(mem))
    assert d[3 * multi.N] == pytest.approx(0.4 / (0.8 * 3), rel=1e-12)


def test_nabel_sets_the_somas_density():
    mem = multi.membrane(REST, **multi.NABEL_2019_KHT)
    assert mem.morph.g_kht[0] == C.G_KHT_NABEL_2019
    for field in ("g_na", "g_klt", "g_h", "g_lk"):
        np.testing.assert_array_equal(
            getattr(mem.morph, field), getattr(multi.LUMPED, field)
        )


def test_soma_kht_density_sets_the_soma_only():
    g = C.G_KHT_NABEL_2019
    assert g * 100 == pytest.approx(0.5449)  # 1 nS/um^2 is 100 mS/cm^2
    D = multi.with_dendrites()
    mem = multi.membrane(
        REST, morph=D, soma_kht_density=g, dendrite_kht_scale=g / 0.1
    )
    assert mem.morph.g_kht[0] == g
    assert not mem.morph.g_kht[1 : multi.N].any()
    np.testing.assert_allclose(mem.morph.g_kht[multi.N :], g, rtol=1e-12)
    np.testing.assert_array_equal(mem.morph.g_h, D.g_h)
    a, b, c = (multi.membrane(REST, soma_kht_density=x) for x in (None, 0.0, g))
    assert a.morph is multi.LUMPED and b.morph.g_kht[0] == 0.0
    assert len({m.key for m in (a, b, c)}) == 3
    assert len({m.morph_key for m in (a, b, c)}) == 3
    assert ", soma_kht_density=(0.0,)" in _dispatch.describe(
        "multi", 3, REST, b
    )
    for bad in (-0.1, math.nan):
        with pytest.raises(ValueError, match="soma_kht_density"):
            multi.membrane(REST, soma_kht_density=bad)


def test_the_defaults_are_the_dorsal_fit_and_add_nothing_to_a_key():
    mem = multi.membrane(-68.0)
    same = multi.membrane(
        -68.0, ih_slope=10.0, ih_tau_fit=C.IH_TAU_DORSAL_BAUMANN_2013
    )
    assert mem.fits == same.fits == C.GATE_FITS == C.GateFits()
    assert mem.key == same.key and len(mem.key) == len(_dispatch._MEMBRANE_KEY)
    P = two.get_params(-68.0, 3, 1, "active-full")
    assert (P.ih_vhalf, P.fits) == (mem.ih_vhalf, C.GATE_FITS)


# -68 mV is the axon's rest too: balanced in closed form, not root-found
@pytest.mark.parametrize("v0", [REST, multi.AXON_REST])
@pytest.mark.parametrize("name", PRESETS)
def test_multi_preset_holds_the_rest_it_is_rebalanced_to(name, v0):
    mem = multi.membrane(v0, **getattr(multi, name))
    x = multi.initial_state(mem.morph, mem, v0)
    assert x[0] == v0
    quiet = multi_rates(0.0, x, *_multi_args(mem))
    assert np.abs(quiet).max() < multi._REST_RESIDUAL
    if name in H:
        assert x[6 * multi.N] == pytest.approx(A_INF[name](v0), rel=1e-12)
    np.testing.assert_array_equal(
        mem.g_klt, multi.membrane(v0, rebalance_rest=True).g_klt
    )


def test_only_khurana_and_ko_set_a_conductance():
    """70 nS of h over the soma, or over the soma and the dendrites."""
    assert (
        multi.membrane(REST, **multi.BAUMANN_2013_VENTRAL_H).morph
        is multi.LUMPED
    )
    for name in ("KHURANA_2012_H", "KO_2016_H"):
        for morph in (multi.LUMPED, multi.with_dendrites()):
            mem = multi.membrane(REST, morph=morph, **getattr(multi, name))
            g = mem.morph.g_h * mem.morph.sa
            whole = g[0] + g[multi.N :].sum()
            assert whole == pytest.approx(70.0, rel=1e-12)
            for field in ("g_na", "g_kht", "g_klt", "g_lk"):
                np.testing.assert_array_equal(
                    getattr(mem.morph, field), getattr(morph, field)
                )


# the leak reversals PYTHON.md gives, "Whole-cell h and KHT presets" [mV], for
# the soma at rest at -68 and at -58 mV
VLK = {
    "": (-63, 2053),
    "BAUMANN_2013_VENTRAL_H": (-201, 1995),
    "KHURANA_2012_H": (-124, 2003),
    "KO_2016_H": (-65, 2034),
    "NABEL_2019_KHT": (-41, 2088),
}


@pytest.mark.parametrize("name", VLK)
def test_the_documented_leak_reversals(name):
    kw = getattr(multi, name) if name else {"rebalance_rest": True}
    got = [round(multi.membrane(v0, **kw).vlk[0]) for v0 in (-68.0, -58.0)]
    assert tuple(got) == VLK[name]


def test_the_ais_adds_to_the_70_ns():
    mem = multi.membrane(REST, **multi.KHURANA_2012_H)
    assert (mem.morph.g_h * mem.morph.sa).sum() == pytest.approx(
        70.455, abs=5e-4
    )


def test_membrane_still_takes_g_m_by_position():
    """`fits` is the last field: g_m keeps the place it had before #246."""
    mem = multi.membrane(REST, soma_m_density=0.01)
    names = [f.name for f in dataclasses.fields(mem)]
    assert names[-2:] == ["g_m", "fits"]
    old = multi.Membrane(*(getattr(mem, n) for n in names[:-1]))
    np.testing.assert_array_equal(old.g_m, mem.g_m)
    assert old.fits == C.GATE_FITS and old.blocks == 8


@pytest.mark.parametrize("name", H)
def test_two_gating_alone_keeps_the_resting_h_conductance(name):
    """The fixed gh of Khurana's and Ko's is in test_two_fixed_h.py."""
    base = two.get_params(REST, 3, 1, "active-full")
    other = ("gh", "ih_reversal")  # not gating
    knobs = {k: v for k, v in getattr(two, name).items() if k not in other}
    assert (knobs == getattr(two, name)) == name.startswith("BAUMANN")
    P = two.get_params(REST, 3, 1, "active-full", **knobs)
    for g, a_inf in (("gh1", A_INF), ("gh2", A_INF_AXON)):
        want = getattr(base, g) * C.ainf(REST)
        got = getattr(P, g) * a_inf[name](REST)
        assert got == pytest.approx(want, rel=1e-12)
    changed = {"gh1", "gh2"}
    for f in dataclasses.fields(P):
        if f.name not in changed and not f.name.startswith("ih_"):
            assert getattr(P, f.name) == pytest.approx(
                getattr(base, f.name), rel=1e-12
            ), f.name


@pytest.mark.parametrize("name", PRESETS)
def test_two_preset_holds_rest(name):
    P = two.get_params(REST, 3, 1, "active-full", **getattr(two, name))
    none = _common.stimulus("none", 0, 0, 0, 1, synaptic.SynParams())
    d = two_rates(0.0, two.initial_state(P), P, "none", none)
    assert np.abs(d).max() < 1e-9


@needs_ext
@pytest.mark.parametrize("name", PRESETS)
def test_the_rates_are_the_references(name):
    rng = np.random.default_rng(246)
    mem = multi.membrane(REST, **getattr(multi, name))
    args = _multi_args(mem, "EPSGpair")
    fast = _fast._build(*args)
    P = two.get_params(
        REST, 3, 1, "active-full", gKHT2=3.0, **getattr(two, name)
    )
    fast2 = _fast._build_two("EPSGpair", args[1], P)
    pair = ("EPSGpair", 5.0, 5.2, 60.0, 12.0, synaptic.SynParams())
    want, want2 = multi_reference(pair, mem), two_reference(pair, P)
    for _ in range(5):
        x = np.concatenate(
            [
                rng.uniform(-100, 30, multi.N),
                rng.uniform(0, 1, (mem.blocks - 1) * multi.N),
            ]
        )
        np.testing.assert_allclose(
            fast(5.1, x), want(5.1, x), rtol=1e-9, atol=1e-12
        )
        n = two.initial_state(P).size
        x = np.concatenate([rng.uniform(-100, 30, 2), rng.uniform(0, 1, n - 2)])
        np.testing.assert_allclose(
            fast2(5.1, x),
            want2(5.1, x),
            rtol=1e-9,
            atol=1e-12,
        )


@needs_ext
@pytest.mark.parametrize("name", PRESETS)
@pytest.mark.parametrize("model", [multi, two])
def test_a_run_matches_the_reference(model, name):
    """Within the golden traces' tolerance, through a spike."""
    preset = getattr(model, name)
    if model is multi:
        cell = msoaxon.Multi(REST, membrane=preset)
    else:
        cell = msoaxon.Two(REST, params=preset)
    pair = ("EPSGpair", 5, 5.2, 120.0)
    want = against_reference.run(cell, *pair, 15)
    grid = np.linspace(0, 15, 301)
    assert np.interp(grid, want[0], want[1][:, 0]).max() > REST + 10
    got = msoaxon.run(cell, *pair, 15)
    assert_same_run(got, want, [0], grid)


KNOBS = {
    "ih_vhalf": -70.0,
    "ih_slope": 8.0,
    "ih_tau_fit": (79.0, 300.0, -61.5, 800.0),
    "kht_vhalf": -44.9,
    "kht_slope": 30.0,
    "kht_power": 2,
    "kht_tau": 0.8,
    "ih_two_gate": C.IH_TWO_GATE_KHURANA_2011,
    "ih_reversal": -37.0,
    "ih_axon_curve": C.IH_AXON_KO_2016,
}


@pytest.mark.parametrize("knob", KNOBS)
@pytest.mark.parametrize("klt_to_leak", [None, "slope"])
def test_each_knob_is_in_the_cache_keys(knob, klt_to_leak):
    kw = {"rebalance_rest": True, "klt_to_leak": klt_to_leak}
    a = multi.membrane(REST, **kw)
    b = multi.membrane(REST, **kw, **{knob: KNOBS[knob]})
    assert a.key != b.key
    # a KLT leak is built from the rest these gates give
    assert (a.morph_key != b.morph_key) == (klt_to_leak is not None)
    P, Q = (
        two.get_params(REST, 3, 1, "active-full", **k)
        for k in ({}, {knob: KNOBS[knob]})
    )
    assert dataclasses.astuple(P) != dataclasses.astuple(Q)


@pytest.mark.parametrize("knob", KNOBS)
def test_two_cpt_passes_each_knob_on(knob, monkeypatch):
    seen, get_params = [], two.get_params

    def spy(*a, **k):
        seen.append(get_params(*a, **k))
        return seen[-1]

    monkeypatch.setattr(two, "get_params", spy)
    kw = {knob: KNOBS[knob]}
    two.two_cpt("step", 0, 1, 0, 3, "active-full", 0.1, REST, 1, **kw)
    want = get_params(REST, 3, 1, "active-full", **kw)
    assert dataclasses.astuple(seen[0]) == dataclasses.astuple(want)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"ih_slope": 0.0}, "ih_slope"),
        ({"ih_slope": math.nan}, "ih_slope"),
        ({"ih_slope": 1e-310}, "ih_slope"),
        ({"ih_vhalf": math.inf}, "ih_vhalf"),
        ({"ih_tau_fit": (79.0, 417.0, -61.5)}, "ih_tau_fit"),
        ({"ih_tau_fit": (0.0, 417.0, -61.5, 800.0)}, "ih_tau_fit"),
        ({"ih_tau_fit": (79.0, -1.0, -61.5, 800.0)}, "ih_tau_fit"),
        ({"ih_tau_fit": (79.0, 417.0, math.nan, 800.0)}, "ih_tau_fit"),
        ({"ih_tau_fit": (79.0, 417.0, -61.5, 0.0)}, "ih_tau_fit"),
        ({"ih_axon_curve": (-64.4,)}, "ih_axon_curve"),
        ({"ih_axon_curve": (-64.4, 0.0)}, "ih_axon_curve"),
        ({"ih_axon_curve": (-64.4, 1e-310)}, "ih_axon_curve"),
        ({"ih_axon_curve": (math.nan, 10.0)}, "ih_axon_curve"),
        ({"ih_axon_curve": (-64.4, math.inf)}, "ih_axon_curve"),
        ({"kht_vhalf": math.nan}, "kht_vhalf"),
        ({"kht_slope": 0.0}, "kht_slope"),
        ({"kht_power": 3}, "kht_power"),
        ({"kht_tau": 0.0}, "kht_tau"),
        ({"kht_tau": math.inf}, "kht_tau"),
    ],
)
def test_bad_fits_are_rejected(kw, match):
    with pytest.raises(ValueError, match=match):
        multi.membrane(REST, **kw)
    with pytest.raises(ValueError, match=match):
        two.get_params(REST, 3, 1, "active-full", **kw)


@pytest.mark.parametrize("model_type", ["active-full", "passive"])
@pytest.mark.parametrize(
    "kw",
    [
        {"ih_slope": 0.01},  # the open fraction underflows to 0
        {"ih_slope": 0.02},  # 1e-269: finite conductances, 7e270 nS
        {"ih_slope": 0.67},  # 9e-9, just below the solver's tolerance
        {"ih_vhalf": -300.0},
    ],
)
def test_two_rejects_an_h_gate_shut_at_rest(kw, model_type):
    with pytest.raises(ValueError, match="ih_vhalf=.* and ih_slope=.* shut"):
        two.get_params(-68.0, 3, 1, model_type, **kw)


def test_two_takes_an_h_gate_nearly_shut_at_rest():
    P = two.get_params(-68.0, 3, 1, "active-full", ih_slope=0.68)
    assert np.isfinite([P.gh1, P.gh2, P.Ih0_1, P.Ih0_2]).all()


def test_describe_names_a_changed_fit():
    mem = multi.membrane(REST, **multi.KHURANA_2012_H)
    text = _dispatch.describe("multi", 3, REST, mem)
    assert "ih_vhalf=-60.0" in text and f", fits=({1 / 7.5}, " in text


@pytest.mark.parametrize("name", PRESETS)
def test_the_model_objects_take_the_presets(name):
    knobs = getattr(multi, name)
    cell = msoaxon.Multi(REST, membrane=knobs)
    assert hash(cell) == hash(msoaxon.Multi(REST, membrane=dict(knobs)))
    _, _, _, kw = msoaxon.models._args(cell)
    assert kw["mem"].key == multi.membrane(REST, **knobs).key
    _, _, _, kw = msoaxon.models._args(
        msoaxon.Two(REST, params=getattr(two, name))
    )
    assert kw.items() >= getattr(two, name).items()
