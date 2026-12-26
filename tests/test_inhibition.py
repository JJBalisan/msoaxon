"""The IPSG event and the dt_inh axis of the coincidence window (issue #77)."""

from typing import Any

import event_current
import numpy as np
import pytest

from msoaxon import (
    _parallel,
    coincidence,
    constants,
    models,
    multi,
    synaptic,
)

TWO: dict[str, Any] = {"workers": 1}
MYOGA = (0.1, 0.3)


# --- the event --------------------------------------------------------------


def test_ipsg_defaults_are_the_in_vitro_glycinergic_waveform():
    e = synaptic.ipsg(5.0)
    assert (e.t, e.node, e.g, e.tau, e.e_rev) == (
        5.0,
        1,
        40.0,
        (0.28, 1.5),
        -80.0,
    )
    assert synaptic.ipsg(5.0, 60.0, 3, (0.3, 1.85), -75.0) == synaptic.Event(
        5.0, 3, 60.0, (0.3, 1.85), -75.0
    )


def test_ipsg_waveform_peaks_at_its_peak_conductance():
    ev = synaptic.event_arrays((synaptic.ipsg(0.0, 40.0),))
    assert ev["k"].tolist() == [0]  # the soma
    t = np.linspace(0.0, 8.0, 8001)
    cur = [event_current.currents(ev, x, [-68.0])[0] for x in t]
    # 40 nS * (-80 - (-68)) mV, the peak of a unit waveform
    assert min(cur) == pytest.approx(40.0 * -12.0, rel=1e-3)
    # and where it peaks, from the time constants written out: 0.28 and 1.5
    assert t[int(np.argmin(cur))] == pytest.approx(
        0.28 * 1.5 / (1.5 - 0.28) * np.log(1.5 / 0.28), abs=1e-3
    )


def test_pair_source_puts_the_ipsg_against_the_first_epsg():
    inh = synaptic.Inhibition(dt=-0.2, g=45.0, node=2)
    src = synaptic.PairSource(start=5.0, tau=MYOGA, inh=inh)
    ev = src(0.3, 50.0)
    assert [(e.t, e.node, e.g, e.e_rev) for e in ev] == [
        (pytest.approx(4.8), 2, 45.0, -80.0),
        (5.0, 1, 50.0, 0.0),
        (5.3, 1, 50.0, 0.0),
    ]
    assert ev[0].tau == synaptic.IPSG_TAU and ev[1].tau == MYOGA
    # the IPSG keeps its peak and onset when the delay and amplitude change
    other = src(-0.3, 80.0)
    assert (other[0].t, other[0].g) == (ev[0].t, 45.0)


# --- the dt_inh axis --------------------------------------------------------


def test_events_and_dt_inh_are_exclusive():
    with pytest.raises(ValueError, match="not both"):
        coincidence._window(
            models._Resolved("two", -68.0, 3, {}),
            0.03,
            events=synaptic.PairSource(),
            dt_inh=0.0,
        )
    with pytest.raises(ValueError, match="not both"):
        coincidence._probability_trials(
            models._Resolved("two", -68.0, 3, {}),
            [0.0],
            50.0,
            n_trials=1,
            events=synaptic.PairSource(),
            inh=synaptic.Inhibition(),
            **TWO,
        )


def test_a_leading_ipsg_raises_the_threshold_and_a_late_one_does_not():
    kw = {"rel_tol": 1e-3, "epsg_tau": MYOGA}
    plain = coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}), 0.0, **kw
    )
    led = coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}),
        0.0,
        events=synaptic.PairSource(
            tau=MYOGA, inh=synaptic.Inhibition(-0.2, 40.0)
        ),
        **kw,
    )
    late = coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}),
        0.0,
        events=synaptic.PairSource(
            tau=MYOGA, inh=synaptic.Inhibition(1.5, 40.0)
        ),
        **kw,
    )
    assert led > 1.15 * plain  # the IPSG's size is not scaled by the search
    assert late == pytest.approx(plain, rel=0.05)


def test_window_with_dt_inh_returns_the_window_edges_width():
    kw = {
        "epsg_tau": MYOGA,
        "rel_tol": 1e-3,
        "delay_tol": 1e-3,
        "dt_inh": -0.2,
    }
    width, th0 = coincidence._window(
        models._Resolved("two", -68.0, 3, {}), 0.03, **kw
    )
    edges = coincidence._window_edges(
        models._Resolved("two", -68.0, 3, {}),
        0.03,
        epsg_tau=MYOGA,
        rel_tol=1e-3,
        delay_tol=1e-3,
        events=synaptic.PairSource(
            tau=MYOGA, inh=synaptic.Inhibition(-0.2, 40.0)
        ),
    )
    assert (width, th0) == pytest.approx((edges.width, edges.threshold))
    assert 0.15 < width < 0.3


def test_a_late_ipsg_leaves_the_window_where_it_was():
    plain = coincidence._window(
        models._Resolved("two", -68.0, 3, {}),
        0.03,
        epsg_tau=MYOGA,
        rel_tol=1e-3,
        delay_tol=1e-3,
    )[0]
    kw = {"epsg_tau": MYOGA, "rel_tol": 1e-3, "delay_tol": 1e-3}
    far = coincidence._window_edges(
        models._Resolved("two", -68.0, 3, {}),
        0.03,
        events=synaptic.PairSource(
            tau=MYOGA, inh=synaptic.Inhibition(1.5, 40.0)
        ),
        **kw,
    )
    assert far.width == pytest.approx(plain, abs=5e-3)
    assert abs(far.centre) < 5e-3


@pytest.mark.parametrize(
    ("dt_inh", "low", "high"),
    [(-0.6, 0.01, np.inf), (0.2, -np.inf, -0.02)],
    ids=["lead", "lag"],
)
def test_the_window_centre_moves_with_the_ipsg_timing(dt_inh, low, high):
    # the optimum shifts towards the later-arriving inhibition's blind side:
    # the sign flips between an IPSG that leads by 0.6 ms and one that lags
    edges = coincidence._window_edges(
        models._Resolved("two", -68.0, 3, {}),
        0.03,
        events=synaptic.PairSource(
            tau=MYOGA, inh=synaptic.Inhibition(dt_inh, 40.0)
        ),
        epsg_tau=MYOGA,
        rel_tol=1e-3,
        delay_tol=1e-3,
    )
    assert low < edges.centre < high


def test_probability_trials_with_dt_inh():
    th = coincidence._threshold(
        models._Resolved("two", -68.0, 3, {}), 0.0, epsg_tau=MYOGA, rel_tol=1e-3
    )
    kw = dict(n_trials=5, amp_cv=0.0, jitter=0.005, epsg_tau=MYOGA, **TWO)
    # excitation 3% above the threshold without inhibition: a 40 nS IPSG
    # leading by 0.2 ms stops it spiking, one 1.5 ms late does not
    led = coincidence._probability_trials(
        models._Resolved("two", -68.0, 3, {}),
        [0.0],
        1.03 * th,
        dt_inh=-0.2,
        **kw,
    )
    late = coincidence._probability_trials(
        models._Resolved("two", -68.0, 3, {}),
        [0.0],
        1.03 * th,
        dt_inh=1.5,
        **kw,
    )
    assert led.tolist() == [0.0] and late.tolist() == [1.0]


def test_an_ipsg_in_an_event_list_jitters_like_the_excitation(monkeypatch):
    seen = []
    monkeypatch.setattr(
        coincidence,
        "_trial_spikes",
        lambda cell, trials, *a, **k: (
            seen.extend(trials) or np.zeros(len(trials), bool)
        ),
    )
    events = (synaptic.ipsg(4.8), synaptic.Event(5.0, 1, 1.0))
    coincidence._probability_trials(
        models._Resolved("two", -68.0, 3, {}),
        [0.0],
        50.0,
        n_trials=5,
        jitter=0.1,
        events=events,
        **TWO,
    )
    assert len({next(e for e in tr if e.e_rev < 0).t for tr in seen}) == 5


def test_inh_jitter_moves_only_the_inhibitory_onsets(monkeypatch):
    seen = []

    def fake(cell, trials, *args, **kw):
        seen.extend(trials)
        return np.zeros(len(trials), bool)

    monkeypatch.setattr(coincidence, "_trial_spikes", fake)
    kw = dict(n_trials=6, jitter=0.1, dt_inh=-0.2, **TWO)
    coincidence._probability_trials(
        models._Resolved("two", -68.0, 3, {}), [0.0], 50.0, inh_jitter=0.0, **kw
    )
    ipsg = {next(e for e in tr if e.e_rev < 0).t for tr in seen}
    epsg = {next(e for e in tr if e.e_rev == 0).t for tr in seen}
    assert ipsg == {5.0 - 0.2} and len(epsg) == 6
    seen.clear()
    coincidence._probability_trials(
        models._Resolved("two", -68.0, 3, {}), [0.0], 50.0, inh_jitter=0.1, **kw
    )
    assert len({next(e for e in tr if e.e_rev < 0).t for tr in seen}) == 6
    # left at None, the IPSG jitters like the excitation (as for an event
    # list that holds one before the change)
    seen.clear()
    coincidence._probability_trials(
        models._Resolved("two", -68.0, 3, {}), [0.0], 50.0, **kw
    )
    assert len({next(e for e in tr if e.e_rev < 0).t for tr in seen}) == 6


# --- the equal-leak membrane of scripts/inhibition_window.py ---------------


def test_the_equal_leak_columns_come_from_the_klt_to_leak_knobs(load_script):
    cells = load_script("inhibition_window").cells(-68.0)
    cell, base = (
        cells["45-compartment, KLT replaced by equal leak"],
        multi.LUMPED,
    )
    assert cell == models.Multi(
        -68.0, membrane={"rebalance_rest": True, "klt_to_leak": "chord"}
    )
    mem = models._resolve(cell).kw["mem"]
    assert not mem.g_klt.any() and mem.morph is base
    v = np.full(base.n, -68.0)
    chord = base.g_klt * constants.winf(v) ** 4 * constants.zinf(v)
    np.testing.assert_allclose(mem.g_lk, base.g_lk + chord, rtol=1e-12)
    assert mem.y0_gates is not None  # rest rebalanced, as the control's
    assert cells["2-cpt, KLT replaced by equal leak"] == models.Two(
        -68.0, params={"klt_to_leak": "chord"}
    )


def test_taking_klt_out_halves_the_pair_threshold(load_script):
    cells = load_script("inhibition_window").cells(-68.0)
    keep, out = (
        coincidence.coincident_threshold(cells[name], rel_tol=1e-2)
        for name in (
            "45-compartment, KLT present",
            "45-compartment, KLT replaced by equal leak",
        )
    )
    assert out < 0.7 * keep  # 22 against 48 nS: the Kv1 history is gone


def test_taking_klt_out_of_the_two_compartment_model_lowers_its_threshold(
    load_script,
):
    cells = load_script("inhibition_window").cells(-68.0)
    keep, out = (
        coincidence.coincident_threshold(cells[name], rel_tol=1e-2)
        for name in (
            "2-cpt, TwoCpt.m, KLT present",
            "2-cpt, KLT replaced by equal leak",
        )
    )
    assert out < 0.8 * keep  # 29 against 48 nS


# --- more than one minimum over delay (#300) ---------------------------------


def lowest(cell, inh, rel_tol=1e-3):
    """lowest_threshold(), and the threshold at the delay it gives."""
    kw = {"events": synaptic.PairSource(inh=inh), "rel_tol": rel_tol}
    low = coincidence.lowest_threshold(cell, delay_tol=0.02, **kw)
    at = coincidence.coincident_threshold(cell, delay=low.delay, **kw)
    return low, at


def test_lowest_threshold_finds_the_lower_of_two_minima():
    # strong inhibition: a minimum of 73.8 nS near 0 and 54.6 at -0.5 ms
    cell = models.Two(v0=-58.0, params={"r1": 8.5, "tau_est": 0.34, "gKHT": 0})
    low, at = lowest(cell, synaptic.Inhibition(-0.2, g=150.0))
    assert low.delay == pytest.approx(-0.5, abs=0.02)
    assert low.threshold == pytest.approx(54.59, rel=3e-3)
    assert at == pytest.approx(low.threshold, rel=2e-3)


def test_lowest_threshold_looks_past_a_delay_0_at_which_nothing_fires():
    # an IPSG at the axon: no pair fires the cell together
    inh = synaptic.Inhibition(-0.2, node=3)
    source = synaptic.PairSource(inh=inh)
    cell = models.Two()
    assert coincidence.coincident_threshold(cell, events=source) == np.inf
    low, at = lowest(cell, inh)
    assert low.threshold < 125 and at == pytest.approx(low.threshold, rel=2e-3)


def test_the_check_for_another_minimum_costs_one_run_per_delay(monkeypatch):
    # and leaves the minimum near 0 as the plain minimisation gives it
    inh = synaptic.Inhibition(-0.2, g=40.0)
    seen = []
    respond = coincidence._respond

    def spy(*args, **kw):
        if kw.get("check_quiet"):  # the check's runs, not a threshold's
            seen.append(args[2])
            return silent or respond(*args, **kw)
        return respond(*args, **kw)

    silent = None
    monkeypatch.setattr(coincidence, "_respond", spy)
    checked, _ = lowest(models.Two(), inh)
    assert len(seen) == coincidence.GRID_DELAYS
    assert (min(seen), max(seen)) == (-0.5, 0.5)
    silent = (False, 0.0)
    assert lowest(models.Two(), inh)[0] == checked
    # without inhibition the same check, since #442: a wide span's side dip
    silent = None
    seen.clear()
    plain, _ = lowest(models.Two(), None)
    assert len(seen) == coincidence.GRID_DELAYS
    silent = (False, 0.0)
    assert lowest(models.Two(), None)[0] == plain


@pytest.mark.parametrize("rel_tol", [1e-3, 0.1, 0.4999, 0.5, 0.6, 1.0, 1e308])
def test_the_check_for_another_minimum_never_probes_below_0(
    monkeypatch, rel_tol
):
    # above 0.5 the amplitude was negative, and -inf for 1e308
    probes = []
    respond = coincidence._respond

    def spy(*args, **kw):
        if kw.get("check_quiet"):
            probes.append(args[1])
        return respond(*args, **kw)

    monkeypatch.setattr(coincidence, "_respond", spy)
    low = coincidence.lowest_threshold(
        models.Two(),
        events=synaptic.PairSource(inh=synaptic.Inhibition(-0.2, g=40.0)),
        rel_tol=rel_tol,
    )
    # at 0.5 the probe is the run with no input, which the search has made at
    # delay 0: silent there, it is not made again (#477)
    known = 1 if rel_tol == 0.5 else 0
    assert len(probes) == coincidence.GRID_DELAYS - known
    if rel_tol <= 0.5:  # the same numbers as before
        assert set(probes) == {low.threshold * (1 - 2 * rel_tol)}
    else:
        assert all(0 < amp < low.threshold for amp in probes)


# --- the options of scripts/inhibition_window.py (#436) ---------------------


def test_the_scripts_defaults_are_the_published_tables(load_script):
    a = load_script("inhibition_window").arguments([])
    assert (a.g_inh, a.inh_reversal) == (40.0, -80.0)
    assert (a.g_inh, a.inh_reversal) == (synaptic.IPSG_G, synaptic.IPSG_E_REV)
    # None: run() takes 1e-4 and 1e-3 ms, or --quick's 1e-2 and 2e-3 ms
    assert (a.rel_tol, a.delay_tol, a.trials, a.quick) == (
        None,
        None,
        30,
        False,
    )


def test_the_script_reads_myogas_ipsg_and_the_tolerances(load_script, capsys):
    script = load_script("inhibition_window")
    a = script.arguments(
        [
            *("--g-inh", "60", "--inh-reversal", "-90"),
            *("--rel-tol", "1e-5", "--delay-tol", "1e-4"),
        ]
    )
    assert (a.g_inh, a.inh_reversal) == (60.0, -90.0)
    assert (a.rel_tol, a.delay_tol) == (1e-5, 1e-4)
    for bad in ("--rel-tol", "--delay-tol"):
        with pytest.raises(SystemExit):
            script.arguments([bad, "0"])
        assert bad in capsys.readouterr().err


def test_the_scripts_reversal_reaches_the_ipsg(load_script):
    """A reversal further below rest inhibits more: a higher threshold."""
    script = load_script("inhibition_window")
    cell = script.cells(-68.0)["2-cpt, TwoCpt.m, KLT present"]

    def lowest(e_rev):
        args = (cell, 0.1, 60.0, 1e-2, 2e-3, None)
        return _parallel.map_tasks(
            lambda extra: script.edges(*args, *extra), [e_rev], workers=1
        )[0]

    default, as_default, myoga = lowest(()), lowest((-80.0,)), lowest((-90.0,))
    assert default == as_default  # the default is the published -80 mV
    assert myoga[3] > default[3] * 1.02
    # the window's centre moves further towards the second EPSG leading
    assert (myoga[0] + myoga[1]) / 2 < (default[0] + default[1]) / 2 < 0
