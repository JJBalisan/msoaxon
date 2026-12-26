"""StimulusWarning: no input, or another than the arguments say (B5).

The quirks are MATLAB's and stay, so the results do not change: a run that
meets one only warns, once per call site.
"""

import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    SynParams,
    Two,
    _common,
    _parallel,
    multi,
    threshold,
    two,
)

TAU = (0.1, 0.3)
F0 = SynParams(sine_freq=0.0, t_end=12.0)


def caught(fn, action="always"):
    """Returns the StimulusWarnings fn() issues under `action`."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("ignore")
        warnings.simplefilter(action, msoaxon.StimulusWarning)
        fn()
    return record


@pytest.mark.parametrize(
    ("cell", "args", "kw", "says"),
    [
        (Multi(), ("EPSG", 5, 5, 100.0, 10), {}, "gives no input"),
        (Multi(), ("EPSG", 5, 5.05, 100.0, 10), {}, "removes 94.6%"),
        (Multi(), ("EPSG", 5, 5.6, 100.0, 10), {}, "removes 7.7%"),
        (
            Multi(),
            ("EPSG", 5, 6, 100.0, 10),
            {"syn": SynParams(t_end=10.0, epsg_tau=(0.1, 0.3))},
            "removes 5.3%",
        ),
        (Multi(), ("ramp", 1, 3, 8000.0, 10), {}, "ramp gives no input"),
        (Multi(), ("ramp", 3, 7, 8000.0, 10), {}, "jumps on to 50% of amp"),
        (Two(), ("ramp2", 10, 11, 3000.0, 15), {}, "reaches amp at 6 ms"),
        (Two(), ("ramp2", 3, 4, 3000.0, 15), {}, "reaches amp at 6 ms"),
        (Multi(), ("sine", 5, 10, 3000.0, 12), {"syn": F0}, "f = 0"),
        (Two(), ("sine", 5, 10, 3000.0, 12), {"syn": F0}, "f = 0"),
    ],
)
def test_each_quirk_warns_once_at_its_caller(cell, args, kw, says):
    (w,) = caught(lambda: msoaxon.run(cell, *args, **kw))
    assert w.filename == __file__
    assert says in str(w.message)


@pytest.mark.parametrize(
    ("cell", "args"),
    [
        (Multi(), ("EPSG", 5, 10, 100.0, 10)),
        (Multi(), ("EPSG", 1, 2, 1.0, 3)),  # removes 0.86%
        (Multi(), ("EPSG", 5, float("inf"), 100.0, 10)),
        (Two(), ("EPSG", 5, 5, 100.0, 10)),  # two_cpt ignores stop
        (Multi(), ("EPSGpair", 5, 5, 100.0, 10)),  # onsets, never cut
        (Multi(), ("ramp", 5, 7, 8000.0, 10)),
        (Two(), ("ramp", 1, 3, 8000.0, 10)),
        (Two(), ("ramp2", 5, 6, 3000.0, 15)),
        (Multi(), ("ramp2", 10, 11, 3000.0, 15)),
        (Multi(), ("sine", 5, 10, 3000.0, 12)),
    ],
)
def test_a_stimulus_that_does_what_it_says_does_not_warn(cell, args):
    assert not caught(lambda: msoaxon.run(cell, *args))


def test_the_cut_warns_when_it_removes_more_than_1_percent():
    tau = msoaxon.synaptic.EPSG_TAU
    keeps = _common._epsg_keeps(tau)
    assert _common.epsg_after(keeps, tau) == pytest.approx(0.01, rel=1e-9)
    assert keeps == pytest.approx(0.97357, abs=1e-5)
    assert _common.epsg_after(0.0, tau) == 1.0
    assert _common.stimulus_quirk("multi", "EPSG", 5.0, 5.97, SynParams())
    assert not _common.stimulus_quirk("multi", "EPSG", 5.0, 5.98, SynParams())


def test_a_loop_of_runs_warns_once():
    record = caught(
        lambda: [
            msoaxon.run(Multi(), "EPSG", 5, 5, a, 10) for a in (1.0, 2.0, 3.0)
        ],
        action="default",
    )
    assert len(record) == 1


def _cut_peak(amp):
    _, x = msoaxon.run(Multi(), "EPSG", 5.0, 5.2, amp, 8.0)
    return float(x[:, 0].max())


@pytest.mark.parametrize("workers", [1, 2])
def test_tasks_in_workers_warn_once_in_the_parent(workers):
    record = caught(
        lambda: _parallel.map_tasks(
            _cut_peak, [10.0, 20.0, 30.0], workers=workers
        ),
        action="default",
    )
    assert len(record) == 1
    assert record[0].filename == __file__


@pytest.mark.parametrize("workers", [1, 2])
def test_as_an_error_it_raises_from_map_tasks(workers):
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.StimulusWarning)
        with pytest.raises(msoaxon.StimulusWarning, match="removes"):
            _parallel.map_tasks(_cut_peak, [10.0, 20.0], workers=workers)


def test_the_models_called_directly_warn_at_their_caller():
    (w,) = caught(
        lambda: multi.mso_axon(
            "ramp", 3.0, 7.0, 8000.0, 3, "active-full", 10.0, -68.0, 1
        )
    )
    assert w.filename == __file__
    (w,) = caught(
        lambda: two.two_cpt(
            "ramp2", 10.0, 11.0, 3000.0, 3, "active-full", 15.0, -68.0, 1
        )
    )
    assert w.filename == __file__


@pytest.mark.parametrize("stim", ["ramp", "ramp2", "sine", "EPSG"])
def test_the_threshold_sweeps_do_not_warn(stim):
    """Their ramps start at 5 ms, f is 100 Hz and up, the EPSG is whole."""
    assert not caught(
        lambda: threshold.halving_threshold(
            stim, 1, 3, 10.0, 20000.0, zoom=1000.0, workers=1
        )
    )


def test_the_results_do_not_change():
    """The quirk stays: the ramp from 3 ms jumps on at 5 ms."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.StimulusWarning)
        t, x = msoaxon.run(Multi(), "ramp", 3.0, 7.0, 8000.0, 10.0)
        t_flat, flat = msoaxon.run(Multi(), "ramp", 1.0, 3.0, 8000.0, 10.0)
        tn, none = msoaxon.run(Multi(), "step", 1.0, 3.0, 0.0, 10.0)
    before = t < 5.0  # no input yet: the soma as with none
    assert np.allclose(x[before, 0], np.interp(t[before], tn, none[:, 0]))
    assert x[t > 5.0, 0].max() > none[:, 0].max() + 5.0  # on from 5 ms
    # the flat ramp is a run with no input, with its own solver steps
    assert np.allclose(flat[:, 0], np.interp(t_flat, tn, none[:, 0]))


def test_the_warning_is_re_exported_and_reaches_pool_workers():
    assert msoaxon.StimulusWarning is _common.StimulusWarning
    assert "StimulusWarning" in msoaxon.__all__
    assert msoaxon.StimulusWarning in _parallel._OURS


@pytest.mark.parametrize("tau", [(0.1, 0.18), TAU, (0.2, 0.21), (0.3, 0.2999)])
def test_the_recommended_stop_does_not_warn(tau):
    syn = SynParams(epsg_tau=tau)
    text = _common.stimulus_quirk("multi", "EPSG", 5.0, 5.0, syn)
    least = float(text.split("at least ")[1].split(" ms")[0])
    assert least < 1.1 * _common._epsg_keeps(tau)
    for start in (0.0, 5.0, 7.3):
        stop = start + least
        assert _common.stimulus_quirk("multi", "EPSG", start, stop, syn) is None


def test_it_follows_neither_errstate_nor_the_type_of_the_times():
    syn = SynParams(epsg_tau=TAU)
    with np.errstate(all="raise"):
        assert (
            _common.stimulus_quirk("multi", "EPSG", 5, 1000, SynParams())
            is None
        )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        text = _common.stimulus_quirk(
            "multi", "EPSG", np.uint64(5), np.uint64(6), syn
        )
    assert "removes 5.3%" in text


@pytest.mark.parametrize("tau", [(0.12, 0.1), (0.1, 0.12), (0.3, 0.1)])
def test_a_long_epsg_keeps_nothing_after_it(tau):
    assert _common.epsg_after(0.0, tau) == pytest.approx(1.0, rel=1e-12)
    assert _common.epsg_after(1e4, tau) == 0.0
    assert _common.epsg_after(0.4, tau) == _common.epsg_after(0.4, tau[::-1])


# an input away from the soma in the 45-compartment model (#441)

AIS = 20.734511513692635 / 8750.0  # compartment 3's area over the soma's
T8 = SynParams(t_end=8.0)


@pytest.mark.parametrize(
    ("stim", "k", "says"),
    [
        ("step", 3, "the step enters the soma, not compartment 3"),
        ("ramp", 3, "the ramp puts 0.00237 times amp into compartment 3"),
        ("ramp2", 3, "(amp / 422)"),
        ("sine", 3, "Multiply amp by 422 for amp pA there"),
        ("sine", 5, "(amp / 4220)"),  # a node of Ranvier
        ("Synaptic", 3, "Multiply SynParams' gE by 422"),
        ("SynapticPair", 3, "is 0.00237 times the one SynParams gives"),
    ],
)
def test_a_current_away_from_the_soma_warns_with_the_factor(stim, k, says):
    (w,) = caught(
        lambda: msoaxon.run(Multi(), stim, 5, 7, 100.0, 8, input_node=k, syn=T8)
    )
    assert w.filename == __file__
    assert says in str(w.message)


@pytest.mark.parametrize(
    ("cell", "stim", "k"),
    [
        (Multi(), "EPSG", 3),
        (Multi(), "EPSGpair", 3),
        (Multi(), "Events", 3),  # each event has its own compartment
        *[(Multi(), stim, 1) for stim in ("step", *_common.SOMA_SCALED)],
        *[(Two(), stim, 2) for stim in ("step", "ramp", "sine", "Synaptic")],
        (Two(), "EPSG", 3),
    ],
)
def test_an_input_that_enters_where_it_says_does_not_warn(cell, stim, k):
    syn = SynParams(t_end=8.0, events=(msoaxon.Event(5.0, 3, 10.0),))
    amp = 1.0 if stim == "Events" else 100.0
    assert not caught(
        lambda: msoaxon.run(cell, stim, 5, 7, amp, 8, input_node=k, syn=syn)
    )


def _charge(stim, k, amp):
    """The charge [pA ms] a passive cell holds 0.02 ms after the start."""
    cell, morph = Multi(model_type="passive"), multi.LUMPED
    at = (5.0, 5.01), 5.02
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.StimulusWarning)
        _, x = msoaxon.run(
            cell, stim, *at[0], amp, at[1], input_node=k, max_step=0.001
        )
        _, x0 = msoaxon.run(
            cell, stim, *at[0], 0.0, at[1], input_node=k, max_step=0.001
        )
    return float(np.sum(morph.cap * morph.sa * (x[-1, :45] - x0[-1, :45])))


def test_the_factor_in_the_text_is_the_one_the_cell_gets():
    """A ramp2 of 0.01 ms, held: 1000 pA for 0.015 ms, less a little leak."""
    whole = _charge("ramp2", 1, 1000.0)
    assert whole == pytest.approx(15.0, rel=0.03)
    assert _charge("ramp2", 3, 1000.0) == pytest.approx(AIS * whole, rel=0.03)
    # and the amplitude the text recommends gives the whole current there
    text = _common.site_quirk("ramp2", 3, AIS)
    times = float(text.split("Multiply amp by ")[1].split(" ")[0])
    assert times == pytest.approx(1 / AIS, rel=1e-3)
    assert _charge("ramp2", 3, 1000.0 * times) == pytest.approx(whole, rel=0.03)


def test_a_step_away_from_the_soma_is_the_step_into_the_soma():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.StimulusWarning)
        t3, x3 = msoaxon.run(Multi(), "step", 1, 3, 500.0, 5, input_node=3)
    t1, x1 = msoaxon.run(Multi(), "step", 1, 3, 500.0, 5)
    assert np.array_equal(t3, t1)
    assert np.array_equal(x3, x1)


def test_the_site_and_the_timing_are_both_told():
    (w,) = caught(
        lambda: msoaxon.run(Multi(), "ramp", 3, 7, 8000.0, 10, input_node=3)
    )
    text = str(w.message)
    assert "jumps on to 50% of amp" in text
    assert "Also: the ramp puts 0.00237 times amp" in text


def test_the_factor_is_that_of_the_cells_own_morphology():
    morph = multi.with_dendrites()
    k = int(morph.lateral[0])
    share = float(morph.sa[k - 1] / morph.sa[0])
    cell = Multi(morph=morph, membrane={"rebalance_rest": True})
    (w,) = caught(
        lambda: msoaxon.run(cell, "sine", 5, 7, 100.0, 8, input_node=k)
    )
    assert f"puts {share:.4g} times amp into compartment {k}" in str(w.message)
    assert _common.site_quirk("sine", k, 1.0) is None  # an equal area


@pytest.mark.parametrize(
    ("stim", "times", "syn"),
    [
        ("ramp", (1.0, 3.0), SynParams()),
        ("sine", (5.0, 8.0), SynParams(sine_freq=0.0)),
    ],
)
def test_no_input_is_not_also_said_to_deliver_a_share(stim, times, syn):
    """Review of #452: "gives no input" and "puts 0.00237 times amp"."""
    text = _common.stimulus_quirk("multi", stim, *times, syn, 3, 1 / 422)
    assert "gives no input" in text
    assert " Also, once it gives an input: the " in text
    assert " Also: " not in text


def test_the_zero_frequency_text_has_the_formula_of_the_docs():
    """t is in ms and f in Hz, so the wave has a / 1000 (review of #452)."""
    text = _common.stimulus_quirk(
        "two", "sine", 5.0, 8.0, SynParams(sine_freq=0.0)
    )
    assert "sin(2 pi f (t - start) / 1000) with t in ms" in text
