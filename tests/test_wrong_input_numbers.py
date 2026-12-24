"""Wrong input that gave a wrong number without an error (deep review B)."""

import re
from fractions import Fraction

import numpy as np
import pytest

from msoaxon import (
    Multi,
    Two,
    coincidence,
    initiation,
    measure,
    plotting,
    resonance,
    run,
    spiking,
    synaptic,
    two,
)

ITDS = [-0.1, 0.0, 0.1]


# B5
def test_itd_tuning_refuses_repeats_but_one():
    with pytest.raises(ValueError, match="bilateral_spike_probability"):
        coincidence.itd_tuning(Two(), ITDS, n_trials=1, repeats=4, workers=1)


def test_itd_tuning_with_repeats_one_is_the_default():
    kw = {"n_trials": 2, "workers": 1}
    one = coincidence.itd_tuning(Two(), ITDS, repeats=1, **kw)
    default = coincidence.itd_tuning(Two(), ITDS, **kw)
    np.testing.assert_array_equal(one.probability, default.probability)


# B6
@pytest.mark.parametrize("flag", ["klt_to_m", "soma_klt_to_m"])
@pytest.mark.parametrize("value", ["False", np.nan, None, 1, 0.0])
def test_a_swap_flag_must_be_a_bool(flag, value):
    with pytest.raises(ValueError, match=f"{flag} must be True or False"):
        two.get_params(-68.0, 3, 1, "active-full", **{flag: value})


@pytest.mark.parametrize("value", [True, False, np.True_, np.array(False)])
def test_a_swap_flag_may_be_a_bool_of_numpy(value):
    two.get_params(-68.0, 3, 1, "active-full", klt_to_m=value)


# B7
def test_count_spikes_refuses_traces_of_two_lengths():
    with pytest.raises(ValueError, match="one length"):
        spiking.count_spikes([0.0], [0.0, 11.0], 10.0)
    assert spiking.count_spikes([0.0, 0.0], [0.0, 11.0], 10.0) == 1


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_spike_counters_refuse_values_that_are_not_finite(bad):
    with pytest.raises(ValueError, match="criterion|factor"):
        spiking.count_spikes([0, 0], [0, 11], bad)
    with pytest.raises(ValueError, match="axon must be finite"):
        spiking.spike_indices([0.0, 0.0], [0.0, bad], 10.0)
    with pytest.raises(ValueError, match="criterion"):
        spiking.spiking(np.zeros((3, 2)), bad, "two")


def test_spiking_needs_the_columns_of_the_model():
    with pytest.raises(ValueError, match="at least 45 columns"):
        spiking.spiking(np.zeros((4, 44)), 10.0, "multi")
    assert spiking.spiking(np.zeros((4, 315)), 10.0, "multi").shape == (4, 45)


def test_spiking_subtracts_in_float():
    x = np.array([[10, 2], [10, 20]], dtype=np.uint8)
    want = spiking.spiking(x.astype(float), 5.0, "two")
    np.testing.assert_array_equal(spiking.spiking(x, 5.0, "two"), want)
    assert spiking.spike_indices(x[:, 0], x[:, 1], 5.0) == [1]
    assert want[1, 1] == 1 and want[0, 1] == 0


def test_count_rising_edges_takes_one_column():
    with pytest.raises(ValueError, match="1-dimensional"):
        spiking.count_rising_edges([[0, 0], [1, 1]])
    assert spiking.count_rising_edges([0, 1, 1, 0, 1]) == 2


# B8
def test_spike_sites_refuses_a_negative_lead():
    t, x = run(Multi(), "step", 5, 6, 5000, 10)
    assert initiation.spike_sites(t, x, lead=0.6)
    with pytest.raises(ValueError, match="lead must be >= 0"):
        initiation.spike_sites(t, x, lead=-0.2)
    initiation.spike_sites(t, x, lead=0.0)
    initiation.spike_sites(t, x, lead=float("inf"))


# B9
def test_a_threshold_curve_must_start_at_delay_zero():
    with pytest.raises(ValueError, match="start at 0"):
        coincidence.threshold_curve_width([-0.2, -0.1, 0.0], [1, 2, 3], 0.5)
    with pytest.raises(ValueError, match="start at 0"):
        coincidence.threshold_curve_width([0.1, 0.2, 0.3], [52, 60, 70], 0.1)
    with pytest.raises(ValueError, match="negative"):
        coincidence.threshold_curve_width([0, 0.1, 0.2], [1, 2, -3], 0.5)
    nan, inf = float("nan"), float("inf")
    assert coincidence.threshold_curve_width(
        [0, 0.1, 0.2], [80.0, 100.0, 140.0], 0.5
    ) == pytest.approx(0.3)
    coincidence.threshold_curve_width([0, 0.1, 0.2], [80.0, nan, inf], 0.5)


@pytest.mark.parametrize("p", [[-0.9, 1.0, 0.0], [0, 1.5, 0], [0, np.nan, 1]])
def test_tuning_summary_needs_probabilities(p):
    with pytest.raises(ValueError, match="p must be|finite"):
        measure.tuning_summary([-1, 0, 1], p)
    assert measure.tuning_summary([-1, 0, 1], [0.1, 1.0, 0.0]).peak == 1.0


# B10
def test_soma_voltage_refuses_times_outside_the_run():
    t, x = run(Two(), "step", 5, 6, 5000, 10, stop_on_spike=10.0)
    assert t[-1] < 6
    with pytest.raises(ValueError, match="only has"):
        measure.soma_voltage(t, x, -68, 5, 10, 0.1)
    with pytest.raises(ValueError, match="only has"):
        measure.soma_voltage(t, x, -68, -1, 2, 0.1)
    measure.soma_voltage(t, x, -68, 5, 5.2, 0.1)


def test_soma_voltage_leaves_t1_out_of_its_grid():
    t = np.array([0.0, 5.0, 5.001])
    x = np.zeros((3, 2))
    assert measure.soma_voltage(t, x, 0.0, 5.0, 5.001, 0.001).t.tolist() == [
        5.0
    ]


# B11
def test_interp_g_needs_increasing_times_of_one_length():
    t, g = np.array([0.0, 1.0, 2.0]), np.array([0.0, 4.0, 8.0])
    assert synaptic.interp_g(t, g, 1.0) == 4.0
    with pytest.raises(ValueError, match="increasing"):
        synaptic.interp_g(t[::-1], g[::-1], 1.0)
    with pytest.raises(ValueError, match="one value for each"):
        synaptic.interp_g(t, g[:2], 1.0)


def test_event_currents_needs_one_voltage_for_each_event():
    events = synaptic.event_arrays(
        (synaptic.Event(0.1, 1, 1.0), synaptic.Event(0.1, 2, 2.0))
    )
    ok = synaptic.event_currents(0.25, np.array([-65.0, -55.0]), events, 1.0)
    assert ok.shape == (2,)
    for v in (np.array([-65.0]), np.array([[-65.0], [-55.0]])):
        with pytest.raises(ValueError, match="one voltage for each event"):
            synaptic.event_currents(0.25, v, events, 1.0)


def test_threshold_residual_needs_one_shape():
    with pytest.raises(ValueError, match="one shape"):
        plotting.threshold_residual([10.0, 20.0], [11.0])
    np.testing.assert_allclose(
        plotting.threshold_residual([10.0, 20.0], [11.0, 18.0]), [10.0, -10.0]
    )


# B12
def test_a_response_the_solver_cannot_resolve_is_refused():
    cell = Two(model_type="passive")
    with pytest.raises(ValueError, match="of at least"):
        measure.passive_response(cell, amp=-1e-20)
    with pytest.raises(ValueError, match="of at least"):
        resonance.soma_impedance(cell, 400.0, amp=1e-20)
    assert measure.passive_response(cell, amp=-2.0).rin_steady == pytest.approx(
        10.0
    )
    assert abs(resonance.soma_impedance(cell, 400.0, amp=2.0)) > 4


def test_the_message_gives_the_amp_that_resolves():
    cell = Two(model_type="passive")
    with pytest.raises(ValueError, match="about [0-9.e-]+ pA") as info:
        measure.passive_response(cell, amp=-1e-8)
    least = float(str(info.value).split("about ")[1].split(" pA")[0])
    measure.passive_response(cell, amp=-2 * least)


# fable B8 and B9
def test_lowest_threshold_refuses_a_delay_tol_above_the_span():
    with pytest.raises(ValueError, match="delay_tol must not be above span"):
        coincidence.lowest_threshold(Two(), delay_tol=10.0)


def test_a_negative_seed_names_its_argument():
    with pytest.raises(ValueError, match="seed must be >= 0"):
        coincidence.spike_probability(Two(), [0.0], 1, seed=-1, workers=1)
    with pytest.raises(ValueError, match="rng must be >= 0"):
        synaptic.fibre_events(4, -1)
    synaptic.fibre_events(4, 1)


def test_a_synaptic_run_needs_a_t_end_it_can_make_a_table_of():
    with pytest.raises(ValueError, match="syn.t_end must be finite and >= 0"):
        run(Two(), "Synaptic", 5, 10, 1, 20, syn=synaptic.SynParams(t_end=-1.0))
    with pytest.raises(ValueError, match="syn.t_end"):
        synaptic.synaptic(synaptic.SynParams(t_end=float("nan")))


# the review of #419
@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
@pytest.mark.parametrize("f", [1.0, 20.0, 400.0, 2000.0])
def test_soma_impedance_is_judged_against_the_drift_at_each_frequency(cell, f):
    # the default Multi drifts: at 1e-20 pA it gave 2e19 MOhm at 20 Hz
    with pytest.raises(ValueError, match="of at least") as info:
        resonance.soma_impedance(cell, f, amp=1e-20)
    least = float(
        re.search(r"at least (?:about )?(\S+) pA", str(info.value))[1]
    )
    z = resonance.soma_impedance(cell, f, amp=least)  # the message's amp works
    assert abs(z) < 100


def test_soma_voltage_counts_its_grid_by_whole_steps():
    t = np.linspace(0.0, 10.0, 1001)
    x = np.zeros((1001, 2))
    assert len(measure.soma_voltage(t, x, 0.0, 5.0, 5.2, 0.01).t) == 20
    t3 = np.array([0.0, 0.1, 0.2, 0.3])
    got = measure.soma_voltage(t3, np.zeros((4, 2)), 0.0, 0.0, 0.4, 0.1)
    assert len(got.t) == 4  # the run ends at 0.3: the last point is 0.3
    assert len(measure.soma_voltage(t, x, 0.0, 5.0, 5.25, 0.1).t) == 3


def test_a_negative_random_in_names_its_argument():
    with pytest.raises(ValueError, match=r"syn.random_in must be >= 0"):
        synaptic.synaptic(synaptic.SynParams(t_end=10.0, random_in=-1))


def test_the_amp_that_a_silent_response_asks_for_is_enough_at_12_khz():
    # a half-wave sine has half its peak at its frequency
    with pytest.raises(ValueError, match="Use an amp of at least") as e:
        resonance.soma_impedance(Multi(), 12000.0, amp=1e-20)
    amp = float(str(e.value).split("at least ")[1].split()[0])
    assert abs(resonance.soma_impedance(Multi(), 12000.0, amp=amp)) > 0.1


def test_a_float32_grid_does_not_run_past_the_run():
    t = np.linspace(0.0, 5.19, 100)
    x = np.zeros((100, 1))
    grid = measure.soma_voltage(t, x, 0.0, *np.float32([5.0, 5.2, 0.01]))
    assert len(grid.t) == 20
    assert grid.t.dtype == np.float64
    assert abs(grid.t[-1] - 5.19) < 1e-9
    t = np.array([0.0, 0.99])
    x = np.zeros((2, 1))
    for step in (np.float32(0.01), np.array(0.01, np.float32), 0.01):
        grid = measure.soma_voltage(t, x, 0.0, 0, np.float32(1.0), step)
        assert len(grid.t) == 100
    with pytest.raises(TypeError, match="^t0 must be a number, not a bool"):
        measure.soma_voltage(t, x, 0.0, False, 1, 0.01)
    with pytest.raises(TypeError, match="^dt must be a number.*is not taken"):
        measure.soma_voltage(t, x, 0.0, 0, 1, Fraction(1, 100))
