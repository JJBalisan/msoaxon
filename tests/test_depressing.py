"""Short-term depression of one input's events: inputs that tire (#636).

trains.depressing_events is the synapse with one exponential recovery of
Rudnicki and Hemmert 2017 (their equation 2,
https://doi.org/10.3389/fncom.2017.00016), which Brughera et al 2021 use
for the inputs of their model MSO neuron
(https://doi.org/10.1007/s10162-021-00797-0).
"""

import math

import numpy as np
import pytest
from test_trains import check_examples

import msoaxon
from msoaxon import Two, synaptic, trains

# Brughera et al 2021, Table 1, the model MSO neuron: each event uses
# 0.15 of what is there, which comes back with 25 ms; 36 nS when rested.
U, RECOVERY_MS, G = 0.15, 25.0, 36.0


def paper(times, g, u, recovery_ms):
    """Equation 2 of Rudnicki and Hemmert 2017, written as the paper has it.

    g[n+1] = g[n] (1 - u) exp(-dt / tau) + w (1 - exp(-dt / tau)), and
    g[0] = w / (1 - u), so that the first event has the peak w.
    """
    out, last = [], g / (1 - u)
    for n, t in enumerate(times):
        decay = math.exp(-(t - times[n - 1]) / recovery_ms) if n else 1.0
        last = last * (1 - u) * decay + g * (1 - decay)
        out.append(last)
    return out


def peaks(events):
    return [event.g for event in events]


def test_the_events_are_the_paper_s_equation():
    times = [5.0, 7.5, 8.0, 30.0, 31.0, 200.0]
    events = trains.depressing_events(times, G, U, RECOVERY_MS)
    assert [event.t for event in events] == times
    assert peaks(events) == pytest.approx(
        paper(times, G, U, RECOVERY_MS), rel=1e-13
    )


@pytest.mark.parametrize("freq_hz", [50.0, 200.0, 600.0])
@pytest.mark.parametrize("u", [0.15, 0.5])
def test_a_train_at_one_rate_reaches_the_steady_level(freq_hz, u):
    # The fixed point of equation 2 for events dt apart:
    # g = w (1 - e) / (1 - (1 - u) e), with e = exp(-dt / tau).
    dt = 1000.0 / freq_hz
    decay = math.exp(-dt / RECOVERY_MS)
    steady = G * (1 - decay) / (1 - (1 - u) * decay)
    times = 5.0 + dt * np.arange(400)
    got = peaks(trains.depressing_events(times, G, u, RECOVERY_MS))
    assert got[0] == G
    assert all(a > b for a, b in zip(got[:5], got[1:6], strict=True))
    assert got[-1] == pytest.approx(steady, rel=1e-12)
    assert steady < G


@pytest.mark.parametrize(("pause_ms", "stated"), [(25.0, 0.63), (75.0, 0.95)])
def test_the_recovery_brughera_2021_states(pause_ms, stated):
    # Brughera et al 2021, Methods, "Model SBCs": "This 25-ms time
    # constant of exponential recovery yields 63% recovery at 25 ms, and
    # 95% recovery at 75 ms." With their u of the inputs to a bushy cell.
    u = 0.5
    first, second = peaks(
        trains.depressing_events([5.0, 5.0 + pause_ms], G, u, recovery_ms=25.0)
    )
    lost = first * u  # what the first event took
    recovered = 1 - (first - second) / lost
    # the model gives 0.6321 and 0.9502: 0.34 % and 0.02 % from the paper
    assert recovered == pytest.approx(stated, rel=0.05)
    assert recovered == pytest.approx(-math.expm1(-pause_ms / 25.0), rel=1e-12)


def test_a_pause_brings_the_input_back():
    train = list(5.0 + 2.0 * np.arange(200))
    tired = peaks(trains.depressing_events(train, G, U, RECOVERY_MS))[-1]
    assert tired < 0.5 * G
    after = {}
    for pause_ms in (25.0, 100.0, 2000.0):
        times = [*train, train[-1] + pause_ms]
        after[pause_ms] = peaks(
            trains.depressing_events(times, G, U, RECOVERY_MS)
        )[-1]
    assert tired < after[25.0] < after[100.0] < after[2000.0] <= G
    assert after[2000.0] == pytest.approx(G, rel=1e-12)
    # one recovery time constant closes 1 - 1/e of the gap to the full
    # peak, from where the last event left the input
    left = tired * (1 - U)
    assert after[25.0] == pytest.approx(G - (G - left) / math.e, rel=1e-12)


def test_a_train_of_one_event_is_unchanged():
    (event,) = trains.depressing_events([5.0], G, U, RECOVERY_MS)
    assert event == synaptic.Event(5.0, 1, G)
    (event,) = trains.depressing_events(
        [7.0], 3.0, 1.0, 0.1, node=2, tau=(0.3, 1.5), e_rev=-80.0
    )
    assert event == synaptic.Event(7.0, 2, 3.0, (0.3, 1.5), -80.0)


def test_an_input_that_uses_nothing_does_not_tire():
    times = [5.0, 5.1, 5.2, 9.0]
    events = trains.depressing_events(times, G, 0.0, RECOVERY_MS)
    assert events == tuple(synaptic.Event(t, 1, G) for t in times)


def test_an_input_that_uses_all_starts_again_from_nothing():
    got = peaks(trains.depressing_events([5.0, 5.0, 30.0], G, 1.0, 25.0))
    assert got == pytest.approx([G, 0.0, G * (1 - 1 / math.e)], rel=1e-12)


def test_events_out_of_order_keep_their_place():
    rng = np.random.default_rng(636)
    times = list(rng.uniform(0.0, 200.0, 50))
    in_order = sorted(times)
    by_time = dict(
        zip(
            in_order,
            peaks(trains.depressing_events(in_order, G, U, RECOVERY_MS)),
            strict=True,
        )
    )
    events = trains.depressing_events(times, G, U, RECOVERY_MS)
    assert [event.t for event in events] == times
    assert peaks(events) == [by_time[t] for t in times]
    assert peaks(events)[times.index(in_order[0])] == G


def test_events_at_one_time_tire_each_other():
    # no time to recover: the second has 1 - u of the first, as the
    # equation says for dt = 0, and the first given is the first
    got = peaks(
        trains.depressing_events([5.0, 9.0, 5.0, 5.0], G, U, RECOVERY_MS)
    )
    assert got[0] == G
    assert got[2] == pytest.approx(G * (1 - U), rel=1e-15)
    assert got[3] == pytest.approx(G * (1 - U) ** 2, rel=1e-15)
    assert got[1] == pytest.approx(
        paper([5.0, 5.0, 5.0, 9.0], G, U, RECOVERY_MS)[-1], rel=1e-13
    )


@pytest.mark.parametrize("times", [[], (), np.array([])])
def test_no_time_gives_no_event(times):
    assert trains.depressing_events(times, G, U, RECOVERY_MS) == ()


def test_an_input_of_0_ns_stays_at_0():
    events = trains.depressing_events([5.0, 6.0, 7.0], 0.0, U, RECOVERY_MS)
    assert peaks(events) == [0.0, 0.0, 0.0]
    assert all(type(event.g) is float for event in events)


def test_the_result_is_plain_events():
    events = trains.depressing_events(
        np.array([5, 6], dtype=np.int64), np.float32(2.0), U, RECOVERY_MS
    )
    for event in events:
        assert type(event) is synaptic.Event
        assert type(event.t) is float and type(event.g) is float
        assert event.tau is synaptic.EPSG_TAU
    train = trains.Train("fibre", "input", [5.0, 6.0])
    assert (
        trains.depressing_events(train.times_ms, 2.0, U, RECOVERY_MS) == events
    )


@pytest.mark.parametrize(
    ("change", "error", "match"),
    [
        ({"g": -1.0}, ValueError, "g must be"),
        ({"g": math.nan}, ValueError, "g must be finite"),
        ({"g": True}, TypeError, "g"),
        ({"u": -0.01}, ValueError, "u must be from 0 to 1"),
        ({"u": 1.01}, ValueError, "u must be from 0 to 1"),
        ({"u": math.nan}, ValueError, "u must be finite"),
        ({"u": False}, TypeError, "u"),
        ({"recovery_ms": 0.0}, ValueError, "recovery_ms must be above 0"),
        ({"recovery_ms": -25.0}, ValueError, "recovery_ms must be above 0"),
        ({"recovery_ms": math.inf}, ValueError, "recovery_ms must be finite"),
        ({"times_ms": [5.0, -1.0]}, ValueError, "times_ms must be 0 or more"),
        ({"times_ms": [5.0, math.nan]}, ValueError, "times_ms"),
        ({"times_ms": [5.0, math.inf]}, ValueError, "times_ms"),
        ({"times_ms": [[5.0, 6.0]]}, ValueError, "one-dimensional"),
        ({"times_ms": 5.0}, ValueError, "one-dimensional"),
        ({"times_ms": [5.0, True]}, TypeError, "times_ms"),
        ({"times_ms": "5.0"}, TypeError, "times_ms"),
        ({"node": 1.5}, ValueError, "node"),
        ({"tau": (0.5, 0.2)}, ValueError, "tau"),
        ({"e_rev": math.nan}, ValueError, "e_rev must be finite"),
    ],
)
def test_what_is_refused(change, error, match):
    given = {
        "times_ms": [5.0, 6.0],
        "g": G,
        "u": U,
        "recovery_ms": RECOVERY_MS,
    } | change
    with pytest.raises(error, match=match):
        trains.depressing_events(**given)


def test_u_and_the_recovery_have_no_default():
    with pytest.raises(TypeError):
        trains.depressing_events([5.0], G)
    with pytest.raises(TypeError):
        trains.depressing_events([5.0], G, U)


def test_a_run_takes_the_events_as_any_others():
    # the engine sees events only: the same events written by hand give
    # the same bits, and the tired input gives another run than the fresh
    times = [5.0, 7.0, 9.0, 11.0]
    depressed = trains.depressing_events(times, 120.0, 0.5, RECOVERY_MS)
    by_hand = tuple(synaptic.Event(e.t, e.node, e.g) for e in depressed)
    fresh = tuple(synaptic.Event(t, 1, 120.0) for t in times)

    def run(events):
        syn = msoaxon.SynParams(t_end=20.0, events=events)
        return msoaxon.run(Two(), "Events", 0, 0, 1.0, 20, syn=syn)

    t, x = run(depressed)
    t_hand, x_hand = run(by_hand)
    assert np.array_equal(t, t_hand) and np.array_equal(x, x_hand)
    spikes = len(trains.crossing_times(t, x, site=2))
    t_fresh, x_fresh = run(fresh)
    assert spikes < len(trains.crossing_times(t_fresh, x_fresh, site=2))


@pytest.mark.repository("docs/")
def test_the_page_s_example_prints_what_the_page_shows(tmp_path, monkeypatch):
    check_examples(
        "Short-term depression: inputs that tire", tmp_path, monkeypatch
    )
