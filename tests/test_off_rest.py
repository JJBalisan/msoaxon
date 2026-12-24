"""A Multi that starts away from its rest: its start-up spike and its peak.

Without rebalance_rest a Multi with another v0 than -68 mV drifts back first
(NotAtRestWarning), and from about -62 mV up that start fires a spike in the
far axon. Two results were misleading (#430). The check for "fires with no
input" looked only at the cell's node, where that spike is 5 mV high, so a
search answered for the cell as the spike left it. And ap_amplitude measured
peak_above_rest from v0, which the soma has left when the step starts.

What crosses the criterion early is set by _solve.start_up_spike (first
review of #468): a compartment that has risen above its own start, and above
the soma by more than it stood above it at the start, both by more than the
criterion. A cell at rest with its far axon above its soma, and one whose
soma only falls, are searched as before.
"""

import numpy as np
import pytest

from msoaxon import (
    Multi,
    Two,
    _bisect,
    _dispatch,
    _solve,
    coincidence,
    models,
    multi,
    resonance,
    run,
    somatic,
    synaptic,
)

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")

OFF = Multi(v0=-60.0)  # fires in the far axon at its start
REST = {"rebalance_rest": True}
SEARCHES = {
    "coincident_threshold": lambda c: coincidence.coincident_threshold(c, 0.0),
    "coincident_threshold_curve": lambda c: (
        coincidence.coincident_threshold_curve(c, [0.0, 0.1], workers=1)
    ),
    "lowest_threshold": coincidence.lowest_threshold,
    "coincidence_window": lambda c: coincidence.coincidence_window(c, 0.03),
    "rheobase_current": somatic.rheobase_current,
    "sine_threshold_current": lambda c: resonance.sine_threshold_current(
        c, 300.0
    ),
    "epsg_train_threshold_conductance": lambda c: (
        resonance.epsg_train_threshold_conductance(c, 300.0)
    ),
}


def highest(cell, t_end=5.0):
    """The largest compartment - soma of a run with no input, and where."""
    t, x = run(cell, "step", t_end, t_end, 0.0, t_end)
    above = (x[:, :45] - x[:, :1]).max(axis=0)
    return above.max(), int(above.argmax()) + 1


# --- the start-up spike -------------------------------------------------------


def test_the_start_of_the_cell_of_the_issue_fires_far_from_its_node():
    peak, where = highest(OFF)
    assert where == 45
    assert peak > 100.0
    t, x = run(OFF, "step", 5.0, 5.0, 0.0, 5.0)
    assert (x[:, OFF.node - 1] - x[:, 0]).max() < 5.0  # under the criterion


def test_the_call_of_the_issue_is_refused_and_says_where_the_cell_fires():
    with pytest.raises(_bisect.FiresWithoutInputError) as e:
        coincidence.coincident_threshold(OFF, 0.0)
    text = str(e.value)
    assert text.startswith(
        "coincidence.coincident_threshold(Multi(v0=-60.0, node=3), delay=0.0): "
        "the cell fires with no input: before the input starts, at t = 5 ms, "
        "compartment 45 has already crossed the criterion"
        ". At t = 0.395 ms it stood 111.4 mV "
        "above its own starting voltage, and its voltage less the soma's had "
        "grown by 116.2 mV since the start (the criterion is 10 mV, and both "
        "are above it; at the cell's node, where a spike is looked for, "
        "axon - soma reached only 4.81 mV), so there is no smallest input "
        "that fires."
    )
    # what the text says was measured, in a run with no input
    t, x = run(OFF, "step", 5.0, 5.0, 0.0, 5.0)
    i = int(np.abs(t - 0.395).argmin())
    assert x[i, 44] - x[0, 44] == pytest.approx(111.4, abs=0.5)
    grown = (x[i, 44] - x[i, 0]) - (x[0, 44] - x[0, 0])
    assert grown == pytest.approx(116.2, abs=0.5)
    assert 'Multi(membrane={..., "rebalance_rest": True})' in text


@pytest.mark.parametrize("name", SEARCHES)
def test_every_search_refuses_a_cell_that_fires_at_its_start(name):
    with pytest.raises(
        _bisect.FiresWithoutInputError,
        match=r"compartment 45 has already crossed the criterion"
        r"\. At t = 0\.39\d ms it stood",
    ):
        SEARCHES[name](OFF)


def test_a_spike_at_the_node_keeps_its_message():
    with pytest.raises(
        _bisect.FiresWithoutInputError,
        match=r"axon - soma has already reached 101\.\d mV \(the criterion",
    ):
        coincidence.coincident_threshold(Multi(v0=-60.0, node=9), 0.0)


@pytest.mark.parametrize(
    "cell",
    [
        Multi(),
        Multi(node=9),
        Multi(node=45),
        Multi(model_type="active-KLT"),
        Multi(v0=-60.0, membrane=REST),
        Multi(membrane={"soma_klt_scale": 0.5}),
    ],
    ids=["default", "node-9", "node-45", "KLT", "rebalanced", "less-KLT"],
)
def test_a_cell_at_rest_is_far_below_any_criterion_everywhere(cell):
    # 0.05 mV: no compartment of a cell at rest comes near a criterion
    assert highest(cell)[0] < 0.05
    assert highest(cell, 20.0)[0] < 0.05
    coincidence.coincident_threshold(cell, 0.0)  # is not refused


def test_a_start_that_drifts_without_a_spike_is_still_searched():
    cell = Multi(v0=-63.0)  # the far axon rises 6.9 mV, and no further
    peak, where = highest(cell)
    assert where == 45
    assert 5.0 < peak < 10.0
    assert coincidence.coincident_threshold(cell, 0.0) == pytest.approx(
        47.166, abs=0.01
    )
    # the compartment itself rises 2.03 mV: a criterion of 6 mV, below its
    # 6.9 mV over the soma, is searched (the soma fell the rest), as before
    # #430
    assert coincidence.coincident_threshold(
        cell, 0.0, criterion=6.0
    ) == pytest.approx(45.7318, abs=1e-3)
    # a criterion below the compartment's own rise refuses it: 1.5 mV is
    # what such a search takes for a spike
    with pytest.raises(
        _bisect.FiresWithoutInputError,
        match=r"compartment 45 has already crossed the criterion"
        r"\. At t = 0\.6\d* ms it stood "
        r"2\.03\d* mV above its own starting voltage",
    ):
        coincidence.coincident_threshold(cell, 0.0, criterion=1.5)


# first review of #468, 1: a cell at rest with its far axon above its soma
AT_REST = Multi(v0=-80.0, membrane=REST)


def test_a_cell_at_rest_whose_axon_rests_above_its_soma_is_searched():
    t, x = run(AT_REST, "step", 5.0, 5.0, 0.0, 5.0)
    assert np.ptp(x[:, :45], axis=0).max() < 1e-9  # nothing moves
    assert highest(AT_REST)[0] == pytest.approx(11.82, abs=0.01)  # above 10
    assert coincidence.coincident_threshold(AT_REST, 0.0) == pytest.approx(
        60.010776, abs=1e-5
    )
    assert somatic.rheobase_current(AT_REST) == pytest.approx(
        3825.162, abs=1e-2
    )
    window = coincidence.coincidence_window(AT_REST, 0.03)
    assert window.width == pytest.approx(0.301650, abs=1e-5)


@pytest.mark.parametrize(
    ("v0", "criterion", "offset", "value"),
    [(-75.0, 6.0, 6.899, 50.052877), (-70.0, 1.0, 1.972, 35.559509)],
)
def test_a_cell_at_rest_is_searched_at_a_criterion_below_its_offset(
    v0, criterion, offset, value
):
    cell = Multi(v0=v0, membrane=REST)
    assert highest(cell)[0] == pytest.approx(offset, abs=2e-3)
    assert coincidence.coincident_threshold(
        cell, 0.0, criterion=criterion
    ) == pytest.approx(value, abs=1e-5)


# first review of #468, 2: a soma that only falls
@pytest.mark.parametrize(
    ("cell", "criterion", "gap", "value"),
    [
        (
            Multi(v0=-60.0, membrane={"klt_to_leak": "chord"}),
            10.0,
            13.96,
            107.090859,
        ),
        (Multi(membrane={"soma_klt_scale": 10.0}), 10.0, 14.13, 103.428830),
        (Multi(membrane={"soma_klt_scale": 2.0}), 3.0, 3.258, 52.710650),
        (Multi(v0=-66.0), 1.0, 1.177, 33.440037),
    ],
    ids=["chord", "KLT-x10", "KLT-x2", "at-66"],
)
def test_a_soma_that_only_falls_is_no_spike(cell, criterion, gap, value):
    t, x = run(cell, "step", 5.0, 5.0, 0.0, 5.0)
    v = x[:, :45]
    assert highest(cell)[0] == pytest.approx(gap, abs=0.01)  # above criterion
    assert (v - v[0]).max() < 0.03  # but no compartment rose
    assert coincidence.coincident_threshold(
        cell, 0.0, criterion=criterion
    ) == pytest.approx(value, abs=1e-5)


def test_the_cells_of_the_table_are_still_refused():
    for v0 in (-55.0, -60.0, -62.0):
        with pytest.raises(
            _bisect.FiresWithoutInputError, match="compartment 45"
        ):
            coincidence.coincident_threshold(Multi(v0=v0), 0.0)
        with pytest.raises(
            _bisect.FiresWithoutInputError, match="compartment 45"
        ):
            somatic.rheobase_current(Multi(v0=v0))


@pytest.mark.filterwarnings("ignore:node 3 is the proximal AIS:UserWarning")
def test_the_settling_of_a_cell_built_at_rest_counts_below_a_tenth_of_a_mv():
    """The rule's reach at very small criteria: say it, do not hide it."""
    cell = Multi(morph=multi.with_axon(ais_start=20.0))
    with pytest.raises(
        _bisect.FiresWithoutInputError,
        match=r"compartment 4 has already crossed the criterion"
        r"\. .* grown by 0\.0718\d* mV",
    ):
        coincidence.coincident_threshold(cell, 0.0, criterion=0.06)
    assert coincidence.coincident_threshold(
        cell, 0.0, criterion=0.08
    ) == pytest.approx(10.799955, abs=1e-5)
    assert coincidence.coincident_threshold(
        Multi(), 0.0, criterion=0.05
    ) == pytest.approx(9.111915, abs=1e-5)


# first review of #468, 3: an event of no conductance is no input
def pair(on=5.0, g=1.0):
    return (synaptic.Event(on, 1, g), synaptic.Event(on + 0.1, 1, g))


@pytest.mark.parametrize("on", [0.0, 0.01, 0.1, 1.0])
def test_an_event_of_no_conductance_does_not_hide_the_start(on):
    padded = (synaptic.Event(on, 1, 0.0), *pair())
    with pytest.raises(
        _bisect.FiresWithoutInputError,
        match=r"before the input starts, at t = 5 ms, compartment 45 has",
    ):
        coincidence.coincident_threshold(OFF, events=padded)
    with pytest.raises(_bisect.FiresWithoutInputError, match="t = 5 ms"):
        somatic.rheobase_current(OFF, events=padded, guess=50.0)


def test_an_event_of_no_conductance_changes_no_threshold_of_a_cell_at_rest():
    plain = coincidence.coincident_threshold(Multi(), events=pair())
    padded = coincidence.coincident_threshold(
        Multi(), events=(synaptic.Event(0.0, 1, 0.0), *pair())
    )
    assert padded == plain == pytest.approx(49.430186, abs=1e-5)


def test_an_input_in_the_first_fifth_of_a_ms_is_not_checked():
    """The limit of the check, as FiresWithoutInputError's docstring has it.

    The start of this cell passes the criterion after 0.3 ms: an input
    that starts before leaves no stretch that shows it.
    """
    for on in (0.0, 0.1, 0.2):
        assert np.isfinite(
            coincidence.coincident_threshold(OFF, events=pair(on))
        )
    for on in (0.3, 0.4):
        with pytest.raises(
            _bisect.FiresWithoutInputError, match="compartment 45"
        ):
            coincidence.coincident_threshold(OFF, events=pair(on))


# first review of #468, 4: a window with a given threshold0 looked nowhere
@pytest.mark.parametrize("threshold0", [1.0, 40.0, 47.0])
def test_a_window_with_a_given_threshold_checks_the_start_too(threshold0):
    with pytest.raises(_bisect.FiresWithoutInputError, match="compartment 45"):
        coincidence.coincidence_window(OFF, 0.03, threshold=threshold0)


def test_a_window_with_a_given_threshold_of_a_cell_at_rest_is_unchanged():
    low = coincidence.coincidence_window(Multi(), 0.03, threshold=40.0)
    assert np.isnan(low.width)
    assert low.threshold == 40.0
    found = coincidence.coincidence_window(Multi(), 0.03, threshold=49.5)
    assert found.width == pytest.approx(0.285394, abs=1e-5)


def prefix_of(volts):
    """A made-up stretch: volts[k] is compartment k + 1 over 4 times."""
    y = np.zeros((2 * len(volts), 4))  # the voltages, then as many gates
    y[: len(volts)] = volts
    y[len(volts) + 1, 1] = 99.0  # a gate, not a voltage
    return np.arange(4.0), y


def test_the_rule_needs_a_rise_of_the_compartment_and_over_the_soma():
    rule = _solve.start_up_spike
    soma = [-68.0, -68.0, -68.0, -68.0]
    # compartment 3 rises 18 mV, the soma stays: fired, at t = 2
    fired = prefix_of([soma, soma, [-68.0, -60.0, -50.0, -66.0]])
    assert rule(fired, 3, 10.0) == (3, 2.0, 18.0, 18.0)
    assert rule(fired, 3, 18.0) is None  # above the criterion, not at it
    assert rule(fired, 2, 10.0) is None  # only the first 2 are voltages
    assert rule(fired, None, 10.0) is None
    assert rule(None, 3, 10.0) is None
    # at rest 12 mV above the soma, and nothing moves: not fired
    above = prefix_of([soma, soma, [-56.0] * 4])
    assert rule(above, 3, 10.0) is None
    # the soma falls 14 mV, the compartment stays: not fired
    falls = prefix_of([[-68.0, -75.0, -82.0, -82.0], soma, soma])
    assert rule(falls, 3, 10.0) is None
    # every compartment rises 20 mV together: not fired
    together = prefix_of([[-68.0, -48.0, -48.0, -48.0]] * 3)
    assert rule(together, 3, 10.0) is None
    # it rises 12 mV while the soma falls 3: the smaller of the two counts
    both = prefix_of(
        [[-68.0, -70.0, -71.0, -71.0], soma, [-60.0, -55.0, -48.0, -50.0]]
    )
    assert rule(both, 3, 10.0) == (3, 2.0, 12.0, 15.0)
    assert rule(both, 3, 12.0) is None
    # the two at different moments do not add up to a spike
    apart = prefix_of(
        [[-68.0, -80.0, -68.0, -68.0], soma, [-68.0, -68.0, -68.0, -57.0]]
    )
    assert rule(apart, 3, 10.0) == (3, 3.0, 11.0, 11.0)
    apart = prefix_of(
        [[-68.0, -80.0, -68.0, -57.0], soma, [-68.0, -68.0, -68.0, -57.0]]
    )
    assert rule(apart, 3, 10.0) is None


def test_the_message_of_each_case():
    _bisect.check_quiet_prefix(4.0, 10.0, 5.0)
    _bisect.check_quiet_prefix(4.0, 10.0, 5.0, None)
    with pytest.raises(_bisect.FiresWithoutInputError) as e:
        _bisect.check_quiet_prefix(4.0, 10.0, 5.0, (45, 0.3951, 111.39, 116.16))
    assert str(e.value) == (
        "the cell fires with no input: before the input starts, at t = 5 ms, "
        "compartment 45 has already crossed the criterion"
        ". At t = 0.395 ms it stood 111.4 mV "
        "above its own starting voltage, and its voltage less the soma's had "
        "grown by 116.2 mV since the start (the criterion is 10 mV, and both "
        "are above it; at the cell's node, where a spike is looked for, "
        "axon - soma reached only 4 mV), so there is no smallest input "
        "that fires. v0 is not a resting potential of this cell, or the "
        "cell is spontaneously active. " + _bisect.REST_HINT
    )
    with pytest.raises(_bisect.FiresWithoutInputError, match="axon - soma has"):
        _bisect.check_quiet_prefix(12.0, 10.0, 5.0, (45, 0.4, 111.4, 116.2))


# --- peak_above_rest ----------------------------------------------------------


@pytest.mark.parametrize(
    ("v0", "now", "was"), [(-55.0, 33.33, 20.35), (-75.0, 34.24, 41.04)]
)
def test_the_peak_of_a_cell_off_rest_is_above_the_soma_before_the_step(
    v0, now, was
):
    r = somatic.ap_amplitude(Multi(v0=v0), 6000.0, with_trace=True)
    t, x = r.trace
    before = np.interp(somatic.START, t, x[:, 0])
    assert abs(before - v0) > 5.0  # the soma has left v0
    peak = x[t < r.t_spike + 1.0, 0].max()
    assert r.peak_above_rest == pytest.approx(peak - before, abs=0.01)
    assert r.peak_above_rest == pytest.approx(now, abs=0.02)
    assert peak - v0 == pytest.approx(was, abs=0.02)  # what it gave


@pytest.mark.parametrize(
    ("cell", "value"),
    [
        (Multi(), 33.766),
        (Multi(v0=-60.0, membrane=REST), 13.397),
        (Two(), 30.411),
        (Two(v0=-60.0), None),
    ],
    ids=["Multi", "rebalanced", "Two", "Two-at-60"],
)
def test_the_peak_of_a_cell_at_rest_is_still_above_v0(cell, value):
    r = somatic.ap_amplitude(cell, 6000.0, with_trace=True)
    t, x = r.trace
    assert somatic._rest(models._resolve(cell), t, x) == cell.v0
    peak = x[t < r.t_spike + 1.0, 0].max()
    assert r.peak_above_rest == pytest.approx(peak - cell.v0, abs=0.01)
    if value is not None:
        assert r.peak_above_rest == pytest.approx(value, abs=2e-3)


def test_the_rest_of_a_cell_off_rest_is_the_soma_at_the_steps_start():
    t = np.array([0.0, 4.0, 6.0, 8.0])
    x = np.array([[-55.0], [-70.0], [-66.0], [0.0]])
    off = models._resolve(Multi(v0=-55.0))
    assert somatic._rest(off, t, x) == -68.0  # at 5 ms, between two samples
    assert somatic._rest(models._resolve(Multi()), t, x) == -68.0
    assert somatic._rest(models._resolve(Two(v0=-55.0)), t, x) == -55.0


# --- second review of #468: one stretch for one protocol ----------------------


def inhibited(start):
    """A pair from `start` with an IPSG of fixed size 1 ms after it."""
    return synaptic.PairSource(
        start=start, inh=synaptic.Inhibition(dt=1.0, g=1.0)
    )


def as_callable(ps):
    """The same events from a source that is no PairSource (Python search)."""

    def source(delay, g):
        return ps(delay, g)

    return source


@pytest.mark.parametrize("start", [0.0, 0.1, 0.2])
@pytest.mark.parametrize("guess", [10.0, 50.0])
def test_a_source_and_a_callable_of_its_events_agree_at_any_guess(start, guess):
    # the search in Python tries an amplitude of zero when the guess fires:
    # the EPSGs are then inert and the IPSG at 1 ms was the first input, so
    # the stretch read reached the start's crossing at 0.395 ms and the
    # callable was refused where the PairSource (in Rust) was searched
    ps = inhibited(start)
    native = coincidence.coincident_threshold(OFF, 0.1, events=ps, guess=guess)
    python = coincidence.coincident_threshold(
        OFF, 0.1, events=as_callable(ps), guess=guess
    )
    assert python == native
    assert 30.0 < native < 45.0


@pytest.mark.parametrize("guess", [10.0, 50.0])
def test_a_source_and_a_callable_are_refused_alike_with_a_late_input(guess):
    ps = inhibited(2.0)
    for events in (ps, as_callable(ps)):
        with pytest.raises(
            _bisect.FiresWithoutInputError,
            match=r"before the input starts, at t = 2 ms, compartment 45",
        ):
            coincidence.coincident_threshold(
                OFF, 0.1, events=events, guess=guess
            )


@pytest.mark.parametrize("guess", [10.0, 50.0, 2000.0])
def test_an_event_rheobase_does_not_depend_on_the_guess(guess):
    # 29.26 from a guess below it; a guess above it tried zero and raised
    found = somatic.rheobase_current(
        OFF, events=as_callable(inhibited(0.0)), guess=guess
    )
    assert found == pytest.approx(29.263, rel=2e-4)


def test_every_probe_of_a_search_checks_the_protocols_stretch(monkeypatch):
    seen = []
    real = multi._first_input

    def spy(stim_type, decide, s, t_end, until):
        out = real(stim_type, decide, s, t_end, until)
        seen.append((float(s.events["g"].max()), until, out))
        return out

    monkeypatch.setattr(multi, "_first_input", spy)
    ps = inhibited(0.5)
    cell = Multi(membrane=REST)
    coincidence.coincident_threshold(
        cell, 0.1, events=as_callable(ps), guess=500.0
    )
    assert len(seen) > 3
    # the guess sets it (the pair's first EPSG, at 0.5 ms), and the probe
    # at zero, whose first event with a conductance is the IPSG, keeps it
    assert seen[0][1:] == (0.5, 0.5)
    assert {out for _, _, out in seen} == {0.5}
    assert any(g == 1.0 for g, _, _ in seen)  # the probe at zero: IPSG only


ZERO = synaptic.Event(0.0, 1, 0.0)


@pytest.mark.parametrize(
    "events",
    [
        (ZERO,),
        (synaptic.Event(5.0, 1, 0.0),),
        (ZERO, synaptic.Event(5.0, 1, 0.0)),
    ],
    ids=["at 0", "at 5", "at 0 and 5"],
)
def test_a_list_with_no_conductance_is_read_to_the_end_of_the_run(events):
    # there is no input at all: (Event(0.0, 1, 0.0),) gave inf, the same
    # event at 5 ms raised
    text = (
        r"no event of the input has a conductance, and in the run without "
        r"input, by t = \d+ ms, compartment 45 has already crossed"
    )
    with pytest.raises(_bisect.FiresWithoutInputError, match=text):
        coincidence.coincident_threshold(OFF, events=events)
    for guess in (10.0, 2000.0):
        with pytest.raises(_bisect.FiresWithoutInputError, match=text):
            somatic.rheobase_current(OFF, events=events, guess=guess)


def test_a_list_with_no_conductance_on_a_cell_at_rest_finds_nothing():
    assert coincidence.coincident_threshold(Multi(), events=(ZERO,)) == np.inf
    assert somatic.rheobase_current(Multi(), events=(ZERO,)) == np.inf


def test_the_first_input_of_a_list():
    ev = synaptic.event_arrays(
        (ZERO, synaptic.Event(3.0, 1, 2.0), synaptic.Event(1.0, 2, -0.0))
    )
    assert synaptic.first_input(ev, 110.0) == 3.0
    assert synaptic.first_input(synaptic.event_arrays((ZERO,)), 110.0) == 110.0


def test_the_probe_at_zero_keeps_the_stretch_of_the_first_that_is_not():
    s = _dispatch.Stretch()
    pair = (synaptic.Event(2.0, 1, 0.0), synaptic.Event(4.0, 1, 1.0))
    late = (synaptic.Event(9.0, 1, 1.0),)
    assert s.of(pair, 0.0, 110.0) is True  # nothing to go by yet
    assert s.of(pair, 3.0, 110.0) == 4.0
    # another amplitude has its own first event with a conductance
    assert s.of(late, 5.0, 110.0) == 9.0
    assert s.of((synaptic.Event(1.0, 1, 0.0), *late), 5.0, 110.0) == 9.0
    # the probe at zero has the protocol's, whatever it lists
    assert s.of(late, 0.0, 110.0) == 4.0
    assert s.of((), 0.0, 110.0) == 4.0
    assert _dispatch.Stretch().of(("no event",), 1.0, 110.0) is True


def test_run_does_not_take_the_private_stretch():
    for value in (0.0, 5.0, float("nan")):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            run(Multi(), "step", 5.0, 105.0, 0.0, 110.0, _until=value)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            run(
                OFF, "Events", 0.0, 0.0, 1.0, 110.0,
                syn=synaptic.SynParams(t_end=110.0, events=(ZERO,)),
                stop_on_spike=10.0, _decide="search", _until=value,
            )  # fmt: skip


def test_the_models_refuse_an_until_that_is_no_float():
    for bad in (True, 1, "1.0", np.float32(1.0), np.nan, np.inf, -1.0):
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            multi.mso_axon(
                "step", 5.0, 105.0, 0.0, 3, "active-H", 110.0, -68.0, 1,
                _until=bad,
            )  # fmt: skip
