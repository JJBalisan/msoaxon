"""Event sources whose events reach the start or the end of the run (#505).

A search over the delay tries negative delays. An events function whose
first event is at time 0 has no room for one: its second event would be
before the run. The right answer there is a ValueError that says which
delay was tried, from either model, and never an error that names a
private keyword. An event at time 0 is itself fine: at delays that keep
every event inside the run the answers are those of the same events
later in the run.
"""

import math

import pytest

import msoaxon
from msoaxon import coincidence, synaptic

TWO = msoaxon.Two()
MULTI = msoaxon.Multi()
CELLS = pytest.mark.parametrize("cell", [TWO, MULTI], ids=["two", "multi"])
REFUSED = r"events\[1\]\.t must be in \[0, t_end=20\.0\), got "


def pair_at(first):
    """A caller's own events function: a pair, the first at `first` ms."""

    def events(delay, amp):
        return (
            synaptic.Event(first, 1, amp),
            synaptic.Event(first + delay, 1, amp),
        )

    return events


def sources(first):
    return {
        "function": pair_at(first),
        "PairSource": synaptic.PairSource(start=first),
    }


SEARCHES = {
    "coincidence_window_edges": lambda cell, events: (
        coincidence.coincidence_window_edges(cell, 0.05, events=events)
    ),
    "lowest_threshold": lambda cell, events: coincidence.lowest_threshold(
        cell, events=events
    ),
    "coincidence_window": lambda cell, events: coincidence.coincidence_window(
        cell, margin=0.05, events=events
    ),
}


def refusal(call):
    with pytest.raises(ValueError, match=REFUSED) as caught:
        call()
    text = str(caught.value)
    assert "_until" not in text, text
    return text


@CELLS
@pytest.mark.parametrize("kind", ["function", "PairSource"])
@pytest.mark.parametrize("search", sorted(SEARCHES))
def test_a_search_says_which_delay_left_the_run(cell, kind, search):
    # the issue's call, and its neighbours: the first event at time 0
    text = refusal(lambda: SEARCHES[search](cell, sources(0.0)[kind]))
    assert f"of {search}()" in text, text
    tried = float(text.split("at delay=")[1].split(" ms")[0])
    assert -0.5 <= tried < 0, text  # lowest_threshold's span is 0.5 ms
    # the onset it names is the one that delay gives
    assert float(text.split("got ")[1].split(" at delay=")[0]) == tried
    assert "inside the run" in text, text


@CELLS
@pytest.mark.parametrize("kind", ["function", "PairSource"])
@pytest.mark.parametrize("first", [0.0, 0.3])
def test_a_given_delay_before_the_run_is_a_value_error(cell, kind, first):
    # on main a Multi with a function said: mso_axon() got an unexpected
    # keyword argument '_until'
    text = refusal(
        lambda: coincidence.coincident_threshold(
            cell, -0.4, events=sources(first)[kind]
        )
    )
    assert "at delay=-0.4 ms" in text, text
    assert "of coincident_threshold()" in text, text


@CELLS
def test_an_onset_at_the_end_of_the_run_is_a_value_error(cell):
    text = refusal(
        lambda: coincidence.coincident_threshold(
            cell, 0.2, events=pair_at(19.9)
        )
    )
    assert "at delay=0.2 ms" in text, text


@CELLS
def test_an_event_of_the_callers_class_outside_the_run_is_a_value_error(cell):
    class Mine(synaptic.Event):
        pass

    def events(delay, amp):
        return (Mine(0.0, 1, amp), Mine(delay, 1, amp))

    # read as in 1.x, so the text is the model's own
    refusal(lambda: coincidence.coincident_threshold(cell, -0.4, events=events))


@pytest.mark.parametrize("delay", [0.0, 0.1])
def test_an_event_at_time_zero_is_run_as_one_later_is(delay):
    # control: the same pair 5 ms into the run. The cell is at rest
    # before the first event, so only the solver's steps differ
    at_zero = coincidence.coincident_threshold(TWO, delay, events=pair_at(0.0))
    later = coincidence.coincident_threshold(TWO, delay, events=pair_at(5.0))
    assert math.isfinite(at_zero) and at_zero > 0
    assert at_zero == pytest.approx(later, rel=1e-6)


def test_a_pair_with_room_for_every_delay_gives_the_window_of_a_later_one():
    # 1.6 ms is room for lowest_threshold's 0.5 ms and max_delay's 1 ms
    near = coincidence.coincidence_window_edges(TWO, 0.05, events=pair_at(1.6))
    later = coincidence.coincidence_window_edges(TWO, 0.05, events=pair_at(5.0))
    assert near.threshold == pytest.approx(later.threshold, rel=1e-6)
    for name in ("lo", "hi", "delay"):  # delay_tol is 1e-4 ms, the
        # lowest threshold's 2e-3 ms
        assert getattr(near, name) == pytest.approx(
            getattr(later, name), abs=4e-3 if name == "delay" else 2e-4
        )
    assert near.lo < 0 < near.hi


# --- first review of #529: main's reads, in main's order -------------------


def onset_that_changes(delay, amp):
    """One event of a class of the caller's, whose onset differs by read.

    Before the run at the first two reads of the search's first probe (the
    guess, 50 nS), 5 ms at every other: the run itself reads 5 ms.
    """

    class Derived(synaptic.Event):
        def __getattribute__(self, name):
            if name == "t":
                return next(times, 5.0)
            return super().__getattribute__(name)

    times = iter([-0.1, -0.1] if amp == 50 else [])
    return (Derived(5.0, 1, amp),)


def earlier_event_moves_the_later(delay, amp):
    """An event of the caller's class that sets a later Event's onset."""
    own = synaptic.Event(-1.0, 1, amp)

    class Touch(synaptic.Event):
        def __getattribute__(self, name):
            if name == "t":
                object.__setattr__(own, "t", 5.0)
            return super().__getattribute__(name)

    return (Touch(5.0, 1, amp), own)


def test_an_onset_that_differs_by_read_is_run_as_on_main():
    # main: 95.51506207123082, the threshold of one EPSG at 5 ms. The
    # stretch's two reads see -0.1 ms; they must not end the search
    got = coincidence.coincident_threshold(TWO, events=onset_that_changes)
    one = coincidence.coincident_threshold(
        TWO, events=lambda delay, amp: (synaptic.Event(5.0, 1, amp),)
    )
    assert got == pytest.approx(95.51506207123082, rel=1e-9)
    assert got == pytest.approx(one, rel=1e-9)


@pytest.mark.parametrize(
    ("cell", "main"),
    [(TWO, 47.757336777320454), (MULTI, 48.007839587102985)],
    ids=["two", "multi"],
)
def test_an_event_that_an_earlier_one_moves_is_judged_where_it_is_run(
    cell, main
):
    # the later Event is before the run until the earlier one is read, as
    # the run reads them: one after the other
    got = coincidence.coincident_threshold(
        cell, events=earlier_event_moves_the_later
    )
    assert got == pytest.approx(main, rel=1e-9)
    assert got == pytest.approx(
        coincidence.coincident_threshold(cell), rel=1e-6
    )


def test_two_events_outside_the_run_are_named_from_the_first():
    # as the run names them: by the first in the list, of either class
    class Mine(synaptic.Event):
        pass

    def events(delay, amp):
        return (Mine(-2.0, 1, amp), synaptic.Event(-1.0, 1, amp))

    for cell in (TWO, MULTI):
        with pytest.raises(ValueError, match=r"events\[0\]\.t must be") as e:
            coincidence.coincident_threshold(cell, events=events)
        assert "got -2.0" in str(e.value) and "_until" not in str(e.value)


def ending_at(last):
    return lambda delay, amp: (
        synaptic.Event(5.0, 1, amp),
        synaptic.Event(last + delay, 1, amp),
    )


@CELLS
def test_an_onset_exactly_at_the_end_of_the_run_is_refused(cell):
    # [0, t_end): 20 ms is outside, and 19.9 + 0.1 is 20.0 exactly
    assert 19.9 + 0.1 == 20.0
    text = refusal(
        lambda: coincidence.coincident_threshold(
            cell, 0.1, events=ending_at(19.9)
        )
    )
    assert "got 20.0 at delay=0.1 ms" in text, text
    text = refusal(
        lambda: coincidence.coincident_threshold(
            cell, 0.0, events=ending_at(20.0)
        )
    )
    assert "got 20.0 at delay=0.0 ms" in text, text


@CELLS
def test_the_last_onset_before_the_end_of_the_run_is_run(cell):
    # as on main: the event has no time to act, so the threshold is that
    # of the first event alone
    last = math.nextafter(20.0, 0.0)
    got = coincidence.coincident_threshold(cell, 0.0, events=ending_at(last))
    alone = coincidence.coincident_threshold(
        cell, events=lambda delay, amp: (synaptic.Event(5.0, 1, amp),)
    )
    assert math.isfinite(got)
    assert got == pytest.approx(alone, rel=1e-6)
