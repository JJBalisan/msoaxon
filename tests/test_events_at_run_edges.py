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
