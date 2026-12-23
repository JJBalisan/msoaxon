"""The call that a cell firing with no input is reported with (#446).

The coincidence functions print it as code to paste. It had `stim=`, a
keyword that 2.0 removed, and named coincident_threshold whichever function
was called. Here each printed call is pasted and must give the same error.
"""

import pytest

from msoaxon import Multi, Two, _bisect, coincidence, constants, multi, synaptic

# axon - soma reaches 108.7 mV at 1 ms, the input is at 5 (#280)
EARLY = Multi(v0=-63.0, node=10, model_type="active-sodium")
# 6.5 mV before the input: fires by a criterion of 6 mV only
BY_6_MV = Multi(v0=-55.0)
NAMES = {
    "coincidence": coincidence,
    "Multi": Multi,
    "Two": Two,
    "multi": multi,
    "constants": constants,
}


def head(message: str) -> str:
    """The call that a message starts with."""
    return message.split("): ", maxsplit=1)[0] + ")"


def raised(call) -> str:
    with pytest.raises(_bisect.FiresWithoutInputError) as err:
        call()
    return str(err.value)


# the function called, the call, and whether its message shows input_node2
CALLS = {
    "threshold": (
        "coincident_threshold",
        lambda: coincidence.coincident_threshold(EARLY, 0.1),
        False,
    ),
    "threshold, two sites": (
        "coincident_threshold",
        lambda: coincidence.coincident_threshold(EARLY, -0.1, input_node2=2),
        True,
    ),
    "threshold, max_step": (
        "coincident_threshold",
        lambda: coincidence.coincident_threshold(EARLY, max_step=0.01),
        False,
    ),
    "threshold, criterion": (
        "coincident_threshold",
        lambda: coincidence.coincident_threshold(BY_6_MV, criterion=6.0),
        False,
    ),
    "curve": (
        "coincident_threshold_curve",
        lambda: coincidence.coincident_threshold_curve(
            EARLY, [0.0, 0.1], workers=1
        ),
        False,
    ),
    "window": (
        "coincidence_window",
        lambda: coincidence.coincidence_window(EARLY, 0.03),
        False,
    ),
    "window, two sites": (
        "coincidence_window",
        lambda: coincidence.coincidence_window(
            EARLY, 0.03, input_node=2, input_node2=1
        ),
        True,
    ),
    "window, dt_inh": (
        "coincidence_window",
        lambda: coincidence.coincidence_window(EARLY, 0.03, dt_inh=-0.3),
        False,
    ),
    "lowest": (
        "lowest_threshold",
        lambda: coincidence.lowest_threshold(EARLY),
        False,
    ),
    "spike height": (
        "axon_spike_height",
        lambda: coincidence.axon_spike_height(EARLY, input_node=2),
        False,
    ),
    "pre-pulses": (
        "prepulse_coincident_thresholds",
        lambda: coincidence.prepulse_coincident_thresholds(
            EARLY, (-1.0, -0.5), workers=1
        ),
        False,
    ),
}


@pytest.mark.parametrize("name", CALLS)
def test_the_printed_call_runs_in_2_0_and_gives_the_same_error(name):
    function, call, two_sites = CALLS[name]
    message = raised(call)
    shown = head(message)
    assert shown.startswith(f"coincidence.{function}(")
    assert "stim" not in shown
    assert ("input_node2" in shown) == two_sites
    assert "<" not in shown  # all of it is code
    again = raised(
        lambda: eval(shown, dict(NAMES))  # noqa: S307  (our own message)
    )
    assert again == message


def test_a_criterion_that_alone_makes_the_cell_fire_is_shown():
    """Pasted without it, the call would find a threshold."""
    message = raised(
        lambda: coincidence.coincident_threshold(BY_6_MV, criterion=6.0)
    )
    assert "criterion=6.0" in head(message)
    assert "criterion" not in head(
        raised(lambda: coincidence.coincident_threshold(EARLY))
    )


def own_source(delay, amp):
    return synaptic.PairSource()(delay, amp)


@pytest.mark.parametrize(
    ("function", "call", "shown"),
    [
        (
            "coincident_threshold",
            lambda: coincidence.coincident_threshold(
                EARLY, 0.1, events=synaptic.PairSource()
            ),
            "events=<a PairSource>",
        ),
        (
            "coincidence_window",
            lambda: coincidence.coincidence_window(
                EARLY, 0.03, events=own_source
            ),
            "events=<a function>",
        ),
        (
            "coincidence_window_edges",
            lambda: coincidence.coincidence_window_edges(
                EARLY, 0.03, events=synaptic.PairSource()
            ),
            "events=<a PairSource>",
        ),
        (
            "lowest_threshold",
            lambda: coincidence.lowest_threshold(EARLY, events=own_source),
            "events=<a function>",
        ),
    ],
)
def test_events_are_shown_as_a_part_to_replace(function, call, shown):
    """Not as a text, 'PairSource', which is no event source."""
    message = raised(call)
    start = message.split(": the cell fires")[0]
    assert start.startswith(f"coincidence.{function}(")
    assert shown in start
    assert "stim" not in start
    assert "'PairSource'" not in start
    assert "input_node" not in start
    assert "except for the parts in <angle brackets>" in start


def test_a_relative_criterion_names_the_height_it_measures_first():
    """The spike height's search is the one that fails: its call is shown."""
    message = raised(
        lambda: coincidence.coincident_threshold(
            EARLY, criterion=coincidence.Relative(0.5)
        )
    )
    shown = head(message)
    assert shown.startswith("coincidence.axon_spike_height(")
    assert "stim" not in shown
    assert message.count("coincidence.") == 1  # named once, not twice
    assert raised(lambda: eval(shown, dict(NAMES))) == message  # noqa: S307
