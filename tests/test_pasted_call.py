"""The call that a cell firing with no input is reported with (#446).

The coincidence functions print it as code to paste. It had `stim=`, a
keyword that 2.0 removed, and named coincident_threshold whichever function
was called. Here each printed call is pasted and must give the same error.
"""

import functools

import numpy as np
import pytest

from msoaxon import (
    Multi,
    Two,
    _bisect,
    _dispatch,
    coincidence,
    constants,
    models,
    multi,
    somatic,
    synaptic,
)

# axon - soma reaches 108.7 mV at 1 ms, the input is at 5 (#280)
EARLY = Multi(v0=-63.0, node=10, model_type="active-sodium")
# compartment 45 rises 2.0 mV before the input, 6.4 mV more than the soma:
# fires by a criterion of 1.5 mV only. (It was Multi(v0=-55.0), 6.5 mV at its
# node, whose far axon fires at the start: a search refuses that cell by any
# criterion since #430.)
BY_1_5_MV = Multi(v0=-63.0)
NAMES = {
    "coincidence": coincidence,
    "somatic": somatic,
    "Multi": Multi,
    "Two": Two,
    "multi": multi,
    "constants": constants,
    "synaptic": synaptic,
}


def head(message: str) -> str:
    """The call that a message starts with."""
    return message.split("): ", maxsplit=1)[0] + ")"


def call_with_a_part_to_replace(message: str) -> str:
    """The call of a message that says a part of it is no code."""
    start, note = message.split(" (the cell is shown", maxsplit=1)
    assert note.split("): ", maxsplit=1)[1].startswith("the cell fires")
    return start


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
        lambda: coincidence.coincident_threshold(BY_1_5_MV, criterion=1.5),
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
    # a pre-pulse that fires the cell alone, with these kinetics only: the
    # pasted call without epsg_tau returned 117.173 nS
    "pre-pulses, kinetics": (
        "prepulse_coincident_thresholds",
        lambda: coincidence.prepulse_coincident_thresholds(
            Two(), [-0.75], g_pre=90, epsg_tau=(0.1, 0.3), workers=1
        ),
        False,
    ),
    # a run option of a Two was shown among its params, which refuse it
    "pre-pulses, Two, max_step": (
        "prepulse_coincident_thresholds",
        lambda: coincidence.prepulse_coincident_thresholds(
            Two(), [-0.75], g_pre=150, max_step=0.01, workers=1
        ),
        False,
    ),
    "threshold, every setting": (
        "coincident_threshold",
        lambda: coincidence.coincident_threshold(
            EARLY,
            0.1,
            epsg_tau=(0.2, 0.3),
            rel_tol=1e-3,
            guess=20.0,
            ceiling=500.0,
            input_node=2,
        ),
        False,
    ),
    "curve, every setting": (
        "coincident_threshold_curve",
        lambda: coincidence.coincident_threshold_curve(
            EARLY, [0.1], epsg_tau=(0.2, 0.3), rel_tol=1e-3, workers=1
        ),
        False,
    ),
    "window, every setting": (
        "coincidence_window",
        lambda: coincidence.coincidence_window(
            EARLY,
            0.03,
            epsg_tau=(0.2, 0.3),
            rel_tol=1e-3,
            delay_tol=1e-3,
            max_delay=0.8,
        ),
        False,
    ),
    "lowest, every setting": (
        "lowest_threshold",
        lambda: coincidence.lowest_threshold(
            EARLY, epsg_tau=(0.2, 0.3), rel_tol=1e-3, span=0.3, delay_tol=1e-2
        ),
        False,
    ),
    "spike height, kinetics": (
        "axon_spike_height",
        lambda: coincidence.axon_spike_height(EARLY, epsg_tau=(0.2, 0.3)),
        False,
    ),
}
# what each of the calls above was given, and so must show
SHOWN = {
    "pre-pulses, kinetics": ["g_pre=90", "epsg_tau=(0.1, 0.3)"],
    "pre-pulses, Two, max_step": ["g_pre=150", "max_step=0.01"],
    "threshold, every setting": [
        "delay=0.1",
        "epsg_tau=(0.2, 0.3)",
        "rel_tol=0.001",
        "guess=20.0",
        "ceiling=500.0",
        "input_node=2",
    ],
    "curve, every setting": ["epsg_tau=(0.2, 0.3)", "rel_tol=0.001"],
    "window, every setting": [
        "epsg_tau=(0.2, 0.3)",
        "rel_tol=0.001",
        "delay_tol=0.001",
        "max_delay=0.8",
    ],
    "lowest, every setting": [
        "epsg_tau=(0.2, 0.3)",
        "rel_tol=0.001",
        "span=0.3",
        "delay_tol=0.01",
    ],
    "spike height, kinetics": ["epsg_tau=(0.2, 0.3)"],
}


@pytest.mark.parametrize("name", SHOWN)
def test_every_setting_that_is_not_the_default_is_shown(name):
    shown = head(raised(CALLS[name][1]))
    for setting in SHOWN[name]:
        assert setting in shown


def test_a_run_option_stands_after_the_cell_not_in_it():
    """Two's params do not take max_step."""
    for name in ("pre-pulses, Two, max_step",):
        shown = head(raised(CALLS[name][1]))
        cell = shown.split("Two(", maxsplit=1)[1].split(")", maxsplit=1)[0]
        assert "max_step" not in cell
        assert shown.endswith(", max_step=0.01)")


def test_a_default_setting_is_not_shown():
    shown = head(raised(lambda: coincidence.coincident_threshold(EARLY, 0.1)))
    assert shown.endswith("model_type='active-sodium'), delay=0.1)")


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
        lambda: coincidence.coincident_threshold(BY_1_5_MV, criterion=1.5)
    )
    assert "criterion=1.5" in head(message)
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


# 2.0 mV before the input: 1% of the spike height is less
RELATIVE = {
    "threshold": lambda source: coincidence.coincident_threshold(
        BY_1_5_MV,
        events=source,
        criterion=coincidence.Relative(0.01),
        input_node2=2,
    ),
    "curve": lambda source: coincidence.coincident_threshold_curve(
        BY_1_5_MV,
        [0.0],
        events=source,
        criterion=coincidence.Relative(0.01),
        input_node2=2,
        workers=1,
    ),
    "lowest": lambda source: coincidence.lowest_threshold(
        BY_1_5_MV, events=source, criterion=coincidence.Relative(0.01)
    ),
}


@pytest.mark.parametrize("name", RELATIVE)
def test_events_with_a_relative_criterion_replay_once_filled_in(name):
    """The criterion as a float would make the call refuse its sites."""
    message = raised(lambda: RELATIVE[name](synaptic.PairSource()))
    shown = call_with_a_part_to_replace(message)
    assert "criterion=coincidence.Relative(0.01)" in shown
    assert ("input_node2=2" in shown) == (name != "lowest")
    assert shown.count("<") == 1
    filled = shown.replace("<a PairSource>", "synaptic.PairSource()")
    again = raised(lambda: eval(filled, dict(NAMES)))  # noqa: S307
    assert again == message


def test_events_without_sites_replay_once_filled_in():
    message = raised(
        lambda: coincidence.coincidence_window_edges(
            EARLY, 0.03, events=synaptic.PairSource(), max_delay=0.5
        )
    )
    shown = call_with_a_part_to_replace(message)
    assert "max_delay=0.5" in shown
    filled = shown.replace("<a PairSource>", "synaptic.PairSource()")
    assert raised(lambda: eval(filled, dict(NAMES))) == message  # noqa: S307


# --- NumPy scalars (second review of #453) ------------------------------------


def test_a_narrow_numpy_float_is_not_taken_for_the_default():
    """np.float16(0.1) == 0.1 to NumPy, but the run with it is another."""
    tau = (np.float16(0.1), np.float16(0.18))
    assert tau == synaptic.EPSG_TAU
    call = functools.partial(
        coincidence.prepulse_coincident_thresholds,
        Two(),
        [-0.75],
        g_pre=95.46,
        workers=1,
    )
    message = raised(lambda: call(epsg_tau=tau))
    shown = call_with_a_part_to_replace(message)
    assert "epsg_tau=(<a float16>, <a float16>)" in shown
    filled = shown.replace(
        "(<a float16>, <a float16>)", "(np.float16(0.1), np.float16(0.18))"
    )
    assert raised(lambda: eval(filled, {**NAMES, "np": np})) == message  # noqa: S307


def test_a_relative_fraction_of_numpy_is_shown_as_a_plain_number():
    message = raised(
        lambda: coincidence.coincident_threshold(
            BY_1_5_MV, criterion=coincidence.Relative(np.float64(0.01))
        )
    )
    shown = head(message)
    assert "np." not in shown
    assert raised(lambda: eval(shown, dict(NAMES))) == message  # noqa: S307


def test_a_narrow_relative_fraction_is_said_to_be_no_code():
    """The note was decided before the criterion was put in (third review)."""
    fraction = np.float32(0.01)
    message = raised(
        lambda: coincidence.coincident_threshold(
            BY_1_5_MV, criterion=coincidence.Relative(fraction)
        )
    )
    shown = call_with_a_part_to_replace(message)
    assert shown.endswith("criterion=coincidence.Relative(<a float32>))")
    filled = shown.replace("<a float32>", "np.float32(0.01)")
    assert raised(lambda: eval(filled, {**NAMES, "np": np})) == message  # noqa: S307


# --- the rule, over every function that prints a call (#460) ------------------
#
# Two places print one: coincidence._fires_alone, for every function of
# coincidence and for the spike height that a Relative criterion measures
# first, and somatic.rheobase_current. The printed call, pasted, must be the
# call that was made: the same function, cell and options, so the same error.

# no pair of inputs up to the ceiling makes these spike
SILENT = {"Two": Two(v0=-45.0), "Multi": Multi(model_type="active-H")}
# these fire before their input. The Two is the cell of #460: it leaves an
# unstable rest by rounding error, so whether it fires is the computer's (see
# UnstableRestWarning), and a test of it is skipped where it stays at rest
ALONE = {"Two": Two(v0=-55.0, params={"gNa2": 5000}), "Multi": EARLY}
HALF = coincidence.Relative(0.5)
INHIBITED = "synaptic.PairSource(inh=synaptic.Inhibition(dt=-0.2, g=40.0))"
EVENT = "synaptic.Event(5.0, 1, 1.0)"
# what stands for each part that a message shows in <angle brackets>
PARTS = {"<a PairSource>": INHIBITED, "<a Event>": EVENT}


def inhibited():
    return eval(INHIBITED, dict(NAMES))  # noqa: S307


def event():
    return eval(EVENT, dict(NAMES))  # noqa: S307


def pair(delay, amp=30.0):
    return synaptic.PairSource()(delay, amp)


# the function a message names when the search of the call itself fails, the
# call, and whether it fails with a float for a criterion too (a function
# that searches nothing fails only where a Relative criterion measures the
# spike height first)
RULE = {
    "spike height": (
        "coincidence.axon_spike_height",
        lambda cell, **kw: coincidence.axon_spike_height(cell, max_step=0.01),
        True,
    ),
    "spike height, kinetics": (
        "coincidence.axon_spike_height",
        lambda cell, **kw: coincidence.axon_spike_height(
            cell, epsg_tau=(0.2, 0.6), max_step=0.01
        ),
        True,
    ),
    "criterion": (
        "coincidence.axon_spike_height",
        lambda cell, **kw: coincidence.spike_criterion(
            cell, HALF, max_step=0.01
        ),
        True,
    ),
    "threshold": (
        "coincidence.coincident_threshold",
        lambda cell, **kw: coincidence.coincident_threshold(
            cell, 0.0, max_step=0.01, **kw
        ),
        True,
    ),
    "threshold, events": (
        "coincidence.coincident_threshold",
        lambda cell, **kw: coincidence.coincident_threshold(
            cell, 0.0, events=inhibited(), max_step=0.01, **kw
        ),
        True,
    ),
    "curve": (
        "coincidence.coincident_threshold_curve",
        lambda cell, **kw: coincidence.coincident_threshold_curve(
            cell, [0.0], max_step=0.01, workers=1, **kw
        ),
        True,
    ),
    "window": (
        "coincidence.coincidence_window",
        lambda cell, **kw: coincidence.coincidence_window(
            cell, 0.03, max_step=0.01, **kw
        ),
        True,
    ),
    "window, dt_inh": (
        "coincidence.coincidence_window",
        lambda cell, **kw: coincidence.coincidence_window(
            cell, 0.03, dt_inh=-0.2, max_step=0.01, **kw
        ),
        True,
    ),
    "window edges": (
        "coincidence.coincidence_window_edges",
        lambda cell, **kw: coincidence.coincidence_window_edges(
            cell, 0.03, events=inhibited(), max_step=0.01, **kw
        ),
        True,
    ),
    "lowest": (
        "coincidence.lowest_threshold",
        lambda cell, **kw: coincidence.lowest_threshold(
            cell, max_step=0.01, **kw
        ),
        True,
    ),
    "pre-pulses": (
        "coincidence.prepulse_coincident_thresholds",
        lambda cell, **kw: coincidence.prepulse_coincident_thresholds(
            cell, [-1.0], max_step=0.01, workers=1, **kw
        ),
        True,
    ),
    "probability": (
        "coincidence.spike_probability",
        lambda cell, **kw: coincidence.spike_probability(
            cell, [0.0], 50.0, n_trials=2, max_step=0.01, workers=1, **kw
        ),
        False,
    ),
    "probability, dt_inh": (
        "coincidence.spike_probability",
        lambda cell, **kw: coincidence.spike_probability(
            cell,
            [0.0],
            50.0,
            n_trials=2,
            dt_inh=-0.2,
            max_step=0.01,
            workers=1,
            **kw,
        ),
        False,
    ),
    "trials": (
        "coincidence.spiking_trials",
        lambda cell, **kw: coincidence.spiking_trials(
            cell, [pair(0.0)], max_step=0.01, workers=1, **kw
        ),
        False,
    ),
    "bilateral": (
        "coincidence.bilateral_spike_probability",
        lambda cell, **kw: coincidence.bilateral_spike_probability(
            cell, [0.0], n_trials=2, max_step=0.01, workers=1, **kw
        ),
        False,
    ),
    "step fires": (
        "somatic.step_fires",
        lambda cell, **kw: somatic.step_fires(cell, 100.0, max_step=0.01, **kw),
        False,
    ),
    "step response": (
        "somatic.step_response",
        lambda cell, **kw: somatic.step_response(
            cell, 100.0, max_step=0.01, **kw
        ),
        False,
    ),
    "rheobase": (
        "somatic.rheobase_current",
        lambda cell, **kw: somatic.rheobase_current(cell, max_step=0.01, **kw),
        True,
    ),
    "rheobase, every setting": (
        "somatic.rheobase_current",
        lambda cell, **kw: somatic.rheobase_current(
            cell, rel_tol=1e-3, guess=100.0, max_step=0.01, **kw
        ),
        True,
    ),
    "rheobase, events": (
        "somatic.rheobase_current",
        lambda cell, **kw: somatic.rheobase_current(
            cell, events=(event(),), max_step=0.01, **kw
        ),
        True,
    ),
    "spike amplitude": (
        "somatic.ap_amplitude",
        lambda cell, **kw: somatic.ap_amplitude(
            cell, 3000.0, max_step=0.01, **kw
        ),
        False,
    ),
}
# a cell that fires alone is refused by every function, whatever the
# criterion; a silent one only where a spike height is to be measured
CASES = [
    (state, model, name, relative)
    for state in ("alone", "silent")
    for model in ("Two", "Multi")
    for name, (_, _, by_a_float) in RULE.items()
    for relative in (False, True)
    if relative or (state == "alone" and by_a_float)
]


def printed(error: ValueError) -> str:
    """The call a message starts with, its parts in <angle brackets> filled."""
    message = str(error)
    if " (the cell is shown" in message:
        shown = message.split(" (the cell is shown", maxsplit=1)[0]
        for part, code in PARTS.items():
            shown = shown.replace(part, code)
    else:
        shown = head(message)
    assert "<" not in shown
    return shown


@pytest.mark.parametrize(
    ("state", "model", "name", "relative"),
    CASES,
    ids=[
        f"{state}-{model}-{name}{'-relative' if relative else ''}"
        for state, model, name, relative in CASES
    ],
)
def test_the_printed_call_is_the_call_that_was_made(
    state, model, name, relative
):
    function, call, _ = RULE[name]
    cell = (ALONE if state == "alone" else SILENT)[model]
    kw = {"criterion": HALF} if relative else {}
    try:
        with pytest.raises(
            ValueError, match="^(coincidence|somatic)[.]"
        ) as err:
            call(cell, **kw)
    except pytest.fail.Exception:
        if (state, model) != ("alone", "Two"):
            raise
        pytest.skip("this Two stays at its unstable rest on this computer")
    message = str(err.value)
    assert ("fires" in message) == (state == "alone")
    shown = printed(err.value)
    # the function: the one called or, with a Relative criterion, the spike
    # height that its search measures first
    named = shown.split("(", maxsplit=1)[0]
    assert named in (function, "coincidence.axon_spike_height")
    if not relative:
        assert named == function
    # the cell, with nothing of the run among a Two's params
    arguments = shown.split("(", maxsplit=1)[1]
    assert arguments.startswith(f"{model}(")
    assert "max_step" not in arguments.split(")", maxsplit=1)[0]
    # the options
    assert "stim" not in shown
    assert shown.count("max_step=0.01") == 1
    if named != "coincidence.axon_spike_height" and relative:
        assert "criterion=coincidence.Relative(0.5)" in shown
    with pytest.raises(type(err.value)) as again:
        eval(shown, dict(NAMES))  # noqa: S307  (our own message)
    assert type(again.value) is type(err.value)
    assert str(again.value) == message


def test_no_pair_spiking_is_reported_with_the_call_that_was_made():
    """It had max_step among the Two's params, and `stim` (#460)."""
    with pytest.raises(ValueError, match="no EPSG pair") as err:
        coincidence.axon_spike_height(Two(v0=-45), max_step=0.01)
    assert not isinstance(err.value, _bisect.FiresWithoutInputError)
    assert head(str(err.value)) == (
        "coincidence.axon_spike_height(Two(v0=-45.0, node=3), max_step=0.01)"
    )


def test_a_rheobase_is_reported_with_its_run_option_and_settings():
    """Without max_step the pasted call found a rheobase (#460)."""
    cell = Two(v0=-55, params={"gNa2": 5000})
    try:
        somatic.rheobase_current(
            cell, max_step=0.01, criterion=12.0, rel_tol=1e-3, guess=100.0
        )
    except _bisect.FiresWithoutInputError as e:
        message = str(e)
    else:
        pytest.skip("this Two stays at its unstable rest on this computer")
    assert head(message) == (
        "somatic.rheobase_current(Two(v0=-55, node=3, params={'gNa2': 5000}),"
        " max_step=0.01, criterion=12.0, rel_tol=0.001, guess=100.0)"
    )


def test_a_twos_run_option_is_shown_after_the_cell():
    """Whatever the computer: the text alone, of a cell that is at rest."""
    cell = models._enter(Two(), fn="rheobase_current", run={"max_step": 0.01})
    shown = _dispatch.describe(cell, rel_tol=1e-3)
    assert shown == "Two(v0=-68.0, node=3), max_step=0.01, rel_tol=0.001"
    multi_cell = models._enter(
        Multi(), fn="rheobase_current", run={"max_step": 0.01}
    )
    assert _dispatch.describe(multi_cell).endswith("), max_step=0.01")
