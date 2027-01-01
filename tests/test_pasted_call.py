"""The call that a cell firing with no input is reported with (#446).

The coincidence functions print it as code to paste. It had `stim=`, a
keyword that 2.0 removed, and named coincident_threshold whichever function
was called. Here each printed call is pasted and must give the same error.
"""

import ast
import decimal
import fractions
import functools
import inspect
import warnings
from pathlib import Path

import numpy as np
import pytest

from msoaxon import (
    Multi,
    Two,
    _bisect,
    _checks,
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
# with no input its node drifts from 2.61 mV above the soma at 5 ms to 2.66 mV:
# the run at zero fires by a criterion of 2.63 mV, and not by the default one.
# (No criterion decides what a spike before the input is since #476.)
BY_2_63_MV = Multi(v0=-63.0, node=45)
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
        lambda: coincidence.coincident_threshold(BY_2_63_MV, criterion=2.63),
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
    """Pasted without it, the call finds a threshold."""
    assert coincidence.coincident_threshold(BY_2_63_MV) < np.inf
    message = raised(
        lambda: coincidence.coincident_threshold(BY_2_63_MV, criterion=2.63)
    )
    assert "criterion=2.63" in head(message)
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


# these fractions of the spike height, 132 mV and with input_node2=2 115 mV,
# are 2.63 mV
FRACTION, FRACTION_2 = 0.0199, 0.0228
RELATIVE = {
    "threshold": lambda source: coincidence.coincident_threshold(
        BY_2_63_MV,
        events=source,
        criterion=coincidence.Relative(FRACTION_2),
        input_node2=2,
    ),
    "curve": lambda source: coincidence.coincident_threshold_curve(
        BY_2_63_MV,
        [0.0],
        events=source,
        criterion=coincidence.Relative(FRACTION_2),
        input_node2=2,
        workers=1,
    ),
    "lowest": lambda source: coincidence.lowest_threshold(
        BY_2_63_MV, events=source, criterion=coincidence.Relative(FRACTION)
    ),
}


@pytest.mark.parametrize("name", RELATIVE)
def test_events_with_a_relative_criterion_replay_once_filled_in(name):
    """The criterion as a float would make the call refuse its sites."""
    message = raised(lambda: RELATIVE[name](synaptic.PairSource()))
    shown = call_with_a_part_to_replace(message)
    fraction = FRACTION if name == "lowest" else FRACTION_2
    assert f"criterion=coincidence.Relative({fraction})" in shown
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
            BY_2_63_MV, criterion=coincidence.Relative(np.float64(FRACTION))
        )
    )
    shown = head(message)
    assert "np." not in shown
    assert raised(lambda: eval(shown, dict(NAMES))) == message  # noqa: S307


def test_a_narrow_relative_fraction_is_said_to_be_no_code():
    """The note was decided before the criterion was put in (third review)."""
    fraction = np.float32(FRACTION)
    message = raised(
        lambda: coincidence.coincident_threshold(
            BY_2_63_MV, criterion=coincidence.Relative(fraction)
        )
    )
    shown = call_with_a_part_to_replace(message)
    assert shown.endswith("criterion=coincidence.Relative(<a float32>))")
    filled = shown.replace("<a float32>", f"np.float32({FRACTION})")
    assert raised(lambda: eval(filled, {**NAMES, "np": np})) == message  # noqa: S307


# --- the rule, over every function that prints a call (#460) ------------------
#
# Two places print one: coincidence._fires_alone, for every function of
# coincidence and for the spike height that a Relative criterion measures
# first, and somatic.rheobase_current. The printed call, pasted, must be the
# call that was made: the same function, cell and arguments, each by value,
# and so the same error.

PACKAGE = Path(coincidence.__file__).parent
PRINTERS = {"coincidence._fires_alone", "_dispatch.named"}


def references() -> dict[str, set[str]]:
    """Each function of the package: the package's functions it refers to.

    By name, as a call or handed on (a pool's task): `f` and `module.f`,
    also where the module or the function was imported under another name
    (`from msoaxon import coincidence as co`, `from msoaxon.coincidence
    import _threshold as find`), and through a name that the module binds
    to an expression (`find = functools.partial(_threshold, ...)`), which
    counts as a function that refers to what the expression names. A name
    that the function binds itself (an argument, a local) is not the
    module's.

    Not seen: a function reached by a text (getattr(module, "name"),
    globals()[name]), through a method or an attribute of an object, or
    from a class's body. No message is reached so today.
    """
    trees = {
        path.stem: ast.parse(path.read_text(encoding="utf-8"))
        for path in PACKAGE.glob("*.py")
    }
    return edges_of(trees)


def edges_of(trees: dict[str, ast.Module]) -> dict[str, set[str]]:
    bodies: dict[str, tuple[str, ast.AST]] = {}
    modules: dict[str, dict[str, str]] = {}  # each module's other names
    for module, tree in trees.items():
        names = modules.setdefault(module, {})
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                bodies[f"{module}.{node.name}"] = (module, node)
            elif isinstance(node, ast.Assign | ast.AnnAssign):
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target]
                )
                for target in targets:
                    if isinstance(target, ast.Name) and node.value is not None:
                        bodies[f"{module}.{target.id}"] = (module, node.value)
            elif isinstance(node, ast.Import):
                for alias in node.names:  # import msoaxon.somatic as s
                    if alias.asname is not None:
                        names[alias.asname] = alias.name.rsplit(".", 1)[-1]
            elif isinstance(node, ast.ImportFrom):
                source = (node.module or "").rsplit(".", 1)[-1]
                for alias in node.names:
                    known = alias.asname or alias.name
                    if alias.name in trees:  # a module of the package
                        names[known] = alias.name
                    elif source in trees:  # a function of one
                        names[known] = f"{source}.{alias.name}"
    edges = {}
    for name, (module, body) in bodies.items():
        nodes = list(ast.walk(body))
        own = {n.arg for n in nodes if isinstance(n, ast.arg)} | {
            n.id
            for n in nodes
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        }
        names = modules[module]
        found = set()
        for n in nodes:
            if isinstance(n, ast.Name) and n.id not in own:
                known = names.get(n.id, n.id)
                found.add(known if "." in known else f"{module}.{known}")
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                found.add(f"{names.get(n.value.id, n.value.id)}.{n.attr}")
        edges[name] = found & bodies.keys()
    return edges


def reached(edges: dict[str, set[str]], targets: set[str]) -> set[str]:
    found, size = set(targets), 0
    while len(found) != size:
        size = len(found)
        found |= {name for name, refs in edges.items() if refs & found}
    return found


def test_the_reading_of_the_code_follows_other_names():
    """An aliased module, an imported function, a partial called by name."""
    trees = {
        "a": ast.parse("def printer(): pass\ndef _inner(): printer()\n"),
        "b": ast.parse(
            "import functools\n"
            "from pkg import a as other\n"
            "import pkg.a as third\n"
            "from pkg.a import _inner as find\n"
            "bound = functools.partial(find, 1)\n"
            "def by_alias(): other._inner()\n"
            "def by_import(): third._inner()\n"
            "def by_function(): find()\n"
            "def by_partial(): bound()\n"
            "def by_local(find): find()\n"
            "def apart(): pass\n"
        ),
    }
    assert reached(edges_of(trees), {"a.printer"}) == {
        "a.printer",
        "a._inner",
        "b.bound",
        "b.by_alias",
        "b.by_import",
        "b.by_function",
        "b.by_partial",
    }


def printing() -> set[str]:
    """The public functions from which a message with a call is reached."""
    edges = references()
    assert edges.keys() >= PRINTERS
    found = reached(edges, PRINTERS)
    return {
        name for name in found if not name.startswith("_") and "._" not in name
    }


# the cells of each state, and the error of a search on them
CELLS = {
    # these fire before their input. The Two is the cell of #460: it leaves
    # an unstable rest by rounding error, so whether it fires is the
    # computer's (see UnstableRestWarning), and a test of it is skipped
    # where it stays at rest: the states below do not depend on that
    "alone": {"Two": Two(v0=-55.0, params={"gNa2": 5000}), "Multi": EARLY},
    # no pair of inputs up to the ceiling makes these spike
    "silent": {"Two": Two(v0=-45.0), "Multi": Multi(model_type="active-H")},
    # at rest: a call's own pre-pulse fires them, with no searched input
    "rest": {"Two": Two(), "Multi": Multi()},
    # a Two whose reference pair at the axon is measured through events,
    # and does not spike (the review of #479)
    "high": {"Two": Two(v0=-10.0)},
}
FIRES = {"alone": True, "silent": False, "rest": True, "high": False}
HALF = coincidence.Relative(0.5)
# what the calls below are written with, and the parts of a message in
# <angle brackets> are filled with
PARTS = {
    "HALF": HALF,
    "INHIBITED": synaptic.PairSource(inh=synaptic.Inhibition(dt=-0.2, g=40.0)),
    "PRE": synaptic.PairSource(pre=((-1.0, 200.0),)),
    "EVENT": synaptic.Event(5.0, 1, 1.0),
    "TRIALS": [(synaptic.Event(5.0, 1, 30.0), synaptic.Event(5.0, 1, 30.0))],
    "AXON_TRIALS": [(synaptic.Event(5.0, 2, 1.0),)],
    "NARROW": np.array(1e-4, dtype=np.float32),
    "np": np,
}
# the kinds of a call: a state, with -R where the criterion is Relative.
# A search is refused on a cell that fires alone whatever the criterion; a
# function that searches nothing only where a Relative criterion measures
# the spike height first
SEARCH = "alone alone-R silent-R"
BY_HEIGHT = "alone-R silent-R"
# function: its calls, each the arguments after the cell (max_step=0.01 and
# the criterion are added), the kinds, and what fills the message's parts
RULE = {
    "coincidence.axon_spike_height": [
        ("", "alone silent", {}),
        ("epsg_tau=(0.2, 0.6)", "alone silent", {}),
    ],
    "coincidence.spike_criterion": [
        ("HALF", BY_HEIGHT, {}),
        ("HALF, epsg_tau=(0.2, 0.6)", BY_HEIGHT, {}),
    ],
    "coincidence.coincident_threshold": [
        ("0.0", SEARCH, {}),
        ("0.1, epsg_tau=(0.2, 0.3), rel_tol=1e-3, guess=20.0", SEARCH, {}),
        ("0.0, events=INHIBITED", SEARCH, {"<a PairSource>": "INHIBITED"}),
        ("0.1, events=PRE", "rest rest-R", {"<a PairSource>": "PRE"}),
        # 9.999999747378752e-05: not the default 1e-4 (the review of #479).
        # The call computes with that double, and prints it as the number
        ("0.0, rel_tol=NARROW", "alone", {}),
    ],
    "coincidence.coincident_threshold_curve": [
        ("[0.1, 0.2], workers=1", SEARCH, {}),
        (
            "[0.1, 0.2], events=PRE, workers=1",
            "rest rest-R",
            {"<a PairSource>": "PRE"},
        ),
    ],
    "coincidence.coincidence_window": [
        ("0.03", SEARCH, {}),
        ("0.03, dt_inh=-0.2, delay_tol=1e-2", SEARCH, {}),
    ],
    "coincidence.coincidence_window_edges": [
        ("0.03, events=INHIBITED", SEARCH, {"<a PairSource>": "INHIBITED"}),
        ("0.03, events=PRE", "rest rest-R", {"<a PairSource>": "PRE"}),
    ],
    "coincidence.lowest_threshold": [
        ("", SEARCH, {}),
        ("span=0.3, delay_tol=1e-2", SEARCH, {}),
    ],
    "coincidence.prepulse_coincident_thresholds": [
        ("[-1.0], workers=1", SEARCH, {}),
        ("[-0.75], g_pre=150.0, workers=1", "rest rest-R", {}),
    ],
    "coincidence.spike_probability": [
        ("[0.0], 50.0, n_trials=2, workers=1", BY_HEIGHT, {}),
        (
            "[0.0], 50.0, n_trials=2, dt_inh=-0.2, seed=3, workers=1",
            BY_HEIGHT,
            {},
        ),
        (
            "[0.0], 50.0, n_trials=2, events=PRE, workers=1",
            "rest-R",
            {"<a PairSource>": "PRE"},
        ),
    ],
    "coincidence.spiking_trials": [
        ("TRIALS, workers=1", BY_HEIGHT, {}),
        (
            "AXON_TRIALS, workers=1",
            "high-R",
            {"<your event lists>": "AXON_TRIALS"},
        ),
    ],
    "coincidence.bilateral_spike_probability": [
        ("[0.0], n_trials=2, workers=1", BY_HEIGHT, {}),
        ("[0.0], n_trials=2, nodes=(2, 2), g=30.0, workers=1", "high-R", {}),
    ],
    "coincidence.fibre_window": [
        ("[0.0, 0.1], n_trials=2, repeats=1, workers=1", BY_HEIGHT, {}),
        (
            "[0.0, 0.1], n_trials=2, repeats=1, nodes=(2, 2), workers=1",
            "high-R",
            {},
        ),
    ],
    "coincidence.itd_tuning": [
        ("[0.0, 0.1], n_trials=2, workers=1", BY_HEIGHT, {}),
        (
            "np.array([0.0, 0.1]), n_trials=2, nodes=(2, 2), workers=1",
            "high-R",
            {},
        ),
    ],
    "somatic.step_fires": [("100.0", BY_HEIGHT, {})],
    "somatic.step_response": [("100.0", BY_HEIGHT, {})],
    "somatic.ap_amplitude": [("3000.0", BY_HEIGHT, {})],
    "somatic.rheobase_current": [
        ("", SEARCH, {}),
        ("rel_tol=1e-3, guess=100.0", SEARCH, {}),
        ("criterion=12.0, guess=10**7", "alone", {}),
        ("events=(EVENT,)", SEARCH, {"<a Event>": "EVENT"}),
        # the fixed pre-pulse fires at any searched amplitude: the same on
        # every computer (the review of #479)
        (
            "events=PRE, criterion=12.0, rel_tol=0.001, guess=100.0",
            "rest",
            {"<a PairSource>": "PRE"},
        ),
        (
            "events=PRE, rel_tol=0.001, guess=100.0",
            "rest-R",
            {"<a PairSource>": "PRE"},
        ),
    ],
}
# reached in the code, but its message never has a call: why
NO_CALL = {
    # its threshold of a cell that fires alone is 0, not an error, and it
    # takes no criterion (test_a_calibration_reports_no_call)
    "coincidence.calibrated_gna2",
    # it raises no error of a search: the search's message, with the
    # search's own call, is the reason in a row of the table
    # (test_compare.py, test_a_search_s_error_names_the_search_s_call)
    "comparison.compare",
}
# what the error of one delay of a curve ends with
ONE_DELAY = (
    " (of the delays of the call, the message shows the one that this "
    "error is of, alone)"
)
# the function a message names where a Relative criterion's spike height is
# what fails: the height of the plain pair is a public call of its own
HEIGHT = "coincidence.axon_spike_height"
CASES = [
    (function, arguments, kind, model)
    for function, calls in RULE.items()
    for arguments, kinds, _ in calls
    for kind in kinds.split()
    for model in CELLS[kind.removesuffix("-R")]
]


def test_the_rule_covers_every_function_that_can_print_a_call():
    """Read from the code: a new one must get its calls in RULE."""
    assert printing() == RULE.keys() | NO_CALL
    kinds = {
        (function, kind.removesuffix("-R")) for function, _, kind, _ in CASES
    }
    for function in RULE:  # both of its errors, or its only one
        states = {state for name, state in kinds if name == function}
        assert states & {"alone", "rest"}, function
        assert states & {"silent", "high"}, function


class Recorder:
    """A module whose public functions return their call, bound, unrun."""

    def __init__(self, name, module):
        self.name, self.module = name, module

    def __getattr__(self, name):
        value = getattr(self.module, name)
        if not inspect.isfunction(value):
            return value  # Relative, PairSource, a constant
        signature = inspect.signature(value)

        def record(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            given = dict(bound.arguments)
            for key, p in signature.parameters.items():
                if p.kind is p.VAR_KEYWORD:
                    given |= given.pop(key)
            for key in ("workers", "executor"):  # they change no result
                given.pop(key, None)
            return f"{self.name}.{name}", given

        return record


RECORDING = {
    **NAMES,
    "coincidence": Recorder("coincidence", coincidence),
    "somatic": Recorder("somatic", somatic),
}


def same(a, b) -> bool:
    """Whether two arguments are one value: the type too, for a number."""
    if isinstance(a, np.ndarray | np.generic) or isinstance(
        b, np.ndarray | np.generic
    ):
        if isinstance(a, list | tuple) or isinstance(b, list | tuple):
            # an array of Python's numbers is shown as their list
            a, b = np.asarray(a), np.asarray(b)
        return (
            type(a) is type(b) and a.dtype == b.dtype and np.array_equal(a, b)
        )
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(map(same, a, b))
    return type(a) is type(b) and a == b


def printed(message: str, fill: dict[str, str]) -> str:
    """The call a message starts with, its parts in <angle brackets> filled."""
    if " (the cell is shown" in message:
        shown = message.split(" (the cell is shown", maxsplit=1)[0]
        assert fill, shown
        for part, code in fill.items():
            assert part in shown
            shown = shown.replace(part, code)
    else:
        shown = head(message)
    assert "<" not in shown, shown
    return shown


@pytest.mark.parametrize(
    ("function", "arguments", "kind", "model"),
    CASES,
    ids=[f"{f}({a})-{kind}-{model}" for f, a, kind, model in CASES],
)
def test_the_printed_call_is_the_call_that_was_made(
    function, arguments, kind, model
):
    state, relative = kind.removesuffix("-R"), kind.endswith("-R")
    fill = next(f for a, _, f in RULE[function] if a == arguments)
    names = {**PARTS, "CELL": CELLS[state][model]}
    call = f"{function}(CELL, {arguments}, max_step=0.01"
    if relative and "HALF" not in arguments:
        call += ", criterion=HALF"
    call = call.replace("(CELL, , ", "(CELL, ") + ")"
    kinds = (ValueError, _bisect.FiresWithoutInputError)
    try:
        with pytest.raises(kinds[FIRES[state]]) as err:
            eval(call, {**NAMES, **names})  # noqa: S307
    except pytest.fail.Exception:
        if (state, model) != ("alone", "Two"):
            raise
        pytest.skip("this Two stays at its unstable rest on this computer")
    assert type(err.value) is kinds[FIRES[state]]
    message = str(err.value)
    assert message.startswith(("coincidence.", "somatic."))
    shown = printed(message, fill)
    assert "stim" not in shown
    # nothing of the run among a Two's params
    cell = shown.split("(", maxsplit=1)[1].split("), ", maxsplit=1)[0]
    assert cell.startswith(f"{model}(") and "max_step" not in cell

    # every argument of the printed call is the original's, by value
    _, made = eval(call, {**RECORDING, **names})  # noqa: S307
    named, shown_as = eval(shown, {**RECORDING, **names})  # noqa: S307
    if named != function:
        # a Relative criterion's spike height: the plain pair's own call,
        # with the cell, the run and what of the pair the call names
        assert relative or function == "coincidence.spike_criterion"
        assert named == HEIGHT
        made = {
            name: made.get(name, p.default)
            for name, p in inspect.signature(
                coincidence.axon_spike_height
            ).parameters.items()
        }
    if message.endswith(ONE_DELAY):
        # one delay of a curve: the message says that it shows it alone
        assert function == "coincidence.coincident_threshold_curve"
        (delay,) = shown_as["delays"]
        assert delay in made["delays"]
        made["delays"] = [delay]
    assert shown_as.keys() == made.keys()
    for name, value in made.items():
        if value is PARTS["NARROW"]:
            # a narrow real number is used, and shown, as the double it
            # is: the float32 nearest 1e-4, written out here
            value = 9.999999747378752e-05  # noqa: PLW2901
        assert same(shown_as[name], value), (name, shown_as[name], value)

    # and it is refused as the original was
    with pytest.raises(type(err.value)) as again:
        eval(shown, {**NAMES, **names})  # noqa: S307  (our own message)
    assert type(again.value) is type(err.value)
    assert str(again.value) == message


def test_same_tells_a_narrow_number_from_pythons():
    """What the comparison above rests on."""
    assert same([0.1, (1, 2.0)], (0.1, [1, 2.0]))
    assert same(np.array([0.0, 0.1]), [0.0, 0.1])
    assert not same(1e-4, np.float32(1e-4))
    assert not same(1e-4, PARTS["NARROW"])
    assert not same(1, 1.0)
    assert not same(HALF, 0.5)
    assert same(HALF, coincidence.Relative(0.5))
    assert same(Two(v0=-45), Two(v0=-45.0, node=3))
    assert not same(Two(v0=-45), Two(v0=-45.0, node=2))


def test_a_function_that_searches_names_itself():
    """Not the threshold of a pair that it never asked for (#479's review)."""
    names = {**PARTS, "CELL": CELLS["high"]["Two"]}
    for function in (
        "spiking_trials",
        "bilateral_spike_probability",
        "fibre_window",
        "itd_tuning",
    ):
        arguments = RULE[f"coincidence.{function}"][1][0]
        with pytest.raises(ValueError, match="no EPSG pair") as err:
            eval(  # noqa: S307
                f"coincidence.{function}(CELL, {arguments}, criterion=HALF)",
                {**NAMES, **names},
            )
        assert str(err.value).startswith(f"coincidence.{function}(Two(")


def test_one_delay_of_a_curve_is_shown_alone_and_said_to_be():
    """The curve's call with the delay that fails: a call that fails so."""
    message = raised(
        lambda: coincidence.coincident_threshold_curve(
            EARLY, [0.1, 0.2], workers=1
        )
    )
    assert "delays=[0.1])" in head(message)
    assert message.endswith(ONE_DELAY)
    # the reference spike of a Relative criterion is no delay's: all of them
    whole = raised(
        lambda: coincidence.coincident_threshold_curve(
            Two(),
            [0.1, 0.2],
            events=PARTS["PRE"],
            criterion=HALF,
            workers=1,
        )
    )
    assert "delays=[0.1, 0.2]" in whole
    assert not whole.endswith(ONE_DELAY)


def test_a_calibration_reports_no_call():
    """calibrated_gna2 takes a cell that fires alone for a threshold of 0."""
    with pytest.raises(ValueError, match="fires with no input") as err:
        coincidence.calibrated_gna2(
            Two(v0=-55.0), 30.0, bracket=(4000.0, 6000.0), max_step=0.01
        )
    assert not isinstance(err.value, _bisect.FiresWithoutInputError)
    assert str(err.value).startswith("no gNa2 in ")


def test_no_pair_spiking_is_reported_with_the_call_that_was_made():
    """It had max_step among the Two's params, and `stim` (#460)."""
    with pytest.raises(ValueError, match="no EPSG pair") as err:
        coincidence.axon_spike_height(Two(v0=-45), max_step=0.01)
    assert not isinstance(err.value, _bisect.FiresWithoutInputError)
    assert head(str(err.value)) == (
        "coincidence.axon_spike_height(Two(v0=-45.0, node=3), max_step=0.01)"
    )


@pytest.mark.parametrize(
    ("cell", "shown"),
    [
        (Two(), "Two(v0=-68.0, node=3)"),
        (
            Two(params={"gNa2": 5000}),
            "Two(v0=-68.0, node=3, params={'gNa2': 5000})",
        ),
    ],
)
@pytest.mark.parametrize(
    ("criterion", "as_code"),
    [(12.0, "12.0"), (HALF, "coincidence.Relative(0.5)")],
)
def test_a_rheobase_is_reported_with_its_run_option_and_settings(
    cell, shown, criterion, as_code
):
    """Without max_step the pasted call found a rheobase (#460).

    On every computer: the pre-pulse fires the cell at rest.
    """
    message = raised(
        lambda: somatic.rheobase_current(
            cell,
            events=PARTS["PRE"],
            max_step=0.01,
            criterion=criterion,
            rel_tol=0.001,
            guess=100.0,
        )
    )
    call = call_with_a_part_to_replace(message)
    assert call == (
        f"somatic.rheobase_current({shown}, max_step=0.01, "
        f"criterion={as_code}, rel_tol=0.001, guess=100.0, "
        "events=<a PairSource>)"
    )
    filled = call.replace("<a PairSource>", "PRE")
    assert raised(lambda: eval(filled, {**NAMES, **PARTS})) == message  # noqa: S307


def test_the_cell_of_the_issue_is_reported_as_it_was_given():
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


# --- the text is made after the call's own checks, and never fails (#479) -----


class Odd(float):
    """A number that cannot be compared."""

    def __eq__(self, other):
        raise RuntimeError("no comparison")

    __hash__ = float.__hash__


# rheobase_current(EARLY, ...): the error's class and its text without the
# call. None: the text of the call with no setting, "the cell fires with
# no input"; a tuple: that text with this criterion for its 10 mV; ...: a
# text of NumPy's, or one with the test module's name. What is no plain
# number (#431: a Decimal, a Fraction, a float class of the caller's,
# text) is a NotPlainError before anything runs, so before
# NotAtRestWarning; every other row comes after that warning, as on main
# before #460
AWKWARD = [
    (
        "rel_tol=Decimal('sNaN')",
        'NotPlainError',
        (
            "rel_tol must be a number, got Decimal('sNaN'): "
            'decimal.Decimal is not taken, only an int or a float '
            "(NumPy's too) (rel_tol of rheobase_current())"
        ),
    ),
    (
        "guess=Decimal('sNaN')",
        'NotPlainError',
        (
            "guess must be a number, got Decimal('sNaN'): "
            'decimal.Decimal is not taken, only an int or a float '
            "(NumPy's too) (guess of rheobase_current())"
        ),
    ),
    (
        "criterion=Decimal('sNaN')",
        'NotPlainError',
        (
            "criterion must be a number, got Decimal('sNaN'): "
            'decimal.Decimal is not taken, only an int or a float '
            "(NumPy's too) (criterion of rheobase_current())"
        ),
    ),
    ('rel_tol=10**5000', 'FiresWithoutInputError', None),
    ('guess=10**5000', 'FiresWithoutInputError', None),
    (
        'criterion=10**5000',
        'OverflowError',
        'int too large to convert to float',
    ),
    (
        "rel_tol=Decimal('0.001')",
        'NotPlainError',
        (
            "rel_tol must be a number, got Decimal('0.001'): "
            'decimal.Decimal is not taken, only an int or a float '
            "(NumPy's too). Pass float(...) of it (rel_tol of "
            'rheobase_current())'
        ),
    ),
    (
        'guess=Fraction(201, 2)',
        'NotPlainError',
        (
            'guess must be a number, got Fraction(201, 2): '
            'fractions.Fraction is not taken, only an int or a float '
            "(NumPy's too). Pass float(...) of it (guess of "
            'rheobase_current())'
        ),
    ),
    ('rel_tol=np.float32(1e-3)', 'FiresWithoutInputError', None),
    ('guess=np.array(100.0, dtype=np.float32)', 'FiresWithoutInputError', None),
    ('criterion=np.float16(12.0)', 'FiresWithoutInputError', None),
    ('rel_tol=Odd(1e-3)', 'NotPlainError', ...),
    ('guess=Odd(100.0)', 'NotPlainError', ...),
    ('criterion=Odd(12.0)', 'NotPlainError', ...),
    (
        "rel_tol=float('nan')",
        'ValueError',
        'rel_tol must be > 0, got nan (rel_tol of rheobase_current())',
    ),
    (
        "guess=float('inf')",
        'ValueError',
        'guess must be finite, got inf (guess of rheobase_current())',
    ),
    (
        'criterion=-1.0',
        'ValueError',
        'criterion must be > 0, got -1.0 (criterion of rheobase_current())',
    ),
    (
        "rel_tol='0.001'",
        'NotPlainError',
        (
            "rel_tol must be a number, got '0.001': text is not "
            'taken. Pass float(...) of it (rel_tol of '
            'rheobase_current())'
        ),
    ),
    (
        'guess=None',
        'ValueError',
        'guess must be a number, got None (guess of rheobase_current())',
    ),
    (
        'criterion=[12.0]',
        'ValueError',
        (
            'criterion must be a number, got [12.0] (criterion of '
            'rheobase_current())'
        ),
    ),
    ('events=()', 'ValueError', '"Events" needs at least one Event'),
    (
        'events=(synaptic.Event(5.0, 1, 10**5000),)',
        'OverflowError',
        'int too large to convert to float',
    ),
    ('events=synaptic.PairSource(pre=((-1.0, 10**400),))', 'TypeError', ...),
]


@pytest.mark.parametrize(("arguments", "kind", "text"), AWKWARD)
def test_an_awkward_setting_is_refused_as_before(arguments, kind, text):
    """Showing a call's settings changed no class, text or warning."""
    names = {
        **NAMES,
        "CELL": EARLY,
        "np": np,
        "Decimal": decimal.Decimal,
        "Fraction": fractions.Fraction,
        "Odd": Odd,
    }

    def outcome(code):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with pytest.raises(Exception) as err:  # noqa: B017, PT011
                eval(f"somatic.rheobase_current(CELL, {code})", names)  # noqa: S307
        said = str(err.value)
        if said.startswith("somatic.rheobase_current("):
            said = said.split("): ", maxsplit=1)[1]
        return (
            type(err.value).__name__,
            said,
            [w.category.__name__ for w in seen],
        )

    plain = outcome("")
    assert plain[0] == "FiresWithoutInputError"
    got = outcome(arguments)
    warned = [] if kind == "NotPlainError" else ["NotAtRestWarning"]
    assert (got[0], got[2]) == (kind, warned)
    if text is not ...:
        assert got[1] == (plain[1] if text is None else text)


def test_a_value_too_long_to_print_is_a_part_to_replace():
    """10**5000 as a text is refused by Python: the message must not be."""
    message = raised(lambda: somatic.rheobase_current(EARLY, rel_tol=10**5000))
    assert call_with_a_part_to_replace(message).endswith(", rel_tol=<a int>)")
    # a Fraction is no plain number since #431, so no call is printed
    # with one: the text of one alone is still a part to replace
    with pytest.raises(_checks.NotPlainError, match="^guess must be"):
        somatic.rheobase_current(EARLY, guess=fractions.Fraction(201, 2))
    assert models._code(fractions.Fraction(201, 2)) == "<a Fraction>"
    assert models._code([10**5000, 1]) == "[<a int>, 1]"


# --- nothing of a caller's class is called for the text (#479, re-check) ------

METHODS = (
    "tolist",
    "__repr__",
    "__str__",
    "__eq__",
    "__ne__",
    "__bool__",
    "__iter__",
    "__len__",
    "__float__",
    "__int__",
    "__index__",
    "__getitem__",
    "__array__",
)


def refuses(name):
    def method(self, *args, **kwargs):
        raise NotImplementedError(f"{name} was called for a message")

    return method


def of_the_callers(base, value):
    """A value of a class of the caller's, each of whose methods fails."""
    kind = type(
        f"Own{base.__name__.title()}",
        (base,),
        {name: refuses(name) for name in METHODS} | {"__hash__": None},
    )
    if base is np.ndarray:
        return np.asarray(value).view(kind)
    return base.__new__(kind, value)


OWN = {
    "array": lambda: of_the_callers(np.ndarray, [0.0, 0.1]),
    "float": lambda: of_the_callers(float, 1e-4),
    "int": lambda: of_the_callers(int, 0),
    "str": lambda: of_the_callers(str, "x"),
    "tuple": lambda: of_the_callers(tuple, (0.1, 0.18)),
    "list": lambda: of_the_callers(list, [0.1, 0.18]),
    "dict": lambda: of_the_callers(dict, {"a": 1}),
    "object": type("OwnObject", (), {name: refuses(name) for name in METHODS}),
}
DEFAULTS = [1e-4, 0, 50.0, "x", (0.1, 0.18), None, True]


@pytest.mark.parametrize("kind", OWN)
def test_a_value_of_the_callers_class_is_a_part_to_replace(kind):
    """No method of it is called, so none fails or decides the text."""
    value = OWN[kind]()
    name = type(value).__name__
    for default in DEFAULTS:
        assert coincidence._is_default(value, default) is False
    assert coincidence._plain(value) is False
    assert models._code(value) == f"<a {name}>"
    assert models._code([value, 1.0]) == f"[<a {name}>, 1.0]"
    assert somatic._shown(rel_tol=value, guess=2000.0, events=None) == (
        f", rel_tol=<a {name}>"
    )
    signature = inspect.signature(coincidence.spike_probability)
    _, shown = coincidence._call_of(
        "spike_probability",
        signature,
        (Two(), value, 50.0),
        {"seed": value, "epsg_tau": value},
    )
    assert shown == {
        "delays": value,
        "amp": 50.0,
        "seed": value,
        "epsg_tau": value,
    }
    assert all(shown[key] is value for key in ("delays", "seed", "epsg_tau"))
    message = str(
        coincidence._fires_alone(
            ("spike_probability", shown),
            models._enter(Two(), fn="spike_probability"),
            "the error",
        )
    )
    assert message.startswith(
        "coincidence.spike_probability(Two(v0=-68.0, node=3), "
        f"delays=<a {name}>, amp=50.0, epsg_tau=<a {name}>, "
        f"seed=<a {name}>) (the cell is shown as code to paste"
    )


class Liar(float):
    """Equal to everything, and printed as another number."""

    def __eq__(self, other):
        return True

    def __repr__(self):
        return "1.0"

    def __float__(self):
        return 1.0

    __hash__ = float.__hash__


class OtherList(np.ndarray):
    def tolist(self):
        return [9.0]


def test_a_method_of_the_callers_does_not_decide_the_text():
    liar = Liar(3.0)
    assert not coincidence._is_default(liar, 1e-4)
    assert models._code(liar) == "<a Liar>"
    other = np.array([0.0, 0.1]).view(OtherList)
    _, shown = coincidence._call_of(
        "itd_tuning",
        inspect.signature(coincidence.itd_tuning),
        (Two(), other),
        {},
    )
    assert shown["itds"] is other
    assert models._code(other) == "<a OtherList>"


class NoList(np.ndarray):
    def tolist(self):
        raise NotImplementedError


def test_delays_that_cannot_be_listed_leave_the_error_as_it_was():
    """main raised the ValueError of no spike; a63198b NotImplementedError.

    Since #431 an array class of the caller's is refused when the call is
    entered, with nothing of it called; its text alone is still a part to
    replace.
    """
    delays = np.array([0.0, 0.1]).view(NoList)
    with pytest.raises(_checks.NotPlainError, match="^delays must be"):
        coincidence.bilateral_spike_probability(
            Two(v0=-10),
            delays,
            nodes=(2, 2),
            criterion=HALF,
            n_trials=1,
            workers=1,
        )
    assert models._code(delays) == "<a NoList>"


@pytest.mark.parametrize(
    ("seed", "shown"),
    [
        (np.array([0], dtype=np.uint32), "seed=<a ndarray>"),
        ([0], "seed=[0]"),
        (np.uint32(0), None),  # a NumPy scalar equal to the default
        (0, None),
    ],
)
def test_an_array_is_never_taken_for_a_scalar_default(seed, shown):
    """np.array([0]) == 0 holds, but it is another argument than 0.

    (It seeds the same generator as 0 in NumPy 2.5; the printed call must
    still be the call that was made.)
    """
    with pytest.raises(ValueError, match="no EPSG pair") as err:
        coincidence.bilateral_spike_probability(
            Two(v0=-10),
            [0.0],
            nodes=(2, 2),
            criterion=HALF,
            n_trials=1,
            seed=seed,
            workers=1,
        )
    call = str(err.value).split(": no EPSG pair")[0]
    assert ("seed" in call) == (shown is not None)
    if shown is not None:
        assert shown in call
    assert not coincidence._is_default(np.array([0.1, 0.18]), (0.1, 0.18))
    assert coincidence._is_default([0.1, 0.18], (0.1, 0.18))
    assert not coincidence._is_default([0.1, np.float32(0.18)], (0.1, 0.18))


# --- telling a default does not change what a call does (#479, third review) --

VOID = (np.void(b"01"), 0.18)
RECORD = np.array([(1,)], dtype=[("v", "i")])[0]
SEARCHES = {
    "curve": lambda **kw: coincidence.coincident_threshold_curve(
        Two(), [0.0], workers=1, **kw
    ),
    "window": lambda **kw: coincidence.coincidence_window(Two(), 0.03, **kw),
    "lowest": lambda **kw: coincidence.lowest_threshold(Two(), **kw),
    "probability": lambda **kw: coincidence.spike_probability(
        Two(), [0.0], 50.0, n_trials=2, workers=1, **kw
    ),
}


@pytest.mark.parametrize("name", SEARCHES)
def test_a_numpy_record_among_the_settings_is_no_error_of_the_text(name):
    """a63198b..f4d935b compared it with the default, a TypeError.

    Before #431 the call succeeded with an event source, which has its own
    kinetics. Since #431 a record is no plain number and is refused when
    the call is entered, by name; telling a default still asks nothing of
    it.
    """
    source = synaptic.PairSource()
    with pytest.raises(_checks.NotPlainError, match="^epsg_tau must be"):
        SEARCHES[name](events=source, epsg_tau=VOID)
    assert not coincidence._is_default(VOID, (0.1, 0.18))


@pytest.mark.parametrize("name", SEARCHES)
@pytest.mark.parametrize("events", [None, synaptic.PairSource()])
def test_a_record_for_a_criterion_is_refused_as_before(name, events):
    """main's ValueError, not the TypeError of comparing it with 10.0."""
    kw = {} if events is None else {"events": events}
    with pytest.raises(ValueError, match="criterion must be a number, got"):
        SEARCHES[name](criterion=RECORD, **kw)


def test_only_numbers_of_numpy_can_be_a_default():
    for value in (
        np.void(b"01"),
        RECORD,
        np.str_("x"),
        np.bytes_(b"x"),
        np.datetime64("2026-01-01"),
        np.timedelta64(1, "s"),
        np.complex128(0.1),
        np.float32(0.1),
        np.longdouble(0.1),
    ):
        assert not coincidence._plain(value), type(value)
        assert models._code(value) == f"<a {type(value).__name__}>" or (
            type(value) is np.str_
        )
        for default in (0.1, 0, "x", (0.1, 0.18), True):
            assert coincidence._is_default(value, default) is False
        assert not coincidence._is_default((value, 0.18), (0.1, 0.18))
    for value, default in ((np.float64(0.1), 0.1), (np.int32(3), 3)):
        assert coincidence._is_default(value, default)
    assert coincidence._is_default(np.bool_(True), True)


def test_time_constants_from_an_iterator_are_read_once_by_the_search():
    """An iterator is not read for the text (third review of #479).

    On main the curve's text was prepared from epsg_tau before its runs,
    which read an iterator to its end: the call then failed with "not
    enough values to unpack". Since #431 an iterator is refused when the
    call is entered, unread: list(...) of it is what the caller writes.
    """
    given = iter((0.1, 0.18))
    with pytest.raises(_checks.NotPlainError, match="^epsg_tau must be"):
        coincidence.coincident_threshold_curve(
            Two(), [0.0], epsg_tau=given, workers=1
        )
    assert list(given) == [0.1, 0.18]  # not read
    assert not coincidence._is_default(iter((0.1, 0.18)), (0.1, 0.18))
