"""The new API's names hand their arguments on to the old functions (#228).

Each new name turns its cell into the old function's model, v0, node and
model keywords, calls it, and may wrap the result. Where 2.0.0 removed the
old name (#323), its row names the body the new name calls instead, which
takes the cell resolved (models._Resolved) and the other arguments as the
old function did. Here every old function
is a spy, so no model runs: TABLE has one row per new name, and each row
fails if an argument is dropped, renamed, reordered, given another default
or sent to another function, or if the result is wrapped differently.

That the results are equal on real runs is checked by test_api*.py.
"""

import dataclasses
import inspect
import itertools
import types
import typing
from collections.abc import Callable
from typing import Any
from unittest.mock import sentinel

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _dispatch,
    _fast,
    coincidence as co,
    initiation as ini,
    measure,
    models,
    multi,
    resonance as R,
    somatic,
    synaptic,
    threshold,
)

# the modules whose every public function is a new name with a row in TABLE
# (not somatic, measure and initiation: their new names are the functions,
# not wrappers of old ones)
MODULES = (co, R, threshold)
HELPERS = {"threshold.sweep_setting", "threshold.sweep_x"}  # never renamed
# new names whose old functions 2.0.0 has removed (#323): they have bodies of
# their own, and test_api_resonance.py has their signatures
OWN = {
    f"resonance.{name}"
    for name in (
        "impedance_times",
        "soma_impedance",
        "sine_threshold_current",
        "epsg_train_events",
        "epsg_train_threshold_conductance",
        "best_frequency",
        "subthreshold_resonance_scan",
        "spike_resonance_scan",
        "epsg_resonance_scan",
    )
} | {"threshold.halving_threshold"}

# where the keywords for a ** end up
TAKES_STAR = (
    multi.mso_axon,
    co._bilateral_probability,
    synaptic.bilateral_events,
    synaptic.fibre_events,
)

MORPH = multi.with_axon(ais_start=4.0)
KNOBS = {"soma_na_vhalf": -70.0}
KNOBBED = multi.membrane(-68.0, **KNOBS)


class SameMembrane:
    """Equals a Membrane with the same contents (a Membrane has no ==)."""

    def __init__(self, mem):
        self.contents = multi._contents(mem)

    def __eq__(self, other):
        return multi._contents(other) == self.contents

    __hash__ = None


# (cell, (model, v0, node), the old functions' model keywords for it): the
# defaults, then no field at its default
CELLS = {
    "multi": (
        Multi(),
        ("multi", -68.0, 3),
        {"model_type": "active-full", "tol": 1e-8},
    ),
    "two": (
        Two(),
        ("two", -68.0, 3),
        {"model_type": "active-full", "tol": 1e-8},
    ),
    "multi-set": (
        Multi(-62.0, 4, "passive", MORPH, KNOBS, 1e-6),
        ("multi", -62.0, 4),
        {
            "model_type": "passive",
            "tol": 1e-6,
            "morph": MORPH,
            "mem": SameMembrane(multi.membrane(-62.0, morph=MORPH, **KNOBS)),
        },
    ),
    "two-set": (
        Two(-65.0, 5, "passive", {"gC": 56.4, "r1": 9.0}, 1e-6),
        ("two", -65.0, 5),
        {"model_type": "passive", "tol": 1e-6, "gC": 56.4, "r1": 9.0},
    ),
}


# one field at a time off its default
for kind, field, value, kw in [
    ("multi", "v0", -62.0, {}),
    ("multi", "node", 4, {}),
    ("multi", "model_type", "passive", {"model_type": "passive"}),
    ("multi", "morph", MORPH, {"morph": MORPH}),
    ("multi", "membrane", KNOBS, {"mem": SameMembrane(KNOBBED)}),
    ("multi", "tol", 1e-6, {"tol": 1e-6}),
    ("two", "v0", -62.0, {}),
    ("two", "node", 5, {}),
    ("two", "model_type", "passive", {"model_type": "passive"}),
    ("two", "params", {"gC": 56.4}, {"gC": 56.4}),
    ("two", "tol", 1e-6, {"tol": 1e-6}),
]:
    default, (_, v0, node), old_kw = CELLS[kind]
    site = {"v0": v0, "node": node} | {field: value}
    CELLS[f"{kind} {field}"] = (
        dataclasses.replace(default, **{field: value}),
        (kind, site["v0"], site["node"]),
        {**old_kw, **kw},
    )


@dataclasses.dataclass
class Row:
    """How one new name calls its old function."""

    old: str
    params: str
    """The new signature, "*" and "**" as in a def; then what goes in the **."""
    to: dict[str, str | None] = dataclasses.field(default_factory=dict)
    """New parameter -> old one, where the names differ; None: not sent."""
    defaults: dict[str, Any] = dataclasses.field(default_factory=dict)
    """The new defaults that are not the old ones."""
    sent: dict[str, Any] = dataclasses.field(default_factory=dict)
    """What the old function gets for one left out, if not its default."""
    result: type | None = None  # None: the old result itself
    fields: str = ""  # the result's, in the order the old function has them
    raw: type = tuple  # what the old function returns: tuple or dict
    only_if: dict[str, str] = dataclasses.field(default_factory=dict)
    """Result field -> the option without which it is None."""
    cells: str = "multi two"
    spread: bool = True  # an old ** takes the model keywords one by one
    cell_kw: str = ""
    """New parameters that a body gets among the resolved cell's keywords,
    when not None, as the old name got them in model_kw (#323)."""
    derived: dict[str, Callable[[dict], Any]] = dataclasses.field(
        default_factory=dict
    )
    """Old parameter -> its value from the new arguments given (#323)."""


def pair_stim(given, *inhibition):
    """The body's stim: a second site makes the pair bilateral (#323 PR 5).

    Not with dt_inh / inh, which build their own pair.
    """
    if given.get("input_node2") is None or any(
        given.get(k) is not None for k in inhibition
    ):
        return "EPSGpair"
    return "EPSGbilateral"


PAIR = {"stim": pair_stim}
PAIR_INH = {"stim": lambda given: pair_stim(given, "dt_inh", "inh")}


# msoaxon.run has no old function: test_run_* below
TABLE = {
    "coincidence.coincident_threshold": Row(
        "coincidence._threshold",
        "cell delay * epsg_tau rel_tol guess ceiling input_node "
        "input_node2 criterion events max_step",
        cell_kw="max_step",
        derived=PAIR,
        defaults={"delay": 0.0},
        sent={"elsewhere": True},  # this function alone refuses (#506)
    ),
    "coincidence.coincident_threshold_curve": Row(
        "coincidence._threshold_curve",
        "cell delays * epsg_tau rel_tol workers executor input_node "
        "input_node2 criterion events max_step",
        cell_kw="max_step",
        derived=PAIR,
    ),
    "coincidence.threshold_curve_width": Row(
        "coincidence._half_width", "delays thresholds margin"
    ),
    "coincidence.coincidence_window": Row(
        "coincidence._window",
        "cell margin * epsg_tau rel_tol delay_tol max_delay threshold "
        "input_node input_node2 criterion events dt_inh inh max_step",
        cell_kw="max_step",
        derived=PAIR_INH,
        result=co.Window,
        fields="width threshold",
    ),
    "coincidence.lowest_threshold": Row(
        "coincidence._best_delay",
        "cell * events epsg_tau rel_tol span delay_tol criterion max_step",
        cell_kw="max_step",
        result=co.LowestThreshold,
        fields="delay threshold",
    ),
    "coincidence.coincidence_window_edges": Row(
        "coincidence._window_edges",
        "cell margin * events epsg_tau rel_tol delay_tol max_delay "
        "reference criterion max_step",
        cell_kw="max_step",
    ),
    "coincidence.axon_spike_height": Row(
        "coincidence._spike_height",
        "cell * epsg_tau input_node input_node2 max_step",
        cell_kw="max_step",
        derived=PAIR,
    ),
    "coincidence.spike_criterion": Row(
        "coincidence._resolve_criterion",
        "cell criterion * epsg_tau input_node input_node2 max_step",
        cell_kw="max_step",
        derived=PAIR,
    ),
    "coincidence.calibrated_gna2": Row(
        "coincidence._calibrate_gna2",
        "cell target * delay bracket rel_tol ceiling samples max_step",
        cell_kw="max_step",
        cells="two",
    ),
    "coincidence.spike_probability": Row(
        "coincidence._probability_trials",
        "cell delays amp * n_trials amp_cv jitter epsg_tau seed "
        "workers executor input_node input_node2 criterion events "
        "dt_inh inh inh_jitter max_step",
        cell_kw="max_step",
        derived=PAIR_INH,
    ),
    "coincidence.spiking_trials": Row(
        "coincidence._trial_spikes",
        "cell event_lists * workers executor criterion max_step",
        cell_kw="max_step",
    ),
    "coincidence.bilateral_spike_probability": Row(
        "coincidence._bilateral_probability",
        "cell delays * n_trials repeats seed workers executor criterion "
        "max_step ** n g g_sd jitter release_p nodes tau rate duration t0",
        cell_kw="max_step",
    ),
    "coincidence.fibre_window": Row(
        "coincidence._fibre_window_trials",
        "cell delays * n_fibres jitter n_trials repeats seed max_step ** "
        "workers executor criterion g g_sd release_p nodes tau rate "
        "duration t0",
        cell_kw="max_step",
        defaults={"seed": 0},  # the old one takes it through its **
        result=co.FibreWindow,
        fields="probability summaries",
        spread=False,
    ),
    "coincidence.itd_tuning": Row(
        "coincidence._itd_sweep",
        "cell itds * n_trials n_syn release_p g jitter seed max_step ** "
        "workers executor criterion g_sd nodes tau rate duration t0",
        cell_kw="max_step",
        defaults={"seed": 0},
        result=co.ItdTuning,
        fields="probability summary",
        spread=False,
    ),
    "coincidence.prepulse_coincident_thresholds": Row(
        "coincidence._prepulse_thresholds",
        "cell pre_dts * g_pre delay epsg_tau rel_tol workers executor "
        "criterion max_step",
        cell_kw="max_step",
        result=co.PrepulseThresholds,
        fields="baseline thresholds",
    ),
}
CASES = [
    (name, cell)
    for name, row in TABLE.items()
    for cell in (
        [
            c
            for c in ("multi", "two", "multi-set", "two-set")
            if c.split("-")[0] in row.cells.split()
        ]
        if "cell" in row.params.split()
        else [None]
    )
]


def where(name):
    """Returns (module, attribute) of a name such as "somatic.fires"."""
    module, attr = name.rsplit(".", 1)
    path = "msoaxon" if module == "msoaxon" else f"msoaxon.{module}"
    return __import__(path, fromlist=[attr]), attr


def resolve(name):
    return getattr(*where(name))


# not the spies; a removed old name's body under its own name
OLD = {row.old: resolve(row.old) for row in TABLE.values()}


def parameters(fn):
    """Returns fn's parameters by name, a ** one left out."""
    ps = inspect.signature(fn).parameters
    return {k: p for k, p in ps.items() if p.kind is not p.VAR_KEYWORD}


def spelled(fn):
    """Returns fn's signature as Row.params spells it."""
    ps = list(inspect.signature(fn).parameters.values())
    words = [p.name for p in ps if p.kind is p.POSITIONAL_OR_KEYWORD]
    only = [p.name for p in ps if p.kind is p.KEYWORD_ONLY]
    words += ["*", *only] if only else []
    return " ".join(words + ["**"] * any(p.kind is p.VAR_KEYWORD for p in ps))


@pytest.fixture
def spied(monkeypatch):
    """Replaces every old function by a spy; returns (calls, results).

    calls gets (old name, its arguments by name, defaults filled in);
    results holds what the spy of a name returns.
    """
    calls, results = [], {}

    def spy(name, signature):
        def called(*args, **kw):
            bound = signature.bind(*args, **kw)
            bound.apply_defaults()
            got = dict(bound.arguments)
            for p in signature.parameters.values():
                if p.kind is p.VAR_KEYWORD:
                    got |= got.pop(p.name)
            calls.append((name, got))
            return results[name]

        return called

    for name, fn in OLD.items():
        monkeypatch.setattr(*where(name), spy(name, inspect.signature(fn)))
    return calls, results


def expected(row, cell, given):
    """Returns the arguments the old function must get, by name.

    Every parameter counts: one the table does not mention must keep its
    old default.
    """
    old = parameters(OLD[row.old])
    want = {k: p.default for k, p in old.items()}
    for k, value in {**row.defaults, **row.sent}.items():
        if row.to.get(k, k) is not None:
            want[row.to.get(k, k)] = value
    if row.to.get("cell"):
        want[row.to["cell"]] = CELLS[cell][0]
    elif cell is not None and "cell" in old:  # a body: the cell resolved
        _, (model, v0, node), kw = CELLS[cell]
        options = {k: given.get(k) for k in row.cell_kw.split()}
        kw = kw | {k: v for k, v in options.items() if v is not None}
        want["cell"] = models._Resolved(model, v0, node, kw)
    elif cell is not None:
        _, (model, v0, node), kw = CELLS[cell]
        site = {"model": model, "v0": v0, "node": node}
        want |= {k: v for k, v in site.items() if k != "model" or k in old}
        spread = row.spread and "model_kw" not in old
        want |= kw if spread else {"model_kw": kw}
    for k, value in given.items():
        if k in row.cell_kw.split():
            continue  # in the cell, above
        if value is None and k in row.sent:
            continue  # as if left out
        if row.to.get(k, k) is not None:
            want[row.to.get(k, k)] = value
    for k, f in row.derived.items():
        want[k] = f(given)
    return want


class Falsy:
    """A marker like mock.sentinel's, but false: `x or default` drops it."""

    def __init__(self, name):
        self.name = name

    def __bool__(self):
        return False

    def __repr__(self):
        return f"Falsy({self.name})"


def parameter(name, k):
    """Returns a parameter by name; one for a ** is further down."""
    for fn in (resolve(name), OLD[TABLE[name].old], *TAKES_STAR):
        if k in parameters(fn):
            return parameters(fn)[k]
    return inspect.Parameter(k, inspect.Parameter.KEYWORD_ONLY)


def is_number(kind):
    """Whether an annotation is of a number, or of numbers."""
    if kind in (float, int, np.ndarray):
        return True
    members = typing.get_args(kind)
    if isinstance(kind, types.UnionType):
        return bool not in members and any(map(is_number, members))
    return bool(members) and is_number(members[0])


# a number for each numeric argument, its own: only plain numbers are taken
# where a number is expected (#431), so no marker object can stand for one
NUMBERS: dict[str, float] = {}


def marker(k, p=None, truth=True):
    """Returns the value to pass for k, whose parameter is p.

    For a bool whose default is True, truth gives False: passing the default
    would hide that the argument is dropped. For a number, a float that no
    other argument has, or 0.0 for the false one.
    """
    if p and p.annotation is bool:
        return truth != (p.default is True)
    if p and is_number(p.annotation):
        return NUMBERS.setdefault(k, 1000.5 + len(NUMBERS)) if truth else 0.0
    # a Morphology is never false
    return getattr(sentinel, k) if truth or k == "morph" else Falsy(k)


def others(k, p):
    """Returns the values worth passing for k beside its true marker."""
    kind = p.annotation
    union = isinstance(kind, types.UnionType)
    kinds = typing.get_args(kind) if union else (kind,)
    real = {int: [0, 1], float: [0.0, 1.0], str: [""], type(None): [None]}
    return [marker(k, p, False)] + [x for t in kinds for x in real.get(t, [])]


# a keyword that each of these takes only through its **: they refuse any
# other before they hand it on
THROUGH = dict.fromkeys(
    (
        "coincidence.bilateral_spike_probability",
        "coincidence.fibre_window",
        "coincidence.itd_tuning",
    ),
    "t0",
)


def spread_names(name):
    """Returns the words of Row.params, and a further keyword for a **."""
    names = TABLE[name].params.split()
    return names + [THROUGH.get(name, "further")] * ("**" in names)


def choices(options):
    """Yields each one of options alone, each two, all but each, and all.

    So a fault shows that depends on another option being given or not.
    """
    n = len(options)
    for k in sorted({1, 2, n - 1, n} & set(range(1, n + 1))):
        yield from itertools.combinations(options, k)


def check(name, cell, spied, options=(), truth=True, values=None):
    """Calls a new name with a marker per argument; checks the old call.

    options are the optional arguments to pass; truth says whether the
    markers, the old result's too, are true; values are passed instead of
    the markers of their names.
    """
    row, (calls, results), new = TABLE[name], spied, resolve(name)
    names = spread_names(name)
    defaults = {k: p.default for k, p in parameters(new).items()}
    given = {
        k: marker(k, parameter(name, k), truth)
        for k in names
        if k not in ("cell", "*", "**")
        and (k in options or defaults.get(k) is inspect.Parameter.empty)
    }
    given |= values or {}
    values = {**given, "cell": cell and CELLS[cell][0]}
    n = names.index("*") if "*" in names else len(names)
    first = list(itertools.takewhile(values.__contains__, names[:n]))
    args = [values.pop(k) for k in first]
    kw = {k: v for k, v in values.items() if k in given}

    fields = {k: marker(f"old_{k}", truth=truth) for k in row.fields.split()}
    raw = marker("old_result", truth=truth)
    if row.result:
        raw = fields if row.raw is dict else tuple(fields.values())
    results[row.old] = raw
    calls.clear()
    got = new(*args, **kw)
    assert calls == [(row.old, expected(row, cell, given))], given
    if row.result is None:
        assert got is raw
        return
    assert type(got) is row.result and got._fields == tuple(fields)
    off = {
        k: None for k, option in row.only_if.items() if not given.get(option)
    }
    assert got._asdict() == {**fields, **off}


def optional(name):
    """Returns a new name's optional arguments, those for its ** too."""
    empty = inspect.Parameter.empty
    required = {
        k for k, p in parameters(resolve(name)).items() if p.default is empty
    }
    return [
        k
        for k in spread_names(name)
        if k not in required and k not in ("*", "**")
    ]


@pytest.mark.parametrize(("name", "cell"), CASES)
def test_every_argument_reaches_the_old_function(name, cell, spied):
    for options in choices(optional(name)):
        check(name, cell, spied, options)
        check(name, cell, spied, options, truth=False)


@pytest.mark.parametrize(("name", "cell"), CASES)
def test_left_out_arguments_get_the_old_defaults(name, cell, spied):
    check(name, cell, spied)
    check(name, cell, spied, truth=False)


@pytest.mark.parametrize("name", TABLE)
def test_every_value_reaches_the_old_function(name, spied):
    # one argument at a time with its other values (False, 0, 1, None, ...)
    # and the others true, then one true and the others false: so a fault
    # shows that depends on the value of the argument or of another one
    row = TABLE[name]
    cell = row.cells.split()[0] if "cell" in row.params.split() else None
    every = optional(name)
    ps = {
        k: parameter(name, k)
        for k in spread_names(name)
        if k not in ("cell", "*", "**")
    }
    required = [k for k in ps if k not in every]
    for options in ((), *choices(every)):
        # the required ones too, but not for each two
        vary = options if 0 < len(options) < len(every) else required + every
        for k in (k for k in vary if k in options or k in required):
            for value in others(k, ps[k]):
                check(name, cell, spied, options, values={k: value})
            true = {k: marker(k, ps[k])}
            check(name, cell, spied, options, truth=False, values=true)


@pytest.mark.parametrize(
    "name", [k for k, row in TABLE.items() if "cell" in row.params.split()]
)
def test_each_cell_field_alone_reaches_the_old_function(name, spied):
    for cell in (c for c in CELLS if c.split()[0] in TABLE[name].cells.split()):
        check(name, cell, spied)
        check(name, cell, spied, optional(name))


@pytest.mark.parametrize(
    "name", [k for k, row in TABLE.items() if row.result is None]
)
def test_none_comes_back_as_none(name, spied):
    row, cell = TABLE[name], TABLE[name].cells.split()[0]
    required = {
        k: CELLS[cell][0] if k == "cell" else marker(k, p)
        for k, p in parameters(resolve(name)).items()
        if p.default is inspect.Parameter.empty
    }
    spied[1][row.old] = None
    assert resolve(name)(**required) is None


@pytest.mark.parametrize("name", TABLE)
def test_signature(name):
    row, new = TABLE[name], resolve(name)
    named, stars, _ = row.params.partition("**")
    assert spelled(new) == named + stars
    old = {k: p.default for k, p in parameters(OLD[row.old]).items()}
    for k, p in parameters(new).items():
        if k == "cell":
            assert p.default is inspect.Parameter.empty
        else:
            assert p.default == row.defaults.get(k, old.get(row.to.get(k, k)))


EXPORTED = {
    *("Event", "Fractions", "Multi", "Spike", "SynParams", "Two"),
    "Cell",
    "FiresWithoutInputError",
    *("NotAtRestWarning", "ShortInputWarning", "StimulusWarning"),
    *("SearchLimitWarning", "ShortLeadWarning", "UnstableRestWarning"),
    "__version__",
    *("batch_part", "get_model", "join_batch"),
    *("batch", "map_tasks", "mso_axon", "process_pool", "run", "two_cpt"),
    "compare",
}


def test_the_exported_names():
    """A class left out of __all__ is missing after a star import only."""
    assert set(msoaxon.__all__) == EXPORTED
    assert len(msoaxon.__all__) == len(EXPORTED)
    got = {}
    exec("from msoaxon import *", got)  # noqa: S102
    assert got.keys() - {"__builtins__"} == EXPORTED


def test_the_package_help_has_no_removed_switch():
    assert "model=" not in msoaxon.__doc__
    assert "passive_response(Two(v0=-60.0))" in msoaxon.__doc__


def test_every_new_name_has_a_row():
    public = {
        f"{m.__name__.removeprefix('msoaxon.')}.{k}"
        for m in MODULES
        for k, f in vars(m).items()
        if inspect.isfunction(f) and f.__module__ == m.__name__
        if not k.startswith("_")
    }
    assert public >= OWN
    assert public - set(OLD) - HELPERS - OWN == set(TABLE)
    # the package's own: batch has its test in test_batch.py
    kept = {"map_tasks", "mso_axon", "process_pool", "two_cpt"}
    top = {
        k
        for k in msoaxon.__all__
        if inspect.isfunction(f := getattr(msoaxon, k))
        and f not in OLD.values()
    }
    # get_model has its test in test_cards.py, compare in test_compare.py
    new = {"batch", "batch_part", "compare", "get_model"}
    assert top - kept == new | {"join_batch", "run"}


RUN_ARGS = ("stim", "start", "stop", "amp", "t_end")
RUN_OPTIONS = {"input_node": 1, "syn": None, "input_node2": None}


def test_run_hands_every_argument_to_the_run(monkeypatch):
    seen = []
    monkeypatch.setattr(
        _dispatch, "_run", lambda *a, **kw: seen.append((a, kw)) or "out"
    )
    cell = Two(v0=-60.0)
    ps = parameters(msoaxon.run)
    args = [marker(k, ps[k]) for k in RUN_ARGS]
    # the models' numbers, which run hands on in its keywords
    number = inspect.Parameter(
        "x", inspect.Parameter.KEYWORD_ONLY, annotation=float
    )
    extra = {k: marker(k, number) for k in ("max_step", "stop_on_spike")}
    for given in ({}, {k: marker(k, ps[k]) for k in RUN_OPTIONS}):
        seen.clear()
        assert msoaxon.run(cell, *args, **given, **extra) == "out"
        ((a, kw),) = seen
        # the cell as it is: _run resolves it; then run's own, by position
        # only: what it captured before its keywords were compared (#487)
        assert a == (cell, *args, {})
        assert kw == {**RUN_OPTIONS, **given, **extra}


@pytest.mark.parametrize(
    "cell",
    [
        Multi(),
        Multi(
            v0=-60.0,
            node=5,
            model_type="passive",
            morph=multi.with_axon(ais_start=4.0),
            membrane={"soma_klt_scale": 0.5},
            tol=1e-7,
        ),
        Two(),
        Two(
            v0=-60.0,
            node=5,
            model_type="passive",
            params={"gC": 50.0},
            tol=1e-7,
        ),
    ],
)
def test_run_hands_every_field_of_the_cell_to_the_model(cell, monkeypatch):
    seen = []
    monkeypatch.setattr(
        _dispatch, "_simulate", lambda *a, **kw: seen.append((a, kw)) or "out"
    )
    syn = synaptic.SynParams(t_end=7.0)
    assert msoaxon.run(cell, "step", 5.0, 6.0, 1.0, 7.0, syn=syn) == "out"
    ((a, kw),) = seen
    model = "multi" if isinstance(cell, Multi) else "two"
    assert a == (model, "step", 5.0, 6.0, 1.0, cell.node, 7.0, cell.v0, 1, syn)
    want = {"model_type": cell.model_type, "tol": cell.tol, "input_node2": None}
    if model == "two":
        want |= dict(cell.params or ())
    elif cell.membrane is not None:
        mem = multi.membrane(cell.v0, morph=cell.morph, **dict(cell.membrane))
        want |= {"mem": kw["mem"], "morph": cell.morph}
        assert multi._contents(kw["mem"]) == multi._contents(mem)
    assert kw == want


def test_refusals():
    with pytest.raises(TypeError, match="keyword argument 'mode'"):
        msoaxon.run(Two(), "step", 5.0, 10.0, 1.0, 15.0, mode="native")
    with pytest.raises(TypeError, match="needs a Multi"):
        ini.initiation_fractions(Two())
    with pytest.raises(TypeError, match="needs a Two"):
        co.calibrated_gna2(Multi(), 45.0)


# cheap arguments for each new name that takes a **
FEW = {"n_trials": 1, "workers": 1}
STARRED = {
    "msoaxon.run": (["step", 5.0, 6.0, 1.0, 7.0], {}),
    "coincidence.bilateral_spike_probability": ([[0.0]], FEW),
    "coincidence.fibre_window": ([[0.0]], {**FEW, "repeats": 1}),
    "coincidence.itd_tuning": ([[0.0]], {**FEW, "n_syn": 1, "release_p": 1.0}),
}


@pytest.mark.parametrize(
    "name", [k for k, row in TABLE.items() if "**" in row.params]
)
def test_no_name_takes_a_seed_its_signature_hides(name):
    # batch passes a seed only to a quantity whose signature has one
    args, kw = STARRED[name]
    if "seed" in parameters(resolve(name)):
        resolve(name)(Two(), *args, seed=1, **kw)
    else:
        with pytest.raises(TypeError, match="seed"):
            resolve(name)(Two(), *args, seed=1, **kw)


# each reaches the Rust extension, which the spies above cannot show
CHEAP = {
    "run": lambda: msoaxon.run(TWO, "step", 5.0, 6.0, 1.0, 7.0),
    "step_fires": lambda: somatic.step_fires(TWO, 6000.0),
    "step_response": lambda: somatic.step_response(TWO, 6000.0),
    "ap_amplitude": lambda: somatic.ap_amplitude(TWO, 6000.0),
    "rheobase_current": lambda: somatic.rheobase_current(TWO, rel_tol=0.1),
    "passive_response": lambda: measure.passive_response(TWO, n_grid=2001),
    "train_resistance": lambda: measure.train_resistance(TWO, n=1),
    "spike_sites": lambda: ini.spike_sites(
        np.array([0.0, 1.0]), np.zeros((2, 315))
    ),
    "coincident_threshold": lambda: co.coincident_threshold(TWO, rel_tol=0.1),
    "coincidence_window": lambda: co.coincidence_window(
        TWO, 0.1, threshold=48.0, delay_tol=0.1
    ),
    "coincidence_window_edges": lambda: co.coincidence_window_edges(
        TWO, 0.1, events=PAIR, reference=(0.0, 48.0), delay_tol=0.1
    ),
    "threshold_curve_width": lambda: co.threshold_curve_width(
        [0.0, 0.4], [50.0, 60.0], 0.1
    ),
    "axon_spike_height": lambda: co.axon_spike_height(TWO),
    "spiking_trials": lambda: co.spiking_trials(
        TWO, [PAIR(0.0, 60.0)], workers=1
    ),
    "spike_probability": lambda: co.spike_probability(
        TWO, [0.0], 60.0, n_trials=2, workers=1
    ),
    "soma_impedance": lambda: R.soma_impedance(TWO, 500.0, cycles=2),
    "sine_threshold_current": lambda: R.sine_threshold_current(
        TWO, 500.0, dur=5.0, rel_tol=0.1
    ),
    "epsg_train_threshold_conductance": lambda: (
        R.epsg_train_threshold_conductance(TWO, 500.0, dur=5.0, rel_tol=0.1)
    ),
}
TWO, PAIR = Two(), synaptic.PairSource()


@pytest.fixture
def no_rust(monkeypatch, fresh_quiet_cache):  # noqa: ARG001
    """A stand-in for the extension that fails whatever is asked of it."""

    class Rust:
        def __getattr__(self, attr):
            raise AssertionError(f"reached msoaxon_core.{attr}")

    with monkeypatch.context() as m:
        m.setattr(_fast, "_ext", Rust())
        m.setattr(co, "_HEIGHTS", type(co._HEIGHTS)())  # none cached
        yield


@pytest.mark.parametrize("name", CHEAP)
@pytest.mark.usefixtures("no_rust")
def test_every_call_reaches_rust(name):
    with pytest.raises(AssertionError, match="reached msoaxon_core"):
        CHEAP[name]()
