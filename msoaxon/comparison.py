"""Models side by side: one table from the same inputs (#626).

Compare(models) holds the models, and each run(protocol) of it runs
what the package already has on each model and puts the numbers in one
table, a Comparison:

    models = msoaxon.Compare({"multi": Multi(), "two": Two()})
    usual = models.run()
    strong = models.run(Protocol(name="strong", step_pa=5000.0))
    (usual + strong).to_csv("models.csv")

Two tables added are one table, side by side: the `inputs` of a row, the
name of its Protocol, says which comparison the row is from, so each
Protocol of such a table needs its own name. The quantities:

    input_resistance_mohm, time_constant_ms   measure.passive_response
    threshold_pa    somatic.rheobase_current: the smallest 100 ms step
                    into the soma that makes a spike
    spiked          a 100 ms step of the protocol's step_pa: 1 for
                    a spike that starts when the step does or after, 0
                    for none. A spike before the step is not counted.
                    It needs no threshold, so a cell that fires with no
                    input has this row too: 1 if it fires again after
                    the step's start, by the step or by itself
    window_ms       coincidence.coincidence_window at the protocol's
                    margin: the two-input window

There are two sets of inputs. One Protocol for all models compares
them; COMMON is the package's. A dict of one Protocol for each model
gives each its paper's own inputs, to check a model against its paper.

A spike is read by two rules (RULES), and every row says which:

    paper    the rule of the two papers, a Multi's and a Two's own: the
             compartment `node` rises 10 mV above the soma. A Cell has
             no paper, so its rows of this rule hold that reason.
    common   the same for every model: `node` rises 23.5 mV above the
             voltage it had at the start of the run. It is a Cell's own
             rule.

A passive cell passes that height with a large enough step, and so
does one that only rectifies: 23.5 mV over 79.6 MOhm is 295 pA. So the
common rule asks first, without a run, whether the model has anything
that can drive a spike: a channel whose gates move in the run and whose
reversal is above 0 mV. In a Multi and a Two that is the sodium: a
model_type that lets its gates move, and a density or conductance above
0 somewhere. In a Cell it is any channel of its list by its reversal
(ena, ek, or the file's own). A model without one cannot spike: its
threshold, `spiked` and window by the common rule hold that reason
(_CANNOT_SPIKE) and no number.

Every other model has the plain number by the plain definition, and no
other check is made. Two things are then in that number, and the reader
must know them:

    a graded spike   near 23.5 mV the spike of a cell with weak sodium
                     can be graded: its height grows with the step, and
                     the threshold is where it passes 23.5 mV, not where
                     an all-or-none spike starts.
    a moving rest    a cell that does not start at its rest (it gives
                     NotAtRestWarning) moves by itself as well, and the
                     rule reads from the start of the run: the number
                     holds that movement and the step's together.

A Multi and a Two cannot be searched by the common rule yet (#634), so
their threshold by it is found here: the package's search
(_bisect.smallest_crossing, which tries the largest step itself) over
plain runs, each read above its start. `spiked` by the common rule is
read off one such run, from the start of the step on, for every model.
A Multi's and a Two's window by the common rule is not found: the row
says so.

The inputs of these measures are a current step into the soma and
EPSGs, for which the two input scales of a run ("area" and "none") are
the same input. Every row says that too (SCALE).

A row has a value or a reason, never neither: a search that finds no
spike, and a model that raises an error, leave the reason in the row,
and the other rows and models are not lost.
"""

import csv
import dataclasses
import io
import math
import os
import pathlib
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from msoaxon import (
    _bisect,
    _cell,
    _checks,
    _common,
    _dispatch,
    _general_cell,
    _parts,
    coincidence,
    constants,
    measure,
    models as _models,
    multi,
    somatic,
    synaptic,
)

RULES = ("paper", "common")
PAPER_MV = float(_common.FACTOR)  # [mV] above the soma
COMMON_MV = _general_cell.SPIKE_MV  # [mV] above the start of the run
# the steps of a threshold's search [pA]: the first and the largest
_GUESS_PA = 2000.0
_CEILING_PA = 1e6
_CANNOT_SPIKE = (
    "the model cannot spike: no channel whose gates move in the run has "
    "a reversal above 0 mV (no sodium)"
)
SCALE = "area or none: the same for this input"
CSV_COLUMNS = (
    *("model", "inputs", "quantity", "value"),
    *("spike_rule", "criterion_mv", "input_scale", "reason"),
)
_NO_PAPER = (
    "a Cell has no paper: its spike rule is the common one, 23.5 mV "
    "above the start of the run"
)
_NO_WINDOW = (
    "the window by the common rule needs a search that reads a Multi or "
    "a Two above its start, which is not there yet (#634)"
)


def _named(what: str, name: Any) -> None:
    """Raises for a name that is no text on one line."""
    if not isinstance(name, str):
        raise TypeError(f"{what} must be text, got {name!r}")
    if not name:
        raise ValueError(f"{what} must not be empty")
    if "\n" in name or "\r" in name:
        raise ValueError(f"{what} must be on one line, got {name!r}")


def _number(
    name: str,
    value: Any,
    words: str,
    ok: Callable[[Any], bool] = lambda _: True,
) -> None:
    """Raises for what is no finite number, or not `ok` for its field."""
    plain = isinstance(value, (int, float)) and not isinstance(value, bool)
    if not (plain and math.isfinite(value) and ok(value)):
        raise ValueError(f"{name} must be {words}, got {value!r}")


@dataclasses.dataclass(frozen=True)
class Protocol:
    """One set of inputs: what Compare.run gives each measure.

    Every field is checked when the Protocol is made, with the bounds of
    the measure that takes it, so a wrong number is refused also where
    no measure would be run with it.

    Attributes:
        name: What the table calls these inputs: text on one line.
        small_step_pa: The step of the input resistance and the time
            constant [pA], small enough for a linear response; not 0.
        step_pa: The 100 ms step that the table says "spiked" of [pA].
        margin: How far above the coincident threshold the pair of
            EPSGs is for the window, as a fraction; above 0.
        epsg_tau_ms: The EPSG's (rise, decay) time constants [ms]: two
            numbers above 0 that differ.
        max_delay_ms: The largest delay tried for the window [ms]; 0 or
            above.
        spike_rules: The rules to read a spike by: a tuple or a list of
            RULES, each once.

    Raises:
        ValueError: For an empty name or one of more lines, a number
            that is not finite or out of its bounds, no rule, a rule
            that is not of RULES, or one given twice.
        TypeError: For a name that is no text, or spike_rules that are
            no tuple and no list.
    """

    name: str = "common"
    small_step_pa: float = -2.0
    step_pa: float = 4000.0
    margin: float = 0.03
    epsg_tau_ms: tuple[float, float] = synaptic.EPSG_TAU
    max_delay_ms: float = 1.0
    spike_rules: tuple[str, ...] = RULES

    def __post_init__(self) -> None:
        """Checks every field."""
        _named("a Protocol's name", self.name)
        _number(
            *("small_step_pa", self.small_step_pa),
            *("a finite step, not 0", lambda x: x != 0),
        )
        _number("step_pa", self.step_pa, "a finite step")
        _number(
            *("margin", self.margin),
            *("finite and above 0", lambda x: x > 0),
        )
        _number(
            *("max_delay_ms", self.max_delay_ms),
            *("finite and 0 or above", lambda x: x >= 0),
        )
        words = "two finite time constants above 0 that differ"
        pair = self.epsg_tau_ms
        if not (isinstance(pair, (tuple, list)) and len(pair) == 2):
            raise ValueError(f"epsg_tau_ms must be {words}, got {pair!r}")
        rise, decay = pair = tuple(pair)  # read once; the default as it is
        _number("epsg_tau_ms", rise, words, lambda x: x > 0)
        _number("epsg_tau_ms", decay, words, lambda x: x > 0 and x != rise)
        object.__setattr__(self, "epsg_tau_ms", pair)
        rules = self.spike_rules
        if not isinstance(rules, (tuple, list)):
            raise TypeError(
                f"spike_rules must be a tuple or a list of rules of {RULES}"
                f", got {rules!r}"
            )
        if not rules or any(rule not in RULES for rule in rules):
            raise ValueError(
                f"spike_rules must be one or both of {RULES}, got {rules!r}"
            )
        if len(set(rules)) < len(rules):
            raise ValueError(f"spike_rules has a rule twice: {rules!r}")
        object.__setattr__(self, "spike_rules", tuple(rules))


COMMON = Protocol()


@dataclasses.dataclass(frozen=True)
class Row:
    """One number of the table, or the reason that there is none.

    Attributes:
        model: The model's name.
        inputs: The name of its Protocol.
        quantity: What was measured, with its unit (see the module).
        value: The number; None if there is none, and then `reason`
            says why.
        spike_rule: "paper" or "common"; "none" for a quantity that
            needs no spike.
        criterion_mv: The height of a spike by that rule [mV], or None.
        input_scale: The input scale of the runs (SCALE).
        reason: Why there is no value; empty if there is one.
    """

    model: str
    inputs: str
    quantity: str
    value: float | None
    spike_rule: str
    criterion_mv: float | None
    input_scale: str
    reason: str


class _NoRuleError(Exception):
    """A model has no such spike rule: the message is the row's reason."""


def _text(value: Any) -> str:
    return "none" if value is None else repr(value)


@dataclasses.dataclass(frozen=True)
class Comparison:
    """Compare.run's result: the table, a row for each number.

    Attributes:
        rows: The rows, model by model in the order given.
    """

    rows: tuple[Row, ...]

    def row(
        self,
        model: str,
        quantity: str,
        spike_rule: str = "none",
        *,
        inputs: str | None = None,
    ) -> Row:
        """Returns the one row of a model, a quantity and a spike rule.

        Args:
            model: The model's name.
            quantity: What was measured (see the module).
            spike_rule: "paper" or "common"; "none" for a quantity that
                needs no spike.
            inputs: The name of the Protocol, for a table of several
                comparisons; None where the table has one.

        Raises:
            KeyError: If the table has no such row.
            ValueError: If it has several, of different inputs, and
                `inputs` does not say which.
        """
        key = (model, quantity, spike_rule)
        found = [
            row
            for row in self.rows
            if (row.model, row.quantity, row.spike_rule) == key
            and inputs in (None, row.inputs)
        ]
        if not found:
            raise KeyError(key if inputs is None else (*key, inputs))
        if len(found) > 1:
            names = ", ".join(repr(row.inputs) for row in found)
            raise ValueError(
                f"the table has this row for the inputs {names}: say which "
                "with inputs="
            )
        return found[0]

    def __add__(self, other: Any) -> "Comparison":
        """Two tables as one, side by side: this one's rows, then other's.

        A row's `inputs` says which comparison it is from.

        Raises:
            ValueError: If both tables have a row of the same model and
                the same inputs: give each Protocol its own name.
        """
        if not isinstance(other, Comparison):
            return NotImplemented
        mine = {(row.model, row.inputs) for row in self.rows}
        for row in other.rows:
            if (row.model, row.inputs) in mine:
                raise ValueError(
                    f"both tables have rows of the model {row.model!r} "
                    f"with the inputs {row.inputs!r}: give the Protocol of "
                    "each comparison its own name"
                )
        return Comparison(self.rows + other.rows)

    def _lines(self) -> list[tuple[str, ...]]:
        return [
            (
                *(row.model, row.inputs, row.quantity, _text(row.value)),
                *(row.spike_rule, _text(row.criterion_mv)),
                *(row.input_scale, row.reason),
            )
            for row in self.rows
        ]

    def __str__(self) -> str:
        """The table as text: a line for each row, the columns aligned."""
        lines = [CSV_COLUMNS[:6] + CSV_COLUMNS[7:]]
        lines += [line[:6] + line[7:] for line in self._lines()]
        widths = [max(map(len, column)) for column in zip(*lines, strict=True)]
        return "\n".join(
            "  ".join(map(str.ljust, line, widths)).rstrip() for line in lines
        )

    def to_csv(self, path: Any) -> None:
        """Writes the table to a .csv file, with CSV_COLUMNS as its head.

        A number is written with every digit; "none" stands where there
        is no number, and the reason is in the last column.

        Args:
            path: The file; one that exists is replaced.

        Raises:
            ValueError: For a name that does not end in .csv.
            OSError: If the file cannot be written; an old file is then
                as it was.
        """
        if os.path.splitext(os.fspath(path))[1].lower() != ".csv":
            raise ValueError(
                f"the file's name must end in .csv, got {path!r}: "
                "Comparison.to_csv writes CSV files only"
            )
        text = io.StringIO(newline="")
        writer = csv.writer(text, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        writer.writerows(self._lines())
        _parts._written(pathlib.Path(path), text.getvalue().encode("utf-8"))


def _reason(error: BaseException) -> str:
    """An error as a row's reason: its kind and its first line."""
    if isinstance(error, _NoRuleError):
        return str(error)
    first = str(error).strip().splitlines() or [""]
    return f"{type(error).__name__}: {first[0]}".rstrip(": ")


def _dense(morph: Any) -> bool:
    """Whether a morphology has sodium in a compartment or more."""
    return bool(np.any(np.asarray(morph.g_na) > 0.0))


def _drives(cell: Any, general: bool) -> bool:
    """Whether a cell has a channel that can drive a spike.

    One whose gates move in the run and whose reversal is above 0 mV,
    read without a run from what the package itself made of the cell
    (models._resolve, _cell.built). A Multi and a Two have one such
    channel, the sodium (multi.V_NA and a Two's ENa, 69 mV): their h
    current reverses below 0 mV and their potassium at -90. A frozen
    sodium (a model_type without its gates) stays the constant
    conductance of the rest, and drives nothing.

    Args:
        cell: The model.
        general: Whether it is a Cell, else a Multi or a Two.
    """
    if general:
        data, files = _cell.built(cell)
        for entry in data["channels"]:  # each is in a compartment or more
            file = files[entry["channel"]]
            reversal = file.reversal_mv
            if file.ion != "nonspecific":
                reversal = data[f"e_{file.ion}_mv"]
            if reversal > 0.0:
                return True
        return False
    # a Two's gNa2 need not be calibrated here: the searches say that
    resolved = _models._resolve(cell, uncalibrated=True)
    kind, kw = resolved.model, resolved.kw
    if kind == "two":
        if kw["model_type"] not in _common.TWO_NA_MODEL_TYPES:
            return False
        soma, axon = kw.get("na1"), kw.get("gNa2")
        soma = constants.NA_FRAC[0] if soma is None else soma
        # no gNa2 given: the model's own, 25.5 nS and more
        return bool(soma > 0.0 or axon is None or axon > 0.0)
    moves = multi.ACTIVE_GATES[kw["model_type"]][0]
    morph = kw["mem"].morph if "mem" in kw else kw.get("morph", multi.LUMPED)
    return bool(moves and multi.V_NA > 0.0 and _dense(morph))


def _above_start(cell: Any, amp: float) -> tuple[np.ndarray, np.ndarray]:
    """A step's run: the times [ms], and `node` above its start [mV]."""
    t, x = _dispatch.run(
        cell, "step", somatic.START, somatic.STOP, amp, somatic.T_END
    )
    own = x[:, _dispatch.axon_column(cell)]
    return t, own - own[0]


def _respond(cell: Any, amp: float) -> tuple[bool, float]:
    """A search's run by the common rule: (spiked, the largest rise)."""
    peak = float(_above_start(cell, amp)[1].max())
    return peak >= COMMON_MV, peak


def _threshold(cell: Any, searched: bool, _: "Protocol") -> float | str:
    """The step threshold [pA]: the package's search, or the common rule.

    Both searches try _CEILING_PA itself before they give up, and both
    raise FiresWithoutInputError for a cell that spikes with no step.
    """
    if searched:
        found = somatic.rheobase_current(
            cell, guess=_GUESS_PA, ceiling=_CEILING_PA
        )
    else:
        found = _bisect.smallest_crossing(
            lambda amp: _respond(cell, amp),
            *(_GUESS_PA, _CEILING_PA, 1e-4, COMMON_MV),
            descent=2.0,
        )
    if math.isinf(found):
        return (
            f"no spike by this rule up to {_CEILING_PA:g} pA, the largest "
            "step tried"
        )
    return found


def _spiked(cell: Any, searched: bool, p: Protocol) -> float:
    """1 if a spike starts at the step's start or after, else 0.

    By the papers' rule it is step_response's answer. By the common
    rule it is read here off one plain run, for a Cell too: its
    step_response also counts a spike before the step (seen 1 Jan 2027).
    """
    if searched and not _models._of(cell).from_start:
        return float(somatic.step_response(cell, p.step_pa).spiked)
    t, rise = _above_start(cell, p.step_pa)
    above = rise >= COMMON_MV
    starts = above[1:] & ~above[:-1] & (t[1:] >= somatic.START)
    return float(starts.any())


def _window(cell: Any, searched: bool, p: Protocol) -> float | str:
    if not searched:
        return _NO_WINDOW
    found = coincidence.coincidence_window(
        cell, p.margin, epsg_tau=p.epsg_tau_ms, max_delay=p.max_delay_ms
    )
    if math.isinf(found.threshold):
        return "no pair of EPSGs fires the model by this rule"
    if math.isnan(found.width):
        return (
            f"the pair still fires the model {p.max_delay_ms:g} ms apart, "
            "the largest delay tried"
        )
    return found.width


def _measured(
    cell: Any, p: Protocol
) -> list[tuple[str, str, Callable[[], Any]]]:
    """Each number to find: (quantity, rule, how), nothing run yet."""
    passive: dict[str, measure.Passive] = {}

    def response(field: str) -> float:
        if not passive:  # one run for the two numbers
            passive[""] = measure.passive_response(cell, amp=p.small_step_pa)
        return getattr(passive[""], field)

    out: list[tuple[str, str, Callable[[], Any]]] = [
        ("input_resistance_mohm", "none", lambda: response("rin_steady")),
        ("time_constant_ms", "none", lambda: response("tau")),
    ]
    drives: list[bool] = []
    for rule in p.spike_rules:

        def found(
            how: Callable[[Any, bool, Protocol], float | str],
            rule: str = rule,
        ) -> float | str:
            """A measure by a rule; by the common one only with a drive."""
            # whether the rule is the one the cell's searches read by
            common = bool(_models._of(cell).from_start)
            if common and rule == "paper":
                raise _NoRuleError(_NO_PAPER)
            if rule == "common":
                if not drives:  # read once for the model
                    drives.append(_drives(cell, common))
                if not drives[0]:
                    return _CANNOT_SPIKE
            return how(cell, common == (rule == "common"), p)

        out += [
            ("threshold_pa", rule, lambda found=found: found(_threshold)),
            ("spiked", rule, lambda found=found: found(_spiked)),
            ("window_ms", rule, lambda found=found: found(_window)),
        ]
    return out


@dataclasses.dataclass(frozen=True, repr=False)
class Compare:
    """Several models, to compare as often as wanted.

    See the module for the quantities, the two spike rules and the input
    scale. The object is a plain value: it holds the models as they were
    given, so a dict that changes later changes nothing here, and it
    keeps no result: every run() measures anew.

    Attributes:
        models: Given as a dict of the models by name, each a Multi, a
            Two or a Cell; held as the (name, model) pairs in the order
            given, which is the order of the table.

    Raises:
        TypeError: If models is no dict with text for names.
        ValueError: For no model, or a name that is empty or of more
            lines.
    """

    models: Mapping[str, Any] | tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        """Checks the names and keeps the pairs."""
        models = self.models
        if not isinstance(models, Mapping):
            raise TypeError(
                f"models must be a dict of the models by name, got {models!r}"
            )
        if not models:
            raise ValueError("models must have at least one model")
        pairs = tuple(models.items())  # read once
        for name, _ in pairs:
            _named("a model's name", name)
        object.__setattr__(self, "models", pairs)

    def __repr__(self) -> str:
        """The call that makes this object again."""
        return f"Compare({dict(self.models)!r})"

    def run(
        self, protocol: Protocol | Mapping[str, Protocol] = COMMON
    ) -> Comparison:
        """Measures each model with a set of inputs, into one table.

        A model that cannot give a number, or raises an error, has the
        reason in its row; the others are measured all the same.

        Args:
            protocol: The inputs: one Protocol for all the models, by
                default COMMON, or a dict with one for each model's
                name, its paper's own.

        Returns:
            The Comparison: its rows, its text (str) and to_csv. Two of
            them added are one table of both.

        Raises:
            TypeError: If protocol is no Protocol and no dict of them.
            ValueError: For a model without inputs.
        """
        given = []  # every model's inputs, before the first run
        for name, cell in self.models:
            p = protocol
            if isinstance(protocol, Mapping):
                if name not in protocol:
                    raise ValueError(f"protocol has no inputs for {name!r}")
                p = protocol[name]
            if not isinstance(p, Protocol):
                raise TypeError(
                    "protocol must be a Protocol, or a dict of one for "
                    f"each model, got {p!r}"
                )
            given.append((name, cell, p))
        return Comparison(tuple(_rows(given)))


def _rows(given: list[tuple[str, Any, Protocol]]) -> list[Row]:
    """The rows of the models, each with its inputs."""
    rows = []
    for name, cell, p in given:
        for quantity, rule, find in _measured(cell, p):
            try:
                value, reason = find(), ""
            except Exception as error:  # noqa: BLE001 (any, as a reason)
                _checks.let_handlers_pass()
                value, reason = None, _reason(error)
            if isinstance(value, str):
                value, reason = None, value
            elif value is not None:
                value = float(value)
            height = {"none": None, "paper": PAPER_MV, "common": COMMON_MV}
            rows.append(
                Row(
                    *(name, p.name, quantity, value, rule, height[rule]),
                    *(SCALE, reason),
                )
            )
    return rows
