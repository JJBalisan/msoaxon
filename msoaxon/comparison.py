"""Models side by side: one table from the same inputs (#626).

compare(models, protocol) runs what the package already has on each
model and puts the numbers in one table:

    input_resistance_mohm, time_constant_ms   measure.passive_response
    threshold_pa    somatic.rheobase_current: the smallest 100 ms step
                    into the soma that makes a spike
    spiked          somatic.step_response at the protocol's step_pa:
                    1 for a spike that comes after the step starts, 0
                    for none. A spike before the step is not counted: a
                    cell that fires with no input has 1 only if the step
                    adds a spike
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

A passive cell passes that height with a large enough step, and so does
one that only rectifies. So a threshold by the common rule is checked:
the peak rise at ABOVE (1.1) times the threshold is compared with the
rise at half that step. A voltage that follows its input grows at most
as the step does, 2 times; a spike grows far more. Below SPIKE_GROWTH
(3.5 times) the row has no number but the reason "the voltage follows
the step: no spike", and so have `spiked` and the window of that model
by the common rule, which need the threshold first. Measured (1 Jan
2027): passive Cells 2.000 exactly, a passive Multi 1.94, a Multi and
two Cells with KLT and no sodium 1.50 to 1.59; with a spike a Multi
5.65 (default 5.69), a Two 5.78, the Cells rebuilt from them the same,
a small Cell 33.9. The limit is 1.75 times the largest of the first
and 0.62 of the smallest of the second. At 1.02 times the threshold
the spikes still give 4.3 and more.

A Multi and a Two cannot be searched by the common rule yet (#634), so
their threshold by it is found here: the package's plain search
(_bisect.smallest_firing) over plain runs, each read above its start.
Their window by the common rule is not found: the row says so.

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
import pathlib
from collections.abc import Callable, Mapping
from typing import Any

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _dispatch,
    _general_cell,
    _parts,
    coincidence,
    measure,
    models as _models,
    somatic,
    synaptic,
    trains,
)

RULES = ("paper", "common")
PAPER_MV = float(_common.FACTOR)  # [mV] above the soma
COMMON_MV = _general_cell.SPIKE_MV  # [mV] above the start of the run
# the check of a threshold by the common rule (see the module): the step
# as a multiple of the threshold, and the least that the peak rise grows
# from half that step to it if there is a spike
ABOVE = 1.1
SPIKE_GROWTH = 3.5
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


@dataclasses.dataclass(frozen=True)
class Protocol:
    """One set of inputs: what compare() gives each measure.

    Attributes:
        name: What the table calls these inputs.
        small_step_pa: The step of the input resistance and the time
            constant [pA], small enough for a linear response.
        step_pa: The 100 ms step that the table says "spiked" of [pA].
        margin: How far above the coincident threshold the pair of
            EPSGs is for the window, as a fraction.
        epsg_tau_ms: The EPSG's (rise, decay) time constants [ms].
        max_delay_ms: The largest delay tried for the window [ms].
        spike_rules: The rules to read a spike by, of RULES.

    Raises:
        ValueError: For an empty name, or rules that are not of RULES.
    """

    name: str = "common"
    small_step_pa: float = -2.0
    step_pa: float = 4000.0
    margin: float = 0.03
    epsg_tau_ms: tuple[float, float] = synaptic.EPSG_TAU
    max_delay_ms: float = 1.0
    spike_rules: tuple[str, ...] = RULES

    def __post_init__(self) -> None:
        """Checks the name and the rules; a measure checks its number."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be text, got {self.name!r}")
        rules = tuple(self.spike_rules)
        if not rules or any(rule not in RULES for rule in rules):
            raise ValueError(
                f"spike_rules must be one or both of {RULES}, got "
                f"{self.spike_rules!r}"
            )
        object.__setattr__(self, "spike_rules", rules)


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
    """compare()'s result: the table, a row for each number.

    Attributes:
        rows: The rows, model by model in the order given.
    """

    rows: tuple[Row, ...]

    def row(self, model: str, quantity: str, spike_rule: str = "none") -> Row:
        """Returns the one row of a model, a quantity and a spike rule.

        Raises:
            KeyError: If the table has no such row.
        """
        key = (model, quantity, spike_rule)
        for row in self.rows:
            if (row.model, row.quantity, row.spike_rule) == key:
                return row
        raise KeyError(key)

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
        trains._csv_only(path)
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


def _rise(cell: Any, amp: float) -> float:
    """How far a step lifts the read compartment above its start [mV]."""
    _, x = _dispatch.run(
        cell, "step", somatic.START, somatic.STOP, amp, somatic.T_END
    )
    own = x[:, _dispatch.axon_column(cell)]
    return float(own.max() - own[0])


def _rises(cell: Any, amp: float) -> bool:
    """Whether a Multi or a Two spikes by the common rule with a step."""
    return _rise(cell, amp) >= COMMON_MV


def _follows(cell: Any, threshold: float) -> str | None:
    """The reason if the voltage only follows the step at a threshold."""
    step = ABOVE * threshold
    grows = _rise(cell, step) / _rise(cell, step / 2.0)
    if grows >= SPIKE_GROWTH:
        return None
    return (
        f"the voltage follows the step: no spike. Its peak grows "
        f"{grows:.2f} times as the step doubles, and a spike makes it "
        f"grow more than {SPIKE_GROWTH:g} times"
    )


def _threshold(cell: Any, searched: bool) -> float:
    """The step threshold [pA]: the package's search, or the common rule."""
    if searched:
        return somatic.rheobase_current(cell)
    return _bisect.smallest_firing(
        lambda amp: _rises(cell, amp), 2000.0, 1e6, 1e-4
    )


def _spiked(cell: Any, searched: bool, p: Protocol) -> float:
    if searched:
        return float(somatic.step_response(cell, p.step_pa).spiked)
    return float(_rises(cell, p.step_pa))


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
    found: dict[str, tuple[float, str | None]] = {}
    for rule in p.spike_rules:

        def own(rule: str = rule) -> bool:
            """Whether the rule is the one the cell's searches read by."""
            common = bool(_models._of(cell).from_start)
            if common and rule == "paper":
                raise _NoRuleError(_NO_PAPER)
            return common == (rule == "common")

        def searched(
            rule: str = rule, own: Callable[[], bool] = own
        ) -> tuple[float, str | None]:
            """The threshold, once, and why it is no spike's, if so."""
            if rule not in found:
                value, follows = _threshold(cell, own()), None
                if rule == "common" and math.isfinite(value):
                    follows = _follows(cell, value)
                found[rule] = (value, follows)
            return found[rule]

        def threshold(
            searched: Callable[[], tuple[float, str | None]] = searched,
        ) -> float | str:
            value, follows = searched()
            if math.isinf(value):
                return "no step up to 1e+06 pA makes a spike by this rule"
            return follows or value

        def checked(
            how: Callable[[Any, bool, Protocol], float | str],
            rule: str = rule,
            own: Callable[[], bool] = own,
            searched: Callable[[], tuple[float, str | None]] = searched,
        ) -> float | str:
            """A measure; by the common rule only if a spike is one."""
            by_own = own()
            follows = searched()[1] if rule == "common" else None
            return follows or how(cell, by_own, p)

        out += [
            ("threshold_pa", rule, threshold),
            ("spiked", rule, lambda checked=checked: checked(_spiked)),
            ("window_ms", rule, lambda checked=checked: checked(_window)),
        ]
    return out


def compare(
    models: Mapping[str, Any],
    protocol: Protocol | Mapping[str, Protocol] = COMMON,
) -> Comparison:
    """Measures each model with the same protocols, into one table.

    See the module for the quantities, the two spike rules and the input
    scale. A model that cannot give a number, or raises an error, has
    the reason in its row; the others are measured all the same.

    Args:
        models: The models by name: each a Multi, a Two or a Cell.
        protocol: The inputs: one Protocol for all the models, by
            default COMMON, or a dict with one for each model's name,
            its paper's own.

    Returns:
        The Comparison: its rows, its text (str) and to_csv.

    Raises:
        TypeError: If models is no dict with text for names, or protocol
            no Protocol and no dict of them.
        ValueError: For no model, or a model without inputs.
    """
    if not isinstance(models, Mapping):
        raise TypeError(
            f"models must be a dict of the models by name, got {models!r}"
        )
    if not models:
        raise ValueError("models must have at least one model")
    rows = []
    for name, cell in models.items():
        if not isinstance(name, str):
            raise TypeError(f"a model's name must be text, got {name!r}")
        p = protocol
        if isinstance(protocol, Mapping):
            if name not in protocol:
                raise ValueError(f"protocol has no inputs for {name!r}")
            p = protocol[name]
        if not isinstance(p, Protocol):
            raise TypeError(
                "protocol must be a Protocol, or a dict of one for each "
                f"model, got {p!r}"
            )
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
    return Comparison(tuple(rows))
