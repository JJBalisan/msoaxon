"""A general cell as a kind of cell: it runs where a Multi runs (#622).

Private: no name here is public. Importing this module adds two kinds
to models._KINDS, so that msoaxon.run, the protocols and the searches
take their cells as they take a Multi: the Cell of this module, which
is a cell by its numbers, and msoaxon.Cell (_cell), a cell by its
sections, which is turned into the first when it is resolved. The
package imports this module for the second.

A Cell holds what _general.General takes, the cell as a dict and its
channel files, and the compartment where a spike is read. Compartment 1
is the soma: an input enters there unless the call says otherwise, and
the cell's v0 is the voltage that the soma starts at.

A spike criterion in mV is a height above the voltage that the read
compartment has at the start of the run (models._Kind.from_start, #621),
not above the soma. So a cell is read at any compartment, the soma too,
and a cell of one compartment has a spike test. A cell that drifts that
far with no input stops a plain run there, and a search refuses it:
start it at its rest. A protocol of one run (somatic.step_response)
watches from where its input starts: what came before is in its peak.

The stimulus is a Multi's in every point (the Rust side's GeneralRhs
takes MultiRhs's keywords): the same names, the same scaling by area
and the same second site.

The names that the owner has not decided yet stand in the block below
and nowhere else in the package: the class, the word for its kind, and
what its one set of channels is called.
"""

import copy
import dataclasses
import functools
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from msoaxon import (
    _bisect,
    _cell,
    _channel_file,
    _checks,
    _common,
    _fast,
    _general,
    _solve,
    models,
    multi,
    synaptic,
)

# Open names (plan-622, cards 3 and 4): change them here
KIND = "general"  # a _Resolved's model
CELL = "cell"  # the key of a msoaxon.Cell's kind; its model is KIND too
A_CELL = "a general cell"  # in a message
A_PUBLIC = "a Cell"  # a msoaxon.Cell, in a message
_KINDS_WORDS = {KIND: A_CELL, CELL: A_PUBLIC}  # by a running cell's kind
MODEL_TYPE = "active-full"  # the one channel set: the cell's own channels

# The criterion of a protocol that is given none: the compartment that is
# read rises this far above its voltage at the start of the run [mV]. The
# only place of this number (plan-622, card 1: between the largest peak
# without a spike, 22.3 mV, and the smallest spike, 24.7 mV, of a Multi
# and a Two). No height fits every cell.
SPIKE_MV = 23.5

# A held rest is judged by the eigenvalues of the cell's equations there,
# which are found for a cell of at most this many state variables (its
# compartments and their gates): the work grows with their cube. Unstable
# is a real part above STABLE_BELOW [1/ms], which is far above the error
# of the differences that the equations' slopes are found with.
STABILITY_STATES = 2000
STABLE_BELOW = 1e-6

# A cell drifts if, with no input, a compartment moves further than
# DRIFT_MV from its start within DRIFT_MS. Not decided by the owner.
DRIFT_MV = 0.1
DRIFT_MS = 50.0


@dataclasses.dataclass(frozen=True)
class Cell:
    """A general cell.

    Attributes:
        data: The cell as _general.General takes it (see _general).
        files: Its channel files by name ({name: _channel_file.Channel}).
        node: The compartment where a spike is read, 1-indexed.
        tol: The solver's rtol = atol, > 0; None is multi.RTOL.
    """

    data: Mapping[str, Any]
    files: Mapping[str, _channel_file.Channel]
    node: int = 1
    tol: float | None = None

    # Two cells are compared and hashed by their fields as they are, which
    # fails for arrays and dicts. The public class is to give a cell its
    # == and hash (PR 5 of plan-622); nothing in the package asks for them.

    def __post_init__(self) -> None:
        """Checks node and tol, and copies the cell and its files.

        The copies are deep: a later change to what the cell was made
        from, a gate of a channel file too, does not reach it. The cell
        itself is checked at its use.
        """
        _checks.whole("node", self.node)
        tol = self.tol
        if tol is not None:
            _bisect.check_positive("tol", tol)
        for name in ("data", "files"):
            object.__setattr__(self, name, _plain(getattr(self, name)))


def _plain(value: Any) -> Any:
    """Returns a deep copy with every Mapping in it as a dict."""
    if isinstance(value, Mapping):
        return {key: _plain(inner) for key, inner in value.items()}
    if type(value) is list or type(value) is tuple:
        return type(value)(_plain(inner) for inner in value)
    return copy.deepcopy(value)


def _frozen(value: Any) -> Any:
    """Returns every number of `value` as one thing that can be hashed."""
    if isinstance(value, np.ndarray):
        return value.shape, value.dtype.str, value.tobytes()
    if isinstance(value, Mapping):
        return tuple((k, _frozen(v)) for k, v in sorted(value.items()))
    if isinstance(value, list | tuple):
        return tuple(_frozen(v) for v in value)
    return value


class _Held:
    """A checked cell as a run's keyword: msoaxon's copy, and its key.

    Two are equal if every number that the Rust side holds of them is
    (General.described): the key names the cell among the kept
    stretches before an input.
    """

    def __init__(self, cell: Cell) -> None:
        """Checks the cell and copies it."""
        # its own copies first, the files' gates too: the numbers below
        # are then those of the cell that runs
        self.data = copy.deepcopy(cell.data)
        self.files = copy.deepcopy(cell.files)
        general = _general.General(self.data, self.files)
        self.size = general.compartments
        self.looked = False  # whether a run has looked for a drift
        self.held = False  # whether an offset holds it at its start
        self.shaped = True  # whether its compartments have an area
        self.kind = KIND  # its kind's key in models._KINDS (_GeneralKind.of)
        # how its maker starts it at rest, for the warning of a drift
        self.advice = _GeneralKind.advice
        rest = general.rest()
        self.soma_mv = float(rest[0])
        # the Rust side's cell, and the state that a run starts at
        self.numbers = _frozen(general.described()), rest.tobytes()

    def __eq__(self, other: object) -> bool:
        """Whether both are the same cell, number for number."""
        return isinstance(other, _Held) and other.numbers == self.numbers

    def __hash__(self) -> int:
        """Of every number of the cell."""
        return hash(self.numbers)

    def build(self, stim: dict[str, Any] | None = None) -> _general.General:
        """Returns the cell with a stimulus, ready to run."""
        return _general.General(self.data, self.files, stim)


@functools.lru_cache(maxsize=16)
def _drift(held: _Held, tol: float) -> float:
    """Returns how far a compartment moves with no input [mV].

    One run of DRIFT_MS at the cell's tolerance, kept per cell.
    """
    general = held.build()
    _, y, _ = general.run([0.0, DRIFT_MS], rtol=tol, atol=tol)
    return float(np.abs(y[:, : held.size] - y[0, : held.size]).max())


def _warn_of_drift(held: _Held, tol: float | None) -> None:
    """Warns if the cell starts away from its rest.

    Called once a run's arguments are checked, just before it starts: a
    call that is refused looks for no drift and warns of none.
    """
    moved = _drift(held, multi.RTOL if tol is None else tol)
    if moved > DRIFT_MV:
        _common.warn_deferred(
            f"{_KINDS_WORDS[held.kind]} starts away from its rest: with no "
            "input a "
            f"compartment moves {moved:.3g} mV from its start within "
            f"{DRIFT_MS:g} ms. The results are those of that start. To "
            f"start at rest, give {held.advice}",
            _common.NotAtRestWarning,
        )


@functools.lru_cache(maxsize=16)
def _leading(held: _Held) -> float | None:
    """Returns the largest real part of an eigenvalue at the start [1/ms].

    Of the cell's equations with no input, at the state that a run
    starts at: above 0, a small disturbance grows. The slopes are central
    differences. None for a cell of more than STABILITY_STATES.
    """
    general = held.build()
    start = general.rest()
    if len(start) > STABILITY_STATES:
        return None
    slopes = np.empty((len(start), len(start)))
    for j, value in enumerate(start):
        step = 1e-6 * max(1.0, abs(value))
        up, down = start.copy(), start.copy()
        up[j], down[j] = value + step, value - step
        slopes[:, j] = (general(0.0, up) - general(0.0, down)) / (2 * step)
    return float(np.linalg.eigvals(slopes).real.max())


def _warn_if_unstable(held: _Held) -> bool:
    """Warns if the rest that a held cell starts at is unstable.

    Returns whether it is. Not known for a cell too large to look at.
    """
    lead = _leading(held)
    unstable = lead is not None and lead > STABLE_BELOW
    if unstable:
        _common.warn_deferred(
            f'the rest that hold="offset" gives the cell at v0 = '
            f"{held.soma_mv} mV is unstable: the leading eigenvalue is "
            f"{lead:+.3g} /ms. A small disturbance can grow away from it, "
            "and the cell can then fire with no input. Choose a v0 nearer to "
            "where the cell rests without the offset",
            _common.UnstableRestWarning,
        )
    return unstable


def _look_for_drift(held: _Held, tol: float | None) -> None:
    """The warnings about a cell's start, once per resolved cell.

    Before its first run. A cell that is held at its start is looked at
    for a rest that is unstable first: if it is, that is why it moves,
    and only that warning comes. Any other cell, and a held one whose
    rest is not unstable, is looked at for a drift (_warn_of_drift).
    """
    if not held.looked:
        held.looked = True
        if not (held.held and _warn_if_unstable(held)):
            _warn_of_drift(held, tol)


@_checks.model
def run_cell(
    stim: str,
    start: float,
    stop: float,
    amp: float,
    node: int,
    model_type: str,
    t_end: float,
    v0: float,
    input_node: int,
    syn: synaptic.SynParams | None = None,
    max_step: float | None = None,
    stop_on_spike: float | None = None,
    input_node2: int | None = None,
    stop_when_settled: bool = False,
    *,
    cell: _Held,
    tol: float | None = None,
    input_scaling: str = _common.BY_AREA,
    _decide: bool | str = False,
    _own: Any = None,
    _until: float | None = None,
) -> Any:
    """Runs a general cell: multi.mso_axon's arguments, and its results.

    Args:
        stim: The stimulus name, one of mso_axon's.
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        amp: Stimulus amplitude, as mso_axon's.
        node: The compartment where a spike is read, 1-indexed.
        model_type: MODEL_TYPE: the cell's channels are its own.
        t_end: End of the run [ms].
        v0: The voltage that the soma starts at [mV], the cell's.
        input_node: Where the stimulus enters, 1-indexed.
        syn: The synaptic settings, or None.
        max_step: The largest step [ms]; None: a tenth of the run.
        stop_on_spike: The criterion to stop at [mV], or None.
        input_node2: The second site of "EPSGbilateral".
        stop_when_settled: Whether the run stops once it has settled.
        cell: The cell (models._resolve).
        tol: The solver's rtol = atol; None: multi.RTOL and ATOL.
        input_scaling: As mso_axon's; for a Cell whose caller gave
            none, "none": the whole input where input_node says.

    Returns:
        (t, x) as mso_axon's: x[:, k - 1] is the voltage of compartment
        k, and the gates follow (_general). With the private _decide,
        what _solve.integrate returns for it.

    Raises:
        ValueError: For an argument that is not as described.
    """
    name = "run_cell"
    _own = _bisect.own_or_none(name, _own)
    multi._check_until(name, _until)
    n = cell.size
    node, input_node = _common.check_args(
        stim, model_type, node, input_node, min_node=1, start=start,
        stop=stop, stim_types=multi.MSO_STIM_TYPES, n_max=n, node_max=n,
        listed=(MODEL_TYPE,),
    )  # fmt: skip
    if model_type != MODEL_TYPE:
        raise ValueError(
            f"{_KINDS_WORDS[cell.kind]} has its own channels: model_type "
            "must be "
            f"{MODEL_TYPE!r}, got {model_type!r}"
        )
    _common.check_times(t_end, max_step, tol)
    # a msoaxon.Cell has none of msoAxon.m's habits: its input is whole
    # where input_node says unless the call asks for the scaling, its
    # EPSG is not cut, and its warnings are in its words
    plain = cell.kind == CELL
    if plain and _common.given_scaling(input_scaling) is None:
        input_scaling = _common.UNSCALED  # a Cell's own: the input as given
    if not cell.shaped and input_scaling != _common.UNSCALED:
        raise ValueError(
            f"{_common.INPUT_SCALING}={input_scaling!r} scales an input by "
            "the area of its compartment: a cell of compartments has no "
            "area. Leave it out: the input goes whole where input_node says"
        )
    whole = _common.whole_input(input_scaling)
    if input_node2 is not None:
        input_node2 = _checks.whole("input_node2", input_node2)
    if (stim == "EPSGbilateral") != (input_node2 is not None) or not (
        input_node2 is None or 1 <= input_node2 <= n
    ):
        raise ValueError(
            f'input_node2 is for stim "EPSGbilateral", which needs it in '
            f"1..{n}: got input_node2={input_node2} with {stim!r}"
        )
    syn = _common.own_syn(syn, stim, t_end)
    _common.check_stimulus(stim, start, stop, amp, v0, stop_on_spike, syn, name)
    if stim == "EPSG":
        _common.check_span(start, stop)
    if stim == "Events":
        synaptic.check_events(tuple(syn.events), n, t_end)
    if plain and stim == "EPSG":
        stop = max(stop, t_end)  # a Cell's EPSG is whole: no cut at stop
    _common.warn_short_input(stim, stop, t_end, syn)
    sa = cell.data["sa"]
    share = float(sa[input_node - 1] / sa[0])
    site = 1 if whole else input_node  # as mso_axon: the input as given
    model = "cell" if plain else "multi"
    _common.warn_stimulus(model, stim, start, stop, syn, site, share)
    s = _common.stimulus(stim, start, stop, amp, t_end, syn)
    if stim == "Events":
        start, stop = s.start, s.stop  # the first and last onset
    general = cell.build(
        _fast.stimulus(stim, s, input_node, input_node2, whole)
    )
    y0 = general.rest()
    _common.warn_fast_sine(stim, start, stop, amp, t_end, s.f, len(y0))
    until = multi._first_input(stim, _decide, s, t_end, _until)
    onsets, start = multi._cut_at_stretch(
        () if s.events is None else s.events["t"], start, until, t_end
    )
    cuts = _solve.breakpoints(stim, start, stop, t_end, onsets=onsets)
    prepared = _common.Prepared(
        general.native,
        cell.build().native,
        y0,
        cache_key=(KIND, cell.numbers),
        column=node - 1,
        n_volt=n,
        rtol=multi.RTOL if tol is None else tol,
        atol=multi.ATOL if tol is None else tol,
        max_step=(
            multi.MAX_STEP_FRACTION * t_end if max_step is None else max_step
        ),
        from_start=True,  # as the kind says
    )
    # what run_prepared refuses, before the look for a drift
    _common.check_steps(t_end, prepared.max_step)
    _common._stops(node - 1, stop_on_spike, stop_when_settled, stim, s, 0.0)
    _look_for_drift(cell, tol)
    return _common.run_prepared(
        prepared, (stim, amp, max_step, syn), s, t_end, cuts, start, stop,
        until, stop_on_spike, stop_when_settled, _decide, _own,
    )  # fmt: skip


class _GeneralKind(models._Kind):
    """The general cell as a kind of cell."""

    name = KIND
    cls = Cell
    silent_events = True  # the stimulus is a Multi's
    typed = False  # it is its channels: no model_type
    from_start = True  # a criterion is a height above the run's start
    height_mv = SPIKE_MV
    advice = "rest_mv the voltages that the cell settles at"
    a_cell = A_CELL  # what a message calls a cell of the kind
    lacks = {
        models._AXON: (
            f"{{fn}} needs a Multi: {A_CELL} has no Morphology to read "
            "the parts of its axon from"
        ),
        models._GNA2: f"{{fn}} needs a Two: {A_CELL} has no gNa2 to calibrate",
        models._PARTS: (
            "{fn} saves a cell's fields in a file, and cannot save "
            f"those of {A_CELL} yet: use batch"
        ),
    }

    @property
    def run(self) -> Callable[..., Any]:  # type: ignore[override]
        """run_cell, as it is now."""
        return run_cell

    @staticmethod
    def rest_warning(
        v0: float,  # noqa: ARG004
        node: int,  # noqa: ARG004
        input_node: int,  # noqa: ARG004
        kw: Mapping[str, Any],
    ) -> None:
        """Warns of a drift where a kept result makes no run."""
        _look_for_drift(kw["cell"], kw.get("tol"))

    def owned(
        self,
        cell: Any,  # noqa: ARG002
    ) -> tuple[tuple[str, ...], dict[str, str]]:
        """The run's `cell` is the cell's own, and no keyword of a call."""
        return ("cell",), {}

    def described(
        self,
        cell: Any,  # noqa: ARG002
        kw: dict[str, Any],
    ) -> tuple[list[str], dict[str, Any]]:
        """The compartments in place of every number of the cell."""
        held = kw.pop("cell", None)
        kw.pop("model_type", None)
        if kw.get("tol") is None:
            kw.pop("tol", None)
        return ([] if held is None else [f"compartments={held.size}"]), kw

    def event_nodes(self, given: Callable[[], Mapping[str, Any]]) -> int:
        """The cell's compartments."""
        return given()["cell"].size

    def of(self, kw: Mapping[str, Any]) -> models._Kind:
        """The kind that resolved it: this one, or a msoaxon.Cell's."""
        held = kw.get("cell")
        return self if held is None else models._KINDS[held.kind]

    def rest_advice(self, cell: Any) -> str | None:
        """The advice of the cell that runs, which its maker has set."""
        if isinstance(cell, models._Resolved):
            return str(cell.kw["cell"].advice)
        return self.advice

    def resolve(
        self,
        cell: Any,
        mem: Any,  # noqa: ARG002  (a Multi's)
        seen: dict[int, list[Any]],  # noqa: ARG002
        uncalibrated: bool,  # noqa: ARG002  (a Two's)
    ) -> models._Resolved:
        """The cell checked and copied: no run, so no look for a drift."""
        held, node = _Held(cell), cell.node
        if not 1 <= node <= held.size:
            raise ValueError(f"node must be in 1..{held.size}, got {node}")
        kw = {"model_type": MODEL_TYPE, "tol": cell.tol, "cell": held}
        return models._Resolved(KIND, held.soma_mv, node, kw)

    def keywords(
        self, mem: Any, morph: Any, input_node2: Any, input_scaling: Any
    ) -> dict[str, Any]:
        """The second site and the scaling; a bundle is a Multi's."""
        given = [
            k for k, v in (("mem", mem), ("morph", morph)) if v is not None
        ]
        if given:
            raise _checks.fault(
                ValueError,
                f"{', '.join(given)} {'are' if given[1:] else 'is'} only for "
                f"a Multi: {self.a_cell} holds its own shape and channels",
                given[0],
            )
        return {"input_node2": input_node2, "input_scaling": input_scaling}


class _CellKind(_GeneralKind):
    """msoaxon.Cell as a kind: the general cell of its sections."""

    cls = _cell.Cell
    advice = 'the cell hold="offset", or the v0 that it settles at'
    a_cell = A_PUBLIC
    lacks = {
        ability: reason.replace(A_CELL, A_PUBLIC)
        for ability, reason in _GeneralKind.lacks.items()
        if ability != models._PARTS  # its fields are plain data
    }

    def rest_advice(self, cell: Any) -> str | None:
        """As the general cell's; one with the hold is never advised it."""
        if getattr(cell, "hold", None) == "offset":
            return "the cell a v0 that it stays at"
        return super().rest_advice(cell)

    def resolve(
        self,
        cell: Any,
        mem: Any,
        seen: dict[int, list[Any]],
        uncalibrated: bool,
    ) -> models._Resolved:
        """The cell of its sections, checked and copied."""
        data, files = _cell.built(cell)
        own = Cell(data, files, cell.node, cell.tol)
        resolved = super().resolve(own, mem, seen, uncalibrated)
        resolved.kw["cell"].held = cell.hold == "offset"
        resolved.kw["cell"].advice = self.rest_advice(cell)
        resolved.kw["cell"].kind = CELL
        resolved.kw["cell"].shaped = cell.compartments is None
        return resolved


models._KINDS[KIND] = _GeneralKind()
models._KINDS[CELL] = _CellKind()
