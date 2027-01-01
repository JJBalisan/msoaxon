"""A general cell: any tree of compartments, its channels from files (#618).

Private: no name here is public before the general cell is (#622), and no
model uses it. It takes a cell as plain data, checks it, hands it to the
Rust engine (msoaxon_core.GeneralRhs) and runs it there.

A cell is a dict of these keys, in the units of multi.Morphology and
multi.Membrane:

    cap, sa, g_lk, vlk      one number per compartment: capacitance
                            [ms nS/um^2], area [um^2], leak density
                            [nS/um^2] and leak reversal [mV]
    parent, child, g_ax     one per axial edge: its two compartments,
                            0-based, and its conductance. The edges make
                            one tree: every compartment but one is a child
                            once
    channels                a list of dicts, the cell's channels in the
                            order their currents are added:
                              channel   the name of a channel file
                              version   one of its versions; may be left
                                        out: the file's default
                              density   {compartment: density [nS/um^2]},
                                        0-based: the compartments that
                                        have the channel
    e_na_mv, e_k_mv         the reversal potentials [mV] of the channels
                            whose ion is na or k; a nonspecific channel has
                            its own in its file
    temperature_c           the run's temperature [C]; may be left out:
                            35. Every time constant is divided by
                            q10 ** ((temperature_c - 35) / 10)
    q10                     may be left out: 3
    rest_mv                 the voltage a run starts at [mV]: one number,
                            or one per compartment. The gates start at
                            their steady state there

The channel files come with the call, as {name: _channel_file.Channel}:
they are not in the package before #622. A channel with other numbers in
some compartments is a second entry of `channels`.

The densities are final: the temperature changes no density. The files'
curves are taken to hold at 35 C (FILES_C), as those of today's models do;
a correction that a file has in its own tau_scale stays as it is.

The state of a run is the voltage of every compartment, then the gates:
for each channel in the cell's order, for each gate in the file's order,
that gate in each compartment of the channel, rising (General.places).

table() is the one place that writes a gate for the Rust side
(rust/msoaxon-engine/src/channel.rs reads it).
"""

import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from msoaxon import _channel_file, _checks, _fast

FILES_C = 35.0  # [C]: the temperature that a file's curves hold at
Q10 = 3.0
MAX_COMPARTMENTS = 100_000
MAX_CHANNELS = 64  # entries of a cell's `channels`
_CELSIUS = (0.0, 50.0)
_RATE = (1e-6, 1e6)  # the rate factor of a temperature
_NEEDED = (
    *("cap", "sa", "g_lk", "vlk", "parent", "child", "g_ax"),
    *("channels", "rest_mv"),
)
_OPTIONAL = ("e_na_mv", "e_k_mv", "temperature_c", "q10")
_PLACED = (("channel", "density"), ("version",))
# the stimulus keywords of msoaxon_core.GeneralRhs, which are MultiRhs's
_STIM = frozenset(
    (
        *("stim_type", "start", "stop", "amp", "k", "k2", "f", "epsg"),
        *("t_syn", "g_syn", "vsyn", "diff", "whole"),
        *("ev_t", "ev_k", "ev_g", "ev_rise", "ev_decay", "ev_inv_peak"),
        "ev_e_rev",
    )
)
_WHOLE_ARRAYS = frozenset(("ev_k",))
_ARRAYS = frozenset(name for name in _STIM if name.startswith("ev_")) | {
    "t_syn",
    "g_syn",
}

# The layout of a gate's table: the place of each mode and kind of function
# is its number there, and a function's fields are in the table's order.
FIELDS = {
    "constant": ("value",),
    "sigmoid": ("base", "scale", "mid_mv", "slope_mv", "power"),
    "exponential": ("scale", "mid_mv", "slope_mv"),
    "linoid": ("scale_per_mv", "mid_mv", "slope_mv"),
    "gaussian": ("base", "scale", "mid_mv", "width_mv2"),
}
ORDER = {
    "inf_tau": ("inf", "tau_ms"),
    "inf_rates": ("inf", "terms"),
    "alpha_beta": ("alpha_per_ms", "beta_per_ms"),
}
_NONE, _TIMES, _OVER = 0, 1, 2


def _row(f: Mapping[str, Any]) -> list[float]:
    numbers = [f.get(key, 1.0) for key in FIELDS[f["function"]]]
    kind = list(FIELDS).index(f["function"])
    return [kind, *numbers, *[0.0] * (5 - len(numbers))]


def _scale(scale: Mapping[str, Any] | None, rate: float) -> tuple[int, float]:
    """The table's (scale, factor) for a file's tau_scale and a rate."""
    if scale is None:
        kind, factor = _NONE, 0.0
    elif scale["kind"] == "q10":
        degrees = scale["measured_c"] - scale["target_c"]
        kind, factor = _TIMES, scale["q10"] ** (degrees / 10.0)
    else:
        kind = _OVER if scale["kind"] == "over" else _TIMES
        factor = scale["value"]
    if rate == 1.0:
        return kind, factor
    if kind == _NONE:
        return _OVER, rate
    return kind, factor * rate if kind == _OVER else factor / rate


def table(
    mode: str,
    parts: Mapping[str, Any],
    scale: Mapping[str, Any] | None = None,
    rate: float = 1.0,
) -> np.ndarray:
    """Returns a gate as the table of numbers that channel.rs reads.

    Args:
        mode: The gate's mode (_channel_file.Gate.mode).
        parts: That mode's fields (Gate.parts).
        scale: The gate's tau_scale (Gate.scale), or None.
        rate: The rate factor of the run's temperature: every time
            constant is divided by it. 1 leaves the table as the file is.

    Returns:
        mode, scale, factor, numerator_ms, base_ms, then six numbers for
        each function: its kind and its parameters, 0 where it has none.
    """
    functions: list[Mapping[str, Any]] = []
    for key in ORDER[mode]:
        functions += parts[key] if key == "terms" else [parts[key]]
    head = [
        list(ORDER).index(mode),
        *_scale(scale, rate),
        parts.get("numerator_ms", 0.0),
        parts.get("base_ms", 0.0),
    ]
    rows = [number for f in functions for number in _row(f)]
    return np.array(head + rows, dtype=float)


def _keys(obj: Any, where: str, needed: Sequence[str], optional: Any) -> None:
    if type(obj) is not dict:
        raise TypeError(f"{where} must be a dict, got {type(obj).__name__}")
    for key in obj:
        if type(key) is not str or key not in (*needed, *optional):
            raise ValueError(f"{where}: unknown key {key!r}")
    for key in needed:
        if key not in obj:
            raise ValueError(f"{where}: {key} is missing")


def _numbers(
    where: str, value: Any, count: int, of: str, whole: bool = False
) -> np.ndarray:
    """`value` as `count` finite numbers, one per `of`."""
    _checks.only_plain(where, value, whole=whole)
    if value is None or np.ndim(value) != 1:
        raise ValueError(f"{where} must be a list of one number per {of}")
    a = np.array(value, dtype=np.float64)
    if len(a) != count:
        raise ValueError(
            f"{where} must have one number per {of}: {count}, got {len(a)}"
        )
    for i in np.flatnonzero(~np.isfinite(a)):
        raise ValueError(f"{where}[{i}] must be finite, got {a[i]}")
    if not whole:
        return a
    for i in np.flatnonzero(a != np.floor(a)):
        raise ValueError(f"{where}[{i}] must be a whole number, got {a[i]}")
    return a.astype(np.int64)


def _number(where: str, value: Any, low: float, high: float) -> float:
    _checks.only_plain(where, value, single=True)
    number = None if value is None else float(np.asarray(value))
    if number is None or not low <= number <= high:
        raise ValueError(
            f"{where} must be from {low:g} to {high:g}, got {value}"
        )
    return number


def _least(where: str, a: np.ndarray, above: bool) -> None:
    """Raises unless every number is above 0, or not below it."""
    bad = np.flatnonzero(a <= 0.0 if above else a < 0.0)
    for i in bad:
        must = "above 0" if above else "0 or more"
        raise ValueError(f"{where}[{i}] must be {must}, got {a[i]}")


def _tree(parent: np.ndarray, child: np.ndarray, n: int) -> None:
    """Raises unless the edges make one tree of the n compartments."""
    for name, ends in (("parent", parent), ("child", child)):
        for e in np.flatnonzero((ends < 0) | (ends >= n)):
            raise ValueError(
                f"cell: {name}[{e}] is compartment {ends[e]}, which does "
                f"not exist: the cell has {n}"
            )
    above = np.full(n, -1)
    for e, (p, c) in enumerate(
        zip(parent.tolist(), child.tolist(), strict=True)
    ):
        if p == c:
            raise ValueError(f"cell: edge {e} joins compartment {c} to itself")
        if above[c] >= 0:
            raise ValueError(
                f"cell: compartment {c} is the child of two edges "
                f"({int(above[c])} and {e}): the edges must make a tree"
            )
        above[c] = e
    roots = np.flatnonzero(above < 0)
    if len(roots) != 1:
        found = ", ".join(map(str, roots[:5])) or "none: the edges make a loop"
        raise ValueError(
            "cell: every compartment but one must be the child of an edge; "
            f"those that are not: {found}"
        )
    # with one root and n - 1 children, a compartment that does not lead
    # to the root is on a loop
    reached = np.zeros(n, dtype=bool)
    reached[roots[0]] = True
    for start in range(n):
        path, at = [], start
        while not reached[at]:
            if at in path:
                raise ValueError(
                    f"cell: the edges make a loop through compartment {at}"
                )
            path.append(at)
            at = int(parent[above[at]])
        reached[path] = True


@dataclasses.dataclass(frozen=True)
class _Placed:
    """One entry of a cell's channels, checked."""

    name: str
    version: _channel_file.Version
    e_mv: float
    at: np.ndarray
    density: np.ndarray


def _density(where: str, density: Any, n: int) -> tuple[np.ndarray, np.ndarray]:
    if type(density) is not dict or not density:
        raise ValueError(
            f"{where}: density must be a dict of compartment: density, "
            "with one compartment or more"
        )
    for key in density:
        if type(key) is not int:
            raise TypeError(
                f"{where}: density: a compartment must be an int, got {key!r}"
            )
        if not 0 <= key < n:
            raise ValueError(
                f"{where}: density: compartment {key} does not exist: the "
                f"cell has {n}"
            )
    at = sorted(density)
    g = []
    for key in at:
        value = density[key]
        _checks.only_plain(f"{where}: density[{key}]", value, single=True)
        number = math.nan if value is None else float(np.asarray(value))
        if not (math.isfinite(number) and number >= 0.0):
            raise ValueError(
                f"{where}: density[{key}] must be a finite number of 0 or "
                f"more, got {value}"
            )
        g.append(number)
    return np.array(at, dtype=np.int64), np.array(g)


def _placed(
    at: int,
    entry: Any,
    files: Mapping[str, _channel_file.Channel],
    reversals: Mapping[str, float | None],
    n: int,
) -> _Placed:
    where = f"cell: channels[{at}]"
    _keys(entry, where, *_PLACED)
    name = entry["channel"]
    if type(name) is not str or name not in files:
        known = ", ".join(sorted(files)) or "none"
        raise ValueError(
            f"{where}: unknown channel {name!r}; the files given are {known}"
        )
    where = f"{where} ({name})"
    file = files[name]
    if type(file) is not _channel_file.Channel:
        raise TypeError(
            f"{where}: its file must be a _channel_file.Channel, got "
            f"{type(file).__name__}"
        )
    version = entry.get("version")
    if version is None:
        version = file.default
    if type(version) is not str or version not in file.versions:
        raise ValueError(
            f"{where}: unknown version {version!r}; the file has "
            f"{', '.join(file.versions)}"
        )
    e_mv = file.reversal_mv
    if file.ion != "nonspecific":
        e_mv = reversals[file.ion]
        if e_mv is None:
            raise ValueError(
                f"{where}: its ion is {file.ion}, so the cell needs "
                f"e_{file.ion}_mv"
            )
    places = _density(where, entry["density"], n)
    return _Placed(name, file.versions[version], e_mv, *places)


@dataclasses.dataclass(frozen=True)
class _Checked:
    """A cell, checked: what the Rust side takes, and what is Python's."""

    arrays: Mapping[str, np.ndarray]
    channels: tuple[_Placed, ...]
    # the rate factor of the cell's temperature
    speed: float
    rest_mv: np.ndarray


def _checked(cell: Any, files: Any) -> _Checked:
    """Checks a cell and its files, each fault named."""
    _keys(cell, "cell", _NEEDED, _OPTIONAL)
    if not isinstance(files, Mapping):
        raise TypeError(
            "the channel files must be a mapping of name: "
            f"_channel_file.Channel, got {type(files).__name__}"
        )
    _checks.only_plain("cell: cap", cell["cap"])
    n = len(cell["cap"]) if np.ndim(cell["cap"]) == 1 else 0
    if not 1 <= n <= MAX_COMPARTMENTS:
        raise ValueError(
            "cell: cap must be a list of one number per compartment, 1 to "
            f"{MAX_COMPARTMENTS} of them, got {n}"
        )
    arrays = {
        key: _numbers(f"cell: {key}", cell[key], n, "compartment")
        for key in ("cap", "sa", "g_lk", "vlk")
    }
    _least("cell: cap", arrays["cap"], True)
    _least("cell: sa", arrays["sa"], True)
    _least("cell: g_lk", arrays["g_lk"], False)
    for key in ("parent", "child"):
        arrays[key] = _numbers(f"cell: {key}", cell[key], n - 1, "edge", True)
    arrays["g_ax"] = _numbers("cell: g_ax", cell["g_ax"], n - 1, "edge")
    _least("cell: g_ax", arrays["g_ax"], False)
    _tree(arrays["parent"], arrays["child"], n)
    reversals = {
        ion: None
        if cell.get(f"e_{ion}_mv") is None
        else _number(f"cell: e_{ion}_mv", cell[f"e_{ion}_mv"], -200.0, 200.0)
        for ion in ("na", "k")
    }
    listed = cell["channels"]
    plain = type(listed) is list or type(listed) is tuple
    if not plain or len(listed) > MAX_CHANNELS:
        raise ValueError(
            f"cell: channels must be a list of at most {MAX_CHANNELS} dicts"
        )
    channels = tuple(
        _placed(at, entry, files, reversals, n)
        for at, entry in enumerate(listed)
    )
    celsius = _number(
        "cell: temperature_c", cell.get("temperature_c", FILES_C), *_CELSIUS
    )
    q10 = _number("cell: q10", cell.get("q10", Q10), *_RATE)
    rate = 1.0 if celsius == FILES_C else q10 ** ((celsius - FILES_C) / 10.0)
    if not _RATE[0] <= rate <= _RATE[1]:
        raise ValueError(
            f"cell: temperature_c {celsius} with q10 {q10} gives a rate "
            f"factor of {rate}, which must be from {_RATE[0]:g} to "
            f"{_RATE[1]:g}"
        )
    rest = cell["rest_mv"]
    _checks.only_plain("cell: rest_mv", rest)
    if rest is not None and np.ndim(rest) == 0:
        rest = [float(np.asarray(rest))] * n
    rest_mv = _numbers("cell: rest_mv", rest, n, "compartment")
    return _Checked(arrays, channels, rate, rest_mv)


def _stimulus(stim: Any) -> dict[str, Any]:
    """The stimulus keywords for the Rust side, the arrays as it takes them."""
    if stim is None:
        return {"stim_type": "none"}
    _keys(stim, "stim", ("stim_type",), _STIM)
    out = dict(stim)
    for name in _ARRAYS & out.keys():
        _checks.only_plain(f"stim: {name}", out[name])
        kind = np.int64 if name in _WHOLE_ARRAYS else np.float64
        out[name] = np.array(out[name], dtype=kind)
    return out


class General:
    """One general cell with one stimulus, ready to run in Rust.

    Attributes:
        compartments: The number of compartments.
        nstates: The length of the state.
        places: (entry of the cell's channels, gate name) -> (the
            compartments that have the gate, where they start in the
            state).
    """

    def __init__(
        self,
        cell: dict[str, Any],
        files: Mapping[str, _channel_file.Channel],
        stim: dict[str, Any] | None = None,
    ) -> None:
        """Checks the cell and builds its right-hand side.

        Args:
            cell: The cell (see the top of this file).
            files: The channel files that the cell names, by name.
            stim: The stimulus as the keywords of msoaxon_core.GeneralRhs,
                which are MultiRhs's: stim_type and what it needs of
                start, stop, amp, k and k2 (0-based compartments), f,
                epsg, t_syn, g_syn, vsyn, diff, whole and the ev_* arrays.
                None: no stimulus.

        Raises:
            ValueError: For a cell, a file or a stimulus that is not as
                described, with the key, the channel and the compartment
                at fault.
            TypeError: For a value that is no plain number or list.
        """
        _checks.check_environment()
        checked = _checked(cell, files)
        self._checked = checked
        channels = [
            (
                [
                    table(gate.mode, gate.parts, gate.scale, checked.speed)
                    for gate in placed.version.gates.values()
                ],
                [
                    (
                        float(weight),
                        [
                            (list(placed.version.gates).index(name), power)
                            for name, power in powers
                        ],
                    )
                    for weight, powers in placed.version.terms
                ],
                float(placed.e_mv),
                placed.at,
                placed.density,
            )
            for placed in checked.channels
        ]
        self._rhs = _fast._ext.GeneralRhs(
            channels=channels, **checked.arrays, **_stimulus(stim)
        )
        self._native = _fast.Native(self._rhs, {})
        self.compartments = len(checked.rest_mv)
        self.nstates = self._rhs.nstates
        self.places = {
            (at, name): (placed.at, self._rhs.block(at, k)[0])
            for at, placed in enumerate(checked.channels)
            for k, name in enumerate(placed.version.gates)
        }

    def __call__(self, t: float, y: np.ndarray) -> np.ndarray:
        """Returns dy/dt at time t [ms] for the state y."""
        return self._rhs(t, y)

    def described(self) -> dict[str, Any]:
        """Returns the cell as the Rust side holds it, every number.

        The keywords of msoaxon_core.GeneralRhs: the cell's arrays, and
        `channels` as a list of (the gates' tables, the open fraction as
        (weight, [(gate, power)]) terms, the reversal potential, the
        compartments, the densities).
        """
        return self._rhs.described()

    def rest(self) -> np.ndarray:
        """Returns the state a run starts at: rest_mv, its gates settled."""
        y = np.empty(self.nstates)
        y[: self.compartments] = self._checked.rest_mv
        for (at, name), (where, start) in self.places.items():
            gate = self._checked.channels[at].version.gates[name]
            y[start : start + len(where)] = gate.inf(y[where])
        return y

    def run(
        self,
        edges: Sequence[float],
        y0: np.ndarray | None = None,
        *,
        rtol: float = 1e-8,
        atol: float = 1e-8,
        max_step: float | None = None,
        events: object = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Runs the cell from edges[0] to edges[-1].

        Args:
            edges: Two times or more [ms], rising: the solver restarts at
                each, so the times where the stimulus switches belong
                here (_solve.breakpoints).
            y0: The state at edges[0]; None: rest().
            rtol: The relative tolerance (multi.RTOL).
            atol: The absolute tolerance.
            max_step: The largest step [ms]; None: a tenth of the run, as
                mso_axon's.
            events: None, or one or a list of _solve.spike_event's and
                settled_event's: the run stops there.

        Returns:
            (t, y, stopped): the times of the steps, the state at each as
            y[step, place], and whether an event stopped the run. The
            voltage of compartment k is y[:, k].

        Raises:
            ValueError: For edges, tolerances or a state that the solver
                does not take.
            RuntimeError: If the solver fails.
        """
        edges = [float(edge) for edge in edges]
        if y0 is None:
            y0 = self.rest()
        if max_step is None:
            max_step = 0.1 * (edges[-1] - edges[0]) if len(edges) > 1 else 0.0
        return _fast._plain(
            self._native.run_segments, edges, y0, rtol, atol, max_step, events
        )

    def gate(self, y: np.ndarray, channel: int, name: str) -> np.ndarray:
        """Returns a gate's columns of a run's y, one per compartment of it.

        Args:
            y: A run's states, y[step, place].
            channel: The entry of the cell's channels.
            name: The gate's name in the channel's file.
        """
        where, start = self.places[channel, name]
        return y[:, start : start + len(where)]


def run_task(task: tuple[Any, ...]) -> tuple[np.ndarray, np.ndarray, bool]:
    """Builds a cell and runs it: General(cell, files, stim).run(edges, **kw).

    One argument, at the top level of the module, so that
    _parallel.map_tasks can send it to a worker.

    Args:
        task: (cell, files, stim, edges, keywords of General.run).
    """
    cell, files, stim, edges, kw = task
    return General(cell, files, stim).run(edges, **kw)
