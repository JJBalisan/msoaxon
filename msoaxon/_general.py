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


def _floats(
    where: str,
    value: Any,
    count: int | None,
    of: str,
    *,
    whole: bool = False,
    fill: bool = False,
) -> np.ndarray:
    """`value` as finite numbers, one per `of`, in an array of our own.

    The one way a list of numbers comes in: plain numbers only
    (_checks.only_plain), copied once into float64, and never written to
    again. What NumPy cannot hold so (a ragged list, a whole number too
    large for a float) is refused by name.

    Args:
        where: What the value is, for the messages.
        value: The caller's value.
        count: How many numbers it must have; None: any.
        of: What each number belongs to, for the messages.
        whole: Whether the numbers are whole ones, for only_plain.
        fill: Whether one number stands for `count` of them.
    """
    _checks.only_plain(where, value, whole=whole)
    try:
        a = None if value is None else np.array(value, dtype=np.float64)
    except (ValueError, OverflowError) as error:
        _checks.let_handlers_pass()
        raise ValueError(
            f"{where} cannot be held as numbers: {error}"
        ) from None
    if fill and a is not None and a.ndim == 0:
        a = np.full(count, a)
    if a is None or a.ndim != 1:
        raise ValueError(f"{where} must be a list of one number per {of}")
    if count is not None and len(a) != count:
        raise ValueError(
            f"{where} must have one number per {of}: {count}, got {len(a)}"
        )
    for i in np.flatnonzero(~np.isfinite(a)):
        raise ValueError(f"{where}[{i}] must be finite, got {a[i]}")
    a.setflags(write=False)
    return a


def _wholes(
    where: str, value: Any, count: int | None, of: str, n: int
) -> np.ndarray:
    """`value` as compartments of a cell of n: whole numbers, 0-based."""
    a = _floats(where, value, count, of, whole=True)
    for i in np.flatnonzero(a != np.floor(a)):
        raise ValueError(f"{where}[{i}] must be a whole number, got {a[i]}")
    # before they are int64, which holds no 2**63
    for i in np.flatnonzero((a < 0) | (a >= n)):
        raise ValueError(
            f"{where}[{i}] is compartment {int(a[i])}, which does not "
            f"exist: the cell has {n}"
        )
    a = a.astype(np.int64)
    a.setflags(write=False)
    return a


def _one(where: str, value: Any) -> float:
    """`value` as one float; nan for what is no one number."""
    _checks.only_plain(where, value, single=True)
    single = isinstance(value, int | float | np.generic) or (
        type(value) is np.ndarray and value.ndim == 0
    )
    try:
        return float(value) if single else math.nan
    except OverflowError:
        _checks.let_handlers_pass()
        return math.nan


def _number(where: str, value: Any, low: float, high: float) -> float:
    number = _one(where, value)
    if not low <= number <= high:
        raise ValueError(
            f"{where} must be from {low:g} to {high:g}, got "
            f"{_checks.shown(value)}"
        )
    return number


def _finite(where: str, value: Any) -> float:
    number = _one(where, value)
    if not math.isfinite(number):
        raise ValueError(
            f"{where} must be one finite number, got {_checks.shown(value)}"
        )
    return number


def _least(where: str, a: np.ndarray, above: bool) -> None:
    """Raises unless every number is above 0, or not below it."""
    bad = np.flatnonzero(a <= 0.0 if above else a < 0.0)
    for i in bad:
        must = "above 0" if above else "0 or more"
        raise ValueError(f"{where}[{i}] must be {must}, got {a[i]}")


def _tree(parent: np.ndarray, child: np.ndarray, n: int) -> None:
    """Raises unless the edges make one tree of the n compartments.

    Each compartment is walked over once: the time grows with n.
    """
    above = [-1] * n  # the edge that each compartment is the child of
    up = [-1] * n  # and that edge's parent
    for e, (p, c) in enumerate(
        zip(parent.tolist(), child.tolist(), strict=True)
    ):
        if p == c:
            raise ValueError(f"cell: edge {e} joins compartment {c} to itself")
        if above[c] >= 0:
            raise ValueError(
                f"cell: compartment {c} is the child of two edges "
                f"({above[c]} and {e}): the edges must make a tree"
            )
        above[c], up[c] = e, p
    roots = [i for i in range(n) if above[i] < 0]
    if len(roots) != 1:
        found = ", ".join(map(str, roots[:5])) or "none: the edges make a loop"
        raise ValueError(
            "cell: every compartment but one must be the child of an edge; "
            f"those that are not: {found}"
        )
    # with one root and n - 1 children, a compartment that does not lead
    # to the root is on a loop. 0: not seen, 1: on this walk, 2: leads to
    # the root
    state = [0] * n
    state[roots[0]] = 2
    for start in range(n):
        path, at = [], start
        while state[at] == 0:
            state[at] = 1
            path.append(at)
            at = up[at]
        if state[at] == 1:
            raise ValueError(
                f"cell: the edges make a loop through compartment {at}"
            )
        for at in path:
            state[at] = 2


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
        if type(key) is not int and not _checks.is_numpy_integer(type(key)):
            raise TypeError(
                f"{where}: density: a compartment must be an int, got {key!r}"
            )
        if not 0 <= key < n:
            raise ValueError(
                f"{where}: density: compartment {key} does not exist: the "
                f"cell has {n}"
            )
    at = sorted(density)  # a NumPy number finds its int's entry
    g = []
    for key in at:
        number = _one(f"{where}: density[{key}]", density[key])
        if not (math.isfinite(number) and number >= 0.0):
            raise ValueError(
                f"{where}: density[{key}] must be a finite number of 0 or "
                f"more, got {_checks.shown(density[key])}"
            )
        g.append(number)
    places = np.array(at, dtype=np.int64), np.array(g)
    for a in places:
        a.setflags(write=False)
    return places


def _own(version: Any, where: str) -> _channel_file.Version:
    """A version of a file, checked again, in a copy of this module's.

    A loaded file refuses a change, but dict's own methods still reach
    its mappings, and a version can be made by hand. So a version goes
    through its file's own checks once more, as the object that the file
    had, and the cell computes with what comes out of them. A change of
    the file after that changes nothing of the cell.

    Raises:
        _channel_file.ChannelFileError: With `where` and the field, for a
            gate or a term that a file may not have.
    """
    if type(version) is not _channel_file.Version:
        raise TypeError(f"{where} must be a _channel_file.Version")
    gates = {}
    for name, gate in version.gates.items():
        if type(gate) is not _channel_file.Gate:
            raise TypeError(
                f"{where}.gates.{name} must be a _channel_file.Gate"
            )
        parts = {
            key: list(part) if type(part) is tuple else part
            for key, part in gate.parts.items()
        }
        scale = {} if gate.scale is None else {"tau_scale": gate.scale}
        gates[name] = {"mode": gate.mode, **parts, **scale}
    terms = [
        {"weight": weight, "powers": dict(powers)}
        for weight, powers in version.terms
    ]
    return _channel_file._version({"gates": gates, "open": terms}, where)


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
    own = _own(file.versions[version], f"{where}: versions.{version}")
    return _Placed(name, own, e_mv, *places)


@dataclasses.dataclass(frozen=True)
class _Checked:
    """A cell, checked: what the Rust side takes, and what is Python's."""

    arrays: Mapping[str, np.ndarray]
    channels: tuple[_Placed, ...]
    # the rate factor of the cell's temperature
    speed: float
    rest_mv: np.ndarray


def _checked(cell: Any, files: Any) -> _Checked:
    """Takes a cell and its files in, once: checked, each fault named.

    What comes out is this module's own copy, which nothing writes to:
    the Rust side and rest() are both computed from it.
    """
    _keys(cell, "cell", _NEEDED, _OPTIONAL)
    if type(files) is not dict:  # no mapping class: its code is the caller's
        raise TypeError(
            "the channel files must be a mapping of name: "
            f"_channel_file.Channel, a dict; got {type(files).__name__}"
        )
    cap = _floats("cell: cap", cell["cap"], None, "compartment")
    n = len(cap)
    if not 1 <= n <= MAX_COMPARTMENTS:
        raise ValueError(
            "cell: cap must be a list of one number per compartment, 1 to "
            f"{MAX_COMPARTMENTS} of them, got {n}"
        )
    arrays = {
        key: _floats(f"cell: {key}", cell[key], n, "compartment")
        for key in ("cap", "sa", "g_lk", "vlk")
    }
    _least("cell: cap", arrays["cap"], True)
    _least("cell: sa", arrays["sa"], True)
    _least("cell: g_lk", arrays["g_lk"], False)
    for key in ("parent", "child"):
        arrays[key] = _wholes(f"cell: {key}", cell[key], n - 1, "edge", n)
    arrays["g_ax"] = _floats("cell: g_ax", cell["g_ax"], n - 1, "edge")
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
    rest_mv = _floats(
        "cell: rest_mv", cell["rest_mv"], n, "compartment", fill=True
    )
    return _Checked(arrays, channels, rate, rest_mv)


def _place(where: str, value: Any, n: int) -> int:
    """One compartment of a stimulus, checked before Rust sees its size."""
    at = _checks.whole(where, value)
    if not 0 <= at < n:
        raise ValueError(f"{where}={at} is not in 0..{n}")
    return at


def _stimulus(stim: Any, n: int) -> dict[str, Any]:
    """The stimulus keywords for the Rust side, each taken in as a cell is.

    Args:
        stim: The caller's stimulus, or None.
        n: The number of compartments.
    """
    if stim is None:
        return {"stim_type": "none"}
    _keys(stim, "stim", ("stim_type",), _STIM)
    out: dict[str, Any] = {}
    for name, value in stim.items():
        where = f"stim: {name}"
        if name == "stim_type":
            if type(value) is not str:
                raise TypeError(
                    f"{where} must be text, got {_checks.shown(value)}"
                )
            out[name] = value
        elif name == "whole":
            if type(value) is not bool:
                raise TypeError(
                    f"{where} must be True or False, got {_checks.shown(value)}"
                )
            out[name] = value
        elif value is None and (name in _ARRAYS or name == "diff"):
            continue  # left out
        elif name in ("k", "k2"):
            out[name] = _place(where, value, n)
        elif name == "epsg":
            out[name] = tuple(_floats(where, value, 3, "EPSG number").tolist())
        elif name in _WHOLE_ARRAYS:
            out[name] = _wholes(where, value, None, "event", n)
        elif name in _ARRAYS:
            out[name] = _floats(where, value, None, "event")
        else:
            out[name] = _finite(where, value)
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
        files: dict[str, _channel_file.Channel],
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
        n = len(checked.rest_mv)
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
            channels=channels, **checked.arrays, **_stimulus(stim, n)
        )
        self._native = _fast.Native(self._rhs, {})
        self.compartments = n
        self.nstates = self._rhs.nstates
        self.places = {
            (at, name): (placed.at, self._rhs.block(at, k)[0])
            for at, placed in enumerate(checked.channels)
            for k, name in enumerate(placed.version.gates)
        }
        # the start of a run, from the same copy as the Rust side's cell
        rest = np.empty(self.nstates)
        rest[:n] = checked.rest_mv
        for (at, name), (where, start) in self.places.items():
            gate = checked.channels[at].version.gates[name]
            rest[start : start + len(where)] = gate.inf(rest[where])
        rest.setflags(write=False)
        self._rest = rest

    def _state(self, name: str, y: Any) -> np.ndarray:
        # its length is the Rust side's to refuse
        return _floats(name, y, None, "place of the state")

    def __call__(self, t: float, y: np.ndarray) -> np.ndarray:
        """Returns dy/dt at time t [ms] for the state y."""
        return self._rhs(_finite("t", t), self._state("y", y))

    @property
    def native(self) -> _fast.Native:
        """The cell as _solve.integrate runs it (_common.Prepared)."""
        return self._native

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
        return self._rest.copy()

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
            ValueError: For edges, tolerances, a step or a state that are
                not as described, by name.
            TypeError: For a value that is no plain number or list.
            RuntimeError: If the solver fails.
        """
        edges = _floats("edges", edges, None, "edge")
        if (edges[1:] < edges[:-1]).any():
            raise ValueError(
                "edges must be two times or more, none before the one "
                f"before it, got {_checks.shown(edges)}"
            )
        y0 = self._rest if y0 is None else self._state("y0", y0)
        if max_step is None:
            # without two edges there is none, which the Rust side refuses
            ends = edges[[0, -1]].tolist() if len(edges) else [0.0, 0.0]
            max_step = 0.1 * (ends[1] - ends[0])
        return _fast._plain(
            self._native.run_segments,
            edges.tolist(),
            y0,
            _number("rtol", rtol, 0.0, math.inf),
            _number("atol", atol, 0.0, math.inf),
            _number("max_step", max_step, 0.0, math.inf),
            events,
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
