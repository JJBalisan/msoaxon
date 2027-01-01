"""Runs a Multi or a Two and its general cell, and compares them (#623).

Test code only. A model is run by msoaxon.run. Its general cell
(rebuilt_cells.of) is run by msoaxon.run too where the model starts with
settled gates, the only start a general cell has; where it does not (a
Multi without rebalance_rest), the cell's equations are run from the
model's own start.

The two runs take other steps, so the voltages are compared on a grid of
0.01 ms: between two steps, the cubic through their voltages and slopes.

RULE is #623's: a voltage of the general cell is within 0.005 mV plus
1e-4 of the model's. share() gives the largest difference as a share of
that room: 1 or less holds the rule.

A threshold is searched here, for both forms alike, with the rule of the
two papers: a spike is the read compartment rising FACTOR above the soma.
The public searches read a general cell by another rule, a height above
the run's start (_general_cell): with 23.5 mV their rheobase is within
1 % of the model's (tests/test_rebuilt_cells_slow.py), but it is not the
same number, so they cannot show that two forms agree to 1e-4.
"""

import dataclasses
import math
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import rebuilt_cells

import msoaxon
from msoaxon import _common, _fast, _solve, models, multi, synaptic, two

RULE_MV, RULE_SHARE = 0.005, 1e-4
STEP_MS = 0.01
FACTOR = _common.FACTOR
REL_TOL = 1e-4  # of a threshold search, as the public searches' default
# The searches here end four times nearer, so that two cells with one
# threshold end well within REL_TOL of each other: one last interval
# apart at most, a quarter of it.
SEARCH = REL_TOL / 4.0


@dataclasses.dataclass(frozen=True)
class Input:
    """One input of a run: msoaxon.run's arguments after the cell."""

    stim: str
    start: float
    stop: float
    amp: float
    t_end: float = 20.0
    node: int = 1
    syn: synaptic.SynParams | None = None

    def scaled(self, amp: float) -> "Input":
        """The same input with another amplitude."""
        return dataclasses.replace(self, amp=amp)


def _stimulus(given: Input) -> _common.Stimulus:
    syn = given.syn or synaptic.SynParams()
    return _common.stimulus(
        given.stim, given.start, given.stop, given.amp, given.t_end, syn
    )


def equations(
    cell: Any, rebuilt: rebuilt_cells.Rebuilt, given: Input
) -> tuple[Callable[..., np.ndarray], Any]:
    """Returns the model's right-hand side and the general cell's."""
    s = _stimulus(given)
    if isinstance(cell, models.Multi):
        morph = cell.morph or multi.LUMPED
        mem = multi.membrane(cell.v0, morph=morph, **dict(cell.membrane or ()))
        own = _fast.build_native(
            given.stim, s, given.node, multi.ALL_GATES, mem, morph
        )
        site, whole = given.node, False
    else:
        params = two.get_params(
            *(cell.v0, cell.node, given.node, cell.model_type),
            **dict(cell.params or ()),
        )
        own = _fast.build_two_native(given.stim, s, params)
        site, whole = min(given.node, 2), True
    keywords = _fast.stimulus(given.stim, s, site, None, whole)
    return own, rebuilt.general(keywords)


def size_of(own: Callable[..., np.ndarray], least: int) -> int:
    """Returns the length of a model's own state."""
    for size in range(least, least + 1000):
        try:
            own(0.0, np.zeros(size))
        except ValueError:
            continue
        return size
    raise AssertionError("no state length fits")


def derivatives_apart(
    cell: Any,
    rebuilt: rebuilt_cells.Rebuilt,
    given: Input,
    times: tuple[float, ...] = (4.0, 5.1, 5.5, 6.3, 9.0, 16.0),
    seed: int = 623,
) -> float:
    """Returns how far the two derivatives are apart on states of chance.

    The largest difference over 200 states and the times, as a share of
    the largest derivative of the state.
    """
    own, general = equations(cell, rebuilt, given)
    n, places = general.compartments, rebuilt.places
    size = size_of(own, int(places.max()) + 1)
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(200):
        x = np.concatenate(
            [rng.uniform(-120.0, 60.0, n), rng.random(len(places) - n)]
        )
        full = np.full(size, 0.5)
        full[places] = x
        t = float(rng.choice(times))
        want, got = own(t, full)[places], general(t, x)
        worst = max(worst, np.abs(got - want).max() / np.abs(want).max())
    return worst


def on_grid(t: np.ndarray, y: np.ndarray, f: Any, n: int, t_end: float):
    """Returns the n voltages of a run on the grid of STEP_MS.

    The slopes are asked just inside each step: an input's current jumps
    at a cut.
    """
    grid = np.arange(0.0, t_end + 1e-4, STEP_MS)
    at = np.clip(np.searchsorted(t, grid, side="left"), 1, len(t) - 1)
    out = np.empty((len(grid), n))
    for i in np.unique(at):
        t0, h = t[i - 1], t[i] - t[i - 1]
        here = at == i
        if h == 0.0:  # a cut: the solver starts again at the same time
            out[here] = y[i, :n]
            continue
        d0 = f(t0 + 1e-6 * h, y[i - 1])[:n]
        d1 = f(t0 + (1.0 - 1e-6) * h, y[i])[:n]
        s = ((grid[here] - t0) / h)[:, None]
        out[here] = (
            (2 * s**3 - 3 * s**2 + 1) * y[i - 1, :n]
            + (s**3 - 2 * s**2 + s) * h * d0
            + (3 * s**2 - 2 * s**3) * y[i, :n]
            + (s**3 - s**2) * h * d1
        )
    return out


def run_model(cell: Any, given: Input) -> tuple[np.ndarray, np.ndarray]:
    """One run of the model by msoaxon.run."""
    keywords = {} if given.syn is None else {"syn": given.syn}
    return msoaxon.run(
        *(cell, given.stim, given.start, given.stop, given.amp, given.t_end),
        input_node=given.node,
        **keywords,
    )


def run_rebuilt(
    rebuilt: rebuilt_cells.Rebuilt,
    given: Input,
    two_steps: bool,
    own_start: bool | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """One run of the general cell.

    Args:
        rebuilt: The cell.
        given: The input.
        two_steps: Whether the model is a Two, whose largest step is
            two.MAX_STEP and not a tenth of the run.
        own_start: Whether the run starts at the model's own start and
            is made by the cell's equations. None: only where the model
            does not start settled. False is msoaxon.run, from the
            settled start.
    """
    if own_start is None:
        own_start = not rebuilt.settled
    max_step = two.MAX_STEP if two_steps else 0.1 * given.t_end
    if not own_start:
        keywords = {} if given.syn is None else {"syn": given.syn}
        return msoaxon.run(
            *(rebuilt.cell, given.stim, given.start, given.stop),
            *(given.amp, given.t_end),
            input_node=min(given.node, len(rebuilt.data["sa"])),
            input_scaling=rebuilt.scaling,
            max_step=max_step,
            **keywords,
        )
    s = _stimulus(given)
    whole = rebuilt.scaling == "none"
    general = rebuilt.general(
        _fast.stimulus(given.stim, s, given.node, None, whole)
    )
    start, stop = given.start, given.stop
    if given.stim == "Events":
        start, stop = s.start, s.stop
    onsets = () if s.events is None else s.events["t"]
    cuts = _solve.breakpoints(
        given.stim, start, stop, given.t_end, onsets=onsets
    )
    t, y, _ = general.run(
        [0.0, *cuts, given.t_end],
        rebuilt.start,
        rtol=rebuilt.tol,
        atol=rebuilt.tol,
        max_step=max_step,
    )
    return t, y


@dataclasses.dataclass(frozen=True)
class Both:
    """The voltages of both forms on the grid, and what the runs took."""

    want: np.ndarray
    got: np.ndarray
    seconds: tuple[float, float]
    steps: tuple[int, int]

    @property
    def share(self) -> float:
        """The largest difference as a share of the rule's room."""
        room = RULE_MV + RULE_SHARE * np.abs(self.want)
        return float((np.abs(self.got - self.want) / room).max())

    @property
    def apart_mv(self) -> float:
        """The largest difference [mV]."""
        return float(np.abs(self.got - self.want).max())

    @property
    def worst(self) -> tuple[float, int]:
        """The time [ms] and the compartment (from 1) of the share."""
        room = RULE_MV + RULE_SHARE * np.abs(self.want)
        share = np.abs(self.got - self.want) / room
        i, k = np.unravel_index(np.argmax(share), share.shape)
        return float(i * STEP_MS), int(k) + 1


def both(
    cell: Any,
    given: Input,
    rebuilt: rebuilt_cells.Rebuilt | None = None,
    own_start: bool | None = None,
) -> Both:
    """Runs the model and its general cell with one input.

    Args:
        cell: The Multi or the Two.
        given: The input.
        rebuilt: The general cell; None: rebuilt_cells.of(cell). A test
            gives one with an error planted in it.
        own_start: As run_rebuilt's.
    """
    rebuilt = rebuilt or rebuilt_cells.of(cell)
    own, general = equations(cell, rebuilt, given)
    n = general.compartments
    clock = time.perf_counter
    t0 = clock()
    t, x = run_model(cell, given)
    t1 = clock()
    is_two = isinstance(cell, models.Two)
    t_got, x_got = run_rebuilt(rebuilt, given, is_two, own_start)
    t2 = clock()
    return Both(
        on_grid(t, x, own, n, given.t_end),
        on_grid(t_got, x_got, general, n, given.t_end),
        (t1 - t0, t2 - t1),
        (len(t), len(t_got)),
    )


def peak_above_soma(x: np.ndarray, node: int, t: Any = None) -> float:
    """Returns the highest node - soma of a run [mV].

    The top of the parabola through the largest value and its two
    neighbours: the largest value of the steps alone is up to 0.01 mV
    low, which moves a threshold by 5e-5 of its value where the peak
    grows smoothly through the criterion.

    Args:
        x: The run's states, x[step, place].
        node: The compartment, from 1.
        t: The times of the steps; None: they are evenly spaced.
    """
    above = x[:, node - 1] - x[:, 0]
    i = int(np.argmax(above))
    if not 0 < i < len(above) - 1:
        return float(above[i])
    t = np.arange(len(above), dtype=float) if t is None else t
    left, right = t[i] - t[i - 1], t[i + 1] - t[i]
    if left <= 0.0 or right <= 0.0:  # a cut: two steps at one time
        return float(above[i])
    # the parabola a s^2 + b s + above[i] of s = t - t[i]
    down, up = above[i - 1] - above[i], above[i + 1] - above[i]
    a = (up / right + down / left) / (left + right)
    b = (up * left / right - down * right / left) / (left + right)
    return float(above[i] - 0.25 * b * b / a) if a < 0.0 else float(above[i])


def fires(x: np.ndarray, node: int, t: Any = None) -> bool:
    """Whether a run spiked by the papers' rule: node above the soma."""
    return peak_above_soma(x, node, t) >= FACTOR


def threshold(
    fires_at: Callable[[float], bool], guess: float, rel_tol: float = SEARCH
) -> float:
    """Returns the smallest amplitude that fires, by halving.

    The same amplitudes are tried for any cell, so two cells that agree
    give the same number, or numbers one last interval apart.

    Args:
        fires_at: Whether a run at an amplitude spikes.
        guess: An amplitude to start at, > 0.
        rel_tol: The width of the last interval over its upper end.

    Returns:
        The upper end of the last interval; inf if nothing up to 64
        times the guess fires.
    """
    low, high = 0.0, guess
    for _ in range(7):
        if fires_at(high):
            break
        low, high = high, 2.0 * high
    else:
        return math.inf
    while high - low > rel_tol * high:
        middle = 0.5 * (low + high)
        if fires_at(middle):
            high = middle
        else:
            low = middle
    return high


def thresholds(
    cell: Any,
    given: Input,
    rebuilt: rebuilt_cells.Rebuilt | None = None,
    rel_tol: float = SEARCH,
) -> tuple[float, float, tuple[float, float]]:
    """Returns the threshold of the model and of its general cell.

    The input's amplitude is the search's first guess.

    Returns:
        (the model's, the general cell's, the seconds each search took).
    """
    rebuilt = rebuilt or rebuilt_cells.of(cell)
    is_two = isinstance(cell, models.Two)
    node = 2 if is_two else cell.node

    def model_fires(amp: float) -> bool:
        t, x = run_model(cell, given.scaled(amp))
        return fires(x, node, t)

    def rebuilt_fires(amp: float) -> bool:
        t, x = run_rebuilt(rebuilt, given.scaled(amp), is_two)
        return fires(x, rebuilt.node, t)

    clock = time.perf_counter
    t0 = clock()
    want = threshold(model_fires, given.amp, rel_tol)
    t1 = clock()
    got = threshold(rebuilt_fires, given.amp, rel_tol)
    return want, got, (t1 - t0, clock() - t1)


def planted(
    rebuilt: rebuilt_cells.Rebuilt, channel: str, at: int, by: float = 1.01
) -> rebuilt_cells.Rebuilt:
    """Returns the cell with one conductance changed: a planted error.

    Args:
        rebuilt: The cell.
        channel: "leak", or the start of a channel file's name: the
            first such channel with a density at the compartment.
        at: The compartment, from 1.
        by: The factor: 1 % more.
    """
    data = dict(rebuilt.data)
    if channel == "leak":
        g_lk = np.array(data["g_lk"], dtype=float)
        g_lk[at - 1] *= by
        data["g_lk"] = g_lk
        return dataclasses.replace(rebuilt, data=data)
    entries = [dict(entry) for entry in data["channels"]]
    for entry in entries:
        if entry["channel"].startswith(channel) and at - 1 in entry["density"]:
            entry["density"] = dict(entry["density"])
            entry["density"][at - 1] *= by
            data["channels"] = entries
            return dataclasses.replace(rebuilt, data=data)
    raise AssertionError(f"no {channel} at compartment {at}")
