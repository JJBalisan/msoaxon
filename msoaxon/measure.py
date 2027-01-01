"""Passive and synaptic measurements on the soma.

Shared by the scripts and the tests.
"""

import math
from typing import NamedTuple

import numpy as np

from msoaxon import (
    _bisect,
    _checks,
    _dispatch,
    _fast,
    _keywords,
    _removed,
    models,
    synaptic,
)


@_checks.own
class SomaGrid(NamedTuple):
    """soma_voltage's result.

    Attributes:
        t: The uniform grid's times [ms], from t0 to before t1.
        v: The soma voltage at those times minus the v0 given [mV].
    """

    t: np.ndarray
    v: np.ndarray


def soma_voltage(
    t: np.ndarray,
    x: np.ndarray,
    v0: float,
    t0: float,
    t1: float,
    dt: float = 0.001,
) -> SomaGrid:
    """Interpolates a run's soma voltage onto a uniform grid.

    Args:
        t: Times of the run [ms].
        x: The run's state, soma voltage in column 0.
        v0: The resting potential to subtract [mV].
        t0: Grid start [ms].
        t1: Grid end (excluded) [ms].
        dt: Grid spacing [ms].

    Returns:
        SomaGrid(t, v): the grid, and the soma voltage relative to v0 on it.

    Raises:
        ValueError: If v0, t0, t1 or dt is not finite, dt is not > 0, t1
            is before t0, t is empty or falls anywhere, x is not one
            row per time or its soma voltage (column 0) is not finite,
            or the grid has a time before the run's first
            or after its last (a run that stopped on a spike ends there:
            np.interp would hold its last voltage as a plateau).
    """
    _checks.check_environment()
    _checks.plain_arguments(
        _SOMA_VOLTAGE, (t, x, v0, t0, t1, dt), _checks.NO_KEYWORDS
    )
    try:
        _checks.check_finite(v0=v0, t0=t0, t1=t1, dt=dt)
        _bisect.check_positive("dt", dt)
        if t1 < t0:
            raise ValueError(f"t1 must be >= t0, got t0={t0}, t1={t1}")
        _checks.check_run(t, x)
    except (TypeError, ValueError) as error:
        _checks.let_handlers_pass()
        _checks.name_caller(error, _SOMA_VOLTAGE)
        raise
    # one number that is no double is the double of its value, as at the
    # entry of every public function: a longdouble gave longdouble samples
    v0 = _checks.double(v0)
    # a float32 0.01 is taken as the 0.01 it prints as: its rounding would add
    # up along the grid, or make one more step of it
    t0, t1, dt = (
        float(str(v) if isinstance(v, np.float32 | np.float16) else v)
        for v in (np.asarray(v)[()] for v in (t0, t1, dt))
    )
    # np.arange's length is rounded up where (t1 - t0) / dt is a whole number
    # plus a rounding error, so it can hold t1; the count is of the steps
    # that are short of t1 by more than that
    steps = (t1 - t0) / dt
    g = np.arange(t0, t1, dt)[: math.ceil(steps - 1e-9 * max(1.0, steps))]
    slack = 1e-9 * max(1.0, abs(t[0]), abs(t[-1]))  # the grid's own rounding
    if len(g) and (g[0] < t[0] - slack or g[-1] > t[-1] + slack):
        raise ValueError(
            f"the grid runs from {g[0]!r} to {g[-1]!r} ms, but the run only "
            f"has {t[0]!r} to {t[-1]!r} ms"
        )
    # the array that np.interp would make of the column, made here once;
    # it hands a nan on, one under a mask too
    soma = np.asarray(x[:, 0])
    if soma.dtype.kind == "f" and not np.isfinite(soma).all():
        raise _checks.fault(
            ValueError,
            "x must be finite in column 0, the soma's voltage: no run gives "
            "nan or inf",
            "x",
            "soma_voltage",
        )
    return SomaGrid(g, np.interp(g, t, soma) - v0)


# soma_voltage's numbers: it checks them itself
_SOMA_VOLTAGE = _checks.numeric_arguments(soma_voltage)


# The smallest response [mV] that passive_response divides by its step: the
# difference of two runs is exact to the solver's step, so at 1e-9 mV (some
# 1e5 ulp of -68 mV) a resistance is right to 0.05%, and at 1e-12 mV it is not.
PASSIVE_RESOLUTION = 1e-9
# The fewest grid points passive_response takes (#431): a grid step of 0.1 ms
# over the 39.9 ms it reads. tau is the first grid point at 63% of the
# response, so it is no shorter than one grid step, and the default cells'
# tau is 0.12 ms: on a coarser grid tau is the grid's step and not the cell's
# (10 points gave 4.4 ms). rin_peak needs the grid too; rin_steady does not.
MIN_GRID = 400


@_checks.own
class Passive(NamedTuple):
    """passive_response's result.

    Attributes:
        rin_steady: The input resistance at the last grid point, 39.9 ms
            into the 40 ms step [MOhm]. With h current the response is not
            steady by then (see passive_response()).
        rin_peak: The input resistance at the largest deflection in the
            direction of the step [MOhm].
        tau: The time from the step's onset to the first grid point at 63%
            of the response that rin_steady is from [ms].
    """

    rin_steady: float
    rin_peak: float
    tau: float


@_keywords.checked
def passive_response(
    cell: models.Cell,
    *,
    amp: float = -2.0,
    n_grid: int = 200001,
    max_step: float | None = None,
) -> Passive:
    """Measures soma input resistance and time constant from a current step.

    The step lasts 40 ms (5 to 45 ms). The response is the soma voltage
    minus that of an identical run without the step, so any drift of the
    membrane away from v0 cancels. The responses are microvolts (2 pA
    through a few MOhm), while a membrane that is not rest-balanced
    drifts by about 0.1 mV before the step and 0.01 mV during it; a
    constant baseline (v0, or even the voltage at the step onset) is
    swamped by that. The grid stops at 44.9 ms: the implicit solver's
    step that ends exactly at switch-off is evaluated with the current
    already off, so that one point has decayed a little.

    Assumes the step is small enough to stay in the linear range.
    rin_steady is the response at the last grid point, 39.9 ms into the
    step, and tau the first crossing of 63% of it. That is not the steady
    state: the h current takes about a second to settle, so the response
    goes on sagging (in the 45-compartment model after rising until about
    100 ms), and the true steady resistance is lower. With the default
    -2 pA held for 3 s it is 2.009 MOhm for Two() (rin_steady 2.418),
    2.144 for Multi() (2.483) and 2.332 for Multi(morph=with_dendrites())
    (2.672): rin_steady is 15% to 20% above it. A cell without h current
    (Two(model_type="active-KLT")) is steady by then. Either sign of I
    gives positive resistances; the peak is the largest deflection in the
    direction of the step. Resistances depend on the operating point, so
    the default membrane (resting a little below v0) reads about 2% above
    the rest-balanced one.

    rin_peak is read between the solver's steps by a cubic spline, so its
    error is the solver's own: up to 2e-4 (relative) at the default tol of
    1e-8, 5e-3 at 1e-7 and 4e-2 at 1e-6 in the cells tried (#570). A
    max_step of 0.02 ms lowers the last two to 3e-4 and 2e-2, and takes a
    Multi 10 times as long.

    Args:
        cell: The model (models.Multi or models.Two). For a Two, the node
            is the compartment it stands for.
        amp: The step's amplitude [pA], nonzero and finite. The result
            holds for small amplitudes only; no upper limit is checked.
        n_grid: Points of the analysis grid, at least MIN_GRID (400: a
            grid step of 0.1 ms). tau is read off the grid, so it is too
            long by up to one grid step.
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        Passive(rin_steady, rin_peak [MOhm], tau [ms]); rin_steady is the
        resistance at the end of the 40 ms step, tau the time to 63% of
        the response there.

    Raises:
        ValueError: If amp is zero or not finite, or n_grid is not a
            whole number >= MIN_GRID,
            or the response to it is smaller than PASSIVE_RESOLUTION (1e-9
            mV: the step is then rounding, and its ratio to amp no
            resistance); the message gives the amp to use.
    """
    cell = models._enter(
        cell,
        fn="passive_response",
        run={"max_step": max_step},
    )
    _checks.refuse_mode(cell.kw)
    if amp == 0:
        raise ValueError("passive_response needs a nonzero step amp")
    try:  # a float of any kind, or a 0-d array of one
        finite = math.isfinite(_checks.scalar(amp))
    except (TypeError, ValueError):
        _checks.let_handlers_pass()
        finite = True  # no number: the model says so
    if not finite:
        # the model's words, and then whose it is
        raise _checks.fault(
            ValueError,
            f"amp must be finite, got {amp!r}",
            "amp",
            "passive_response",
        )
    n_grid = _checks.whole("n_grid", n_grid, "passive_response")
    if n_grid < MIN_GRID:
        raise _checks.fault(
            ValueError,
            f"n_grid must be >= {MIN_GRID}, got {n_grid!r}",
            "n_grid",
            "passive_response",
        )
    start = 5

    def soma(current: float) -> tuple[np.ndarray, np.ndarray]:
        t, x = _dispatch._run(
            cell, "step", start, 45, current, 50, input_node=1
        )
        # Read the peak between solver steps without moving the steady
        # resistance or the first grid crossing used for tau.
        # The step that ends at switch-off has the current off already, so
        # a spline through it bends back into the response (1.2e-3 too high
        # on a passive Two at tol 1e-6): that step is read linearly.
        linear = np.interp(g, t, x[:, 0])
        hold = (t >= start) & (t < 45)
        inside = g <= t[hold][-1]
        smooth = linear.copy()
        (smooth[inside],) = _fast._ext.cubic_spline(
            t[hold], x[hold, 0], g[inside], [0]
        )
        return linear, smooth

    g = np.linspace(start, 44.9, n_grid)
    step, smooth = soma(amp)
    baseline, rest = soma(0.0)
    dv = step - baseline
    peak = np.max((smooth - rest) * np.sign(amp))
    _checks.check_resolved(
        "passive_response", amp, float(np.max(np.abs(dv))), PASSIVE_RESOLUTION
    )
    w = dv * np.sign(amp)  # the response in the direction of the step
    tau = g[np.argmax(w >= w[-1] * (1 - np.exp(-1)))] - start
    return Passive(
        rin_steady=dv[-1] / amp * 1e3,
        rin_peak=peak / abs(amp) * 1e3,
        tau=tau,
    )


@_checks.own
class Tuning(NamedTuple):
    """tuning_summary's result.

    All but peak are in the unit of x (ms for a delay or an ITD), and all
    but peak are nan for a curve that is zero throughout.

    Attributes:
        peak: The curve's highest value, a probability from 0 to 1.
        width: The full width at half maximum, hi - lo; nan if lo or hi is.
        centre: The midpoint of lo and hi; nan if lo or hi is.
        centroid: The mean of x weighted by the probability.
        lo: Where the curve first falls below half of peak, going down in x
            from its highest sample; nan if it does not on that side.
        hi: The same, going up in x.
    """

    peak: float
    width: float
    centre: float
    centroid: float
    lo: float
    hi: float


@_checks.numbers_first
def tuning_summary(
    x: np.ndarray | list[float], p: np.ndarray | list[float]
) -> Tuning:
    """Summarises a tuning curve (spike probability against delay or ITD).

    The width is the full width at half maximum: the distance between the
    two points where the curve, walking out from its highest sample,
    first falls below half of it, each found by linear interpolation. The
    centre is the midpoint of those two points; the centroid is the
    probability-weighted mean of x over the whole curve.

    Args:
        x: The sample positions, increasing [ms].
        p: The curve at them.

    Returns:
        Tuning(peak, width, centre, centroid, lo, hi), lo and hi being the
        half-maximum points in x. width, centre, lo and hi are nan when
        the curve never falls below half its peak on that side (so all
        four are nan for a flat curve), and everything but peak is nan
        if the curve is zero throughout.

    Raises:
        ValueError: If x is empty or falls anywhere, p is not one
            value for each of x, or a probability is not finite and in
            [0, 1] (a negative weight puts the centroid outside x).
    """
    _checks.check_environment()
    _checks.check_curve("x", x, "p", p)
    _checks.check_all_finite("p", p)
    if np.any((np.asarray(p, float) < 0) | (np.asarray(p, float) > 1)):
        raise ValueError(f"p must be probabilities in [0, 1], got {p!r}")
    x, p = np.asarray(x, float), np.asarray(p, float)
    i = int(np.argmax(p))
    peak = float(p[i])
    nan = float("nan")
    if peak <= 0:
        return Tuning(peak, nan, nan, nan, nan, nan)
    half = peak / 2

    def edge(step: int) -> float:
        j = i
        while 0 <= j + step < len(p):
            j += step
            if p[j] < half:
                # interpolate between the last sample at or above half and j
                return float(
                    np.interp(half, [p[j], p[j - step]], [x[j], x[j - step]])
                )
        return nan

    lo, hi = edge(-1), edge(1)
    return Tuning(
        peak=peak,
        width=hi - lo,
        centre=(lo + hi) / 2,
        centroid=float(np.sum(x * p) / np.sum(p)),
        lo=lo,
        hi=hi,
    )


@_checks.own
class TrainResistance(NamedTuple):
    """train_resistance's result.

    Attributes:
        rin_rest: The soma input resistance that the probe measures without
            the train [MOhm], averaged over one train period around the
            probe's peak.
        rin_train: The same during the train [MOhm].
        change: rin_train / rin_rest - 1, a fraction: 0.1 is a rise of 10%.
        depolarisation: The train's own soma depolarisation, without the
            probe, averaged over the same period [mV].
    """

    rin_rest: float
    rin_train: float
    change: float
    depolarisation: float


@_keywords.checked
def train_resistance(
    cell: models.Cell,
    *,
    freq: float = 300.0,
    n: int = 10,
    amp: float = 30.0,
    probe: float = -100.0,
    probe_tau: tuple[float, float] = (2.0, 4.0),
    max_step: float | None = None,
) -> TrainResistance:
    """Measures the soma input resistance during an EPSC train.

    Khurana et al 2011 saw it rise by up to 60% over trains of up to 2 s,
    while in their model the summed Ih and KLT current stayed nearly
    constant. The train is n EPSC-shaped currents (synaptic.epsc_train:
    current events, whose conductance is a negligible shunt). The probe is a
    slow hyperpolarising current event, slow against the membrane (probe_tau
    against a time constant under a millisecond) and timed so that its peak
    falls in the middle of the train. The input resistance there is the
    probe's response in the train, the difference of the voltage with and
    without the probe, over its current, both averaged over one train
    period. Rest is the same without the train.

    The response is not quite steady, so rin_rest is above the steady
    input resistance and depends on freq (Two(): 2.50 MOhm at 20 Hz,
    2.95 at 300 Hz, 2.42 steady). Both values use the same probe, so the
    change compares like with like.

    Assumes the train stays subthreshold (the model does not spike during
    the probe's peak) and the probe is small enough to stay linear.

    Four runs.

    Args:
        cell: The model (models.Multi or models.Two). For a Two, the node
            is the compartment it stands for.
        freq: The train's pulses per second [Hz].
        n: The number of pulses.
        amp: Each pulse's peak current [pA].
        probe: The probe's peak current [pA], nonzero.
        probe_tau: The probe's (rise, decay) time constants [ms].
        max_step: The solver's largest step [ms]; None: the function's default.

    Returns:
        TrainResistance(rin_rest, rin_train [MOhm], change = rin_train /
        rin_rest - 1, depolarisation [mV], the train's own soma
        depolarisation averaged over the train period at the probe's
        peak; within the period it swings by several mV either way).

    Raises:
        ValueError: If probe is zero, the train is too short to hold
            the probe's peak, freq, amp, probe or probe_tau is not
            finite, freq is not > 0, n is not a whole number >= 1, or
            probe_tau is not 0 < rise < decay (checked before any run).
    """
    cell = models._enter(
        cell,
        fn="train_resistance",
        run={"max_step": max_step},
    )
    _checks.refuse_mode(cell.kw)
    _checks.check_finite(freq=freq, amp=amp, probe=probe)
    _checks.check_tau("probe_tau", probe_tau)
    _bisect.check_positive("freq", freq)
    n = _checks.count("n", n)
    if probe == 0:
        raise ValueError("train_resistance needs a nonzero probe current")
    rise, decay = probe_tau
    t_peak = np.log(decay / rise) * rise * decay / (decay - rise)
    dt = 1000.0 / freq
    t0 = synaptic.T0
    t_probe = t0 + (n - 1) * dt / 2 - t_peak
    if t_probe < 0.5:
        raise ValueError(
            f"a train of {n} pulses at {freq} Hz is too short for a "
            f"probe peaking {t_peak:.1f} ms after its onset"
        )
    t_end = t0 + n * dt + 10.0
    cell = models._Resolved(
        cell.model, cell.v0, cell.node, {"max_step": 0.01, **cell.kw}
    )
    when = t_probe + t_peak
    train = synaptic.epsc_train(n, freq, amp, t0)
    pulse = synaptic.current_event(t_probe, probe, tau=probe_tau)
    null = synaptic.current_event(t0, 0.0)

    # one train period around the probe's peak: the train's own transients
    # ride on the response, and over a whole period they average out
    grid = np.linspace(when - dt / 2, when + dt / 2, 201)
    i_probe = probe * synaptic.epsg_unitary(grid - t_probe, probe_tau)  # pA

    def soma(events: tuple[synaptic.Event, ...]) -> np.ndarray:
        t, x = _dispatch._run(
            cell,
            "Events",
            0.0,
            0.0,
            1.0,
            t_end,
            input_node=1,
            syn=synaptic.SynParams(t_end=t_end, events=events),
        )
        return np.interp(grid, t, x[:, 0])

    def resistance(dv: np.ndarray) -> float:
        return float(np.mean(dv) / np.mean(i_probe) * 1e3)

    v_rest = soma((null,))
    rin_rest = resistance(soma((pulse,)) - v_rest)
    v_train = soma(train)
    rin_train = resistance(soma((*train, pulse)) - v_train)
    return TrainResistance(
        rin_rest=rin_rest,
        rin_train=rin_train,
        change=rin_train / rin_rest - 1,
        depolarisation=float(np.mean(v_train - v_rest)),
    )


__getattr__ = _removed.hook(__name__)
