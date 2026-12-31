"""The searches of msoaxon._bisect in Python, as they were until #343.

The package runs them in Rust (rust/msoaxon-engine/src/searches.rs). These
are for the tests alone: test_searches.py holds Rust to the same probes, to
the bit, on the same responses. msoaxon._bisect says what each search does.
Shared with the package: the constants that it reads itself, the checks of the
arguments and the error of a cell that fires with no input.
"""

import math
from collections.abc import Callable, Iterable

from msoaxon._bisect import (
    LEAST,
    MIN_WIDTH,
    Response,
    _check_quiet,
    _limits,
)

# The constants of these searches alone. Rust's are held to them (test_fast.py).

# after a prediction spikes, crossing probes this fraction of the bracket
# back from it (issue #18)
HEDGE = 0.25
# crossing keeps a prediction this fraction of the tolerance inside the
# bracket, so that a near-exact prediction closes it in two runs
PREDICT_MARGIN = 0.4
# crossing bisects after this many probes in a row land on the same side
# without halving the bracket
STALL_PROBES = 3
# a prediction floors a peak [mV] here before taking log(peak / level)
PEAK_FLOOR = 1e-3
# a prediction from one point: dh/dlog(x), measured for the EPSG-pair thresholds
LOG_SLOPE = 6.0
# smallest_crossing steps up by at least this ratio while nothing spikes
MIN_STEP_UP = 1.01
# where nothing spikes from its guess up to the ceiling, smallest_crossing
# halves the guess at most this many times before it gives inf (deep review
# B3): a firing range can lie wholly below a guess that does not fire
BELOW_STEPS = 10
# a range counts as that wide if it also fires at this many points spread evenly
# over the width above its edge, so a gap of a fifth of the width is seen
WIDTH_PROBES = 5
# the bracket of a range's edge when its width is tested, over the edge
EDGE_TOL = 1e-4
# the scan for lower ranges probes at exp(k * SCAN_STEP), k whole: steps of
# 0.08%, so a range MIN_WIDTH wide cannot lie between two of them
SCAN_STEP = 8e-4
SCAN_COARSE = 4  # fine steps in a coarse one; a power of 2
SCAN_STEPS = 68  # fine steps scanned below the lowest range found: 5.29%
# fine steps below the lowest value that fires of which none is passed over:
# 0.32%. The silent peak beside a range can be a third of the level (#557)
SCAN_NEAR = 4
# the peak, over the level, below which a rise towards the threshold is taken
# to hide no firing range further down, and below which the scan ends
SCAN_QUIET = 0.8
SCAN_END = 0.6


def _exp(x: float) -> float:
    """math.exp, but inf on overflow (as libm and Rust's f64::exp give)."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def _divisible(a: float, b: float) -> bool:
    """Whether a value lies between a and b."""
    return min(a, b) < (a + b) / 2 < max(a, b)


def smallest_firing(
    fires: Callable[[float], bool],
    guess: float,
    ceiling: float,
    rel_tol: float,
) -> float:
    """Doubling from `guess`, then bisection."""
    guess, ceiling, rel_tol = _limits(guess, ceiling, rel_tol)
    lo, hi = 0.0, guess
    fired = fires(hi)
    _check_quiet(fires(0.0))
    while not fired:
        lo, hi = hi, hi * 2
        if hi > ceiling:
            return math.inf
        fired = fires(hi)
    while hi - lo > rel_tol * hi and _divisible(lo, hi):
        mid = (lo + hi) / 2
        _check_quiet(mid < LEAST)
        lo, hi = (lo, mid) if fires(mid) else (mid, hi)
    return hi


def crossing(
    respond: Response,
    x_no: float,
    x_yes: float,
    tol: Callable[[float, float], float],
    level: float,
    points: Iterable[tuple[float, float]] = (),
    log: bool = False,
) -> tuple[float, float]:
    """Narrows [x_no, x_yes] by prediction, hedge and bisection."""
    pts = list(points)
    f, finv = (math.log, _exp) if log else (float, float)
    same, last, mark = 0, None, abs(x_yes - x_no)
    overshot = False  # the last probe was a prediction, and it spiked
    while abs(x_yes - x_no) > tol(x_no, x_yes) and _divisible(x_no, x_yes):
        lo, hi, t = (
            min(x_no, x_yes),
            max(x_no, x_yes),
            PREDICT_MARGIN * tol(x_no, x_yes),
        )
        x, split, predicted = _predict(pts, level, f, finv), None, False
        if (
            x is None
            or not lo < x < hi
            or (same >= STALL_PROBES and hi - lo > mark / 2)
        ):
            same, mark = 0, (hi - lo) / 2
            if overshot:  # just short of the overshoot, not the midpoint
                x, split = x_yes - HEDGE * (x_yes - x_no), hi - lo
            else:
                x = (lo + hi) / 2
        else:
            # hi - lo > tol = t / PREDICT_MARGIN > 2 * t, so lo + t < hi - t
            x, predicted = min(max(x, lo + t), hi - t), True
        spiked, peak = respond(x)
        overshot = predicted and spiked
        if spiked:
            x_yes = x
        else:
            x_no = x
            pts.append((x, peak))
        same = same + 1 if spiked == last else 1
        if same == 1:
            mark = abs(x_yes - x_no) if split is None else split
        last = spiked
    return x_no, x_yes


def _predict(
    pts: list[tuple[float, float]],
    level: float,
    f: Callable[[float], float],
    finv: Callable[[float], float],
) -> float | None:
    """Where the peak reaches `level`, from the three nearest points."""
    near = sorted(
        (abs(h), f(x), h)
        for x, p in pts
        for h in [math.log(max(p, PEAK_FLOOR) / level)]
    )[:3]
    xs, hs = [x for _, x, _ in near], [h for _, _, h in near]
    if len(near) == 3 and len(set(hs)) == 3:
        (x0, x1, x2), (h0, h1, h2) = xs, hs
        est = (
            x0 * h1 * h2 / ((h0 - h1) * (h0 - h2))
            + x1 * h0 * h2 / ((h1 - h0) * (h1 - h2))
            + x2 * h0 * h1 / ((h2 - h0) * (h2 - h1))
        )
    elif len(near) >= 2 and hs[0] != hs[1]:
        est = xs[0] - hs[0] * (xs[1] - xs[0]) / (hs[1] - hs[0])
    elif len(near) == 1 and f is math.log:
        est = xs[0] - hs[0] / LOG_SLOPE
    else:
        return None
    if not math.isfinite(est):
        return None
    # a nearly flat response extrapolates far past float range (exp of a
    # log-amplitude beyond ~709): _exp gives inf, which the callers clamp
    return finv(est)


def smallest_crossing(
    respond: Response,
    guess: float,
    ceiling: float,
    rel_tol: float,
    level: float,
    *,
    descent: float = 1.25,
    below: bool = True,
) -> float:
    """Steps to a bracket from `guess`, then crossing()."""
    guess, ceiling, rel_tol = _limits(guess, ceiling, rel_tol)
    descent = float(descent)
    if not descent > 1:
        raise ValueError(f"descent must be > 1, got {descent!r}")
    pts, x = [], guess
    lo = hi = None
    while lo is None or hi is None:
        if x > ceiling:
            if lo is not None and lo >= ceiling and hi is None and below:
                return _below(respond, guess, rel_tol, level)
            if lo is None or lo >= ceiling:
                return math.inf
            x = ceiling  # the threshold may lie between lo and it (#299)
        spiked, peak = respond(x)
        if lo is None and hi is None:  # the first run, at the guess
            _check_quiet(respond(0.0)[0])
        if spiked:
            hi = x if hi is None else min(hi, x)
        else:
            lo = x if lo is None else max(lo, x)
            pts.append((x, peak))
        if hi is None:  # nothing spikes yet: go up
            x = min(
                max(
                    _predict(pts, level, math.log, _exp) or 2 * lo,
                    MIN_STEP_UP * lo,
                ),
                2 * lo,
            )
        elif (
            lo is None
        ):  # everything spikes: come down, 1.25x first, then halving
            x = hi / descent if hi == guess else hi / 2
            _check_quiet(x < LEAST)
    _, hi = crossing(
        respond, lo, hi, lambda _, y: rel_tol * y, level, pts, log=True
    )
    return hi


def _below(
    respond: Response, guess: float, rel_tol: float, level: float
) -> float:
    """smallest_crossing below a guess that fires nowhere above."""
    x, hi, under = guess, None, None
    for _ in range(BELOW_STEPS):
        if x / 2 < LEAST:
            break
        x /= 2
        spiked, peak = respond(x)
        if spiked:
            hi, under = x, None
        elif hi is not None and under is None:
            under = x, peak
    if hi is None:
        return math.inf
    while under is None:
        x = hi / 2
        _check_quiet(x < LEAST)
        spiked, peak = respond(x)
        if spiked:
            hi = x
        else:
            under = x, peak
    lo = under[0]
    _, hi = crossing(
        respond, lo, hi, lambda _, y: rel_tol * y, level, [under], log=True
    )
    return hi


def lowest_crossing(
    respond: Callable[[float], tuple[bool, float]],
    guess: float,
    ceiling: float,
    rel_tol: float,
    level: float,
) -> float:
    """The lower edge of the lowest wide firing range (#305)."""
    guess, ceiling, rel_tol = _limits(guess, ceiling, rel_tol)
    seen: dict[float, tuple[bool, float]] = {}

    def probe(x: float) -> tuple[bool, float]:
        if x not in seen:
            seen[x] = respond(x)
        return seen[x]

    def fires(floor: float, top: float) -> list[float]:
        return [x for x, r in seen.items() if floor < x <= top and r[0]]

    tol = min(rel_tol, EDGE_TOL)
    floor = 0.0  # silent, and no range below it is wide
    while guess <= ceiling:
        known = min(fires(floor, ceiling), default=ceiling)
        found = smallest_crossing(
            probe, guess, known, MIN_WIDTH, level, below=False
        )
        edge = found < math.inf
        if not edge:  # so the ceiling is silent
            top = found = ceiling
        else:
            top = max(_silent(seen, found))
        _scan(probe, top, floor, level, edge=edge)
        if not fires(floor, found):
            break
        while above := fires(floor, found):
            yes = min(above)
            no = max(_silent(seen, yes))
            # the edge first, so that the value tested is the one returned
            while yes - no > tol * yes and _divisible(no, yes):
                middle = (no + yes) / 2
                no, yes = (no, middle) if probe(middle)[0] else (middle, yes)
            for j in range(1, WIDTH_PROBES + 1):
                x = yes * (1 + j / WIDTH_PROBES * MIN_WIDTH)
                if not probe(x)[0]:
                    floor = x
                    break
            else:
                return yes
        guess = floor
    return math.inf


def _silent(seen: dict[float, tuple[bool, float]], below: float) -> list[float]:
    """The probed values under `below` that did not spike."""
    return [x for x, (spiked, _) in seen.items() if x < below and not spiked]


def _scan(
    probe: Callable[[float], tuple[bool, float]],
    top: float,
    floor: float,
    level: float,
    *,
    edge: bool,
) -> None:
    """lowest_crossing's scan down from `top`, which is silent."""
    k = SCAN_COARSE * math.ceil(math.log(top) / SCAN_STEP / SCAN_COARSE)
    lowest = k - SCAN_COARSE  # k itself can lie a step above top

    def at(k: int) -> tuple[bool, float]:
        nonlocal lowest, edge
        x = min(_exp(k * SCAN_STEP), top)
        spiked, peak = probe(x)
        if spiked:
            _check_quiet(x < LEAST)
            lowest, edge = min(lowest, k), True
        return spiked, peak

    def passes(
        k: int, below: tuple[bool, float], above: tuple[bool, float]
    ) -> bool:
        """Whether the step down from point k is passed over."""
        if edge and k > lowest - SCAN_NEAR:
            return False
        return not (below[0] or above[0]) and (
            below[1] < above[1] < SCAN_QUIET * level
        )

    def halve(
        k: int, above: tuple[bool, float], n: int, below: tuple[bool, float]
    ) -> None:
        """Probes between points k and k - n, whose responses are known."""
        if n > 1 and not passes(k, below, above):
            middle = at(k - n // 2)
            halve(k, above, n // 2, middle)
            halve(k - n // 2, middle, n // 2, below)

    # known; a peak that is on a limit to the last bit can tip either way
    above = probe(top)
    while k > lowest - SCAN_STEPS and _exp(k * SCAN_STEP) > floor:
        below = at(k - SCAN_COARSE)
        halve(k, above, SCAN_COARSE, below)
        if passes(k, below, above) and below[1] < SCAN_END * level:
            break
        k, above = k - SCAN_COARSE, below
