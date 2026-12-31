"""Searches for the smallest input that fires.

New analysis code: crossing / smallest_crossing (bisection helped by
interpolation, used by coincidence.coincident_threshold,
coincidence.coincidence_window and somatic.rheobase_current) and
smallest_firing (plain bisection, the yes/no search they are measured
against). The MATLAB port's own search (threshold._search, BinarySearch.m's
halving search) is separate and stays as it is by choice: the threshold
graphs and the comparison with the repo's jpgs use its values.

Every search assumes that zero input doesn't fire, the halving one too, and
checks it with one run at zero right after its first run, whether that one
fired or not (#477). FiresWithoutInputError says that the cell fires anyway:
there is then no smallest input, and what a search found depended on its
guess (or it halved towards zero: smallest_firing for ~1000 runs,
smallest_crossing for ever). A search whose ceiling is below LEAST makes no
run at all. Where one threshold takes more than one search, or replays one
after a failure, the later ones are told of that run (Own.quiet).

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/BinarySearch.m
(the other MATLAB files: the same address with their name)
"""

import math
from collections.abc import Callable, Iterable
from typing import NamedTuple, SupportsFloat

from msoaxon import _checks

Response = Callable[[float], tuple[bool, float]]

# after a prediction spikes, crossing probes this fraction of the bracket
# back from it (issue #18)
HEDGE = 0.25
# crossing keeps a prediction this fraction of the tolerance inside the
# bracket, so that a near-exact prediction closes it in two runs
PREDICT_MARGIN = 0.4
# crossing bisects after this many probes in a row land on the same side
# without halving the bracket
STALL_PROBES = 3
# _predict floors a peak [mV] here before taking log(peak / level)
PEAK_FLOOR = 1e-3
# _predict with one point: dh/dlog(x), measured for the EPSG-pair thresholds
LOG_SLOPE = 6.0
# smallest_crossing steps up by at least this ratio while nothing spikes
MIN_STEP_UP = 1.01
# where nothing spikes from its guess up to the ceiling, smallest_crossing
# halves the guess at most this many times before it gives inf (deep review
# B3): a firing range can lie wholly below a guess that does not fire
BELOW_STEPS = 10
# the searches try no input outside this range (by more than a few percent):
# in it no step, sum or product of theirs overflows or underflows
LEAST = 1e-300
MOST = 1e300
# lowest_crossing's threshold is the lower edge of a firing range at least this
# wide, over that edge; narrower ranges are left out (#305)
MIN_WIDTH = 1e-3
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
    """Whether a value lies between a and b: a bracket can still narrow.

    Every bisection here stops where none does, so that a tolerance below
    the spacing of floats ends too (#337).
    """
    return min(a, b) < (a + b) / 2 < max(a, b)


def smallest_firing(
    fires: Callable[[float], bool],
    guess: float,
    ceiling: float,
    rel_tol: float,
) -> float:
    """Finds the smallest x with fires(x), by doubling and then bisection.

    Assumes firing only gets easier as x grows. Doubles from `guess`
    until fires(hi), giving up with inf once the next doubling would
    exceed `ceiling` (so values between the last tested one and the
    ceiling are never tried), then bisects [lo, hi] until
    hi - lo <= rel_tol * hi. Zero is tested once, after `guess`.

    Args:
        fires: The predicate, fires(x) -> bool.
        guess: The first value tried.
        ceiling: The largest value worth trying.
        rel_tol: The relative width of the final bracket.

    Returns:
        hi, the smallest value seen to fire, or inf.

    Raises:
        ValueError: See _limits.
        FiresWithoutInputError: If fires(0.0).
    """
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
    """Narrows a bracket [x_no, x_yes] around where a response first spikes.

    Runs that don't spike give their peak below `level`, and the peak
    rises smoothly to `level` at the boundary (B4 of the search-speed
    plan: at the searches' default 10 mV criterion there is no jump
    there). A relative criterion of half the spike height (~19 mV, on
    the upstroke of the 45-compartment and TwoCpt.m spikes) still
    converges, with ~7% more runs (issue #21).

    Each step predicts the boundary from the non-spiking points
    (_predict) and probes there, kept 0.4 tol (PREDICT_MARGIN) inside
    the bracket so that a near-exact prediction closes it in two runs.
    It bisects instead when there is no usable prediction, when the
    prediction falls outside the bracket, or when three probes
    (STALL_PROBES) in a row landed on the same side without halving the
    bracket.

    A prediction that spikes has overshot, and since it adds no
    non-spiking point the next prediction is no better. Bisecting then
    probes far below a boundary that usually sits just under the
    overshoot, and the search alternates overshoot, midpoint, overshoot,
    each pair barely halving the bracket (issue #18: 17 runs against
    bisection's 15). So the step after an overshoot probes a quarter of
    the bracket back from it (HEDGE) instead of at the midpoint: that
    run usually lands just short of the boundary and gives the next
    prediction a close point. The stall test measures that step against
    the bracket it split, not the quarter left.

    Args:
        respond: respond(x) -> (spiked, peak).
        x_no: A value that doesn't spike; it may be the larger one.
        x_yes: A value that spikes.
        tol: tol(x_no, x_yes) -> the bracket width to stop at.
        level: The peak at which a run spikes (the criterion).
        points: Known non-spiking (x, peak) pairs to start from.
        log: Predict in log(x) rather than x.

    Returns:
        The final (x_no, x_yes), once |x_yes - x_no| <= tol(x_no, x_yes).
    """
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
    """Predicts where the peak reaches `level` from the nearest points.

    Inverse quadratic interpolation (secant with two points) of f(x)
    against h = log(peak / level), through the three non-spiking points
    with the smallest |h|; one point alone uses the slope measured for
    the EPSG-pair thresholds, dh/dlog x ~ 6 (LOG_SLOPE; after the B4
    experiments, scripts in the search-speed work). None if there is
    nothing to go on.
    """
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
    """Does smallest_firing with the bisection replaced by prediction.

    Starts at `guess` like smallest_firing, but finds the bracket by prediction
    (see crossing) rather than by doubling up or halving towards zero: while
    everything spikes it steps down (`descent` first, 1.25x by default since
    EPSG thresholds usually sit just below the guess, then 2x per step), while
    nothing does it steps up (to the prediction, at most 2x per step). A step
    past `ceiling` tries the ceiling itself, and only if that does not spike
    gives up with inf (#299); a `guess` above the ceiling starts at the
    ceiling. Where nothing fires from the guess up to the ceiling, it halves
    the guess BELOW_STEPS times and, from the lowest value that fires, comes
    down to one that does not, then closes that bracket (deep review B3): a
    cell whose steps stop firing above some amplitude, or an EPSG pair whose
    spike shrinks again, can fire only below the guess. Only a search that
    finds nothing from its guess up makes these runs. The search assumes
    otherwise that more input keeps firing: where only a range between two
    values tried fires, it gives that range's edge, another range's, or inf. It
    keeps the same guarantee as smallest_firing; the value differs from
    smallest_firing's within the tolerance. Like smallest_firing, it tests zero
    once, after `guess`; that run is not used for prediction.

    Args:
        respond: respond(x) -> (spiked, peak).
        guess: The first value tried.
        ceiling: The largest value tried.
        rel_tol: The relative width of the final bracket.
        level: The peak at which a run spikes (the criterion).
        descent: The first step down when `guess` spikes, as a ratio.
            With 2.0 a response with nothing to predict from (an
            all-or-none spike) gets exactly smallest_firing's runs.
        below: Whether to look below a guess that fires nowhere up to
            the ceiling (lowest_crossing scans down itself).

    Returns:
        A value that spikes, with a non-spiking one within rel_tol of
        it, or inf if neither the ceiling nor the values below the guess
        that it tried spike.

    Raises:
        ValueError: See _limits; or if `descent` is not > 1.
        FiresWithoutInputError: If respond(0.0) spikes.
    """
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


def marked(e: BaseException, kind: type, mark: str = "from_solver") -> object:
    """The `mark` of an error made by msoaxon or its extension, or None.

    A signal handler's error can end any run, and may be of any class and
    say anything. The extension marks what it makes itself and nothing else
    (lib.rs, `noted`). The mark is looked for on the exact class `kind`
    only, and with dict's own get, so no code of a caller's can answer.
    """
    return dict.get(vars(e), mark) if type(e) is kind else None


def raised_by_solver(e: BaseException) -> bool:
    """Whether `e` is a SolverError that the extension made for a run."""
    from msoaxon import _fast  # noqa: PLC0415  (it imports this module)

    return marked(e, _fast._ext.SolverError) is True


def solver_failed(e: BaseException) -> bool:
    """Whether `e` is a failure of the solver itself on one run.

    That is the extension's SolverError, or the RuntimeError msoaxon made
    of one. Both have a mark (marked): a RuntimeError from anywhere else,
    such as a caller's own event source, is not one, whatever it says.
    """
    return marked(e, RuntimeError) is True or raised_by_solver(e)


@_checks.own
class Held(NamedTuple):
    """What a search in Rust was called with, as the floats Rust got.

    Attributes:
        rel_tol: Its tolerance.
        level: Its spike criterion [mV].
    """

    rel_tol: float
    level: float


class Own:
    """The runs of one search: tells its own solver failures from others.

    A search hands its Own down with each run of its own (the private
    `_own` of the models, which take nothing else there), and it reaches
    the place where the solver is called, _fast._solver. A failure of
    the solver in that call is claimed there for this search
    (`own.claim(e)`), and where the solver cannot be built for the run
    (_fast.Native._integrator_for, which makes the same error), and
    nowhere else: every argument of the call, each
    conversion and each cache key, is made before it, so no code of a
    caller's runs where a failure is claimed. A failure that came through
    the caller's code was never claimed: a source that runs a search of
    its own which fails, an event whose time constants run another model
    when they are read, a number whose conversion does. It stays what it
    was and is raised, as is one that another search has claimed (second
    to fourth review of #467).

    Attributes:
        native: What this search's search in Rust was called with (Held),
            or None if its runs were Python's. What follows a failure
            computes with these, as Rust did, and not with the caller's
            values again: a criterion given as np.float16 is a double in
            Rust, and steps computed in float16 are other steps.
        quiet: Whether this search has made its run with no input, which
            did not fire. One threshold can take more than one search
            (coincidence._threshold's retry, and what follows a failure):
            the later ones do not make that run again (#477).
    """

    def __init__(self) -> None:
        self.native: Held | None = None
        self.quiet = False

    def claim(self, e: BaseException) -> None:
        """Makes the solver's failure `e` this search's, if it is no one's."""
        if solver_failed(e) and getattr(e, "search", None) is None:
            e.search = self  # type: ignore[attr-defined]

    def failed(self, e: BaseException) -> bool:
        """Whether `e` is the solver's failure on a run of this search."""
        return solver_failed(e) and getattr(e, "search", None) is self

    def failed_at(self, e: BaseException, amplitude: float) -> None:
        """Notes on a failure of this search the amplitude of its run.

        For a run in Python; a search in Rust notes its own (lib.rs).
        """
        if self.failed(e):
            e.amplitude = amplitude  # type: ignore[attr-defined]

    def level(self, level: float) -> float:
        """The criterion to compute with after a failure: Rust's, or `level`."""
        return level if self.native is None else self.native.level

    def rel_tol(self, rel_tol: float) -> float:
        """As level(), for the tolerance."""
        return rel_tol if self.native is None else self.native.rel_tol


def own_or_none(function: str, own: object) -> Own | None:
    """A model's private `_own`: an Own or None, and nothing of a caller's.

    Raises:
        TypeError: For anything else, as for a keyword the function does
            not have.
    """
    if own is None or type(own) is Own:
        return own
    raise TypeError(f"{function}() got an unexpected keyword argument '_own'")


class Probes:
    """A search's runs in Python, with the outcome of each amplitude kept.

    With a finite ceiling only its note of the amplitude where the solver
    failed is used (Own.failed_at). The rest is for a search with no ceiling,
    which ends there (#429, _dispatch.unbounded). What follows the failure
    goes over amplitudes the search has tried already, and a run may hold a
    source of the caller's, which need not give the same events twice (one
    that draws its peaks at random does not). So no amplitude is run twice:
    with `reuse` set, one tried before gives what it gave then (ran without a
    spike, spiked, or the solver failed), and the source is called only for an
    amplitude that is new (third review of #467).

    Attributes:
        respond: One run: amplitude -> (spiked, peak).
        own: The search's runs (Own); only its own solver failure is kept
            as an outcome, any other error is raised and not kept.
        seen: Amplitude -> (spiked, peak), or the solver's error.
        reuse: Whether an amplitude in `seen` is answered from it. Not
            during the search itself, which runs what it asks for, as it
            always did. The run with no input is made once in any case
            (Own.quiet).
    """

    def __init__(self, respond: Response, own: Own) -> None:
        self.respond, self.own = respond, own
        self.seen: dict[float, tuple[bool, float] | RuntimeError] = {}
        self.reuse = False

    def __call__(self, x: float) -> tuple[bool, float]:
        x = float(x)
        if x == 0 and self.own.quiet:
            return False, -math.inf  # no search reads the peak of this run
        if self.reuse and x in self.seen:
            kept = self.seen[x]
            if isinstance(kept, RuntimeError):
                raise kept
            return kept
        try:
            spiked, peak = self.respond(x)
        except RuntimeError as e:
            if self.own.failed(e):
                self.own.failed_at(e, x)
                self.seen[x] = e
            raise
        self.seen[x] = (spiked, peak)
        if x == 0 and not spiked:
            self.own.quiet = True
        return spiked, peak


class _SpikedError(Exception):
    """A probe of last_run spiked: the search is not one that finds nothing."""


def last_run(
    respond: Response, guess: float, level: float, own: Own
) -> tuple[float, float, float] | None:
    """Where smallest_crossing's way up from `guess` meets a failed run.

    For a search with no ceiling on a cell that cannot fire (#429): nothing
    spikes, each step goes up, and far outside any real input the solver
    fails. This makes those steps again, one run each, and stops at the
    failure. Over a Probes with `reuse` set, an amplitude the search ran
    in Python is not run again: its outcome then is the one used.

    Args:
        respond: As for smallest_crossing; where the solver fails on
            its run it raises a RuntimeError that `own` knows.
        guess: As for smallest_crossing.
        level: As for smallest_crossing.
        own: The search's runs (Own).

    Returns:
        (the first amplitude that ran: the guess, cut to LEAST..MOST as
        the search cuts it; the last that ran; the next, at which the
        solver failed), or None if a run spikes or no run fails up to
        MOST.

    Raises:
        RuntimeError: The solver's, if the first run, at the guess, is the
            one that fails: no amplitude ran, so there is nothing to say
            about the cell. Any other error of a run, unchanged.
    """
    ran: list[float] = []
    tried: list[float] = []

    def record(x: float) -> tuple[bool, float]:
        tried.append(x)
        spiked, peak = respond(x)
        if spiked:
            raise _SpikedError
        ran.append(x)
        return spiked, peak

    try:
        smallest_crossing(record, guess, math.inf, 1.0, level, below=False)
    except _SpikedError:
        return None
    except RuntimeError as e:
        if not own.failed(e) or not ran or tried[-1] == 0:
            raise  # (at zero: that is no end of the way up)
        return ran[0], max(ran), tried[-1]
    return None


def skipping(
    respond: Response,
    level: float,
    failed: list[float],
    own: Own,
    ran: list[float],
) -> Response:
    """`respond` for a search that goes on past runs the solver fails on.

    For the runs after the way up (those below the guess, mostly) of a
    search with no ceiling that found no spike on its way up (#429). The
    solver does not fail from one amplitude up only: far outside any real
    input a run can fail between two that run. Such a run is put in
    `failed` and counts as silent, with a peak just under `level`, so that
    no scan passes over its neighbours as over a quiet stretch.

    A run that is silent is put in `ran`. Only a failure of the search's
    `own` run is skipped. A threshold that such a search returns with
    anything in `failed` is one it could not vouch for: the caller must
    not return it (_dispatch.unbounded raises the solver's error).
    """
    unknown = math.nextafter(level, 0.0)

    def run(x: float) -> tuple[bool, float]:
        try:
            fired, peak = respond(x)
        except RuntimeError as e:
            if not own.failed(e):
                raise
            failed.append(float(x))
            return False, unknown
        if not fired:
            ran.append(float(x))
        return fired, peak

    return run


def _below(
    respond: Response, guess: float, rel_tol: float, level: float
) -> float:
    """smallest_crossing below a guess that fires nowhere up to the ceiling.

    Halves from the guess BELOW_STEPS times, but not below LEAST (inf where
    none spikes), and closes the bracket under the lowest value that spikes:
    another range may fire above it. Where the last value still spikes, it
    halves on until one does not.
    """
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


# --- arguments that would make a search run for ever -------------------------


def check_positive(name: str, value: float) -> None:
    """Rejects an argument that is not > 0 and finite, before any simulation.

    A zero or negative guess never grows past the ceiling, a zero or
    negative tolerance is never reached, and a zero or negative zoom is
    never undercut by the halving step. Each of those loops for ever (or
    for ~1000 runs), so they are refused up front. Written as `not
    value > 0` so that nan is refused too. From inf a search returns inf
    or stops at a bracket it never narrowed (#281).

    Args:
        name: The argument's name, for the message.
        value: Its value.

    Raises:
        ValueError: If value is not a number, is not > 0, or is infinite.
    """
    _checks.check_number(**{name: value})
    if not value > 0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if value == math.inf:
        raise ValueError(f"{name} must be finite, got {value!r}")


def start(guess: float, ceiling: float) -> float:
    """The first value a search tries: the guess, or the ceiling below it.

    As _limits does, for the callers that set a run up at the first value
    before the search. A ceiling below LEAST leaves the guess above it, so
    that the search gives inf with no run.
    """
    if math.isfinite(ceiling) and LEAST <= ceiling < guess:
        return float(ceiling)
    return guess


def _limits(
    guess: float, ceiling: float, rel_tol: float
) -> tuple[float, float, float]:
    """A search's guess, ceiling and rel_tol, checked, as floats, in range.

    In floats, as an array or a narrow NumPy scalar computes otherwise. A
    guess or ceiling outside LEAST to MOST is cut to it, not refused: a guess
    under the range still finds the threshold. A guess above the ceiling
    starts at the ceiling (deep review B4); only a ceiling below LEAST, which
    no search can reach, still gives inf with no run. An infinite ceiling is
    cut too.

    Raises:
        ValueError: If guess or rel_tol is not > 0 and finite, or ceiling is
            nan or -inf.
    """
    _checks.check_number(guess=guess, ceiling=ceiling, rel_tol=rel_tol)
    guess, ceiling, rel_tol = float(guess), float(ceiling), float(rel_tol)
    check_positive("guess", guess)
    check_positive("rel_tol", rel_tol)
    _checks.check_finite_or_inf(ceiling=ceiling)
    guess, ceiling = min(max(guess, LEAST), MOST), min(ceiling, MOST)
    if ceiling >= LEAST:  # a guess above the ceiling starts at it
        guess = min(guess, ceiling)
    return guess, ceiling, rel_tol


# --- a cell that fires with no input ------------------------------------------

REST_HINT = (
    "A multi-compartment cell whose membrane keeps rebalance_rest=False (the "
    "default) settles ~0.9 mV away from v0 and, with KLT reduced, can fire on "
    "its own: add rebalance_rest=True to its membrane, as in "
    "Multi(membrane={..., \"rebalance_rest\": True})."
)


class FiresWithoutInputError(ValueError):
    """The cell fires with no input, so no smallest firing input exists.

    The searches raise it (thresholds, rheobase, curves, windows, resonance)
    when the cell passes the spike criterion before its input starts, or
    with an input of zero: v0 is then not a resting potential of the cell,
    or the cell is spontaneously active. It is a ValueError, and
    msoaxon.FiresWithoutInputError, so that a scan over many cells can
    catch this case alone.

    What counts before the input, in the stretch from t = 0 to the first
    onset:

    - At the cell's node, in both models: axon - soma reaches the
      criterion (#280).
    - In a Multi, at any compartment (#430): at one moment the compartment
      stands more than the criterion above its own starting voltage, and
      its voltage less the soma's has grown by more than the criterion
      since the start. Both are needed. A Multi that rests with its far
      axon above its soma (one rebalanced at -80 mV: 11.8 mV, and nothing
      moves) is not refused by this, nor one whose soma only falls. (The
      check at the node is the older one and has no such allowance: the
      same cell with node=45 is refused by it.)

    Both are criteria on voltages: "fires" in the message means that a
    voltage crossed the criterion before the input, and the message gives
    the numbers. The check at any compartment can so (i) refuse a cell in
    which a compartment drifts up by more than the criterion with no
    spike, and (ii) miss a spike where the soma rises with the axon, so
    that the axon's voltage less the soma's grows by less than the
    criterion.

    Its scope: only the stretch before the input is read. In a Multi's
    search over events that is the stretch up to the first event with a
    conductance, as the events are given (events of zero conductance do
    not shorten it, wherever they are listed; a list with no conductance
    at all is read to the end of the run). Each probe at an amplitude
    that is not zero is checked up to its own first event with a
    conductance (#280); the probe at zero, which has none of its own,
    up to that of the guess, where its run is cut as if the guess's
    event were listed there: from there on it is watched at the cell's
    node by the run's own spike event, also before the first event it
    still lists. Every search makes that probe, whatever its guess (#477).
    So for events at fixed times it is one stretch for every
    amplitude the search tries, and a source, a list and a PairSource of
    the same events are treated alike; a source that moves its onsets
    with the amplitude has no one stretch.
    The stretch is read whenever there is one, and it may end before the
    crossing: the default cell started at -60 mV has passed the
    criterion by 0.27 ms (11.3 mV, refused), not yet by 0.25 ms (that
    input is searched). A cell started higher
    crosses sooner (from -55 mV an input at 0.15 ms is refused, from
    -50 mV one at 0.1 ms). Single runs and trials (step_fires,
    spiking_trials, spike_probability) are not searches and do not check.
    """


def check_quiet_prefix(
    peak: float,
    criterion: float,
    onset: float,
    start_up: tuple[int, float, float, float] | None = None,
    no_input: bool = False,
) -> None:
    """Raises FiresWithoutInputError if the cell crosses the criterion early.

    No run's spike test looks there (the stretch is solved once, with no
    input, and shared by every probe), so a search would answer for the
    cell as that spike left it (#280). A spike there need not reach the
    cell's node: a 45-compartment cell started away from its rest fires in
    the far axon only. So every compartment is looked at (#430), by the
    rule of _solve.start_up_spike.

    Args:
        peak: The largest axon - soma before the first onset [mV], at
            the cell's node.
        criterion: The spike criterion [mV].
        onset: The first onset [ms].
        start_up: _solve.start_up_spike's StartUp, if a compartment
            crossed the criterion before the input by its rule:
            (compartment, t, rise,
            over_soma). None: none did, or only the node is known.
        no_input: Whether the run has no input at all (no event has a
            conductance): `onset` is then the end of the run.
    """
    # the comparison uses the numbers as given: as a float, a criterion
    # just above the peak can equal it. Only a message needs floats (#449)
    fires = peak >= criterion
    if not fires and start_up is None:
        return
    at = _shown(onset, "g")
    top, level = _shown(peak, ".4g"), _shown(criterion, ".4g")
    before = f"before the input starts, at t = {at} ms,"
    if no_input:
        before = (
            "no event of the input has a conductance, and in the run "
            f"without input, by t = {at} ms,"
        )
    if fires:
        raise FiresWithoutInputError(
            f"the cell fires with no input: {before} "
            f"axon - soma has already reached {top} "
            f"mV (the criterion is {level} mV), so there is no "
            "smallest input that fires. v0 is not a resting potential of "
            "this cell, or the cell is spontaneously active. " + REST_HINT
        )
    if start_up is not None:
        where, when, rise, over_soma = start_up
        raise FiresWithoutInputError(
            f"the cell fires with no input: {before} "
            f"compartment {where} has already crossed the criterion. At "
            f"t = {when:.3g} ms it stood {rise:.4g} mV above its own "
            f"starting voltage, and its voltage less the soma's had grown "
            f"by {over_soma:.4g} mV since the start (the criterion is "
            f"{level} mV, and both are above it; at the cell's "
            f"node, where a spike is looked for, axon - soma reached only "
            f"{top} mV), so there is no smallest input that fires. v0 "
            "is not a resting potential of this cell, or the cell is "
            "spontaneously active. " + REST_HINT
        )


def _shown(number: SupportsFloat, spec: str) -> str:
    """A number of a message, as a float in the format `spec`.

    A Fraction takes no format such as ".4g" before Python 3.12 (#449).
    A number too large for a float is written as it is.
    """
    try:
        return format(float(number), spec)
    except OverflowError:
        return str(number)


def _check_quiet(spiked_at_zero: bool) -> None:
    """Raises FiresWithoutInputError if the run at zero input spiked.

    A cell that still fires as the searches step down past LEAST counts too.
    """
    if spiked_at_zero:
        raise FiresWithoutInputError(
            "the cell fires with no input (x = 0, or under 1e-300), so there "
            "is no smallest input that fires. " + REST_HINT
        )


def lowest_crossing(
    respond: Callable[[float], tuple[bool, float]],
    guess: float,
    ceiling: float,
    rel_tol: float,
    level: float,
) -> float:
    """The lower edge of the lowest wide firing range, for trains (#305).

    A train's response need not have one threshold: near resonance the cell
    fires in several ranges of the amplitude, with gaps between them, and
    smallest_crossing returns the edge of any one. The ranges get narrower
    without end (one measured is 0.0005% wide), and which of the narrow ones
    fire differs between solvers. So this returns the lowest range that is
    at least MIN_WIDTH (0.1%) wide. **Narrower ranges can exist below the
    value returned; they are left out on purpose.**

    Wide means: with x the value returned, at most the smaller of rel_tol
    and EDGE_TOL (relative) above the range's lower edge, x and the
    WIDTH_PROBES points x * (1 + j / WIDTH_PROBES * MIN_WIDTH), j = 1, 2,
    ..., all spike. A gap narrower than MIN_WIDTH / WIDTH_PROBES (0.02%)
    can go unseen. As x can lie above the true edge, a range up to
    (1 + MIN_WIDTH) / (1 - EDGE_TOL) - 1 = 0.110011% wide can tip either
    way (less with a finer rel_tol); one under 0.10% never counts. Where a
    range crosses that width as the cell or the train's
    frequency changes, the value steps.

    The search: smallest_crossing to MIN_WIDTH, then a scan down from the
    silent end of its bracket (_scan), then the ranges seen are tested from
    the lowest up. If all are narrow, the one smallest_crossing found
    included, it goes on upwards from the gap that ruled out the last one,
    to the next value known to spike, else to the ceiling. If nothing is
    found up to the ceiling, it scans down from there once. The scan's
    points depend on neither guess nor rel_tol. A rel_tol below EDGE_TOL
    narrows the edge further and so moves the points that test the width:
    a range 0.10% to 0.111% wide can then count, or a gap just above the edge
    show.

    Where nothing spikes at all, that last scan is the extra cost: one run
    if the peak at the ceiling is low (under SCAN_END of `level`) and
    rising, and up to SCAN_STEPS + SCAN_COARSE runs (72) if it is higher or
    does not rise, as in a passive cell: 77 runs there from a train's default
    guess and ceiling, instead of 5 to 7 (5 s for 45 compartments).
    No amplitude is run twice.

    Within SCAN_NEAR steps (0.32%) below the lowest value that spiked, the
    scan passes over nothing. It can still miss a wide range further down:
    inside a step it passed over there (_scan), or below where it ended
    (SCAN_STEPS * SCAN_STEP in log x, 5.29%, below the lowest value that had
    spiked by then, or earlier where the peak is low): also one that
    smallest_crossing stepped over on the way up, where that is further
    below what it found, or below the ceiling.

    Args:
        respond: As for smallest_crossing.
        guess: As for smallest_crossing.
        ceiling: As for smallest_crossing. The points that test a range's
            width may lie up to MIN_WIDTH above it.
        rel_tol: The relative width of the final bracket; a value above
            EDGE_TOL acts as EDGE_TOL.
        level: As for smallest_crossing.

    Returns:
        A value that spikes, at the lower edge of a wide range, with a
        non-spiking one within rel_tol of it; inf if there is no wide range
        up to the ceiling, also if there are narrow ones.

    Raises:
        As smallest_crossing.
    """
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
    """lowest_crossing's scan down from `top`, which is silent.

    In steps of SCAN_COARSE points of its grid. Where the two ends of a step
    are silent and the peak rises from the lower to the upper, to less than
    SCAN_QUIET of `level`, the step is passed over; otherwise it is halved,
    down to neighbouring points. No step is passed over that begins less than
    SCAN_NEAR points below the lowest that spiked, or below `top` if none did
    and `edge` says that the value found just above it did (#557: the peak
    there says little about what fires beside it). The scan ends at least
    SCAN_STEPS points below the lowest that spiked, or below `top` if none did,
    at `floor`, or where a passed step ends with a peak below SCAN_END of
    `level`.
    """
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
