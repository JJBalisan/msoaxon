"""SearchLimitWarning: a search with ceiling=inf on a cell that cannot fire.

Nothing spikes, so the search steps its amplitude up until the solver fails,
far outside any real input. That was a RuntimeError (#429). The search now
then looks below its guess, as one with a finite ceiling does, and gives inf
with a warning that gives the largest amplitude that ran and the one that
failed. A search that finds a spike is unchanged.

Out there the solver does not fail from one amplitude up only: a run can fail
between two that run. So the warning prints each amplitude as the float it is,
a failed run below the guess counts as not run, and only a failure marked
where the solver is called is taken for the solver's (first review of #467).
And only one on a run of the search itself: a source of the caller's that
runs a search of its own, whose solver fails, raises what it raised (second
review). And no amplitude is run twice: a source that draws its events at
random gives others the second time, so what follows the failure takes each
amplitude the search tried as the search found it (third review).
And what follows the failure of a search in Rust computes with the values
Rust was given and runs from the inputs the search was built from; a
failure is claimed where the solver is called, and nowhere else (fourth).
"""

import math
import random
import re
import warnings

import numpy as np
import pytest
import python_searches

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _bisect,
    _common,
    _dispatch,
    _fast,
    _parallel,
    coincidence,
    models,
    resonance,
    synaptic,
)

SILENT = Two(model_type="active-H", node=9)  # the cell of #429
SILENT_MULTI = Multi(model_type="active-H")
FAILED = "integration failed on [5.0, 20.0]: diffsol: too much"
NUMBER = r"(\d[\d.]*(?:e[+-]?\d+)?)"


def caught(fn, action="always"):
    """Returns fn()'s value and the SearchLimitWarnings it issues.

    By the class's name, so that a test on a version without the class
    fails by what the call does, not by the missing name.
    """
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter(action)
        value = fn()
    return value, [
        w for w in record if type(w.message).__name__ == "SearchLimitWarning"
    ]


def own_source(delay, amp):
    return synaptic.PairSource()(delay, amp)


def amplitudes(text):
    """(guess, largest that ran, failed) as the text prints them."""
    guess, last, failed = re.search(
        rf"On the way up from the guess, {NUMBER} .*?, no amplitude spiked, "
        rf"and the largest that ran there was {NUMBER} .*?: at the next, "
        rf"{NUMBER} .*?, the solver failed, which ended the way up\.",
        text,
    ).groups()
    return guess, last, failed


def one_run(cell, amp):
    """One run of the pair at delay 0: (spiked, peak)."""
    model, v0, node, kw = models._resolve(cell)
    site = ("EPSGpair", 1, None)
    return coincidence._respond(
        model, amp, 0.0, node, v0, synaptic.EPSG_TAU, site, kw
    )


# the runs of the made-up searches below (a version without Own: no test
# fails for that at import)
OWN = getattr(_bisect, "Own", object)()


def failure(text=FAILED, own=OWN):
    """A failure of the solver on a run of the search `own`.

    Marked and claimed as _fast._solver does it; own None: the solver's,
    on no search's run.
    """
    e = RuntimeError(text)
    e.from_solver = True
    if own is not None:
        own.claim(e)
        assert e.search is own
    return e


# Where the solver fails out there hangs on the platform's arithmetic (CI:
# the pair on SILENT fails at 2.5e13 nS on Windows and Linux and runs there
# on macOS, and the way up from 50 nS ends at 3.5e15 nS on those and on
# macOS on arm, at 8.6e11 nS on macOS on Intel). So no test names an
# amplitude where the real solver "must" fail, but for 1e20 and 1e300 (the
# first test below): a test takes the amplitudes of the platform it runs on
# from the warning (way_up_ends), or makes the solver fail where it wants
# (solver_fails_at).
_ENDS = []


def way_up_ends():
    """(guess, last, failed) of the issue's call, on this platform."""
    if not _ENDS:
        _, (w,) = caught(
            lambda: coincidence.coincident_threshold(
                SILENT, 0.0, ceiling=math.inf
            )
        )
        _ENDS.extend(float(x) for x in amplitudes(str(w.message)))
    return tuple(_ENDS)


def rusts_failure():
    """The solver's failure as lib.rs makes it, on no search's run yet."""
    e = _fast._ext.SolverError(FAILED)
    e.from_solver = True
    return e


def solver_fails_at(monkeypatch, amps):
    """Makes the solver fail on every run at one of these amplitudes.

    The run is a real one down to the call into Rust that solves it with
    its input (decide_segments: the stretch before the input, quiet_prefix,
    has no amplitude and does not fail by it), which raises what Rust
    raises for a failed run; _fast._solver, the real one, then marks it and
    claims it for the search. A search made in Rust is left alone: its
    runs do not come by here (the runs after its failure do).
    """
    now = []
    response, solver = _dispatch.response, _fast._solver

    def run(*a, **kw):
        now.append(a[4])
        try:
            return response(*a, **kw)
        finally:
            now.pop()

    def wrapped(call, *a, **kw):
        with_input = getattr(call, "__name__", "") == "decide_segments"

        def rust(*b, **more):
            if with_input and now and now[-1] in amps:
                raise rusts_failure()
            return call(*b, **more)

        return solver(rust, *a, **kw)

    monkeypatch.setattr(_dispatch, "response", run)
    monkeypatch.setattr(_fast, "_solver", wrapped)


def test_the_amplitudes_this_file_takes_to_fail_do_fail_here():
    """The file's one assumption about the real solver, in one place.

    Other tests use 1e20 nS, and a ceiling of 1e300, as "the solver fails
    there". It did on every platform tried. Where it does not, this test
    says so, and those are the tests to look at.
    """
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        one_run(SILENT, 1e20)
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        coincidence.coincident_threshold(SILENT, 0.0, ceiling=1e300)


# --- the call of the issue ---------------------------------------------------


def test_the_call_of_the_issue_gives_inf_and_warns_at_its_caller():
    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(SILENT, 0.0, ceiling=math.inf)
    )
    assert found == math.inf
    assert w.filename == __file__
    text = str(w.message)
    guess, last, failed = (float(x) for x in amplitudes(text))
    assert guess == 50.0
    # where the way up ends is the platform's: only how its ends lie
    assert guess < last < failed <= 2 * last
    assert (guess, last, failed) == way_up_ends()  # the same again
    assert text.startswith("the search with ceiling=inf found no spike. ")
    assert 'inf here means "no spike at the amplitudes that ran", not' in text
    assert 'warnings.simplefilter("ignore", msoaxon.SearchLimitWarning)' in text


# review 2: six digits made the text false: 1.75922e+15, printed as the last
# amplitude that ran, fails as a ceiling, and the printed failed one ran
@pytest.mark.parametrize("cell", [SILENT, SILENT_MULTI], ids=["Two", "Multi"])
def test_the_printed_amplitudes_do_what_the_text_says(cell):
    def search(**kw):
        return coincidence.coincident_threshold(cell, 0.0, **kw)

    _, (w,) = caught(lambda: search(ceiling=math.inf))
    text = str(w.message)
    shown = amplitudes(text)
    guess, last, failed = (float(x) for x in shown)
    assert shown == (repr(guess), repr(last), repr(failed))  # round trip
    # "the largest that ran": it runs, and does not spike
    assert one_run(cell, last)[0] is False
    # "at the next the solver failed": so it does, also as a ceiling
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        one_run(cell, failed)
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        search(ceiling=failed)
    # "a finite ceiling within the range that ran": its two ends and a
    # value between give inf, with no warning
    assert f"from {guess!r} to {last!r} nS" in text
    for ceiling in (guess, 1e6, last):
        assert guess <= ceiling <= last
        assert caught(lambda c=ceiling: search(ceiling=c)) == (math.inf, [])


def test_six_digits_would_not_do():
    """The rounded value is another amplitude, where the solver may fail.

    On a made-up response (second review: what the real solver does at
    the rounded value hangs on its arithmetic).
    """

    def way_up(respond):
        _, (w,) = caught(
            lambda: _dispatch.unbounded(
                *searching(respond), 50.0, math.inf, 10.0, "nS"
            )
        )
        return amplitudes(str(w.message))[1]

    last = float(way_up(silent_until(1e15)))
    rounded = float(f"{last:.6g}")
    assert rounded != last

    def respond(x):  # runs up to `last`, but not at its six digits
        if x > last or x == rounded:
            raise failure()
        return False, 1.0

    shown = way_up(respond)
    assert float(shown) == last  # the printed one is the one that ran
    assert respond(float(shown)) == (False, 1.0)
    with pytest.raises(RuntimeError):
        respond(float(f"{float(shown):.6g}"))


# review 1: the solver fails at 2.5e13 nS and runs at 5e13 and 1.25e13 (on
# Windows and Linux; not on macOS), so the part below the guess failed too,
# with no warning. Here the solver is made to fail at half the guess
@pytest.mark.parametrize("engine", ["rust", "python"])
def test_a_failed_run_below_the_guess_counts_as_not_run(engine, monkeypatch):
    if engine == "python":
        monkeypatch.setattr(_dispatch, "search", lambda *a, **kw: None)
    start = 1600.0
    solver_fails_at(monkeypatch, {start / 2})
    assert one_run(SILENT, start)[0] is False
    with pytest.raises(RuntimeError, match=r"integration failed on \[") as e:
        one_run(SILENT, start / 2)
    assert _bisect.solver_failed(e.value)
    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(
            SILENT, 0.0, guess=start, ceiling=math.inf
        )
    )
    assert found == math.inf
    text = str(w.message)
    guess, last, failed = (float(x) for x in amplitudes(text))
    assert guess == start < last < failed <= 2 * last
    below = re.search(
        r" The solver failed too at other amplitudes the search tried: "
        r"(.*?) nS\. These count as not run\.",
        text,
    ).group(1)
    first = [float(x) for x in re.findall(NUMBER, below.split(" and ")[0])]
    assert first[0] == start / 2
    assert all(x < guess for x in first)
    for x in first:  # each printed one fails as a run of its own
        with pytest.raises(RuntimeError, match=r"integration failed on \["):
            one_run(SILENT, x)
    # the advice is not a ceiling from this guess: that search raises
    assert "within the range that ran" not in text
    assert "where it meets an amplitude that fails, as those did" in text
    if engine == "python":  # its runs come by the solver made to fail
        with pytest.raises(RuntimeError, match=r"integration failed on \["):
            coincidence.coincident_threshold(
                SILENT, 0.0, guess=start, ceiling=last
            )


def test_a_search_in_rust_raises_at_a_failed_run_below_the_guess(monkeypatch):
    """The finite search as Rust makes it, over runs that can be made to fail.

    A search in Rust over the model's own runs cannot be given a failure,
    and the real one below a guess is not on every platform (the test
    above). msoaxon_core.smallest_crossing is that search over a
    response of Python's: at its ceiling nothing spikes, it tries half
    the guess, and the solver's failure there comes out as it is.
    """
    core = pytest.importorskip("msoaxon_core")
    solver_fails_at(monkeypatch, {800.0})
    seen = []

    def respond(x):
        seen.append(x)
        return one_run(SILENT, x)

    with pytest.raises(RuntimeError, match=r"integration failed on \[") as e:
        core.smallest_crossing(respond, 1600.0, 1600.0, 1e-4, 10.0)
    assert seen == [1600.0, 0.0, 800.0]
    assert _bisect.solver_failed(e.value)


@pytest.mark.parametrize("guess", ["failed", 1e20, "made"])
def test_a_first_run_that_fails_raises_the_solvers_error(guess, monkeypatch):
    """No amplitude ran: there is nothing to report.

    At the amplitude where the way up of the issue's call failed on this
    platform, at 1e20 nS, and where the solver is made to fail.
    """
    if guess == "failed":
        guess = way_up_ends()[2]
    elif guess == "made":
        guess = 75.0
        monkeypatch.setattr(_dispatch, "search", lambda *a, **kw: None)
        solver_fails_at(monkeypatch, {guess})
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        one_run(SILENT, guess)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match=r"integration failed on \["):
            coincidence.coincident_threshold(
                SILENT, 0.0, guess=guess, ceiling=math.inf
            )


# review 3: an error of the caller's own source was taken for the solver's
@pytest.mark.parametrize(
    "text",
    [
        "integration failed in user event generator",
        FAILED,  # even one that reads as the solver's
    ],
)
def test_an_error_of_the_callers_source_is_raised_as_it_is(text):
    asked = []

    def source(delay, amp):
        asked.append(amp)
        if amp >= 100:
            raise RuntimeError(text)
        return synaptic.PairSource()(delay, amp)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError) as e:
            coincidence.coincident_threshold(
                SILENT, 0.0, events=source, ceiling=math.inf
            )
    assert str(e.value) == text
    assert not getattr(e.value, "from_solver", False)
    # no second way up, none below the guess
    assert asked == [50.0, 0.0, 100.0]


# second review 1: the mark alone took a failure that came through the
# caller's source, from a search of the source's own, for the outer search's
def nested_source(delay, amp):
    """At 100 it runs a search whose solver fails at its first run."""
    if amp >= 100.0:
        coincidence.coincident_threshold(SILENT, 0.0, guess=1e20, ceiling=1e20)
    return synaptic.PairSource()(delay, amp)


def test_a_solver_failure_inside_the_callers_source_is_raised():
    with pytest.raises(
        RuntimeError, match=r"integration failed on \["
    ) as inner:
        nested_source(0.0, 100.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError) as e:
            coincidence.coincident_threshold(
                SILENT, 0.0, events=nested_source, ceiling=math.inf
            )
    assert str(e.value) == str(inner.value)


@pytest.mark.parametrize("workers", [1, 2])
def test_a_solver_failure_inside_the_callers_source_in_a_batch(workers):
    rows, record = caught(
        lambda: msoaxon.batch(
            coincidence.coincident_threshold,
            [SILENT, SILENT],
            workers=workers,
            events=nested_source,
            ceiling=math.inf,
        )
    )
    assert not record
    for row in rows:
        assert "value" not in row or row["value"] is None
        assert "integration failed on [" in str(row["error"])


def test_only_a_failure_on_the_searchs_own_run_is_its_own():
    mine, other = _bisect.Own(), _bisect.Own()
    for claimed in (
        failure(own=other),
        failure(own=None),
        RuntimeError(FAILED),
    ):
        mine.claim(claimed)
        # only the solver's, and only if no search had claimed it
        marked = getattr(claimed, "from_solver", False)
        was_free = getattr(claimed, "search", None) in (None, mine)
        assert mine.failed(claimed) == (marked and was_free)
    theirs = failure(own=other)
    mine.claim(theirs)
    assert other.failed(theirs)
    assert not mine.failed(theirs)

    def respond(x):  # the failure of another search, from 100 up
        if x >= 100.0:
            raise failure(own=other)
        return False, 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match="integration failed"):
            _dispatch.unbounded(
                *searching(respond, mine), 50.0, math.inf, 10.0, "nS"
            )


# second review 2: a Relative search also tries the reference's amplitude,
# above the guess: what failed there is not "below the guess", and what ran
# there is the largest that ran
@pytest.mark.parametrize(
    ("fails_to", "failed_above", "ran_above"),
    [(math.inf, True, False), (30.0, True, True)],
)
def test_a_relative_search_tries_above_the_guess_too(
    fails_to, failed_above, ran_above
):
    asked = []

    def source(delay, amp):  # the solver fails for amp in 10..fails_to
        asked.append(amp)
        g = 1e20 if 10.0 <= amp <= fails_to else 1.0
        return synaptic.PairSource()(delay, g)

    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(
            Two(),
            0.0,
            criterion=coincidence.Relative(0.5),
            guess=5.0,
            events=source,
            ceiling=math.inf,
        )
    )
    assert found == math.inf
    text = str(w.message)
    guess, last, failed = (float(x) for x in amplitudes(text))
    assert (guess, last, failed) == (5.0, 5.0, 10.0)
    assert "Below the guess" not in text
    listed = re.search(
        r" The solver failed too at other amplitudes the search tried: "
        r"(.*?) \(the amp given to the event source\)\. These count as not "
        r"run\.",
        text,
    ).group(1)
    first = [float(x) for x in re.findall(NUMBER, listed.split(" and ")[0])]
    assert all(10.0 <= x <= fails_to and x in asked for x in first)
    assert any(x > guess for x in first) == failed_above
    largest = re.search(
        rf" The largest amplitude that ran at all was {NUMBER} \(the amp "
        r"given to the event source\), tried after the way up; it did not "
        r"spike\.",
        text,
    )
    top = max(x for x in asked if not 10.0 <= x <= fails_to)
    assert (top > failed) == ran_above
    assert largest is not None  # above `last` either way
    assert float(largest.group(1)) == top


# second review 4: the search cuts its guess to LEAST, and starts there
def test_the_guess_in_the_text_is_the_one_the_search_started_from():
    asked = []

    def source(delay, amp):
        asked.append(amp)
        return synaptic.PairSource()(delay, amp * 1e300 * 1e12)

    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(
            SILENT, 0.0, guess=1e-310, events=source, ceiling=math.inf
        )
    )
    assert found == math.inf
    assert asked[1] == 0  # the run with no input (#477), not a guess
    assert min(asked[:1] + asked[2:]) >= _bisect.LEAST == 1e-300
    text = str(w.message)
    assert amplitudes(text)[0] == "1e-300"
    assert "from 1e-300 to " in text
    assert "1e-310" not in text


# third review 1: what follows the failure called the source again for the
# amplitudes the search had tried, and a source that draws at random then
# gave other events: the text named amplitudes the search never ran so
def drawing(cell, draw):
    """An event source that makes its pair's peak of each amp with draw.

    Returns (source, asked): asked is every (amp, peak) the source was
    called for, in order; draw gets the amp and how often it was asked
    for before.
    """
    asked = []

    def source(delay, amp):
        asked.append((amp, draw(amp, [a for a, _ in asked].count(amp))))
        return synaptic.PairSource()(delay, asked[-1][1])

    return source, asked


@pytest.mark.parametrize("seed", range(6))
def test_the_text_gives_what_the_search_itself_ran(seed):
    rng = random.Random(seed)  # noqa: S311
    source, asked = drawing(
        SILENT, lambda amp, again: amp * rng.uniform(0.9, 1.1)
    )
    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(
            SILENT, 0.0, events=source, ceiling=math.inf
        )
    )
    assert found == math.inf
    amps = [amp for amp, _ in asked]
    assert len(amps) == len(set(amps))  # the source: once for an amplitude
    peak = dict(asked)
    assert amps.pop(1) == 0  # the run with no input (#477)
    # the way up is the search's own: it ends at the largest amplitude
    # asked, and the text gives that one and the one before
    up = amps[: amps.index(max(amps)) + 1]
    assert up == sorted(up)
    guess, last, failed = (float(x) for x in amplitudes(str(w.message)))
    assert (guess, last, failed) == (up[0], up[-2], up[-1])
    # and with the peaks drawn then, they did what the text says
    assert one_run(SILENT, peak[last])[0] is False
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        one_run(SILENT, peak[failed])
    assert all(amp < guess for amp in amps[len(up) :])


def test_a_first_run_that_failed_is_not_run_again():
    """The run at the guess failed: the error, whatever a second run gives."""
    source, asked = drawing(
        SILENT, lambda amp, again: 1e20 if (amp, again) == (50.0, 0) else amp
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match=r"integration failed on \["):
            coincidence.coincident_threshold(
                SILENT, 0.0, events=source, ceiling=math.inf
            )
    assert asked == [(50.0, 1e20)]


def test_a_first_run_that_spiked_is_not_run_again():
    """It spiked, and the next run failed: no inf for a cell that fires."""
    cell = Two()
    assert one_run(cell, 100.0)[0] is True
    source, asked = drawing(
        cell, lambda amp, again: 100.0 if (amp, again) == (50.0, 0) else 1e20
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match=r"integration failed on \["):
            coincidence.coincident_threshold(
                cell, 0.0, events=source, ceiling=math.inf
            )
    assert asked[0] == (50.0, 100.0)
    assert [amp for amp, _ in asked].count(50.0) == 1
    assert len(asked) == 2  # the run that spiked, the one that failed


def test_probes_keep_each_outcome_and_answer_from_it_on_reuse():
    calls = []

    def respond(x):
        calls.append(x)
        if x == 80.0:
            raise RuntimeError("the pool is gone")
        if x >= 100.0:
            raise failure()
        return x >= 60.0, x / 10

    probes = _bisect.Probes(respond, OWN)
    assert probes(50.0) == probes(50.0) == (False, 5.0)  # a search: each run
    assert probes(60.0) == (True, 6.0)
    for x in (100.0, 80.0):
        with pytest.raises(RuntimeError):
            probes(x)
    assert calls == [50.0, 50.0, 60.0, 100.0, 80.0]
    probes.reuse = True
    assert probes(50.0) == (False, 5.0)
    assert probes(60.0) == (True, 6.0)
    with pytest.raises(RuntimeError) as kept:
        probes(100.0)
    assert OWN.failed(kept.value)
    assert len(calls) == 5  # none of the three was run again
    assert probes(70.0) == (True, 7.0)  # a new one is
    with pytest.raises(RuntimeError, match="the pool is gone"):
        probes(80.0)  # an error that is not the solver's is not an outcome
    assert calls[5:] == [70.0, 80.0]


# third review 2: the search's `own` was around the making of a run's inputs
# too, where reading an event can run a model of the caller's
class RunsAModel(tuple):
    """Time constants that run another model, whose solver fails, when read."""

    def __iter__(self):
        msoaxon.run(SILENT, "EPSGpair", 5.0, 5.0, 1e20, 20.0)
        return super().__iter__()


def lazy_source(delay, amp):
    tau = RunsAModel(synaptic.EPSG_TAU) if amp >= 100.0 else synaptic.EPSG_TAU
    return (synaptic.Event(5.0, g=amp, tau=tau),) * 2


def generator_source(delay, amp):
    yield synaptic.Event(5.0, g=amp)
    if amp >= 100.0:
        msoaxon.run(SILENT, "EPSGpair", 5.0, 5.0, 1e20, 20.0)
    yield synaptic.Event(5.0, g=amp)


def test_time_constants_of_a_callers_class_are_refused_and_not_read():
    # only plain numbers are taken (#431): the class's code never runs, so
    # it cannot run a model while a run's inputs are made
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError, match=r"^tau must be .* is not taken"):
            coincidence.coincident_threshold(
                SILENT, 0.0, events=lazy_source, ceiling=math.inf
            )


@pytest.mark.parametrize("source", [generator_source])
def test_a_solver_failure_while_a_runs_inputs_are_made_is_raised(source):
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        msoaxon.run(SILENT, "EPSGpair", 5.0, 5.0, 1e20, 20.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(
            RuntimeError, match=r"integration failed on \["
        ) as e:
            coincidence.coincident_threshold(
                SILENT, 0.0, events=source, ceiling=math.inf
            )
    assert getattr(e.value, "search", None) is None  # no search's own


def test_a_search_owns_the_call_of_the_solver_and_nothing_before_it():
    own = _bisect.Own()
    model, v0, node, kw = models._resolve(SILENT)
    site = ("EPSGpair", 1, None)

    def run(amp, **more):
        return coincidence._respond(
            model, amp, 0.0, node, v0, synaptic.EPSG_TAU, site, kw, **more
        )

    with pytest.raises(RuntimeError) as mine:
        run(1e20, own=own)
    assert own.failed(mine.value)
    with pytest.raises(RuntimeError) as nobodys:
        run(1e20)
    assert _bisect.solver_failed(nobodys.value)
    assert not own.failed(nobodys.value)
    with pytest.raises(RuntimeError) as searched:
        run(1e20, own=own, search=True)(1e20, 1e20, 1e-4)
    assert own.failed(searched.value)


def test_the_solvers_failures_are_marked_where_it_is_called():
    with pytest.raises(RuntimeError) as native:
        coincidence.coincident_threshold(SILENT, 0.0, ceiling=1e300)
    with pytest.raises(RuntimeError) as single:  # this platform's own
        one_run(SILENT, way_up_ends()[2])
    for e in (native.value, single.value):
        assert type(e) is RuntimeError
        assert str(e).startswith("integration failed on [5.0, 20.0]: diffsol:")
        assert _bisect.solver_failed(e)
    assert not _bisect.solver_failed(RuntimeError(str(native.value)))
    assert not _bisect.solver_failed(ValueError(FAILED))
    assert _bisect.solver_failed(failure())


# review 4: the amplitude of a tuple of events is a factor, and a source of
# the caller's own makes of it what it likes: neither is in nS
SEARCHES = {
    "pair-Two": (
        lambda **kw: coincidence.coincident_threshold(SILENT, 0.1, **kw),
        "nS",
    ),
    "pair-Multi": (
        lambda **kw: coincidence.coincident_threshold(SILENT_MULTI, 0.0, **kw),
        "nS",
    ),
    "PairSource": (
        lambda **kw: coincidence.coincident_threshold(
            SILENT, 0.0, events=synaptic.PairSource(), **kw
        ),
        "nS",
    ),
    # a source of the caller's own: the search's runs are Python's
    "source": (
        lambda **kw: coincidence.coincident_threshold(
            SILENT, 0.0, events=own_source, **kw
        ),
        "(the amp given to the event source)",
    ),
    "tuple": (
        lambda **kw: coincidence.coincident_threshold(
            SILENT,
            0.0,
            events=(synaptic.Event(5.0, g=10.0), synaptic.Event(5.0, g=10.0)),
            **kw,
        ),
        "(a factor on the events' own peaks)",
    ),
    "sine": (
        lambda **kw: resonance.sine_threshold_current(SILENT, 200.0, **kw),
        "pA",
    ),
    "train-Two": (
        lambda **kw: resonance.epsg_train_threshold_conductance(
            SILENT, 200.0, **kw
        ),
        "nS",
    ),
    "train-Multi": (
        lambda **kw: resonance.epsg_train_threshold_conductance(
            SILENT_MULTI, 400.0, dur=10.0, **kw
        ),
        "nS",
    ),
}
TRAINS = ("sine", "train-Two", "train-Multi")


@pytest.mark.parametrize("name", SEARCHES)
def test_every_search_with_a_ceiling_ends_at_the_solvers_failure(name):
    search, unit = SEARCHES[name]
    found, (w,) = caught(lambda: search(ceiling=math.inf))
    assert found == math.inf
    text = str(w.message)
    guess, last, failed = amplitudes(text)
    assert f"the largest that ran there was {last} {unit}: at" in text
    assert f"at the next, {failed} {unit}, the solver failed" in text
    assert f"from {guess} to {last} {unit}, for a search" in text
    assert text.count(" nS") == (4 if unit == "nS" else 0)
    assert "1e6" not in text  # review 4: that ceiling can fail itself
    assert float(guess) < 1e6 < float(last)
    # inf claims no more than a finite ceiling in that range, which is
    # quiet, or raises the solver's error as the text says it can: a
    # train's search also scans down from its ceiling, at amplitudes the
    # search with none did not run (the next test), and where one of them
    # fails differs between platforms (train-Two: on Linux and macOS)
    for ceiling in (1e6, float(last)):
        try:
            assert caught(lambda c=ceiling: search(ceiling=c)) == (
                math.inf,
                [],
            )
        except RuntimeError as e:
            assert name in TRAINS, name
            assert _bisect.solver_failed(e), e


def _recorded(monkeypatch, runs):
    """Keeps each of _dispatch.response's runs: amplitude -> (ran, call)."""
    real = _dispatch.response

    def response(*a, **kw):
        call = (a, {k: v for k, v in kw.items() if k != "_own"})
        try:
            out = real(*a, **kw)
        except RuntimeError:
            runs[a[4]] = (False, call)
            raise
        runs[a[4]] = (True, call)
        return out

    monkeypatch.setattr(_dispatch, "response", response)
    return real


# CI on Linux and macOS: where the solver fails out there differs between
# platforms, so what the text says is tested on the runs of the platform
@pytest.mark.parametrize("name", TRAINS)
def test_a_trains_text_is_true_of_the_runs_where_it_was_made(name, monkeypatch):
    search, _ = SEARCHES[name]
    runs = {}
    with monkeypatch.context() as m:
        real = _recorded(m, runs)
        _, (w,) = caught(lambda: search(ceiling=math.inf))
    guess, last, failed = (float(x) for x in amplitudes(str(w.message)))
    # "the largest that ran": no larger one ran, and that run again, by
    # itself, runs and is silent
    assert last == max(x for x, (ok, _) in runs.items() if ok)
    a, kw = runs[last][1]
    assert runs[last][0] and real(*a, **kw)[0] is False
    # "at the next the solver failed": so it does again
    a, kw = runs[failed][1]
    assert not runs[failed][0]
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        real(*a, **kw)
    # a finite ceiling within the range: the same search with its runs in
    # Python, where each can be seen. It is quiet, or it raises at an
    # amplitude that the search with no ceiling did not run
    ran = {x for x, (ok, _) in runs.items() if ok}
    for ceiling in (1e6, last):
        mine = {}
        with monkeypatch.context() as m:
            _recorded(m, mine)
            m.setattr(_dispatch, "search", lambda *a, **kw: None)
            try:
                assert caught(lambda c=ceiling: search(ceiling=c)) == (
                    math.inf,
                    [],
                )
            except RuntimeError as e:
                assert _bisect.solver_failed(e), e
                (bad,) = (x for x, (ok, _) in mine.items() if not ok)
                assert bad not in ran, (name, ceiling, bad, guess, last)
                assert guess < bad <= ceiling, (name, ceiling, bad)


# review 5: a train's threshold is the lowest firing range at least 0.1% wide,
# and inf does not say that nothing spiked
@pytest.mark.parametrize("name", SEARCHES)
def test_the_text_says_what_inf_means_for_the_search(name):
    _, (w,) = caught(lambda: SEARCHES[name][0](ceiling=math.inf))
    text = str(w.message)
    wide = (
        "the search with ceiling=inf found no range of amplitudes at least "
        "0.1% wide that fires. "
    )
    assert text.startswith(wide) == (name in TRAINS)
    assert ("found no spike" in text) == (name not in TRAINS)
    assert (
        'inf here means "no firing range at least 0.1% wide among the '
        'amplitudes that ran" (narrower ones are left out, as with any '
        'ceiling), not "none at any amplitude"' in text
    ) == (name in TRAINS)


def test_spikes_in_a_range_too_narrow_are_not_called_no_spike():
    """The case of the review: four spikes about 49.95, the result inf."""
    spikes = []

    def respond(x):
        if x >= 100:
            raise failure()
        if 49.94 <= x <= 49.96:
            spikes.append(x)
            return True, 10.0
        return False, 9.9

    probes = _bisect.Probes(respond, OWN)

    def find(top, run=None):
        return _bisect.lowest_crossing(run or probes, 50.0, top, 1e-4, 10.0)

    found, (w,) = caught(
        lambda: _dispatch.unbounded(
            *(find, probes, 50.0, math.inf, 10.0, "pA"),
            width=_bisect.MIN_WIDTH,
        )
    )
    assert found == math.inf
    assert spikes
    text = str(w.message)
    assert "no spike up to" not in text
    assert "found no spike" not in text
    assert "found no range of amplitudes at least 0.1% wide that fires" in text
    # what it does say of spikes is about the way up, where none was
    assert amplitudes(text) == ("50.0", "50.5", "101.0")
    assert all(x < 50.0 for x in spikes)


# --- what stays --------------------------------------------------------------


@pytest.mark.parametrize(
    "search",
    [
        lambda **kw: coincidence.coincident_threshold(Two(), 0.0, **kw),
        lambda **kw: coincidence.coincident_threshold(Multi(), 0.1, **kw),
        lambda **kw: coincidence.coincident_threshold(
            Two(), 0.0, guess=1.0, **kw
        ),
        lambda **kw: resonance.sine_threshold_current(Two(), 300.0, **kw),
    ],
    ids=["Two", "Multi", "from-below", "sine"],
)
def test_a_search_that_finds_a_spike_is_unchanged_and_quiet(search):
    found, record = caught(lambda: search(ceiling=math.inf))
    assert math.isfinite(found)
    assert not record
    assert found == search(ceiling=1e9)


def test_a_finite_ceiling_the_solver_cannot_reach_still_raises():
    """A guard: so it did before #429."""
    with pytest.raises(RuntimeError, match="integration failed"):
        coincidence.coincident_threshold(SILENT, 0.0, ceiling=1e300)


def test_the_warning_as_an_error_stops_the_call():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="found no spike") as e:
            coincidence.coincident_threshold(SILENT, 0.0, ceiling=math.inf)
    assert type(e.value).__name__ == "SearchLimitWarning"


def test_a_scan_over_frequencies_goes_on_and_warns_in_the_parent():
    scan, record = caught(
        lambda: resonance.spike_resonance_scan(
            SILENT, freqs=(150.0, 200.0), n_fine=0, workers=2, ceiling=math.inf
        )
    )
    assert list(scan.thresholds) == [math.inf, math.inf]
    assert record
    assert all(w.filename == __file__ for w in record)


def test_the_warning_is_re_exported_and_reaches_pool_workers():
    assert msoaxon.SearchLimitWarning is _common.SearchLimitWarning
    assert "SearchLimitWarning" in msoaxon.__all__
    assert msoaxon.SearchLimitWarning in _parallel._OURS
    assert issubclass(msoaxon.SearchLimitWarning, UserWarning)


def test_the_text():
    assert _common.search_limit(1.5e15, 3e15, "nS", guess=50.0) == (
        "the search with ceiling=inf found no spike. On the way up from the "
        "guess, 50.0 nS, no amplitude spiked, and the largest that ran there "
        "was 1500000000000000.0 nS: at the next, 3000000000000000.0 nS, the "
        "solver failed, which ended the way up. inf here means \"no spike "
        'at the amplitudes that ran", not "none at any amplitude". Pass a '
        "finite ceiling within the range that ran, from 50.0 to "
        "1500000000000000.0 nS, for a search that ends where you choose and "
        "without this warning; where the solver fails at an amplitude "
        "inside that range too, such a search raises its error (or silence "
        'this warning with warnings.simplefilter("ignore", '
        "msoaxon.SearchLimitWarning))."
    )


def test_the_text_with_other_failures_a_larger_run_and_a_width():
    text = _common.search_limit(
        2.5,
        5.0,
        "pA",
        guess=1.0,
        skipped=[0.5, 0.25, 0.125, 0.0625, 0.03125],
        largest=40.0,
        width=0.001,
    )
    assert text == (
        "the search with ceiling=inf found no range of amplitudes at least "
        "0.1% wide that fires. On the way up from the guess, 1.0 pA, no "
        "amplitude spiked, and the largest that ran there was 2.5 pA: at the "
        "next, 5.0 pA, the solver failed, which ended the way up. The solver "
        "failed too at other amplitudes the search tried: 0.5, 0.25, 0.125 "
        "and 2 more pA. These count as not run. The largest amplitude that "
        "ran at all was 40.0 pA, tried after the way up; it did not spike. "
        'inf here means "no firing range at least '
        '0.1% wide among the amplitudes that ran" (narrower ones are left '
        'out, as with any ceiling), not "none at any amplitude". A search '
        "with a finite ceiling ends where you choose and without this "
        "warning, but it raises the solver's error where it meets an "
        "amplitude that fails, as those did "
        '(or silence this warning with warnings.simplefilter("ignore", '
        "msoaxon.SearchLimitWarning))."
    )
    # a largest run that is the way up's own adds nothing
    for largest in (None, 2.5, 1.0):
        assert "at all" not in _common.search_limit(
            2.5, 5.0, "pA", guess=1.0, largest=largest
        )


# --- the helpers, on made-up responses ----------------------------------------


def silent_until(limit, holes=()):
    """A response that never spikes; the solver fails from `limit` up.

    And at each of `holes`, amplitudes below it.
    """

    def respond(x):
        if x >= limit or x in holes:
            raise failure()
        return False, 1.0

    return respond


def test_last_run_gives_the_last_amplitude_and_the_failed_one():
    tried = []

    def respond(x):
        tried.append(x)
        return silent_until(1000.0)(x)

    first, last, failed = _bisect.last_run(respond, 50.0, 10.0, OWN)
    assert tried[0] == first == 50.0
    assert tried.pop(1) == 0  # the run with no input (#477)
    assert tried == sorted(tried)
    assert (last, failed) == (tried[-2], tried[-1])
    assert last < 1000.0 <= failed <= 2 * last


def test_last_run_is_none_where_a_run_spikes_or_none_fails():
    def spikes_late(x):
        if x >= 3000.0:
            raise failure()
        return x > 500.0, 1.0

    assert _bisect.last_run(spikes_late, 50.0, 10.0, OWN) is None
    assert _bisect.last_run(lambda x: (False, 1.0), 50.0, 10.0, OWN) is None


def test_last_run_starts_where_the_search_does():
    """A guess under LEAST is cut to it (second review 4)."""
    first, last, failed = _bisect.last_run(
        silent_until(1e-290), 1e-310, 10.0, OWN
    )
    assert first == _bisect.LEAST == 1e-300
    assert first < last < 1e-290 <= failed


def test_last_run_raises_another_error_and_a_failed_first_run():
    def broken(x):
        raise RuntimeError("the pool is gone")

    def unmarked(x):
        if x > 50.0:
            raise RuntimeError(FAILED)  # not from the solver's call
        return False, 1.0

    with pytest.raises(RuntimeError, match="the pool is gone"):
        _bisect.last_run(broken, 50.0, 10.0, OWN)
    with pytest.raises(RuntimeError, match="integration failed"):
        _bisect.last_run(unmarked, 50.0, 10.0, OWN)
    with pytest.raises(RuntimeError, match="integration failed"):
        _bisect.last_run(silent_until(10.0), 50.0, 10.0, OWN)
    with pytest.raises(RuntimeError, match="integration failed"):  # not its own
        _bisect.last_run(silent_until(1000.0), 50.0, 10.0, _bisect.Own())


def searching(respond, own=OWN):
    """find and probes of _dispatch.unbounded for a made-up response."""
    probes = _bisect.Probes(respond, own)

    def find(ceiling, run=None):
        return _bisect.smallest_crossing(
            run or probes, 50.0, ceiling, 1e-4, 10.0
        )

    return find, probes


def test_unbounded_looks_below_the_guess_and_names_the_last_amplitude():
    seen, tried = [], []

    def respond(x):
        tried.append(x)
        return silent_until(1000.0)(x)

    inner, probes = searching(respond)

    def find(ceiling, run=None):
        seen.append((ceiling, run is not None))
        return inner(ceiling, run)

    found, (w,) = caught(
        lambda: _dispatch.unbounded(find, probes, 50.0, math.inf, 10.0, "nS")
    )
    assert found == math.inf
    # the search, then its runs below the guess, in Python
    assert seen == [(math.inf, False), (50.0, True)]
    last = max(x for x in tried if x < 1000.0)
    assert amplitudes(str(w.message))[1] == repr(last)
    # third review: no amplitude is run twice, the way up and the guess
    # included; what came after the way up is below the guess
    assert len(tried) == len(set(tried))
    below = tried[tried.index(max(tried)) + 1 :]
    assert max(below) == 50.0 / 2
    assert min(below) == 50.0 / 2**python_searches.BELOW_STEPS


def test_unbounded_goes_on_past_runs_that_fail_below_the_guess():
    holes = (25.0, 6.25)
    found, (w,) = caught(
        lambda: _dispatch.unbounded(
            *searching(silent_until(1000.0, holes)),
            *(50.0, math.inf, 10.0, "nS"),
        )
    )
    assert found == math.inf
    assert (
        "The solver failed too at other amplitudes the search tried: 25.0, "
        "6.25 nS. These count as not run. inf here" in str(w.message)
    )


def test_unbounded_raises_where_something_spikes_next_to_a_failed_run():
    """No threshold is returned that the search could not close in on."""

    def respond(x):
        if x >= 1000.0 or x == 25.0:
            raise failure("integration failed on [5.0, 20.0]: diffsol: 25")
        return 5.0 <= x <= 20.0, 1.0

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(RuntimeError, match="diffsol: 25"):
            _dispatch.unbounded(*searching(respond), 50.0, math.inf, 10.0, "nS")


def test_unbounded_finds_a_range_that_fires_only_below_the_guess():
    def respond(x):
        if x >= 1000.0:
            raise failure()
        return 10.0 <= x <= 20.0, 1.0

    found, record = caught(
        lambda: _dispatch.unbounded(
            *searching(respond), 50.0, math.inf, 10.0, "nS"
        )
    )
    assert found == pytest.approx(10.0, rel=1e-4)
    assert not record


def test_unbounded_leaves_a_finite_ceiling_and_other_errors_alone():
    with pytest.raises(RuntimeError, match="integration failed"):
        _dispatch.unbounded(
            *searching(silent_until(1000.0)), 50.0, 1e6, 10.0, "nS"
        )

    def broken(x):
        raise RuntimeError("the pool is gone")

    with pytest.raises(RuntimeError, match="the pool is gone"):
        _dispatch.unbounded(*searching(broken), 50.0, math.inf, 10.0, "nS")

    def unmarked(x):
        if x >= 1000.0:
            raise RuntimeError(FAILED)  # reads as the solver's, is not
        return False, 1.0

    with pytest.raises(RuntimeError, match="integration failed"):
        _dispatch.unbounded(*searching(unmarked), 50.0, math.inf, 10.0, "nS")


# --- fourth review of #467 ---------------------------------------------------


def limit(**kw):
    """(found, the amplitudes of the warning) of the pair's search."""
    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(
            SILENT, 0.0, ceiling=math.inf, **kw
        )
    )
    return found, amplitudes(str(w.message))


NARROW = {
    "criterion float16": ({"criterion": np.float16(10.0)}, {}),
    "criterion float32, a large guess": (
        {"criterion": np.float32(10.0), "guess": 1e8},
        {"guess": 1e8},
    ),
    "criterion float64": ({"criterion": np.float64(10.0)}, {}),
    "criterion int": ({"criterion": 10}, {}),
    "guess float16": ({"guess": np.float16(50.0)}, {}),
    "guess float32": ({"guess": np.float32(1e8)}, {"guess": 1e8}),
    "guess int": ({"guess": 50}, {}),
    "rel_tol float32": (
        {"rel_tol": np.float32(1e-4)},
        {"rel_tol": float(np.float32(1e-4))},
    ),
    "rel_tol float16": (
        {"rel_tol": np.float16(1e-3)},
        {"rel_tol": float(np.float16(1e-3))},
    ),
}


@pytest.mark.parametrize("name", NARROW)
def test_the_report_is_of_the_values_rust_was_given(name):
    # Rust gets each number as a double. Steps computed again in float16
    # were other steps: 3589157796781752.5 nS for 1759218604441600.0
    narrow, double = NARROW[name]
    assert limit(**narrow) == limit(**double)


@pytest.mark.parametrize(
    "kw",
    [
        {"criterion": np.float16(10.0)},
        {"criterion": np.float32(10.0), "guess": 1e8},
        {"epsg_tau": (np.float16(0.1), np.float32(0.18))},
        {"epsg_tau": (np.float32(0.2), np.float16(0.6)), "guess": 7},
    ],
    ids=["float16", "float32", "narrow kinetics", "narrow kinetics, int"],
)
def test_the_amplitudes_reported_are_those_of_the_search_in_rust(kw):
    found, (_, last, failed) = limit(**kw)
    assert found == math.inf
    # the search in Rust, with a ceiling: it runs the one and fails the other
    quiet, record = caught(
        lambda: coincidence.coincident_threshold(
            SILENT, 0.0, **kw | {"ceiling": float(last)}
        )
    )
    assert quiet == math.inf
    assert not record
    with pytest.raises(RuntimeError, match="integration failed"):
        coincidence.coincident_threshold(
            SILENT, 0.0, **kw | {"ceiling": float(failed)}
        )


def test_narrow_delays_report_what_rust_ran():
    for delay in (np.float16(0.1), np.float32(0.1), np.float64(0.1), 0):
        found, (w,) = caught(
            lambda d=delay: coincidence.coincident_threshold(
                SILENT, d, ceiling=math.inf
            )
        )
        _, last, failed = amplitudes(str(w.message))
        assert found == math.inf
        assert (
            coincidence.coincident_threshold(SILENT, delay, ceiling=float(last))
            == math.inf
        )
        with pytest.raises(RuntimeError, match="integration failed"):
            coincidence.coincident_threshold(
                SILENT, delay, ceiling=float(failed)
            )


class Kinetics(tuple):
    """Time constants that read as others from the third reading on."""

    __slots__ = ()
    read = 0

    def __iter__(self):
        type(self).read += 1
        if type(self).read <= 2:
            return super().__iter__()
        return iter((0.11, 0.19))


def test_the_runs_after_a_failure_are_of_the_inputs_the_search_was_built_from():
    def search(tau):
        return caught(
            lambda: coincidence.coincident_threshold(
                SILENT,
                0.0,
                events=synaptic.PairSource(tau=tau),
                ceiling=math.inf,
            )
        )

    plain, (said,) = search(synaptic.EPSG_TAU)
    found, (w,) = search(list(synaptic.EPSG_TAU))
    assert found == plain == math.inf
    assert str(w.message) == str(said.message)
    # time constants that could read as others later are a class of the
    # caller's: only plain numbers are taken (#431), and it is never read
    Kinetics.read = 0
    with pytest.raises(TypeError, match=r"^tau must be .* is not taken"):
        search(Kinetics(synaptic.EPSG_TAU))
    assert Kinetics.read == 0


def test_time_constants_that_can_be_read_once_do_for_the_whole_search():
    plain, (said,) = caught(
        lambda: coincidence.coincident_threshold(SILENT, 0.0, ceiling=math.inf)
    )
    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(
            SILENT, 0.0, epsg_tau=[0.1, 0.18], ceiling=math.inf
        )
    )
    assert found == plain == math.inf
    assert str(w.message) == str(said.message)
    # an iterator is no plain holder of numbers (#431): refused, not read
    once = iter((0.1, 0.18))
    with pytest.raises(TypeError, match=r"^epsg_tau must be .* is not taken"):
        coincidence.coincident_threshold(
            SILENT, 0.0, epsg_tau=once, ceiling=math.inf
        )
    assert list(once) == [0.1, 0.18]


class Tolerance(float):
    """A number whose second conversion runs a model that the solver fails."""

    converted = 0

    def __float__(self):
        type(self).converted += 1
        if type(self).converted == 2:
            one_run(SILENT, 1e20)
        return super().__float__()


def test_a_conversion_that_fails_a_model_is_not_the_searchs_failure():
    # a float of the caller's own class is refused before it is converted
    # (#431), so its conversion cannot run a model inside the search
    Tolerance.converted = 0
    with pytest.raises(TypeError, match=r"^rel_tol must be .* is not taken"):
        coincidence.coincident_threshold(
            SILENT, 0.0, rel_tol=Tolerance(1e-4), ceiling=math.inf
        )
    assert Tolerance.converted == 0


class OnlyFloat:
    """No float: an object whose every conversion runs a failing model."""

    converted = 0

    def __float__(self):
        type(self).converted += 1
        one_run(SILENT, 1e20)
        return 1e-4


@pytest.mark.parametrize("name", ["rel_tol", "guess", "ceiling", "max_step"])
def test_an_object_that_only_converts_is_refused_before_it_is_converted(name):
    # the refusal is made of the object's class alone (#431): neither the
    # check nor its message calls __float__, so the model inside it never
    # runs, and its failure is not swallowed as a refusal
    OnlyFloat.converted = 0
    given = {"ceiling": math.inf, name: OnlyFloat()}
    with pytest.raises(
        TypeError, match=rf"^{name} must be .* is not taken"
    ) as e:
        coincidence.coincident_threshold(SILENT, 0.0, **given)
    assert OnlyFloat.converted == 0
    assert not _bisect.solver_failed(e.value)
    assert e.value.__context__ is None and e.value.__cause__ is None


def test_a_failure_is_claimed_in_the_solvers_call_and_nowhere_else():
    own = _bisect.Own()

    def solver():
        raise rusts_failure()

    def argument():
        raise failure(own=None)  # the solver's, from a caller's code

    with pytest.raises(RuntimeError) as mine:
        _fast._solver(solver, own=own)
    assert own.failed(mine.value)
    with pytest.raises(RuntimeError) as theirs:
        _fast._solver(solver, argument(), own=own)
    assert not own.failed(theirs.value)
    with pytest.raises(RuntimeError) as nobodys:
        _fast._solver(solver)
    assert _bisect.solver_failed(nobodys.value)
    assert getattr(nobodys.value, "search", None) is None
    assert not hasattr(own, "__enter__")  # there is no block to be inside


class Spy:
    entered = False

    def __enter__(self):
        type(self).entered = True

    def __exit__(self, *_):
        return False


@pytest.mark.parametrize("given", [Spy(), True, object(), "own"])
def test_the_models_take_only_a_searchs_own(given):
    run = ("EPSGpair", 5.0, 5.0, 20.0, 3, "active-full", 20.0, -68.0, 1)
    for model in (msoaxon.two_cpt, msoaxon.mso_axon):
        with pytest.raises(
            TypeError, match="unexpected keyword argument '_own'"
        ):
            model(*run, _own=given)
    for cell in (Two(), Multi()):
        with pytest.raises(
            TypeError, match="unexpected keyword argument '_own'"
        ):
            msoaxon.run(cell, "EPSGpair", 5.0, 5.0, 20.0, 20.0, _own=given)
    assert not Spy.entered


def test_each_other_failed_amplitude_is_listed_once_and_not_the_way_ups():
    known = coincidence.HEIGHT_AT * coincidence.coincident_threshold(
        Two(), 0.0, rel_tol=coincidence.HEIGHT_REL_TOL
    )
    guess = known / 2

    def events(delay, amp):
        # the solver fails above the guess, and at a quarter of it
        big = amp > guess or amp == guess / 4
        return synaptic.PairSource()(delay, 1e20 if big else 1.0)

    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(
            Two(),
            0.0,
            guess=guess,
            ceiling=math.inf,
            events=events,
            criterion=coincidence.Relative(0.5),
        )
    )
    text = str(w.message)
    assert found == math.inf
    assert amplitudes(text)[2] == repr(known)  # the way up's failure
    assert (
        f"other amplitudes the search tried: {guess / 4!r} (the amp given "
        "to the event source). These count as not run."
    ) in text
    assert text.count(repr(known)) == 1


def test_unbounded_lists_a_failed_amplitude_once():
    asked = []

    def respond(x):
        asked.append(x)
        if x >= 1000.0 or x == 25.0:
            raise failure()
        return False, 1.0

    probes = _bisect.Probes(respond, OWN)

    def find(ceiling, run=None):
        if run is None:
            return _bisect.smallest_crossing(probes, 50.0, ceiling, 1e-4, 10.0)
        # twice over the same amplitudes, as a Relative criterion's second
        # start goes over them, and once more over the way up's failure
        for _ in range(2):
            _bisect.smallest_crossing(run, 50.0, ceiling, 1e-4, 10.0)
        run(
            max(
                x for x, v in probes.seen.items() if isinstance(v, RuntimeError)
            )
        )
        return math.inf

    found, (w,) = caught(
        lambda: _dispatch.unbounded(find, probes, 50.0, math.inf, 10.0, "nS")
    )
    text = str(w.message)
    assert found == math.inf
    failed = float(amplitudes(text)[2])
    assert failed >= 1000.0
    assert "other amplitudes the search tried: 25.0 nS. These" in text
    assert asked.count(25.0) == asked.count(failed) == 1  # and run once


# --- fifth review of #467: only what the search uses is copied ---------------


class Counted(tuple):  # noqa: SLOT001
    """Time constants that count their readings."""

    reads = 0  # counted per object from here

    def __iter__(self):
        self.reads = getattr(self, "reads", 0) + 1
        return super().__iter__()


def _wrapped(delay, amp):
    return synaptic.PairSource()(delay, amp)


@pytest.mark.parametrize("events", [synaptic.PairSource(), _wrapped])
def test_kinetics_that_a_source_replaces_are_not_read(events):
    # with a source and a criterion in mV epsg_tau does not apply: None
    # was a TypeError with ceiling=inf, and fine with a finite ceiling
    plain = coincidence.coincident_threshold(models.Two(), events=events)
    for epsg_tau in (None, synaptic.EPSG_TAU, [0.3, 0.9]):
        got = coincidence.coincident_threshold(
            models.Two(), events=events, epsg_tau=epsg_tau, ceiling=math.inf
        )
        assert got == plain
    # what is no plain holder is refused by name, used or not (#431)
    for epsg_tau in (iter(()), Counted(synaptic.EPSG_TAU)):
        with pytest.raises(TypeError, match=r"^epsg_tau must be .* not taken"):
            coincidence.coincident_threshold(
                models.Two(), events=events, epsg_tau=epsg_tau, ceiling=math.inf
            )
    assert getattr(epsg_tau, "reads", 0) == 0


def test_kinetics_shared_with_the_source_are_read_as_with_a_ceiling():
    for ceiling in (2000.0, math.inf):
        tau = list(synaptic.EPSG_TAU)
        got = coincidence.coincident_threshold(
            models.Two(),
            events=synaptic.PairSource(tau=tau),
            epsg_tau=tau,
            ceiling=ceiling,
        )
        assert got == coincidence.coincident_threshold(models.Two(), 0.0)
        assert tau == list(synaptic.EPSG_TAU)
    # readings cannot be counted any more: a tuple of the caller's own
    # class is refused when the source is made (#431)
    counted = Counted(synaptic.EPSG_TAU)
    with pytest.raises(TypeError, match=r"^tau must be .* is not taken"):
        synaptic.PairSource(tau=counted)
    assert counted.reads == 0


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"criterion": coincidence.Relative(0.5)},
        {
            "events": synaptic.PairSource(),
            "criterion": coincidence.Relative(0.5),
        },
        {"events": _wrapped, "criterion": coincidence.Relative(0.5)},
    ],
    ids=["pair", "pair relative", "source relative", "callable relative"],
)
def test_no_ceiling_reads_the_kinetics_as_often_as_a_ceiling_does(kw):
    seen = []
    for ceiling in (2000.0, math.inf):
        tau = list(synaptic.EPSG_TAU)
        value = coincidence.coincident_threshold(
            models.Two(), epsg_tau=tau, ceiling=ceiling, **kw
        )
        seen.append(value)
        # readings cannot be counted any more (#431): a tuple of the
        # caller's own class is refused, with and without a ceiling
        counted = Counted(synaptic.EPSG_TAU)
        with pytest.raises(TypeError, match=r"^epsg_tau must be .* not taken"):
            coincidence.coincident_threshold(
                models.Two(), epsg_tau=counted, ceiling=ceiling, **kw
            )
        assert counted.reads == 0
    assert seen[0] == seen[1]


def test_a_pair_with_no_ceiling_still_holds_its_kinetics():
    # the pair's runs do use epsg_tau: a list serves the search and what
    # follows its failure (an iterator is refused by name since #431)
    with pytest.warns(msoaxon.SearchLimitWarning):
        got = coincidence.coincident_threshold(
            SILENT,
            0.0,
            epsg_tau=list(synaptic.EPSG_TAU),
            ceiling=math.inf,
        )
    assert got == math.inf
    with pytest.raises(TypeError, match=r"^epsg_tau must be .* is not taken"):
        coincidence.coincident_threshold(
            SILENT,
            0.0,
            epsg_tau=iter(synaptic.EPSG_TAU),
            ceiling=math.inf,
        )
