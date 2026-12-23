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
"""

import math
import re
import warnings

import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _bisect,
    _common,
    _dispatch,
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
        rf"and the largest that ran was {NUMBER} .*?: at the next, {NUMBER} "
        r".*?, the solver failed, which ended the way up\.",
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


def failure(text=FAILED):
    """A failure as the solver's own, marked as _fast._solver marks it."""
    e = RuntimeError(text)
    e.from_solver = True
    return e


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
    assert 1e12 < last < failed <= 2 * last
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
    """The case of the review: the rounded value is another amplitude."""
    _, (w,) = caught(
        lambda: coincidence.coincident_threshold(SILENT, 0.0, ceiling=math.inf)
    )
    _, last, _ = (float(x) for x in amplitudes(str(w.message)))
    rounded = float(f"{last:.6g}")
    assert rounded != last
    assert one_run(SILENT, last)[0] is False
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        one_run(SILENT, rounded)


# review 1: the solver fails at 2.5e13 nS and runs at 5e13 and 1.25e13, so the
# part below the guess failed too, with no warning
@pytest.mark.parametrize("engine", ["rust", "python"])
def test_a_failed_run_below_the_guess_counts_as_not_run(engine, monkeypatch):
    if engine == "python":
        monkeypatch.setattr(_dispatch, "search", lambda *a, **kw: None)
    assert one_run(SILENT, 5e13)[0] is False
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        one_run(SILENT, 2.5e13)
    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(
            SILENT, 0.0, guess=5e13, ceiling=math.inf
        )
    )
    assert found == math.inf
    text = str(w.message)
    guess, last, failed = (float(x) for x in amplitudes(text))
    assert guess == 5e13 < last < failed
    below = re.search(
        r" Below the guess the solver failed too, at (.*?) nS: these count "
        r"as not run\.",
        text,
    ).group(1)
    first = [float(x) for x in re.findall(NUMBER, below.split(" and ")[0])]
    assert first[0] == 2.5e13
    assert all(x < guess for x in first)
    for x in first:  # each printed one fails as a run of its own
        with pytest.raises(RuntimeError, match=r"integration failed on \["):
            one_run(SILENT, x)
    # the advice is not a ceiling from this guess: that search raises
    assert "within the range that ran" not in text
    assert "pass another guess with it" in text
    with pytest.raises(RuntimeError, match=r"integration failed on \["):
        coincidence.coincident_threshold(SILENT, 0.0, guess=5e13, ceiling=last)


@pytest.mark.parametrize("guess", [2.5e13, 1e20])
def test_a_first_run_that_fails_raises_the_solvers_error(guess):
    """No amplitude ran: there is nothing to report."""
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
    assert asked == [50.0, 100.0]  # no second way up, none below the guess


def test_the_solvers_failures_are_marked_where_it_is_called():
    with pytest.raises(RuntimeError) as native:
        coincidence.coincident_threshold(SILENT, 0.0, ceiling=1e300)
    with pytest.raises(RuntimeError) as single:
        one_run(SILENT, 2.5e13)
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
    assert f"the largest that ran was {last} {unit}: at" in text
    assert f"at the next, {failed} {unit}, the solver failed" in text
    assert f"from {guess} to {last} {unit}, for a search" in text
    assert text.count(" nS") == (4 if unit == "nS" else 0)
    assert "1e6" not in text  # review 4: that ceiling can fail itself
    assert float(guess) < 1e6 < float(last)
    # inf claims no more than a finite ceiling in that range, which is quiet
    for ceiling in (1e6, float(last)):
        assert caught(lambda c=ceiling: search(ceiling=c)) == (math.inf, [])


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

    def find(top, run=None):
        return _bisect.lowest_crossing(run or respond, 50.0, top, 1e-4, 10.0)

    found, (w,) = caught(
        lambda: _dispatch.unbounded(
            find, respond, 50.0, math.inf, 10.0, "pA", width=_bisect.MIN_WIDTH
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
        "guess, 50.0 nS, no amplitude spiked, and the largest that ran was "
        "1500000000000000.0 nS: at the next, 3000000000000000.0 nS, the "
        "solver failed, which ended the way up. inf here means \"no spike "
        'at the amplitudes that ran", not "none at any amplitude". Pass a '
        "finite ceiling within the range that ran, from 50.0 to "
        "1500000000000000.0 nS, for a search that ends where you choose and "
        "without this warning; where the solver fails at an amplitude "
        "inside that range too, such a search raises its error (or silence "
        'this warning with warnings.simplefilter("ignore", '
        "msoaxon.SearchLimitWarning))."
    )


def test_the_text_with_failures_below_the_guess_and_a_width():
    text = _common.search_limit(
        2.5,
        5.0,
        "pA",
        guess=1.0,
        skipped=[0.5, 0.25, 0.125, 0.0625, 0.03125],
        width=0.001,
    )
    assert text == (
        "the search with ceiling=inf found no range of amplitudes at least "
        "0.1% wide that fires. On the way up from the guess, 1.0 pA, no "
        "amplitude spiked, and the largest that ran was 2.5 pA: at the "
        "next, 5.0 pA, the solver failed, which ended the way up. Below the "
        "guess the solver failed too, at 0.5, 0.25, 0.125 and 2 more pA: "
        'these count as not run. inf here means "no firing range at least '
        '0.1% wide among the amplitudes that ran" (narrower ones are left '
        'out, as with any ceiling), not "none at any amplitude". A search '
        "with a finite ceiling ends where you choose and without this "
        "warning, but it raises the solver's error where it meets an "
        "amplitude that fails, as below this guess: pass another guess with "
        'it (or silence this warning with warnings.simplefilter("ignore", '
        "msoaxon.SearchLimitWarning))."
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

    last, failed = _bisect.last_run(respond, 50.0, 10.0)
    assert tried[0] == 50.0
    assert tried == sorted(tried)
    assert (last, failed) == (tried[-2], tried[-1])
    assert last < 1000.0 <= failed <= 2 * last


def test_last_run_is_none_where_a_run_spikes_or_none_fails():
    def spikes_late(x):
        if x >= 3000.0:
            raise failure()
        return x > 500.0, 1.0

    assert _bisect.last_run(spikes_late, 50.0, 10.0) is None
    assert _bisect.last_run(lambda x: (False, 1.0), 50.0, 10.0) is None


def test_last_run_raises_another_error_and_a_failed_first_run():
    def broken(x):
        raise RuntimeError("the pool is gone")

    def unmarked(x):
        if x > 50.0:
            raise RuntimeError(FAILED)  # not from the solver's call
        return False, 1.0

    with pytest.raises(RuntimeError, match="the pool is gone"):
        _bisect.last_run(broken, 50.0, 10.0)
    with pytest.raises(RuntimeError, match="integration failed"):
        _bisect.last_run(unmarked, 50.0, 10.0)
    with pytest.raises(RuntimeError, match="integration failed"):
        _bisect.last_run(silent_until(10.0), 50.0, 10.0)


def searching(respond):
    """find and respond of _dispatch.unbounded for a made-up response."""

    def find(ceiling, run=None):
        return _bisect.smallest_crossing(
            run or respond, 50.0, ceiling, 1e-4, 10.0
        )

    return find, respond


def test_unbounded_looks_below_the_guess_and_names_the_last_amplitude():
    seen, tried = [], []

    def respond(x):
        tried.append(x)
        return silent_until(1000.0)(x)

    def find(ceiling, run=None):
        seen.append((ceiling, run))
        return searching(respond)[0](ceiling)

    found, (w,) = caught(
        lambda: _dispatch.unbounded(find, respond, 50.0, math.inf, 10.0, "nS")
    )
    assert found == math.inf
    assert seen == [(math.inf, None), (50.0, None)]
    last = max(x for x in tried if x < 1000.0)
    assert amplitudes(str(w.message))[1] == repr(last)
    # after the two ways up, the second search ran nothing above the guess
    below = tried[len(tried) - tried[::-1].index(max(tried)) :]
    assert max(below) == below[0] == 50.0
    assert min(below) == 50.0 / 2**_bisect.BELOW_STEPS


def test_unbounded_goes_on_past_runs_that_fail_below_the_guess():
    holes = (25.0, 6.25)
    found, (w,) = caught(
        lambda: _dispatch.unbounded(
            *searching(silent_until(1000.0, holes)), 50.0, math.inf, 10.0, "nS"
        )
    )
    assert found == math.inf
    assert (
        "Below the guess the solver failed too, at 25.0, 6.25 nS: these "
        "count as not run." in str(w.message)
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
