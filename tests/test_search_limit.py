"""SearchLimitWarning: a search with ceiling=inf on a cell that cannot fire.

Nothing spikes, so the search steps its amplitude up until the solver fails,
far outside any real input. That was a RuntimeError (#429). The search now
then looks below its guess, as one with a finite ceiling does, and gives inf
with a warning that names the last amplitude that ran. A search that finds a
spike is unchanged.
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
    resonance,
    synaptic,
)

SILENT = Two(model_type="active-H", node=9)  # the cell of #429
SILENT_MULTI = Multi(model_type="active-H")
FAILED = "integration failed on [5.0, 20.0]: diffsol: too much"


def caught(fn, action="always"):
    """Returns fn()'s value and the SearchLimitWarnings it issues."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("ignore")
        warnings.simplefilter(action, msoaxon.SearchLimitWarning)
        value = fn()
    return value, record


def own_source(delay, amp):
    return synaptic.PairSource()(delay, amp)


def amplitudes(text):
    """The last amplitude that ran and the one that failed, from the text."""
    last, failed = re.search(
        r"no spike up to (\S+) \w+, the last amplitude that ran: at the "
        r"next, (\S+) \w+, the solver failed",
        text,
    ).groups()
    return float(last), float(failed)


def test_the_call_of_the_issue_gives_inf_and_warns_at_its_caller():
    found, (w,) = caught(
        lambda: coincidence.coincident_threshold(SILENT, 0.0, ceiling=math.inf)
    )
    assert found == math.inf
    assert w.filename == __file__
    text = str(w.message)
    last, failed = amplitudes(text)
    assert 1e12 < last < failed <= 2 * last
    assert f'inf here means "no spike up to {last:.6g} nS"' in text
    assert "Pass a finite ceiling, such as ceiling=1e6" in text
    assert 'warnings.simplefilter("ignore", msoaxon.SearchLimitWarning)' in text


@pytest.mark.parametrize(
    ("search", "unit"),
    [
        (
            lambda **kw: coincidence.coincident_threshold(SILENT, 0.1, **kw),
            "nS",
        ),
        (
            lambda **kw: coincidence.coincident_threshold(
                SILENT_MULTI, 0.0, **kw
            ),
            "nS",
        ),
        (
            lambda **kw: coincidence.coincident_threshold(
                SILENT, 0.0, events=synaptic.PairSource(), **kw
            ),
            "nS",
        ),
        (
            # a source of the caller's own: the search's runs are Python's
            lambda **kw: coincidence.coincident_threshold(
                SILENT, 0.0, events=own_source, **kw
            ),
            "nS",
        ),
        (
            lambda **kw: resonance.sine_threshold_current(SILENT, 200.0, **kw),
            "pA",
        ),
        (
            lambda **kw: resonance.epsg_train_threshold_conductance(
                SILENT, 200.0, **kw
            ),
            "nS",
        ),
        (
            lambda **kw: resonance.epsg_train_threshold_conductance(
                SILENT_MULTI, 400.0, dur=10.0, **kw
            ),
            "nS",
        ),
    ],
    ids=[
        "pair-Two",
        "pair-Multi",
        "PairSource",
        "source",
        "sine",
        "train-Two",
        "train-Multi",
    ],
)
def test_every_search_with_a_ceiling_ends_as_at_the_last_amplitude(
    search, unit
):
    found, (w,) = caught(lambda: search(ceiling=math.inf))
    assert found == math.inf
    last, _ = amplitudes(str(w.message))
    assert f"{last:.6g} {unit}," in str(w.message)
    assert last > 1e6
    # inf claims no more than a finite ceiling does, which says nothing
    again, quiet = caught(lambda: search(ceiling=1e6))
    assert again == math.inf
    assert not quiet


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
    with pytest.raises(RuntimeError, match="integration failed"):
        coincidence.coincident_threshold(SILENT, 0.0, ceiling=1e300)


def test_the_warning_as_an_error_stops_the_call():
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.SearchLimitWarning)
        with pytest.raises(msoaxon.SearchLimitWarning, match="no spike up to"):
            coincidence.coincident_threshold(SILENT, 0.0, ceiling=math.inf)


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
    assert _common.search_limit(1.5e15, 3e15, "nS") == (
        "the search with ceiling=inf found no spike up to 1.5e+15 nS, the "
        "last amplitude that ran: at the next, 3e+15 nS, the solver failed. "
        'inf here means "no spike up to 1.5e+15 nS", not "none at any '
        'amplitude". Pass a finite ceiling, such as ceiling=1e6, for a '
        "search that ends where you choose and without this warning (or "
        'silence it with warnings.simplefilter("ignore", '
        "msoaxon.SearchLimitWarning))."
    )


# --- the helpers, on made-up responses ----------------------------------------


def silent_until(limit):
    """A response that never spikes and fails from `limit` up."""

    def respond(x):
        if x >= limit:
            raise RuntimeError(FAILED)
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
            raise RuntimeError(FAILED)
        return x > 500.0, 1.0

    assert _bisect.last_run(spikes_late, 50.0, 10.0) is None
    assert _bisect.last_run(lambda x: (False, 1.0), 50.0, 10.0) is None


def test_last_run_raises_another_error_and_a_failed_first_run():
    def broken(x):
        raise RuntimeError("the pool is gone")

    with pytest.raises(RuntimeError, match="the pool is gone"):
        _bisect.last_run(broken, 50.0, 10.0)
    with pytest.raises(RuntimeError, match="integration failed"):
        _bisect.last_run(silent_until(10.0), 50.0, 10.0)


def searching(respond):
    """find and respond of _dispatch.unbounded for a made-up response."""

    def find(ceiling):
        return _bisect.smallest_crossing(respond, 50.0, ceiling, 1e-4, 10.0)

    return find, respond


def test_unbounded_looks_below_the_guess_and_names_the_last_amplitude():
    seen, tried = [], []

    def respond(x):
        tried.append(x)
        return silent_until(1000.0)(x)

    def find(ceiling):
        seen.append(ceiling)
        return searching(respond)[0](ceiling)

    found, (w,) = caught(
        lambda: _dispatch.unbounded(find, respond, 50.0, math.inf, 10.0, "nS")
    )
    assert found == math.inf
    assert seen == [math.inf, 50.0]
    last = max(x for x in tried if x < 1000.0)
    assert amplitudes(str(w.message))[0] == float(f"{last:.6g}")
    # after the two ways up, the second search ran nothing above the guess
    below = tried[len(tried) - tried[::-1].index(max(tried)) :]
    assert max(below) == below[0] == 50.0
    assert min(below) == 50.0 / 2**_bisect.BELOW_STEPS


def test_unbounded_finds_a_range_that_fires_only_below_the_guess():
    def respond(x):
        if x >= 1000.0:
            raise RuntimeError(FAILED)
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
