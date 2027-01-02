"""What a threshold search does whatever its guess and its ceiling (#477).

It always makes the run with no input, right after its first run: a cell that
fires then has no smallest input that fires. Until 2.0.0rc1 it made that run
only when the guess fired, so the guess decided between a number and
FiresWithoutInputError.

And with a finite ceiling, a run that the solver gives up on ends the search
with an error that names the amplitude. inf is for a range that was tested.
"""

import math
import pickle
import re

import msoaxon_core as core
import pytest
import python_searches as reference

import msoaxon
from msoaxon import (
    FiresWithoutInputError,
    Multi,
    Two,
    _bisect,
    _dispatch,
    _fast,
    coincidence,
    models,
    multi,
    resonance,
    somatic,
    synaptic,
    threshold,
)

LEVEL = 10.0
SEARCHES = {
    "smallest_firing": lambda m, respond, guess, top: m.smallest_firing(
        lambda x: respond(x)[0], guess, top, 1e-3
    ),
    "smallest_crossing": lambda m, respond, guess, top: m.smallest_crossing(
        respond, guess, top, 1e-3, LEVEL
    ),
    "lowest_crossing": lambda m, respond, guess, top: m.lowest_crossing(
        respond, guess, top, 1e-3, LEVEL
    ),
}
ENGINES = pytest.mark.parametrize(
    "engine", [reference, core], ids=["py", "rust"]
)


class Cell:
    """Fires from `threshold` up and, if `alone`, with no input at all."""

    def __init__(self, threshold, alone=False):
        self.threshold, self.alone, self.runs = threshold, alone, []

    def __call__(self, x):
        self.runs.append(x)
        if x >= self.threshold or (self.alone and x == 0):
            return True, LEVEL
        return False, LEVEL * (x / self.threshold) ** 6


@ENGINES
@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("guess", [20.0, 80.0])
def test_the_guess_does_not_decide_whether_a_cell_is_refused(
    engine, search, guess
):
    cell = Cell(50.0, alone=True)
    with pytest.raises(FiresWithoutInputError):
        SEARCHES[search](engine, cell, guess, 1000.0)
    assert cell.runs == [guess, 0.0]


@ENGINES
@pytest.mark.parametrize("search", SEARCHES)
@pytest.mark.parametrize("guess, top", [(20.0, 1e3), (80.0, 1e3), (20.0, 40.0)])
def test_the_run_with_no_input_is_made_once(engine, search, guess, top):
    cell = Cell(50.0)
    found = SEARCHES[search](engine, cell, guess, top)
    assert found == (math.inf if top < 50 else pytest.approx(50.0, rel=1e-3))
    assert cell.runs.count(0.0) == 1


@pytest.mark.parametrize("top", [30.0, 100.0])
def test_the_halving_search_makes_it_too(top):
    cell = Cell(50.0, alone=True)

    def spiked_at(stim, start, stop, amp, syn, factor):  # noqa: ARG001
        return cell(amp)[0]

    with pytest.raises(FiresWithoutInputError):
        threshold._search(spiked_at, "step", 1, LEVEL, top, 1.0, 1 / 25)
    assert cell.runs == [top, 0.0]


# crosses the criterion at its node at 1.27 ms with no input, which is after
# the stretch that every probe checks (0.1 ms)
EDGE = Multi(-62.5, morph=multi.with_axon(ais_length=50.0))
EDGE_PAIR = synaptic.PairSource(
    start=0.1, inh=synaptic.Inhibition(dt=2.0, g=1.0)
)


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize("guess", [10.0, 50.0])
@pytest.mark.parametrize(
    "source",
    [EDGE_PAIR, lambda d, g: EDGE_PAIR(d, g)],  # noqa: PLW0108 (a function)
    ids=["rust", "py"],
)
@pytest.mark.parametrize(
    "search", [coincidence.coincident_threshold, somatic.rheobase_current]
)
def test_a_cell_off_rest_is_refused_from_any_guess(search, source, guess):
    """The issue's cell: 17.36 nS from a guess of 10, refused from 50."""
    with pytest.raises(FiresWithoutInputError):
        search(EDGE, events=source, guess=guess)


PUBLIC = {
    "coincident_threshold": lambda c: coincidence.coincident_threshold(
        c, guess=5.0
    ),
    "coincident_threshold_curve": lambda c: (
        coincidence.coincident_threshold_curve(c, [0.0], workers=1)
    ),
    "rheobase_current": lambda c: somatic.rheobase_current(c, guess=50.0),
    "sine_threshold_current": lambda c: resonance.sine_threshold_current(
        c, 300.0, dur=5.0, guess=50.0
    ),
    "epsg_train_threshold_conductance": lambda c: (
        resonance.epsg_train_threshold_conductance(c, 300.0, dur=5.0, guess=1.0)
    ),
    "halving_threshold": lambda _: threshold.halving_threshold(
        "EPSGpair", 1, 3, 10.0, 20.0, workers=1
    ),
}


@pytest.mark.parametrize("name", PUBLIC)
def test_every_public_search_makes_the_run_with_no_input(name, monkeypatch):
    """Over Python's runs, which can be seen; Rust makes the same ones.

    tests/test_searches.py holds the two to the same runs.
    """
    amps, real = [], _dispatch._run

    def run(cell, stim, start, stop, amp, *args, **kw):
        if kw.get("_decide") == "search":
            return None  # as under a stand-in: the search runs in Python
        amps.append(amp)
        return real(cell, stim, start, stop, amp, *args, **kw)

    monkeypatch.setattr(_dispatch, "_run", run)
    PUBLIC[name](Two(node=9, model_type="active-H"))
    # the halving search is two searches, one for each model
    assert amps.count(0.0) == (2 if name == "halving_threshold" else 1)


# --- a finite ceiling --------------------------------------------------------

SILENT = Two(node=9, model_type="active-H")
TOP = 1e300  # fails on every platform
FAILING = {
    "coincident_threshold": (
        lambda **kw: coincidence.coincident_threshold(SILENT, **kw),
        "nS",
    ),
    "coincident_threshold, own source": (
        lambda **kw: coincidence.coincident_threshold(
            SILENT,
            events=lambda d, g: synaptic.PairSource()(d, g),  # noqa: PLW0108
            **kw,
        ),
        "(the amp given to the event source)",
    ),
    "sine_threshold_current": (
        lambda **kw: resonance.sine_threshold_current(
            SILENT, 300.0, dur=5.0, **kw
        ),
        "pA",
    ),
    "epsg_train_threshold_conductance": (
        lambda **kw: resonance.epsg_train_threshold_conductance(
            SILENT, 300.0, dur=5.0, **kw
        ),
        "nS",
    ),
    "rheobase_current": (
        lambda **kw: somatic.rheobase_current(SILENT, **kw),
        "pA",
    ),
}


@pytest.mark.parametrize("name", FAILING)
def test_a_failure_inside_the_range_names_the_amplitude(name):
    search, unit = FAILING[name]
    with pytest.raises(RuntimeError) as caught:
        search(ceiling=TOP)
    text = str(caught.value)
    amp = re.search(r"The solver failed at an amplitude of (\S+) ", text)[1]
    assert f"an amplitude of {amp} {unit}, inside the range" in text
    assert f"Give a ceiling below {amp}" in text
    assert text.startswith("integration failed on [")  # the solver's words
    # the amplitude is the one that fails, to the bit: started there, the
    # search fails there, and it gives no answer
    assert 1e6 < float(amp) <= TOP
    with pytest.raises(RuntimeError, match=re.escape(f"amplitude of {amp} ")):
        search(guess=float(amp), ceiling=float(amp))


def test_the_scale_of_a_list_has_its_own_unit():
    """rheobase_current goes up to 1e6 times these peaks, which fails."""
    huge = (synaptic.Event(5.0, 1, 1e200),)
    with pytest.raises(RuntimeError) as caught:
        somatic.rheobase_current(SILENT, events=huge, guess=1e6)
    text = str(caught.value)
    assert "an amplitude of 1000000.0 (a factor on the events'" in text
    assert "Give a ceiling below 1000000.0" in text


def test_a_search_with_no_ceiling_argument_does_not_advise_one():
    def huge(delay, amp):
        return synaptic.PairSource()(delay, amp * 1e200)

    with pytest.raises(RuntimeError) as caught:
        coincidence.lowest_threshold(SILENT, events=huge)
    text = str(caught.value)
    assert "The solver failed at an amplitude of " in text
    assert "The range of this function is fixed" in text
    assert "Give a ceiling" not in text


def test_the_halving_search_names_its_own_argument():
    with pytest.raises(RuntimeError) as caught:
        threshold.halving_threshold("EPSGpair", 1, 3, 10.0, TOP, workers=1)
    text = str(caught.value)
    assert "The solver failed at an amplitude of 1e+300 nS" in text
    assert "Give a max_amp below 1e+300" in text


def test_the_error_survives_a_worker_process():
    with pytest.raises(RuntimeError) as caught:
        coincidence.coincident_threshold(SILENT, ceiling=TOP)
    again = pickle.loads(pickle.dumps(caught.value))  # noqa: S301
    assert type(again) is RuntimeError and str(again) == str(caught.value)


def test_a_callers_own_error_is_raised_as_it_is():
    def broken(delay, amp):
        if amp > 60:
            raise RuntimeError("the table is gone")
        return synaptic.PairSource()(delay, amp)

    with pytest.raises(RuntimeError, match="^the table is gone$"):
        coincidence.coincident_threshold(SILENT, events=broken)


# --- one calculation of more than one search ---------------------------------

# a Relative criterion so high that nothing fires from the guess up to the
# ceiling: the search is made again from the reference spike's amplitude
RETRIED = Two(node=7, params={"gNa2": 140.0})
RETRY = {
    "criterion": coincidence.Relative(0.98),
    "guess": 1e5,
    "ceiling": 1e7,
}


@pytest.fixture
def native(monkeypatch):
    """(guess, whether the run with no input was known) of Rust's searches."""
    calls = []
    real = _fast.NativeSearch.__call__

    def spy(self, guess, *args, **kw):
        calls.append((guess, getattr(self.own, "quiet", False)))
        return real(self, guess, *args, **kw)

    monkeypatch.setattr(_fast.NativeSearch, "__call__", spy)
    return calls


def test_a_retry_does_not_call_a_source_at_zero_again():
    """The source of the review of #573, cold and with a warm cache."""
    want = coincidence.coincident_threshold(RETRIED, **RETRY)
    for _ in range(2):
        asked = []

        def source(delay, amp, asked=asked):
            asked.append(amp)
            return synaptic.PairSource()(delay, amp)

        got = coincidence.coincident_threshold(RETRIED, events=source, **RETRY)
        assert got == want == pytest.approx(10.4555, rel=1e-4)
        assert asked[:2] == [1e5, 0.0] and asked.count(0.0) == 1
        assert max(asked) == 1e7 and asked.count(asked[-1]) == 1


@pytest.mark.parametrize("events", [None, synaptic.PairSource()])
def test_a_retry_in_rust_does_not_make_the_run_again(events, native):
    for _ in range(2):
        native.clear()
        coincidence.coincident_threshold(RETRIED, events=events, **RETRY)
        # the searches for the reference spike, from 50 nS, are of another
        # criterion, and so each makes its own run with no input
        assert not any(known for guess, known in native if guess == 50.0)
        first, retry = (call for call in native if call[0] != 50.0)
        assert first == (1e5, False)
        assert retry[0] < 1e5 and retry[1]


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
def test_a_search_in_rust_told_of_a_quiet_run_does_not_make_it():
    """This cell fires with no input: only that run can say so."""

    def search(quiet):
        cell = models._Resolved("multi", -62.5, 3, {"morph": EDGE.morph})
        syn = synaptic.SynParams(t_end=15.0)
        own = _bisect.Own()
        own.quiet = quiet
        run = _dispatch.search(
            cell, "EPSGpair", 0.1, 0.1, 10.0, 15.0, syn=syn, factor=LEVEL,
            _own=own,
        )  # fmt: skip
        return run(10.0, 2000.0, 1e-4)

    with pytest.raises(FiresWithoutInputError):
        search(quiet=False)
    assert 10.0 < search(quiet=True) < 30.0


@pytest.mark.parametrize("events", [None, "own"])
def test_the_search_after_a_failure_does_not_make_the_run_again(
    events, monkeypatch, native
):
    """With no ceiling, the search goes on in Python where Rust's failed."""
    asked = []
    real = coincidence._respond

    def respond(model, amp, *args, **kw):
        if not kw.get("search"):
            asked.append(amp)
        return real(model, amp, *args, **kw)

    monkeypatch.setattr(coincidence, "_respond", respond)
    if events:

        def events(delay, amp):
            return synaptic.PairSource()(delay, amp)

    with pytest.warns(msoaxon.SearchLimitWarning):
        found = coincidence.coincident_threshold(
            SILENT, events=events, ceiling=math.inf
        )
    assert found == math.inf
    # Rust made the run in its own search, and Python in its own
    assert len(native) == (events is None)
    assert asked.count(0.0) == (events is not None)


def test_a_failure_at_the_guess_leaves_the_run_unmade():
    own = _bisect.Own()
    with pytest.raises(RuntimeError, match="integration failed"):
        coincidence._search_threshold(
            "two", 1e300, math.inf, 1e-3, 0.0, 3, -68.0, (0.1, 0.18),
            ("EPSGpair", 1, None), {}, 10.0, None, lambda x: (False, 0.0),
            own=own,
        )  # fmt: skip
    assert own.quiet is False


@pytest.mark.parametrize(
    "search",
    [
        coincidence.lowest_threshold,
        lambda cell, **kw: coincidence.coincidence_window(cell, 0.05, **kw),
    ],
    ids=["lowest_threshold", "coincidence_window"],
)
@pytest.mark.parametrize("node", [3, 9])
def test_a_search_over_delays_makes_the_run_once_at_each(search, node):
    """-7e-17 ms, which the search visits after 0, is a delay of its own."""
    asked = []

    def source(delay, amp):
        asked.append((float(delay), float(amp)))
        return synaptic.PairSource()(delay, amp)

    params = None if node == 3 else {"gNa2": 140.0}
    search(Two(node=node, params=params), events=source)
    zeros = [delay for delay, amp in asked if amp == 0]
    assert 0.0 in zeros and len(zeros) == len(set(zeros)) > 3


OVER_DELAYS = pytest.mark.parametrize(
    "search",
    [
        lambda source, **kw: coincidence.lowest_threshold(
            Two(), events=source, **kw
        ),
        lambda source, **kw: coincidence.coincidence_window(
            Two(), 1.1 * kw.get("rel_tol", 0.05), events=source, **kw
        ),
    ],
    ids=["lowest_threshold", "coincidence_window"],
)


@OVER_DELAYS
def test_a_delay_beside_another_makes_its_own_run(search):
    """The default search visits -7e-17 ms after 0; this source differs."""

    def source(delay, amp):
        if -1e-4 < delay < 0:
            amp = 100 if amp == 0 else 2 * amp
        return synaptic.PairSource()(delay, amp)

    with pytest.raises(FiresWithoutInputError):
        search(source)


@OVER_DELAYS
def test_the_error_of_a_source_beside_another_delay_is_raised(search):
    def source(delay, amp):
        if -1e-4 < delay < 0:
            if amp == 0:
                raise RuntimeError("the source's own")
            amp = 2 * amp
        return synaptic.PairSource()(delay, amp)

    with pytest.raises(RuntimeError, match=r"^the source's own$"):
        search(source)


@OVER_DELAYS
@pytest.mark.parametrize("rel_tol", [1e-4, 0.5])
def test_no_delay_is_asked_twice_with_no_input(search, rel_tol):
    """At a rel_tol of 0.5 the grid's own probes are at amplitude 0."""
    zeros = []

    def source(delay, amp):
        if amp == 0:
            zeros.append(float(delay).hex())  # to the bit, -0.0 is not 0.0
        return synaptic.PairSource()(delay, amp)

    search(source, rel_tol=rel_tol)
    assert (0.0).hex() in zeros
    assert len(zeros) == len(set(zeros)) > (30 if rel_tol == 0.5 else 3)
