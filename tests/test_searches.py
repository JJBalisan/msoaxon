"""P7 for the searches (#28, PR 8): Rust probes the x sequence Python does.

Python's searches are those of tests/python_searches.py, which the package
had until #343; _bisect's are run beside Rust's, as the package calls them.

msoaxon-engine's `searches` module holds `smallest_firing`, `crossing`,
`_predict` and `smallest_crossing`, generic over the response; the binding
runs them over a Python callable. Each test gives Python's search and
Rust's the same response, records every x each probes, and asserts the
two sequences, results and errors are identical: on synthetic responses
(smooth, flat, all-or-none, a plateau) and on the models' own searches
(coincidence.threshold and window, through a spy on _bisect).
"""

import itertools

import numpy as np
import pytest
import python_searches as reference

from msoaxon import _bisect, _dispatch, _fast, coincidence, models, threshold


def ext():
    return _fast._ext


def recorded(respond):
    """respond, and the list of the x it is called with."""
    xs = []

    def call(x):
        xs.append(x)
        return respond(x)

    return call, xs


def both(search, respond, *args, **kw):
    """(result or exception, probes) of Python's and Rust's search.

    And of _bisect's, which must do what Python's does.
    """
    out = []
    for module in (reference, ext(), _bisect):
        impl = getattr(module, search)
        call, xs = recorded(respond)
        try:
            got = impl(call, *args, **kw)
        except Exception as e:  # noqa: BLE001 (compared below)
            got = (type(e), str(e))
        out.append((got, xs))
    np.testing.assert_equal(out.pop(), out[0])
    return out


def assert_same(search, respond, *args, **kw):
    (py, py_xs), (rs, rs_xs) = both(search, respond, *args, **kw)
    assert rs_xs == py_xs  # P7: the same x sequence, to the bit
    np.testing.assert_array_equal(np.asarray(rs, dtype=object), py)
    return py_xs


def power(x0, level, n=6.0):
    """A smooth response: peak level * (x / x0)^n, spiking from x0."""
    return lambda x: (x >= x0, level * (x / x0) ** n if x > 0 else 0.0)


def plateau(x0, level):
    """Rises to 0.9 level well below x0, then flat: little to predict from."""
    return lambda x: (x >= x0, 0.9 * level * min(x / (0.5 * x0), 1.0))


def all_or_none(x0):
    return lambda x: (x >= x0, 0.0)


def flat(level):
    """Never spikes, and a peak that barely moves: predictions overflow."""
    return lambda x: (False, 0.5 * level * (1 + 1e-12 * x))


RESPONSES = [
    *(
        power(x0, 10.0, n)
        for x0, n in itertools.product((3.7, 48.0, 1e3), (2, 6))
    ),
    plateau(48.0, 10.0),
    all_or_none(48.0),
    power(48.0, 19.0, 1.5),
]


@pytest.mark.parametrize("respond", RESPONSES)
@pytest.mark.parametrize("guess", [1.0, 40.0, 60.0, 500.0])
@pytest.mark.parametrize("descent", [1.25, 2.0])
def test_smallest_crossing_probes_as_python(respond, guess, descent):
    xs = assert_same(
        "smallest_crossing", respond, guess, 2e3, 1e-4, 10.0, descent=descent
    )
    assert xs  # it ran


@pytest.mark.parametrize("respond", RESPONSES)
@pytest.mark.parametrize("guess", [1.0, 40.0, 500.0])
def test_smallest_firing_probes_as_python(respond, guess):
    assert_same("smallest_firing", lambda x: respond(x)[0], guess, 2e3, 1e-4)


@pytest.mark.parametrize("respond", RESPONSES)
@pytest.mark.parametrize("log", [False, True])
def test_crossing_probes_as_python(respond, log):
    for x_no, x_yes in ((1.0, 1500.0), (1500.0, 1.0)):
        no, yes = (x_no, x_yes) if not respond(x_no)[0] else (x_yes, x_no)
        assert_same(
            "crossing",
            respond,
            no,
            yes,
            lambda a, b: 1e-3 * abs(b),
            10.0,
            [],
            log,
        )


def test_the_errors_are_pythons():
    fires = power(48.0, 10.0)
    for args in [(0.0, 2e3, 1e-4), (np.nan, 2e3, 1e-4), (40.0, 2e3, -1.0)]:
        assert_same("smallest_firing", lambda x: fires(x)[0], *args)
        assert_same("smallest_crossing", fires, *args, 10.0)
    assert_same("smallest_crossing", fires, 40.0, 2e3, 1e-4, 10.0, descent=1.0)
    (got, _), _ = both(
        "smallest_crossing", lambda x: (True, 20.0), 4.0, 2e3, 1e-4, 10.0
    )
    assert got[0] is _bisect.FiresWithoutInputError
    with pytest.raises(_bisect.FiresWithoutInputError, match="rebalance_rest"):
        ext().smallest_firing(lambda x: True, 4.0, 2e3, 1e-4)


def test_a_failing_response_raises_its_own_error():
    def respond(x):
        if x > 50:
            raise KeyError("boom")
        return False, 1.0

    with pytest.raises(KeyError, match="boom"):
        ext().smallest_crossing(respond, 40.0, 2e3, 1e-4, 10.0)


@pytest.fixture
def spy(monkeypatch):
    """Runs every model search in Rust too and checks the probes match."""
    calls = []

    def wrap(name):
        py = getattr(reference, name)

        def spied(respond, *args, **kw):
            cache = {}

            def once(x):  # one model run per x, shared by the two searches
                if x not in cache:
                    cache[x] = respond(x)
                return cache[x]

            call, py_xs = recorded(once)
            want = py(call, *args, **kw)
            call, rs_xs = recorded(once)
            got = getattr(ext(), name)(call, *args, **kw)
            assert rs_xs == py_xs
            np.testing.assert_array_equal(got, want)
            calls.append((name, len(py_xs)))
            return want

        monkeypatch.setattr(_bisect, name, spied)

    wrap("smallest_crossing")
    wrap("crossing")
    # threshold's own Rust search (PR 9) would bypass _bisect: probe from
    # Python, so both searches see the same responses
    monkeypatch.setattr(_dispatch, "search", lambda *args, **kw: None)
    return calls


@pytest.mark.parametrize("model", ["two", "multi"])
def test_the_models_searches_probe_as_python(spy, model):
    coincidence._threshold(models._Resolved(model, -68.0, 3, {}), 0.1)
    coincidence._window(models._Resolved(model, -68.0, 3, {}), 0.03)
    assert {name for name, _ in spy} == {"smallest_crossing", "crossing"}


@pytest.mark.parametrize("respond", RESPONSES)
@pytest.mark.parametrize("ceiling", [49.0, 60.0, 1.2e3])
def test_a_search_stopped_by_the_ceiling_probes_as_python(respond, ceiling):
    xs = assert_same("smallest_crossing", respond, 30.0, ceiling, 1e-4, 10.0)
    assert max(xs) <= ceiling


def test_a_search_that_reaches_the_ceiling_probes_as_python():
    for guess in (1.0, 40.0):
        assert_same("smallest_crossing", flat(10.0), guess, 2e3, 1e-4, 10.0)
        assert_same("smallest_firing", lambda x: False, guess, 2e3, 1e-4)
    # a ceiling below the guess: the search starts there (deep review B4)
    got = both("smallest_crossing", power(48.0, 10.0), 500.0, 100.0, 1e-4, 10.0)
    want = both(
        "smallest_crossing", power(48.0, 10.0), 100.0, 100.0, 1e-4, 10.0
    )
    assert got == want and got[0][1][0] == 100.0 and got[0][0] < 100.0


def firing_ranges(*ranges, quiet=False):
    """Spikes in each (a, b); the peak is high (or low) and uneven between."""

    def respond(x):
        if any(a <= x < b for a, b in ranges):
            return True, 10.0
        wave = 0.5 * np.sin(40 * x)
        return False, float(10 * min(x / 83.4, 1) ** 17 + (not quiet) * wave)

    return respond


@pytest.mark.parametrize("rel_tol", [1e-2, 1e-3, 1e-5])
@pytest.mark.parametrize("guess", [40.0, 83.0, 90.0])
@pytest.mark.parametrize(
    "respond",
    [
        *RESPONSES,
        firing_ranges((82.3, 82.39), (82.9, 83.1), (83.4, 1e9)),
        firing_ranges((82.3, 82.33), (82.95, 83.02), (83.4, 1e9)),  # narrow
        firing_ranges((82.3, 82.33), (82.95, 83.02)),  # nothing wide
        firing_ranges((81.0, 81.1), (78.0, 78.2), (83.4, 1e9)),
        firing_ranges((83.4, 1e9), quiet=True),
        firing_ranges((1e-3, 1e9)),
    ],
)
def test_lowest_crossing_probes_as_python(respond, guess, rel_tol):
    assert_same("lowest_crossing", respond, guess, 2e3, rel_tol, 10.0)


INF, NAN = np.inf, np.nan


@pytest.mark.parametrize(
    "search", ["smallest_firing", "smallest_crossing", "lowest_crossing"]
)
@pytest.mark.parametrize(
    "respond",
    [
        lambda x: (False, 5.0),
        lambda x: (x > 0, 5.0),
        lambda x: (True, 20.0),
        lambda x: (x >= 48.0, 5.0),
        lambda x: (x >= 1e-310, 5.0),
        lambda x: (x >= 1.797e308, 5.0),
        lambda x: (0 < x < 1e-300, 5.0),
    ],
)
def test_absurd_inputs_end_as_in_python(search, respond):
    """The same value or error, after the same probes, and none for ever."""

    def bounded(x):
        runs.append(x)
        assert len(runs) < 5000  # each step at least 1%
        return respond(x) if level else respond(x)[0]

    level = () if search == "smallest_firing" else (10.0,)
    small = [5e-324, 1.5e-323, 1e-310, 1e-300]
    large = [1e300, 1e308, np.finfo(float).max, INF]
    bad = [NAN, -INF, -1.0, 0.0]
    cases = [(g, INF, 1e-20) for g in [*bad, *small, 50.0, *large]]
    cases += [(g, c, 1e-3) for g in (50.0, 1e308) for c in bad + small + large]
    cases += [(50.0, 2e3, t) for t in [*bad, *small, *large]]
    cases += [(1e308, 1e305, 1e-3), (1e-300, 1e-300, 1e-3)]
    cases += [(np.float64(-1.0), 2e3, 1e-3), (50.0, np.float32(NAN), 1e-3)]
    for guess, ceiling, rel_tol in cases:
        out = []
        for module in (reference, ext(), _bisect):
            impl, runs = getattr(module, search), []
            try:
                got = impl(bounded, guess, ceiling, rel_tol, *level)
            except ValueError as e:
                got = type(e), str(e)
            out.append((got, runs))
        assert out[0] == out[1] == out[2], (guess, ceiling, rel_tol)
        if guess == 1e308 and ceiling == 1e305 and search != "smallest_firing":
            # above the ceiling: as from the ceiling (deep review B4)
            runs = []
            try:
                got = getattr(_bisect, search)(
                    bounded, ceiling, ceiling, rel_tol, *level
                )
            except _bisect.FiresWithoutInputError as e:
                got = type(e), str(e)
            assert out[0] == (got, runs)
        scans = search == "lowest_crossing" and guess == ceiling == 1e-300
        if scans and respond(0.99e-300)[0]:  # below the silent ceiling
            assert out[0][0][0] is _bisect.FiresWithoutInputError
        if any(np.isnan((guess, ceiling, rel_tol))) or INF in (guess, rel_tol):
            assert out[0][0][0] is ValueError and not runs


def test_smallest_crossing_takes_descent_as_a_float():
    """float16's hi / descent rounded back to the guess, for ever."""
    runs = []

    def respond(x):
        runs.append(x)
        assert len(runs) < 300
        return x >= 1e-9, 5.0

    for guess, descent in ((2.0**-24, 1.25), (50.0, 2.0)):
        assert_same(
            *("smallest_crossing", respond, guess, 2e3, 1e-3, 10.0),
            descent=np.float16(descent),
        )
        runs.clear()


def test_lowest_crossings_errors_are_pythons():
    fires = power(48.0, 10.0)
    for args in [(0.0, 2e3, 1e-4), (40.0, 2e3, -1.0), (50.0, 10.0, 1e-3)]:
        assert_same("lowest_crossing", fires, *args, 10.0)
    (got, _), _ = both(
        "lowest_crossing", lambda x: (True, 20.0), 4.0, 2e3, 1e-4, 10.0
    )
    assert got[0] is _bisect.FiresWithoutInputError


# a search over a Python function that ends at the function's own error
RAISING = {
    "crossing": lambda f: _bisect.crossing(
        f, 1.0, 9.0, lambda lo, hi: 0.1, 10.0
    ),
    "smallest_firing": lambda f: _bisect.smallest_firing(f, 1.0, 9.0, 0.1),
    "smallest_crossing": lambda f: _bisect.smallest_crossing(
        f, 1.0, 9.0, 0.1, 10.0
    ),
    "lowest_crossing": lambda f: _bisect.lowest_crossing(f, 1.0, 9.0, 0.1, 1.0),
    "halving": lambda f: threshold._search(
        lambda *a: f(a[3]), "step", 1, 10.0, 4096.0, 1.0, 0.0
    ),
}

# the same searches, up to amplitudes at which the solver fails
REAL = {
    "crossing": lambda f: _bisect.crossing(
        f, 1e3, 1e30, lambda lo, hi: 0.1, 1e9
    ),
    "smallest_firing": lambda f: _bisect.smallest_firing(
        lambda x: f(x)[0], 1e3, np.inf, 0.1
    ),
    "smallest_crossing": lambda f: _bisect.smallest_crossing(
        f, 1e3, np.inf, 0.1, 1e9
    ),
    "lowest_crossing": lambda f: _bisect.lowest_crossing(
        f, 1e3, np.inf, 0.1, 1e9
    ),
    "halving": lambda f: threshold._search(
        lambda *a: f(a[3])[0], "step", 1, 1e9, 1e30, 1.0, 0.0
    ),
}


def ended_at(search, error):
    """What the search raises when its first run raises `error`."""

    def raises(x):
        raise error

    with pytest.raises(BaseException) as caught:
        RAISING[search](raises)
    return caught.value


@pytest.mark.parametrize("search", RAISING)
def test_a_solver_failure_of_a_run_leaves_the_search_plain(search):
    """SolverError is for msoaxon's own code, never for the user (#343)."""
    error = ext().SolverError("diffsol: x")
    error.from_solver = True  # as lib.rs marks what it makes
    got = ended_at(search, error)
    assert type(got) is RuntimeError and got.args == ("diffsol: x",)
    assert _bisect.solver_failed(got)
    assert got.__cause__ is None and got.__context__ is None


@pytest.mark.parametrize("search", RAISING)
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("diffsol: x"),
        ext().SolverError("not marked, so a caller's"),
        KeyError(1),
        KeyboardInterrupt(),
    ],
)
def test_any_other_error_of_a_run_leaves_the_search_as_it_is(search, error):
    got = ended_at(search, error)
    assert got is error
    assert not _bisect.solver_failed(got)
    assert got.__cause__ is None and got.__context__ is None


@pytest.mark.parametrize("cell", [models.Two(), models.Multi()])
@pytest.mark.parametrize("search", REAL)
def test_a_real_solver_failure_ends_the_search(search, cell):
    """Neither inf nor nan comes out, and the failure is still its run's."""
    own, amps, raised = _bisect.Own(), [], []

    def respond(amp):
        amps.append(amp)
        try:
            return _dispatch.response(
                *(cell, "step", 5.0, 10.0, amp, 12.0), factor=1e9, _own=own
            )
        except RuntimeError as e:
            raised.append(e)
            raise

    with pytest.raises(RuntimeError, match="diffsol: ") as caught:
        REAL[search](respond)
    assert raised == [caught.value]
    assert type(caught.value) is RuntimeError
    assert own.failed(caught.value)
    assert not _bisect.Own().failed(caught.value)
    assert amps[-1] == max(amps)
    # these two start where it fails
    assert len(amps) > 2 or search in ("halving", "crossing")
