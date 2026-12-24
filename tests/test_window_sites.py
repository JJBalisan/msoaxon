"""coincidence_window with two input sites, and with a given threshold0."""

import pytest

from msoaxon import Multi, Two, coincidence as co, models, multi, synaptic

FAST = {"rel_tol": 1e-3, "delay_tol": 1e-3}
RESTED = Multi(membrane={"rebalance_rest": True})


@pytest.fixture(params=["native", "python"])
def search(request, monkeypatch):
    """Runs the delay search in Rust, or in Python without it."""
    if request.param == "python":
        monkeypatch.setattr(co._dispatch, "search", lambda *a, **kw: None)
    return request.param


def _edges(cell, margin, a, b, th0, **kw):
    """coincidence_window_edges of the pair at a then b, about delay 0."""
    return co.coincidence_window_edges(
        cell,
        margin,
        events=synaptic.PairSource(node=a, node2=b),
        reference=(0.0, th0),
        **kw,
    )


@pytest.mark.parametrize("cell", [Multi(), RESTED], ids=["multi", "rested"])
def test_two_sites_give_one_window_for_either_order(cell, search):
    """Not twice one edge (1.14.0: 1.3236 and 0.2178 ms for Multi())."""
    ab = co.coincidence_window(cell, 0.1, input_node=1, input_node2=2)
    ba = co.coincidence_window(cell, 0.1, input_node=2, input_node2=1)
    assert ab == ba  # the same two searches, added in the other order
    assert 0.73 < ab.width < 0.771


def test_pair_source_edges_agree_for_a_cell_at_rest(search):
    """A negative delay moves the first onset; at rest that changes nothing."""
    win = co.coincidence_window(RESTED, 0.1, input_node=1, input_node2=2)
    for a, b in ((1, 2), (2, 1)):
        edges = _edges(RESTED, 0.1, a, b, win.threshold)
        assert win.width == pytest.approx(edges.width, abs=2e-4)


def test_a_cell_off_rest_differs_from_pair_source_slightly(search):
    """Multi() drifts at its start: 0.77071 against 0.77043 ms."""
    win = co.coincidence_window(Multi(), 0.1, input_node=1, input_node2=2)
    edges = _edges(Multi(), 0.1, 2, 1, win.threshold)
    assert win.width == pytest.approx(0.77071, abs=2e-4)
    assert edges.width == pytest.approx(0.77043, abs=2e-4)


@pytest.mark.parametrize(("max_delay", "nan"), [(0.661, True), (0.663, False)])
def test_max_delay_applies_to_each_edge(max_delay, nan, search):
    """Node 1 leading, the far edge is at 0.6618 ms (the review's 0.66165
    lies below it, so nan there is right; the edges of PairSource(2, 1),
    which moves the first onset, are -0.661529 and +0.108912)."""
    for a, b in ((2, 1), (1, 2)):
        win = co.coincidence_window(
            Multi(), 0.1, input_node=a, input_node2=b, max_delay=max_delay
        )
        assert (win.width != win.width) == nan
        if not nan:
            assert win.width == pytest.approx(0.77071, abs=2e-4)


def test_unequal_dendrite_sites_agree_in_either_order():
    """Not twice the first edge: 0.174911 against 0.136545 ms reversed."""
    cell = Multi(morph=multi.with_dendrites())
    kw = {"input_node": 50, "input_node2": 54, "delay_tol": 0.02}
    ab = co.coincidence_window(cell, 0.03, **kw)
    kw["input_node"], kw["input_node2"] = 54, 50
    ba = co.coincidence_window(cell, 0.03, **kw)
    # near 0.150416 ms, the value at fine tolerances
    assert ab == ba
    assert ab.width == pytest.approx(0.150416, abs=0.02)


@pytest.mark.parametrize("criterion", [co.Relative(0.5), co.FACTOR])
def test_two_sites_with_a_relative_criterion_too(criterion, search):
    ab = co.coincidence_window(
        RESTED, 0.1, input_node=1, input_node2=2, criterion=criterion, **FAST
    )
    ba = co.coincidence_window(
        RESTED, 0.1, input_node=2, input_node2=1, criterion=criterion, **FAST
    )
    factor = co._resolve_criterion(
        criterion,
        models._resolve(RESTED),
        synaptic.EPSG_TAU,
        stim="EPSGbilateral",
        input_node=1,
        input_node2=2,
    )
    edges = _edges(
        RESTED, 0.1, 1, 2, ab.threshold, criterion=factor, delay_tol=1e-3
    )
    assert ab == ba
    assert ab.width == pytest.approx(edges.width, abs=2e-3)


class _Recorded:
    """A delay search that keeps each (far, near) it returns."""

    def __init__(self, inner, found):
        self.inner, self.found = inner, found

    def __call__(self, *a, **kw):
        return self.inner(*a, **kw)

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def delay(self, *a):
        out = self.inner.delay(*a)
        self.found.append(out)
        return out


@pytest.fixture
def delays(monkeypatch):
    """The (far, near) of every native delay search, in order."""
    found = []
    search = co._dispatch.search

    def recorded(*a, **kw):
        out = search(*a, **kw)
        return None if out is None else _Recorded(out, found)

    monkeypatch.setattr(co._dispatch, "search", recorded)
    return found


@pytest.fixture
def runs(monkeypatch):
    """The delay of every single run of an EPSG pair, in order."""
    found = []
    response = co._dispatch.response

    def counted(cell, stim, start, stop, *a, **kw):
        found.append(stop - start)
        return response(cell, stim, start, stop, *a, **kw)

    monkeypatch.setattr(co._dispatch, "response", counted)
    return found


@pytest.mark.parametrize("sites", [{}, {"input_node": 2, "input_node2": 2}])
def test_one_site_is_still_twice_its_edge(sites, delays, runs):
    """One site (or the same twice) runs one delay search, as before."""
    win = co.coincidence_window(Multi(), 0.1, **sites, **FAST)
    assert len(delays) == 1
    assert win.width == sum(delays[0])
    assert runs == []  # a computed th0 spikes at delay 0: no extra run


def test_mirror_sites_add_both_edges(delays, runs):
    """The two searches agree to about 1e-11 ms there, as the cell is
    symmetric, so the width is twice the first to that."""
    morph = multi.with_dendrites()
    sites = {
        "input_node": int(morph.lateral[2]),
        "input_node2": int(morph.medial[2]),
    }
    win = co.coincidence_window(Multi(morph=morph), 0.03, **sites, **FAST)
    first, swapped = (sum(d) for d in delays)
    assert runs == []  # both in Rust, the earlier EPSG at the onset
    assert win.width == (first + swapped) / 2
    assert abs(first - swapped) < 1e-9


@pytest.mark.parametrize("low", [40.0, 10.0])
def test_a_threshold0_that_does_not_spike_gives_nan(low, search):
    """Not the last bracket at delay 0 (0.0001 ms in 1.14.0)."""
    win = co.coincidence_window(Multi(), 0.1, threshold=low, **FAST)
    assert win.width != win.width  # nan
    assert win.threshold == low


def test_a_given_threshold0_is_run_at_delay_0_first(search):
    """Two() fires at 0.0005 ms but not at 0: 1.14.0 gave 0.0010625."""
    th0 = 47.7558 / 1.1
    win = co.coincidence_window(Two(), 0.1, threshold=th0, max_delay=0.001)
    assert win.width != win.width  # nan
    model, v0, node, kw = models._resolve(Two())
    pair = ("EPSGpair", 1, None)

    def spikes(delay):
        run = (model, 1.1 * th0, delay, node, v0, synaptic.EPSG_TAU, pair)
        return co._respond(*run, dict(kw), factor=co.FACTOR)[0]

    assert not spikes(0.0) and spikes(0.0005)


def test_a_given_threshold0_costs_one_run_at_delay_0(delays, runs):
    win = co.coincidence_window(Multi(), 0.1, **FAST)
    given = co.coincidence_window(Multi(), 0.1, threshold=win.threshold, **FAST)
    assert runs == [0.0]
    assert given == win
