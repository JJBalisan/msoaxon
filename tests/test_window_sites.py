"""coincidence_window with two input sites, and with a threshold0 too low."""

import pytest

from msoaxon import Multi, coincidence as co, multi, synaptic

FAST = {"rel_tol": 1e-3, "delay_tol": 1e-3}


@pytest.fixture(params=["native", "python"])
def search(request, monkeypatch):
    """Runs the delay search in Rust, or in Python without it."""
    if request.param == "python":
        monkeypatch.setattr(co._dispatch, "search", lambda *a, **kw: None)
    return request.param


def test_two_sites_give_both_edges(search):
    """Not twice one edge: the window of sites 1 and 2 is lopsided."""
    cell = Multi()
    ab = co.coincidence_window(cell, 0.1, input_node=1, input_node2=2, **FAST)
    ba = co.coincidence_window(cell, 0.1, input_node=2, input_node2=1, **FAST)
    assert ab == ba  # the same window, whichever site comes first
    edges = co.coincidence_window_edges(
        cell,
        0.1,
        events=synaptic.PairSource(node=1, node2=2),
        reference=(0.0, ab.th0),
        delay_tol=1e-3,
    )
    # each edge to delay_tol (1.14.0: 1.3236 and 0.2178 ms)
    assert ab.width == pytest.approx(edges.hi - edges.lo, abs=2e-3)
    assert 0.76 < ab.width < 0.78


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


@pytest.mark.parametrize("sites", [{}, {"input_node": 2, "input_node2": 2}])
def test_one_site_is_still_twice_its_edge(sites, delays):
    """One site (or the same twice) runs one delay search, as before."""
    win = co.coincidence_window(Multi(), 0.1, **sites, **FAST)
    assert len(delays) == 1
    assert win.width == sum(delays[0])


def test_mirror_sites_keep_twice_the_first_edge(delays):
    """The swapped search agrees to delay_tol, so the width is as before."""
    morph = multi.with_dendrites()
    sites = {
        "input_node": int(morph.lateral[2]),
        "input_node2": int(morph.medial[2]),
    }
    win = co.coincidence_window(Multi(morph=morph), 0.03, **sites, **FAST)
    assert len(delays) == 2
    first, swapped = (sum(d) for d in delays)
    assert first != swapped  # the solver is not exactly symmetric
    assert abs(first - swapped) / 2 <= FAST["delay_tol"]
    assert win.width == first


@pytest.mark.parametrize("low", [40.0, 10.0])
def test_a_threshold0_that_does_not_spike_gives_nan(low, search):
    """Not the last bracket at delay 0 (0.0001 ms in 1.14.0)."""
    win = co.coincidence_window(Multi(), 0.1, threshold0=low, **FAST)
    assert win.width != win.width  # nan
    assert win.th0 == low


def test_a_narrow_window_still_checks_delay_0_only_when_narrow(delays):
    """A window wider than delay_tol costs no extra run."""
    runs = []
    response = co._dispatch.response

    def counted(*a, **kw):
        runs.append(a)
        return response(*a, **kw)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(co._dispatch, "response", counted)
        win = co.coincidence_window(Multi(), 0.1, **FAST)
    assert win.width > FAST["delay_tol"]
    assert runs == []
