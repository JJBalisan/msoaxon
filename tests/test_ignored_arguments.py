"""Arguments a call would ignore raise instead (#281)."""

import pytest

import msoaxon
from msoaxon import Multi, Two, coincidence as co, models, multi, synaptic

TWO, MULTI = Two(tol=1e-4), Multi(tol=1e-4)
INH = {"dt_inh": {"dt_inh": -0.2}, "inh": {"inh": synaptic.Inhibition(-0.2)}}
PAIR = synaptic.PairSource()

# the new names that take a stimulus site, each with the rest of its arguments
SITED = {
    "coincident_threshold": co.coincident_threshold,
    "coincident_threshold_curve": lambda c, **kw: co.coincident_threshold_curve(
        c, [0.0], workers=1, **kw
    ),
    "coincidence_window": lambda c, **kw: co.coincidence_window(c, 0.1, **kw),
    "axon_spike_height": co.axon_spike_height,
    "spike_criterion": lambda c, **kw: co.spike_criterion(c, 10.0, **kw),
    "spike_probability": lambda c, **kw: co.spike_probability(
        c, [0.0], 50.0, n_trials=1, workers=1, **kw
    ),
}
# their bodies, on a resolved cell: the old names were these, and other
# modules call them directly (#323)
BODIES = {
    "threshold": lambda **kw: co._threshold(
        models._Resolved("multi", -68.0, 3, {}), 0.0, **kw
    ),
    "threshold_curve": lambda **kw: co._threshold_curve(
        models._Resolved("multi", -68.0, 3, {}), [0.0], workers=1, **kw
    ),
    "window": lambda **kw: co._window(
        models._Resolved("multi", -68.0, 3, {}), 0.1, **kw
    ),
    "spike_height": lambda **kw: co._spike_height(
        models._Resolved("multi", -68.0, 3, {}), **kw
    ),
    "resolve_criterion": lambda **kw: co._resolve_criterion(
        10.0, models._Resolved("multi", -68.0, 3, {}), **kw
    ),
    "probability_trials": lambda **kw: co._probability_trials(
        models._Resolved("multi", -68.0, 3, {}),
        [0.0],
        50.0,
        n_trials=1,
        workers=1,
        **kw,
    ),
}


@pytest.fixture
def no_runs(monkeypatch):
    """Fails the test if a model runs: the checks come first."""

    def run(*_a, **_kw):
        pytest.fail("a model ran before the arguments were checked")

    for name in ("_run", "response", "search"):
        monkeypatch.setattr(co._dispatch, name, run)


@pytest.mark.parametrize("name", SITED)
def test_the_new_names_take_no_stim(name, no_runs):
    # since 2.0.0 a second site makes the pair bilateral (#323)
    for stim in ("EPSGpair", "EPSGbilateral"):
        with pytest.raises(TypeError, match="unexpected keyword.*'stim'"):
            SITED[name](MULTI, stim=stim)


@pytest.mark.parametrize("name", SITED)
def test_a_second_site_makes_the_pair_bilateral(name, monkeypatch):
    seen = []

    def run(cell, stim, *_a, input_node=1, **kw):
        site = kw.get("input_node2", cell.kw.get("input_node2"))
        seen.append((stim, input_node, site))
        raise ReachedError

    for fn in ("_run", "response", "search", "spikes"):
        monkeypatch.setattr(co._dispatch, fn, run)
    call = SITED[name]
    if name == "spike_criterion":  # a float one needs no run
        call = lambda c, **kw: co.spike_criterion(c, co.Relative(0.5), **kw)  # noqa: E731
    for sites, want in (
        ({}, ("EPSGpair", 1, None)),
        ({"input_node": 2}, ("EPSGpair", 2, None)),
        ({"input_node": 2, "input_node2": 20}, ("EPSGbilateral", 2, 20)),
    ):
        seen.clear()
        with pytest.raises(ReachedError):
            call(MULTI, **sites)
        assert seen[0] == want


class ReachedError(Exception):
    """A stand-in run's stop, once it has seen the stimulus."""


@pytest.mark.parametrize("name", BODIES)
def test_the_bodies_follow_the_rule(name, no_runs):
    with pytest.raises(ValueError, match="input_node2.*EPSGbilateral"):
        BODIES[name](input_node2=20)


EVENTS = (
    "coincident_threshold",
    "coincident_threshold_curve",
    "coincidence_window",
    "spike_probability",
)


@pytest.mark.parametrize("name", EVENTS)
def test_events_do_not_use_input_node2(name, no_runs):
    """They bring their own compartments."""
    with pytest.raises(ValueError, match="input_node2.*events"):
        SITED[name](MULTI, input_node2=999, events=PAIR)


@pytest.mark.parametrize("name", EVENTS)
def test_events_do_not_use_input_node_either(name, no_runs):
    """Option (A) of #323 part 5: the sites are for calls without events.

    But for a Relative criterion's spike: see the next tests.
    """
    with pytest.raises(ValueError, match="input_node=2.*events"):
        SITED[name](MULTI, input_node=2, events=PAIR)


@pytest.mark.parametrize("name", EVENTS[2:])
def test_window_and_probability_measure_no_reference_at_the_site(name, no_runs):
    """With events their Relative criterion uses the one-site pair."""
    site = {"input_node2": 20}
    with pytest.raises(ValueError, match="input_node2.*events"):
        SITED[name](MULTI, events=PAIR, criterion=co.Relative(0.5), **site)


@pytest.mark.parametrize("name", EVENTS[:2])
def test_a_relative_criterion_still_takes_the_bilateral_site(name, monkeypatch):
    """Its reference spike is the one the two sites give."""
    asked = []

    def height(*_a, **kw):
        asked.append((kw["stim"], kw["input_node"], kw["input_node2"]))
        return 20.0

    monkeypatch.setattr(co, "_spike_height", height)
    site = {"input_node": 2, "input_node2": 20}
    half = co.Relative(0.5)
    got = SITED[name](MULTI, events=PAIR, criterion=half, **site)
    assert asked == [("EPSGbilateral", 2, 20)]
    assert got == SITED[name](MULTI, events=PAIR, criterion=10.0)


@pytest.mark.parametrize("inh", INH)
@pytest.mark.parametrize("name", ["coincidence_window", "spike_probability"])
def test_with_inhibition_a_relative_criterion_takes_the_sites(
    name, inh, monkeypatch
):
    """Its reference spike is the pair's at the sites, as for the threshold.

    Since #428 it is that pair's with the IPSG: the height is asked of the
    pair as a source, which holds the sites.
    """
    asked = []

    def height(_cell, source, _named=None):
        assert source.inh is not None
        stim = co._pair_stim(source.node2)
        asked.append((stim, source.node, source.node2))
        raise ReachedError

    monkeypatch.setattr(co, "_source_height", height)
    for sites, want in (
        ({}, ("EPSGpair", 1, None)),
        ({"input_node": 2}, ("EPSGpair", 2, None)),
        ({"input_node": 2, "input_node2": 20}, ("EPSGbilateral", 2, 20)),
    ):
        asked.clear()
        with pytest.raises(ReachedError):
            SITED[name](MULTI, criterion=co.Relative(0.5), **sites, **INH[inh])
        assert asked == [want]


@pytest.mark.parametrize(
    "source", [*INH.values(), {"events": PAIR}], ids=[*INH, "events"]
)
@pytest.mark.parametrize("name", ["coincidence_window", "spike_probability"])
def test_a_relative_criterion_takes_the_call_s_epsg_tau(
    name, source, monkeypatch
):
    """Its reference spike is the pair's with the call's EPSG kinetics.

    Since #428 the inhibited pair's is asked of the pair as a source.
    """
    asked = []

    def height(*_a, **kw):
        asked.append(tuple(kw["epsg_tau"]))
        raise ReachedError

    def inhibited(_cell, source, _named=None):
        assert source.inh is not None
        asked.append(tuple(source.tau))
        raise ReachedError

    monkeypatch.setattr(co, "_spike_height", height)
    monkeypatch.setattr(co, "_source_height", inhibited)
    for tau in ({}, {"epsg_tau": (0.1, 0.3)}):
        asked.clear()
        with pytest.raises(ReachedError):
            SITED[name](MULTI, criterion=co.Relative(0.5), **tau, **source)
        assert asked == [tuple(tau.get("epsg_tau", synaptic.EPSG_TAU))]


@pytest.mark.parametrize("stim", ["step", "EPSGpair", "Synaptic"])
def test_one_run_rejects_input_node2_too(stim):
    with pytest.raises(ValueError, match="input_node2.*EPSGbilateral"):
        msoaxon.run(MULTI, stim, 5.0, 6.0, 1.0, 8.0, input_node2=20)
    with pytest.raises(ValueError, match="input_node2.*EPSGbilateral"):
        multi.mso_axon(
            stim, 5.0, 6.0, 1.0, 3, "active-full", 8.0, -68.0, 1, input_node2=20
        )


@pytest.mark.parametrize("inh", INH)
@pytest.mark.parametrize("name", ["coincidence_window", "spike_probability"])
def test_inhibition_takes_no_stim_either(name, inh, no_runs):
    with pytest.raises(TypeError, match="unexpected keyword.*'stim'"):
        SITED[name](TWO, stim="EPSGpair", **INH[inh])


def test_the_bodies_check_stim_too(no_runs):
    for name in ("window", "probability_trials"):
        with pytest.raises(ValueError, match="stim.*dt_inh"):
            BODIES[name](stim="nonsense", dt_inh=-0.2)


def test_batch_reports_the_error_per_row():
    (row,) = msoaxon.batch(
        co.coincident_threshold, [MULTI], workers=1, input_node2=999
    )
    assert "input_node2" in row["error"]


def test_two_sites_with_inhibition_stay_allowed(monkeypatch):
    """dt_inh's pair enters at input_node2 too."""
    ran = []

    def edges(*_a, events, **_kw):
        ran.append(events)
        return co.WindowEdges(-0.1, 0.1, 0.0, 50.0)

    monkeypatch.setattr(co, "_window_edges", edges)
    sites = {"input_node": 2, "input_node2": 20}
    co.coincidence_window(MULTI, 0.1, dt_inh=-0.2, **sites)
    inh = synaptic.Inhibition(-0.2)
    assert ran == [synaptic.PairSource(node=2, node2=20, inh=inh)]


# which coincidence_window measures about the lowest threshold over delay
# (coincidence_window_edges) and which about delay 0 (#323)
REFERENCES = {
    "plain pair": ({}, "delay 0"),
    "bilateral pair": ({"input_node": 2, "input_node2": 20}, "delay 0"),
    "events": ({"events": PAIR}, "lowest threshold"),
    "dt_inh": (INH["dt_inh"], "lowest threshold"),
    "inh": (INH["inh"], "lowest threshold"),
}


@pytest.mark.parametrize("case", REFERENCES)
def test_which_windows_are_measured_about_the_lowest_threshold(
    case, monkeypatch
):
    """Only those about delay 0 take a threshold0."""
    kw, want = REFERENCES[case]
    about = []

    def edges(*_a, **_kw):
        about.append("lowest threshold")
        return co.WindowEdges(-0.1, 0.1, 0.0, 50.0)

    def respond(_model, _amp, delay, *_a, **_kw):
        about.append(f"delay {delay:g}")
        raise ReachedError

    monkeypatch.setattr(co, "_window_edges", edges)
    monkeypatch.setattr(co, "_respond", respond)
    if want == "delay 0":
        with pytest.raises(ReachedError):
            co.coincidence_window(MULTI, 0.1, threshold0=40.0, **kw)
    else:
        assert co.coincidence_window(MULTI, 0.1, **kw) == (0.2, 50.0)
        with pytest.raises(ValueError, match="threshold0 does not apply"):
            co.coincidence_window(MULTI, 0.1, threshold0=40.0, **kw)
    assert about == [want]
