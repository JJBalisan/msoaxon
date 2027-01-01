"""What a spike criterion is measured from belongs to the cell (#621).

A criterion is a plain number in mV. A cell's kind says what it is
measured from: the soma's voltage (Multi and Two, the papers' rule) or
the voltage that the read compartment has at the start of the run
(models._Kind.from_start). The kinds here exist only in this file: each
holds a Two or a Multi and measures from the start. The counts that the
runs are compared with are made here, from the whole voltage trace of a
run that does not stop.
"""

import dataclasses
import functools
import importlib
import inspect
import pkgutil

import numpy as np
import pytest
import test_core_input as core

import msoaxon
from msoaxon import (
    _bisect,
    _common,
    _dispatch,
    _solve,
    chains,
    coincidence,
    constants,
    models,
    multi,
    populations,
    resonance,
    somatic,
    synaptic,
    trains,
    two,
)

HEIGHT = 20.0  # [mV]: a value for these tests, not the package's
nan, inf = float("nan"), float("inf")


def from_start(run, lift=0.0):
    """A model's function whose runs measure from the start voltage.

    With a lift, the compared compartment starts that far above the
    voltage that the model gives it [mV]: above the soma's start.
    """

    @functools.wraps(run)  # a model's function, with its list of numbers
    def made(*args, **kw):
        real = _common.run_prepared

        def started(prepared, *rest, **more):
            prepared = dataclasses.replace(prepared, from_start=True)
            if lift:
                y0 = np.array(prepared.y0, dtype=float)
                y0[prepared.column] += lift
                prepared = dataclasses.replace(prepared, y0=y0)
            return real(prepared, *rest, **more)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_common, "run_prepared", started)
            return run(*args, **kw)

    return made


@dataclasses.dataclass(frozen=True)
class Started:
    """Neither a Multi nor a Two: it holds one."""

    inner: object

    def __post_init__(self):
        assert isinstance(self.inner, models.Multi | models.Two)

    @property
    def node(self):
        return self.inner.node


class StartedTwo(Started):
    pass


class StartedMulti(Started):
    pass


class _StartedKind(models._Kind):
    from_start = True
    like: str

    def event_nodes(self, given):
        return models._KINDS[self.like].event_nodes(given)

    def keywords(self, *four):
        return models._KINDS[self.like].keywords(*four)

    def resolve(self, cell, mem, seen, uncalibrated):
        inner = models._resolve(cell.inner, uncalibrated=uncalibrated)
        return inner._replace(model=self.name)


class StartedTwoKind(_StartedKind):
    name, cls, like, column = "started two", StartedTwo, "two", 1
    run = staticmethod(from_start(two.two_cpt))
    rest_warning = staticmethod(two.warn_rest)

    def event_nodes(self, given):
        return constants.N_CPT


class StartedMultiKind(_StartedKind):
    name, cls, like = "started multi", StartedMulti, "multi"
    run = staticmethod(from_start(multi.mso_axon))


@pytest.fixture(autouse=True)
def kinds(monkeypatch):
    monkeypatch.setitem(models._KINDS, "started two", StartedTwoKind())
    monkeypatch.setitem(models._KINDS, "started multi", StartedMultiKind())


CELLS = {
    "two": StartedTwo(models.Two()),
    "multi": StartedMulti(models.Multi()),
    "soma": StartedMulti(models.Multi(node=1)),  # no axon is compared
    "other start": StartedTwo(models.Two(v0=-62.0)),
}


def rises_in(v, level, rest):
    """Where v first goes above level, and again after a return under rest."""
    above = v > level
    first = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    kept = []
    for i in first:
        if not kept or (v[kept[-1] : i] < rest).any():
            kept.append(int(i))
    return kept


def site_of(cell, *stim, **kw):
    """The read compartment's whole trace, of the cell that is held."""
    t, x = msoaxon.run(cell.inner, *stim, **kw)
    return t, x[:, _dispatch.axon_column(cell)]


def test_a_decision_in_python_measures_from_the_base():
    # the site rises 22 mV above its start, and never above the soma
    t = np.array([0.0, 1.0, 2.0])
    y = np.array([[-55.0, -60.0], [-40.0, -50.0], [-30.0, -38.0]])
    found = _solve.spike_decision(t, y, 1, HEIGHT, 5.0, -60.0)
    assert found.spiked and found.peak == 22.0
    assert not _solve.spike_decision(t, y, 1, HEIGHT, 5.0).spiked
    assert _solve.spike_event(1, HEIGHT) == (1, HEIGHT)
    assert _solve.spike_event(1, HEIGHT, -60.0) != (1, HEIGHT)


def test_a_quiet_stretch_is_measured_from_the_base_too():
    # a stretch before the input, as (t, states by row): the site rises
    # 10 mV above its start and stays under the soma
    prefix = np.array([0.0, 1.0]), np.array([[-55.0, -40.0], [-60.0, -50.0]])
    assert (
        _solve._prefix_peak(prefix, _solve.spike_event(1, 8.0, -60.0), 5.0)
        == 10.0
    )
    assert _solve._crosses(prefix, _solve.spike_event(1, 8.0, -60.0), 5.0)
    assert not _solve._crosses(prefix, _solve.spike_event(1, 8.0), 5.0)


@pytest.mark.parametrize("name", CELLS)
@pytest.mark.parametrize("part", [0.5, 2.0])
def test_the_number_is_a_height_above_the_start_of_such_a_cell(name, part):
    cell = CELLS[name]
    amp = part * 3800.0  # about the rheobase by this height
    stim = ("step", 5.0, 25.0, amp, 40.0)
    col = _dispatch.axon_column(cell)
    t, v = site_of(cell, *stim)
    assert v[0] == cell.inner.v0  # the cell's own, where the run is made
    found = rises_in(v, v[0] + HEIGHT, v[0])
    assert bool(found) == (part > 1.0)
    spiked, peak = _dispatch.response(cell, *stim, factor=HEIGHT)
    assert spiked == bool(found) == _dispatch.spikes(cell, *stim, factor=HEIGHT)
    assert spiked == somatic.step_fires(cell, amp, criterion=HEIGHT)
    if not found:
        assert peak == pytest.approx((v - v[0]).max(), abs=1e-6)
        return
    # the run stops where the trace first goes above the height
    ts, xs = msoaxon.run(cell, *stim, stop_on_spike=HEIGHT)
    assert xs[-1, col] - v[0] == pytest.approx(HEIGHT, abs=1e-6)
    assert t[found[0] - 1] <= ts[-1] <= t[found[0]]


def test_a_stand_in_s_run_is_read_from_the_start_too(monkeypatch):
    cell, stim = CELLS["other start"], ("step", 5.0, 25.0, 1900.0, 40.0)
    real = _dispatch._run

    def plain(*args, **kw):  # a run's (t, x), which _dispatch then reads
        kw.pop("_decide", None)
        return real(*args, **kw)

    monkeypatch.setattr(_dispatch, "_run", plain)
    spiked, peak = _dispatch.response(cell, *stim, factor=HEIGHT)
    _, v = site_of(cell, *stim)
    assert not spiked
    assert peak == pytest.approx((v - v[0]).max(), abs=1e-6)


def test_the_same_number_means_the_soma_for_a_multi_and_a_two():
    # a step between the two rheobases: one rule has a spike, one has not
    for cell in (CELLS["two"], CELLS["multi"]):
        own = somatic.rheobase_current(cell, criterion=HEIGHT)
        held = somatic.rheobase_current(cell.inner, criterion=HEIGHT)
        assert abs(own - held) > 0.01 * held
        amp = (own + held) / 2
        assert somatic.step_fires(cell, amp, criterion=HEIGHT) is (own < amp)
        fires = somatic.step_fires(cell.inner, amp, criterion=HEIGHT)
        assert fires is (held < amp)


def lifts(cell, stim, **kw):
    """Whether a run lifts the read compartment HEIGHT above its start."""
    _, v = site_of(cell, *stim, **kw)
    return bool((v - v[0]).max() > HEIGHT)


@pytest.mark.parametrize("name", CELLS)
def test_a_search_finds_the_step_that_lifts_the_site_by_the_number(name):
    cell = CELLS[name]
    amp = somatic.rheobase_current(cell, criterion=HEIGHT)
    assert 0 < amp < inf
    step = ("step", somatic.START, somatic.STOP)
    assert not lifts(cell, (*step, 0.99 * amp, somatic.T_END))
    assert lifts(cell, (*step, 1.01 * amp, somatic.T_END))


PAIR = (
    synaptic.Event(5.0, 1, 1.0, (0.1, 0.2), 0.0),
    synaptic.Event(5.1, 1, 1.0, (0.1, 0.2), 0.0),
)


@pytest.mark.parametrize("name", ["two", "soma"])
def test_the_searches_and_trials_of_events_measure_likewise(name):
    # a tuple of events: the search that runs in Python
    cell = CELLS[name]
    amp = coincidence.coincident_threshold(cell, events=PAIR, criterion=HEIGHT)
    assert 0 < amp < inf
    for part, fires in ((0.98, False), (1.02, True)):
        syn = synaptic.SynParams(t_end=coincidence.T_END, events=PAIR)
        run = ("Events", 0.0, 0.0, part * amp, coincidence.T_END)
        assert lifts(cell, run, syn=syn) is fires
        scaled = [dataclasses.replace(e, g=part * amp) for e in PAIR]
        hits = coincidence.spiking_trials(
            cell, [scaled], criterion=HEIGHT, workers=1
        )
        assert hits.tolist() == [fires]
    assert somatic.rheobase_current(
        cell, events=PAIR, criterion=HEIGHT
    ) < somatic.rheobase_current(cell, criterion=HEIGHT)


FIBRES = trains.Train("a", "fibres", (5.0, 5.2, 12.0))


def test_a_chain_gives_the_times_of_the_height():
    cell = CELLS["other start"]
    link = [chains.Link("a", "c", delay=1.0, strength=60.0)]
    run = chains.Chain({"a": FIBRES, "c": cell}, link).run(
        20.0, criterion=HEIGHT
    )["c"]
    v = run.x[:, _dispatch.axon_column(cell)]
    found = rises_in(v, v[0] + HEIGHT, v[0])
    assert found and len(run.train.times_ms) == len(found)
    for time, i in zip(run.train.times_ms, found, strict=True):
        assert run.t[i - 1] <= time <= run.t[i]
    # the cell that is held: the same run, read against the soma
    held = chains.Chain({"a": FIBRES, "c": cell.inner}, link).run(
        20.0, criterion=HEIGHT
    )["c"]
    assert np.array_equal(held.x, run.x)
    assert held.train.times_ms != run.train.times_ms


def test_the_settled_stop_is_the_soma_s_alone():
    with pytest.raises(ValueError, match="compares the axon with the soma"):
        msoaxon.run(
            *(CELLS["two"], "step", 5.0, 25.0, 3000.0, 40.0),
            stop_on_spike=HEIGHT,
            stop_when_settled=True,
        )


def test_a_multi_read_at_its_soma_still_has_no_spike_test():
    with pytest.raises(ValueError, match=r"^Multi\(node=1\) has no spike te"):
        somatic.step_fires(models.Multi(node=1), 3000.0)


def test_the_extension_refuses_a_base_that_is_no_voltage():
    rhs, y0 = core._two_rhs()
    it = rhs.integrator()
    for base in (nan, inf, -inf):
        with pytest.raises(ValueError, match="^the spike base must be finite"):
            it.run_segments(y0, core.EDGES, **core.TOLS, spike=(1, 20.0, base))
    it.run_segments(y0, core.EDGES, **core.TOLS, spike=(1, 20.0, -68.0))


def test_the_extension_refuses_a_base_with_a_settled_stop_everywhere():
    spike, tols = (1, 20.0, -68.0), tuple(core.TOLS.values())
    rhs, y0 = core._two_rhs()
    quiet = core._two_rhs("none", start=0.0)[0].integrator()
    table = ([5.0], [0], [1.0], [0.1], [0.2], [1.0], [0.0])
    calls = {
        "run_segments": lambda settled: rhs.integrator().run_segments(
            y0, core.EDGES, *tols, spike, (5.0, 1, 10.0) if settled else None
        ),
        "delay_crossing": lambda settled: rhs.integrator().delay_crossing(
            y0, (0.0, 8.0), *tols, spike, settled, 5.0, (0.1, 0.2),
            -inf, 1.0, 0.01,
        ),
        "pair_trials": lambda settled: (
            core._two_rhs("EPSGpair")[0]
            .integrator()
            .pair_trials(
                y0, 8.0, *tols, spike, settled, (0.1, 0.2),
                [(30.0, 5.0, 5.2)], quiet,
            )
        ),
        "event_trials": lambda settled: (
            core._events_rhs(1)[0]
            .integrator()
            .event_trials(quiet, b"k", y0, 8.0, *tols, spike, settled, [table])
        ),
    }  # fmt: skip
    for name, call in calls.items():
        with pytest.raises(ValueError, match="with no settled stop"):
            call(True)
        if name != "delay_crossing":  # (its own arguments are not a search's)
            call(False)


# A cell that is not at rest drifts from its start voltage with no input.
# (v0 [mV], criterion [mV], whether the drift alone crosses it): measured,
# and checked against the whole trace in the test below.
DRIFTS = [
    (-80.0, 5.0, True),
    (-80.0, 10.0, True),
    (-80.0, 20.0, False),
    (-75.0, 5.0, True),
]
DRIFT_TEXT = "drifts above the criterion from its start voltage"
SMALL = 1e-6  # [nS]: an input that changes nothing


def drifting(v0):
    return StartedMulti(models.Multi(v0=v0))


def drift_of(cell, level):
    """When the quiet cell first stands `level` above its start, or None."""
    step = ("step", somatic.START, somatic.STOP, 0.0, somatic.T_END)
    t, v = site_of(cell, *step)
    above = np.flatnonzero(v - v[0] >= level)
    return float(t[above[0]]) if above.size else None


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize(("v0", "level", "crosses"), DRIFTS)
def test_a_drift_above_the_criterion_stops_a_run_and_is_in_a_step_s_peak(
    v0, level, crosses
):
    cell = drifting(v0)
    at = drift_of(cell, level)
    assert (at is not None) is crosses
    step = ("step", somatic.START, somatic.STOP, 0.0, somatic.T_END)
    t, _ = msoaxon.run(cell, *step, stop_on_spike=level)
    if crosses:
        assert at < somatic.START  # before the input would start
        assert t[-1] == pytest.approx(at, abs=0.05)
    else:
        assert t[-1] == somatic.T_END
    # a one-run protocol watches from the step's start: the drift before
    # it is in the peak, and not in spiked (#280)
    for amp in (0.0, SMALL):
        assert somatic.step_fires(cell, amp, criterion=level) is False
        found = somatic.step_response(cell, amp, criterion=level)
        assert found.spiked is False
        assert (found.peak >= level) is crosses


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize("events", [None, PAIR], ids=["rust", "python"])
@pytest.mark.parametrize(("v0", "level", "crosses"), DRIFTS)
def test_the_searches_end_at_a_drift_above_the_criterion(
    v0, level, crosses, events
):
    cell = drifting(v0)
    more = {} if events is None else {"events": events}
    searches = (somatic.rheobase_current, coincidence.coincident_threshold)
    for search in searches:
        if crosses:
            with pytest.raises(
                msoaxon.FiresWithoutInputError, match=DRIFT_TEXT
            ) as e:
                search(cell, criterion=level, **more)
            assert "at its rest" in str(e.value)
        else:
            assert 0 < search(cell, criterion=level, **more) < inf
    if crosses:
        return
    # the value found is the input that lifts the site by the number
    amp = somatic.rheobase_current(cell, criterion=level)
    for part, fires in ((0.99, False), (1.01, True)):
        step = ("step", somatic.START, somatic.STOP, part * amp)
        _, v = site_of(cell, *step, somatic.T_END)
        assert bool((v - v[0]).max() > level) is fires


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize("events", [None, PAIR], ids=["pair", "events"])
@pytest.mark.parametrize(("v0", "level", "crosses"), DRIFTS)
def test_every_trial_of_a_cell_that_drifts_above_the_criterion_fires(
    v0, level, crosses, events
):
    cell = drifting(v0)
    more = {} if events is None else {"events": events}
    delays = [0.0, 0.3] if events is None else [0.0]  # fixed events: no delay
    found = coincidence.spike_probability(
        cell, delays, SMALL, n_trials=3, criterion=level, workers=1, **more
    )
    assert found.tolist() == [float(crosses)] * len(delays)


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
@pytest.mark.parametrize(("v0", "level", "crosses"), DRIFTS)
def test_the_trials_of_given_events_count_the_drift_too(v0, level, crosses):
    cell = drifting(v0)
    quiet = [dataclasses.replace(e, g=SMALL) for e in PAIR]
    hits = coincidence.spiking_trials(
        cell, [quiet, quiet], criterion=level, workers=1
    )
    assert hits.tolist() == [crosses] * 2


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
def test_the_papers_rule_does_not_look_before_the_input():
    # as it was before #621: with no base, a run stops where axon - soma
    # drifts past a small criterion, and a deciding run does not look there
    cell = models.Multi(v0=-80.0)
    step = ("step", somatic.START, somatic.STOP, 0.0, somatic.T_END)
    t, x = msoaxon.run(cell, *step)
    early = float((x[:, 2] - x[:, 0])[t <= somatic.START].max())
    assert early > 0.01
    level = early / 2
    stopped, _ = msoaxon.run(cell, *step, stop_on_spike=level)
    assert stopped[-1] < somatic.START
    assert not somatic.step_fires(cell, 0.0, criterion=level)
    assert 0 < somatic.rheobase_current(cell, criterion=level) < inf


# Every protocol that decides on a spike, walked with a cell that is read
# at its soma and measures from its start. Code that subtracts the soma
# from the read compartment reads nothing but zeros of such a cell: a
# height of 0, no spike, a threshold of inf. Each entry returns a number
# that is finite and above zero only if the protocol saw the cell fire.
HALF = coincidence.Relative(0.5)
SOURCE = synaptic.PairSource()
STRONG = 20000.0  # [pA]: a step that fires the cell


def _fires(found):
    return float(np.mean(np.asarray(found, dtype=float)))


def _chain_spikes(cell):
    link = chains.Link("a", "c", delay=1.0, strength=400.0)
    run = chains.Chain({"a": FIBRES, "c": cell}, [link]).run(20.0)
    return float(len(run["c"].train.times_ms))


def _population_spikes(cell):
    link = chains.Link("a", "c", delay=1.0, strength=400.0)
    rates = populations.Population(
        {"c": cell}, {"c": "left"}, [FIBRES], [link]
    ).run(20.0, workers=1)
    return float(len(rates.spikes[0].times_ms))


WALK = {
    "somatic.step_fires": lambda c: _fires(
        somatic.step_fires(c, STRONG, criterion=HALF)
    ),
    "somatic.step_response": lambda c: _fires(
        somatic.step_response(c, STRONG, criterion=HALF).spiked
    ),
    "somatic.rheobase_current": lambda c: somatic.rheobase_current(
        c, criterion=HALF
    ),
    "somatic.ap_amplitude": lambda c: _fires(
        somatic.ap_amplitude(c, STRONG, criterion=HALF).fired
    ),
    "coincidence.axon_spike_height": coincidence.axon_spike_height,
    "coincidence.spike_criterion": lambda c: coincidence.spike_criterion(
        c, HALF
    ),
    "coincidence.coincident_threshold": lambda c: (
        coincidence.coincident_threshold(c, 0.1, criterion=HALF)
    ),
    "coincidence.coincident_threshold_curve": lambda c: _fires(
        coincidence.coincident_threshold_curve(
            c, [0.0, 0.2], criterion=HALF, workers=1
        )
    ),
    "coincidence.coincidence_window": lambda c: (
        coincidence.coincidence_window(c, 0.1, criterion=HALF).width
    ),
    "coincidence.lowest_threshold": lambda c: (
        coincidence.lowest_threshold(
            c, events=SOURCE, criterion=HALF, delay_tol=0.05
        ).threshold
    ),
    "coincidence.coincidence_window_edges": lambda c: (
        coincidence.coincidence_window_edges(
            c, 0.1, events=SOURCE, criterion=HALF
        ).width
    ),
    "coincidence.spike_probability": lambda c: _fires(
        coincidence.spike_probability(
            c, [0.0], 400.0, n_trials=2, criterion=HALF, workers=1
        )
    ),
    "coincidence.spiking_trials": lambda c: _fires(
        coincidence.spiking_trials(
            c,
            [[dataclasses.replace(e, g=400.0) for e in PAIR]],
            criterion=HALF,
            workers=1,
        )
    ),
    "coincidence.bilateral_spike_probability": lambda c: _fires(
        coincidence.bilateral_spike_probability(
            c, [0.0], n_trials=2, criterion=HALF, workers=1, g=400.0
        )
    ),
    "coincidence.fibre_window": lambda c: _fires(
        coincidence.fibre_window(
            c, [0.0], n_trials=2, repeats=1, workers=1, g=400.0
        ).probability
    ),
    "coincidence.itd_tuning": lambda c: _fires(
        coincidence.itd_tuning(c, [0.0], n_trials=2, g=40.0).probability
    ),
    "coincidence.prepulse_coincident_thresholds": lambda c: _fires(
        coincidence.prepulse_coincident_thresholds(
            c, (-1.0,), criterion=HALF, workers=1
        ).thresholds
    ),
    "resonance.sine_threshold_current": lambda c: (
        resonance.sine_threshold_current(c, 300.0)
    ),
    "resonance.epsg_train_threshold_conductance": lambda c: (
        resonance.epsg_train_threshold_conductance(c, 300.0)
    ),
    "resonance.spike_resonance_scan": lambda c: _fires(
        resonance.spike_resonance_scan(
            c, freqs=(200.0, 300.0, 400.0), workers=1, n_fine=3
        ).thresholds
    ),
    "resonance.epsg_resonance_scan": lambda c: _fires(
        resonance.epsg_resonance_scan(
            c, freqs=(200.0, 300.0, 400.0), workers=1, n_fine=3
        ).thresholds
    ),
    "chains.Chain": _chain_spikes,
}
# a Population takes a third kind once batch asks the kind (#622): it is
# walked there, with a general cell
LATER = {"populations.Population": _population_spikes}
# these take a cell and decide on no spike by a criterion: they read the
# soma's voltage itself, hand the cell on, or are not for such a cell
NO_CRITERION = {
    "msoaxon.run",
    "msoaxon.batch",
    "msoaxon.batch_part",
    "coincidence.calibrated_gna2",
    "initiation.initiation_fractions",
    "measure.passive_response",
    "measure.train_resistance",
    "resonance.soma_impedance",
    "resonance.subthreshold_resonance_scan",
    "resonance.best_frequency",
}


def test_the_walk_names_every_public_function_that_takes_a_cell():
    found = set()
    # every public module of the package, found here and not listed
    modules = [msoaxon] + [
        importlib.import_module(f"msoaxon.{info.name}")
        for info in pkgutil.iter_modules(msoaxon.__path__)
        if not info.name.startswith("_")
    ]
    assert len(modules) > 6
    for module in modules:
        short = module.__name__.rpartition(".")[2]
        for name, fn in vars(module).items():
            takes = inspect.isfunction(fn) or inspect.isclass(fn)
            if name.startswith("_") or not takes:
                continue
            if module is not msoaxon and fn.__module__ != module.__name__:
                continue
            try:
                parameters = set(inspect.signature(fn).parameters)
            except (TypeError, ValueError):  # a class with no signature
                continue
            if {"cell", "cells"} & parameters:
                found.add(f"{short}.{name}")
    assert found == set(WALK) | set(LATER) | NO_CRITERION


@pytest.mark.filterwarnings("ignore::msoaxon.StimulusWarning")
@pytest.mark.parametrize("name", WALK)
def test_a_protocol_sees_a_cell_fire_that_is_read_at_its_soma(name):
    found = WALK[name](CELLS["soma"])
    assert 0 < found < inf, name


# A cell whose compartments start at different voltages: the base is the
# read compartment's start, not the soma's.
LIFT = 4.0  # [mV]


class Lifted(Started):
    pass


class LiftedKind(_StartedKind):
    name, cls, like, column = "lifted two", Lifted, "two", 1
    run = staticmethod(from_start(two.two_cpt, LIFT))
    rest_warning = staticmethod(two.warn_rest)

    def event_nodes(self, given):
        return constants.N_CPT


@pytest.fixture
def lifted(monkeypatch):
    monkeypatch.setitem(models._KINDS, "lifted two", LiftedKind())
    return Lifted(models.Two())


def own_site(cell, *stim, **kw):
    """The read compartment's whole trace, of the cell's own run."""
    t, x = msoaxon.run(cell, *stim, **kw)
    assert x[0, 1] - x[0, 0] == LIFT
    return t, x[:, 1]


@pytest.mark.parametrize("stand_in", [False, True])
def test_the_base_is_the_read_compartment_s_start_not_the_soma_s(
    lifted, monkeypatch, stand_in
):
    # a height that the cell reaches without a spike, so that the step
    # found depends on the base
    low = 6.0
    amp = somatic.rheobase_current(lifted, criterion=low)
    assert 0 < amp < inf
    if stand_in:
        real = _dispatch._run

        def plain(*args, **kw):  # a run's (t, x), which _dispatch reads
            kw.pop("_decide", None)
            return real(*args, **kw)

        monkeypatch.setattr(_dispatch, "_run", plain)
    for part, fires in ((0.99, False), (1.01, True)):
        stim = ("step", somatic.START, somatic.STOP, part * amp, somatic.T_END)
        _, v = own_site(lifted, *stim)
        rise = float((v - v[0]).max())
        # the soma's start as the base would add LIFT to this rise
        assert (rise > low) is fires
        assert abs(rise - low) < LIFT / 2
        spiked, peak = _dispatch.response(lifted, *stim, factor=low)
        assert spiked is fires
        if not fires:
            assert peak == pytest.approx(rise, abs=1e-6)


def test_a_chain_s_times_are_above_the_read_compartment_s_start(lifted):
    link = [chains.Link("a", "c", delay=1.0, strength=60.0)]
    run = chains.Chain({"a": FIBRES, "c": lifted}, link).run(
        20.0, criterion=HEIGHT
    )["c"]
    v = run.x[:, 1]
    assert v[0] - run.x[0, 0] == LIFT
    found = rises_in(v, v[0] + HEIGHT, v[0])
    assert found and len(run.train.times_ms) == len(found)
    for time, i in zip(run.train.times_ms, found, strict=True):
        assert run.t[i - 1] <= time <= run.t[i]
        # where the trace stands HEIGHT above the compartment's own start
        at = np.interp(time, run.t, v) - v[0]
        assert at == pytest.approx(HEIGHT, abs=0.5)


def test_the_drift_s_error_says_where_and_how_far():
    _bisect.check_drift(5.0, 9.99, 10.0)  # under the criterion: nothing
    _bisect.check_drift(5.0, nan, 10.0)
    with pytest.raises(msoaxon.FiresWithoutInputError) as e:
        _bisect.check_drift(5.0, 10.0, 10.0)  # at the criterion: a spike
    assert "before the input starts, at t = 5 ms," in str(e.value)
    assert "up to 10 mV above" in str(e.value)
    assert "the criterion is 10 mV" in str(e.value)
    with pytest.raises(msoaxon.FiresWithoutInputError) as e:
        _bisect.check_drift(110.0, 12.5, 10.0, no_input=True)
    assert "with no input, by t = 110 ms," in str(e.value)
    assert "before the input starts" not in str(e.value)


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
def test_a_drift_after_an_event_of_no_conductance_ends_a_search_too():
    # the first event listed has no conductance, so the stretch that all
    # probes share ends there; the drift crosses later, before the input
    cell, level = drifting(-80.0), 5.0
    at = drift_of(cell, level)
    events = (
        synaptic.Event(at / 2, 1, 0.0, (0.1, 0.2), 0.0),
        synaptic.Event(5.0, 1, 1.0, (0.1, 0.2), 0.0),
    )
    for search in (somatic.rheobase_current, coincidence.coincident_threshold):
        with pytest.raises(msoaxon.FiresWithoutInputError, match=DRIFT_TEXT):
            search(cell, events=events, criterion=level)


@pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
def test_a_spike_s_amplitude_is_not_read_from_a_drift():
    # the drift reaches the criterion 0.3 ms into the run, before the step
    cell, level = drifting(-80.0), 5.0
    assert drift_of(cell, level) < somatic.START - 2.0
    with pytest.raises(msoaxon.FiresWithoutInputError, match=DRIFT_TEXT):
        somatic.ap_amplitude(cell, STRONG, criterion=level)
    # above every drift, the step's own spike is read
    assert somatic.ap_amplitude(cell, STRONG, criterion=30.0).t_spike > 5.0


def test_nor_from_a_crossing_in_the_last_ms_before_the_step(monkeypatch):
    # no cell of these tests crosses that late with no input, so the
    # first run's answer is put in its place: a stop at 4 ms, where the
    # second run would have samples after the step's start to read
    cell, real = CELLS["multi"], _dispatch._run

    def early(*args, **kw):
        if kw.get("_decide") or args[0].kw.get("_decide"):
            return _solve.Decision(True, HEIGHT, 4.0)
        return real(*args, **kw)

    monkeypatch.setattr(_dispatch, "_run", early)
    with pytest.raises(msoaxon.FiresWithoutInputError, match=DRIFT_TEXT):
        somatic.ap_amplitude(cell, STRONG, criterion=HEIGHT)
    # the papers' rule reads what it read: its first run does not look
    # before the step, so a stop there is not a drift to report
    spike = somatic.ap_amplitude(cell.inner, STRONG, criterion=HEIGHT)
    assert spike.t_spike < somatic.START
