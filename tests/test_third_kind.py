"""A third kind of cell runs on the path of Multi and Two (#619).

The runs ask a cell's kind (models._Kind), not its class. The kind here
exists only in this file: a cell that holds a Two and forwards to it. It
is put among the kinds for one test at a time, and nothing in the package
knows it. Every result is compared with the Two's own, so no number is
written down here.
"""

import dataclasses
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    _dispatch,
    _solve,
    chains,
    coincidence,
    constants,
    initiation,
    measure,
    models,
    multi,
    populations,
    resonance,
    somatic,
    synaptic,
    trains,
    two,
)

STEP = ("step", 5.0, 10.0, 3000.0, 20.0)  # far above a Two's rheobase
EVENTS = (
    synaptic.Event(5.0, 1, 30.0, (0.1, 0.2), 0.0),
    synaptic.Event(5.3, 1, 30.0, (0.1, 0.2), 0.0),
)


@dataclasses.dataclass(frozen=True)
class Wrapped:
    """Neither a Multi nor a Two: it holds a Two."""

    inner: models.Two = models.Two()

    def __post_init__(self):
        if not isinstance(self.inner, models.Two):
            raise TypeError(f"inner must be a Two, got {self.inner!r}")


class WrappedKind(models._Kind):
    name = "wrapped"
    cls = Wrapped
    run = staticmethod(two.two_cpt)
    column = 1
    rest_warning = staticmethod(two.warn_rest)

    def event_nodes(self, given):
        return constants.N_CPT

    def keywords(self, *four):
        return models._KINDS["two"].keywords(*four)

    def resolve(self, cell, mem, seen, uncalibrated):
        inner = models._resolve(cell.inner, uncalibrated=uncalibrated)
        return inner._replace(model=self.name)


@pytest.fixture
def wrapped(monkeypatch):
    monkeypatch.setitem(models._KINDS, "wrapped", WrappedKind())
    return Wrapped(models.Two(v0=-60.0, node=5, params={"r1": 9.0}))


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_the_package_does_not_know_the_kind():
    assert "wrapped" not in models._KINDS
    with pytest.raises(
        TypeError, match="cell must be a Multi, a Two or a Cell"
    ):
        msoaxon.run(Wrapped(), *STEP)


def test_a_run_is_the_two_s_run_bit_for_bit(wrapped, monkeypatch):
    models_run = []
    simulate = _dispatch._simulate

    def spy(model, *args, **kw):
        models_run.append(model)
        return simulate(model, *args, **kw)

    monkeypatch.setattr(_dispatch, "_simulate", spy)
    syn = synaptic.SynParams(t_end=20.0, events=EVENTS)
    for stim in (STEP, ("ramp", 5.0, 8.0, 900.0, 20.0)):
        assert same(
            msoaxon.run(wrapped, *stim), msoaxon.run(wrapped.inner, *stim)
        )
    events = ("Events", 0.0, 0.0, 1.0, 20.0)
    assert same(
        msoaxon.run(wrapped, *events, syn=syn),
        msoaxon.run(wrapped.inner, *events, syn=syn),
    )
    assert models_run == ["wrapped", "two"] * 3


def test_the_spike_tests_and_the_readout_are_the_two_s(wrapped):
    assert models._kind(wrapped) == "wrapped"
    assert _dispatch.axon_column(wrapped) == _dispatch.axon_column(
        wrapped.inner
    )
    _dispatch.check_spike_site(wrapped)
    for fn in (_dispatch.spikes, _dispatch.response):
        assert fn(wrapped, *STEP, factor=10.0) == fn(
            wrapped.inner, *STEP, factor=10.0
        )
    limits = (2000.0, 1e6, 1e-4)
    ours = _dispatch.search(wrapped, *STEP, factor=10.0)
    theirs = _dispatch.search(wrapped.inner, *STEP, factor=10.0)
    assert ours(*limits) == theirs(*limits)
    lists = [EVENTS, EVENTS[:1]]
    assert _dispatch.event_trials(wrapped, EVENTS, 20.0, factor=10.0)(
        lists
    ) == _dispatch.event_trials(wrapped.inner, EVENTS, 20.0, factor=10.0)(lists)


def test_a_threshold_search_is_the_two_s(wrapped):
    assert somatic.rheobase_current(wrapped) == somatic.rheobase_current(
        wrapped.inner
    )


def test_it_shares_the_two_s_stretch_before_the_input(wrapped):
    # the key of that stretch is the model's, whatever the cell's class
    ramp = ("ramp", 5.0, 8.0, 900.0, 20.0)
    _solve.clear_quiet_cache()
    msoaxon.run(wrapped.inner, *ramp)
    kept = _solve.quiet_cache_len()
    assert kept > 0
    msoaxon.run(wrapped, *ramp)
    assert _solve.quiet_cache_len() == kept


@pytest.mark.parametrize(
    "keyword",
    [
        {"mem": multi.membrane(-68.0)},
        {"morph": multi.LUMPED},
        {"input_node2": 2},
        {"input_scaling": "none"},
    ],
)
def test_what_its_kind_does_not_take_is_refused_as_a_two_refuses_it(
    wrapped, keyword
):
    errors = []
    for cell in (wrapped, wrapped.inner):
        with pytest.raises(
            ValueError, match="multi-compartment|Multi only"
        ) as e:
            msoaxon.run(cell, *STEP, **keyword)
        errors.append(str(e.value))
    assert errors[0] == errors[1]


def test_a_cell_changed_behind_its_class_is_checked_at_its_use(wrapped):
    object.__setattr__(wrapped, "inner", "no cell")
    with pytest.raises(TypeError, match="inner must be a Two"):
        msoaxon.run(wrapped, *STEP)


def test_what_reaches_a_worker_names_the_kind(wrapped):
    resolved = models._resolve(wrapped)
    assert resolved == models._resolve(wrapped.inner)._replace(model="wrapped")
    assert pickle.loads(pickle.dumps(resolved)) == resolved  # noqa: S301


# What a kind lacks, a protocol says in words before any run (#620)

RUNS = []


def counted(*args, **kw):
    RUNS.append(args[0])
    return two.two_cpt(*args, **kw)


class NoAxonKind(WrappedKind):
    """Nothing to compare with the soma, no axon, no gNa2."""

    name = "no axon"  # its own: what is kept for a cell is kept by name
    run = staticmethod(counted)
    lacks = {
        models._SPIKE_TEST: "a Wrapped has no spike test: it has no axon",
        models._AXON: "{fn} needs an axon, and {cell!r} has none",
        models._GNA2: "{fn} needs a gNa2, and a Wrapped has none",
    }

    def rests(self, v0, kw):
        return True


class OneSiteKind(WrappedKind):
    """One input site of the plain pair."""

    name = "one site"
    run = staticmethod(counted)
    lacks = {models._SECOND_SITE: "a Wrapped has one input site"}

    def keywords(self, mem, morph, input_node2, input_scaling):
        # says nothing of a second site itself: `lacks` is enough
        return super().keywords(mem, morph, None, input_scaling)


@pytest.fixture
def kind_of(monkeypatch):
    def put(kind):
        monkeypatch.setitem(models._KINDS, kind.name, kind())
        RUNS.clear()
        return Wrapped(models.Two(v0=-60.0, node=5, params={"r1": 9.0}))

    return put


REL = coincidence.Relative(0.5)
PAIR = synaptic.PairSource()
THRESHOLDS = {
    "pair": lambda c: coincidence.coincident_threshold(c, 0.1),
    "relative": lambda c: coincidence.coincident_threshold(
        c, 0.0, criterion=REL
    ),
    "window": lambda c: coincidence.coincidence_window(c, 0.2),
    "height": coincidence.axon_spike_height,
    "criterion": lambda c: coincidence.spike_criterion(c, REL),
    "trials": lambda c: coincidence.spiking_trials(c, [EVENTS], workers=1),
    "fires": lambda c: somatic.step_fires(c, 3000.0),
    "rheobase": somatic.rheobase_current,
    "amplitude": lambda c: somatic.ap_amplitude(c, 3000.0),
    "sine": lambda c: resonance.sine_threshold_current(c, 300.0, dur=20.0),
}


@pytest.mark.parametrize("name", THRESHOLDS)
def test_a_kind_with_no_spike_test_gives_its_reason_before_any_run(
    kind_of, name
):
    cell = kind_of(NoAxonKind)
    with pytest.raises(ValueError, match="^a Wrapped has no spike test: it"):
        THRESHOLDS[name](cell)
    assert RUNS == []


def test_a_kind_with_no_axon_has_no_initiation_site(kind_of):
    cell = kind_of(NoAxonKind)
    with pytest.raises(TypeError) as e:
        initiation.initiation_fractions(cell)
    assert str(e.value) == (
        f"initiation_fractions needs an axon, and {cell!r} has none"
    )
    assert RUNS == []


def test_a_kind_with_no_gna2_has_none_to_calibrate(kind_of):
    cell = kind_of(NoAxonKind)
    with pytest.raises(TypeError, match="^calibrated_gna2 needs a gNa2, and"):
        coincidence.calibrated_gna2(cell, 30.0)
    assert RUNS == []


def test_what_reads_the_soma_alone_still_answers(kind_of):
    cell = kind_of(NoAxonKind)
    for fn in (
        lambda c: measure.passive_response(c, n_grid=2001),
        lambda c: resonance.soma_impedance(c, 300.0, cycles=3),
        lambda c: measure.train_resistance(c, n=3),
    ):
        assert fn(cell) == fn(cell.inner)
    assert RUNS


@pytest.mark.parametrize(
    "more",
    [
        {},
        {"criterion": REL},
        {"criterion": REL, "events": PAIR},
    ],
)
def test_a_kind_with_one_input_site_refuses_a_second_before_any_run(
    kind_of, more
):
    cell = kind_of(OneSiteKind)
    with pytest.raises(ValueError, match="^a Wrapped has one input site$"):
        coincidence.coincident_threshold(cell, 0.0, input_node2=2, **more)
    assert RUNS == []


def test_a_kind_with_one_input_site_answers_at_that_site(kind_of):
    cell = kind_of(OneSiteKind)
    for more in ({}, {"criterion": REL, "events": PAIR}):
        assert coincidence.coincident_threshold(
            cell, 0.0, **more
        ) == coincidence.coincident_threshold(cell.inner, 0.0, **more)
    assert RUNS


def test_a_kind_that_says_no_more_is_named_by_its_class(wrapped):
    assert _dispatch.describe(wrapped, x=1) == (
        "Wrapped(v0=-60.0, node=5), model_type='active-full', tol=1e-08, "
        "r1=9.0, x=1"
    )


def test_the_voltage_before_a_step_is_read_where_the_kind_says(kind_of):
    t = np.array([0.0, somatic.START, 20.0])
    x = np.array([[-61.0], [-62.0], [-63.0]])
    moving = models._resolve(kind_of(WrappedKind))  # the kind says nothing
    assert somatic._rest(moving, t, x) == -62.0
    kind_of(NoAxonKind)
    still = moving._replace(model=NoAxonKind.name)
    assert somatic._rest(still, t, x) == -60.0


def test_an_event_enters_where_the_kind_says(kind_of):
    class FarKind(WrappedKind):
        def site(self, node):
            return node + 10

    kind_of(FarKind)
    events = [dataclasses.replace(EVENTS[0], node=3)]
    assert coincidence._events_pair(events, "wrapped")[1:] == (13, None)
    assert coincidence._events_pair(events, "two")[1:] == (2, None)
    assert coincidence._events_pair(events, "multi")[1:] == (3, None)


# The second review of #620: what each cell is asked, and how often


def test_a_cell_that_is_no_two_is_read_once_to_say_so():
    fields = sorted(f.name for f in dataclasses.fields(models.Multi))
    reads = []

    class Tracked(models.Multi):
        def __getattribute__(self, name):
            if name in fields:
                reads.append(name)
            return super().__getattribute__(name)

    cell = Tracked()
    reads.clear()  # what making it read is not the call's
    with pytest.raises(TypeError, match="^calibrated_gna2 needs a Two, got"):
        coincidence.calibrated_gna2(cell, 30.0)
    assert sorted(reads) == fields  # each once, for the message


class CountedKind(WrappedKind):
    """Lacks nothing, and its runs are counted."""

    name = "counted"
    run = staticmethod(counted)


class NoTestKind(WrappedKind):
    """A gNa2, and nothing to compare with the soma."""

    name = "no test"
    run = staticmethod(counted)
    lacks = {models._SPIKE_TEST: "a Wrapped has no spike test"}


def test_a_kind_with_a_gna2_is_calibrated_by_its_own_runs(kind_of, monkeypatch):
    cell = kind_of(CountedKind)
    theirs = coincidence.calibrated_gna2(cell.inner, 30.0, samples=3)
    assert RUNS == []  # a Two's runs are the Two's
    shown = []
    monkeypatch.setattr(Wrapped, "__repr__", lambda self: shown.append(1) or "")
    assert coincidence.calibrated_gna2(cell, 30.0, samples=3) == theirs
    assert RUNS
    assert shown == []  # no message, so no text of the cell


def test_a_gna2_with_no_spike_test_gives_the_reason_before_any_run(kind_of):
    cell = kind_of(NoTestKind)
    with pytest.raises(ValueError, match="^a Wrapped has no spike test$"):
        coincidence.calibrated_gna2(cell, 30.0, samples=3)
    assert RUNS == []


SECOND = {
    "run": lambda c: msoaxon.run(c, *STEP, input_node2=2),
    "threshold": lambda c: coincidence.coincident_threshold(
        c, 0.0, input_node2=2
    ),
    "curve": lambda c: coincidence.coincident_threshold_curve(
        c, [0.0, 0.1], workers=1, input_node2=2
    ),
    "window": lambda c: coincidence.coincidence_window(c, 0.2, input_node2=2),
    "height": lambda c: coincidence.axon_spike_height(c, input_node2=2),
    "criterion": lambda c: coincidence.spike_criterion(c, REL, input_node2=2),
    "probability": lambda c: coincidence.spike_probability(
        c, [0.0], 60.0, n_trials=2, workers=1, input_node2=2
    ),
}


@pytest.mark.parametrize("name", SECOND)
def test_every_second_site_of_a_one_site_kind_is_refused_before_any_run(
    kind_of, name
):
    cell = kind_of(OneSiteKind)
    with pytest.raises(ValueError, match="^a Wrapped has one input site$"):
        SECOND[name](cell)
    assert RUNS == []


# Each of #620's hooks, with a kind that answers otherwise than a Two
# (B-F4). One kind in a test: the first of a class is the cell's.


class ShownKind(WrappedKind):
    name = "shown"

    def described(self, cell, kw):
        return ["inner=a Two"], {"tol": kw["tol"]}


class FewKind(WrappedKind):
    name = "few"

    def event_nodes(self, given):
        return 2


class ShortKind(CountedKind):
    name = "short"
    lacks = {models._AXON: "{fn} needs an axon"}


class SilentKind(CountedKind):
    name = "silent"
    silent_events = True


class FarKind(WrappedKind):
    name = "far"

    def site(self, node):
        return node + 10


FIBRES = trains.Train("a", "fibres", (5.0, 5.2))


def chain(cell, site=1):
    link = chains.Link("a", "c", delay=1.0, strength=60.0, site=site)
    return chains.Chain({"a": FIBRES, "c": cell}, [link])


def population(cell):
    return populations.Population(
        {"c": cell, "d": cell},
        {"c": "left", "d": "right"},
        [FIBRES],
        [
            chains.Link("a", "c", delay=1.0, strength=60.0),
            chains.Link("a", "d", delay=1.0, strength=20.0),
        ],
    )


def test_a_kind_says_what_is_shown_of_its_cell(kind_of):
    assert _dispatch.describe(kind_of(ShownKind), x=1) == (
        "Wrapped(v0=-60.0, node=5, inner=a Two), tol=1e-08, x=1"
    )


def test_a_chain_and_a_population_take_a_cell_of_the_kind(kind_of):
    cell = kind_of(CountedKind)
    ours, theirs = chain(cell).run(20.0)["c"], chain(cell.inner).run(20.0)["c"]
    assert same((ours.t, ours.x), (theirs.t, theirs.x))
    assert ours.train == theirs.train
    assert RUNS
    # its run is a row of msoaxon.batch, which asks the class until #622
    assert population(cell).cells == {"c": cell, "d": cell}


def test_a_link_enters_where_the_kind_takes_an_event(kind_of):
    cell = kind_of(FewKind)
    chain(cell, site=2)
    with pytest.raises(ValueError, match="takes an event at 1 to 2$"):
        chain(cell, site=3)


@pytest.mark.parametrize(("kind", "more"), [(CountedKind, 1), (ShortKind, 0)])
def test_only_a_kind_with_an_axon_is_run_once_more_for_a_spike_elsewhere(
    kind_of, kind, more
):
    cell = kind_of(kind)
    low = {"ceiling": 5.0}  # nothing fires below it
    coincidence.coincident_threshold(cell.inner, 0.1, **low)
    assert coincidence.coincident_threshold(cell, 0.1, **low) == np.inf
    assert len(RUNS) == 1 + more


def test_an_event_of_a_class_of_the_caller_s_enters_where_the_kind_says(
    kind_of,
):
    class Mine(synaptic.Event):
        pass

    kind_of(FarKind)
    events = [Mine(5.0, 3, 30.0, (0.1, 0.2), 0.0)]
    assert coincidence._events_pair(events, "far")[1:] == (13, None)
    assert coincidence._events_pair(events, "two")[1:] == (2, None)


def test_a_one_site_kind_keeps_an_event_reference_as_a_two_does(kind_of):
    cell = kind_of(OneSiteKind)
    split = synaptic.PairSource(node=1, node2=3)
    four = ((0.1, 0.2), "EPSGbilateral", 1, None)
    ours = coincidence._reference("one site", split, *four)
    assert ours == coincidence._reference("two", split, *four)
    assert ours != coincidence._reference("multi", split, *four)
    more = {"criterion": REL, "events": split}
    assert coincidence.coincident_threshold(
        cell, 0.0, **more
    ) == coincidence.coincident_threshold(cell.inner, 0.0, **more)
    assert RUNS


def quiet(delay, g):
    """A source that leaves out at zero the events it scales."""
    return [dataclasses.replace(e, g=g) for e in EVENTS if g]


@pytest.mark.parametrize("kind", [SilentKind, CountedKind])
def test_a_probe_at_zero_has_the_silent_events_if_the_kind_takes_them(
    kind_of, kind
):
    cell = models._resolve(kind_of(kind))
    stretch = _dispatch.Stretch()
    stretch.of(quiet(0.0, 30.0), 30.0, somatic.T_END)  # the protocol
    probe = (cell, 0.0, 10.0, quiet, stretch)
    if kind.silent_events:
        assert somatic._response(*probe) == (False, 0.0)
        assert len(RUNS) == 1
        return
    with pytest.raises(ValueError, match="needs at least one Event"):
        somatic._response(*probe)
    assert RUNS == []
