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
    constants,
    models,
    multi,
    somatic,
    synaptic,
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
        return inner._replace(model="wrapped")


@pytest.fixture
def wrapped(monkeypatch):
    monkeypatch.setitem(models._KINDS, "wrapped", WrappedKind())
    return Wrapped(models.Two(v0=-60.0, node=5, params={"r1": 9.0}))


def same(a, b):
    return all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))


def test_the_package_does_not_know_the_kind():
    assert "wrapped" not in models._KINDS
    with pytest.raises(TypeError, match="cell must be a Multi or a Two"):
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
