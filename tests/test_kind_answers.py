"""Each answer of a kind is asked where it counts (review of #619).

The kind here answers none of the questions as a Multi or a Two does, so
a place that asks the class, or falls back to one of the two, shows. It
exists only in this file. The functions of the two models are looked up
at each call: one who replaces multi.mso_axon or two.two_cpt is heard.
"""

import dataclasses
import fractions

import pytest

import msoaxon
from msoaxon import (
    _checks,
    _common,
    _dispatch,
    _solve,
    models,
    multi,
    synaptic,
    two,
)

STEP = ("step", 5.0, 10.0, 3000.0, 20.0)
EVENTS = (
    synaptic.Event(5.0, 1, 30.0, (0.1, 0.2), 0.0),
    synaptic.Event(5.3, 2, 30.0, (0.1, 0.2), 0.0),
)
WARNED = []


@dataclasses.dataclass(frozen=True)
class Odd:
    """A Two inside, and a number of compartments of its own."""

    inner: models.Two = models.Two()
    count: int = 3

    def __post_init__(self):
        if type(self.count) is not int:
            raise TypeError(f"count must be an int, got {self.count!r}")


def odd_run(*args, count, **kw):  # noqa: ARG001
    return two.two_cpt(*args, **kw)


# no number of the run is checked as a Two's or a Multi's is
odd_run.msoaxon_numbers = two.two_cpt.msoaxon_numbers._replace(numeric=())


class OddKind(models._Kind):
    name = "odd"
    cls = Odd
    run = staticmethod(odd_run)
    column = 0  # a Two's is 1, a Multi's its node
    silent_events = True  # as a Multi, with no Membrane
    rest_warning = staticmethod(lambda *args: WARNED.append(args))

    def event_nodes(self, given):
        return given()["count"]

    def keywords(self, *four):
        return models._KINDS["two"].keywords(*four)

    def resolve(self, cell, mem, seen, uncalibrated):
        inner = models._resolve(cell.inner, uncalibrated=uncalibrated)
        return inner._replace(model="odd", kw={**inner.kw, "count": cell.count})

    def owned(self, cell):
        return (), {"tol": "Odd(inner=Two(tol=...))"}


class NodeKind(OddKind):
    column = None  # the node's, as a Multi's


@pytest.fixture
def odd(monkeypatch):
    monkeypatch.setitem(models._KINDS, "odd", OddKind())
    WARNED.clear()
    return Odd(models.Two(v0=-60.0, node=5, params={"r1": 9.0}))


def spied(monkeypatch, module, name):
    calls = []
    fn = getattr(module, name)

    def spy(*args, **kw):
        calls.append(args)
        return fn(*args, **kw)

    spy.msoaxon_numbers = getattr(fn, "msoaxon_numbers", None)
    monkeypatch.setattr(module, name, spy)
    return calls


# The models' functions are looked up at the call


def test_a_replaced_mso_axon_is_the_one_that_runs(monkeypatch):
    calls = spied(monkeypatch, multi, "mso_axon")
    msoaxon.run(models.Multi(), *STEP)
    assert len(calls) == 1


def test_a_replaced_two_cpt_is_the_one_that_runs(monkeypatch):
    calls = spied(monkeypatch, two, "two_cpt")
    msoaxon.run(models.Two(), *STEP)
    assert len(calls) == 1


def test_a_replaced_warn_rest_is_the_one_that_warns(monkeypatch):
    calls = spied(monkeypatch, two, "warn_rest")
    _dispatch.warn_again(models.Two(), 1)
    assert len(calls) == 1


# Each answer, where it is asked


def test_the_readout_is_the_kind_s_column(odd, monkeypatch):
    assert _dispatch.axon_column(odd) == 0
    monkeypatch.setitem(models._KINDS, "odd", NodeKind())
    assert _dispatch.axon_column(models._Resolved("odd", -60.0, 4, {})) == 3


def test_a_node_that_is_the_soma_has_no_spike_test(odd, monkeypatch):
    soma = models._Resolved("odd", -60.0, 1, {})
    _dispatch.check_spike_site(soma)  # a fixed column: whatever the node
    monkeypatch.setitem(models._KINDS, "odd", NodeKind())
    with pytest.raises(ValueError, match="has no spike test"):
        _dispatch.check_spike_site(soma)


def test_an_event_s_node_is_within_the_cell_s_own_count(odd):
    args = (EVENTS, 20.0)
    with pytest.raises(ValueError, match="node"):
        _dispatch.event_trials(odd, *args, factor=10.0)(
            [[dataclasses.replace(EVENTS[0], node=4)]]
        )
    more = dataclasses.replace(odd, count=4)
    trials = [[dataclasses.replace(EVENTS[0], node=4)]]
    assert _dispatch.event_trials(more, *args, factor=10.0)(
        trials
    ) == _dispatch.event_trials(more.inner, *args, factor=10.0)(trials)


def test_a_probe_at_zero_keeps_the_protocol_s_events(odd, monkeypatch):
    seen = []
    margin_run = _dispatch._margin_run

    def spy(cell, stim, start, stop, amp, t_end, input_node, syn, *a, **kw):
        seen.append(len(syn.events))
        return margin_run(
            cell, stim, start, stop, amp, t_end, input_node, syn, *a, **kw
        )

    monkeypatch.setattr(_dispatch, "_margin_run", spy)
    kept = _dispatch.Kept(5.0)
    kept.inert = tuple(dataclasses.replace(e, g=0.0) for e in EVENTS)
    syn = synaptic.SynParams(t_end=20.0, events=EVENTS[:1])
    _dispatch.response(
        odd, "Events", 0.0, 0.0, 1.0, 20.0, syn=syn, factor=10.0,
        check_quiet=kept,
    )  # fmt: skip
    assert seen == [3]


def test_the_warning_of_a_kept_result_is_the_kind_s(odd):
    _dispatch.warn_again(odd, 1)
    assert [args[:3] for args in WARNED] == [(-60.0, 5, 1)]


def test_a_tol_is_checked_as_the_kind_s_run_checks_it(odd):
    tol = {"tol": fractions.Fraction(1, 1000)}
    _dispatch.plain_tol("odd", tol)  # this kind's run checks none
    with pytest.raises(TypeError):
        _dispatch.plain_tol("two", tol)


def test_a_kind_without_bundles_reads_no_membrane(odd):
    # a Membrane itself, with no field: what takes it as a bundle fails on
    # it (multi._take reads one of the class itself, and no other)
    mem = object.__new__(multi.Membrane)
    with pytest.raises(ValueError, match="multi-compartment"):
        _dispatch._run(odd, *STEP, mem=mem)


# The early refusals of msoaxon.run are the kind's too


@pytest.mark.parametrize(
    ("keyword", "where"),
    [
        ({"tol": 1e-6}, r"Odd\(inner=Two\(tol=\.\.\.\)\)"),
        ({"v0": -60.0}, r"Odd\(v0=-60\.0\)"),
    ],
)
def test_what_the_cell_sets_is_refused_in_msoaxon_run_s_name(
    odd, keyword, where
):
    (name,) = keyword
    with pytest.raises(TypeError) as e:
        msoaxon.run(odd, *STEP, **keyword)
    assert str(e.value).startswith(
        f"msoaxon.run() got multiple values for keyword argument {name!r}: "
    )
    assert "_simulate" not in str(e.value)
    assert e.match(where)


def test_a_keyword_no_run_takes_is_refused_before_the_cell_is_resolved(
    odd, monkeypatch
):
    resolved = spied(monkeypatch, models, "_resolve")
    with pytest.raises(TypeError, match=r"^msoaxon\.run\(\) got an unexp"):
        msoaxon.run(odd, *STEP, bogus=1)
    assert resolved == []
    msoaxon.run(odd, *STEP, max_step=0.01)  # one its run takes


# A model's name that is none, in the private functions


@pytest.mark.parametrize("model", [[], "bogus"])
def test_a_name_that_is_no_kind_s_is_refused_as_before(model):
    cell = models._Resolved(model, -68.0, 3, {})
    text = 'model must be "multi" or "two", got '
    with pytest.raises(ValueError, match=text):
        _dispatch._simulate(model, *STEP[:4], 3, 20.0, -68.0, 1)
    with pytest.raises(ValueError, match=text):
        _dispatch._run(cell, *STEP)
    with pytest.raises(ValueError, match=text):
        _dispatch.plain_tol(model, {"tol": 1e-6})
    with pytest.raises(ValueError, match=text):
        _dispatch.check_spike_site(cell)
    assert _dispatch.warn_again(cell, 1) is None
    assert _checks.is_a(cell, models._Resolved)


# A kind's own prepared run (_common.Prepared) is run as it says


def test_a_stimulus_on_at_its_start_shares_no_stretch(odd, monkeypatch):
    ramp = ("ramp", 5.0, 8.0, 900.0, 20.0)
    run_prepared = _common.run_prepared
    on = []

    def as_the_kind_prepares(prepared, *args):
        return run_prepared(
            dataclasses.replace(prepared, on_at_start=bool(on)), *args
        )

    monkeypatch.setattr(_common, "run_prepared", as_the_kind_prepares)
    _solve.clear_quiet_cache()
    plain = msoaxon.run(odd, *ramp)
    assert _solve.quiet_cache_len() > 0
    _solve.clear_quiet_cache()
    on.append(True)
    alone = msoaxon.run(odd, *ramp)
    assert _solve.quiet_cache_len() == 0
    assert alone[1][-1] == pytest.approx(plain[1][-1], rel=1e-6)
