"""The new names answer as their old ones did (#323, PR 4).

The old names (1.x, at 25e5f11) made, in this order: MSOAXON_MODE, a mode=
among their keywords, then their own arguments and the run, where a model
keyword that the run takes itself was a TypeError. The tables below are what
the old names gave for each keyword given both ways (proof323s/collide_s.py
ran both, old against new, over every keyword, with and without
MSOAXON_MODE=exact: no call differed). Here only what is cheap is kept: the
errors, which come before any run.
"""

import inspect

import numpy as np
import pytest

from msoaxon import (
    _dispatch,
    coincidence,
    initiation,
    measure,
    models,
    multi,
    somatic,
    synaptic,
)

T = np.linspace(0.0, 1.0, 5)
X = np.zeros((5, 3))
EXACT = "MSOAXON_MODE=exact"


def calls():
    """Each new name with small arguments: (name, f(cell))."""
    return {
        "step_fires": lambda c: somatic.step_fires(c, 3000.0),
        "step_response": lambda c: somatic.step_response(c, 2000.0),
        "rheobase_current": lambda c: somatic.rheobase_current(c, rel_tol=1e-2),
        "ap_amplitude": lambda c: somatic.ap_amplitude(c, 6000.0),
        "passive_response": lambda c: measure.passive_response(c, n_grid=2001),
        "train_resistance": lambda c: measure.train_resistance(c, n=2),
        "initiation_fractions": lambda c: initiation.initiation_fractions(
            c, t_end=20.0
        ),
    }


CALLS = calls()
KEYS = {
    "syn": synaptic.SynParams(t_end=20.0),
    "input_node": 2,
    "node": 1,
    "v0": -68.0,
    "t_end": 30.0,
    "stim": "step",
    "start": 5.0,
    "factor": 10.0,
    "stop_on_spike": 10.0,
    "stop_when_settled": False,
    "check_quiet": False,
    "_decide": False,
    "mode": "exact",
}
# the keywords whose giving twice the old names refused: a TypeError "multiple
# values" (the rest ran, or failed in the models, as proof323s/collide_s.py)
TWICE = {
    "step_fires": {
        "syn",
        "input_node",
        "node",
        "v0",
        "t_end",
        "stim",
        "start",
        "factor",
        "stop_on_spike",
        "stop_when_settled",
        "_decide",
    },
}
TWICE["step_response"] = TWICE["step_fires"] | {"check_quiet"}
TWICE["rheobase_current"] = TWICE["step_fires"] - {"syn"}
TWICE["ap_amplitude"] = {"input_node", "node", "v0", "t_end", "stim", "start"}
TWICE["passive_response"] = {"input_node", "t_end", "stim", "start"}
TWICE["train_resistance"] = {"syn", "input_node", "t_end", "stim", "start"}
TWICE["initiation_fractions"] = {"syn", "input_node", "start"}
CELLS = {
    name: models._Resolved(
        "multi" if name == "initiation_fractions" else "two",
        -68.0,
        3,
        {"model_type": "active-full"},
    )
    for name in CALLS
}


def cell(name, **kw):
    base = CELLS[name]
    return base._replace(kw={**base.kw, **kw})


@pytest.mark.parametrize(
    ("name", "key"),
    [
        (name, key)
        for name in CALLS
        for key in KEYS
        if key == "mode" or key in TWICE[name]
    ],
)
def test_a_keyword_given_twice_is_the_old_errors(name, key, monkeypatch):
    monkeypatch.delenv("MSOAXON_MODE", raising=False)
    f = CALLS[name]
    c = cell(name, **{key: KEYS[key]})
    if key == "mode":
        with pytest.raises(TypeError, match="mode='exact'"):
            f(c)
    else:
        with pytest.raises(TypeError, match="multiple values"):
            f(c)


@pytest.mark.parametrize("name", CALLS)
@pytest.mark.parametrize("key", [*KEYS, None])
def test_mode_comes_before_everything_else(name, key, monkeypatch):
    # with MSOAXON_MODE=exact the old names' first check refused, whatever the
    # keywords did: a model keyword twice, a mode=, bad arguments
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    c = cell(name, **({key: KEYS[key]} if key else {}))
    with pytest.raises(ValueError, match=EXACT):
        CALLS[name](c)


BAD = {
    "step_fires": lambda c: somatic.step_fires(c, float("nan")),
    "step_response": lambda c: somatic.step_response(c, float("nan")),
    "rheobase_current rel_tol": lambda c: somatic.rheobase_current(
        c, rel_tol=0.0
    ),
    "rheobase_current guess": lambda c: somatic.rheobase_current(c, guess=-1.0),
    "ap_amplitude": lambda c: somatic.ap_amplitude(c, float("nan")),
    "passive_response amp": lambda c: measure.passive_response(c, amp=0.0),
    "passive_response n_grid": lambda c: measure.passive_response(c, n_grid=1),
    "train_resistance probe": lambda c: measure.train_resistance(c, probe=0.0),
    "train_resistance rate": lambda c: measure.train_resistance(
        c, rate=float("nan")
    ),
    "train_resistance short": lambda c: measure.train_resistance(
        c, n=1, probe_tau=(5.0, 400.0)
    ),
}


@pytest.mark.parametrize("name", BAD)
def test_mode_comes_before_a_bad_argument(name, monkeypatch):
    c = CELLS["step_fires"]
    monkeypatch.delenv("MSOAXON_MODE", raising=False)
    with pytest.raises(ValueError) as plain:
        BAD[name](c)
    assert EXACT not in str(plain.value)
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    with pytest.raises(ValueError, match=EXACT):
        BAD[name](c)


@pytest.mark.parametrize("name", ["step_fires", "rheobase_current"])
def test_mode_comes_before_an_events_source_is_called(name, monkeypatch):
    called = []

    def source(delay, amp):
        called.append(delay)
        return synaptic.PairSource()(delay, amp)

    monkeypatch.setenv("MSOAXON_MODE", "exact")
    f = getattr(somatic, name)
    args = (3000.0,) if name == "step_fires" else ()
    with pytest.raises(ValueError, match=EXACT):
        f(CELLS["step_fires"], *args, events=source)
    assert not called


def test_a_bad_cell_comes_before_mode(monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    for f in CALLS.values():
        with pytest.raises(TypeError, match="cell must be"):
            f("two")


PURE = {
    "soma_voltage": lambda: measure.soma_voltage(T, X, float("nan"), 0.0, 1.0),
    "tuning_summary": lambda: measure.tuning_summary([0, 1], [0.1]),
    "spike_sites": lambda: initiation.spike_sites(T, X, reference=9),
    "site_fractions": lambda: initiation.site_fractions([]),
}


@pytest.mark.parametrize("name", PURE)
def test_the_helpers_refuse_the_mode_before_their_arguments(name, monkeypatch):
    monkeypatch.delenv("MSOAXON_MODE", raising=False)
    if name != "site_fractions":  # nothing to refuse in its arguments
        with pytest.raises(ValueError) as plain:
            PURE[name]()
        assert EXACT not in str(plain.value)
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    with pytest.raises(ValueError, match=EXACT):
        PURE[name]()


# max_step and stop_on_spike (#323): the new names whose old ones took them
# through model_kw (step_fires, step_response and rheobase_current refused a
# stop_on_spike there: the run sets its own)
OPTIONS = {
    "step_fires": ("max_step",),
    "step_response": ("max_step",),
    "rheobase_current": ("max_step",),
    "ap_amplitude": ("max_step", "stop_on_spike"),
    "passive_response": ("max_step", "stop_on_spike"),
    "train_resistance": ("max_step", "stop_on_spike"),
    "initiation_fractions": ("max_step", "stop_on_spike"),
}
VALUES = {"max_step": 0.05, "stop_on_spike": 7.5}


@pytest.mark.parametrize("name", OPTIONS)
def test_the_options_are_the_names_that_took_them(name):
    fn = {
        **vars(somatic),
        **vars(measure),
        **vars(initiation),
    }[name]
    params = inspect.signature(fn).parameters
    for option in VALUES:
        assert (option in params) == (option in OPTIONS[name])
        if option in params:
            assert params[option].default is None
            assert params[option].kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize(
    ("name", "option"),
    [(n, o) for n, os_ in OPTIONS.items() for o in os_],
)
def test_an_option_given_twice_is_a_type_error(name, option, monkeypatch):
    monkeypatch.delenv("MSOAXON_MODE", raising=False)
    c = cell(name, **{option: VALUES[option]})
    with pytest.raises(TypeError, match=f"multiple values.*{option}"):
        {
            "step_fires": lambda: somatic.step_fires(c, 3000.0, **{option: 1}),
            "step_response": lambda: somatic.step_response(
                c, 3000.0, **{option: 1}
            ),
            "rheobase_current": lambda: somatic.rheobase_current(
                c, **{option: 1}
            ),
            "ap_amplitude": lambda: somatic.ap_amplitude(
                c, 6000.0, **{option: 1}
            ),
            "passive_response": lambda: measure.passive_response(
                c, **{option: 1}
            ),
            "train_resistance": lambda: measure.train_resistance(
                c, **{option: 1}
            ),
            "initiation_fractions": lambda: initiation.initiation_fractions(
                c, **{option: 1}
            ),
        }[name]()


def test_an_option_is_the_cells_run_keyword_to_the_bit():
    two = CELLS["step_fires"]
    for step in (0.05, 0.02):
        by_cell = measure.passive_response(
            cell("passive_response", max_step=step), n_grid=2001
        )
        by_keyword = measure.passive_response(
            two._replace(kw={"model_type": "active-full"}),
            n_grid=2001,
            max_step=step,
        )
        assert by_keyword == by_cell
    default = measure.passive_response(two, n_grid=2001)
    assert measure.passive_response(two, n_grid=2001, max_step=None) == default
    assert measure.passive_response(two, n_grid=2001, max_step=0.05) != default


class ReachedError(Exception):
    """Raised by a spy once it has seen what a function hands the run."""


# what each function calls with the cell's run keywords (or, for the
# initiation fractions, mso_axon's keywords) once its arguments are checked
CALLS_WITH_OPTION = {
    "step_fires": lambda **o: somatic.step_fires(TWO_CELL, 3000.0, **o),
    "step_response": lambda **o: somatic.step_response(TWO_CELL, 3000.0, **o),
    "rheobase_current": lambda **o: somatic.rheobase_current(TWO_CELL, **o),
    "ap_amplitude": lambda **o: somatic.ap_amplitude(TWO_CELL, 6000.0, **o),
    "passive_response": lambda **o: measure.passive_response(TWO_CELL, **o),
    "train_resistance": lambda **o: measure.train_resistance(TWO_CELL, **o),
    "initiation_fractions": lambda **o: initiation.initiation_fractions(
        MULTI_CELL, **o
    ),
}
TWO_CELL = CELLS["step_fires"]
MULTI_CELL = CELLS["initiation_fractions"]
# the run an option acts in, when not the first: ap_amplitude's first run
# stops at the criterion's height, as 1.x's spike_amplitude did, so a
# stop_on_spike given acts in its second, sampled run
OPTION_RUN = {("ap_amplitude", "stop_on_spike"): 1}
# what that run gets with the option None: the function's own default,
# else nothing, so the run's own default holds
ABSENT = object()
DEFAULTS = {("train_resistance", "max_step"): 0.01}


@pytest.mark.parametrize(
    ("name", "option"),
    [(n, o) for n, os_ in OPTIONS.items() for o in os_],
)
def test_each_option_reaches_the_run(name, option, monkeypatch):
    at = OPTION_RUN.get((name, option), 0)
    runs, criteria = [], []  # the runs up to the one checked; each criterion

    def spy_cell(fn):
        real = getattr(_dispatch, fn)

        def spy(cell, *args, **kwargs):
            runs.append(dict(cell.kw))
            if len(runs) > at:
                raise ReachedError(fn)
            return real(cell, *args, **kwargs)

        return spy

    for fn in ("_run", "spikes", "response", "search"):
        monkeypatch.setattr(_dispatch, fn, spy_cell(fn))

    def mso_axon(*args, **kwargs):
        runs.append(kwargs)
        raise ReachedError("mso_axon")

    monkeypatch.setattr(multi, "mso_axon", mso_axon)
    resolve = coincidence._resolve_criterion

    def resolve_criterion(criterion, cell, *args, **kwargs):
        criteria.append(dict(cell.kw))
        return resolve(criterion, cell, *args, **kwargs)

    monkeypatch.setattr(coincidence, "_resolve_criterion", resolve_criterion)

    def seen(**options):
        runs.clear()
        criteria.clear()
        with pytest.raises(ReachedError):
            CALLS_WITH_OPTION[name](**options)
        assert len(runs) == at + 1  # the spy stops the call at that run
        return repr(runs), repr(criteria)

    value = VALUES[option]
    seen(**{option: value})
    # the run itself has it, and so has each criterion resolved before it
    assert runs[at].get(option) == value
    assert all(kw.get(option) == value for kw in criteria)
    # and None hands on exactly what a call without the keyword does: the
    # function's own default, if any, else nothing
    assert seen(**{option: None}) == seen()
    assert runs[at].get(option, ABSENT) == DEFAULTS.get((name, option), ABSENT)
