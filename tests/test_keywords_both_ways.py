"""A model keyword that the function given it also takes itself (#323).

msoaxon's functions used to hand their model keywords on with
`f(..., **model_kw)`: such a keyword set f's own argument when the call left
it out, and was a TypeError when the call gave it too. The cell's keywords
(models._Resolved.kw) keep that rule (_dispatch._bind). An input site of the
call itself (input_node2) still wins over one in the model keywords, as it
was merged over them.
"""

import numpy as np
import pytest

from msoaxon import (
    _checks,
    _dispatch,
    coincidence,
    measure,
    models,
    somatic,
    synaptic,
)

TWO = models._Resolved("two", -68.0, 3, {})
STEP = ("step", 5.0, 10.0, 3000.0, 15.0)
SYN = synaptic.SynParams(t_end=15.0)
# what each of _dispatch's functions takes itself, with a value to give
NAMED = {
    "_run": {"input_node": 1, "syn": SYN},
    "response": {
        "input_node": 1,
        "syn": SYN,
        "factor": 10.0,
        "check_quiet": False,
    },
    "search": {"input_node": 1, "syn": SYN, "factor": 10.0, "decide": "search"},
    "spikes": {"input_node": 1, "syn": SYN, "factor": 10.0},
}
FACTOR = {"_run": {}, "response": {"factor": 10.0}, "search": {"factor": 10.0}}
FACTOR["spikes"] = FACTOR["response"]


def with_kw(**kw):
    return TWO._replace(kw=kw)


def same(a, b):
    """a == b to the bit: arrays, tuples and dicts of them, or a search."""
    if callable(a):  # a search: the same one, from the same run's setup
        a, b = a(50.0, 1e4, 1e-2), b(50.0, 1e4, 1e-2)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        a, b = list(a.values()), list(b.values())
    if isinstance(a, tuple | list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            same(x, y)
    else:
        np.testing.assert_array_equal(a, b)


CASES = [(fn, name) for fn, named in NAMED.items() for name in named]


@pytest.mark.parametrize(("fn", "name"), CASES)
def test_the_cells_keyword_stands_in_for_a_left_out_one(fn, name):
    f, value = getattr(_dispatch, fn), NAMED[fn][name]
    given = {**FACTOR[fn], name: value}
    want = f(TWO, *STEP, **given)
    rest = {k: v for k, v in given.items() if k != name}
    same(f(with_kw(**{name: value}), *STEP, **rest), want)


@pytest.mark.parametrize(("fn", "name"), CASES)
def test_a_keyword_given_both_ways_is_a_type_error(fn, name):
    f, value = getattr(_dispatch, fn), NAMED[fn][name]
    message = rf"^{fn}\(\) got multiple values for argument '{name}'$"
    with pytest.raises(TypeError, match=message):
        f(with_kw(**{name: value}), *STEP, **{**FACTOR[fn], name: value})


@pytest.mark.parametrize("name", ["node", "v0", "stim", "start", "t_end"])
@pytest.mark.parametrize("fn", NAMED)
def test_a_keyword_of_the_run_itself_is_a_type_error(fn, name):
    with pytest.raises(
        TypeError, match=f"multiple values for argument '{name}'"
    ):
        getattr(_dispatch, fn)(with_kw(**{name: 1.0}), *STEP, **FACTOR[fn])


@pytest.mark.parametrize("name", ["first", "t_end", "factor"])
def test_event_trials_takes_none_of_its_own_from_the_cell(name):
    events = synaptic.PairSource()(0.0, 60.0)
    with pytest.raises(
        TypeError, match=f"multiple values for argument '{name}'"
    ):
        _dispatch.event_trials(
            with_kw(**{name: 1.0}), events, 20.0, factor=10.0
        )


def test_a_factor_is_needed():
    with pytest.raises(TypeError, match="missing 1 required keyword argument"):
        _dispatch.spikes(TWO, *STEP)


# --- the calls the review of PR 1 found ---------------------------------------


@pytest.mark.parametrize("fn", ["threshold", "spike_height"])
def test_the_calls_input_node2_wins_over_the_model_keywords(fn):
    kw = {"stim": "EPSGbilateral", "input_node2": 2}
    if fn == "threshold":
        kw |= {"delay": 0.1, "rel_tol": 1e-2}
    f = getattr(coincidence, f"_{fn}")  # the old names' bodies (#323)
    want = f(models._Resolved("multi", -68.0, 3, {}), **kw)
    for other in (2, 5):
        cell = models._Resolved("multi", -68.0, 3, {"input_node2": other})
        assert f(cell, **kw) == want


@pytest.mark.parametrize("syn", [None, SYN])
def test_a_syn_among_the_model_keywords_is_the_runs(syn):
    # the runs that take no syn of their own: it reaches the model
    base, kw = models._Resolved("two", -68.0, 3, {}), {"syn": syn}
    given = models._Resolved("two", -68.0, 3, kw)
    plain = measure.passive_response(base, n_grid=2001)
    assert measure.passive_response(given, n_grid=2001) == plain
    tol = {"rel_tol": 1e-2}
    rb = somatic.rheobase_current(base, **tol)
    assert somatic.rheobase_current(given, **tol) == rb
    # a step's own syn is None, and SYN changes nothing a step reads
    amp = somatic.ap_amplitude(base, 6000.0)
    assert somatic.ap_amplitude(given, 6000.0) == amp


def test_a_bad_cell_is_named_before_the_environment(monkeypatch):
    monkeypatch.setenv(_checks.MODE_ENV, "exact")
    with pytest.raises(TypeError, match="cell must be a Multi or a Two"):
        _dispatch.run(None, "step", 1.0, 2.0, 1.0, 3.0)
    with pytest.raises(ValueError, match="MSOAXON_MODE=exact"):
        _dispatch.run(models.Two(), "step", 1.0, 2.0, 1.0, 3.0)


# --- coincidence's new names, whose old names 2.0.0 removed (#323) -----------

CELLS = [models.Two(), models.Multi()]
# a call of each, cheap; none may run before its arguments are checked
NEW = {
    "coincident_threshold": lambda c, **k: coincidence.coincident_threshold(
        c, 0.1, **k
    ),
    "coincident_threshold_curve": lambda c, **k: (
        coincidence.coincident_threshold_curve(c, [0.0], **k)
    ),
    "threshold_curve_width": lambda c, **k: coincidence.threshold_curve_width(
        [0.0, 0.1], [50.0, 60.0], 0.1, **k
    ),
    "coincidence_window": lambda c, **k: coincidence.coincidence_window(
        c, 0.1, **k
    ),
    "lowest_threshold": coincidence.lowest_threshold,
    "coincidence_window_edges": lambda c, **k: (
        coincidence.coincidence_window_edges(c, 0.1, events=None, **k)
    ),
    "axon_spike_height": coincidence.axon_spike_height,
    "spike_criterion": lambda c, **k: coincidence.spike_criterion(c, 10.0, **k),
    "calibrated_gna2": lambda c, **k: coincidence.calibrated_gna2(
        models.Two(), 45.0, **k
    ),
    "spike_probability": lambda c, **k: coincidence.spike_probability(
        c, [0.0], 50.0, **k
    ),
    "spiking_trials": lambda c, **k: coincidence.spiking_trials(c, [], **k),
    "bilateral_spike_probability": lambda c, **k: (
        coincidence.bilateral_spike_probability(c, [0.0], n_trials=1, **k)
    ),
    "fibre_window": lambda c, **k: coincidence.fibre_window(
        c, [0.0], n_trials=1, **k
    ),
    "itd_tuning": lambda c, **k: coincidence.itd_tuning(
        c, [0.0], n_trials=1, **k
    ),
    "prepulse_coincident_thresholds": (
        coincidence.prepulse_coincident_thresholds
    ),
}
STARS = ("bilateral_spike_probability", "fibre_window", "itd_tuning")
PARTS = ("model", "node", "v0", "model_kw")
MODE = "got an unexpected keyword argument 'mode'"
ENV = "^MSOAXON_MODE=exact: native is"


def twice(part):
    return f"multiple values for (keyword )?argument {part!r}"


@pytest.fixture
def no_runs(monkeypatch):
    def run(*_a, **_kw):
        pytest.fail("a model ran before the arguments were checked")

    for name in ("_run", "response", "search", "event_trials"):
        monkeypatch.setattr(_dispatch, name, run)


def test_every_new_coincidence_name_is_here():
    public = {
        k
        for k, f in vars(coincidence).items()
        if callable(f)
        and getattr(f, "__module__", "") == coincidence.__name__
        and not k.startswith("_")
        and not isinstance(f, type)
    }
    assert public == set(NEW)


@pytest.mark.parametrize("cell", CELLS, ids=["two", "multi"])
@pytest.mark.parametrize("name", NEW)
def test_a_part_of_the_cell_given_again_is_an_error(name, cell, no_runs):
    # a ** took them, and handed them on next to the cell's own: TypeError
    for part in PARTS:
        with pytest.raises(
            TypeError, match=twice(part) if name in STARS else part
        ):
            NEW[name](cell, **{part: 4})


@pytest.mark.parametrize("cell", CELLS, ids=["two", "multi"])
@pytest.mark.parametrize("name", NEW)
def test_the_old_modes_are_refused_before_a_run(
    name, cell, no_runs, monkeypatch
):
    with pytest.raises(TypeError, match=MODE):
        NEW[name](cell, mode="exact")
    monkeypatch.setenv(_checks.MODE_ENV, "exact")
    with pytest.raises(ValueError, match=ENV):
        NEW[name](cell)


@pytest.mark.parametrize(
    ("name", "kw", "env", "error"),
    [
        # bilateral_spike_probability binds them by position: before any
        # keyword it does not take
        (
            "bilateral_spike_probability",
            {"node": 4, "mode": "exact"},
            False,
            twice("node"),
        ),
        ("bilateral_spike_probability", {"node": 4}, True, ENV),
        (
            "bilateral_spike_probability",
            {"v0": 1, "node": 4},
            False,
            twice("v0"),
        ),
        # fibre_window and itd_tuning passed node, v0 and model_kw by keyword,
        # before the modes, and the model by position, after them
        ("fibre_window", {"mode": "exact", "node": 4}, False, twice("node")),
        ("fibre_window", {"node": 4}, True, twice("node")),
        ("fibre_window", {"model": "two"}, True, ENV),
        (
            "fibre_window",
            {"model": "two", "mode": "exact"},
            False,
            twice("model"),
        ),
        ("fibre_window", {"model": "two", "node": 4}, False, twice("node")),
        ("itd_tuning", {"mode": "exact", "v0": 1}, True, twice("v0")),
        ("itd_tuning", {"model_kw": {}, "node": 4}, False, twice("model_kw")),
        ("itd_tuning", {"model": "two"}, False, twice("model")),
    ],
)
def test_which_error_comes_first_is_the_old_ones(
    name, kw, env, error, no_runs, monkeypatch
):
    if env:
        monkeypatch.setenv(_checks.MODE_ENV, "exact")
    with pytest.raises(ValueError if error == ENV else TypeError, match=error):
        NEW[name](models.Two(), **kw)
