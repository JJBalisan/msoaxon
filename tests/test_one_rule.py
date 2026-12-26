"""One rule everywhere: the small points of #550.

A whole float is a seed, as it is a random_in; rheobase_current takes a
ceiling as the other searches do; axon_spike_height says which compartments
fired; batch refuses stop_on_spike before its first run; and settle=0 is
refused by impedance_times as by soma_impedance.
"""

import functools
import math
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _dispatch,
    coincidence,
    initiation,
    resonance,
    somatic,
    synaptic,
)

SILENT = Two(model_type="active-H", node=9)  # it cannot fire
EVENTS = (synaptic.Event(5.0, 1, 1.0), synaptic.Event(5.0, 1, 1.0))
PAIR = synaptic.PairSource()


def passive(cell, *, seed):
    """A quantity of the caller's that hands its seed back."""
    return float(np.random.default_rng(seed).random())


SEEDED = {
    "spike_probability": lambda seed: coincidence.spike_probability(
        Two(), [0.0], 47.8, n_trials=6, workers=1, seed=seed
    ),
    "spike_probability, events": lambda seed: coincidence.spike_probability(
        Two(), [0.0], 47.8, n_trials=6, workers=1, seed=seed, events=PAIR
    ),
    "bilateral_spike_probability": lambda seed: (
        coincidence.bilateral_spike_probability(
            Two(),
            [0.0, 0.1, 0.2, 0.3],
            g=20.0,
            n_trials=6,
            workers=1,
            seed=seed,
        )
    ),
    "fibre_window": lambda seed: coincidence.fibre_window(
        Two(), [-0.2, 0.0, 0.2], n_trials=3, workers=1, seed=seed
    ),
    "itd_tuning": lambda seed: coincidence.itd_tuning(
        Two(), [-0.2, 0.0, 0.2], n_trials=3, workers=1, seed=seed
    ),
    "fibre_events": lambda seed: synaptic.fibre_events(5, seed, jitter=0.3),
    "bilateral_events": lambda seed: synaptic.bilateral_events(
        0.1, seed, jitter=0.3
    ),
    "batch": lambda seed: msoaxon.batch(
        passive, [Two(), Two()], seed=seed, workers=1
    ),
    "random_in": lambda seed: synaptic.synaptic(
        synaptic.SynParams(t_end=20.0, random_in=seed)
    ),
}


@pytest.mark.parametrize("name", SEEDED)
def test_a_whole_float_is_that_seed(name):
    call = SEEDED[name]
    for seed in (0, 1396):
        want = repr(call(seed))
        for same in (float(seed), np.float64(seed), np.array(float(seed))):
            assert repr(call(same)) == want
    assert repr(call(0)) != repr(call(1396))


@pytest.mark.parametrize("name", SEEDED)
@pytest.mark.parametrize("wrong", [0.5, -1.0, math.nan, math.inf, True])
def test_another_float_or_a_bool_is_no_seed(name, wrong):
    with pytest.raises((TypeError, ValueError), match="must be"):
        SEEDED[name](wrong)


def test_initiation_takes_both_forms_of_random_in():
    def read(random_in):
        return initiation.initiation_fractions(
            Multi(), t_end=20.0, random_in=random_in
        )

    assert repr(read(1.0)) == repr(read(1))


def test_the_message_for_half_a_seed():
    with pytest.raises(TypeError) as error:
        synaptic.fibre_events(5, 0.5)
    assert str(error.value) == (
        "rng must be an integer >= 0, a sequence of integers, a Generator, "
        "a SeedSequence or None, got 0.5: a float must be whole "
        "(rng of fibre_events())"
    )


# rheobase_current's ceiling: 3851 pA for Two(), 47.756 for the events' scale


@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
def test_the_ceiling_bounds_the_rheobase(cell):
    rheobase = somatic.rheobase_current(cell)
    assert 3000.0 < rheobase < 5000.0
    # not the default's runs, but the same step, to the tolerance
    near = somatic.rheobase_current(cell, ceiling=1.01 * rheobase)
    assert near == pytest.approx(rheobase, rel=1e-3)
    assert somatic.rheobase_current(cell, ceiling=0.99 * rheobase) == math.inf
    # what the search always had
    assert somatic.rheobase_current(cell, ceiling=1e6) == rheobase
    # a cell that fires is found on the way up, with or without a ceiling
    assert somatic.rheobase_current(cell, ceiling=math.inf) == rheobase


def test_the_ceiling_is_in_the_events_scale():
    def scale(**kw):
        return somatic.rheobase_current(Two(), events=EVENTS, guess=30.0, **kw)

    found = scale()
    assert 30.0 < found < 100.0
    assert scale(ceiling=1e6) == scale(ceiling=math.inf) == found
    assert scale(ceiling=0.99 * found) == math.inf
    near = scale(ceiling=1.01 * found)
    assert near == pytest.approx(found, rel=1e-3)


def test_a_guess_above_the_ceiling_starts_at_it(monkeypatch):
    tried = []

    def response(cell, amp, *args, **kw):
        tried.append(amp)
        return False, 0.0

    monkeypatch.setattr(somatic, "_response", response)
    got = somatic.rheobase_current(Two(), events=EVENTS, ceiling=70.0)
    assert got == math.inf
    assert max(tried) == 70.0


@pytest.mark.parametrize("events", [None, EVENTS], ids=["step", "events"])
def test_with_no_ceiling_a_silent_cell_gives_inf_and_a_warning(events):
    cell = Two(model_type="passive")  # few runs; SILENT's way up has 1500
    unit = r"\(a factor on the events' own peaks\)" if events else "pA"
    with pytest.warns(
        msoaxon.SearchLimitWarning, match=rf"\d {unit}.*the solver failed"
    ):
        got = somatic.rheobase_current(cell, events=events, ceiling=math.inf)
    assert got == math.inf
    with warnings.catch_warnings():  # none with a finite one, as before
        warnings.simplefilter("error", msoaxon.SearchLimitWarning)
        assert somatic.rheobase_current(cell, events=events) == math.inf


def test_a_ceiling_that_is_no_number_is_refused():
    with pytest.raises(ValueError, match="ceiling must be .*nan"):
        somatic.rheobase_current(Two(), ceiling=math.nan)
    with pytest.raises(TypeError, match="ceiling must be a number"):
        somatic.rheobase_current(Two(), ceiling="1e6")


def test_the_error_of_a_firing_cell_shows_the_ceiling():
    cell = Multi(v0=-55.0, node=20)
    with pytest.raises(msoaxon.FiresWithoutInputError) as error:
        somatic.rheobase_current(cell, ceiling=5e5)
    assert "ceiling=500000.0" in str(error.value)
    with pytest.raises(msoaxon.FiresWithoutInputError) as error:
        somatic.rheobase_current(cell)
    assert "ceiling" not in str(error.value).partition("):")[0]


# axon_spike_height: which compartments fired


@pytest.mark.parametrize(
    "kw", [{"input_node": 4}, {"input_node": 4, "input_node2": 5}], ids=str
)
def test_the_height_says_which_compartments_fired(kw):
    with pytest.raises(ValueError, match="another compartment") as error:
        coincidence.axon_spike_height(Multi(), **kw)
    text = str(error.value)
    assert text.startswith("coincidence.axon_spike_height(Multi(")
    assert "input_node=4" in text.partition("): ")[0]
    assert "compartment 3 rose" in text
    assert "to 45 rose 10 mV or more above the soma" in text
    assert "no spike height at that node" in text
    assert "Multi(node=" in text
    # there is no criterion to lower, and no threshold is asked for
    assert "lower criterion" not in text and "of inf" not in text


def test_the_advice_of_the_height_s_message_works():
    height = coincidence.axon_spike_height(Multi(node=10), input_node=4)
    assert 10.0 < height < 150.0


def test_a_relative_criterion_says_so_too():
    with pytest.raises(ValueError, match="another compartment"):
        coincidence.spike_criterion(
            Multi(), coincidence.Relative(0.5), input_node=4
        )


def test_a_cell_that_cannot_fire_keeps_its_message():
    for cell in (SILENT, Multi(model_type="active-H")):
        with pytest.raises(ValueError, match="no EPSG pair up to the ceiling"):
            coincidence.axon_spike_height(cell)


# batch: stop_on_spike of a scan


SCAN = resonance.subthreshold_resonance_scan


@pytest.mark.parametrize(
    ("quantity", "kw"),
    [
        (SCAN, {"stop_on_spike": 10.0}),
        (functools.partial(SCAN, stop_on_spike=10.0), {}),
    ],
    ids=["keyword", "partial"],
)
def test_batch_refuses_stop_on_spike_before_the_first_run(
    monkeypatch, quantity, kw
):
    def run(*args, **kwargs):
        raise AssertionError("a run was made")

    monkeypatch.setattr(_dispatch, "_run", run)
    with pytest.raises(TypeError) as direct:
        SCAN(Two(), stop_on_spike=10.0, workers=1)
    with pytest.raises(TypeError) as error:
        msoaxon.batch(quantity, [Two(), Two()], workers=1, **kw)
    text = str(error.value)
    assert "unexpected keyword argument 'stop_on_spike'" in text
    assert "stop_on_spike= was removed in msoaxon 2.0" in text
    assert str(direct.value).startswith(text)


def test_batch_still_hands_on_what_a_quantity_takes():
    run = {"stim": "step", "start": 0.0, "stop": 0.1, "amp": 1.0, "t_end": 0.2}
    rows = msoaxon.batch(
        msoaxon.run, [Two()], workers=1, stop_on_spike=10.0, **run
    )
    assert rows[0]["error"] is None

    def mine(cell, **kw):
        return kw["stop_on_spike"]

    rows = msoaxon.batch(mine, [Two()], workers=1, stop_on_spike=3.0)
    assert (rows[0]["value"], rows[0]["error"]) == (3.0, None)


# settle


@pytest.mark.parametrize("settle", [0, 0.0, -1.0])
def test_settle_is_above_0_in_both(settle):
    calls = (
        lambda: resonance.impedance_times(300.0, settle=settle),
        lambda: resonance.soma_impedance(Two(), 300.0, settle=settle),
    )
    for call in calls:
        with pytest.raises(ValueError, match="settle must be > 0, got"):
            call()
    times = resonance.impedance_times(300.0, settle=1e-3)
    assert times[0] == pytest.approx(5.001, abs=1e-9)
