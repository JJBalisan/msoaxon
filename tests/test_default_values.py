"""Documented defaults that no other test holds (final review, tests-2).

Every other test, and every script behind a published table, passes these
arguments itself, and test_forwarding.py only compares a public default
with its body's: both could change together. Each test here calls the
function without the argument and compares the result with the documented
value passed by name, and with another value. One seed cannot tell every
value from its neighbour (0.03 from 0.031), so the public signature's
default is compared exactly as well; test_forwarding.py holds the body's
default equal to it.
"""

import inspect

import numpy as np
import pytest

import msoaxon
from msoaxon import coincidence, synaptic


@pytest.mark.parametrize(
    "function, name, value",
    [
        (coincidence.spike_probability, "amp_cv", 0.03),
        (coincidence.fibre_window, "jitter", 0.32),
        (synaptic.bilateral_events, "n", 4),
    ],
)
def test_the_signature_has_the_documented_default(function, name, value):
    default = inspect.signature(function).parameters[name].default
    assert type(default) is type(value)
    assert default == value


@pytest.fixture(scope="module")
def cell():
    return msoaxon.Two()


def test_spike_probability_takes_an_amplitude_cv_of_three_percent(cell):
    delays = [0.0, 0.05, 0.1]
    amplitude = 1.03 * coincidence.coincident_threshold(cell, 0.0)

    def run(**kw):
        return coincidence.spike_probability(
            cell, delays, amplitude, workers=1, **kw
        )

    default = run()
    np.testing.assert_array_equal(default, run(amp_cv=0.03))
    # the argument counts here: another value gives another curve
    assert not np.array_equal(default, run(amp_cv=0.05))


def test_fibre_window_takes_a_jitter_of_0_32_ms(cell):
    def run(**kw):
        return coincidence.fibre_window(
            cell, [0.0, 0.3, 0.6], n_trials=20, repeats=2, workers=1, **kw
        ).probability

    default = run()
    np.testing.assert_array_equal(default, run(jitter=0.32))
    assert not np.array_equal(default, run(jitter=0.25))


def test_bilateral_events_draws_four_fibres_a_side():
    default = synaptic.bilateral_events(0.2, 1)
    assert len(default) == 8  # the Couchman et al 2010 input: 4 a side
    assert default == synaptic.bilateral_events(0.2, 1, n=4)
    assert len(synaptic.bilateral_events(0.2, 1, n=3)) == 6
