"""An event's current, written out for the tests (no test file of its own).

    scale * g * (e_rev - v) * (exp(-t / decay) - exp(-t / rise)) / peak

from the arrays of synaptic.event_arrays, t counted from the event's onset
and the waveform's peak at rise * decay / (decay - rise) * log(decay / rise).
Nothing here calls the package: the tests that use it hold the arrays, and
so the events' constructors, against this formula. For time constants that
are well apart (the near-equal ones have tests/test_epsg_near.py).
"""

import numpy as np


def wave(t, rise, decay):
    """The unit waveform at t [ms] after an onset; 0 before it."""
    t = np.asarray(t, dtype=float)
    t_peak = rise * decay / (decay - rise) * np.log(decay / rise)
    peak = np.exp(-t_peak / decay) - np.exp(-t_peak / rise)
    late = np.maximum(t, 0.0)
    return (t > 0) * (np.exp(-late / decay) - np.exp(-late / rise)) / peak


def currents(ev, t, v, scale=1.0):
    """Each event's current [pA] at time t [ms], for voltages v [mV]."""
    out = [
        scale * g * (e_rev - x) * wave(t - onset, rise, decay)
        for onset, g, rise, decay, e_rev, x in zip(
            ev["t"], ev["g"], ev["rise"], ev["decay"], ev["e_rev"], v,
            strict=True,
        )
    ]  # fmt: skip
    return np.array(out)
