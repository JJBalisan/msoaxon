"""An event's current, written out for the tests (no test file of its own).

    scale * g * (e_rev - v) * (exp(-t / decay) - exp(-t / rise)) * inv_peak

currents() takes every factor from the arrays of synaptic.event_arrays, the
ones the engine reads (t, k, g, rise, decay, inv_peak, e_rev), t counted from
the event's onset. wave() is what a test expects of it, written out with the
peak of its own: at rise * decay / (decay - rise) * log(decay / rise).
Nothing here calls the package. For time constants that are well apart (the
near-equal ones have tests/test_epsg_near.py).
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
    """The current [pA] into each compartment at time t [ms].

    Args:
        ev: synaptic.event_arrays' result; all seven arrays are read.
        t: Time [ms].
        v: The voltage [mV] of each compartment, 0-based as ev["k"].
        scale: Multiplies every event's peak.

    Returns:
        One current for each compartment of v: its events' sum.
    """
    assert set(ev) == {"t", "k", "g", "rise", "decay", "inv_peak", "e_rev"}
    out = np.zeros(len(v))
    for onset, k, g, rise, decay, inv_peak, e_rev in zip(
        ev["t"], ev["k"], ev["g"], ev["rise"], ev["decay"], ev["inv_peak"],
        ev["e_rev"], strict=True,
    ):  # fmt: skip
        late = max(t - onset, 0.0)
        raw = np.exp(-late / decay) - np.exp(-late / rise)
        out[k] += scale * g * (e_rev - v[k]) * raw * inv_peak
    return out
