"""The gates (m, h, p, w, z, a, u): steady states, and time constants at 35 C.

The order of the operations is msoAxon.m's: mode="exact" has the same, so the
two agree to the last bit. V in mV, times in ms; fits is C.GateFits' fields.
"""

import numpy as np

P_TEMP = 3 ** ((22 - 35) / 10)  # Q10 of 3, measured at 22 C
A_TEMP = 3 ** ((32 - 35) / 10)  # and at 32 C


def klt(V):
    """The steady states of KLT's two gates, w and z, at V."""
    return (
        1 / (1 + np.exp((V + 57.34) / -11.7)),
        (1 - 0.27) / (1 + np.exp((V + 67) / 6.16)) + 0.27,
    )


def steady(V, fits, na_vhalf, ih_vhalf, na_act=(46.0, -11.0)):
    """Every gate's steady state at V; the midpoints are negated."""
    vhalf, k = na_act
    return (
        1 / (1 + np.exp((V + vhalf) / k)),
        1 / (1 + np.exp((V + na_vhalf) / 7.77)),
        1 / (1 + np.exp(-(V + fits.kht_vhalf) / fits.kht_k)),
        *klt(V),
        1 / (1 + np.exp(fits.ih_k * (V + ih_vhalf))),
        1 / (1 + np.exp(-(V + 30) / 9)),
    )


def taus(V, fits, q=1.0, ih_q=1.0):
    """Every gate's time constant at V; q and h's ih_q are rate factors."""
    kht = 4 * np.exp((V + 60) / 32) + 5 * np.exp(-(V + 60) / 22)
    klt = 6 * np.exp((V + 60) / 7) + 24 * np.exp(-(V + 60) / 50.6)
    slow = 5 * np.exp((V + 60) / 10) + np.exp(-(V + 70) / 8)
    c, a, v, w = fits.ih_tau
    x = np.abs(V + 30.0)  # Jing et al. 2025's 0.36 / (a + b), even in x
    d = -np.expm1(-x / 9.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        m_type = 0.36 / q * (d / (0.001 * x * (2.0 - d)))
    return (
        (0.141 + -0.0826 / (1 + np.exp((-20.5 - V) / 10.8))) / (3 * q),
        (4 + -3.74 / (1 + np.exp((-40.6 - V) / 5.05))) / (3 * q),
        fits.kht_tau / q if fits.kht_tau else P_TEMP / q * (100 / kht + 5),
        21.5 / q / klt + 0.35 / q,
        170 / q / slow + 10.7 / q,
        A_TEMP / ih_q * (c + a * np.exp(-((V + v) ** 2) / w)),
        np.where(x == 0, 0.36 / q / (2.0 * 0.001 * 9.0), m_type)[()],
    )


def na_open(m, h, g):
    return g * m**4 * (0.993 * h + 0.007)


def p_open(p, power):
    return {1: p, 2: p * p}[power]
