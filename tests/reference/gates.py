"""The gates (m, h, p, w, z, a, u, b): steady states, time constants at 35 C.

The order of the operations is msoAxon.m's: mode="exact" has the same, so the
two agree to the last bit. V in mV, times in ms; fits is C.GateFits' fields.
b is the slow h gate (#248): a is then the fast one, and both have a's curve.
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
    a = 1 / (1 + np.exp(fits.ih_k * (V + ih_vhalf)))
    return (
        1 / (1 + np.exp((V + vhalf) / k)),
        1 / (1 + np.exp((V + na_vhalf) / 7.77)),
        1 / (1 + np.exp(-(V + fits.kht_vhalf) / fits.kht_k)),
        *klt(V),
        a,
        1 / (1 + np.exp(-(V + 30) / 9)),
        a,
    )


def two_gate_tau(V, q, tau):
    """num / (a (V - va) / (1 - exp(-(V - va) / ka)) + b exp(-(V - vb) / kb)).

    The package also caps the exponents, for voltages no run here reaches.
    """
    num, a, va, ka, b, vb, kb = tau
    x = (V - va) / ka
    y = np.abs(x)  # a form that does not overflow below va
    with np.errstate(invalid="ignore"):
        rise = y * np.exp(np.minimum(x, 0.0)) / -np.expm1(-y)
    rise = np.where(y == 0, 1.0, rise)
    return num / q / (a * ka * rise + b * np.exp(-(V - vb) / kb))


def taus(V, fits, q=1.0, ih_q=1.0):
    """Every gate's time constant at V; q and h's ih_q are rate factors."""
    kht = 4 * np.exp((V + 60) / 32) + 5 * np.exp(-(V + 60) / 22)
    klt = 6 * np.exp((V + 60) / 7) + 24 * np.exp(-(V + 60) / 50.6)
    slow = 5 * np.exp((V + 60) / 10) + np.exp(-(V + 70) / 8)
    c, a, v, w = fits.ih_tau
    fast = A_TEMP / ih_q * (c + a * np.exp(-((V + v) ** 2) / w))
    b = fast
    if fits.two_gate is not None:
        fast, b = (two_gate_tau(V, ih_q, tau) for tau in fits.two_gate[1:])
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
        fast,
        np.where(x == 0, 0.36 / q / (2.0 * 0.001 * 9.0), m_type)[()],
        b,
    )


def na_open(m, h, g):
    return g * m**4 * (0.993 * h + 0.007)


def h_open(a, b, two_gate):
    return b + two_gate[0] * (a - b)


def p_open(p, power):
    return {1: p, 2: p * p}[power]
