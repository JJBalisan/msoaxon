"""Geometry, channel densities and conductance fractions (port of Constants.m).

Constants.m wrote Area.mat and Fractions.mat; here they are computed on import
instead. Coupling constants have no generator in the original, so they are read
from data/coupling.json (extracted from Coupling.mat).

All arrays are 0-indexed numpy arrays of length N_CPT. Compartment k in the
MATLAB code (1-indexed) is index k-1 here.

Some of its constants (the names in capitals) may be rebound between runs, as
in `multi.V_NA = 74.0`, and the runs, the workers and the caches follow (#321);
not while a run is going on in another thread. The others are refused with an
error that says why. docs/models.md lists both (_watch.SUPPORTED and
_watch.REFUSED). A container in one must not be changed in place, and
importlib.reload of an msoaxon module is unsupported.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Constants.m
(the other MATLAB files: the same address with their name)
"""

import json
import pathlib
from collections.abc import Iterable
from typing import Any, NamedTuple

import numpy as np

from msoaxon import _checks, _watch

N_CPT = 45  # 1 soma, 2 AIS, 21 internodes, 21 nodes
V_REST_REF = -68.0  # resting potential used to compute the fractions [mV]


def _alternating(internode: float, node: float) -> np.ndarray:
    """Returns the 42 axon compartments after soma + 2 AIS.

    They alternate: internode, node, internode, ...
    """
    return np.tile([internode, node], 21)


# --- Channel densities, Lehnert et al 2014 Table 2 [nS/um^2] -----------------
G_NA = np.concatenate([[0.2, 4, 4], _alternating(0, 4)]).astype(float)
G_KHT = np.zeros(N_CPT)
G_KHT[0] = 0.1
G_KLT = np.concatenate([[1.55, 1.55, 1.55], _alternating(0, 1.55)])
G_H = np.concatenate([[0.02, 0.02, 0.02], np.zeros(42)])
G_LK = np.concatenate([[0.0005, 0.0005, 0.0005], _alternating(0.0002, 0.05)])


# --- Steady-state gating functions shared by both models ---------------------
# V in mV; each returns the open fraction at steady state. Sources as msoAxon.m
# gives them (Lehnert et al 2014 used the same channel models).


# The gate and rate functions below have no wrapper, so each makes its own
# doubles. With a voltage, a gate or a factor given as one np.float16,
# np.float32 or np.longdouble (or a 0-d array of one), NumPy computed in
# that type: taum(np.float16(-60.3)) gave 0.0463 where the same value as a
# float gives 0.04632679. Now each such number is the double of its value
# (_checks.double); a voltage is then `mv` in the body. An array of several
# numbers stays as it is. A Python float, the usual argument, costs one
# look at its type. No run calls these functions: Rust has the gates.
_d = _checks.double


def minf(
    V: np.ndarray | float, vhalf: float = 46.0, k: float = -11.0
) -> np.ndarray | float:
    """Na activation: Scott et al 2010.

    Args:
        V: Membrane potential [mV].
        vhalf: The negated midpoint [mV] (default: -46 mV).
        k: The slope factor, negative [mV] (default: -11 mV).

    Returns:
        The steady-state open fraction.
    """
    mv = V if type(V) is float else _d(V)
    vhalf = vhalf if type(vhalf) is float else _d(vhalf)
    k = k if type(k) is float else _d(k)
    return 1.0 / (1.0 + np.exp((mv + vhalf) / k))


# Na steady-state inactivation (hinf below): its slope [mV] and two
# midpoints [mV]. NA_VHALF_DEFAULT is msoAxon.m's and TwoCpt.m's, and every
# default uses it. NA_VHALF_SCOTT_2010 is the somatic midpoint Scott, Mathews
# & Golding 2010 (J Neurosci 30:2039) measured; with the same slope it gives
# about 92% of channels inactivated at their resting potential, -58 mV
# (#79). Select it with soma_na_vhalf, or multi.SCOTT_2010_NA and
# two.SCOTT_2010_NA.
NA_H_SLOPE = 7.77
NA_VHALF_DEFAULT = -62.5
NA_VHALF_SCOTT_2010 = -77.0


def hinf(V: np.ndarray | float, vhalf: float = 62.5) -> np.ndarray | float:
    """Na inactivation: Scott et al 2010.

    Args:
        V: Membrane potential [mV].
        vhalf: The negated midpoint [mV] (default: -62.5 mV).

    Returns:
        The steady-state open fraction.
    """
    mv = V if type(V) is float else _d(V)
    vhalf = vhalf if type(vhalf) is float else _d(vhalf)
    return 1.0 / (1.0 + np.exp((mv + vhalf) / NA_H_SLOPE))


def na_open(
    m: np.ndarray | float,
    h: np.ndarray | float,
    g: np.ndarray | float = 1.0,
) -> np.ndarray | float:
    """Returns the Na conductance g * m^4 * (0.993 h + 0.007).

    The 0.007 is the non-inactivating fraction of the channels. The
    float order is the one every copy of this expression had, left to
    right, so g multiplies m**4 before the inactivation term; a caller
    multiplying the result by a driving force keeps msoAxon.m's order,
    which the golden traces and the Rust port depend on. The default
    g = 1 leaves the bits unchanged (x * 1.0 == x).

    Args:
        m: Na activation.
        h: Na inactivation.
        g: The maximal conductance (any units); 1 gives the open
            fraction itself.

    Returns:
        g times the open fraction, in g's units.
    """
    m = m if type(m) is float else _d(m)
    h = h if type(h) is float else _d(h)
    g = g if type(g) is float else _d(g)
    return g * m**4 * (0.993 * h + 0.007)


def pinf(
    V: np.ndarray | float, vhalf: float = 23.0, k: float = 6.0
) -> np.ndarray | float:
    """KHT activation: Rothman & Manis 2003's slow variable p, alone.

    Their KHT is 0.85 n^2 + 0.15 p, n fast and p slow; msoAxon.m keeps p
    alone with weight 1, though Lehnert et al 2014 describe their model as
    Rothman & Manis "without a slow activation variable".

    Args:
        V: Membrane potential [mV].
        vhalf: The negated midpoint [mV] (default: -23 mV).
        k: The slope factor [mV] (default: 6 mV).

    Returns:
        The steady state of the gate; the open fraction is p_open of it.
    """
    mv = V if type(V) is float else _d(V)
    vhalf = vhalf if type(vhalf) is float else _d(vhalf)
    k = k if type(k) is float else _d(k)
    return 1.0 / (1.0 + np.exp(-(mv + vhalf) / k))


def p_open(p: np.ndarray | float, power: float = 1.0) -> np.ndarray | float:
    """Returns the KHT open fraction p^power, for power 1 or 2 (gate_fits)."""
    p = p if type(p) is float else _d(p)
    power = power if type(power) is float else _d(power)
    return p * p if power == 2.0 else p


def winf(V: np.ndarray | float) -> np.ndarray | float:
    """KLT activation: Mathews et al 2010.

    Args:
        V: Membrane potential [mV].

    Returns:
        The steady-state open fraction.
    """
    mv = V if type(V) is float else _d(V)
    return 1.0 / (1.0 + np.exp((mv + 57.34) / -11.7))


def zinf(V: np.ndarray | float) -> np.ndarray | float:
    """KLT inactivation: Mathews et al 2010.

    Args:
        V: Membrane potential [mV].

    Returns:
        The steady-state open fraction; never below 0.27 (the
        non-inactivating part).
    """
    mv = V if type(V) is float else _d(V)
    return (1 - 0.27) / (1.0 + np.exp((mv + 67.0) / 6.16)) + 0.27


def ainf(
    V: np.ndarray | float, vhalf: float = 80.4, k: float = 0.1
) -> np.ndarray | float:
    """Activation of the h current: Baumann et al 2013, their dorsal fit.

    Args:
        V: Membrane potential [mV].
        vhalf: The negated midpoint [mV] (default: -80.4 mV).
        k: One over the slope factor [1/mV] (default: 10 mV's).

    Returns:
        The steady-state open fraction.
    """
    mv = V if type(V) is float else _d(V)
    vhalf = vhalf if type(vhalf) is float else _d(vhalf)
    k = k if type(k) is float else _d(k)
    return 1.0 / (1.0 + np.exp(k * (mv + vhalf)))


# Whole-cell h activation curves of gerbil MSO cells, off by default (#246):
# midpoint and slope factor [mV], power 1, each corrected for its liquid
# junction potential by its authors. Select them with the presets of multi
# and two (BAUMANN_2013_VENTRAL_H, KHURANA_2012_H, KO_2016_H).
# - Baumann et al 2013, Methods, "Modeling": the ventral (high-frequency) fit,
#   printed as exp(0.095 (V + 75.5)); P22, 32 C. The default above is their
#   dorsal fit.
# - Khurana et al 2012, Fig 5B: mature cells (older than P18), 35 C. Their
#   Results text also gives -61 mV. Their conductances were taken with a
#   reversal potential of -38 mV (Methods), measured in their 2011 study.
# - Ko et al 2016, Results (Fig 2d-e): P18-23, at room temperature. The soma's
#   curve, and the axon's own, measured in the axon initial segment only; the
#   two do not differ significantly (p = 0.74 and 0.16).
IH_VENTRAL_BAUMANN_2013 = (-75.5, 1 / 0.095)
IH_KHURANA_2012 = (-60.0, 7.5)
E_H_KHURANA_2012 = -38.0
IH_KO_2016 = (-65.7, 8.7)
IH_AXON_KO_2016 = (-64.4, 10.0)

# taua's numbers (c, a, v, w) [ms, ms, mV, mV^2] at 32 C, as membrane()'s and
# get_params's ih_tau_fit takes them: c + a exp(-(V - v)^2 / w). Both are
# Baumann et al 2013's; neither Khurana et al 2012 nor Ko gives a tau(V).
IH_TAU_DORSAL_BAUMANN_2013 = (79.0, 417.0, -61.5, 800.0)
IH_TAU_VENTRAL_BAUMANN_2013 = (65.0, 292.0, -62.5, 722.0)


# The KHT current of gerbil MSO cells, off by default (#246): Nabel et al
# 2019, Methods, "Compartmental Modeling": I = g X^2 (V - E_K), X_inf = 1 /
# (1 + exp(-(V + 44.9) / 30)), the square fitted to whole-cell peak
# activation (P45-65, 34-36 C, 14 mV junction potential corrected). Midpoint
# and slope factor [mV] and power; tau [ms] is a constant they assumed (they
# ran 0.8 and 1.5, and report 0.8's results). Their model beside KLT has the
# same density in every compartment, 0.5449 mS/cm^2, here in nS/um^2. Select
# the gate with multi.NABEL_2019_KHT or two.NABEL_2019_KHT.
KHT_NABEL_2019 = (-44.9, 30.0, 2)
KHT_TAU_NABEL_2019 = 0.8
G_KHT_NABEL_2019 = 0.005449


# The h reversal potential of both models [mV]. ih_reversal changes it (#248).
E_H = -35.0


def _floats(values: Iterable[Any], name: str = "value") -> tuple[float, ...]:
    """Returns the values as floats, if they are plain numbers (#431).

    float("0.5") would take a string for the number in it, and float(True)
    True for 1.

    Raises:
        TypeError: For what is no plain number among them, naming `name`
            (_checks.only_plain), and for what is no sequence.
    """
    _checks.only_plain(name, values)
    return tuple(map(float, map(_checks.scalar, values)))


def h_reversal(
    ih_reversal: float, e_k: float = -90.0, e_na: float = 69.0
) -> float | None:
    """Checks ih_reversal of membrane() and get_params (#248).

    Args:
        ih_reversal: The h reversal potential [mV].
        e_k: The K reversal potential it must be above [mV]: membrane() gives
            the multi module's V_K of now.
        e_na: The Na reversal potential it must be below [mV]: V_NA of now.

    Returns:
        It as a float, or None if it is the default, E_H.

    Raises:
        ValueError: If it is not a number between E_K and E_Na (-90 and 69
            mV unless given others): h is a mixed Na and K current.
    """
    _checks.check_number(ih_reversal=ih_reversal)
    if not e_k < ih_reversal < e_na:
        raise ValueError(
            f"ih_reversal must be between E_K ({e_k:g} mV) and E_Na "
            f"({e_na:g} mV), got {ih_reversal}"
        )
    return None if ih_reversal == E_H else float(ih_reversal)


def h_axon_curve(
    ih_axon_curve: tuple[float, float] | None,
) -> tuple[float, float] | None:
    """Checks ih_axon_curve of membrane() and get_params (#246).

    Args:
        ih_axon_curve: The axon's h activation midpoint and slope factor
            [mV], or None: the soma's.

    Returns:
        The curve as floats, or None.

    Raises:
        ValueError: If it is not two finite numbers, the second > 0.
    """
    if ih_axon_curve is None:
        return None
    try:
        curve = _floats(ih_axon_curve, "ih_axon_curve")
    except (TypeError, OverflowError) as error:
        if _checks.is_bool(error) or isinstance(error, _checks.NotPlainError):
            raise  # not a pair, or not of numbers
        curve = ()
    if (
        len(curve) != 2
        or not np.all(np.isfinite(curve))
        or not (curve[1] > 0 and 1 / curve[1] < np.inf)
    ):
        raise ValueError(
            "ih_axon_curve must be two finite numbers, the midpoint and the "
            f"slope factor > 0 [mV], got {ih_axon_curve!r}"
        )
    return curve


@_checks.own
class HTau(NamedTuple):
    """One time constant of the two-gate h current, as printed (#248).

    tau(V) = num / (a (V - v_a) / (1 - exp(-(V - v_a) / k_a))
    + b exp(-(V - v_b) / k_b)) [ms], at 35 C; v_a, k_a, v_b, k_b in mV.
    """

    num: float
    a: float
    v_a: float
    k_a: float
    b: float
    v_b: float
    k_b: float


@_checks.own
class TwoGateH(NamedTuple):
    """Two h gates with one steady state: membrane()'s ih_two_gate (#248)."""

    fast_share: float  # the fast gate's part of the conductance, 0 to 1
    fast: HTau
    slow: HTau


# The two-gate h current of Khurana et al 2011, Methods, "Computational
# modeling" (J Neurosci 31:8936), off by default (#248): 65% fast, 35% slow,
# fitted to their voltage clamp of gerbil MSO cells (P18-22, 35 C, 9 mV
# junction potential corrected). They print neither the fitted data nor its
# errors, nor a Q10. Their maximal conductance is 70 nS and their reversal
# potential -37 mV. At -100 mV the time constants are 22.7 and 115 ms; Khurana
# et al 2012 measured 26.3 ms (74% of the current) and 190 ms. Select it with
# KHURANA_2011_H of multi or two; KHURANA_2012_H has the two gates too.
IH_KHURANA_2011 = (-60.3, 7.3)
E_H_KHURANA_2011 = -37.0
IH_TWO_GATE_KHURANA_2011 = TwoGateH(
    0.65,
    HTau(1e4, 7.4, -60.0, 0.8, 65.0, -56.0, 23.0),
    HTau(1e6, 56.0, -59.0, 0.8, 0.24, 68.0, 16.0),
)


@_checks.own
class GateFits(NamedTuple):
    """The gate numbers a whole-cell preset replaces (#246).

    The defaults are the literals of ainf, taua and pinf.
    """

    ih_k: float = 0.1  # ainf's k [1/mV]
    ih_tau: tuple[float, ...] = (79.0, 417.0, 61.5, 800.0)  # taua's c, a, v, w
    kht_vhalf: float = 23.0  # pinf's vhalf [mV]
    kht_k: float = 6.0  # pinf's k [mV]
    kht_power: float = 1.0  # p_open's power, 1 or 2
    kht_tau: float = 0.0  # a constant time constant [ms]; 0: taup's
    two_gate: TwoGateH | None = None  # replaces ih_tau by two gates (#248)
    e_h: float | None = None  # multi's h reversal [mV]; None: its V_H (#248)
    # multi's h midpoint and slope factor [mV] in the axon; None: the soma's
    ih_axon: tuple[float, float] | None = None


GATE_FITS = GateFits()  # the default


def gate_fits(
    ih_slope: float,
    ih_tau_fit: tuple[float, ...],
    kht: tuple[float, float, float, float | None] = (-23.0, 6.0, 1, None),
) -> GateFits:
    """Checks the h and KHT fits of membrane() and get_params.

    Args:
        ih_slope: The h activation's slope factor [mV].
        ih_tau_fit: taua's (c, a, v, w), v with its own sign.
        kht: kht_vhalf, kht_slope, kht_power and kht_tau.

    Returns:
        The GateFits, in the form the gating functions take.

    Raises:
        ValueError: If a value is not a finite number, or a slope, c, w or
            kht_tau is not > 0, or a is negative (a time constant must be
            > 0), or kht_power is not 1 or 2.
    """
    vhalf, slope, power, tau = kht
    _checks.check_number(ih_slope=ih_slope, kht_vhalf=vhalf, kht_slope=slope)
    if tau is not None:
        _checks.check_number(kht_tau=tau)
    if not (np.isfinite(ih_slope) and ih_slope > 0 and 1 / ih_slope < np.inf):
        raise ValueError(f"ih_slope must be finite and > 0, got {ih_slope}")
    try:
        fit = _floats(ih_tau_fit, "ih_tau_fit")
    except (TypeError, OverflowError) as error:
        if _checks.is_bool(error) or isinstance(error, _checks.NotPlainError):
            raise  # not four values, or not numbers
        fit = ()
    if (
        len(fit) != 4
        or not np.all(np.isfinite(fit))
        or min(fit[0], fit[3]) <= 0
        or fit[1] < 0
    ):
        raise ValueError(
            "ih_tau_fit must be four finite numbers (c, a, v, w) with c and w "
            f"> 0 and a >= 0, got {ih_tau_fit}"
        )
    if not np.isfinite(vhalf):
        raise ValueError(f"kht_vhalf must be finite, got {vhalf}")
    if not (np.isfinite(slope) and slope > 0):
        raise ValueError(f"kht_slope must be finite and > 0, got {slope}")
    if power not in (1, 2):
        raise ValueError(f"kht_power must be 1 or 2, got {power}")
    if tau is not None and not (np.isfinite(tau) and tau > 0):
        raise ValueError(f"kht_tau must be finite and > 0, got {tau}")
    c, a, v, w = fit
    return GateFits(
        1.0 / float(ih_slope),
        (c, a, -v, w),
        -float(vhalf),
        float(slope),
        float(power),
        float(tau or 0.0),
    )


# What two_gate_h accepts in an HTau: several decades around the numbers of
# Khurana et al 2011, so that no step of tau_ih, or of its slope in Rust, meets
# a float's limits from -200 to +100 mV, or the time constant is refused as out
# of its own range (an extreme rate factor). Midpoints inside that range and
# slope factors of at least 0.5 mV keep both exponents within 600. Each term of
# the sum that is not 0 is then between 1e-270 and 1e267, and num over the sum
# between 1e-270 and 1e279; normal floats are 1e-307 to 1e308. Between two whole
# mV a term moves by at most a factor of e from the nearer one, so a time
# constant checked at whole mV cannot have a pole between them.
_HTAU_LIMITS = {
    "num": (1e-3, 1e9),
    "a": (1e-9, 1e6),
    "v_a": (-200.0, 100.0),
    "k_a": (0.5, 100.0),
    "b": (1e-9, 1e6),
    "v_b": (-200.0, 100.0),
    "k_b": (0.5, 100.0),
}


def two_gate_h(
    two_gate: TwoGateH | None, ih_tau_fit: tuple[float, ...], q: float = 1.0
) -> TwoGateH | None:
    """Checks ih_two_gate of membrane() and get_params, and returns it (#248).

    Args:
        two_gate: The setting, or None: one gate.
        ih_tau_fit: The single gate's time constant, which two_gate replaces.
        q: The h gates' rate factor.

    Returns:
        The setting as floats, or None.

    Raises:
        ValueError: If two_gate does not have the form of TwoGateH, if
            ih_tau_fit is not its default too, if fast_share is outside [0,
            1], or if either time constant has a number outside
            _HTAU_LIMITS (a or b may also be 0), or is not between 1e-9 and
            1e12 ms at every whole mV from -200 to +100.
    """
    if two_gate is None:
        return None
    if tuple(ih_tau_fit) != IH_TAU_DORSAL_BAUMANN_2013:
        raise ValueError(
            "pass ih_two_gate or ih_tau_fit, not both: ih_two_gate has its own "
            "time constants"
        )
    try:
        share, *taus = two_gate
        fast, slow = (HTau(*_floats(tau, "ih_two_gate")) for tau in taus)
        out = TwoGateH(*_floats([share], "ih_two_gate"), fast, slow)
    except (TypeError, ValueError, OverflowError) as error:
        if _checks.is_bool(error) or isinstance(error, _checks.NotPlainError):
            raise
        raise ValueError(
            "ih_two_gate must be a constants.TwoGateH (fast_share, fast, "
            "slow), fast and slow each the seven finite numbers of HTau, got "
            f"{two_gate!r}"
        ) from None
    if not 0.0 <= out.fast_share <= 1.0:
        raise ValueError(
            f"ih_two_gate's fast_share must be in [0, 1], got {out.fast_share}"
        )
    v = np.arange(-200.0, 101.0)
    for name, tau in (("fast", fast), ("slow", slow)):
        what = f"ih_two_gate's {name} time constant"
        for key, (low, high) in _HTAU_LIMITS.items():
            x = getattr(tau, key)
            zero = x == 0 and key in ("a", "b")
            if not (zero or low <= x <= high):
                raise ValueError(
                    f"{what}: {key} must be {'0 or ' * (key in ('a', 'b'))}"
                    f"between {low:g} and {high:g}, got {x}"
                )
        with np.errstate(all="ignore"):
            ms = tau_ih(v, q, tau)
        if not np.all((ms >= 1e-9) & (ms <= 1e12)):
            raise ValueError(
                f"{what} must be between 1e-9 and 1e12 ms at every whole mV "
                f"from -200 to +100 (rate factor {q}), got {tau}"
            )
    return out


# --- Gating time constants [ms] at 35 C, shared by both models ---------------
# The expressions follow msoAxon.m and TwoCpt.m term for term, and the golden
# traces pin the results. The 2-CPT model holds z at rest and never uses tauz.
#
# Every time constant takes a rate factor q (default 1.0), the Q10 factor of
# membrane()'s temperature knob: q > 1 is faster, and q = 1.0 leaves every bit
# unchanged (x / 1.0 == x). The factor is applied where the Rust right-hand
# side can apply it with the numbers it already takes
# (rust/msoaxon-engine/src/core.rs): it multiplies taum's and tauh's divisor,
# divides taup's and taua's temperature factor, and divides the numerator and
# constant of tauw and tauz. Keep _fast._gating in step.
_P_TEMP = 3 ** ((22 - 35) / 10)  # Q10 of 3 from 22 C
_A_TEMP = 3 ** ((32 - 35) / 10)  # Q10 of 3 from 32 C


def taum(V: np.ndarray | float, q: float = 1.0) -> np.ndarray | float:
    """Na activation: Scott et al 2010 in msoAxon.m.

    TwoCpt.m credits Rothman-Manis.

    Args:
        V: Membrane potential [mV].
        q: The rate factor (see above).

    Returns:
        The time constant [ms].
    """
    mv = V if type(V) is float else _d(V)
    q = q if type(q) is float else _d(q)
    return (0.141 + (-0.0826 / (1 + np.exp((-20.5 - mv) / 10.8)))) / (3 * q)


def tauh(V: np.ndarray | float, q: float = 1.0) -> np.ndarray | float:
    """Na inactivation: Scott et al 2010.

    Args:
        V: Membrane potential [mV].
        q: The rate factor (see above).

    Returns:
        The time constant [ms].
    """
    mv = V if type(V) is float else _d(V)
    q = q if type(q) is float else _d(q)
    return (4 + (-3.74 / (1 + np.exp((-40.6 - mv) / 5.05)))) / (3 * q)


def taup(
    V: np.ndarray | float, q: float = 1.0, tau: float = 0.0
) -> np.ndarray | float:
    """KHT activation: Rothman & Manis 2003, 22 C adjusted to 35 C.

    Args:
        V: Membrane potential [mV].
        q: The rate factor (see above).
        tau: A constant in place of their fit, at 35 C [ms]; 0: the fit.

    Returns:
        The time constant [ms].
    """
    mv = V if type(V) is float else _d(V)
    q = q if type(q) is float else _d(q)
    tau = tau if type(tau) is float else _d(tau)
    # a float16 or float32 factor or constant: its double
    if tau:
        return tau / q
    return (_P_TEMP / q) * (
        100 / (4 * np.exp((mv + 60) / 32) + 5 * np.exp(-(mv + 60) / 22)) + 5
    )


def tauw(V: np.ndarray | float, q: float = 1.0) -> np.ndarray | float:
    """KLT activation: Mathews et al 2010.

    Args:
        V: Membrane potential [mV].
        q: The rate factor (see above).

    Returns:
        The time constant [ms].
    """
    mv = V if type(V) is float else _d(V)
    q = q if type(q) is float else _d(q)
    return (21.5 / q) / (
        6 * np.exp((mv + 60) / 7) + 24 * np.exp(-(mv + 60) / 50.6)
    ) + 0.35 / q


def tauz(V: np.ndarray | float, q: float = 1.0) -> np.ndarray | float:
    """KLT inactivation: Mathews et al 2010.

    Args:
        V: Membrane potential [mV].
        q: The rate factor (see above).

    Returns:
        The time constant [ms].
    """
    mv = V if type(V) is float else _d(V)
    q = q if type(q) is float else _d(q)
    return (170 / q) / (
        5 * np.exp((mv + 60) / 10) + np.exp(-(mv + 70) / 8)
    ) + 10.7 / q


def taua(
    V: np.ndarray | float,
    q: float = 1.0,
    fit: tuple[float, ...] = (79.0, 417.0, 61.5, 800.0),
) -> np.ndarray | float:
    """Activation of the h current: Baumann et al 2013, their dorsal fit.

    Measured at 32 C, adjusted to 35 C.

    Args:
        V: Membrane potential [mV].
        q: The rate factor (see above); membrane()'s Ih time-constant
            scale divides it.
        fit: (c, a, v, w) of c + a exp(-(V + v)^2 / w), v negated
            (GateFits.ih_tau).

    Returns:
        The time constant [ms].
    """
    mv = V if type(V) is float else _d(V)
    q = q if type(q) is float else _d(q)
    c, a, v, w = fit
    return (_A_TEMP / q) * (c + a * np.exp(-((mv + v) ** 2) / w))


# Where tau_ih's exponents stop growing: beyond any from -200 to +100 mV
# (_HTAU_LIMITS). Else a run that leaves that range could meet 0 * inf in a
# term that is off. two_gate_h.rs has the same number.
_MAX_EXP = 650.0


def _linoid(x: np.ndarray | float) -> np.ndarray | float:
    """Returns x / (1 - exp(-x)): 1 at x = 0, and no overflow anywhere."""
    y = np.abs(x)
    with np.errstate(invalid="ignore"):
        r = (
            y
            * np.exp(np.maximum(np.minimum(x, 0.0), -_MAX_EXP))
            / -np.expm1(-y)
        )
    return np.where(y == 0.0, 1.0, r)[()]


def tau_ih(V: np.ndarray | float, q: float, tau: HTau) -> np.ndarray | float:
    """A time constant of the two-gate h current (#248; see HTau).

    Args:
        V: Membrane potential [mV].
        q: The rate factor, as taua's; the numbers are at 35 C, so there is
            no temperature factor of its own.
        tau: Its numbers.

    Returns:
        The time constant [ms].
    """
    mv = V if type(V) is float else _d(V)
    q = q if type(q) is float else _d(q)
    return (tau.num / q) / (
        tau.a * tau.k_a * _linoid((mv - tau.v_a) / tau.k_a)
        + tau.b * np.exp(np.minimum(-(mv - tau.v_b) / tau.k_b, _MAX_EXP))
    )


def h_open(
    a: np.ndarray | float, b: np.ndarray | float, fast_share: float
) -> np.ndarray | float:
    """The h open fraction: fast_share a + (1 - fast_share) b (#248).

    In a form that is exactly a when the slow gate b equals the fast gate a,
    so at rest the two-gate current is the steady state's to the last bit.

    No run calls this: Rust has the same expression of its own. It is a
    public function, and tests check its behaviour directly (#439).
    """
    a = a if type(a) is float else _d(a)
    b = b if type(b) is float else _d(b)
    fast_share = fast_share if type(fast_share) is float else _d(fast_share)
    return b + fast_share * (a - b)


# --- M-type (Kv7) K current, off by default (#85) ----------------------------
# Neither MATLAB model has one. The gate u is Jing et al. 2025's (J Comput
# Neurosci, doi:10.1007/s10827-025-00902-9, Appendix), after Kuba et al. 2015
# (Nat Commun 6:8815): u_inf = a / (a + b) and tau_u = 0.36 / (a + b), with
# a = R (V + 30) / (1 - exp(-(V + 30) / 9)), b = -R (V + 30) / (1 - exp((V +
# 30) / 9)), R = 0.001 /ms/mV, I_M = g u (V - E_K). With both rates equal,
# u_inf is the Boltzmann below and a + b = R x coth(x / 18), x = V + 30.
# These are Mainen & Sejnowski 1996's M-current rates (km.mod), whose Q10 of
# 2.3 from 23 C to 35 C would give 2.3^-1.2 = 0.3681 in place of 0.36.
#
# Decision (JJ, 6 Dec 2026, #85): the factor is Jing's 0.36, not
# 2.3^-1.2 (tau_u at -58 mV: 11.76 ms, Jing's "12 ms", against 12.02).
#
# Two departures from km.mod, both deliberate:
# - km.mod, as both the author and the reviewer of #176 recall it (the file
#   could not be fetched to check), also scales the conductance by its
#   temperature factor, gk = tadj * gbar * u (x 2.72 at 35 C). Here the
#   factor is on tau only (JJ, 6 Dec 2026: no temperature factor on gM),
#   and the density is the caller's g as given. A gM taken from km.mod's
#   gbar, or from a model that kept that line, is therefore 2.72 x smaller
#   than the g it acts as there.
# - Away from 35 C, tau_u follows the repo's rate factor q (membrane()'s
#   q10, 3 by default), as every other gate does, not km.mod's Q10 of 2.3.
_U_TEMP = 0.36  # Jing et al. 2025, Appendix: tau_u = 0.36 / (a + b)


def uinf(V: np.ndarray | float) -> np.ndarray | float:
    """M-type K activation: a / (a + b) (Jing et al. 2025; km.mod), a Boltzmann.

    Args:
        V: Membrane potential [mV].

    Returns:
        The steady-state open fraction (0.043 at -58 mV, 0.020 at -65).
    """
    mv = V if type(V) is float else _d(V)
    return 1.0 / (1.0 + np.exp(-(mv + 30.0) / 9.0))


def tauu(V: np.ndarray | float, q: float = 1.0) -> np.ndarray | float:
    """M-type K activation time constant: Jing et al. 2025's 0.36 / (a + b).

    1 / (a + b) is even in x = V + 30, so it is computed from |x|, where
    exp(-|x| / 9) cannot overflow: d / (R |x| (2 - d)) with d = 1 - exp(-|x|
    / 9), taken as -expm1(-|x| / 9) so that it keeps its digits near x = 0.
    At x = 0 that is 0 / 0, and the limit 1 / (2 R 9) is returned instead.

    Args:
        V: Membrane potential [mV].
        q: The rate factor, as for the other gates: it divides the
            temperature factor, as taup's and taua's.

    Returns:
        The time constant [ms] (11.76 at -58 mV, 20.0 at -30).
    """
    mv = V if type(V) is float else _d(V)
    q = q if type(q) is float else _d(q)
    x = np.abs(mv + 30.0)
    d = -np.expm1(-x / 9.0)
    scale = _U_TEMP / q
    limit = scale / (2.0 * 0.001 * 9.0)
    if np.ndim(x) == 0:
        return limit if x == 0 else scale * (d / (0.001 * x * (2.0 - d)))
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = scale * (d / (0.001 * x * (2.0 - d)))
    return np.where(x == 0, limit, tau)


# --- Conductance fractions at rest -------------------------------------------
def _fractions(
    v_rest: float = V_REST_REF,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Returns the KLT, h, Na and KHT fractions of the resting conductance."""
    h = G_H * ainf(v_rest)
    na = na_open(minf(v_rest), hinf(v_rest), G_NA)
    kht = G_KHT * pinf(v_rest)
    klt = G_KLT * winf(v_rest) ** 4 * zinf(v_rest)
    total = klt + kht + na + h + G_LK
    safe = np.where(total != 0, total, 1.0)

    def frac(g: np.ndarray) -> np.ndarray:
        return np.where(total != 0, g / safe, 0.0)

    return frac(klt), frac(h), frac(na), frac(kht)


KLT_FRAC, H_FRAC, NA_FRAC, KHT_FRAC = _fractions()


# --- Geometry -----------------------------------------------------------------
# membrane surface area [um^2]; conical frustum for the tapered AIS, inner area
# for myelinated internodes. The 1.66/3 term is reproduced as written in
# Constants.m (likely meant 0.66/2) because the stored Area.mat was built from
# it.
SA = np.concatenate(
    [
        [
            8750.0,
            np.pi
            * (1.64 / 2 + 0.66 / 2)
            * np.sqrt((1.64 / 2 - 1.66 / 3) ** 2 + 10**2),
            np.pi * 10 * 0.66,
        ],
        _alternating(np.pi * 100 * 0.66, np.pi * 1 * 0.66),
    ]
)
SA_CM = SA * 1e-8  # [cm^2]
AREA_RATIO = SA_CM / SA_CM[0]

# compartment length [um]; soma treated as a cylinder as long as the sphere's
# diameter
L = np.concatenate(
    [[np.sqrt(8750 / np.pi), 10.0, 10.0], _alternating(100.0, 1.0)]
)
L_CM = L * 1e-4  # [cm]

# cross-sectional area [um^2], every compartment treated as a cylinder with the
# same SA
R_CYL = SA / (2 * np.pi * L)
XA = np.pi * R_CYL**2
XA_CM = XA * 1e-8  # [cm^2]


# --- Coupling constants (Coupling.mat) ---------------------------------------
_coupling = json.loads(
    (pathlib.Path(__file__).parent / "data" / "coupling.json").read_text()
)
COUPLING1 = np.array(_coupling["coupling1"])  # forward, length 44, index node-2
COUPLING2 = np.array(_coupling["coupling2"])  # backward


# The arrays above are shared by reference (e.g. membrane() hands them to the
# model unchanged), so an in-place edit would change every later run while the
# pre-stimulus cache keys stay the same. Make them read-only.
for _a in [v for v in list(globals().values()) if isinstance(v, np.ndarray)]:
    _a.flags.writeable = False

_watch.watch(__name__)  # caches are keyed by its constants (_watch.key)
