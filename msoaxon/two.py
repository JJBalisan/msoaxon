"""Two-compartment soma + axon model (port of TwoCpt.m and TwoCptODE.m).

State vector (11): V1, V2, w1, h1, w2, m1, m2, h2, p, a1, a2 — same order as the
MATLAB code, so x[:, 0] is the soma and x[:, 1] the axon compartment. With the
M-type K current on (gM1 or gM2 not 0, #85), the M gates u1, u2 follow: 13.
With the axon compartment's KHT on (gKHT2 not 0, #85), u1, u2 and its gate p2
follow: 14 (the M gates are then there whatever gM1 and gM2 are).
With the two-gate h current (ih_two_gate, #248) a1 and a2 are the fast gates,
and the slow ones, b1 and b2, come last: 2 more.
Currents are in pA, conductances in nS, capacitances in pF, time in ms.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m
(the other MATLAB files: the same address with their name)
"""

import dataclasses
import functools
import inspect
import math
import warnings
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np

from msoaxon import _checks, _common, _fast, _solve, constants as C, synaptic

# Goldwyn, Remme & Rinzel 2019 (PLoS Comput Biol 15:e1006476), the paper this
# model's coupling-constant framework comes from: their passive targets, which
# TwoCpt.m still carries as comments (%8.5, %-58) beside the values it replaced
# them with, and no KHT, since their model has none. This is not their whole
# model: the preset keeps TwoCpt.m's channels otherwise (somatic Na, h,
# gNa2 119 nS, E_K -90 and E_Na 69 mV, against their axon-only Na, no h,
# E_K -106 and E_Na 55 mV), so its results are TwoCpt.m at Goldwyn's passive
# targets, not Goldwyn's model's (PYTHON.md, "Lineage"; #162).
GOLDWYN_2019 = {"r1": 8.5, "tau_est": 0.34, "v0": -58.0, "gKHT": 0.0}

# Soma input resistance of TwoCpt.m [MOhm]: the default of r1 below.
R1_DEFAULT = 10.0

# Negated Na inactivation midpoint of constants.hinf's default (-62.5 mV).
NA_VHALF_NEG = 62.5
NA_VHALF = -NA_VHALF_NEG

# The Scott et al 2010 Na inactivation setting (#79): their somatic midpoint,
# -77 mV (constants.NA_VHALF_SCOTT_2010), at the soma only.
# two_cpt(**SCOTT_2010_NA); rest holds at v0 without a rebalance, since this
# model subtracts the resting currents. The default keeps -62.5 mV.
SCOTT_2010_NA = {"soma_na_vhalf": C.NA_VHALF_SCOTT_2010}

# Whole-cell h curves measured in MSO cells (#246), in every compartment with
# h; two_cpt(**KHURANA_2012_H). Rest holds at v0 without a
# rebalance, as above.
# Baumann et al 2013's ventral fit has its own time constant; Khurana et al
# 2012 publish no tau(V), so their preset takes Khurana et al 2011's two gates
# (#248); see multi.KHURANA_2012_H, also for its -38 mV.
# It also sets the h conductance, as multi's does: gh, the 70 nS Khurana
# et al measured over the whole cell, so here over both compartments. It
# stands outside the shared resting conductance, which moves input resistance,
# time constant and threshold (get_params). Baumann's is gating only: the h
# fractions h1 and h2 stay, so gh1 and gh2 fall as the resting open fraction
# rises.
GH_KHURANA_2012 = 70.0  # [nS]
BAUMANN_2013_VENTRAL_H = {
    "ih_vhalf": C.IH_VENTRAL_BAUMANN_2013[0],
    "ih_slope": C.IH_VENTRAL_BAUMANN_2013[1],
    "ih_tau_fit": C.IH_TAU_VENTRAL_BAUMANN_2013,
}
KHURANA_2012_H = {
    "ih_vhalf": C.IH_KHURANA_2012[0],
    "ih_slope": C.IH_KHURANA_2012[1],
    "ih_two_gate": C.IH_TWO_GATE_KHURANA_2011,
    "ih_reversal": C.E_H_KHURANA_2012,
    "gh": GH_KHURANA_2012,
}
# Ko et al 2016's curves, the soma's and, for the axon compartment, their axon
# initial segment's; with Khurana's 70 nS, the default time constant and -35 mV
# (see multi.KO_2016_H).
KO_2016_H = {
    "ih_vhalf": C.IH_KO_2016[0],
    "ih_slope": C.IH_KO_2016[1],
    "ih_axon_curve": C.IH_AXON_KO_2016,
    "gh": GH_KHURANA_2012,
}

# Khurana et al 2011's h current (#248): a fast gate (65%) and a slow one with
# their own time constants, and the 70 nS (gh) and -37 mV of their model.
KHURANA_2011_H = {
    "ih_vhalf": C.IH_KHURANA_2011[0],
    "ih_slope": C.IH_KHURANA_2011[1],
    "ih_two_gate": C.IH_TWO_GATE_KHURANA_2011,
    "ih_reversal": C.E_H_KHURANA_2011,
    "gh": GH_KHURANA_2012,
}

# Nabel et al 2019's KHT gate, measured in MSO cells (#246): X^2, part open
# near rest, with their constant time constant. Gating only, unlike multi's:
# gKHT stays the soma's KHT share of the resting conductance (0.46%) unless it
# is given. Their density over the 45-compartment model's soma is 48 nS, which
# two_cpt rejects at the default shares: with this gate it is 4.8 nS at -68 mV
# and 7.3 at -58, and the other channels leave 4.6 of the soma's 99 nS. To use
# gKHT=47.7, lower klt1 (0.5787) to 0.5766 at -68 mV or 0.5506 at -58, or h1
# (0.3729) to 0.3707 or 0.3447, or r1 to 9.5 or 6.2 MOhm.
NABEL_2019_KHT = {
    "kht_vhalf": C.KHT_NABEL_2019[0],
    "kht_slope": C.KHT_NABEL_2019[1],
    "kht_power": C.KHT_NABEL_2019[2],
    "kht_tau": C.KHT_TAU_NABEL_2019,
}

# TwoCptParams's fields of GateFits.ih_tau, in its order
_IH_TAU_FIELDS = ("ih_tau_c", "ih_tau_a", "ih_tau_v", "ih_tau_w")

# BDF solver settings of two_cpt. TwoCpt.m's ode15s options have rtol = atol =
# 1e-6; this is multi's 1e-8, because at 1e-6 native and exact differ by the
# golden traces' tolerance and which runs cross it depends on the platform.
# Unlike multi.mso_axon, whose max_step is a fraction of t_end, this model's is
# a fixed 0.1 ms.
RTOL = 1e-8
ATOL = 1e-8
MAX_STEP = 0.1  # [ms]

# _warn_if_unstable's leading eigenvalues [1/ms], by _fast.backend and the
# parameters' values, oldest dropped first. The warning's text is made per run,
# since two nodes can share parameter values.
_STABILITY: dict[tuple[object, ...], float] = {}
_STABILITY_SIZE = 64
# A leading eigenvalue above this counts as unstable [1/ms]. Stable rests lead
# with a slow mode at -0.0028 to -0.0033 (active-full: every stable node at
# -65 mV, and nodes 3 and 5 from -68 to -50 mV); the least unstable rest
# measured is +0.0088 (active-full, node 32, -65 mV).
_UNSTABLE_ABOVE = 1e-6


@dataclasses.dataclass(frozen=True, eq=False)
class TwoCptParams:
    """TwoCpt.m's parameter struct P, from get_params.

    eq=False keeps identity equality and hashing. Compartment 1 is the
    soma, 2 the axon node; conductances in nS, capacitances in pF.

    Attributes:
        couple12: Forward coupling constant, soma to axon.
        couple21: Backward coupling constant, axon to soma.
        gNa2: Axonal Na conductance [nS].
        gKHT: Somatic KHT conductance [nS].
        Vrest: Resting potential [mV].
        Elk: Leak reversal potential [mV].
        VK: K reversal potential of the KHT current [mV].
        EK: K reversal potential of the KLT current [mV].
        gC: Coupling conductance between the compartments [nS].
        gTot1: Total resting conductance of the soma [nS], which the
            shares divide; with get_params's gh set, h is not in it.
        gTot2: The same for the axon [nS].
        tau1: Soma time constant [ms].
        tau2: Axon time constant [ms].
        cap1: Soma capacitance [pF].
        cap2: Axon capacitance [pF].
        gKLT1: Somatic KLT conductance [nS].
        gKLT2: Axonal KLT conductance [nS].
        Vh: h reversal potential [mV].
        gh1: Somatic h conductance [nS].
        gh2: Axonal h conductance [nS].
        glk1: Somatic leak conductance [nS].
        glk2: Axonal leak conductance [nS].
        gNa1: Somatic Na conductance [nS].
        ENa: Na reversal potential [mV].
        IappLoc: The compartment (1 or 2) the stimulus enters.
        INa0_1: Somatic Na current at rest, subtracted [pA].
        INa0_2: Axonal Na current at rest, subtracted [pA].
        IKLT0_1: Somatic KLT current at rest, subtracted [pA].
        IKLT0_2: Axonal KLT current at rest, subtracted [pA].
        Ih0_1: Somatic h current at rest, subtracted [pA].
        IKHT0: Somatic KHT current at rest, subtracted [pA].
        Ih0_2: Axonal h current at rest, subtracted [pA].
        z_rest: KLT inactivation at rest, frozen in this model.
        na_vhalf1: Somatic Na inactivation midpoint, negated as
            constants.hinf takes it (62.5 for -62.5 mV).
        na_vhalf2: Axonal Na inactivation midpoint, negated likewise.
        gM1: Somatic M-type (Kv7) K conductance [nS] (#85); 0 with gM2 0
            is no M current, and the state keeps its 11 entries.
        gM2: Axonal M-type K conductance [nS].
        IM0_1: Somatic M current at rest, subtracted [pA].
        IM0_2: Axonal M current at rest, subtracted [pA].
        gKHT2: Axonal KHT conductance [nS] (#85); 0 is none, as TwoCpt.m.
        IKHT0_2: Axonal KHT current at rest, subtracted [pA].
        ih_vhalf: The soma's h activation midpoint, negated as constants.ainf
            takes it (80.4 for -80.4 mV; #246).
        ih_k: One over its slope factor [1/mV].
        ih_tau_c: The h time constant's fit c + a exp(-(V + v)^2 / w),
            as constants.taua takes it: c [ms].
        ih_tau_a: Its a [ms].
        ih_tau_v: Its v, negated [mV].
        ih_tau_w: Its w [mV^2].
        ih_vhalf2: The axon's h activation midpoint, negated likewise:
            ih_vhalf, unless get_params's ih_axon_curve sets it (#246).
        ih_k2: One over its slope factor [1/mV].
        kht_vhalf: The KHT activation midpoint, negated as
            constants.pinf takes it (23 for -23 mV; #246).
        kht_k: Its slope factor [mV].
        kht_power: The gate's power in the KHT currents, 1 or 2.
        kht_tau: Its constant time constant [ms]; 0 is constants.taup's.
    """

    couple12: float
    couple21: float
    gNa2: float
    gKHT: float
    Vrest: float
    Elk: float
    VK: float
    EK: float
    gC: float
    gTot1: float
    gTot2: float
    tau1: float
    tau2: float
    cap1: float
    cap2: float
    gKLT1: float
    gKLT2: float
    Vh: float
    gh1: float
    gh2: float
    glk1: float
    glk2: float
    gNa1: float
    ENa: float
    IappLoc: int
    INa0_1: float
    INa0_2: float
    IKLT0_1: float
    IKLT0_2: float
    Ih0_1: float
    IKHT0: float
    Ih0_2: float
    z_rest: float
    na_vhalf1: float = NA_VHALF_NEG
    na_vhalf2: float = NA_VHALF_NEG
    gM1: float = 0.0
    gM2: float = 0.0
    IM0_1: float = 0.0
    IM0_2: float = 0.0
    gKHT2: float = 0.0
    IKHT0_2: float = 0.0
    ih_vhalf: float = 80.4
    ih_k: float = 0.1
    ih_tau_c: float = 79.0
    ih_tau_a: float = 417.0
    ih_tau_v: float = 61.5
    ih_tau_w: float = 800.0
    kht_vhalf: float = 23.0
    kht_k: float = 6.0
    kht_power: float = 1.0
    kht_tau: float = 0.0
    ih_vhalf2: float = 80.4
    ih_k2: float = 0.1
    # not a field: TwoGateParams makes it one (#248)
    ih_two_gate: ClassVar[C.TwoGateH | None] = None

    @property
    def fits(self) -> C.GateFits:
        """The h and KHT fits, as multi.Membrane.fits."""
        return C.GateFits(
            self.ih_k,
            tuple(getattr(self, name) for name in _IH_TAU_FIELDS),
            self.kht_vhalf,
            self.kht_k,
            self.kht_power,
            self.kht_tau,
        )

    @property
    def has_m(self) -> bool:
        """Whether the M current is on: the state then has u1 and u2."""
        return self.gM1 != 0.0 or self.gM2 != 0.0

    @property
    def has_kht2(self) -> bool:
        """Whether the axon's KHT is on: the state then has u1, u2, p2."""
        return self.gKHT2 != 0.0

    @property
    def has_u(self) -> bool:
        """Whether the state has the M gates u1 and u2 (13 or 14 states)."""
        return self.has_m or self.has_kht2


@dataclasses.dataclass(frozen=True, eq=False)
class TwoGateParams(TwoCptParams):
    """TwoCptParams with the two-gate h current (#248).

    The state then ends with the slow h gates b1 and b2; a1 and a2 are the
    fast ones. A class of its own, so that a run without it has the
    parameters it always had.

    Attributes:
        ih_two_gate: The setting, as get_params takes it.
    """

    ih_two_gate: C.TwoGateH | None = None


def _fraction(name: str, x: float) -> None:
    """Raises ValueError unless x is in [0, 1] (NaN fails too)."""
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {x}")


def _finite(name: str, x: float, low: str | None = None) -> None:
    """Raises ValueError unless x is finite, and clears `low` if given.

    The bound is checked first, so 0, a negative value and NaN are
    reported against it, as _common.check_times reports t_end, and only
    an infinity as not finite. Without these checks a non-finite value,
    or a zero where get_params divides by the value, ran on to a
    LinAlgError in the rest check, after RuntimeWarnings from the
    right-hand side, neither of which named the argument (#170).

    Args:
        name: The argument's name, for the message.
        x: Its value.
        low: None for any finite value, "> 0" for a value that must be
            positive, ">= 0" for a conductance that may be switched off.
    """
    if low == "> 0" and not x > 0.0:
        raise ValueError(f"{name} must be > 0, got {x!r}")
    if low == ">= 0" and not x >= 0.0:
        raise ValueError(f"{name} must be >= 0, got {x!r}")
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {x!r}")


def _check_knobs(
    gC: float | None,
    couple12: float | None,
    couple21: float | None,
    area_ratio: float | None,
    gNa2: float | None,
    na_vhalf: tuple[float, float],
    m: tuple | None = None,
    h: tuple | None = None,
) -> None:
    """Rejects free-coupling arguments no cell could have.

    m and h, if given, are _check_m's and _check_gh's arguments, checked
    with the rest.

    The fractions are checked where get_params has applied model_type,
    since only the active channels share the resting conductance.

    Raises:
        ValueError: For a gC or area_ratio that is not finite and
            positive, a coupling constant outside (0, 1), a gNa2 that is
            negative or not finite, or a Na V-half that is not finite;
            NaN fails every check.
    """
    if gC is not None:
        _finite("gC", gC, "> 0")
    if area_ratio is not None:
        _finite("area_ratio", area_ratio, "> 0")
    for name, c in (("couple12", couple12), ("couple21", couple21)):
        if c is not None and not 0.0 < c < 1.0:
            raise ValueError(f"{name} must be in (0, 1), got {c}")
    if gNa2 is not None:
        _finite("gNa2", gNa2, ">= 0")
    for name, v in zip(
        ("soma_na_vhalf", "axon_na_vhalf"), na_vhalf, strict=True
    ):
        if v is None or not np.isfinite(v):
            raise ValueError(f"{name} must be finite, got {v}")
    if m is not None:
        _check_m(*m)
    if h is not None:
        _check_gh(*h)


def _klt_to_leak(
    kind: str, gKLT: float, Vr: float, z: float, EK: float
) -> float:
    """Returns the conductance that replaces one compartment's KLT.

    This model subtracts each current's value at rest and has Elk = Vrest,
    so a linear current g * (V - e) minus its own resting value is
    g * (V - Elk) whatever e is: the replacement is a bigger leak
    conductance and nothing else.

    Args:
        kind: "chord" or "slope".
        gKLT: The compartment's KLT conductance [nS].
        Vr: The resting potential [mV].
        z: The frozen KLT inactivation (the model holds it at rest).
        EK: The KLT reversal potential [mV].

    Returns:
        The added leak conductance [nS]: for "chord" the KLT conductance
        at rest, gKLT * w^4 * z; for "slope" the slope of this model's own
        steady-state KLT current gKLT * winf(V)^4 * z * (V - EK) at Vr
        (z frozen, unlike multi's, which follows zinf(V)).

    Raises:
        ValueError: For "slope", if the slope conductance is not
            positive (Vr well below EK).
    """
    if kind == "chord":
        return gKLT * C.winf(Vr) ** 4 * z

    def current(v: float) -> float:
        """Steady-state KLT current at v [pA]."""
        return gKLT * C.winf(v) ** 4 * z * (v - EK)

    h = 1e-3  # central difference [mV], as multi's
    g_eff = (current(Vr + h) - current(Vr - h)) / (2 * h)
    if gKLT > 0 and g_eff <= 0:
        raise ValueError(
            f"klt_to_leak='slope' needs a positive KLT slope conductance "
            f"at v0={Vr} mV, which it lacks below about E_K ({EK} mV)"
        )
    return g_eff


def _channels(
    node: int,
    model_type: str,
    klt1: float | None,
    klt2: float | None,
    h1: float | None,
    h2: float | None,
    na1: float | None,
    gNa2: float | None,
) -> tuple[float, float, float, float, float, float]:
    """Resolves the channel fractions and gNa2 for a model type.

    Each None takes the node lookup's value; a channel model_type
    switches off is 0 whatever was given.

    Returns:
        (klt1, klt2, h1, h2, na1, gNa2).

    Raises:
        ValueError: For a fraction outside [0, 1], or fractions that
            leave a compartment a negative leak conductance.
    """
    for name, f in (
        ("klt1", klt1),
        ("klt2", klt2),
        ("h1", h1),
        ("h2", h2),
        ("na1", na1),
    ):
        if f is not None:
            _fraction(name, f)  # even where model_type switches it off

    if model_type in ("active-KLT", "active-full", "active-KLT+H"):
        klt1 = C.KLT_FRAC[0] if klt1 is None else klt1
        klt2 = C.KLT_FRAC[node - 1] if klt2 is None else klt2
    else:
        klt1 = klt2 = 0.0

    if model_type in ("active-H", "active-full", "active-KLT+H"):
        h1 = C.H_FRAC[0] if h1 is None else h1
        h2 = C.H_FRAC[node - 1] if h2 is None else h2
    else:
        h1 = h2 = 0.0

    # 'Active-sodium' (capital A) is how TwoCpt.m spells it, so 'active-sodium'
    # gets no Na in this model. Kept as-is; see PYTHON.md, "Quirks kept on
    # purpose".
    if model_type in ("Active-sodium", "active-full"):
        na1 = C.NA_FRAC[0] if na1 is None else na1
        if gNa2 is None:
            # only nodes 3 and 5 were calibrated; TwoCpt.m uses 140 for every
            # other node
            gNa2 = {3: 119.0, 5: 25.5}.get(node, 140.0)
    else:
        na1 = 0.0
        gNa2 = 0.0

    for name, shares in (
        ("soma", klt1 + h1 + na1),
        ("axon", klt2 + h2),
    ):
        if shares > 1.0 + 1e-12:
            raise ValueError(
                f"the {name}'s KLT, h and Na fractions sum to {shares}: "
                "above 1 leaves it a negative leak conductance"
            )
    return klt1, klt2, h1, h2, na1, gNa2


def _check_open(what: str, knobs: str, x: float, Vr: float) -> None:
    """Raises ValueError if a gate is shut at rest.

    Its maximal conductance is the resting one over the open fraction x:
    for a steep curve x underflows to 0 and that is infinite. Below ATOL,
    the solver's error in the gate, it is finite but means nothing.

    Args:
        what: The current's name, for the message.
        knobs: The settings that shape the curve, with their values.
        x: The open fraction at rest.
        Vr: The resting potential [mV].
    """
    if not x >= ATOL:
        raise ValueError(
            f"{knobs} leave the {what} gate shut at v0={Vr} mV (open "
            f"fraction {x:.3g}, below {ATOL:g}), which is too "
            "small to derive a reliable maximal conductance from its share of "
            "the resting conductance"
        )


def _somatic_kht(
    model_type: str,
    gKHT: float | None,
    gTot1: float,
    p_rest: float,
    gate: tuple[float, C.GateFits],
) -> float:
    """Resolves the somatic KHT conductance for a model type.

    The default comes from the resting fractions, as every other
    conductance here does: KHT's share of the 45-compartment soma's resting
    conductance, at gTot1 and Vr. TwoCpt.m has 0.1 / SA(1) * 1000 (0.0114
    nS), which left KHT with no effect.

    Args:
        model_type: The channel set.
        gKHT: The conductance asked for [nS]; None: the default.
        gTot1: The soma's total resting conductance [nS].
        p_rest: The KHT open fraction at rest.
        gate: The resting potential [mV] and the fits, for the message.

    Returns:
        The conductance [nS]; 0 for a model type without KHT.

    Raises:
        ValueError: If gKHT is negative, NaN or infinite, or if it is None
            and the gate is shut at rest (_check_open).
    """
    if gKHT is not None:
        _finite("gKHT", gKHT, ">= 0")
    if model_type not in ("active-KHT", "active-full"):
        return 0.0
    if gKHT is not None:
        return gKHT
    Vr, fits = gate
    knobs = (
        f"kht_vhalf={-fits.kht_vhalf}, kht_slope={fits.kht_k} and "
        f"kht_power={fits.kht_power:g}"
    )
    _check_open("KHT", knobs, p_rest, Vr)
    return float(C.KHT_FRAC[0] * gTot1 / p_rest)


def _check_gh(
    gh: float | None, h1: float | None, h2: float | None, model_type: str
) -> None:
    """Rejects a fixed h conductance get_params can't use (#246).

    Raises:
        ValueError: If gh is negative or not finite, given with h1 or h2,
            which it replaces, or nonzero with a model type without h,
            which would otherwise run without it and give no sign of it.
    """
    if gh is None:
        return
    _finite("gh", gh, ">= 0")
    if h1 is not None or h2 is not None:
        raise ValueError(
            "pass gh or the h shares h1 and h2, not both: gh replaces the h "
            "conductance they give"
        )
    if gh and model_type not in ("active-H", "active-full", "active-KLT+H"):
        raise ValueError(
            'gh needs a model type with h ("active-H", "active-KLT+H" or '
            f'"active-full"), got {model_type!r}'
        )


def _h_current(
    g_rest: tuple[float, float],
    Vr: float,
    ih_vhalf: float,
    fits: C.GateFits,
    gh: float | None,
    ih_reversal: float,
    ih_axon_curve: tuple[float, float] | None,
) -> dict[str, float]:
    """Returns TwoCptParams's fields of the h current.

    Args:
        g_rest: The soma's and the axon's h conductance at rest [nS]; the
            maximal conductances are what gives it with this curve, or
            gh, split in this proportion.
        Vr: The resting potential [mV].
        ih_vhalf: The activation midpoint [mV].
        fits: Its slope and time constant (C.gate_fits).
        gh: The fixed maximal conductance of both together [nS], or None.
        ih_reversal: The reversal potential [mV].
        ih_axon_curve: The axon's midpoint and slope factor [mV], or None.

    Returns:
        Vh, gh1, gh2, Ih0_1, Ih0_2 and the ih_* fields.

    Raises:
        ValueError: If ih_vhalf is not finite, if the gate is shut at Vr
            and gh is None (_check_open), if gh's resting current
            overflows, or from C.h_reversal or C.h_axon_curve.
    """
    _finite("ih_vhalf", ih_vhalf)
    C.h_reversal(ih_reversal)
    Vh = float(ih_reversal)
    own = C.h_axon_curve(ih_axon_curve)
    ih_vhalf2, ih_k2 = (
        (-float(ih_vhalf), fits.ih_k) if own is None else (-own[0], 1 / own[1])
    )
    with np.errstate(over="ignore"):  # a steep curve: 0, and refused next
        a_rest = C.ainf(Vr, -ih_vhalf, fits.ih_k)
        # without an axon curve the same number, to the bit for a numpy
        # ih_vhalf too, which the float above would round differently
        a_rest2 = a_rest if own is None else C.ainf(Vr, ih_vhalf2, ih_k2)
    if gh is None:
        knobs = f"ih_vhalf={ih_vhalf} and ih_slope={1 / fits.ih_k:.6g}"
        _check_open("h", knobs, a_rest, Vr)
        if own is not None:
            _check_open("h", f"ih_axon_curve={own}", a_rest2, Vr)
        gh1, gh2 = g_rest[0] / a_rest, g_rest[1] / a_rest2
    else:
        # no division by a_rest: gh holds whatever the gate does at rest.
        # A model type without h has g_rest 0, 0 (and gh 0, _check_gh)
        axon = g_rest[1] / (sum(g_rest) or 1.0)
        gh1, gh2 = gh * (1.0 - axon), gh * axon
        if not math.isfinite(gh * (Vr - Vh)):
            raise ValueError(f"gh={gh!r} gives an infinite h current")
    return {
        "Vh": Vh,
        "gh1": gh1,
        "gh2": gh2,
        "Ih0_1": gh1 * (a_rest * (Vr - Vh)),
        "Ih0_2": gh2 * (a_rest2 * (Vr - Vh)),
        "ih_vhalf": -float(ih_vhalf),
        "ih_k": fits.ih_k,
        **dict(zip(_IH_TAU_FIELDS, fits.ih_tau, strict=True)),
        "ih_vhalf2": ih_vhalf2,
        "ih_k2": ih_k2,
    }


def _params_class(
    ih_two_gate: C.TwoGateH | None, ih_tau_fit: tuple[float, ...]
) -> Callable[..., TwoCptParams]:
    """Returns TwoCptParams, or TwoGateParams holding ih_two_gate (#248).

    Raises:
        ValueError: From constants.two_gate_h.
    """
    two_gate = C.two_gate_h(ih_two_gate, ih_tau_fit)
    if two_gate is None:
        return TwoCptParams
    return functools.partial(TwoGateParams, ih_two_gate=two_gate)


def _axonal_kht(
    model_type: str, gKHT2: float | None, p_rest: float, drive: float
) -> dict[str, float]:
    """Returns TwoCptParams's fields of the axon compartment's KHT (#85).

    TwoCpt.m has no KHT in the axon compartment, so the default is 0. The
    leak keeps its value, as with M: the resting KHT current is subtracted
    instead (IKHT0_2), so rest stays at v0.

    Args:
        model_type: The channel set; only those with KHT have it.
        gKHT2: The conductance asked for [nS]; None: 0.
        p_rest: The KHT open fraction at rest.
        drive: The KHT driving force at rest [mV].

    Returns:
        gKHT2 [nS] and IKHT0_2, its resting current [pA].

    Raises:
        ValueError: If gKHT2 is negative or not finite, or nonzero with a
            model type without KHT, which would otherwise run without it
            and give no sign of it.
    """
    if gKHT2 is not None:
        _finite("gKHT2", gKHT2, ">= 0")
        if gKHT2 and model_type not in ("active-KHT", "active-full"):
            raise ValueError(
                'gKHT2 needs a model type with KHT ("active-KHT" or '
                f'"active-full"), got {model_type!r}'
            )
    g = float(gKHT2 or 0.0)
    return {"gKHT2": g, "IKHT0_2": g * p_rest * drive}


def _somatic_leak(
    shares: float, gKHT: float, gTot1: float, p_rest: float
) -> float:
    """Returns what the channels leave of the soma's resting conductance.

    Args:
        shares: The KLT, h and Na fractions, summed.
        gKHT: The KHT conductance [nS].
        gTot1: The soma's total resting conductance [nS].
        p_rest: The KHT open fraction at rest.

    Returns:
        The leak conductance [nS].

    Raises:
        ValueError: If that leaves a negative leak conductance.
    """
    glk1 = (1 - shares) * gTot1 - gKHT * p_rest
    if glk1 < -1e-9 * gTot1:
        raise ValueError(
            "the soma's fractions and KHT leave it a negative leak conductance"
        )
    return glk1


def _check_m(
    gM1: float | None,
    gM2: float | None,
    axon_scales: tuple[float, float],
    swap: bool,
    klt_to_leak: str | None,
) -> None:
    """Rejects get_params's M and axon-scale arguments (#85).

    Raises:
        ValueError: For a gM that is negative or not finite, a scale
            that is not finite and > 0, or a KLT swap with klt_to_leak.
    """
    for name, g in (("gM1", gM1), ("gM2", gM2)):
        if g is not None:
            _finite(name, g, ">= 0")
    for name, x in zip(
        ("axon_cap_scale", "axon_leak_scale"), axon_scales, strict=True
    ):
        _finite(name, x, "> 0")
    if swap and klt_to_leak:
        raise ValueError(
            "pass klt_to_m / soma_klt_to_m or klt_to_leak, not both"
        )


def _m_channel(
    has_klt: bool,
    swap: bool,
    gKLT: float,
    IKLT0: float,
    gM: float | None,
) -> tuple[float, float, float]:
    """Resolves one compartment's KLT and M conductances (#85).

    Args:
        has_klt: Whether model_type has KLT (and so M).
        swap: Replace the compartment's KLT by M.
        gKLT: Its KLT conductance [nS].
        IKLT0: Its resting KLT current [pA].
        gM: The M conductance asked for [nS]; None: 0, or gKLT's value
            when swapping.

    Returns:
        (gKLT, IKLT0, gM): KLT's two zeroed by a swap, and gM.
    """
    if not has_klt:
        return gKLT, IKLT0, 0.0
    if swap:
        return 0.0, 0.0, float(gKLT if gM is None else gM)
    return gKLT, IKLT0, float(gM or 0.0)


def _klt_and_m(
    model_type: str,
    swaps: tuple[bool, bool],
    klt: tuple[float, float, float, float],
    gM: tuple[float | None, float | None],
    Vr: float,
    EK: float,
) -> dict[str, float]:
    """Returns TwoCptParams's KLT and M fields (#85).

    Args:
        model_type: The channel set; only those with KLT have M.
        swaps: (soma_klt_to_m, klt_to_m).
        klt: (gKLT1, IKLT0_1, gKLT2, IKLT0_2) before any swap.
        gM: (gM1, gM2) as asked for.
        Vr: The resting potential [mV].
        EK: The K reversal potential [mV].

    Returns:
        gKLT1, IKLT0_1, gKLT2, IKLT0_2, gM1, gM2, IM0_1 and IM0_2.

    Raises:
        ValueError: If an M conductance or a KLT -> M swap is asked for
            with a model type that has no KLT, which would otherwise
            run without the M current and give no sign of it.
    """
    has_klt = model_type in ("active-KLT", "active-full", "active-KLT+H")
    asked = [n for n, g in zip(("gM1", "gM2"), gM, strict=True) if g]
    asked += [
        n
        for n, on in zip(("soma_klt_to_m", "klt_to_m"), swaps, strict=True)
        if on
    ]
    if asked and not has_klt:
        raise ValueError(
            f"{', '.join(asked)} need a model type with KLT "
            f'("active-KLT", "active-KLT+H" or "active-full"), got '
            f"{model_type!r}: the M current exists only alongside KLT"
        )
    out = {}
    for k, swap, (g_in, i_in), m_in in zip(
        "12", swaps, (klt[:2], klt[2:]), gM, strict=True
    ):
        g, i0, m = _m_channel(has_klt, swap, g_in, i_in, m_in)
        out |= {f"gKLT{k}": g, f"IKLT0_{k}": i0, f"gM{k}": m}
        out[f"IM0_{k}"] = m * C.uinf(Vr) * (Vr - EK)
    return out


def get_params(
    v0: float,
    node: int,
    input_node: int,
    model_type: str,
    r1: float = R1_DEFAULT,
    tau_est: float = 0.71,
    *,
    gC: float | None = None,
    couple12: float | None = None,
    couple21: float | None = None,
    area_ratio: float | None = None,
    klt1: float | None = None,
    klt2: float | None = None,
    h1: float | None = None,
    h2: float | None = None,
    na1: float | None = None,
    gNa2: float | None = None,
    gKHT: float | None = None,
    soma_na_vhalf: float = NA_VHALF,
    axon_na_vhalf: float = NA_VHALF,
    klt_to_leak: str | None = None,
    gM1: float | None = None,
    gM2: float | None = None,
    klt_to_m: bool = False,
    axon_cap_scale: float = 1.0,
    axon_leak_scale: float = 1.0,
    soma_klt_to_m: bool = False,
    gKHT2: float | None = None,
    gh: float | None = None,
    ih_vhalf: float = -80.4,
    ih_slope: float = 10.0,
    ih_tau_fit: tuple[float, ...] = C.IH_TAU_DORSAL_BAUMANN_2013,
    kht_vhalf: float = -23.0,
    kht_slope: float = 6.0,
    kht_power: float = 1,
    kht_tau: float | None = None,
    ih_two_gate: C.TwoGateH | None = None,
    ih_reversal: float = C.E_H,
    ih_axon_curve: tuple[float, float] | None = None,
) -> TwoCptParams:
    """Ports getParam: the two-compartment parameters.

    The `node` lookup (Coupling.mat and the channel fractions of the
    45-compartment model) supplies every value a keyword leaves as
    None, so a call without keywords is TwoCpt.m's, except for gKHT. A
    keyword replaces that one value and nothing else, which makes the
    coupling plane sweepable; see two_cpt for an example.

    Args:
        v0: Resting (and leak reversal) potential [mV].
        node: The axon compartment, 1-indexed like the MATLAB code,
            whose coupling constants and channel fractions set the
            second compartment.
        input_node: Where the stimulus enters, 1-indexed.
        model_type: Which channels are active. The fractions and gNa2
            below only matter for the channels it switches on.
        r1: Soma input resistance of the passive model [MOhm].
        tau_est: The passive model's soma voltage decay time constant
            [ms]. Defaults are TwoCpt.m's values.
        gC: Coupling conductance [nS]. Replaces the one r1 and the
            coupling constants give (r1 is then the result, not an
            input, so passing a non-default r1 too is an error).
        couple12: Forward coupling constant, soma to axon, in (0, 1).
        couple21: Backward coupling constant, axon to soma, in (0, 1).
        area_ratio: Axon to soma area ratio, which sets the axon's time
            constant and capacitance.
        klt1: Fraction of the soma's resting conductance that is KLT.
        klt2: The same for the axon.
        h1: Fraction of the soma's resting conductance that is h.
        h2: The same for the axon.
        na1: Fraction of the soma's resting conductance that is Na at
            the default V-half; it calibrates the somatic gNa1.
        gNa2: Axonal Na conductance [nS], >= 0; the lookup has a
            calibrated value for nodes 3 and 5 only.
        gKHT: Somatic KHT conductance [nS], >= 0, for the model types
            that have KHT (default: its share of the resting conductance
            in Lehnert et al 2014's densities; at node 3 and 10 MOhm, 823
            nS at -68 mV and 156 at -58). It takes its resting conductance
            from the leak.
        soma_na_vhalf: Somatic Na inactivation midpoint [mV]; Scott et
            al 2010 measured -77. gNa1 stays calibrated at the default
            (-62.5), so a shift changes how many channels are available
            at rest, not how many there are, and the resting Na current
            is subtracted at the shifted value as at any other.
        axon_na_vhalf: The same for the axon compartment.
        klt_to_leak: Replace the soma's and the axon's KLT by a leak
            that keeps the rest potential (see two_cpt): gKLT1 and gKLT2
            become 0 and glk1 and glk2 grow by the added conductance.
            None (default) keeps KLT; "chord" or "slope".
        gM1: Somatic M-type (Kv7) K conductance [nS], >= 0 (default: 0,
            no M current). The gate is constants.uinf / tauu (Jing et
            al. 2025's: km.mod's rates, tau factor 0.36; see
            constants.py); its resting current is subtracted as every
            other's, so rest stays at v0. Only the
            model types with KLT have it: a nonzero gM1 or gM2, or a
            KLT -> M swap, with any other model type is an error.
        gM2: The same for the axon compartment.
        klt_to_m: Replace the axon compartment's KLT by M, as Jing et al
            2025's deprivation scenario: gKLT2 becomes 0 and gM2, unless
            given, takes gKLT2's maximal conductance; the leak keeps its
            value (the KLT's resting share does not move into it, unlike
            klt_to_leak). The soma keeps its KLT unless soma_klt_to_m.
        axon_cap_scale: Multiplies the axon compartment's capacitance
            (1.5 in that scenario: "AIS capacitance +50%"). That
            compartment is TwoCpt.m's calibrated node compartment, not an
            AIS like Jing et al's: at node 3 its capacitance is 1/422 of
            the soma's (0.095 against 40 pF on Goldwyn et al 2019's
            calibration), so this scale and axon_leak_scale barely move
            a somatic threshold whatever the channels.
        axon_leak_scale: Multiplies its leak conductance (1.5 there).
            The leak reverses at v0 (Elk), so rest does not move.
        soma_klt_to_m: The same swap at the soma: gKLT1 becomes 0 and
            gM1, unless given, takes its maximal conductance.
        gKHT2: The axon compartment's KHT conductance [nS], >= 0 (#85;
            default: 0, none, as TwoCpt.m). Its gate p2 has the soma's
            KHT kinetics at V2, its resting current is subtracted as every
            other's and the leak keeps its value, so rest stays at v0. Only
            the model types with KHT have it.
        gh: A fixed maximal h conductance [nS], >= 0 (#246; default None:
            from h1 and h2, as TwoCpt.m), the soma's and the axon's
            together and the same at every v0. It replaces the h the shares
            give and is split between the compartments as that is (at node
            3, 1% to the axon; at node 5, whose axon has none, all to the
            soma), so passing h1 or h2 too is an error. It stands
            outside the shared resting conductance: the leak and every other
            current keep the values they have with the default h shares, and
            the resting h current is subtracted, so rest stays at v0. The
            resting conductance is then no longer gTot1 and gTot2, which r1
            and the calibration fixed, so input resistance, time constant,
            threshold and spike height move, and by an amount that depends on
            v0. 0 takes h out. Only the model types with h have it.
        ih_vhalf: The h activation midpoint [mV], in both compartments
            (#246; default: Baumann et al 2013's dorsal fit, -80.4).
            gh1 and gh2 come from the fractions h1 and h2 of the resting
            conductance unless gh is given, so a curve that is more open
            at v0 gives smaller ones, not more resting h.
        ih_slope: Its slope factor [mV], > 0 (default 10).
        ih_tau_fit: (c, a, v, w) of the h time constant, as
            multi.membrane takes it (default: the dorsal fit's).
        kht_vhalf: The KHT activation midpoint [mV], in both
            compartments (#246; default -23). The default gKHT is the
            soma's KHT share of the resting conductance, so a gate that
            is more open at v0 gives a smaller one.
        kht_slope: Its slope factor [mV], > 0 (default 6).
        kht_power: The gate's power in the KHT currents, 1 or 2.
        kht_tau: A constant KHT time constant [ms]; None (default) is
            constants.taup.
        ih_two_gate: A fast and a slow h gate in place of one, a
            constants.TwoGateH, as multi.membrane takes it (#248; default
            None). Rest, gh1 and gh2 are one gate's.
        ih_reversal: The h reversal potential [mV] (#248; default -35),
            between E_K and E_Na. The conductances do not depend on it.
        ih_axon_curve: The axon compartment's h activation midpoint and
            slope factor [mV], in place of ih_vhalf and ih_slope (#246;
            default None: the same curve). gh2 then comes from h2 and this
            curve; gh is split as without it. The time constant is the
            soma's. KO_2016_H sets it.

    Returns:
        A TwoCptParams with TwoCpt.m's field names.

    Raises:
        ValueError: For a value outside its range (see two_cpt), for
            fractions that leave a compartment no leak conductance,
            for a v0 that is not finite, an r1 or tau_est that is not
            finite and > 0, for gC together with a non-default r1, for
            klt_to_leak not None, "chord" or "slope", or "slope" at a
            v0 where KLT has no positive slope conductance, a gM that is
            negative or not finite, klt_to_m with klt_to_leak, an
            axon scale that is not finite and > 0, or a gKHT2 that is
            negative, not finite, or nonzero without KHT, or an h fit
            or a kht_* setting out of range (constants.gate_fits), the h
            gate shut at v0 (without gh), the KHT gate with no gKHT given,
            a gh that is negative, not finite, given with h1 or h2, or
            nonzero without h, an ih_two_gate that constants.two_gate_h
            rejects, an ih_axon_curve that is not two finite numbers with
            the second > 0, or an ih_reversal not between E_K and E_Na.
    """
    if klt_to_leak not in (None, "chord", "slope"):
        raise ValueError(
            f'klt_to_leak must be None, "chord" or "slope", got {klt_to_leak!r}'
        )
    _check_knobs(
        gC,
        couple12,
        couple21,
        area_ratio,
        gNa2,
        (soma_na_vhalf, axon_na_vhalf),
        m=(
            gM1,
            gM2,
            (axon_cap_scale, axon_leak_scale),
            klt_to_m or soma_klt_to_m,
            klt_to_leak,
        ),
        h=(gh, h1, h2, model_type),
    )
    node, input_node = (
        _checks.whole("node", node),
        _checks.whole("input_node", input_node),
    )
    # every conductance and capacitance below is a multiple of 1 / r1 and
    # tau_est, so a zero or an infinity in either leaves nothing to run
    for known in (("v0", v0), ("r1", r1, "> 0"), ("tau_est", tau_est, "> 0")):
        _finite(*known)
    if gC is not None and r1 != R1_DEFAULT:
        raise ValueError(
            "pass gC or r1, not both: gC fixes the input resistance"
        )
    if couple12 is None:
        couple12 = C.COUPLING1[node - 2]  # forward coupling
    if couple21 is None:
        couple21 = C.COUPLING2[node - 2]  # backward coupling
    if area_ratio is None:
        area_ratio = C.AREA_RATIO[node - 1]

    klt1, klt2, h1, h2, na1, gNa2 = _channels(
        node, model_type, klt1, klt2, h1, h2, na1, gNa2
    )

    R1 = r1 * 1e-3  # input resistance to CPT1 [GOhm]
    Vrest = Elk = v0
    VK = EK = -90.0

    # passive parameters
    if gC is None:
        gC = (1 / R1) * couple21 / (1 - couple12 * couple21)
    gTot1 = gC * (1 / couple21 - 1)
    gTot2 = gC * (1 / couple12 - 1)
    # separation-of-time-scales assumption
    tau1 = tau_est * (1 - couple12 * couple21)
    tau2 = tau1 * area_ratio * (couple12 / couple21)
    cap1 = tau1 * (gTot1 + gC)
    # x * 1.0 == x: the default scales leave every bit
    cap2 = tau2 * (gTot2 + gC) * axon_cap_scale

    Vr = Vrest
    fits = C.gate_fits(
        ih_slope, ih_tau_fit, (kht_vhalf, kht_slope, kht_power, kht_tau)
    )
    with np.errstate(over="ignore"):  # a steep curve: 0, and refused next
        p_rest = C.pinf(Vr, fits.kht_vhalf, fits.kht_k)
    p_rest = C.p_open(p_rest, fits.kht_power)
    gKLT1 = klt1 * gTot1 / (C.winf(Vr) ** 4 * C.zinf(Vr))
    gKLT2 = klt2 * gTot2 / (C.winf(Vr) ** 4 * C.zinf(Vr))
    gKHT = _somatic_kht(model_type, gKHT, gTot1, p_rest, (Vr, fits))
    glk1 = _somatic_leak(klt1 + h1 + na1, gKHT, gTot1, p_rest)
    glk2 = (1 - klt2 - h2) * gTot2 * axon_leak_scale
    # calibrated at the default V-half whatever soma_na_vhalf is
    gNa1 = na1 * gTot1 / C.na_open(C.minf(Vr), C.hinf(Vr))
    ENa = 69.0

    # resting offsets subtracted so each current is zero at Vrest
    na_vhalf1, na_vhalf2 = -soma_na_vhalf, -axon_na_vhalf
    na_rest1 = C.na_open(C.minf(Vr), C.hinf(Vr, na_vhalf1)) * (Vr - ENa)
    na_rest2 = C.na_open(C.minf(Vr), C.hinf(Vr, na_vhalf2)) * (Vr - ENa)
    klt_rest = C.winf(Vr) ** 4 * C.zinf(Vr) * (Vr - EK)
    IKLT0_1 = gKLT1 * klt_rest
    IKLT0_2 = gKLT2 * klt_rest
    if klt_to_leak:
        z = C.zinf(Vr)
        glk1 += _klt_to_leak(klt_to_leak, gKLT1, Vr, z, EK)
        glk2 += _klt_to_leak(klt_to_leak, gKLT2, Vr, z, EK)
        gKLT1 = gKLT2 = IKLT0_1 = IKLT0_2 = 0.0
    return _params_class(ih_two_gate, ih_tau_fit)(
        couple12=couple12,
        couple21=couple21,
        gNa2=gNa2,
        gKHT=gKHT,
        Vrest=Vrest,
        Elk=Elk,
        VK=VK,
        EK=EK,
        gC=gC,
        gTot1=gTot1,
        gTot2=gTot2,
        tau1=tau1,
        tau2=tau2,
        cap1=cap1,
        cap2=cap2,
        glk1=glk1,
        glk2=glk2,
        gNa1=gNa1,
        ENa=ENa,
        IappLoc=1 if input_node == 1 else 2,
        INa0_1=gNa1 * na_rest1,
        INa0_2=gNa2 * na_rest2,
        IKHT0=gKHT * p_rest * (Vr - VK),
        z_rest=C.zinf(Vr),  # z is frozen at rest in this model
        na_vhalf1=na_vhalf1,
        na_vhalf2=na_vhalf2,
        # the h current (#246: its fit)
        **_h_current(
            (h1 * gTot1, h2 * gTot2),
            Vr,
            ih_vhalf,
            fits,
            gh,
            ih_reversal,
            ih_axon_curve,
        ),
        # the KLT and M fields; M only where model_type has KLT (#85)
        **_klt_and_m(
            model_type,
            (soma_klt_to_m, klt_to_m),
            (gKLT1, IKLT0_1, gKLT2, IKLT0_2),
            (gM1, gM2),
            Vr,
            EK,
        ),
        kht_vhalf=fits.kht_vhalf,
        kht_k=fits.kht_k,
        kht_power=fits.kht_power,
        kht_tau=fits.kht_tau,
        # the axon's KHT (#85); 0 by default
        **_axonal_kht(model_type, gKHT2, p_rest, Vr - VK),
    )


# One return per stimulus, in TwoCptODE.m's if/elseif order, so each branch
# can be checked against the table above multi.external_current.
def applied_current(  # noqa: PLR0911
    t: float, V1: float, stim_type: str, s: _common.Stimulus
) -> float:
    """Returns the input current at time t (the Iapp branch of TwoCptODE).

    Deliberately not shared with multi.external_current: see the table
    above that function for how the two MATLAB files differ.

    Args:
        t: Time [ms].
        V1: Soma voltage [mV].
        stim_type: The stimulus name; "none" means no stimulus.
        s: The stimulus settings (_common.stimulus).

    Returns:
        The current [pA]; positive depolarises.

    Raises:
        ValueError: For an unknown stim_type.
    """
    if stim_type == "none":
        return 0.0
    if stim_type == "step":
        return s.I if s.start <= t < s.stop else 0.0
    if stim_type == "ramp":
        return float(s.start <= t <= s.t_top) * s.I * (t - s.start) * s.slope
    if stim_type == "ramp2":
        return min(
            s.I,
            float(t >= _solve.RAMP_RISE)
            * s.I
            * (t - _solve.RAMP_RISE)
            * s.slope,
        )  # start hardcoded to 5
    if stim_type == "sine":
        wave = np.sin(s.two_pi_f * (t - s.start) / 1000)
        return float(s.start <= t <= s.stop) * s.I * wave * (wave > 0)
    if stim_type == "Synaptic":
        g = synaptic.interp_g(s.t_syn, s.g_syn, t)
        return -float(s.start <= t <= s.stop) * g * (V1 - s.VsynE)
    if stim_type == "SynapticPair":
        g1 = synaptic.interp_g(s.t_syn, s.g_syn, t)
        g2 = (
            synaptic.interp_g(s.t_syn, s.g_syn, t + s.diff)
            if t + s.diff < s.t_end
            else 0.0
        )
        return -float(s.start <= t <= s.stop) * (g1 + g2) * (V1 - s.VsynE)
    if stim_type == "EPSG":
        te = t - s.start
        return (
            s.I
            * (0 - V1)
            * float(te >= 0)
            * synaptic.epsg_unitary(te, s.epsg_tau, s.inv_peak)
        )
    if stim_type == "EPSGpair":
        te = t - s.start
        td = s.stop - s.start
        return (
            s.I
            * (0 - V1)
            * (
                float(te >= 0)
                * synaptic.epsg_unitary(te, s.epsg_tau, s.inv_peak)
                + float(te >= td)
                * synaptic.epsg_unitary(te - td, s.epsg_tau, s.inv_peak)
            )
        )
    raise ValueError(f"unknown stimType {stim_type!r}")


def event_currents(
    t: float, V1: float, V2: float, s: _common.Stimulus
) -> tuple[float, float]:
    """Returns the "Events" input currents [pA] into the soma and the axon.

    Each event drives its own compartment (node 1 the soma, any other
    the axon), with the driving force there; positive depolarises, as
    applied_current's values do. (EPSG and EPSGpair keep TwoCptODE.m's
    soma driving force even for axonal input; see the table above
    multi.external_current.)

    Args:
        t: Time [ms].
        V1: Soma voltage [mV].
        V2: Axon voltage [mV].
        s: The stimulus settings (_common.stimulus), with s.events.

    Returns:
        (Iapp1, Iapp2).
    """
    ev = s.events
    soma = ev["k"] == 0
    i = synaptic.event_currents(t, np.where(soma, V1, V2), ev, s.I)
    return float(i[soma].sum()), float(i[~soma].sum())


def _dv(
    t: float,
    x: np.ndarray,
    P: TwoCptParams,
    stim_type: str,
    s: _common.Stimulus,
) -> list[float]:
    """Computes the voltage derivatives alone: _rhs's first two entries.

    For the settled stop, which needs only these. A copy of _rhs's
    current terms in the same float order (see multi._dv for why not a
    shared helper); tests/test_settled.py checks the two agree bit for
    bit, so keep them in step.

    Returns:
        [dV1/dt, dV2/dt] [mV/ms].
    """
    V1, V2, w1, h1, w2, m1, m2, h2, p, a1, a2 = x[:11]
    z = P.z_rest
    IKHT = P.gKHT * C.p_open(p, P.kht_power) * (V1 - P.VK) - P.IKHT0
    INa1 = C.na_open(m1, h1, P.gNa1) * (V1 - P.ENa) - P.INa0_1
    Ilk1 = P.glk1 * (V1 - P.Elk)
    IKLT1 = P.gKLT1 * w1**4 * z * (V1 - P.EK) - P.IKLT0_1
    two_gate = P.ih_two_gate
    if two_gate is not None:
        a1 = C.h_open(a1, x[-2], two_gate.fast_share)
        a2 = C.h_open(a2, x[-1], two_gate.fast_share)
    Ih1 = P.gh1 * a1 * (V1 - P.Vh) - P.Ih0_1
    Ilk2 = P.glk2 * (V2 - P.Elk)
    INa2 = C.na_open(m2, h2, P.gNa2) * (V2 - P.ENa) - P.INa0_2
    IKLT2 = P.gKLT2 * w2**4 * z * (V2 - P.EK) - P.IKLT0_2
    Ih2 = P.gh2 * a2 * (V2 - P.Vh) - P.Ih0_2
    IC = P.gC * (V1 - V2)
    if stim_type == "Events":
        Iapp1, Iapp2 = event_currents(t, V1, V2, s)
    else:
        Iapp = applied_current(t, V1, stim_type, s)
        Iapp1, Iapp2 = (Iapp, 0.0) if P.IappLoc == 1 else (0.0, Iapp)
    if P.has_u:
        u1, u2 = x[11], x[12]
        IM1 = P.gM1 * u1 * (V1 - P.EK) - P.IM0_1
        IM2 = P.gM2 * u2 * (V2 - P.EK) - P.IM0_2
        dV1 = (-Ilk1 - IKLT1 - IC + Iapp1 - INa1 - Ih1 - IKHT - IM1) / P.cap1
        if P.has_kht2:
            p2 = C.p_open(x[13], P.kht_power)
            IKHT2 = P.gKHT2 * p2 * (V2 - P.VK) - P.IKHT0_2
            return [
                dV1,
                (-Ilk2 - IKLT2 + IC + Iapp2 - INa2 - Ih2 - IM2 - IKHT2)
                / P.cap2,
            ]
        return [dV1, (-Ilk2 - IKLT2 + IC + Iapp2 - INa2 - Ih2 - IM2) / P.cap2]
    return [
        (-Ilk1 - IKLT1 - IC + Iapp1 - INa1 - Ih1 - IKHT) / P.cap1,
        (-Ilk2 - IKLT2 + IC + Iapp2 - INa2 - Ih2) / P.cap2,
    ]


def _rhs(
    t: float,
    x: np.ndarray,
    P: TwoCptParams,
    stim_type: str,
    s: _common.Stimulus,
) -> list[float]:
    """Computes TwoCptODE.m's right-hand side, plus KHT's resting term.

    Compartment 1 is the soma, 2 the axon node; currents in pA.
    """
    V1, V2, w1, h1, w2, m1, m2, h2, p, a1, a2 = x[:11]
    z = P.z_rest  # KLT inactivation is frozen at rest in this model
    two_gate = P.ih_two_gate
    a1_open, a2_open = a1, a2
    if two_gate is not None:  # the slow gates come last (#248)
        a1_open = C.h_open(a1, x[-2], two_gate.fast_share)
        a2_open = C.h_open(a2, x[-1], two_gate.fast_share)

    # soma: KHT exists only here. Na, KLT, h and KHT have their value at rest
    # subtracted (the *0 terms from get_params); leak doesn't
    IKHT = P.gKHT * C.p_open(p, P.kht_power) * (V1 - P.VK) - P.IKHT0
    INa1 = C.na_open(m1, h1, P.gNa1) * (V1 - P.ENa) - P.INa0_1
    Ilk1 = P.glk1 * (V1 - P.Elk)
    IKLT1 = P.gKLT1 * w1**4 * z * (V1 - P.EK) - P.IKLT0_1
    Ih1 = P.gh1 * a1_open * (V1 - P.Vh) - P.Ih0_1

    # axon compartment: no KHT unless gKHT2 (below)
    Ilk2 = P.glk2 * (V2 - P.Elk)
    INa2 = C.na_open(m2, h2, P.gNa2) * (V2 - P.ENa) - P.INa0_2
    IKLT2 = P.gKLT2 * w2**4 * z * (V2 - P.EK) - P.IKLT0_2
    Ih2 = P.gh2 * a2_open * (V2 - P.Vh) - P.Ih0_2

    IC = P.gC * (V1 - V2)  # coupling current, soma to axon
    if stim_type == "Events":
        Iapp1, Iapp2 = event_currents(t, V1, V2, s)
    else:
        Iapp = applied_current(t, V1, stim_type, s)
        Iapp1, Iapp2 = (Iapp, 0.0) if P.IappLoc == 1 else (0.0, Iapp)

    if P.has_u:
        # M-type K (#85): subtracted at rest as the others, and last, so a
        # run without it keeps every bit
        u1, u2 = x[11], x[12]
        IM1 = P.gM1 * u1 * (V1 - P.EK) - P.IM0_1
        IM2 = P.gM2 * u2 * (V2 - P.EK) - P.IM0_2
        dV1 = (-Ilk1 - IKLT1 - IC + Iapp1 - INa1 - Ih1 - IKHT - IM1) / P.cap1
        tail = [
            (C.uinf(V1) - u1) / C.tauu(V1),
            (C.uinf(V2) - u2) / C.tauu(V2),
        ]
        if P.has_kht2:
            # the axon's KHT (#85), after M, so a run with M alone keeps
            # every bit; its gate p2 is the soma's p at V2
            p2 = x[13]
            open2 = C.p_open(p2, P.kht_power)
            IKHT2 = P.gKHT2 * open2 * (V2 - P.VK) - P.IKHT0_2
            dV2 = (
                -Ilk2 - IKLT2 + IC + Iapp2 - INa2 - Ih2 - IM2 - IKHT2
            ) / P.cap2
            tail.append(
                (C.pinf(V2, P.kht_vhalf, P.kht_k) - p2)
                / C.taup(V2, 1.0, P.kht_tau)
            )
        else:
            dV2 = (-Ilk2 - IKLT2 + IC + Iapp2 - INa2 - Ih2 - IM2) / P.cap2
    else:
        dV1 = (-Ilk1 - IKLT1 - IC + Iapp1 - INa1 - Ih1 - IKHT) / P.cap1
        dV2 = (-Ilk2 - IKLT2 + IC + Iapp2 - INa2 - Ih2) / P.cap2
        tail = []

    fits = P.fits
    a1_inf = C.ainf(V1, P.ih_vhalf, fits.ih_k)
    a2_inf = C.ainf(V2, P.ih_vhalf2, P.ih_k2)
    if two_gate is None:
        tau1, tau2 = C.taua(V1, 1.0, fits.ih_tau), C.taua(V2, 1.0, fits.ih_tau)
    else:
        _, fast, slow = two_gate
        tau1, tau2 = C.tau_ih(V1, 1.0, fast), C.tau_ih(V2, 1.0, fast)
        tail += [
            (a1_inf - x[-2]) / C.tau_ih(V1, 1.0, slow),
            (a2_inf - x[-1]) / C.tau_ih(V2, 1.0, slow),
        ]
    # same order as the state vector; the gates relax to steady state with the
    # shared time constants in constants.py
    return [
        dV1,
        dV2,
        (C.winf(V1) - w1) / C.tauw(V1),
        (C.hinf(V1, P.na_vhalf1) - h1) / C.tauh(V1),
        (C.winf(V2) - w2) / C.tauw(V2),
        (C.minf(V1) - m1) / C.taum(V1),
        (C.minf(V2) - m2) / C.taum(V2),
        (C.hinf(V2, P.na_vhalf2) - h2) / C.tauh(V2),
        (C.pinf(V1, P.kht_vhalf, P.kht_k) - p) / C.taup(V1, 1.0, P.kht_tau),
        (a1_inf - a1) / tau1,
        (a2_inf - a2) / tau2,
        *tail,
    ]


def initial_state(P: TwoCptParams) -> np.ndarray:
    """Returns two_cpt's initial state: the steady state at P.Vrest.

    Unlike multi's rounded _GATE0, every gate starts at its exact steady
    state at Vrest (z is frozen there), and get_params subtracts each
    current's value at rest, so the model has no rest drift.

    Args:
        P: The parameters (get_params); Vrest is the v0 of the run.

    Returns:
        The 11 states in the module docstring's order (13 with the M
        current, u1 and u2 at their steady state too; 14 with the axon's
        KHT, p2 too; 2 more with the two-gate h current, b1 and b2).
    """
    Vr = P.Vrest
    u = [C.uinf(Vr)] * 2 if P.has_u else []
    p_rest = C.pinf(Vr, P.kht_vhalf, P.kht_k)
    p2 = [p_rest] if P.has_kht2 else []
    a = [C.ainf(Vr, P.ih_vhalf, P.ih_k), C.ainf(Vr, P.ih_vhalf2, P.ih_k2)]
    b = [] if P.ih_two_gate is None else a
    return np.array(
        [
            Vr,
            Vr,
            C.winf(Vr),
            C.hinf(Vr, P.na_vhalf1),
            C.winf(Vr),
            C.minf(Vr),
            C.minf(Vr),
            C.hinf(Vr, P.na_vhalf2),
            p_rest,
            *a,
            *u,
            *p2,
            *b,
        ],
        dtype=float,
    )


def _leading_eigenvalue(
    P: TwoCptParams, s: _common.Stimulus, mode: str | None = None
) -> float:
    """Returns the largest real part of the rest's eigenvalues [1/ms].

    Central differences of the quiet right-hand side at the starting
    state, steps of 1e-6 relative (at least 1e-6 absolute), as
    multi.rest_jacobian.

    Args:
        P: The parameters.
        s: The stimulus settings, which a quiet right-hand side ignores.
        mode: The run's mode, which selects the right-hand side; None
            follows MSOAXON_MODE.
    """
    x0 = initial_state(P)
    rhs = _fast.quiet_two(P, mode) or (lambda x: _rhs(0.0, x, P, "none", s))
    J = np.empty((x0.size, x0.size))
    for j in range(x0.size):
        h = 1e-6 * max(1.0, abs(x0[j]))
        up, down = x0.copy(), x0.copy()
        up[j] += h
        down[j] -= h
        J[:, j] = np.subtract(rhs(up), rhs(down)) / (2 * h)
    return float(np.linalg.eigvals(J).real.max())


def _warn_if_unstable(
    P: TwoCptParams,
    s: _common.Stimulus,
    node: int,
    v0: float,
    mode: str | None = None,
) -> None:
    """Issues UnstableRestWarning if two_cpt's starting state is unstable.

    The verdict is cached by the parameters' values and by whose right-hand
    side gave it, so a search's runs skip the eigenvalue problem; an
    unstable rest still warns every time.

    Args:
        P: The parameters.
        s: The stimulus settings.
        node: The node the axon compartment stands for.
        v0: The resting potential [mV].
        mode: The run's mode, or None (_leading_eigenvalue).
    """
    key = (_fast.backend(mode), *vars(P).values())
    if key not in _STABILITY:
        if len(_STABILITY) >= _STABILITY_SIZE:
            _STABILITY.pop(next(iter(_STABILITY)))
        _STABILITY[key] = _leading_eigenvalue(P, s, mode)
    lead = _STABILITY[key]
    if lead > _UNSTABLE_ABOVE:
        warnings.warn(
            f"two_cpt's rest at {v0} mV, node {node}, is unstable: the "
            f"leading eigenvalue is {lead:+.3f} /ms. A run leaves it by "
            f"rounding error alone or stays on it, so exact and native "
            f"results can differ by tens of mV, and neither is a resting "
            f"cell's response.",
            _common.UnstableRestWarning,
            stacklevel=3,
        )


_REST_KW = frozenset(inspect.signature(get_params).parameters) - {"model_type"}


def warn_rest(
    v0: float, node: int, input_node: int, model_kw: dict[str, Any]
) -> None:
    """Issues the UnstableRestWarning that a run would, without the run.

    Args:
        v0: The resting potential [mV].
        node: The node the axon compartment stands for.
        input_node: Where the stimulus enters, 1-indexed.
        model_kw: two_cpt's other keywords; its mode selects the verdict.
    """
    P = get_params(
        v0,
        node,
        input_node,
        model_kw.get("model_type", "active-full"),
        **{k: v for k, v in model_kw.items() if k in _REST_KW},
    )
    s = _common.stimulus("step", 0.0, 0.0, 0.0, 1.0, synaptic.SynParams())
    _warn_if_unstable(P, s, node, v0, model_kw.get("mode"))


def two_cpt(
    stim_type: str,
    start: float,
    stop: float,
    I: float,
    node: int,
    model_type: str,
    t_end: float,
    v0: float,
    input_node: int,
    syn: synaptic.SynParams | None = None,
    stop_on_spike: float | None = None,
    r1: float = R1_DEFAULT,
    tau_est: float = 0.71,
    max_step: float = MAX_STEP,
    stop_when_settled: bool = False,
    *,
    gC: float | None = None,
    couple12: float | None = None,
    couple21: float | None = None,
    area_ratio: float | None = None,
    klt1: float | None = None,
    klt2: float | None = None,
    h1: float | None = None,
    h2: float | None = None,
    na1: float | None = None,
    gNa2: float | None = None,
    gKHT: float | None = None,
    soma_na_vhalf: float = NA_VHALF,
    axon_na_vhalf: float = NA_VHALF,
    klt_to_leak: str | None = None,
    mode: str | None = None,
    gM1: float | None = None,
    gM2: float | None = None,
    klt_to_m: bool = False,
    axon_cap_scale: float = 1.0,
    axon_leak_scale: float = 1.0,
    soma_klt_to_m: bool = False,
    gKHT2: float | None = None,
    gh: float | None = None,
    ih_vhalf: float = -80.4,
    ih_slope: float = 10.0,
    ih_tau_fit: tuple[float, ...] = C.IH_TAU_DORSAL_BAUMANN_2013,
    kht_vhalf: float = -23.0,
    kht_slope: float = 6.0,
    kht_power: float = 1,
    kht_tau: float | None = None,
    ih_two_gate: C.TwoGateH | None = None,
    ih_reversal: float = C.E_H,
    ih_axon_curve: tuple[float, float] | None = None,
    tol: float | None = None,
    _decide: bool | str = False,
) -> tuple[np.ndarray, np.ndarray] | _solve.Decision | _solve.Search | None:
    """Runs the two-compartment model.

    Arguments are as in mso_axon (see its docstring for what start, stop
    and I mean for each stim_type), with these differences, all from
    TwoCptODE.m:

    - currents enter compartment 1 if input_node == 1, else compartment
      2 (the axon); step, ramp and sine are on for start <= t < stop (or
      <= stop) rather than start < t <= stop;
    - ramp2 always starts at t = 5, whatever `start` is;
    - EPSG is not cut off at stop;
    - "Events" (syn.events, see synaptic.Event): node 1 is the soma and
      any other node the axon compartment, each event with the driving
      force at its own compartment; I scales every peak; start, stop
      and input_node are ignored.

    The keyword-only arguments at the end free what `node` looks up
    (Coupling.mat and the channel fractions): each one that is not None
    replaces that one value, and without them every result is the node
    lookup's, bit for bit. They are validated, with get_params's rules,
    before anything runs. For example, Jing et al. 2025 couple their soma
    and AIS by an axial conductance of 56.4 nS, which is gC here; on the
    coupling constants of node 3:

        two_cpt("EPSG", 5, 5, 1.0, 3, "active-full", 20, -68, 1, gC=56.4)

    and the coupling plane of Goldwyn et al 2019 is a sweep of
    `couple12` and `couple21` (each in (0, 1)) with `gC` or `r1` fixed.
    `soma_na_vhalf=-77` is the V-half Scott et al 2010 measured; the
    45-compartment counterpart is multi.membrane(soma_na_vhalf=-77).

    `klt_to_leak` takes KLT out of both compartments, as the dynamic-clamp
    control of Mikiel-Hunter et al 2016 does, and puts a leak in its
    place that keeps the rest potential: this model subtracts each
    current's value at rest, so the replacement is only a larger glk1 and
    glk2. "chord" adds the KLT conductance at rest (the same as its
    resting fraction of gTot, so the resting conductance is unchanged
    and the voltage dependence goes); "slope" adds the slope of this
    model's own steady-state KLT current at rest (z frozen), which keeps
    the steady input resistance. The 45-compartment counterpart is
    multi.membrane(klt_to_leak=...), whose "slope" follows zinf(V) and so
    differs a little. klt1 and klt2 scale what is moved.

    Args:
        stim_type: One of _common.STIM_TYPES.
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        I: Stimulus amplitude.
        node: The axon compartment (2..45) whose coupling constants and
            channel fractions set the second compartment; only nodes 3
            and 5 have a calibrated axonal Na density (see get_params).
        model_type: Which channels are active.
        t_end: End time [ms].
        v0: Initial and leak reversal potential [mV].
        input_node: 1 for the soma; anything else means the axon.
        syn: Synaptic waveform settings (SynParams).
        stop_on_spike: If given (mV), stop as soon as the axon
            compartment rises that far above the soma; t then ends before
            t_end, at the crossing to within rounding (see mso_axon).
        r1: Passive calibration: soma input resistance [MOhm] (TwoCpt.m:
            10; Goldwyn et al 2019: 8.5, with v0 = -58, see GOLDWYN_2019).
        tau_est: Passive calibration: soma time constant [ms] (TwoCpt.m:
            0.71; Goldwyn et al 2019: 0.34).
        max_step: Largest solver step: a fixed 0.1 ms, not a fraction of
            t_end.
        stop_when_settled: With stop_on_spike, also stop once the run
            has settled (see mso_axon).
        gC: Coupling conductance [nS], > 0; replaces the one r1 and
            the coupling constants give, so r1 must stay at its default.
        couple12: Forward coupling constant (soma to axon), in (0, 1).
        couple21: Backward coupling constant (axon to soma), in (0, 1).
        area_ratio: Axon to soma area ratio, > 0.
        klt1: Fraction of the soma's resting conductance that is KLT,
            in [0, 1]; klt2 is the axon's. Together with h1, h2 and
            na1 the fractions of a compartment must sum to at most 1,
            less the soma's KHT share (0.46% at the default gKHT), and
            only the channels model_type switches on count.
        klt2: See klt1.
        h1: Fraction that is h, in [0, 1]; h2 is the axon's.
        h2: See h1.
        na1: Fraction that is Na, in [0, 1], at the default V-half;
            the soma only (the axon's Na is the conductance gNa2).
        gNa2: Axonal Na conductance [nS], >= 0.
        gKHT: Somatic KHT conductance [nS], >= 0 (default: from the
            resting fractions, see get_params).
        soma_na_vhalf: Somatic Na inactivation midpoint [mV]; the Na
            conductance gNa1 stays calibrated at the default -62.5, and
            the resting Na current is subtracted at the shifted value,
            so rest holds at v0 without a separate rebalance.
        axon_na_vhalf: The same for the axon compartment.
        klt_to_leak: None (default) keeps KLT; "chord" or "slope"
            replaces it by a leak, as above.
        mode: "exact", "fast" or "native", as in mso_axon: _rhs (the
            reference), its Rust port under scipy's BDF, or the port
            under the Rust BDF integrator. None (default): MSOAXON_MODE
            if set, else "native" with the extension and "exact" without
            it, as in mso_axon. See _fast.
        gM1: Somatic M-type K conductance [nS] (#85; see get_params).
        gM2: The axon compartment's.
        klt_to_m: Swap the axon compartment's KLT for M (get_params).
        axon_cap_scale: Multiplies the axon compartment's capacitance.
        axon_leak_scale: Multiplies its leak conductance. With
            klt_to_m, 1.5 and 1.5 are Jing et al 2025's deprivation
            scenario (scripts/kv7_deprivation.py).
        soma_klt_to_m: Swap the soma's KLT for M too (get_params).
        gKHT2: The axon compartment's KHT conductance [nS] (#85; default
            0, none; see get_params).
        gh: A fixed maximal h conductance [nS] in place of the h shares h1
            and h2, the soma's and the axon's together (#246; default None).
            It stands outside the shared resting conductance, so rest stays
            at v0 but input resistance, time constant, threshold and spike
            height move (get_params). KHURANA_2012_H,
            KHURANA_2011_H and KO_2016_H set 70.
        ih_vhalf: The h activation midpoint [mV] (#246; see get_params).
        ih_slope: Its slope factor [mV].
        ih_tau_fit: Its time constant's fit. BAUMANN_2013_VENTRAL_H sets
            these three, and the other h presets the first two.
        kht_vhalf: The KHT activation midpoint [mV] (#246; see
            get_params). NABEL_2019_KHT sets this and the next three.
        kht_slope: Its slope factor [mV].
        kht_power: The gate's power in the KHT currents, 1 or 2.
        kht_tau: A constant KHT time constant [ms], or None.
        ih_two_gate: A fast and a slow h gate in place of one (#248; see
            get_params). KHURANA_2012_H and KHURANA_2011_H set it.
        ih_reversal: The h reversal potential [mV] (#248; default -35).
            KHURANA_2012_H sets -38 and KHURANA_2011_H -37.
        ih_axon_curve: The axon compartment's own h activation midpoint and
            slope factor [mV] (#246; see get_params). KO_2016_H sets it.
        tol: The BDF's rtol = atol, finite and > 0; None is RTOL and ATOL.

        _decide: Private, for _dispatch's spike tests: return
            _solve.spike_decision's Decision instead of (t, x),
            computed in Rust in native mode. Needs stop_on_spike.
            "search": in native mode, a _solve.Search over this run's
            amplitude, for coincidence.threshold; else None.

    Returns:
        (t, x) with x shaped (n_times, 11), (n_times, 13) with the M
        current, or (n_times, 14) with the axon's KHT, and 2 more with
        the two-gate h current; see the module docstring for the state
        layout.

    Raises:
        ValueError: For unknown names, out-of-range compartments, a
            ramp with stop <= start, a free-coupling argument outside
            its range, an r1, tau_est, t_end, max_step or tol that is
            not > 0, a t_end, tol, v0, r1, tau_est, gC, area_ratio, gNa2
            or gKHT that is not finite, klt_to_leak not None, "chord" or
            "slope", an unknown mode, a compartment that is not a whole
            number, or a value the stimulus uses that is not finite
            (stop may be inf, except for a ramp: the input stays on).

    Warns:
        UnstableRestWarning: If the starting state is unstable, where
            exact and native results can differ by tens of mV.
        ShortInputWarning: If a synaptic input ends early because
            SynParams' t_end was left out.
    """
    _common.check_times(t_end, max_step, tol)
    node, input_node = _common.check_args(
        stim_type,
        model_type,
        node,
        input_node,
        min_node=2,  # node 1 is the soma
        start=start,
        stop=stop,
    )
    syn = syn or synaptic.SynParams(t_end=t_end)
    _common.check_stimulus(stim_type, start, stop, I, v0, stop_on_spike, syn)
    if stim_type == "Events":
        synaptic.check_events(tuple(syn.events), C.N_CPT, t_end)
    P = get_params(
        v0,
        node,
        input_node,
        model_type,
        r1=r1,
        tau_est=tau_est,
        gC=gC,
        couple12=couple12,
        couple21=couple21,
        area_ratio=area_ratio,
        klt1=klt1,
        klt2=klt2,
        h1=h1,
        h2=h2,
        na1=na1,
        gNa2=gNa2,
        gKHT=gKHT,
        soma_na_vhalf=soma_na_vhalf,
        axon_na_vhalf=axon_na_vhalf,
        klt_to_leak=klt_to_leak,
        gM1=gM1,
        gM2=gM2,
        klt_to_m=klt_to_m,
        axon_cap_scale=axon_cap_scale,
        axon_leak_scale=axon_leak_scale,
        soma_klt_to_m=soma_klt_to_m,
        gKHT2=gKHT2,
        gh=gh,
        ih_vhalf=ih_vhalf,
        ih_slope=ih_slope,
        ih_tau_fit=ih_tau_fit,
        kht_vhalf=kht_vhalf,
        kht_slope=kht_slope,
        kht_power=kht_power,
        kht_tau=kht_tau,
        ih_two_gate=ih_two_gate,
        ih_reversal=ih_reversal,
        ih_axon_curve=ih_axon_curve,
    )
    _common.warn_short_input(stim_type, stop, t_end, syn)
    s = _common.stimulus(stim_type, start, stop, I, t_end, syn)
    if stim_type == "Events":
        start, stop = s.start, s.stop  # the first and last onset
    x0 = initial_state(P)
    mode = _fast.resolve(mode)
    _warn_if_unstable(P, s, node, v0, mode)
    if mode in ("fast", "native"):
        build = _fast.build_two if mode == "fast" else _fast.build_two_native
        rhs = build(stim_type, s, P)
        quiet_rhs = build("none", s, P)
        dv = lambda t, x: rhs(t, x)[:2]  # noqa: E731
    else:
        rhs = lambda t, x: _rhs(t, x, P, stim_type, s)  # noqa: E731
        quiet_rhs = lambda t, x: _rhs(t, x, P, "none", s)  # noqa: E731
        dv = lambda t, x: _dv(t, x, P, stim_type, s)  # noqa: E731
    cuts = _solve.breakpoints(
        stim_type,
        start,
        stop,
        t_end,
        onsets=() if s.events is None else s.events["t"],
    )
    quiet = None
    # step and the synaptic inputs are already on at t == start (TwoCptODE uses
    # t >= start), and the first segment's last step evaluates there, so sharing
    # a stimulus-free prefix would change their results slightly. They skip the
    # cache.
    if _decide == "trials" or (
        stim_type not in ("step", "Synaptic", "SynapticPair")
        and _solve.pre_stimulus_is_quiet(cuts, start, stop)
    ):
        quiet = (
            (
                "two",
                node,
                model_type,
                float(v0),
                input_node,
                r1,
                tau_est,
                dataclasses.astuple(P),  # every knob, as resolved
                mode,
            ),
            quiet_rhs,
        )
    return _solve.integrate(
        rhs,
        x0,
        t_end,
        cuts,
        rtol=RTOL if tol is None else tol,
        atol=ATOL if tol is None else tol,
        max_step=max_step,
        quiet=quiet,
        stop_event=_common._stops(
            dv, 1, stop_on_spike, stop_when_settled, stim_type, s
        ),
        decide=_decide,
    )
