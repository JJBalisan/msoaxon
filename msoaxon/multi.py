"""Multi-compartment MSO soma + axon model (port of msoAxon.m, 45 compartments).

Equations as in Lehnert et al 2014 unless noted. All quantities are densities
(pA/um^2, nS/um^2).

State layout matches MATLAB's column-major reshape(x, 45, 7): the output y has
315 columns, [V(45), m(45), h(45), p(45), w(45), z(45), a(45)]. So y[:, k-1] is
the voltage of MATLAB compartment k, and y[:, 225] is z1.

Optional dendrites (with_dendrites(), Lehnert et al 2014's Fig. 8 variant) are
appended after the axon, so compartments 1-45 keep their meaning; the state then
has 7 blocks of n = 45 + dendrite compartments.

A membrane with the M-type K current (membrane(ais_m_density=...), #85) adds an
eighth block, its activation u, after a; without it the layout is unchanged.

With the two-gate h current (membrane(ih_two_gate=...), #248) a is the fast
gate, and the slow gate b is one more block, the last.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m
(the other MATLAB files: the same address with their name)
"""

import dataclasses
import functools
import math
import types
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from scipy import optimize, sparse

from msoaxon import _checks, _common, _fast, _solve, constants as C, synaptic

N = C.N_CPT

# specific capacitance, uF/cm^2 converted to ms*nS/um^2
CAP = np.concatenate([[0.8, 0.8, 0.8], np.tile([0.01, 0.8], 21)]) * 1e6 * 1e-8
V_NA, V_K, V_H = 69.0, -90.0, C.E_H
R_AXIAL = 100.0  # specific axial resistivity [Ohm cm]

# conductance between neighbouring compartments i and i+1 (the (2/R)/(...) term)
_G_AX = (2 / R_AXIAL) / (C.L_CM[:-1] / C.XA_CM[:-1] + C.L_CM[1:] / C.XA_CM[1:])

MSO_STIM_TYPES = _common.STIM_TYPES + ("EPSGbilateral",)

# msoAxon.m's resting potential [mV]: where membrane(rebalance_rest=True)
# holds the axon (internodes and nodes) unless axon_rest says otherwise
AXON_REST = -68.0

# The Scott et al 2010 Na inactivation setting (#79): their somatic midpoint,
# -77 mV, at the soma only, with the rest rebalanced so the soma still rests
# at v0. membrane(**SCOTT_2010_NA) or membrane(v0, **SCOTT_2010_NA); the
# default membrane keeps -62.5 mV. Scott measured somatic channels, so the
# AIS and nodes keep -62.5 mV.
SCOTT_2010_NA = {
    "soma_na_vhalf": C.NA_VHALF_SCOTT_2010,
    "rebalance_rest": True,
}

# Whole-cell h curves measured in MSO cells (#246), in every compartment with
# h; membrane(v0, **KHURANA_2012_H). They open more h at rest, so
# the rest is rebalanced: the soma still rests at v0.
# - BAUMANN_2013_VENTRAL_H is gating only: their ventral curve and time
#   constant, at the shipped density.
# - KHURANA_2012_H also sets the h conductance, to the 70 nS Khurana et al
#   measured at P30-32 (70.17 nS, whole cell; they give no separate dendritic
#   part): 0.4 x the shipped density, which is 175 nS over the soma here, and
#   over the soma and dendrites of with_dendrites(). The AIS brings the
#   model's total to 70.455 nS. The paper gives no tau(V), so it takes Khurana
#   et al 2011's two gates (#248): 22.7 ms (65%) and 115 ms at -100 mV, where
#   the 2012 cells had 26 ms (74%) and 190 ms. Its reversal, -38 mV, is the
#   one their 70 nS was worked out with.
IH_SCALE_70_NS = 0.4
BAUMANN_2013_VENTRAL_H = {
    "ih_vhalf": C.IH_VENTRAL_BAUMANN_2013[0],
    "ih_slope": C.IH_VENTRAL_BAUMANN_2013[1],
    "ih_tau_fit": C.IH_TAU_VENTRAL_BAUMANN_2013,
    "rebalance_rest": True,
}
KHURANA_2012_H = {
    "ih_vhalf": C.IH_KHURANA_2012[0],
    "ih_slope": C.IH_KHURANA_2012[1],
    "ih_two_gate": C.IH_TWO_GATE_KHURANA_2011,
    "ih_reversal": C.E_H_KHURANA_2012,
    "ih_density_scale": IH_SCALE_70_NS,
    "rebalance_rest": True,
}
# Ko et al 2016's curves: the soma's, and their axon's (-64.4 mV, 10) in the
# axon, here the AIS, the only part of it with h. They measured the initial
# segment only. The 70 nS is Khurana et al 2012's. Ko et al give no tau(V), so
# the default single gate stays (104 ms at -100 mV), and so does -35 mV.
KO_2016_H = {
    "ih_vhalf": C.IH_KO_2016[0],
    "ih_slope": C.IH_KO_2016[1],
    "ih_axon_curve": C.IH_AXON_KO_2016,
    "ih_density_scale": IH_SCALE_70_NS,
    "rebalance_rest": True,
}
# Khurana et al 2011's h current (#248): a fast gate (65%) and a slow one with
# their own time constants, and the 70 nS and the -37 mV of their model.
KHURANA_2011_H = {
    "ih_vhalf": C.IH_KHURANA_2011[0],
    "ih_slope": C.IH_KHURANA_2011[1],
    "ih_two_gate": C.IH_TWO_GATE_KHURANA_2011,
    "ih_reversal": C.E_H_KHURANA_2011,
    "ih_density_scale": IH_SCALE_70_NS,
    "rebalance_rest": True,
}
# Nabel et al 2019's KHT gate, measured in MSO cells (#246): X^2, part open
# near rest, with their constant time constant, and the density of their model
# (0.005449 nS/um^2, 1/18 of the default 0.1) at the soma. Theirs is the same
# in every compartment: for the dendrites of with_dendrites() too, add
# dendrite_kht_scale=0.05449.
NABEL_2019_KHT = {
    "kht_vhalf": C.KHT_NABEL_2019[0],
    "kht_slope": C.KHT_NABEL_2019[1],
    "kht_power": C.KHT_NABEL_2019[2],
    "kht_tau": C.KHT_TAU_NABEL_2019,
    "soma_kht_density": C.G_KHT_NABEL_2019,
    "rebalance_rest": True,
}
_AXON_LABELS = ("internode", "node")
# largest |dV/dt| [mV/ms] and |dgate/dt| [1/ms] membrane() accepts at the
# steady state it root-finds for a rebalanced rest
_REST_RESIDUAL = 1e-9
# _unstable_rest's verdicts (None or the warning's message), by
# (Membrane.key, morph_key), oldest dropped first, and the _fast.backend and
# the _contents of the membrane each was reached for
_STABILITY: dict[tuple[Any, ...], str | None] = {}
_STABILITY_OF: dict[tuple[Any, ...], tuple[Any, ...]] = {}
_STABILITY_SIZE = 64


# membrane(rebalance_rest=True) linearises the full right-hand side at the
# rest it builds and issues this when the leading eigenvalue has a positive
# real part (#128)
UnstableRestWarning = _common.UnstableRestWarning


# which gating blocks (m, h, p, w, z, a) evolve for each model type
ACTIVE_GATES = {
    "active-KLT": (0, 0, 0, 1, 1, 0),
    "active-H": (0, 0, 0, 0, 0, 1),
    "active-KLT+H": (0, 0, 0, 1, 1, 1),
    "passive": (0, 0, 0, 0, 0, 0),
    "active-sodium": (1, 1, 0, 0, 0, 0),
    "active-full": (1, 1, 1, 1, 1, 1),
    "active-KHT": (0, 0, 1, 0, 0, 0),
}

# BDF solver settings of mso_axon (msoAxon.m's ode15s options). max_step is
# MAX_STEP_FRACTION * t_end unless given: ode15s's default MaxStep.
RTOL = 1e-8
ATOL = 1e-8
MAX_STEP_FRACTION = 0.1

# Initial gating values (m, h, p, w, z, a), as in msoAxon.m: the steady state
# at -68 mV rounded to two decimals (exact: 0.1192, 0.6699, 0.0006, 0.2868,
# 0.6646, 0.2244; w and z are 0.01 off). The gates therefore start slightly
# off steady state, which is the source of the ~0.9 mV drift of the rest
# potential in membranes built without rebalance_rest. They must stay these
# literals: the golden traces and the Rust port both start from them.
_GATE0 = (0.12, 0.67, 0.0, 0.28, 0.67, 0.22)


def _chain_jac_sparsity() -> sparse.csc_matrix:
    """Returns the Jacobian pattern of msoAxon.m's unbranched chain.

    dV couples to neighbouring V and its own gates; each gate to its own V.
    """
    I = sparse.eye(N)
    tri = sparse.diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(N, N))
    blocks = [[tri] + [I] * 6] + [
        [I] + [I if j == i else None for j in range(6)] for i in range(6)
    ]
    return sparse.bmat(blocks).tocsc()


def _tree_jac_sparsity(
    n: int, parent: np.ndarray, child: np.ndarray, gates: int = 6
) -> sparse.csc_matrix:
    """Returns _chain_jac_sparsity's pattern for any tree.

    dV couples to its own V, to each V it shares an edge
    (parent[k], child[k]) with, and to its own gates; each gate to its
    own V. `gates` is Membrane.blocks - 1: 6, and one more for each of
    the M gate and the slow h gate.
    """
    I = sparse.eye(n, format="csr")
    adj = sparse.coo_matrix(
        (
            np.ones(2 * len(parent)),
            (np.r_[parent, child], np.r_[child, parent]),
        ),
        shape=(n, n),
    )
    couple = (I + adj).tocsr()
    couple.data[:] = 1.0
    blocks = [[couple] + [I] * gates] + [
        [I] + [I if j == i else None for j in range(gates)]
        for i in range(gates)
    ]
    return sparse.bmat(blocks).tocsc()


# jac_sparsity's patterns with more than six gates, by morphology (the object
# itself) and gate count
_M_JAC: dict[tuple[int, int], tuple["Morphology", sparse.csc_matrix]] = {}


def jac_sparsity(morph: "Morphology", mem: "Membrane") -> sparse.csc_matrix:
    """Returns the Jacobian pattern of a run on morph with mem.

    morph.jac, unless mem has the M current or the two-gate h current: then
    the same tree with those gates too, built once per morphology.
    """
    gates = mem.blocks - 1
    if gates == 6:
        return morph.jac
    hit = _M_JAC.get((id(morph), gates))
    if hit is None or hit[0] is not morph:
        if len(_M_JAC) >= 64:
            _M_JAC.pop(next(iter(_M_JAC)))
        hit = (
            morph,
            _tree_jac_sparsity(morph.n, morph.parent, morph.child, gates),
        )
        _M_JAC[id(morph), gates] = hit
    return hit[1]


class Applied(NamedTuple):
    """The membrane() settings a morphology's arrays already hold.

    A membrane with one of these settings brings its own copy of the
    morphology; Morphology.applied records it there, so that membrane() can
    refuse to apply it twice (#304).

    After dataclasses.replace with arrays that no longer hold a setting,
    take that setting out of the record, and only that one:

        dataclasses.replace(m, key="mine", cap=new,
                            applied=m.applied._replace(ais_cap_scale=1.0))

    Pass a whole new Applied() only if every array below is new, or
    membrane() would apply the others twice. Where each setting lives: g_h
    has ih_density_scale, g_kht dendrite_kht_scale and soma_kht_density,
    cap ais_cap_scale, g_lk ais_leak_scale and klt_to_leak, and g_na,
    g_kht, g_klt and g_h all have q10_factor.
    """

    ih_density_scale: float = 1.0
    dendrite_kht_scale: float = 0.0
    soma_kht_density: float | None = None
    q10_factor: float = 1.0  # of the conductances, from the temperature
    ais_cap_scale: float = 1.0
    ais_leak_scale: float = 1.0
    klt_to_leak: str | None = None

    def changed(self) -> tuple[tuple[str, Any], ...]:
        """Returns (name, value) of each setting not at its default."""
        return tuple(
            (name, value)
            for name, value in self._asdict().items()
            if value != self._field_defaults[name]
        )


@dataclasses.dataclass(frozen=True, eq=False)
class Morphology:
    """A multi-compartment morphology (LUMPED, with_dendrites(), with_axon()).

    Two built with the same settings are equal and hash alike (#282), also
    after pickling: the same `key` and the same contents. eq=False keeps
    the ndarray fields from a generated __eq__.
    The arrays are read-only once built
    (_freeze), since every run that uses a Morphology shares it. The
    caches go by its contents as well as by `key` (_contents), so a copy
    made with dataclasses.replace under the old key gets results of its
    own, and so does one whose arrays or `labels` changed later (#294).
    Only `jac`, and `parent` and `child` that it comes from, must not be
    changed in place.

    Attributes:
        key: Hashable summary of every setting, part of the pre-stimulus
            cache key and what hashing goes by.
        n: Number of compartments (45 for LUMPED).
        sa: Membrane area per compartment [um^2].
        cap: Capacitance per compartment [ms nS/um^2].
        g_na: Na density per compartment [nS/um^2]; membrane() copies
            it into Membrane.g_na unchanged.
        g_kht: KHT density per compartment [nS/um^2].
        g_klt: KLT density per compartment [nS/um^2]; membrane() may
            override it.
        g_h: h density per compartment [nS/um^2].
        g_lk: Leak density per compartment [nS/um^2]; membrane() may
            override the leak reversal, and with klt_to_leak builds a
            copy of the morphology with a larger leak.
        parent: The axial edges, 0-based: current flows along
            parent[k] -> child[k].
        child: See parent.
        g_ax: Conductance of each axial edge [S].
        chain: True if the edges are exactly 0-1-2-..., so axial_current
            can use msoAxon.m's own float order.
        jac: Sparsity pattern of the 7n x 7n Jacobian for the BDF
            solver.
        labels: A name per compartment ("soma", "AIS", "node", "lateral
            dendrite", ...).
        lateral: 1-indexed compartment numbers of the lateral dendrite,
            proximal to distal; with_dendrites() only.
        medial: As lateral, for the medial dendrite.
        applied: The membrane() settings the arrays already hold, whatever
            the key: a copy keeps them. For a copy given new arrays, see
            Applied. None: not known, in a pickle from a version without
            this record. membrane() warns, as the arrays may hold another
            temperature's densities, and applies no further setting.
    """

    key: str | tuple[Any, ...]
    n: int
    sa: np.ndarray
    cap: np.ndarray
    g_na: np.ndarray
    g_kht: np.ndarray
    g_klt: np.ndarray
    g_h: np.ndarray
    g_lk: np.ndarray
    parent: np.ndarray
    child: np.ndarray
    g_ax: np.ndarray
    chain: bool
    jac: sparse.csc_matrix
    labels: list[str]

    def __post_init__(self) -> None:
        """Freezes the arrays: a bundle is shared and keyed by its settings."""
        _freeze(self)

    lateral: np.ndarray | None = None
    medial: np.ndarray | None = None
    applied: Applied | None = Applied()

    def __setstate__(self, state: Any) -> None:
        """Restores a copy or a pickle.

        One from before `applied` gets None there: the key looks as if it
        said what the arrays hold, but a copy may have any key.
        """
        # a subclass with slots has its state in two parts
        parts = state if isinstance(state, tuple) else (state,)
        fields = {"applied": None}
        for part in parts:
            fields |= part or {}
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    def __eq__(self, other: object) -> bool:
        """Whether the two were built from the same settings (`key`).

        With equal keys the contents are compared too: a copy made with
        dataclasses.replace may have kept the key of the original.
        """
        if self is other:
            return True
        if not isinstance(other, Morphology):
            return NotImplemented
        return self.key == other.key and all(
            _same(getattr(self, f.name), getattr(other, f.name))
            for f in dataclasses.fields(self)
        )

    def __hash__(self) -> int:
        """Hashes the settings, as __eq__ compares them."""
        return hash(self.key)


@dataclasses.dataclass(frozen=True, eq=False)
class Membrane:
    """Per-compartment channel overrides for one morphology (membrane()).

    eq=False keeps identity equality and hashing.

    Attributes:
        key: Every setting membrane() was built from, part of the
            pre-stimulus cache key. Not klt_to_leak: that replaces the
            morphology (morph.key, which morph_key also carries and every
            cache that holds `key` holds too), so the keys stay distinct.
        morph_key: The morphology's key.
        morph: The morphology these arrays are for.
        g_na: Na density per compartment [nS/um^2].
        g_klt: KLT density per compartment [nS/um^2].
        na_vhalf: Negated Na inactivation midpoint per compartment
            [mV], as C.hinf's vhalf expects.
        vlk: Leak reversal per compartment [mV].
        y0_gates: Initial (m, h, p, w, z, a) steady-state blocks, each
            of length n; None unless rebalance_rest.
        v_rest: The root-found resting potential per compartment [mV],
            where initial_state starts V; None when every compartment
            starts at v0: no rebalance (msoAxon.m's start, which drifts
            about 0.9 mV), or the soma and the axon rebalanced to the
            same potential (an exact steady state).
        na_act_vhalf: Negated Na activation midpoint [mV], as C.minf's
            vhalf expects (same in every compartment).
        na_act_k: Na activation slope factor [mV], negative, as C.minf's
            k expects.
        ih_vhalf: Negated h activation midpoint [mV], as C.ainf's vhalf
            expects (the same in every compartment, but for fits.ih_axon).
        rate: The Q10 rate factor every gate's time constant takes
            (C.taum and the others' q); 1.0 is the model's 35 C.
        ih_rate: The rate factor of the h activation alone: rate divided
            by the Ih time-constant scale.
        g_m: M-type (Kv7) K density per compartment [nS/um^2], or None:
            no M current and no M gate, the state's seven blocks as
            msoAxon.m has them. Set, the state has an eighth block, the
            M activation u (#85).
        fits: The h slope and time-constant fit and the KHT gate
            (C.GateFits, #246); its two_gate, when set, adds the slow h
            gate b as the last block of the state and of y0_gates (#248).
            Its e_h is the h reversal potential, and its ih_axon the
            axon's own h curve.
    """

    key: tuple[float | bool, ...]
    morph_key: str | tuple[Any, ...]
    morph: Morphology
    g_na: np.ndarray
    g_klt: np.ndarray
    na_vhalf: np.ndarray
    vlk: np.ndarray
    y0_gates: tuple[np.ndarray, ...] | None
    v_rest: np.ndarray | None = None
    na_act_vhalf: float = 46.0
    na_act_k: float = -11.0
    ih_vhalf: float = 80.4
    rate: float = 1.0
    ih_rate: float = 1.0
    g_m: np.ndarray | None = None
    fits: C.GateFits = C.GATE_FITS

    def __post_init__(self) -> None:
        """Freezes the arrays (see Morphology)."""
        _freeze(self)

    @property
    def blocks(self) -> int:
        """The state's blocks: V, the six gates, then u and b if they are on."""
        return _blocks(self.g_m, self.fits)


def _blocks(g_m: np.ndarray | None, fits: C.GateFits) -> int:
    """Returns Membrane.blocks for these two fields."""
    return 7 + (g_m is not None) + (fits.two_gate is not None)


def _same(a: object, b: object) -> bool:
    """Returns whether two fields of a Morphology hold the same values."""
    if sparse.issparse(a) and sparse.issparse(b):
        return a.shape == b.shape and (a != b).nnz == 0
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return a is not None and b is not None and np.array_equal(a, b)
    return bool(a == b)


def _plain_label(label: object) -> str:
    """Returns a label as a plain str: a subclass need not be hashable."""
    if type(label) is str:
        return label
    return str.__str__(label) if isinstance(label, str) else repr(label)


def _contents(
    bundle: "Morphology | Membrane", *, jac: bool = False
) -> tuple[Any, ...]:
    """Returns the contents of a bundle, hashable, as part of a cache key.

    Every field of Morphology and Membrane but the keys, a membrane's
    morphology included; not the fields a subclass adds. Built anew
    for each key and not kept on the bundle: the arrays can change under
    it (through a view taken before it was built, in an unpickled copy),
    and no flag shows it.

    Args:
        bundle: The Morphology or Membrane.
        jac: Include Morphology.jac, which scipy's BDF and rest_jacobian
            read, and native runs don't.

    Returns:
        The other values and the arrays' types and shapes, then all the
        arrays' bytes joined: under 10 us for LUMPED.
    """
    values, arrays = [], []

    def add(value: object) -> None:
        if isinstance(value, np.ndarray):
            values.append((value.dtype.str, value.shape))
            arrays.append(value.tobytes())
        elif isinstance(value, tuple | list):
            values.append(len(value))
            for item in value:
                add(item)
        elif isinstance(value, Morphology):
            fields(value, Morphology)
        elif not sparse.issparse(value):
            values.append(value)
        elif jac:
            csc = value if value.format == "csc" else value.tocsc()
            add((csc.shape, csc.indptr, csc.indices, csc.data))

    def fields(value: object, base: type) -> None:
        for name in base.__dataclass_fields__:
            if name == "labels":
                values.append(tuple(map(_plain_label, value.labels)))
            elif name not in ("key", "morph_key"):
                add(getattr(value, name))

    fields(bundle, Morphology if isinstance(bundle, Morphology) else Membrane)
    return (*values, b"".join(arrays))


def _freeze(bundle: object) -> None:
    """Sets every ndarray field of a dataclass bundle read-only.

    Tuples of arrays (Membrane.y0_gates) are frozen element by element.
    """
    for field in dataclasses.fields(bundle):
        value = getattr(bundle, field.name)
        arrays = value if isinstance(value, tuple) else (value,)
        for a in arrays:
            if isinstance(a, np.ndarray):
                a.flags.writeable = False


# The unbranched 45-compartment chain of msoAxon.m (soma, 2 AIS, 21
# internode/node pairs)
_PARENT, _CHILD = np.arange(N - 1), np.arange(1, N)
for _a in (
    CAP,
    _G_AX,
    _PARENT,
    _CHILD,
):  # read-only, as in constants.py
    _a.flags.writeable = False
LUMPED = Morphology(
    key="lumped",
    n=N,
    sa=C.SA,
    cap=CAP,
    g_na=C.G_NA,
    g_kht=C.G_KHT,
    g_klt=C.G_KLT,
    g_h=C.G_H,
    g_lk=C.G_LK,
    parent=_PARENT,
    child=_CHILD,
    g_ax=_G_AX,
    chain=True,
    jac=_chain_jac_sparsity(),
    labels=["soma", "AIS", "AIS"] + ["internode", "node"] * 21,
)


def _plain(value: Any) -> Any:
    """Returns a numpy number as a Python one, and anything else as it is."""
    if isinstance(value, np.floating):  # longdouble's item() is itself
        return float(value)
    if isinstance(value, np.generic) or (
        isinstance(value, np.ndarray) and value.ndim == 0
    ):
        return value.item()
    return value


def _warns(build: Callable[..., "Membrane"]) -> Callable[..., "Membrane"]:
    """Makes membrane() warn of what it built, at the caller's line.

    That is an unstable rest, or a morphology whose settings are not known.
    Apart from membrane() itself, so that models can build a cell's
    membrane once and warn each time the cell is used (#317).
    """

    @functools.wraps(build)
    def wrapper(*args: Any, **kw: Any) -> "Membrane":
        mem = build(*args, **kw)
        warn_if_unknown(mem.morph)
        message = _unstable_rest(mem)
        if message is not None:
            _common.warn_outside(message, UnstableRestWarning)
        return mem

    return wrapper


def warn_if_unknown(morph: "Morphology") -> None:
    """Warns, at the caller's line, if morph's settings are not known.

    Up to 1.13.0 a membrane() of its own refused a morphology with another
    temperature's densities, by its key. A key says nothing sure.
    """
    if morph.applied is None:
        _common.warn_outside(
            "morph was saved by an older msoaxon, which did not record the "
            "settings that its arrays already hold. If they are the "
            "densities of another temperature, the gates do not match them "
            "and the results are wrong. Build it again with this version; "
            "or, if you know that its arrays hold no setting, say so with "
            "dataclasses.replace(morph, applied=multi.Applied())",
            UserWarning,
        )


def _plain_numbers(build: Callable[..., Any]) -> Callable[..., Any]:
    """Makes a cell builder compute in double precision, whatever it is given.

    The keys hold Python numbers, but a float32 length used to give
    float32 arithmetic: arrays a little off those of the same length in
    double, under the same key, so the two shared a pre-stimulus cache
    entry (#282). Python numbers are passed on untouched.
    """

    @functools.wraps(build)
    def wrapper(*args: Any, **kw: Any) -> Any:
        return build(
            *map(_plain, args), **{k: _plain(v) for k, v in kw.items()}
        )

    return wrapper


@_plain_numbers
def with_dendrites(
    length: float = 200.0,
    diameter: float = 5.0,
    n_seg: int = 5,
    klt_lambda: float = 74.0,
    conserve_totals: bool = True,
    dendrite_ra: float = R_AXIAL,
) -> Morphology:
    """Builds Lehnert et al 2014's dendritic variant (their Fig. 8).

    Two identical unbranched dendrites (lateral = ipsilateral input,
    medial = contralateral) of `length` um and `diameter` um, `n_seg`
    compartments each, attached to the soma and appended after the
    axon. The soma shrinks so total membrane stays 8750 um^2 ("the
    somatic surface was reduced to 2467 um^2"); its Na density is scaled
    up so total Na is unchanged. Dendrites have no Na or KHT; KLT and h
    decay exponentially with distance from the soma (length constant
    74 um, Mathews et al 2010), starting from the soma's densities; leak
    and capacitance as at the soma. The paper doesn't give axial
    resistivity, so the model's 100 Ohm cm is the default.

    The paper doesn't say whether total KLT and h were kept when they
    were spread along the dendrites; it does say so for Na.

    Compartments (1-indexed, as for input_node): 46..45+n_seg lateral
    dendrite, proximal to distal; the next n_seg the medial dendrite.

    Args:
        length: Dendrite length [um].
        diameter: Dendrite diameter [um].
        n_seg: Compartments per dendrite.
        klt_lambda: Length constant of the KLT and h decay [um].
        conserve_totals: True (default) scales soma + dendrite KLT and h
            so their totals equal the lumped model's; it reproduces the
            paper's finding that this variant tunes "almost identically"
            to the lumped model (EPSG-pair thresholds within 12%). False
            starts the gradient at the soma's Table 2 density, which
            halves total KLT (thresholds up to 50% lower, somatic spike
            21-30 mV).
        dendrite_ra: Axial resistivity of the dendrite compartments only
            [Ohm cm] (Mathews et al 2010 used 200 Ohm cm for soma and
            dendrites). The soma and axon keep 100.

    Returns:
        A Morphology, with `lateral` and
        `medial` holding each dendrite's 1-indexed compartment numbers.

    Raises:
        ValueError: If length, diameter, n_seg, klt_lambda or
            dendrite_ra is not > 0, or one but klt_lambda is not finite
            (inf gives a uniform density), n_seg is not a whole number,
            or the dendrites need more membrane than the lumped soma has.
    """
    n_seg = _checks.whole("n_seg", n_seg)
    _checks.check_finite(dendrite_ra=dendrite_ra)
    _checks.check_finite_or_inf(klt_lambda=klt_lambda)
    for name, value in (
        ("length", length),
        ("diameter", diameter),
        ("n_seg", n_seg),
        ("klt_lambda", klt_lambda),
        ("dendrite_ra", dendrite_ra),
    ):
        if not value > 0:
            raise ValueError(f"{name} must be > 0, got {value!r}")
    _checks.check_finite(length=length, diameter=diameter)
    n_d = 2 * n_seg
    n = N + n_d
    seg = length / n_seg
    x_mid = (
        np.arange(n_seg) + 0.5
    ) * seg  # distance of each compartment's centre [um]
    sa_d = np.pi * diameter * seg
    soma_sa = C.SA[0] - 2 * n_seg * sa_d
    if soma_sa <= 0:
        raise ValueError(
            "dendrites larger than the lumped soma+dendrite membrane"
        )

    sa = np.concatenate([[soma_sa], C.SA[1:], np.full(n_d, sa_d)])
    L = np.concatenate(
        [[np.sqrt(soma_sa / np.pi)], C.L[1:], np.full(n_d, seg)]
    )  # soma: as Constants.m
    r_cyl = sa / (2 * np.pi * L)
    xa_cm, l_cm = np.pi * r_cyl**2 * 1e-8, L * 1e-4
    decay = np.tile(np.exp(-x_mid / klt_lambda), 2)

    g_na = np.concatenate(
        [[C.G_NA[0] * C.SA[0] / soma_sa], C.G_NA[1:], np.zeros(n_d)]
    )
    g_kht = np.concatenate([C.G_KHT, np.zeros(n_d)])
    g_klt = np.concatenate([C.G_KLT, C.G_KLT[0] * decay])
    g_h = np.concatenate([C.G_H, C.G_H[0] * decay])
    if conserve_totals:
        region = np.r_[0, np.arange(N, n)]  # soma + dendrites
        for g, lumped in ((g_klt, C.G_KLT[0]), (g_h, C.G_H[0])):
            g[region] *= lumped * C.SA[0] / np.sum(g[region] * sa[region])
    g_lk = np.concatenate([C.G_LK, np.full(n_d, C.G_LK[0])])
    cap = np.concatenate([CAP, np.full(n_d, CAP[0])])

    lat = N + np.arange(n_seg)
    med = N + n_seg + np.arange(n_seg)
    parent = np.concatenate([np.arange(N - 1), [0], lat[:-1], [0], med[:-1]])
    child = np.concatenate([np.arange(1, N), lat, med])
    g_ax = (2 / R_AXIAL) / (
        l_cm[parent] / xa_cm[parent] + l_cm[child] / xa_cm[child]
    )
    if dendrite_ra != R_AXIAL:
        # only edges into a dendrite compartment change, so the axon's
        # conductances stay bit-identical; each half-compartment uses its own
        # resistivity
        ra = np.concatenate(
            [np.full(N, R_AXIAL), np.full(n_d, float(dendrite_ra))]
        )
        into = child >= N
        p, c = parent[into], child[into]
        g_ax[into] = 2 / (
            ra[p] * l_cm[p] / xa_cm[p] + ra[c] * l_cm[c] / xa_cm[c]
        )
    labels = (
        LUMPED.labels
        + ["lateral dendrite"] * n_seg
        + ["medial dendrite"] * n_seg
    )
    return Morphology(
        key=(
            "dendrites",
            float(length),
            float(diameter),
            int(n_seg),
            float(klt_lambda),
            bool(conserve_totals),
            float(dendrite_ra),
        ),
        n=n,
        sa=sa,
        cap=cap,
        g_na=g_na,
        g_kht=g_kht,
        g_klt=g_klt,
        g_h=g_h,
        g_lk=g_lk,
        parent=parent,
        child=child,
        g_ax=g_ax,
        chain=False,
        jac=_tree_jac_sparsity(n, parent, child),
        labels=labels,
        lateral=lat + 1,
        medial=med + 1,
    )  # 1-indexed compartment numbers


# The geometry that C.SA, C.L and CAP fold in; with_axon() defaults.
_INTERNODE_LEN = 100.0  # [um]
_NODE_LEN = 1.0  # [um]
_AXON_DIAM = 0.66  # internode, node and distal AIS diameter [um]
_AIS_LEN = 20.0  # both AIS compartments together [um]
_AIS_BASE_DIAM = 1.64  # proximal AIS diameter [um]
_AIS_TAPER = 1.66 / 3  # Constants.m's term, see with_axon
_MYELIN_CM = 0.01  # myelin capacitance [uF/cm^2]
_SOMA_CM = 0.8  # soma, AIS and node capacitance [uF/cm^2]
N_PAIRS = 21  # internode + node pairs


def _pairs(name: str, scale: np.ndarray | float | None) -> np.ndarray:
    """Returns a per-pair multiplier: ones by default, else validated."""
    if scale is None:
        return np.ones(N_PAIRS)
    out = np.broadcast_to(np.asarray(scale, dtype=float), (N_PAIRS,)).copy()
    if not (np.all(np.isfinite(out)) and np.all(out > 0)):
        raise ValueError(f"{name} must be finite and > 0, got {scale!r}")
    return out


@_plain_numbers
def with_axon(
    internode_length: float = _INTERNODE_LEN,
    diameter: float = _AXON_DIAM,
    node_length: float = _NODE_LEN,
    ais_length: float = _AIS_LEN,
    ais_start: float = 0.0,
    myelin_cap: float = _MYELIN_CM,
    internode_scale: np.ndarray | float | None = None,
    node_scale: np.ndarray | float | None = None,
    hold_ld: bool = False,
    hillock_klt: bool = True,
) -> Morphology:
    """Builds the 45-compartment chain with the axon geometry as knobs.

    At the defaults the arrays are bit-identical to LUMPED's (a test
    pins it), so the golden traces hold. Compartments follow the axon
    from the soma out: 1 soma, 2-3 AIS, then 21 internode/node pairs.

    The AIS keeps msoAxon.m's two equal compartments, so ais_length is
    split in half. Its first compartment tapers from the proximal
    diameter to `diameter`; the slant term keeps Constants.m's 1.66/3
    (likely meant 0.66/2, so the frustum is not exact) and scales it
    with `diameter / 0.66`, which leaves the default bits alone and
    changes smoothly. Channel densities, leak and the soma are as in
    LUMPED; node and internode densities are per um^2, so a longer node
    holds more channels. Axial resistivity stays 100 Ohm cm.

    ais_start > 0 inserts one hillock compartment (cylinder of the
    proximal AIS diameter, `ais_start` um long, with the AIS's leak,
    KLT and h densities and no Na or KHT) between the soma and the AIS.
    The numbering stays physical, so it becomes compartment 2 and every
    later compartment moves up by one (AIS 3-4, the last node 46):
    compare sites across ais_start by Morphology.labels, or add one to
    the number. The hillock's channels are a modelling choice, not a
    measured one: hillock_klt=False takes its KLT out (#81), since at the
    AIS's densities a 4 um hillock adds about 36% to the AIS's KLT.

    Args:
        internode_length: Internode length [um].
        diameter: Internode, node and distal AIS diameter [um].
        node_length: Node length [um].
        ais_length: AIS length, both compartments together [um].
        ais_start: Distance from the soma to the AIS [um]; 0 attaches
            it to the soma.
        myelin_cap: Internode capacitance [uF/cm^2].
        internode_scale: Multiplier on internode_length, a scalar or
            one per pair (21): distal shortening is a vector falling
            with the index.
        node_scale: As internode_scale, for node_length.
        hold_ld: True multiplies internode_length by diameter / 0.66,
            so the internode L/d stays at internode_length / 0.66
            (100 / 0.66 at the default length) whatever the diameter;
            False (default) leaves the length free.
        hillock_klt: False gives the hillock no KLT (g_KLT 0; its h and
            leak stay). Without a hillock (ais_start 0) it changes
            nothing. KLT conducts at rest, so take rest from
            membrane(..., rebalance_rest=True) to keep the hillock at v0.

    Returns:
        A Morphology, always an unbranched chain.

    Raises:
        ValueError: If a length, diameter, scale or myelin_cap is not
            finite and > 0, or ais_start is not finite and >= 0.
    """
    for name, value in (
        ("internode_length", internode_length),
        ("diameter", diameter),
        ("node_length", node_length),
        ("ais_length", ais_length),
    ):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    if not (math.isfinite(myelin_cap) and myelin_cap > 0):
        raise ValueError(
            f"myelin_cap must be finite and > 0, got {myelin_cap!r}"
        )
    if not (math.isfinite(ais_start) and ais_start >= 0):
        raise ValueError(
            f"ais_start must be finite and >= 0, got {ais_start!r}"
        )
    inter_scale = _pairs("internode_scale", internode_scale)
    nd_scale = _pairs("node_scale", node_scale)
    ratio = diameter / _AXON_DIAM  # exactly 1.0 at the default
    inter = internode_length * ratio if hold_ld else internode_length
    l_inter = inter * inter_scale
    l_node = node_length * nd_scale
    seg = ais_length / 2

    ais1 = (
        np.pi
        * (_AIS_BASE_DIAM / 2 + diameter / 2)
        * np.sqrt((_AIS_BASE_DIAM / 2 - _AIS_TAPER * ratio) ** 2 + seg**2)
    )
    sa_pair = np.stack([np.pi * l_inter * diameter, np.pi * l_node * diameter])
    sa = np.concatenate(
        [[C.SA[0], ais1, np.pi * seg * diameter], sa_pair.T.ravel()]
    )
    length = np.concatenate(
        [[C.L[0], seg, seg], np.stack([l_inter, l_node]).T.ravel()]
    )
    cap = (
        np.concatenate(
            [
                [_SOMA_CM] * 3,
                np.stack(
                    [np.full(N_PAIRS, myelin_cap), np.full(N_PAIRS, _SOMA_CM)]
                ).T.ravel(),
            ]
        )
        * 1e6
        * 1e-8
    )
    g_na, g_kht, g_klt, g_h, g_lk = (
        C.G_NA,
        C.G_KHT,
        C.G_KLT,
        C.G_H,
        C.G_LK,
    )
    parent, child = _PARENT, _CHILD
    labels = LUMPED.labels
    n = N
    if ais_start > 0:
        sa = np.insert(sa, 1, np.pi * _AIS_BASE_DIAM * ais_start)
        length = np.insert(length, 1, ais_start)
        cap = np.insert(cap, 1, _SOMA_CM * 1e6 * 1e-8)
        g_na = np.insert(g_na, 1, 0.0)
        g_kht = np.insert(g_kht, 1, 0.0)
        g_klt = np.insert(g_klt, 1, C.G_KLT[1] if hillock_klt else 0.0)
        g_h = np.insert(g_h, 1, C.G_H[1])
        g_lk = np.insert(g_lk, 1, C.G_LK[1])
        n = N + 1
        parent, child = np.arange(n - 1), np.arange(1, n)
        labels = ["soma", "hillock", *labels[1:]]
    l_cm = length * 1e-4
    xa_cm = np.pi * (sa / (2 * np.pi * length)) ** 2 * 1e-8
    g_ax = (2 / R_AXIAL) / (
        l_cm[parent] / xa_cm[parent] + l_cm[child] / xa_cm[child]
    )
    return Morphology(
        key=(
            "axon",
            float(internode_length),
            float(diameter),
            float(node_length),
            float(ais_length),
            float(ais_start),
            float(myelin_cap),
            tuple(inter_scale.tolist()),
            tuple(nd_scale.tolist()),
            bool(hold_ld),
        )
        # the key is unchanged wherever the arrays are
        + (() if hillock_klt or ais_start <= 0 else ("no hillock KLT",)),
        n=n,
        sa=sa,
        cap=cap,
        g_na=g_na,
        g_kht=g_kht,
        g_klt=g_klt,
        g_h=g_h,
        g_lk=g_lk,
        parent=parent,
        child=child,
        g_ax=g_ax,
        chain=True,
        jac=LUMPED.jac
        if ais_start <= 0
        else _tree_jac_sparsity(n, parent, child),
        labels=labels,
    )


def axial_current(V: np.ndarray, morph: Morphology = LUMPED) -> np.ndarray:
    """Returns the axial current density, sign convention as in msoAxon.m.

    Args:
        V: Voltage per compartment [mV].
        morph: The morphology.

    Returns:
        The axial current density per compartment [pA/um^2].
    """
    if morph.chain:  # msoAxon.m's own float order
        flow = morph.g_ax * (V[:-1] - V[1:])  # from i to i+1 [mA]
        I = np.zeros_like(V)
        I[:-1] -= flow
        I[1:] += flow
        return -I * 1e9 / morph.sa
    flow = morph.g_ax * (V[morph.parent] - V[morph.child])
    I = np.zeros_like(V)
    np.subtract.at(I, morph.parent, flow)  # the soma is a parent three times
    np.add.at(I, morph.child, flow)
    return -I * 1e9 / morph.sa


# external_current and two.applied_current look like duplicates but each copies
# its own MATLAB file (msoAxon.m / TwoCptODE.m), and they differ on purpose.
# Merging them would change results. The differences:
#
#                 multi (this file)              two (applied_current)
#   units, sign   density [pA/um^2], negative    current [pA], positive
#                 depolarises (enters dV with    depolarises
#                 a minus)
#   where         compartment input_node (but    soma if input_node == 1,
#                 step always into the soma)     else axon
#   area          the soma's for every stimulus  -
#                 but EPSG/EPSGpair, even at
#                 another node
#   window        start < t <= stop (step,       start <= t < stop (step);
#                 sine, Synaptic*, EPSG)         start <= t <= stop (sine,
#                                                Synaptic*)
#   ramp          start <= t <= stop, and only   start <= t <= stop
#                 while 5 < t <= stop + 5
#                 (hardcoded 5); /1000 then
#                 *1e3 round trip
#   ramp2         rises from start               rises from t = 5 (hardcoded)
#   EPSG          cut off at stop                never cut off
#   EPSG, pair    driving force at the input     driving force at the soma,
#                 node                           even with axonal input
#   Synaptic*     driving force at the input     driving force at the soma
#                 node (fixed in PR #103; the
#                 area is still the soma's)
#   SynapticPair  -                              second input zeroed once
#                                                t + diff >= t_end


# One return per stimulus, in msoAxon.m's if/elseif order, so each branch
# can be checked against the table above.
def external_current(  # noqa: PLR0911, PLR0912
    t: float,
    V: np.ndarray,
    stim_type: str,
    s: _common.Stimulus,
    input_node: int,
    sa: np.ndarray = C.SA,
) -> tuple[int, float]:
    """Returns the input current density as (0-based compartment, value).

    Only one compartment ever receives input. Negative is depolarising
    (it enters dV with a minus). "none" means no stimulus. See the table
    above for how this differs from two.applied_current.

    Args:
        t: Time [ms].
        V: Voltage per compartment [mV].
        stim_type: The stimulus name, or "none".
        s: The stimulus settings (_common.stimulus).
        input_node: Where the stimulus enters, 1-indexed (step always
            enters the soma).
        sa: Membrane area per compartment [um^2].

    Returns:
        (k, current density [pA/um^2]); (0, 0.0) when the stimulus is
        off.
    """
    k = input_node - 1
    if stim_type == "ramp":
        # slope, t_top and t_end_local are derived once, in _common.stimulus
        # (msoAxon.m rebinds tEnd to t_end_local here)
        I0 = (
            float(s.start <= t <= s.t_top)
            * s.I
            * (t - s.start)
            * s.slope
            / 1000
        )
        if _solve.RAMP_RISE < t <= s.t_end_local:  # hardcoded 5 originally
            return k, -I0 * 1e3 / sa[0]
    elif stim_type == "ramp2":
        I0 = min(
            float(t >= s.start) * s.I * (t - s.start) * s.slope / 1000,
            s.I / 1000,
        )
        return k, -I0 * 1e3 / sa[0]
    elif stim_type == "step":
        if s.start < t <= s.stop:
            return 0, -s.I / sa[0]  # always the soma, regardless of input_node
    elif stim_type == "sine":
        wave = np.sin(s.two_pi_f * (t - s.start) / 1000)
        if s.start < t <= s.stop:
            return k, -(s.I * wave * (wave > 0)) / sa[0]
    elif stim_type == "Synaptic":
        if s.start < t <= s.stop:
            g = synaptic.interp_g(s.t_syn, s.g_syn, t)
            return k, g * (V[k] - s.VsynE) / sa[0]
    elif stim_type == "SynapticPair":
        if s.start < t <= s.stop:
            g = synaptic.interp_g(s.t_syn, s.g_syn, t) + synaptic.interp_g(
                s.t_syn, s.g_syn, t + s.diff
            )
            return k, g * (V[k] - s.VsynE) / sa[0]
    elif stim_type == "EPSG":
        te = t - s.start
        if s.start < t <= s.stop:
            return k, s.I * (0 - V[k]) * float(te >= 0) * synaptic.epsg_unitary(
                te, s.epsg_tau
            ) / -sa[k]
    elif stim_type == "EPSGpair":
        te = t - s.start
        td = s.stop - s.start
        wave = float(te >= 0) * synaptic.epsg_unitary(
            te, s.epsg_tau, s.inv_peak
        ) + float(te >= td) * synaptic.epsg_unitary(
            te - td, s.epsg_tau, s.inv_peak
        )
        return k, s.I * (0 - V[k]) * wave / -sa[k]
    return 0, 0.0


def bilateral_current(
    t: float,
    V: np.ndarray,
    s: _common.Stimulus,
    a: int,
    b: int,
    sa: np.ndarray,
) -> tuple[tuple[int, float], tuple[int, float]]:
    """Returns the EPSGbilateral input currents.

    The first EPSG is at compartment a (0-based) at s.start, the second
    at b at s.stop.

    Args:
        t: Time [ms].
        V: Voltage per compartment [mV].
        s: The stimulus settings (_common.stimulus).
        a: The first input's compartment, 0-based.
        b: The second input's compartment, 0-based.
        sa: Membrane area per compartment [um^2].

    Returns:
        ((a, density), (b, density)), densities in pA/um^2.
    """
    te = t - s.start
    td = s.stop - s.start
    ia = (
        s.I
        * (0 - V[a])
        * float(te >= 0)
        * synaptic.epsg_unitary(te, s.epsg_tau, s.inv_peak)
        / -sa[a]
    )
    ib = (
        s.I
        * (0 - V[b])
        * float(te >= td)
        * synaptic.epsg_unitary(te - td, s.epsg_tau, s.inv_peak)
        / -sa[b]
    )
    return (a, ia), (b, ib)


def events_current(
    t: float, V: np.ndarray, s: _common.Stimulus, sa: np.ndarray
) -> np.ndarray:
    """Returns the "Events" input current density per compartment.

    Each event's current (synaptic.event_currents, with the driving
    force at its own compartment, as EPSG and EPSGpair have it) divided
    by its compartment's area, summed per compartment; negative
    depolarises, as external_current's values do.

    Args:
        t: Time [ms].
        V: Voltage per compartment [mV].
        s: The stimulus settings (_common.stimulus), with s.events.
        sa: Membrane area per compartment [um^2].

    Returns:
        The densities [pA/um^2], one per compartment (0.0 where no event
        enters).
    """
    ev = s.events
    k = ev["k"]
    i = synaptic.event_currents(t, V[k], ev, s.I)
    return np.bincount(k, weights=-i / sa[k], minlength=len(sa))


def _held(morph: Morphology, setting: str) -> Applied:
    """Returns morph.applied, for a membrane() that applies a setting.

    Raises:
        ValueError: If it is not known (Morphology.applied).
    """
    if morph.applied is None:
        raise ValueError(
            f"{setting} cannot be applied: morph was saved by an older "
            "msoaxon, which did not record the settings that its arrays "
            "already hold. Build it again; or, if you know that they hold "
            "none, give it applied=multi.Applied() with dataclasses.replace"
        )
    return morph.applied


def _if_new(arrays: str, setting: str) -> str:
    """Ends a refusal: what to do if morph's arrays don't hold setting."""
    default = Applied._field_defaults[setting]
    return (
        f". If you gave morph a new {arrays} without it, also give it "
        f"applied=morph.applied._replace({setting}={default!r}); a whole "
        "new Applied() only if all its arrays are new"
    )


def _klt_to_leak(
    kind: str,
    g_klt: np.ndarray,
    morph: Morphology,
    vlk: np.ndarray,
    v0: float,
    key: tuple[float | bool, ...],
    v_rest: np.ndarray | None = None,
) -> tuple[np.ndarray, Morphology, np.ndarray]:
    """Moves KLT into the leak (membrane's klt_to_leak).

    Args:
        kind: "chord" or "slope".
        g_klt: gKLT per compartment, scale factors applied [nS/um^2].
        morph: The morphology whose leak grows.
        vlk: The leak reversal before the substitution [mV].
        v0: The resting potential [mV].
        key: Every setting g_klt and v_rest were built with, for the new
            morphology's key (the leak depends on all of them).
        v_rest: Each compartment's own rest (Membrane.v_rest), where the
            substitution is made instead of v0; None: v0 everywhere.

    Returns:
        (zero gKLT, a copy of morph with the larger leak and its own key,
        the new leak reversal).

    Raises:
        ValueError: For "slope", if the slope conductance of KLT at v0
            (at v_rest, if given) is not positive (well below E_K), or
            if morph's leak already holds KLT or may hold it (#304).
    """
    held = _held(morph, "klt_to_leak")
    if held.klt_to_leak:
        raise ValueError(
            "morph already holds klt_to_leak's leak; build from the "
            "original morphology, or pass the first membrane as mem="
            + _if_new("g_lk", "klt_to_leak")
        )
    V = np.full(morph.n, v0) if v_rest is None else v_rest

    def current(v: np.ndarray) -> np.ndarray:
        """Steady-state KLT current density at v [pA/um^2]."""
        return g_klt * C.winf(v) ** 4 * C.zinf(v) * (v - V_K)

    if kind == "chord":
        g_eff, e = g_klt * C.winf(V) ** 4 * C.zinf(V), V_K
    else:
        h = 1e-3  # central difference [mV]
        g_eff = (current(V + h) - current(V - h)) / (2 * h)
        if ((g_klt > 0) & (g_eff <= 0)).any():
            where = (
                f"v0={v0} mV"
                if v_rest is None
                else "each compartment's rebalanced rest (Membrane.v_rest)"
            )
            raise ValueError(
                f"klt_to_leak='slope' needs a positive KLT slope conductance "
                f"at {where}, which it lacks below about E_K ({V_K} mV)"
            )
        # compartments without KLT have nothing to move (g_eff == 0)
        e = V - current(V) / np.where(g_eff > 0, g_eff, 1.0)
    g_lk = morph.g_lk + g_eff
    # one linear leak standing for the old leak plus g_eff * (V - e)
    vlk = (morph.g_lk * vlk + g_eff * e) / g_lk
    morph = dataclasses.replace(
        morph,
        key=("klt_to_leak", kind, morph.key, v0, *key),
        g_lk=g_lk,
        applied=held._replace(klt_to_leak=kind),
    )
    return np.zeros(morph.n), morph, vlk


def _given(morph: Morphology) -> tuple[tuple[str, Any], ...]:
    """Returns the settings that morph is known to hold already."""
    return () if morph.applied is None else morph.applied.changed()


def _axon_rest(axon_rest: float | None, rebalance_rest: bool) -> float:
    """Checks membrane()'s axon_rest, and returns the axon's rest [mV]."""
    if axon_rest is None:
        return AXON_REST
    if not rebalance_rest:
        raise ValueError("axon_rest needs rebalance_rest=True")
    _checks.check_finite(axon_rest=axon_rest)
    return float(axon_rest)


def _check_channel_knobs(knobs: dict[str, float], morph: Morphology) -> None:
    """Validates membrane()'s numbers but axon_rest and the M and AIS ones.

    Args:
        knobs: name -> value of every one of them.
        morph: The morphology membrane() was asked for.

    Raises:
        ValueError: As membrane() documents.
    """
    _checks.check_number(**knobs)
    if knobs["dendrite_kht_scale"] != 0.0 and morph.lateral is None:
        raise ValueError(
            "dendrite_kht_scale needs a morphology with dendrites "
            "(morph=with_dendrites())"
        )
    nonneg = ("ih_density_scale", "dendrite_kht_scale", "soma_kht_density")
    nonneg += ("soma_klt_scale", "ais_klt_scale", "dendrite_klt_scale")
    positive = ("ih_tau_scale", "na_act_slope", "q10", "q10_conductance")
    for name, value in knobs.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value}")
        if name in nonneg and value < 0:
            raise ValueError(f"{name} must be >= 0, got {value}")
        if name in positive and value <= 0:
            raise ValueError(f"{name} must be > 0, got {value}")


def _kht_key(density: float | None) -> tuple[tuple[str, float], ...]:
    """Returns what soma_kht_density adds to a key: nothing if None."""
    return () if density is None else (("soma_kht_density", float(density)),)


def _scale_channels(
    morph: Morphology,
    ih_density_scale: float,
    dendrite_kht_scale: float,
    conductance: float = 1.0,
    soma_kht_density: float | None = None,
) -> Morphology:
    """Returns morph with gh scaled, and KHT set at the soma and dendrites.

    The densities live in the morphology, as klt_to_leak's leak does: a
    copy with its own key, so every path that reads morph.g_h or
    morph.g_kht (the numpy and Rust right-hand sides, the rest) sees
    them. At the defaults it is morph itself.

    Args:
        morph: The morphology.
        ih_density_scale: Multiplies gh everywhere.
        dendrite_kht_scale: The dendrites' gKHT as a multiple of 0.1
            nS/um^2, the default soma's.
        conductance: Multiplies every voltage-gated density (the Q10
            factor of membrane()'s temperature); the leak keeps its own.
        soma_kht_density: The soma's gKHT [nS/um^2]; None: morph's.

    Returns:
        morph, or the copy.

    Raises:
        ValueError: If morph already holds a temperature's densities, or
            already holds an h scale and another is asked for: the new
            membrane's gates or densities would not match it. Also if
            what it holds is not known and anything is asked for.
    """
    unchanged = (
        ih_density_scale == 1.0
        and dendrite_kht_scale == 0.0
        and conductance == 1.0
        and soma_kht_density is None
    )
    if unchanged and morph.applied is None:
        return morph
    held = _held(morph, "an h or KHT setting or a temperature other than 35 C")
    if held.q10_factor != 1.0:
        raise ValueError(
            "morph already holds a temperature's densities; build from the "
            "original morphology, or pass the first membrane as mem="
            + _if_new("g_na, g_kht, g_klt and g_h", "q10_factor")
        )
    if held.ih_density_scale != 1.0 and ih_density_scale != 1.0:
        raise ValueError(
            "morph already holds an ih_density_scale; build from the "
            "original morphology" + _if_new("g_h", "ih_density_scale")
        )
    if unchanged:
        return morph
    g_h, g_kht = morph.g_h * ih_density_scale, morph.g_kht.copy()
    held = held._replace(
        ih_density_scale=held.ih_density_scale * float(ih_density_scale),
        q10_factor=float(conductance),
    )
    if dendrite_kht_scale != 0.0:  # else keep any KHT morph already has
        g_kht[N:] = dendrite_kht_scale * C.G_KHT[0]
        held = held._replace(dendrite_kht_scale=float(dendrite_kht_scale))
    if soma_kht_density is not None:
        g_kht[0] = soma_kht_density
        held = held._replace(soma_kht_density=float(soma_kht_density))
    return dataclasses.replace(
        morph,
        key=(
            "channels",
            morph.key,
            float(ih_density_scale),
            float(dendrite_kht_scale),
            float(conductance),
            *_kht_key(soma_kht_density),
        ),
        g_na=morph.g_na * conductance,
        g_klt=morph.g_klt * conductance,
        g_h=g_h * conductance,
        g_kht=g_kht * conductance,
        applied=held,
    )


@_warns
@_plain_numbers
def membrane(
    v0: float,
    soma_klt_scale: float = 1.0,
    ais_klt_scale: float = 1.0,
    soma_na_vhalf: float = -62.5,
    rebalance_rest: bool = False,
    morph: Morphology | None = None,
    dendrite_klt_scale: float = 1.0,
    klt_to_leak: str | None = None,
    axon_rest: float | None = None,
    ih_density_scale: float = 1.0,
    ih_vhalf: float = -80.4,
    ih_tau_scale: float = 1.0,
    na_act_vhalf: float = -46.0,
    na_act_slope: float = 11.0,
    dendrite_kht_scale: float = 0.0,
    temperature: float = 35.0,
    q10: float = 3.0,
    q10_conductance: float = 2.0,
    soma_m_density: float = 0.0,
    ais_m_density: float = 0.0,
    node_m_density: float = 0.0,
    ais_cap_scale: float = 1.0,
    ais_leak_scale: float = 1.0,
    ih_slope: float = 10.0,
    ih_tau_fit: tuple[float, ...] = C.IH_TAU_DORSAL_BAUMANN_2013,
    kht_vhalf: float = -23.0,
    kht_slope: float = 6.0,
    kht_power: float = 1,
    kht_tau: float | None = None,
    soma_kht_density: float | None = None,
    ih_two_gate: C.TwoGateH | None = None,
    ih_reversal: float = C.E_H,
    ih_axon_curve: tuple[float, float] | None = None,
) -> Membrane:
    """Builds per-compartment channel overrides for the multi model.

    Defaults reproduce msoAxon.m exactly. The knobs are the ones the
    mature-MSO literature points to.

    Args:
        v0: The resting potential the leak reversals are built from
            [mV].
        soma_klt_scale: Multiplies gKLT at the soma. Kv1 channels rise
            ~4x from P14 to P23 and set the small mature somatic spike
            (Scott et al 2005, J Neurosci 25:7887).
        ais_klt_scale: Multiplies gKLT at the two AIS compartments.
        soma_na_vhalf: Somatic Na steady-state inactivation midpoint
            [mV]; Scott et al 2010 (J Neurosci 30:2039) measured -77 at
            the soma.
        rebalance_rest: Set the leak reversals so the soma rests at v0
            with gating at steady state, and start from that steady
            state. msoAxon.m does neither, so stronger KLT would
            otherwise shift rest. Only the soma, the AIS and any
            dendrites are rebalanced to v0; the axon (internodes and
            nodes) is rebalanced to axon_rest. When the two differ, the
            axial current flows at rest, so the steady state is
            root-found: the soma's leak reversal is solved to hold it at
            v0 exactly, and V starts from the solved profile
            (Membrane.v_rest). The model is then linearised at the rest
            (rest_jacobian: active-full, every gate evolving, whatever
            model_type a run later uses), and an UnstableRestWarning is
            issued when its leading eigenvalue has a positive real part:
            the nodes of Ranvier fire on their own once they rest above
            about -60.5 mV (#128), which is why the axon is not moved to
            v0 by default. The check is linear only: a rest that is
            linearly stable but fires after a large enough kick is not
            caught.
        morph: The morphology these arrays are for (default: msoAxon.m's
            chain).
        dendrite_klt_scale: Multiplies gKLT in the dendrite compartments
            (with_dendrites only). Mathews et al 2010 found dendritic Kv1
            sharpens EPSPs.
        klt_to_leak: Replace KLT in every compartment by a leak, as the
            dynamic-clamp control of Mikiel-Hunter et al 2016: gKLT is
            set to zero and the compartment's leak conductance grows by
            the conductance g_eff of a linear current g_eff * (V - e)
            with the KLT current at v0 (after the scale factors above),
            so the rest potential is unchanged (exactly, with
            rebalance_rest). None (default) keeps KLT. "chord": the
            KLT conductance at v0 with e = E_K, KLT frozen at rest; its
            steep growth with depolarisation is lost, so the steady
            input resistance rises (2.4 to 9.1 MOhm). "slope": the
            slope of the steady-state KLT current at v0 (the tangent),
            which keeps the steady input resistance. The leak lives in
            the morphology, so the returned Membrane carries a copy
            of it with its own key (pass mem alone, or
            morph=mem.morph). With a rebalanced rest that is not uniform,
            each compartment's KLT is replaced at its own rest.
        axon_rest: With rebalance_rest, the potential the axon's
            internodes and nodes are rebalanced to [mV]. None (default)
            is msoAxon.m's AXON_REST, -68 mV, so at v0 = -68 the whole
            cable is rebalanced to v0 as before. axon_rest=v0 rebalances
            the whole cable to v0, which is unstable above about -60.5
            mV.
        ih_density_scale: Multiplies gh in every compartment. Baumann
            et al 2013 (Front Neural Circuits 7:117) found Ih largest
            in ventral, high-frequency cells. KHURANA_2012_H,
            KHURANA_2011_H and KO_2016_H set it to 0.4, 70 nS over the
            soma (and the dendrites of with_dendrites()); the AIS adds
            0.455.
        ih_vhalf: The h activation midpoint [mV] (default -80.4, Baumann
            et al 2013's fit for dorsal, low-frequency cells); it moves
            along the frequency map too. Their ventral fit also has a
            different slope and time-constant shape (ih_slope,
            ih_tau_fit): BAUMANN_2013_VENTRAL_H sets all three. Two
            studies of mature cells measured -60 to -66 mV
            (KHURANA_2012_H, KO_2016_H; #246). Holding the soma at v0 with
            these curves takes an artificial balancing current, not a
            measured leak: the soma's leak reversal goes from -63 mV (the
            default, rebalanced) to -201 (Baumann), -124 (Khurana) or -65
            (Ko) at v0 = -68, and from +2053 to +1995, +2003 or +2034 at
            -58. KHURANA_2011_H's are -134 and +2000,
            and NABEL_2019_KHT's -41 and +2088.
        ih_tau_scale: Multiplies the h activation time constant, on top
            of the temperature factor. Baumann et al 2013: fastest in
            high-frequency cells.
        na_act_vhalf: The Na activation midpoint [mV], in every
            compartment (default: -46, Scott et al 2010). With
            na_act_slope it is for exploring the Na-driven subthreshold
            oscillations of Bondy et al 2021 (J Neurosci 41:6234), who
            did not report values for either; the inactivation midpoint
            is soma_na_vhalf.
        na_act_slope: The Na activation slope factor k [mV], positive
            (default: 11).
        dendrite_kht_scale: gKHT in the dendrite compartments
            (with_dendrites only), the same along them, as a multiple of
            the default somatic gKHT (0.1 nS/um^2). The default 0 is msoAxon.m's
            and Lehnert et al 2014's: KHT at the soma only. Nabel et al
            2019 (Front Cell Neurosci 13:38) found high-voltage-activated
            K channels more evenly spread than KLT, with clear expression
            at distal dendrites, and modelled KHT with equal conductance
            in every compartment: 0.5449 mS/cm^2 alongside KLT, which is
            0.00545 nS/um^2, a scale of about 0.054. The gate stays
            C.pinf (Rothman & Manis), closed near rest, unless the kht_*
            settings change it; NABEL_2019_KHT is Nabel's own gate,
            which is part open near rest (#246).
        temperature: The temperature [C]. Every gate's time constant is
            divided by q10 ** ((temperature - 35) / 10), on top of the
            Q10 factors constants.py already holds for taup and taua,
            and every voltage-gated density is multiplied by
            q10_conductance ** ((temperature - 35) / 10). The model is
            msoAxon.m's, at 35 C, so 35 changes nothing, bit for bit.
            The leak and the synaptic kinetics take no Q10.
        q10: The Q10 of every rate (default 3, the value constants.py
            already uses; Rothman & Manis 2003's). No MSO Q10 has been
            measured, so it is an assumption, not data.
        q10_conductance: The Q10 of the voltage-gated densities (default
            2, Rothman & Manis 2003's suggestion for scaling their
            conductances; also an assumption).
        soma_m_density: M-type (Kv7) K density at the soma [nS/um^2]
            (C.uinf, C.tauu: Jing et al. 2025's gate, km.mod's rates
            with tau factor 0.36, see constants.py). 0 everywhere
            (default) is msoAxon.m: no M current and no M gate in the
            state. Any density > 0 adds an eighth state block, u, which
            evolves whenever KLT's w does (model types with KLT); its
            density takes the Q10 of the other channels
            (q10_conductance). Its time constant takes
            the repo's rate factor (q10, 3 by default) away from 35 C,
            not km.mod's own Q10 of 2.3: a choice, so that every gate
            shares one temperature rule. At 35 C the two agree.
            Battefeld et al 2014 (J Neurosci 34:3719) found Kv7.2/7.3
            rising along the AIS and at nodes.
        ais_m_density: The same in the two AIS compartments.
        node_m_density: The same at the 21 nodes of Ranvier.
        ais_cap_scale: Multiplies the capacitance of the AIS
            compartments: Jing et al 2025's deprivation scenario takes
            1.5 (their AIS capacitance and leak +50%).
        ais_leak_scale: Multiplies the leak conductance of the AIS
            compartments (1.5 in that scenario). Both live in the
            morphology, so a scale other than 1 makes morph a copy with
            its own key (as klt_to_leak does); with rebalance_rest the
            leak reversals are built after the scaling.
        ih_slope: The h activation slope factor [mV], > 0 (default 10,
            Baumann et al 2013's dorsal fit; #246).
        ih_tau_fit: (c, a, v, w) of the h time constant c + a exp(-(V -
            v)^2 / w) at 32 C [ms, ms, mV, mV^2] (default: Baumann et
            al 2013's dorsal fit, C.IH_TAU_DORSAL_BAUMANN_2013). The
            temperature factor from 32 C and ih_tau_scale act on top.
        kht_vhalf: The KHT activation midpoint [mV], in every
            compartment with KHT (default -23, Rothman & Manis 2003).
        kht_slope: Its slope factor [mV], > 0 (default 6).
        kht_power: The power of the gate in the KHT current, 1 (default)
            or 2 (Nabel et al 2019).
        kht_tau: A constant KHT time constant [ms] at 35 C, in place of
            Rothman & Manis 2003's C.taup (None, the default).
        soma_kht_density: The soma's gKHT [nS/um^2] before any Q10 (None,
            the default: 0.1, or what morph holds). dendrite_kht_scale
            stays a multiple of 0.1.
        ih_two_gate: Two h gates in place of one, a C.TwoGateH (#248;
            default None): the fast gate's share of the conductance, and
            each gate's time constant at 35 C, in place of ih_tau_fit.
            Both have the steady state of ih_vhalf and ih_slope, so rest
            and the steady current are one gate's. Adds a state block per
            run; ih_tau_scale and q10 act on both. KHURANA_2012_H and
            KHURANA_2011_H set it.
        ih_reversal: The h reversal potential [mV], in every compartment
            (#248; default -35), between E_K and E_Na. A rebalanced
            rest's leak balances the h current it gives.
            KHURANA_2012_H sets -38 and KHURANA_2011_H -37.
        ih_axon_curve: The h activation midpoint and slope factor [mV] of
            the axon, compartments 2 to 45, in place of ih_vhalf and
            ih_slope (#246; default None: the same curve). Of these only
            the AIS (2 and 3) has h. The soma and the dendrites keep
            ih_vhalf and ih_slope, and the time constant is the same
            everywhere. KO_2016_H sets it.

    Returns:
        A Membrane with key, morph_key, morph, g_na, g_klt, na_vhalf,
        vlk, y0_gates (None unless rebalance_rest), v_rest (None
        unless the rebalanced rest is not uniform) and the Na
        activation, h and rate settings. With ih_density_scale,
        dendrite_kht_scale or a temperature other than 35 set, morph is
        a copy with its own key (as for klt_to_leak): pass mem alone to
        mso_axon, or mem with morph=mem.morph. Do not build another
        membrane from that copy with the same scaling.

    Raises:
        ValueError: If dendrite_klt_scale or dendrite_kht_scale is set
            for a morphology without dendrites, klt_to_leak is not
            None, "chord" or "slope", "slope" at a v0 where KLT has no
            positive slope conductance, axon_rest is set without
            rebalance_rest or is not finite, ih_density_scale,
            dendrite_kht_scale or a KLT scale is negative or not finite,
            ih_tau_scale, na_act_slope or q10 is not positive and
            finite, or ih_vhalf, na_act_vhalf, temperature, v0 or
            soma_na_vhalf is not finite, or temperature and q10 give a rate
            factor that overflows or underflows to zero, an M density is
            negative or not finite, an AIS scale is not finite and > 0,
            ih_slope, ih_tau_fit or a kht_* setting is out of range
            (C.gate_fits), ih_two_gate is (C.two_gate_h) or comes with
            ih_tau_fit, soma_kht_density is negative or not finite,
            ih_axon_curve is not two finite numbers with the second > 0,
            ih_reversal is not between E_K and E_Na, or morph already
            holds a temperature's densities, or a klt_to_leak,
            ih_density_scale, ais_cap_scale or ais_leak_scale that is
            asked for again and would apply twice.
        RuntimeError: If the steady state of a rebalanced rest cannot
            be found.

    Warns:
        UnstableRestWarning: If a rebalanced rest is unstable.
        UserWarning: If morph comes from an older msoaxon's pickle, so that
            the settings its arrays hold are not known.
    """
    given = _given(morph := morph or LUMPED)
    if klt_to_leak not in (None, "chord", "slope"):
        raise ValueError(
            f'klt_to_leak must be None, "chord" or "slope", got {klt_to_leak!r}'
        )
    axon_rest = _axon_rest(axon_rest, rebalance_rest)
    if dendrite_klt_scale != 1.0 and morph.lateral is None:
        raise ValueError(
            "dendrite_klt_scale needs a morphology with dendrites "
            "(morph=with_dendrites())"
        )
    _check_channel_knobs(
        {
            "v0": v0,
            "soma_klt_scale": soma_klt_scale,
            "ais_klt_scale": ais_klt_scale,
            "soma_na_vhalf": soma_na_vhalf,
            "dendrite_klt_scale": dendrite_klt_scale,
            "ih_density_scale": ih_density_scale,
            "dendrite_kht_scale": dendrite_kht_scale,
            "ih_tau_scale": ih_tau_scale,
            "na_act_slope": na_act_slope,
            "q10": q10,
            "q10_conductance": q10_conductance,
            "ih_vhalf": ih_vhalf,
            "na_act_vhalf": na_act_vhalf,
            "temperature": temperature,
            "soma_kht_density": soma_kht_density or 0.0,
        },
        morph,
    )
    try:
        conductance = float(q10_conductance) ** (
            (float(temperature) - 35.0) / 10
        )
    except OverflowError:
        conductance = math.inf
    if not (math.isfinite(conductance) and conductance > 0):
        raise ValueError(
            f"temperature {temperature} with q10_conductance "
            f"{q10_conductance} gives a factor {conductance} that is not "
            "finite and positive"
        )
    morph, g_m = _kv7(
        _scale_channels(
            morph,
            ih_density_scale,
            dendrite_kht_scale,
            conductance,
            soma_kht_density,
        ),
        (soma_m_density, ais_m_density, node_m_density),
        conductance,
        (ais_cap_scale, ais_leak_scale),
    )
    na_act = (-float(na_act_vhalf), -float(na_act_slope))
    try:
        rate = float(q10) ** ((float(temperature) - 35.0) / 10)
    except OverflowError:
        rate = math.inf
    ih_rate = rate / float(ih_tau_scale)
    if not (0 < rate < math.inf and 0 < ih_rate < math.inf):
        raise ValueError(
            f"temperature {temperature} with q10 {q10} gives a rate factor "
            f"{rate}, and {ih_rate} for h with ih_tau_scale {ih_tau_scale}, "
            "that is not finite and positive"
        )
    ih_vh, fits = (
        -float(ih_vhalf),
        C.gate_fits(
            ih_slope, ih_tau_fit, (kht_vhalf, kht_slope, kht_power, kht_tau)
        )._replace(
            two_gate=C.two_gate_h(ih_two_gate, ih_tau_fit, ih_rate),
            e_h=C.h_reversal(ih_reversal),
            ih_axon=C.h_axon_curve(ih_axon_curve),
        ),
    )
    g_klt = morph.g_klt.copy()
    g_klt[0] *= soma_klt_scale
    g_klt[np.isin(morph.labels, "AIS")] *= ais_klt_scale
    g_klt[N:] *= dendrite_klt_scale
    # stored negated, as C.hinf's vhalf (exp((V + vhalf) / 7.77)) expects
    na_vhalf = np.full(morph.n, 62.5)
    na_vhalf[0] = -soma_na_vhalf
    vlk = np.full(morph.n, float(v0))
    y0_gates = v_rest = None
    if rebalance_rest:
        V = np.full(morph.n, float(v0))
        V[np.isin(morph.labels, _AXON_LABELS)] = axon_rest
        # each compartment balanced on its own, as if V were uniform: exact
        # when it is (no axial current flows), else the starting guess
        gates = _gates_at(V, na_vhalf, na_act, ih_vh, g_m is not None, fits)
        vlk = (
            V
            + _ionic(V, gates, morph.g_na, g_klt, morph, g_m, fits) / morph.g_lk
        )
        if axon_rest != v0:
            V, vlk = _solve_rest(
                V,
                vlk,
                morph,
                g_klt,
                na_vhalf,
                na_act,
                ih_vh,
                rate,
                ih_rate,
                g_m,
                fits,
            )
            gates, v_rest = (
                _gates_at(V, na_vhalf, na_act, ih_vh, g_m is not None, fits),
                V,
            )
        y0_gates = gates
    if klt_to_leak:
        g_klt, morph, vlk = _klt_to_leak(
            klt_to_leak,
            g_klt,
            morph,
            vlk,
            float(v0),
            key=(
                float(soma_klt_scale),
                float(ais_klt_scale),
                float(dendrite_klt_scale),
                # what sets v_rest, where the leak is built
                bool(rebalance_rest),
                axon_rest,
                # the gates and M densities the rest is found with
                float(soma_na_vhalf),
                float(soma_m_density),
                float(ais_m_density),
                float(node_m_density),
                na_act[0],
                na_act[1],
                ih_vh,
                rate,
                ih_rate,
                *_fits_key(fits),
            ),
            v_rest=v_rest,
        )
    return Membrane(
        # v0 is in the key because the leak reversals (vlk) are built from
        # it: without it, membrane(-60) and membrane(-68) would share a
        # pre-stimulus cache entry; axon_rest likewise
        key=(
            float(v0),
            float(soma_klt_scale),
            float(ais_klt_scale),
            float(soma_na_vhalf),
            bool(rebalance_rest),
            float(dendrite_klt_scale),
            axon_rest,
            float(ih_density_scale),
            float(ih_vhalf),
            float(ih_tau_scale),
            float(na_act_vhalf),
            float(na_act_slope),
            float(dendrite_kht_scale),
            float(temperature),
            float(q10),
            float(q10_conductance),
        )
        # the M densities only when set, so every key without them is
        # what it was before #85 (the AIS scales are in morph.key)
        + (
            (
                (
                    "kv7",
                    *map(
                        float, (soma_m_density, ais_m_density, node_m_density)
                    ),
                ),
            )
            if g_m is not None
            else ()
        )
        + _kht_key(soma_kht_density)
        + _fits_key(fits)
        # what morph came with, told apart from this call's settings: the
        # same morph.key has KLT or not, by who asked for klt_to_leak
        + ((("morph", *given),) if given else ()),
        morph_key=morph.key,
        morph=morph,
        g_na=morph.g_na,
        g_klt=g_klt,
        na_vhalf=na_vhalf,
        vlk=vlk,
        y0_gates=y0_gates,
        v_rest=v_rest,
        na_act_vhalf=na_act[0],
        na_act_k=na_act[1],
        ih_vhalf=ih_vh,
        rate=rate,
        ih_rate=ih_rate,
        fits=fits,
        g_m=g_m,
    )


# membrane() without its warnings
_silent_membrane = membrane.__wrapped__


def _fits_key(fits: C.GateFits) -> tuple[tuple[Any, ...], ...]:
    """Returns what fits adds to a cache key: nothing at the default (#246).

    So every key without a changed fit stays what it was, and a changed h
    fit's is what it was before the KHT gate and the second h gate.
    """
    last = () if fits.e_h is None else (("ih_reversal", fits.e_h),)
    if fits.ih_axon is not None:
        last += (("ih_axon_curve", *fits.ih_axon),)
    if fits._replace(e_h=None, ih_axon=None) == C.GATE_FITS:
        return last
    kht, two_gate = fits[2:6], fits.two_gate
    return (
        (
            "fits",
            *fits[:2],
            *(kht if kht != C.GATE_FITS[2:6] else ()),
            *(() if two_gate is None else (two_gate,)),
        ),
        *last,
    )


def _kv7(
    morph: Morphology,
    m_density: tuple[float, float, float],
    conductance: float,
    ais_scales: tuple[float, float],
) -> tuple[Morphology, np.ndarray | None]:
    """Validates and builds membrane()'s M densities and AIS scales (#85).

    Args:
        morph: The morphology, after _scale_channels.
        m_density: The soma's, the AIS's and the nodes' M density
            [nS/um^2].
        conductance: The Q10 factor of the voltage-gated densities.
        ais_scales: The AIS capacitance and leak scales.

    Returns:
        (morph with the AIS scaled, the M density per compartment or
        None when every density is 0).

    Raises:
        ValueError: For a density that is negative or not finite, or a
            scale that is not finite and > 0.
    """
    names = ("soma_m_density", "ais_m_density", "node_m_density")
    _checks.check_number(**dict(zip(names, m_density, strict=True)))
    for name, value in zip(names, m_density, strict=True):
        if not (math.isfinite(value) and value >= 0):
            raise ValueError(f"{name} must be finite and >= 0, got {value}")
    names = ("ais_cap_scale", "ais_leak_scale")
    _checks.check_number(**dict(zip(names, ais_scales, strict=True)))
    for name, value in zip(names, ais_scales, strict=True):
        if not (math.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be finite and > 0, got {value}")
    morph = _scale_ais(morph, *map(float, ais_scales))
    if not any(m_density):
        return morph, None
    labels = np.asarray(morph.labels)
    g_m = np.zeros(morph.n)
    g_m[0] = m_density[0]
    g_m[labels == "AIS"] = m_density[1]
    g_m[labels == "node"] = m_density[2]
    return morph, g_m * conductance


def _scale_ais(morph: Morphology, cap: float, leak: float) -> Morphology:
    """Returns morph with the AIS capacitance and leak scaled (membrane()).

    Args:
        morph: The morphology.
        cap: Multiplies the AIS compartments' capacitance.
        leak: Multiplies their leak conductance.

    Returns:
        morph itself when both are 1, else a copy with its own key.

    Raises:
        ValueError: If morph already holds a scale that is asked for, or
            what it holds is not known.
    """
    if cap == 1.0 and leak == 1.0:
        return morph
    held = _held(morph, "an AIS scale")
    for name, array, value in (
        ("ais_cap_scale", "cap", cap),
        ("ais_leak_scale", "g_lk", leak),
    ):
        if value != 1.0 and getattr(held, name) != 1.0:
            raise ValueError(
                f"morph already holds an {name}; build from the original "
                "morphology" + _if_new(array, name)
            )
    ais = np.asarray(morph.labels) == "AIS"
    return dataclasses.replace(
        morph,
        key=("ais", morph.key, cap, leak),
        cap=np.where(ais, morph.cap * cap, morph.cap),
        g_lk=np.where(ais, morph.g_lk * leak, morph.g_lk),
        applied=held._replace(
            ais_cap_scale=held.ais_cap_scale * cap,
            ais_leak_scale=held.ais_leak_scale * leak,
        ),
    )


def _gates_at(
    V: np.ndarray,
    na_vhalf: np.ndarray,
    na_act: tuple[float, float] = (46.0, -11.0),
    ih_vhalf: float = 80.4,
    with_m: bool = False,
    fits: C.GateFits = C.GATE_FITS,
) -> tuple[np.ndarray, ...]:
    """Returns the steady-state gates (m, h, p, w, z, a) at V.

    na_act is (C.minf's vhalf, k) and ih_vhalf C.ainf's vhalf; with_m
    appends the M gate u; fits is Membrane.fits, whose two_gate appends
    the slow h gate b, at a's steady state.
    """
    gates = (
        C.minf(V, *na_act),
        C.hinf(V, na_vhalf),
        C.pinf(V, fits.kht_vhalf, fits.kht_k),
        C.winf(V),
        C.zinf(V),
        _ainf(V, ih_vhalf, fits),
    )
    gates = (*gates, C.uinf(V)) if with_m else gates
    return gates if fits.two_gate is None else (*gates, gates[5])


def _ainf(V: np.ndarray, ih_vhalf: float, fits: C.GateFits) -> np.ndarray:
    """Returns the h activation at V: C.ainf, with fits.ih_axon if set.

    That is the curve of the axon, compartments 2 to N (#246); the soma and
    any dendrites keep ih_vhalf and fits.ih_k.
    """
    a = C.ainf(V, ih_vhalf, fits.ih_k)
    if fits.ih_axon is not None:
        vhalf, slope = fits.ih_axon
        a[1:N] = C.ainf(V[1:N], -vhalf, 1.0 / slope)
    return a


def _v_h(fits: C.GateFits) -> float:
    """Returns the h reversal potential [mV]: membrane()'s, or V_H."""
    return V_H if fits.e_h is None else fits.e_h


def _ionic(
    V: np.ndarray,
    gates: tuple[np.ndarray, ...],
    g_na: np.ndarray,
    g_klt: np.ndarray,
    morph: Morphology,
    g_m: np.ndarray | None = None,
    fits: C.GateFits = C.GATE_FITS,
) -> np.ndarray:
    """Returns the ionic current density but the leak, at steady state.

    In pA/um^2. A slow h gate equals a there, so it needs no term.
    In membrane()'s original float order, which the rebalanced golden
    traces depend on; the M current, when g_m is set, comes last.
    """
    mi, hi, pi, wi, zi, ai = gates[:6]
    current = (
        C.na_open(mi, hi, g_na) * (V - V_NA)
        + morph.g_kht * C.p_open(pi, fits.kht_power) * (V - V_K)
        + g_klt * wi**4 * zi * (V - V_K)
        + morph.g_h * ai * (V - _v_h(fits))
    )
    if g_m is not None:
        current = current + g_m * gates[6] * (V - V_K)
    return current


def _solve_rest(
    V: np.ndarray,
    vlk: np.ndarray,
    morph: Morphology,
    g_klt: np.ndarray,
    na_vhalf: np.ndarray,
    na_act: tuple[float, float] = (46.0, -11.0),
    ih_vhalf: float = 80.4,
    rate: float = 1.0,
    ih_rate: float = 1.0,
    g_m: np.ndarray | None = None,
    fits: C.GateFits = C.GATE_FITS,
) -> tuple[np.ndarray, np.ndarray]:
    """Root-finds a rebalanced rest that is not uniform.

    The unknowns are the soma's leak reversal and every other
    compartment's V; the soma's V stays at V[0] (v0) and the gates
    follow V at steady state, so the zero of _dv is a steady state of
    _rhs with the soma at v0 exactly.

    Args:
        V: The rest each compartment was balanced to [mV]; V[0] is v0.
        vlk: Their leak reversals, balanced compartment by compartment
            (vlk[0] is the starting guess) [mV].
        morph: The morphology.
        g_klt: gKLT per compartment [nS/um^2].
        na_vhalf: Negated Na inactivation midpoint per compartment [mV].
        na_act: Membrane.na_act_vhalf and na_act_k.
        ih_vhalf: Membrane.ih_vhalf.
        rate: Membrane.rate.
        ih_rate: Membrane.ih_rate.
        g_m: Membrane.g_m.
        fits: Membrane.fits.

    Returns:
        (V, vlk) at the steady state.

    Raises:
        RuntimeError: If the solver does not reach the steady state.
    """
    v0 = V[0]

    def unpack(u: np.ndarray) -> tuple[np.ndarray, types.SimpleNamespace]:
        """Returns the state and a stand-in Membrane for unknowns u."""
        v = np.concatenate([[v0], u[1:]])
        lk = np.concatenate([u[:1], vlk[1:]])
        gates = _gates_at(v, na_vhalf, na_act, ih_vhalf, g_m is not None, fits)
        x = np.concatenate([v, *gates])
        mem = types.SimpleNamespace(
            g_na=morph.g_na,
            g_klt=g_klt,
            na_vhalf=na_vhalf,
            vlk=lk,
            na_act_vhalf=na_act[0],
            na_act_k=na_act[1],
            ih_vhalf=ih_vhalf,
            rate=rate,
            ih_rate=ih_rate,
            fits=fits,
            g_m=g_m,
            blocks=_blocks(g_m, fits),
        )
        return x, mem

    def residual(u: np.ndarray) -> np.ndarray:
        """Returns dV/dt at the state the unknowns u describe."""
        x, mem = unpack(u)
        rhs = _fast.quiet(mem, morph)
        if rhs is None:
            return _dv(0.0, x, "none", None, 1, mem, morph)
        return rhs(x)[: morph.n]

    sol = optimize.root(
        residual,
        np.concatenate([vlk[:1], V[1:]]),
        method="hybr",
        options={"xtol": 1e-14},
    )
    x, mem = unpack(sol.x)
    worst = np.abs(_quiet_rhs(mem, morph)(x)).max()
    if not worst <= _REST_RESIDUAL:
        raise RuntimeError(
            f"no steady state for a rebalanced rest at v0={v0} mV "
            f"({sol.message}; largest derivative {worst:.3g})"
        )
    return x[: morph.n], mem.vlk


def _quiet_rhs(
    mem: Membrane | types.SimpleNamespace, morph: Morphology
) -> Callable[[np.ndarray], np.ndarray]:
    """Returns f(x) -> dx/dt with no input and every gate evolving.

    The crate's where runs use it, else _rhs.
    """
    rhs = _fast.quiet(mem, morph)
    if rhs is not None:
        return rhs
    active = (True,) * 6
    return lambda x: _rhs(0.0, x, "none", None, 1, active, mem, morph)


def _column_groups(pattern: sparse.csc_matrix) -> list[np.ndarray]:
    """Groups the columns of a sparsity pattern that share no row.

    Greedy first fit. Perturbing a group's columns together gives each
    of them its own finite difference on its own rows, so a Jacobian
    costs one pair of evaluations per group instead of per column.
    """
    groups: list[list[int]] = []
    taken: list[set[int]] = []
    for j in range(pattern.shape[1]):
        rows = set(pattern.indices[pattern.indptr[j] : pattern.indptr[j + 1]])
        for cols, used in zip(groups, taken, strict=True):
            if not rows & used:
                cols.append(j)
                used.update(rows)
                break
        else:
            groups.append([j])
            taken.append(rows)
    return [np.array(cols) for cols in groups]


def rest_jacobian(mem: Membrane) -> tuple[np.ndarray, np.ndarray]:
    """Returns the Jacobian of the quiet right-hand side at mem's rest.

    Every gate evolves (active-full), and the rest is mem's starting
    state (initial_state), which is a steady state only when mem was
    built with rebalance_rest. Central differences, steps of 1e-6
    relative (at least 1e-6 absolute), taken a group of columns at a
    time over the morphology's sparsity pattern (morph.jac): each entry
    is the one a column-by-column difference gives.

    Args:
        mem: The membrane.

    Returns:
        (J, x): the Jacobian [1/ms], mem.blocks * n square, and the state
        it is taken at.
    """
    morph = mem.morph
    x = initial_state(morph, mem, mem.key[0])
    rhs = _quiet_rhs(mem, morph)
    pattern = sparse.csc_matrix(jac_sparsity(morph, mem))
    J = np.zeros((x.size, x.size))
    for cols in _column_groups(pattern):
        h = 1e-6 * np.maximum(1.0, np.abs(x[cols]))
        up, down = x.copy(), x.copy()
        up[cols] += h
        down[cols] -= h
        diff = rhs(up) - rhs(down)
        for j, hj in zip(cols, h, strict=True):
            rows = pattern.indices[pattern.indptr[j] : pattern.indptr[j + 1]]
            J[rows, j] = diff[rows] / (2 * hj)
    return J, x


def _unstable_rest(mem: Membrane) -> str | None:
    """Returns UnstableRestWarning's message for mem, or None if none is due.

    The verdict is cached by the membrane's settings (key and morph_key),
    for one state of its contents and one right-hand side (the crate's or
    numpy's, _fast.backend) at a time, so rebuilding a membrane, as
    _fast.self_check does on each call, skips the eigenvalue problem; an
    unstable rest still warns every time.

    Args:
        mem: A membrane as membrane() built it, with the key it gave.
    """
    v0, _, _, _, rebalanced, _, axon_rest, *_ = mem.key
    if not rebalanced:
        return None
    key = mem.key, mem.morph_key
    contents = (_fast.backend(), *_contents(mem, jac=True))
    if key not in _STABILITY or _STABILITY_OF.get(key) != contents:
        if key not in _STABILITY and len(_STABILITY) >= _STABILITY_SIZE:
            oldest = next(iter(_STABILITY))
            del _STABILITY[oldest]
            _STABILITY_OF.pop(oldest, None)
        _STABILITY[key] = _instability(mem, v0, axon_rest)
        _STABILITY_OF[key] = contents
    return _STABILITY[key]


def _instability(mem: Membrane, v0: float, axon_rest: float) -> str | None:
    """Returns UnstableRestWarning's message for mem, or None if stable.

    Args:
        mem: A membrane built with rebalance_rest.
        v0: The soma's rest [mV].
        axon_rest: The axon's [mV].
    """
    J, x = rest_jacobian(mem)
    # eigenvalues alone cost a sixteenth of eig: vectors only if unstable
    if np.linalg.eigvals(J).real.max() <= 0:
        return None
    lam, vec = np.linalg.eig(J)
    i = int(np.argmax(lam.real))
    n = mem.morph.n
    k = int(np.argmax(np.abs(vec[:n, i])))  # where the growing mode lives
    family = mem.morph.labels[k]
    rests = x[:n][np.array(mem.morph.labels) == family]
    return (
        f"the rebalanced rest (soma {v0} mV, axon {axon_rest} mV) is "
        f"unstable: the leading eigenvalue is {lam[i].real:+.3f} "
        f"+/- {abs(lam[i].imag):.3f}j /ms, and its mode is largest in "
        f"the {family} compartments (most at compartment {k + 1}), which "
        f"rest at {rests.min():.1f} to {rests.max():.1f} mV. The cell will "
        f"fire with no input; nodes of Ranvier rebalanced above about "
        f"-60.5 mV do (#128)."
    )


def _dv(
    t: float,
    x: np.ndarray,
    stim_type: str,
    s: _common.Stimulus,
    input_node: int,
    mem: Membrane,
    morph: Morphology = LUMPED,
    input_node2: int | None = None,
) -> np.ndarray:
    """Computes the voltage derivatives alone: _rhs's first n entries.

    For the settled stop, which needs only these: it skips the gates'
    derivatives, most of _rhs's exp calls. A copy of _rhs's voltage
    block in the same float order rather than a helper _rhs calls, which
    would cost every right-hand side call about a microsecond;
    tests/test_settled.py checks the two agree bit for bit, so keep them
    in step. Which gates evolve doesn't matter here: the currents use
    every gate's value.

    Returns:
        dV/dt per compartment [mV/ms].
    """
    blocks = x.reshape(mem.blocks, morph.n)
    V, m, h, p, w, z, a = blocks[:7]
    INa = C.na_open(m, h, mem.g_na) * (V - V_NA)
    IKHT = morph.g_kht * C.p_open(p, mem.fits.kht_power) * (V - V_K)
    IKLT = mem.g_klt * w**4 * z * (V - V_K)
    if mem.fits.two_gate is not None:
        a = C.h_open(a, blocks[-1], mem.fits.two_gate.fast_share)
    Ih = morph.g_h * a * (V - _v_h(mem.fits))
    Ilk = morph.g_lk * (V - mem.vlk)
    total = INa + IKHT + IKLT + Ih + Ilk
    if mem.g_m is not None:  # the M current (#85), last
        total = total + mem.g_m * blocks[7] * (V - V_K)
    if stim_type == "EPSGbilateral":
        for k, iext in bilateral_current(
            t, V, s, input_node - 1, input_node2 - 1, morph.sa
        ):
            total[k] += iext
    elif stim_type == "Events":
        total += events_current(t, V, s, morph.sa)
    else:
        k, iext = external_current(t, V, stim_type, s, input_node, morph.sa)
        total[k] += iext
    return -(total + axial_current(V, morph)) / morph.cap


def _rhs(
    t: float,
    x: np.ndarray,
    stim_type: str,
    s: _common.Stimulus,
    input_node: int,
    active: tuple[bool, ...],
    mem: Membrane,
    morph: Morphology = LUMPED,
    input_node2: int | None = None,
) -> np.ndarray:
    """Computes the right-hand side.

    Arithmetic keeps msoAxon.m's expressions and their order, so the
    golden traces stay stable; the speed comes from writing into one
    output array and skipping gates that are switched off.
    """
    n = morph.n
    blocks = x.reshape(mem.blocks, n)
    V, m, h, p, w, z, a = blocks[:7]
    out = np.empty_like(x)
    d = out.reshape(mem.blocks, n)

    INa = C.na_open(m, h, mem.g_na) * (V - V_NA)
    IKHT = morph.g_kht * C.p_open(p, mem.fits.kht_power) * (V - V_K)
    IKLT = mem.g_klt * w**4 * z * (V - V_K)
    # linear in activation, as in RM03 (no power given in Lehnert or Baumann)
    two_gate = mem.fits.two_gate
    if two_gate is None:
        Ih = morph.g_h * a * (V - _v_h(mem.fits))
    else:  # the slow gate b is the last block (#248)
        a_open = C.h_open(a, blocks[-1], two_gate.fast_share)
        Ih = morph.g_h * a_open * (V - _v_h(mem.fits))
    Ilk = morph.g_lk * (
        V - mem.vlk
    )  # leak reversal = resting potential by default

    total = INa + IKHT + IKLT + Ih + Ilk
    if mem.g_m is not None:
        # M-type K (#85), linear in u as km.mod; added last, so a membrane
        # without it keeps every bit
        total = total + mem.g_m * blocks[7] * (V - V_K)
    if stim_type == "EPSGbilateral":
        for k, iext in bilateral_current(
            t, V, s, input_node - 1, input_node2 - 1, morph.sa
        ):
            total[k] += iext
    elif stim_type == "Events":
        total += events_current(t, V, s, morph.sa)
    else:
        k, iext = external_current(t, V, stim_type, s, input_node, morph.sa)
        total[k] += iext  # the other compartments would add an exact 0.0
    d[0] = -(total + axial_current(V, morph)) / morph.cap

    act_m, act_h, act_p, act_w, act_z, act_a = active
    # sources for each time constant are in constants.py
    q = mem.rate  # the Q10 factor; 1.0 leaves every bit as it was
    d[1] = (
        (C.minf(V, mem.na_act_vhalf, mem.na_act_k) - m) / C.taum(V, q)
        if act_m
        else 0.0
    )
    d[2] = (
        (C.hinf(V, mem.na_vhalf) - h) / C.tauh(V, q) if act_h else 0.0
    )  # per-compartment midpoint
    fits = mem.fits
    d[3] = (
        (C.pinf(V, fits.kht_vhalf, fits.kht_k) - p) / C.taup(V, q, fits.kht_tau)
        if act_p
        else 0.0
    )
    d[4] = (C.winf(V) - w) / C.tauw(V, q) if act_w else 0.0
    d[5] = (C.zinf(V) - z) / C.tauz(V, q) if act_z else 0.0
    if two_gate is not None:
        if act_a:
            a_inf = _ainf(V, mem.ih_vhalf, fits)
            d[6] = (a_inf - a) / C.tau_ih(V, mem.ih_rate, two_gate.fast)
            d[-1] = (a_inf - blocks[-1]) / C.tau_ih(
                V, mem.ih_rate, two_gate.slow
            )
        else:
            d[6] = d[-1] = 0.0
    else:
        d[6] = (
            (_ainf(V, mem.ih_vhalf, fits) - a)
            / C.taua(V, mem.ih_rate, fits.ih_tau)
            if act_a
            else 0.0
        )
    if mem.g_m is not None:  # u moves with KLT's w
        d[7] = (C.uinf(V) - blocks[7]) / C.tauu(V, q) if act_w else 0.0
    return out


def initial_state(morph: Morphology, mem: Membrane, v0: float) -> np.ndarray:
    """Returns mso_axon's initial state: V, then the six gates.

    V is mem.v_rest when set (a rebalanced rest that is not uniform),
    and v0 is then ignored; otherwise V is v0 in every compartment.

    Args:
        morph: The morphology (its n sets the block length).
        mem: The channel overrides; its y0_gates (rebalance_rest) are the
            starting gates, else msoAxon.m's rounded _GATE0, and its
            v_rest, if set, the starting V instead of v0 (a rebalanced
            rest that is not uniform: the root-found steady state).
        v0: The initial potential [mV].

    Returns:
        The state vector, mem.blocks * morph.n long, in the module
        docstring's layout.
    """
    n = morph.n
    if mem.y0_gates is None:
        # the M gate (Membrane.g_m) starts at its steady state at v0
        u0 = [] if mem.g_m is None else [np.full(n, C.uinf(float(v0)))]
        if mem.fits.two_gate is not None:
            u0.append(np.full(n, _GATE0[5]))  # the slow h gate, as the fast
        return np.concatenate(
            [np.full(n, float(v0))] + [np.full(n, g) for g in _GATE0] + u0
        )
    if mem.v_rest is not None:
        return np.concatenate([mem.v_rest, *mem.y0_gates])
    return np.concatenate([np.full(n, float(v0)), *mem.y0_gates])


def mso_axon(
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
    max_step: float | None = None,
    stop_on_spike: float | None = None,
    mem: Membrane | None = None,
    morph: Morphology | None = None,
    input_node2: int | None = None,
    stop_when_settled: bool = False,
    mode: str | None = None,
    *,
    tol: float | None = None,
    _decide: bool | str = False,
) -> tuple[np.ndarray, np.ndarray] | _solve.Decision | _solve.Search | None:
    """Runs the multi-compartment model.

    Compartments are 1-indexed and times in ms, as in msoAxon.m.

    Args:
        stim_type: One of MSO_STIM_TYPES. What `start`, `stop` and `I`
            mean depends on it:
            step, sine: current [pA] on from start to stop (step always
                into the soma);
            ramp: rises from 0 at start to I [pA] at stop, then off;
            ramp2: rises with slope I/(stop - start) from start, then
                holds at I [pA];
            EPSG: peak conductance [nS] of the unitary EPSG waveform,
                onset at start (in this model it is also cut off at
                stop);
            EPSGpair: two EPSGs at input_node, onsets at start and stop;
            EPSGbilateral: first EPSG at input_node at start, second at
                input_node2 at stop;
            Synaptic, SynapticPair: I is ignored; the conductance comes
                from `syn`, applied from start to stop;
            Events: the event list in `syn.events` (synaptic.Event: any
                number of EPSG-shaped conductances, each with its own
                onset, compartment, peak, kinetics and reversal, never
                cut off); I scales every peak (1.0 uses them as given);
                start, stop and input_node are ignored.
        start: See stim_type [ms].
        stop: See stim_type [ms].
        I: See stim_type.
        node: The compartment stop_on_spike compares with the soma
            (msoAxon.m itself ignores it). node=1 is the soma, so
            stop_on_spike would never fire.
        model_type: Which channels are active (ACTIVE_GATES).
        t_end: End time [ms].
        v0: Initial and (unless mem says otherwise) leak reversal
            potential [mV].
        input_node: Where the stimulus enters.
        syn: Synaptic waveform settings (SynParams), also the EPSG time
            constants.
        max_step: Largest solver step; defaults to 0.1 * t_end, ode15s's
            default MaxStep.
        stop_on_spike: If given (mV), stop as soon as compartment `node`
            rises that far above the soma; t then ends before t_end. The
            last sample is the crossing to within rounding, so its
            difference can be a hair under the criterion.
        mem: Channel overrides from membrane() (default: msoAxon.m's
            own).
        morph: LUMPED, with_dendrites() or with_axon(); defaults to
            mem's morphology, else LUMPED.
        input_node2: Second input site for "EPSGbilateral" (first EPSG
            at input_node at `start`, second at input_node2 at `stop`),
            e.g. the middle compartment of each dendrite; an error with
            any other stimulus.
        stop_when_settled: With stop_on_spike, also stop once the input
            is over and the run has settled (_solve.settled_event), for
            callers that only need yes/no.
        mode: "exact" runs the numpy right-hand side (_rhs, the
            reference); "fast" runs its Rust port (the `fast` extra)
            under scipy's BDF; "native" also integrates in Rust
            (diffsol's BDF), agreeing with the reference within the
            solver tolerance. Each issues a DriftWarning on first use.
            None (default): the MSOAXON_MODE environment variable if
            set, else "native" when the extension is installed, else
            "exact". See _fast.
        tol: The BDF's rtol = atol, finite and > 0; None is RTOL and ATOL.

        _decide: Private, for _dispatch's spike tests: return
            _solve.spike_decision's Decision instead of (t, x),
            computed in Rust in native mode. Needs stop_on_spike.
            "search": in native mode, a _solve.Search over this run's
            amplitude, for coincidence.threshold; else None.

    Returns:
        (t, y) with y shaped (n_times, 7 * n), or with n more columns for
        each of mem's M current and two-gate h current; see the module
        docstring for the state layout.

    Raises:
        ValueError: For unknown names, out-of-range compartments, a
            ramp with stop <= start, an input_node2 that is missing or
            that the stimulus does not use, a mem built for another
            morphology, an unknown mode, a t_end, max_step or tol that is
            not > 0, an infinite t_end or tol, a compartment that is not
            a whole number, or a value the stimulus uses that is not
            finite (stop may be inf, except for a ramp: the input then
            stays on), or a stop before start (but for the pairs of
            EPSGs, whose onsets they are).

    Warns:
        msoaxon.ShortInputWarning: If a synaptic input ends early because
            SynParams' t_end was left out.
    """
    morph = morph or (mem.morph if mem is not None else LUMPED)
    node, input_node = _common.check_args(
        stim_type,
        model_type,
        node,
        input_node,
        min_node=1,
        start=start,
        stop=stop,
        stim_types=MSO_STIM_TYPES,
        n_max=morph.n,
        node_max=C.N_CPT + ("hillock" in morph.labels),
    )
    _common.check_times(t_end, max_step, tol)
    if input_node2 is not None:
        input_node2 = _checks.whole("input_node2", input_node2)
    if stim_type == "EPSGbilateral" and not (
        input_node2 and 1 <= input_node2 <= morph.n
    ):
        raise ValueError(
            f"EPSGbilateral needs input_node2 in 1..{morph.n}, "
            f"got {input_node2}"
        )
    if stim_type != "EPSGbilateral" and input_node2 is not None:
        raise ValueError(
            'input_node2 is only used by stim "EPSGbilateral", got '
            f"input_node2={input_node2} with {stim_type!r}"
        )
    if model_type not in ACTIVE_GATES:
        raise ValueError(f"unknown model type {model_type!r}")
    syn = syn or synaptic.SynParams(t_end=t_end)
    _common.check_stimulus(stim_type, start, stop, I, v0, stop_on_spike, syn)
    if stim_type == "EPSG":  # it ends at stop here; two_cpt ignores stop
        _common.check_span(start, stop)
    if stim_type == "Events":
        synaptic.check_events(tuple(syn.events), morph.n, t_end)

    _common.warn_short_input(stim_type, stop, t_end, syn)
    s = _common.stimulus(stim_type, start, stop, I, t_end, syn)
    if stim_type == "Events":
        start, stop = s.start, s.stop  # the first and last onset
    active = tuple(bool(g) for g in ACTIVE_GATES[model_type])
    mem = mem or membrane(v0, morph=morph)
    if mem.morph_key != morph.key or (
        # under the same key: a copy with other contents (#294)
        mem.morph is not morph
        and not all(
            # a subclass may have an equality of its own
            _same(getattr(mem.morph, name), getattr(morph, name))
            for name in Morphology.__dataclass_fields__
            if name != "applied"  # a record, which an old pickle lacks
        )
    ):
        raise ValueError(
            "mem was built for a different morphology; pass morph= to "
            "membrane(), and mem alone or with morph=mem.morph here"
        )
    n = morph.n
    y0 = initial_state(morph, mem, v0)
    cuts = _solve.breakpoints(
        stim_type,
        start,
        stop,
        t_end,
        onsets=() if s.events is None else s.events["t"],
    )
    mode = _fast.resolve(mode)
    if mode in ("fast", "native"):
        # native: the same Rust right-hand side, its segments solved in Rust
        build = _fast.build if mode == "fast" else _fast.build_native
        rhs = build(stim_type, s, input_node, active, mem, morph, input_node2)
        quiet_rhs = build("none", s, input_node, active, mem, morph)
        # the settled check slices the Rust RHS: at about 3.5 us a call it
        # costs under 2% of a ramp search, so a dV-only port would not pay
        dv = lambda t, x: rhs(t, x)[:n]  # noqa: E731
    else:
        rhs = lambda t, x: _rhs(  # noqa: E731
            t, x, stim_type, s, input_node, active, mem, morph, input_node2
        )
        quiet_rhs = lambda t, x: _rhs(  # noqa: E731
            t, x, "none", s, input_node, active, mem, morph
        )
        dv = lambda t, x: _dv(  # noqa: E731
            t, x, stim_type, s, input_node, mem, morph, input_node2
        )
    quiet = None
    # unlike two_cpt, step shares the prefix: msoAxon.m switches stimuli on for
    # t > start (the EPSG waveforms are zero at onset), so the equations at
    # t == start are still stimulus-free. The mode is part of the key: the two
    # right-hand sides need not agree in the last bits.
    # The contents tell a copy that kept its key apart (#294), morph's
    # within mem's.
    # (each of _decide="trials"'s runs decides for itself)
    if _decide == "trials" or _solve.pre_stimulus_is_quiet(cuts, start, stop):
        quiet = (
            (
                *("mso", model_type, float(v0), mem.key, morph.key),
                _contents(mem, jac=mode != "native"),
                mode,
            ),
            quiet_rhs,
        )
    return _solve.integrate(
        rhs,
        y0,
        t_end,
        cuts,
        rtol=RTOL if tol is None else tol,
        atol=ATOL if tol is None else tol,
        max_step=(MAX_STEP_FRACTION * t_end if max_step is None else max_step),
        jac_sparsity=jac_sparsity(morph, mem),
        quiet=quiet,
        stop_event=_common._stops(
            dv, node - 1, stop_on_spike, stop_when_settled, stim_type, s
        ),
        decide=_decide,
    )
