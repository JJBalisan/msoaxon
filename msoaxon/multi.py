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

Some of its constants (the names in capitals) may be rebound between runs, as
in `multi.V_NA = 74.0`, and the runs, the workers and the caches follow (#321);
not while a run is going on in another thread. The others are refused with an
error that says why. docs/models.md lists both (_watch.SUPPORTED and
_watch.REFUSED). A container in one must not be changed in place, and
importlib.reload of an msoaxon module is unsupported.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m
(the other MATLAB files: the same address with their name), built by JJ
Balisanyuka-Smith and Madison Shoraka during a summer research internship
supervised by Joshua H. Goldwyn.
"""

import contextvars
import dataclasses
import functools
import inspect
import math
import numbers
import operator
import sys
import types
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np
from scipy import optimize, sparse

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _fast,
    _namespaces,
    _solve,
    _watch,
    constants as C,
    synaptic,
)

_namespaces.register(__name__)

N = C.N_CPT

# specific capacitance, uF/cm^2 converted to ms*nS/um^2
CAP = np.concatenate([[0.8, 0.8, 0.8], np.tile([0.01, 0.8], 21)]) * 1e6 * 1e-8
# Those of _watch.SUPPORTED, in this module, constants and two, may be changed
# between runs, not while a run is going on in another thread (_watch); the
# others are refused.
V_NA, V_K, V_H = 69.0, -90.0, C.E_H
R_AXIAL = 100.0  # specific axial resistivity [Ohm cm]

# conductance between neighbouring compartments i and i+1 (the (2/R)/(...) term)
_G_AX = (2 / R_AXIAL) / (C.L_CM[:-1] / C.XA_CM[:-1] + C.L_CM[1:] / C.XA_CM[1:])

MSO_STIM_TYPES = _common.STIM_TYPES + ("EPSGbilateral",)

# msoAxon.m's resting potential [mV]: where membrane(rebalance_rest=True)
# holds the axon (internodes and nodes) unless axon_rest says otherwise
AXON_REST = -68.0

# msoAxon.m's v0 [mV]: membrane(v0) without rebalance_rest rests near it
# whatever v0 is, as its gates start at the steady state there (_GATE0)
_V0 = -68.0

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
# _unstable_rest's verdicts, (None or the warning's message,), by the axon's
# rest, the membrane's _contents, the evolving gates and the module constants
# (_watch.key()), oldest dropped first
_STABILITY: dict[tuple[Any, ...], tuple[str | None]] = {}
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
# every gate evolving: what membrane(rebalance_rest=True) judges its rest by
ALL_GATES = (True,) * 6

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


def _index_type(jac: Any) -> type[np.signedinteger]:
    """Returns the index type scipy's sparse matrices chose for a pattern."""
    fits = max(jac.nnz, *jac.shape) <= np.iinfo(np.int32).max
    return np.int32 if fits else np.int64


def _in_order(jac: sparse.csc_array) -> bool:
    """Returns whether each column's rows rise, so none is there twice.

    The pattern's own flags are not asked: they are what its maker said.
    """
    rises = np.diff(jac.indices) > 0
    ends = np.asarray(jac.indptr[1:-1])
    rises[ends[(ends > 0) & (ends < jac.indices.size)] - 1] = True
    return bool(rises.all())


def _narrow(jac: sparse.csc_array) -> sparse.csc_array:
    """Gives a pattern's index arrays the type scipy's sparse matrices chose.

    That is int32 where the shape and the count fit, as here. A sparse
    array keeps the type it was given, int64 from numpy's index arrays, and
    _contents reads the type: equal patterns must have one. In place.
    """
    kind = _index_type(jac)
    jac.indices = jac.indices.astype(kind, copy=False)
    jac.indptr = jac.indptr.astype(kind, copy=False)
    return jac


def _chain_jac_sparsity() -> sparse.csc_array:
    """Returns the Jacobian pattern of msoAxon.m's unbranched chain.

    dV couples to neighbouring V and its own gates; each gate to its own V.
    """
    I = sparse.eye_array(N)
    tri = sparse.diags_array([1.0, 1.0, 1.0], offsets=[-1, 0, 1], shape=(N, N))
    blocks = [[tri] + [I] * 6] + [
        [I] + [I if j == i else None for j in range(6)] for i in range(6)
    ]
    return _narrow(sparse.block_array(blocks).tocsc())


def _tree_jac_sparsity(
    n: int, parent: np.ndarray, child: np.ndarray, gates: int = 6
) -> sparse.csc_array:
    """Returns _chain_jac_sparsity's pattern for any tree.

    dV couples to its own V, to each V it shares an edge
    (parent[k], child[k]) with, and to its own gates; each gate to its
    own V. `gates` is Membrane.blocks - 1: 6, and one more for each of
    the M gate and the slow h gate.
    """
    I = sparse.eye_array(n, format="csr")
    adj = sparse.coo_array(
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
    return _narrow(sparse.block_array(blocks).tocsc())


# jac_sparsity's patterns with more than six gates, by the morphology's
# _contents (a subclass may have its own ==) and gate count
_M_JAC: dict[tuple[Any, ...], sparse.csc_array] = {}


def jac_sparsity(morph: "Morphology", mem: "Membrane") -> sparse.csc_array:
    """Returns the Jacobian pattern of a run on morph with mem.

    morph.jac, unless mem has the M current or the two-gate h current: then
    the same tree with those gates too, built once per morphology. A copy,
    the caller's to change: every later run on morph uses the one kept.
    """
    morph, mem = _read_both(morph, mem)
    gates = mem.blocks - 1
    if gates == 6:
        return morph.jac.copy()
    key = _contents(morph), gates
    jac = _M_JAC.get(key)
    if jac is None:
        jac = _tree_jac_sparsity(morph.n, morph.parent, morph.child, gates)
        _solve.store(_M_JAC, 64, key, jac)
    return jac.copy()


@_checks.own
class _Densities(NamedTuple):
    """What membrane() sets per compartment, under Membrane's names."""

    cap: np.ndarray
    g_na: np.ndarray
    g_kht: np.ndarray
    g_klt: np.ndarray
    g_h: np.ndarray
    g_lk: np.ndarray
    g_m: np.ndarray | None


class _Bundle:
    """What a Morphology and a Membrane share: arrays nobody can change.

    Each has copies of its own, also after copying and pickling, so a cell
    can be shared between runs and threads.
    """

    def __post_init__(self) -> None:
        """Takes read-only copies of the arrays."""
        _freeze(self)

    def __getstate__(self) -> Any:
        """Returns what a copy or a pickle keeps: not _contents' result."""
        state = super().__getstate__()
        # a subclass with slots has its state in two parts
        parts = state if isinstance(state, tuple) else (state,)
        # the mark of msoaxon's own copy is on an object of the class
        # itself only: a class of the caller's keeps a `_read` of its own
        exact = type(self) is Membrane or type(self) is Morphology
        drop = _checks.BUNDLE_NOT_KEPT if exact else ("_known_contents",)
        return (
            {k: v for k, v in parts[0].items() if k not in drop},
            *parts[1:],
        )

    def __setstate__(self, state: Any) -> None:
        """Restores a copy or a pickle.

        Raises:
            ValueError: If it was pickled by msoaxon 1.x, whose membranes
                lack densities, and whose morphologies may hold a
                membrane's settings.
        """
        fields = {}
        for part in state if isinstance(state, tuple) else (state,):
            fields |= part or {}
        if isinstance(fields.get("labels"), list) or "g_h" not in fields:
            raise ValueError(
                f"this {type(self).__name__} was saved by msoaxon 1.x, which "
                "stored the densities in another way; build it again"
            )
        for name, value in fields.items():
            object.__setattr__(self, name, value)
        _freeze(self)


@dataclasses.dataclass(frozen=True, eq=False)
class Morphology(_Bundle):
    """A multi-compartment morphology (LUMPED, with_dendrites(), with_axon()).

    The geometry, and the densities a membrane starts from. membrane() never
    changes it: the densities a run uses are the Membrane's.

    Two are equal, and hash alike, when their contents are: every field but
    `key`, to the last bit (#322). So two built with the same settings are,
    also after pickling (#282), and a changed copy is not, whatever its key
    (#294). Cells and caches go by this.
    The arrays are read-only copies of those given, and `labels` is a
    tuple, since every run that uses a Morphology shares it.
    Treat it as frozen: changing it in place by any means numpy still
    allows (__setstate__, strides, the buffer behind an np.frombuffer
    input, resizing jac) is unsupported. Build a new one, with
    dataclasses.replace or with_axon(), with_dendrites().
    A subclass with an __eq__ and a __hash__ of its own is not supported: a
    cached membrane can then be that of another object it calls equal.

    Attributes:
        key: A label that says how it was built. Nothing compares it.
        n: Number of compartments (45 for LUMPED).
        sa: Membrane area per compartment [um^2].
        cap: Capacitance per compartment [ms nS/um^2].
        g_na: Na density per compartment [nS/um^2].
        g_kht: KHT density per compartment [nS/um^2].
        g_klt: KLT density per compartment [nS/um^2].
        g_h: h density per compartment [nS/um^2].
        g_lk: Leak density per compartment [nS/um^2].
        parent: The axial edges, 0-based: current flows along
            parent[k] -> child[k].
        child: See parent.
        g_ax: Conductance of each axial edge [S].
        chain: True if the edges are exactly 0-1-2-..., as in
            msoAxon.m.
        jac: Sparsity pattern of the 7n x 7n Jacobian for the BDF
            solver, kept as a scipy.sparse.csc_array. A pattern in
            another form, dense or a sparse matrix too, is converted.
            It was a sparse matrix before 2.0: with an array, ``*``
            multiplies entry by entry and ``@`` is the matrix product.
        labels: A name per compartment ("soma", "AIS", "node", "lateral
            dendrite", ...).
        lateral: 1-indexed compartment numbers of the lateral dendrite,
            proximal to distal; None without one. with_dendrites() and
            tree() set it. Any compartments after the soma, 2 to n: the
            dendrite scales of membrane() and compartments() go by
            these numbers, not by the default chain's.
        medial: As lateral, for the medial dendrite.

    Raises:
        ValueError: If lateral or medial names a compartment that the
            cell does not have, or the soma (#648).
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
    jac: sparse.csc_array
    labels: tuple[str, ...]
    lateral: np.ndarray | None = None
    medial: np.ndarray | None = None

    def __eq__(self, other: object) -> bool:
        """Whether the two have the same contents, whatever their `key`."""
        if self is other:
            return True
        if not isinstance(other, Morphology):
            return NotImplemented
        return _contents(self) == _contents(other)

    def __hash__(self) -> int:
        """Hashes the contents, as __eq__ compares them."""
        return hash(_contents(self))


@dataclasses.dataclass(frozen=True, eq=False)
class Membrane(_Bundle):
    """Every density of one cell, per compartment, and its gates (membrane()).

    The densities are final: a run takes them as they are, and from `morph`
    only the geometry. The arrays are read-only copies of those given.
    eq=False keeps identity equality and hashing. Treat it as frozen, as a
    Morphology: build a new one with membrane() or dataclasses.replace.
    A list or another container that can change, put into a field that holds a
    tuple (`reversals`, or `ih_tau` of `fits`), is not supported: a change
    inside it goes unseen, and a cached result can be returned.

    Attributes:
        v0: The resting potential it was built for [mV].
        morph: The morphology these arrays are for: the very object
            membrane() was given, unchanged.
        cap: Capacitance per compartment [ms nS/um^2].
        g_na: Na density per compartment [nS/um^2].
        g_kht: KHT density per compartment [nS/um^2].
        g_klt: KLT density per compartment [nS/um^2].
        g_h: h density per compartment [nS/um^2].
        g_lk: Leak density per compartment [nS/um^2].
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
        settings: (name, value) of v0 and of each keyword of membrane()
            not at its default, for messages only.
        reversals: The (V_NA, V_K, V_H) [mV] of this module that a membrane
            with rebalance_rest or klt_to_leak was built with, since its
            leak and its rest are for these: a run refuses it after one of
            them changed (check_built_now). None in place of V_H for an
            ih_reversal that was given. () for any other membrane, whose
            leak reversal is v0, and which is not checked.
    """

    v0: float
    morph: Morphology
    cap: np.ndarray
    g_na: np.ndarray
    g_kht: np.ndarray
    g_klt: np.ndarray
    g_h: np.ndarray
    g_lk: np.ndarray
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
    settings: tuple[tuple[str, Any], ...] = ()
    # (V_NA, V_K, V_H) that a rebalanced membrane() took from this module,
    # () for one that is not (its leak is v0), None for the h
    # reversal that it was given: its leak and rest are for these. A field,
    # so that replace(), copy, deepcopy and pickle keep it (check_built_now).
    reversals: tuple[float | None, ...] = dataclasses.field(
        default=(), compare=False, repr=False
    )

    @property
    def blocks(self) -> int:
        """The state's blocks: V, the six gates, then u and b if they are on."""
        return _blocks(self.g_m, self.fits)


def _blocks(g_m: np.ndarray | None, fits: C.GateFits) -> int:
    """Returns Membrane.blocks for these two fields."""
    return 7 + (g_m is not None) + (fits.two_gate is not None)


def _plain_label(label: object) -> str:
    """Returns a label as a plain str: a subclass need not be hashable."""
    if type(label) is str:
        return label
    return str.__str__(label) if isinstance(label, str) else repr(label)


def _contents(bundle: "Morphology | Membrane") -> tuple[str, bytes]:
    """Returns the contents of a bundle, hashable, as part of a cache key.

    Every field but Morphology.key and Membrane.settings, which no run
    reads, a membrane's morphology included; not the fields a subclass adds.
    Worked out once for each bundle, and again if a field holds another
    object than it did (object.__setattr__, #503), or an array's shape,
    strides or dtype has changed (numpy still lets them be set). The fields
    are looked up in the instance's dict: none is asked for once more.

    Returns:
        The other values, the arrays' shapes and dtypes, as one repr, so that
        equal contents pickle alike; then all the arrays' bytes joined.
    """
    state = vars(bundle)  # asked for once, as in 1.x
    known = state.get("_known_contents")
    if known is not None and _is_as_known(state, known):
        return known[2]
    if state.get("_read") is not _checks.BUNDLE_READ or (
        type(bundle) is not Membrane and type(bundle) is not Morphology
    ):
        _freeze(bundle)  # again: a slotted subclass is unpickled its own way
    own = Morphology if isinstance(bundle, Morphology) else Membrane
    names = tuple(own.__dataclass_fields__)
    # before they are read: one that is changed meanwhile is read again
    fields = tuple(map(state.get, names))
    values, data, held, inside = [], [], [], []

    def add(value: object) -> None:
        if isinstance(value, np.ndarray):
            values.append((value.shape, value.dtype.str))
            data.append(value.tobytes())
            held.append(value)
        elif isinstance(value, tuple):
            values.append(len(value))
            for item in value:
                add(item)
        elif isinstance(value, Morphology):
            inner = _contents(value)
            values.append(inner[0])
            data.append(inner[1])
            held.extend(vars(value)["_known_contents"][0])
            inside.append((value, inner))
        elif sparse.issparse(value):
            add((value.shape, value.indptr, value.indices, value.data))
        elif isinstance(value, bool | np.bool_):
            values.append(bool(value))
        elif isinstance(value, numbers.Integral):
            values.append(int(value))
        elif isinstance(value, numbers.Real):
            values.append(float(value))
        else:
            values.append(value)

    for name in names:
        if name == "labels":  # as they are: a cell has many
            values.append(tuple(map(_plain_label, bundle.labels)))
        elif name not in ("key", "settings"):
            add(getattr(bundle, name))
    contents = repr(tuple(values)), b"".join(data)
    held = tuple(held)
    known = held, _layout(held), contents, names, fields, tuple(inside)
    object.__setattr__(bundle, "_known_contents", known)
    return contents


def _is_as_known(state: dict[str, Any], known: tuple[Any, ...]) -> bool:
    """Whether a bundle still has the contents that _contents kept of it.

    Args:
        state: The bundle's instance dict.
        known: What _contents kept there: the arrays, their _layout, the
            contents, the fields' names, the objects that they held, and
            each morphology among those with its contents then.
    """
    held, layout, _, names, fields, inside = known
    if not all(map(operator.is_, map(state.get, names), fields)):
        return False
    for morph, contents in inside:  # it may have been changed itself
        its = object.__getattribute__(morph, "__dict__")
        inner = its.get("_known_contents")
        if (
            inner is None
            or inner[2] is not contents
            or not _is_as_known(its, inner)
        ):
            return False
    return _layout(held) == layout


def _layout(arrays: tuple[np.ndarray, ...]) -> tuple[Any, ...]:
    """Returns what numpy lets change in a read-only array in place."""
    return tuple((a.shape, a.strides, a.dtype) for a in arrays)


# the fields that number compartments; the other arrays are floats
_INDICES = ("parent", "child", "lateral", "medial")


def _is_fixed(a: np.ndarray) -> bool:
    """Whether nobody can make a writable: its memory is a bytes object."""
    # an unpickled array may be writable all the same
    return type(a.base) is bytes and not a.flags.writeable


def _fixed(a: np.ndarray, dtype: Any = None) -> np.ndarray:
    """Returns a copy of a that is _is_fixed; or a, if it is already."""
    dtype = np.dtype(dtype or a.dtype)
    if type(a) is np.ndarray and a.dtype == dtype and _is_fixed(a):
        return a
    a = np.asarray(a, dtype)
    return np.ndarray(a.shape, a.dtype, a.tobytes())


def _fixed_pattern(jac: Any, keep: bool = True) -> sparse.csc_array:
    """Returns a sparsity pattern in one form, CSC, with _fixed arrays.

    That form is a csc_array without duplicates, its rows sorted in each
    column, its index arrays of _index_type. A pattern that is all of this
    already is returned as it is, unless `keep` is False (for msoaxon's
    copy, whose pattern is never an object of the caller's); any other
    is copied. One of scipy's older sparse matrices is taken too. It
    first becomes the sparse array of its own format: scipy 2.0 makes a
    deprecated matrix on the way from a matrix straight to another
    format.
    """
    names = ("data", "indices", "indptr")
    if (
        keep
        and isinstance(jac, sparse.csc_array)
        and all(_is_fixed(getattr(jac, name)) for name in names)
        and jac.indices.dtype == jac.indptr.dtype == _index_type(jac)
        and _in_order(jac)
    ):
        return jac
    if sparse.issparse(jac) and not isinstance(jac, sparse.sparray):
        jac = getattr(sparse, f"{jac.format}_array")(jac)
    jac = _narrow(sparse.csc_array(jac, copy=True))
    jac.sum_duplicates()  # and sorts
    for name in names:
        setattr(jac, name, _fixed(getattr(jac, name)))
    return jac


def _own_array(name: str, value: Any) -> np.ndarray:
    """Returns a _fixed copy of one of the arrays of Morphology or Membrane.

    A sequence is taken as numpy takes it (of a Morphology or a Membrane
    itself it was checked as plain before, _check_numbers).

    Raises:
        TypeError: If an index array does not hold integers, or another one
            does not hold float64: float32 or integer densities would
            be computed with in double, not in their own type (#322).
    """
    a = _array_of(name, value)
    return _fixed(a, np.int64) if name in _INDICES else _fixed(a)


def _array_of(name: str, value: Any) -> np.ndarray:
    """Returns one of those arrays as numpy takes it, its dtype checked.

    _own_array's check without its copy: for _examined, which checks
    the dtype of every array of a call before the labels of any object
    are read. Nothing of the caller's code runs: the value is a
    numpy.ndarray itself, or a list or a tuple that was checked as plain.

    Raises:
        TypeError: As _own_array.
    """
    a = value if isinstance(value, np.ndarray) else np.asarray(value)
    if name in _INDICES:
        if a.dtype.kind not in "iu":
            raise TypeError(f"{name} must hold integers, got {a.dtype}")
    elif a.dtype != np.float64:
        raise TypeError(
            f"{name} must hold float64 values, got {a.dtype}: msoaxon 1.x "
            "computed with these in their own type, 2.0 would in double. "
            f"Pass np.asarray({name}, dtype=float)"
        )
    return a


def _whole(value: Any) -> bool:
    """Whether one plain number is a whole one, judged in its own kind.

    An integer of any size is, without a conversion (10**321 is no
    float); a floating number is asked in its own precision
    (numpy.longdouble is not rounded to a double first). inf and nan are
    not.
    """
    kind = type(value)
    if kind is int or issubclass(kind, np.integer):
        return True
    if issubclass(kind, float):  # numpy.float64 too, and msoaxon's own
        return value.is_integer()
    if kind is np.ndarray and value.dtype.kind in "iu":
        return True
    return bool(np.isfinite(value) and np.trunc(value) == value)


def _one_number(name: str, value: Any, where: str, whole: bool) -> None:
    """Raises TypeError unless value is one plain number (#487).

    A Python int or float, a NumPy integer or floating scalar, a 0-d
    numpy.ndarray of a whole or real dtype, or msoaxon's own float
    (synaptic.DefaultTEnd); with `whole`, one whose value is whole (45.0
    is, _whole). It only looks: the value stays as it was given.

    Raises:
        TypeError: As _checks.only_plain, for what is no plain number;
            and for None, a list, a tuple and an array with a dimension,
            which that gate takes where numbers are expected.
    """
    kind = type(value)
    if kind is not float and kind is not int:
        _checks.only_plain(name, value, where, single=True, whole=whole)
        if not issubclass(kind, np.generic | float) and not (
            kind is np.ndarray and value.ndim == 0
        ):
            raise _checks.fault(
                _checks.NotPlainError,
                f"{name} must be one number, got {_checks.shown(value)}",
                name,
                where,
            )
    if whole and not _whole(value):
        raise _checks.fault(
            _checks.NotPlainError,
            f"{name} must be a whole number, got {_checks.shown(value)}",
            name,
            where,
        )


def _check_numbers(field: dataclasses.Field, value: Any, where: str) -> None:
    """Raises TypeError unless the numbers of one field are plain (#487).

    For a field of a Membrane or a Morphology itself; `where` is the
    class. It only looks, and by the class of what it finds: no method
    of a value is called, and a plain number of any kind stays as it was
    given (an int, a NumPy scalar), so what is computed with it is what
    1.x computed. Checked are:

    - a field that is one number (_checks.BUNDLE_NUMBERS): _one_number;
    - an array, and each array of y0_gates: numpy.ndarray itself, or a
      list or a tuple of plain numbers;
    - reversals and y0_gates themselves: a tuple or a list itself, or a
      numpy.ndarray itself of numbers; in the reversals, None or one
      number each;
    - a jac that is no scipy sparse array or matrix (by its class): a
      plain array of numbers or bools;
    - fits, if a constants.GateFits itself: every number in it. A fits of
      a class of the caller's is left as it is, as in 1.x;
    - a membrane's morph: an object that can be a morphology, by
      _checks.callers_own (its numbers: _nested).

    None is a value only where it is the field's default or a marker
    (lateral, medial, g_m, v_rest, y0_gates; two_gate, e_h and ih_axon
    of the fits; a reversal): a required array, the jac, a number of the
    fits and the morph are refused as None.

    labels, key, settings and chain are not checked here.

    Raises:
        TypeError: For what is not plain (_checks.only_plain): text, a
            Fraction, an object with __float__, a masked array, an array
            of a class derived from numpy.ndarray, a generator; a bool
            with a TypeError of its own.
    """
    name = field.name
    kind = type(value)
    if name in _checks.BUNDLE_NUMBERS:
        _one_number(name, value, where, name == "n")
    elif name == "reversals" or (name == "y0_gates" and value is not None):
        _check_holder(name, value, where)
    elif name == "fits":
        if kind is C.GateFits and value is not C.GATE_FITS:
            _check_fits(value, where)
    elif name == "morph":
        if not _checks.callers_own(value):
            raise _checks.fault(
                TypeError,
                f"morph must be a Morphology, got {_checks.shown(value)}. "
                "Pass multi.LUMPED or another Morphology",
                name,
                where,
            )
    elif value is None:
        if name == "jac" or (
            "ndarray" in str(field.type) and "None" not in str(field.type)
        ):
            what = "a sparsity pattern" if name == "jac" else "numbers"
            raise _checks.fault(
                _checks.NotPlainError,
                f"{name} must be {what}, got None: None is no default here",
                name,
                where,
            )
    elif name == "jac":
        _check_jac(value, where)
    elif kind is not np.ndarray and "ndarray" in str(field.type):
        _checks.only_plain(name, value, where)


def _check_jac(jac: Any, where: str) -> None:
    """_check_numbers, for a jac that is not None.

    A scipy csc_array itself holds three plain arrays (a masked array
    in it would lose its mask). Another scipy sparse array or matrix, by
    its class, is scipy's to convert, as in 1.x; anything else is a
    plain array of numbers or bools.
    """
    kind = type(jac)
    if kind is _checks.Unmade:
        raise _checks.fault(
            _checks.NotPlainError,
            "jac must be a pattern that scipy makes again of its three "
            f"arrays and its shape, and scipy refused: {jac.error}",
            "jac",
            where,
        )
    if kind is sparse.csc_array:
        if not _plain_shape(jac.__dict__.get("_shape")):
            raise _checks.fault(
                _checks.NotPlainError,
                "jac must hold a tuple of whole numbers as its shape, got "
                f"{_checks.shown(jac.__dict__.get('_shape'))}",
                "jac",
                where,
            )
        for part in ("data", "indices", "indptr"):
            held = jac.__dict__.get(part)
            if type(held) is not np.ndarray or held.dtype.hasobject:
                raise _checks.fault(
                    _checks.NotPlainError,
                    f"jac must hold a plain array as its {part}, got "
                    f"{_checks.shown(held)}",
                    "jac",
                    where,
                )
    elif not issubclass(kind, sparse.sparray | sparse.spmatrix):
        _checks.only_plain("jac", jac, where, bools=True)


def _check_fits(fits: C.GateFits, where: str) -> None:
    """_check_numbers, for a constants.GateFits itself that is not the default.

    Every part is plain numbers; None only where the default fits hold
    None (two_gate, e_h, ih_axon), and never inside a part.
    """
    for part, usual, name in zip(fits, C.GATE_FITS, fits._fields, strict=True):
        if part is None and usual is not None:
            raise _checks.fault(
                _checks.NotPlainError,
                f"fits must hold a number as its {name}, got None",
                "fits",
                where,
            )
        _checks.only_plain("fits", part, where)


def _check_holder(name: str, value: Any, where: str) -> None:
    """_check_numbers, for the reversals and for y0_gates that is not None.

    The holder is a tuple or a list itself, read as a for loop reads it,
    or a numpy.ndarray itself of numbers (a row for each gate, for
    y0_gates). Reversals in an array are one number each: an array of
    one dimension, or one with a row of one number for each (a column),
    which 1.x ran too. One without a dimension, and one whose rows hold
    more than one number, never ran.
    """
    kind = type(value)
    if kind is np.ndarray:
        _checks.only_plain(name, value, where)
        if name == "reversals" and (
            value.ndim == 0 or value.size != len(value)
        ):
            raise _checks.fault(
                _checks.NotPlainError,
                f"{name} must hold one number for each reversal, got an "
                f"array of shape {value.shape}",
                name,
                where,
            )
        return
    if kind is not tuple and kind is not list:
        raise _checks.fault(
            _checks.NotPlainError,
            f"{name} must be a tuple, a list or an array of numbers, got "
            f"{_checks.shown(value)}",
            name,
            where,
        )
    for item in value:
        if name == "y0_gates":
            if type(item) is not np.ndarray:
                _checks.only_plain(name, item, where)
        elif item is not None:  # None: a reversal that was given
            _one_number(name, item, where, False)


def _freeze(bundle: "Morphology | Membrane") -> None:
    """Gives a bundle's arrays, and those in a tuple, _fixed copies.

    A subclass may keep any array of its own: the type of those is kept.
    Of a Morphology or a Membrane itself the numbers are checked as plain
    first (#487): the fields that are one number, the reversals, the fits,
    every array and a dense jac. They are checked and converted as they
    are read here once (_own_leaf): what a list holds when the check is
    over is what becomes the array, whatever the caller's code does to
    the list in between (labels that are a generator). A field that is
    not converted stays the object that was given. An object of a class
    of the caller's is not checked: it is taken as in 1.x.

    Raises:
        TypeError: As _own_array, for an array of Morphology or Membrane;
            as _check_numbers, for a number of one of them itself.
    """
    own = Morphology if isinstance(bundle, Morphology) else Membrane
    if type(bundle) is not own:
        return _freeze_fields(bundle, own)
    held = bundle.__dict__
    stops: list[Any] = []
    values = {
        name: _own_field(name, held[name], False, stops, own.__name__)
        for name in own.__dataclass_fields__
        if name in held
    }
    # a morphology of its own is checked with it, its numbers, their
    # dtypes and its pattern, and then left: its labels are not read
    inner = _nested(values, stops)
    _checked(bundle, own, values, inner, False, stops)
    for name in _checks.BUNDLE_NUMBERS:
        # a number in a 0-d array: the copy that was checked, which the
        # caller's code cannot change (labels that are a generator)
        if name in values and values[name] is not held[name]:
            held[name] = values[name]
    return None


def _nested(values: dict[str, Any], stops: list[Any]) -> "Morphology | None":
    """Returns the fields of the morphology of a membrane that is made.

    Of a Morphology itself that is not msoaxon's checked copy already:
    in a new object (_snapshot), not yet checked; or None.
    """
    morph = values.get("morph")
    if (
        type(morph) is not Morphology
        or morph.__dict__.get("_read") is _checks.BUNDLE_READ
    ):
        return None
    return _snapshot(morph, Morphology, False, stops)


def _snapshot(bundle: Any, kind: type, arrays: bool, stops: list[Any]) -> Any:
    """Returns a new object of `kind` with bundle's fields in its own storage.

    Read once, each as it is at this moment, and nothing of the caller's
    code runs: no check and no conversion yet (_checked). `stops` as in
    _own_field.
    """
    own = object.__new__(kind)
    given, held = bundle.__dict__, own.__dict__
    for name in kind.__dataclass_fields__:
        # (one that is missing: the class's default, or 1.x's error)
        value = given[name] if name in given else getattr(bundle, name)
        held[name] = _own_field(name, value, arrays, stops, kind.__name__)
    return own


def _own_field(
    name: str, value: Any, arrays: bool, stops: list[Any], where: str
) -> Any:
    """Returns one field's value in msoaxon's own storage (_own_leaf).

    The one way in for every field, when an object is made (`arrays`
    False) and when one is read: a scipy csc_array itself as the jac goes
    through _own_pattern both times, and a list or a tuple that is
    nested deeper than the copy goes is noted in `stops`, as (name,
    where). _checked refuses the object for it, whatever the field: what
    the copy did not make again is never computed with.
    """
    if name == "jac" and type(value) is sparse.csc_array:
        return _own_pattern(value, arrays)
    before = len(stops)
    # (what a part of the fits holds is counted from the part)
    own = _own_leaf(value, arrays, -(name in _checks.BUNDLE_PARTS), stops)
    if len(stops) > before:
        stops[before:] = [(name, where)]
    return own


def _checked(
    bundle: Any,
    own: type,
    values: dict[str, Any],
    inner: Any,
    whole: bool,
    stops: list[Any],
    examined: bool = False,
) -> None:
    """Checks the numbers in `values`, then converts them into bundle.

    `values` are the fields of bundle in msoaxon's own storage, `inner`
    those of its morphology (_nested) or None. Every number of both is
    checked before anything is converted, and the labels, whose
    conversion can run code of the caller's, come last: by then no
    number is in the caller's reach. Of `inner` everything is converted
    if it is kept (`whole`: _read_once); if not, its arrays alone, for
    their dtypes. `stops` are the fields in which the copy met a list or
    a tuple deeper than it goes (_own_field): the object is refused for
    the first of them, after the fields' own checks and before anything
    is converted. That is the one rule of depth: a field's check may
    count otherwise or not at all (a list of plain numbers, `settings`,
    a `key`), and no value that was not made again gets by.

    With `examined` the first half is done already (_examine), for a
    function that checks several objects before it converts any.

    Raises:
        TypeError: As _freeze.
        ValueError: _checks.TooDeepError, for a value nested too deep.
    """
    try:
        if not examined:
            _examined(own, values, inner, stops)
        if inner is not None:
            _freeze_fields(inner, Morphology, inner.__dict__, whole, whole)
        _freeze_fields(bundle, own, values, True, whole)
    except TypeError as error:
        _checks.let_handlers_pass()
        # "rate of Membrane()": not of the function that was given it
        _checks.settle(error)
        raise


def _examined(
    own: type, values: dict[str, Any], inner: Any, stops: list[Any]
) -> None:
    """_checked's first half: numbers, depth and dtypes, nothing converted.

    No code of the caller's runs here: the values are in msoaxon's own
    storage (_snapshot), and the labels are not read. The dtype of
    every array comes last (_array_of), after the numbers and the depth
    of both objects, and so still before any labels: an array of
    another dtype is refused by its name whatever the labels do.

    Raises:
        TypeError: As _check_numbers and _own_array, not yet settled
            (_checked, _examine).
        ValueError: _checks.TooDeepError, for a value nested too deep.
    """
    bunches = [(values, own)]
    if inner is not None:  # the morphology's first, as it is converted
        bunches.insert(0, (inner.__dict__, Morphology))
    for fields, kind in bunches:
        for field in _fields_of(kind):
            if field.name in fields:
                _check_numbers(field, fields[field.name], kind.__name__)
    if stops:
        raise _checks.fault(
            _checks.TooDeepError,
            f"{stops[0][0]} must not contain itself, nor be nested "
            f"more than {_checks._DEEPEST} deep",
            *stops[0],
        )
    for fields, kind in bunches:
        for name in _arrays_of(kind):
            value = fields.get(name)
            if value is not None:
                for part in value if name == "y0_gates" else (value,):
                    _array_of(name, part)
    for fields, kind in bunches:
        if kind is Morphology:
            _check_dendrites(fields)


def _check_dendrites(fields: dict[str, Any]) -> None:
    """Raises ValueError for a dendrite that the cell does not have (#648).

    `lateral` and `medial` of a Morphology itself name compartments of
    the cell after the soma: 2 to n, in any order. `fields` are in
    msoaxon's own storage, their numbers checked as whole ones.
    """
    n = fields.get("n")
    for name in ("lateral", "medial"):
        value = fields.get(name)
        if value is None or n is None:
            continue
        numbers = np.ravel(value)
        wrong = numbers[(numbers < 2) | (numbers > n)]
        if wrong.size:
            after = f"2..{int(n)} (1-indexed)"
            if n < 2:
                after = "and this cell has none"
            raise _checks.fault(
                ValueError,
                f"{name} must hold compartments of the cell after the soma, "
                f"{after}, got {int(wrong[0])}",
                name,
                "Morphology",
            )


def _freeze_fields(
    bundle: Any,
    own: type,
    values: dict[str, Any] | None = None,
    whole: bool = True,
    reading: bool = False,
) -> None:
    """_freeze, for the fields: 1.x's, statement for statement.

    With `values` (of a Morphology or a Membrane itself, _checked) each
    field is taken from there and not from bundle, and the labels are
    converted last; without `whole`, the labels and the jac are left.
    With `reading` (_read_once) the pattern is never the object that
    was given.
    """
    fields = dataclasses.fields(bundle) if values is None else _fields_of(own)
    for field in fields:
        name = field.name
        if values is None:
            value = was = getattr(bundle, name)
        elif name in values and (whole or name not in ("labels", "jac")):
            value, was = values[name], bundle.__dict__.get(name)
        else:
            continue
        if reading and name == "jac" and value is not None:
            # (a csc_array itself was made again by _own_leaf)
            fixed = _fixed_pattern(value, type(value) is sparse.csc_array)
        else:
            fixed = _fixed_field(field, value, own)
        # (a field that is not converted stays the object that it is)
        if fixed is not value and fixed is not was:
            object.__setattr__(bundle, name, fixed)


def _fixed_field(field: dataclasses.Field, value: Any, own: type) -> Any:
    """Returns the value of one field as _freeze keeps it.

    The value itself, if the field is not converted.
    """
    name = field.name
    fixed = value
    if name not in own.__dataclass_fields__:  # a subclass's
        if isinstance(value, np.ndarray):
            fixed = _fixed(value)
    elif name == "labels":
        if isinstance(value, np.ndarray):
            value = value.tolist()
        fixed = tuple(map(_plain_label, value))
    elif value is None:
        pass
    elif name == "jac":
        fixed = _fixed_pattern(value)
    elif name == "y0_gates":
        fixed = tuple(_own_array(name, a) for a in value)
    elif "ndarray" in str(field.type):
        fixed = _own_array(name, value)
    return fixed


@functools.cache
def _fields_of(own: type) -> tuple[dataclasses.Field, ...]:
    """The fields of Morphology or of Membrane itself, the labels last."""
    return tuple(sorted(dataclasses.fields(own), key=_is_labels))


def _is_labels(field: dataclasses.Field) -> bool:
    return field.name == "labels"


@functools.cache
def _arrays_of(own: type) -> tuple[str, ...]:
    """The fields of Morphology or of Membrane itself that hold arrays.

    Those that _fixed_field converts with _own_array: y0_gates, a tuple
    of arrays, is among them.
    """
    return tuple(f.name for f in _fields_of(own) if "ndarray" in str(f.type))


def _membrane_1x(**fields: Any) -> "Membrane":
    """Returns a Membrane made as 1.x made it: its numbers are not checked.

    For membrane() with a morphology of a class of the caller's, whose
    arrays the densities come from: 1.x took them as np.asarray takes them
    (a masked array without its mask), and so does 2.0. What comes out
    holds plain arrays, as every Membrane does.
    """
    mem = object.__new__(Membrane)
    for field in dataclasses.fields(Membrane):
        value = fields.get(field.name, field.default)
        object.__setattr__(mem, field.name, value)
    _freeze_fields(mem, Membrane)
    return mem


def _own_leaf(value: Any, arrays: bool, deep: int, stops: list[Any]) -> Any:
    """Returns what a field holds as an object that the caller cannot reach.

    For msoaxon's own reading of a Membrane or a Morphology, before its
    check: nothing of the caller's code runs here, and every number is
    taken by value. A list, a tuple and one of msoaxon's own named
    tuples (every class of _checks.own, at any depth: a GateFits, its
    TwoGateH, the HTau in that) are made again of their own leaves; a
    tuple whose leaves are all kept is kept itself. An array is a new
    array on a bytes object of its values, in its own dtype, whatever
    memory it was on: with `arrays`, for msoaxon's copy (_read_once),
    every array; without, when an object is made, one without a
    dimension, whose value is checked (the others become _fixed copies
    in _own_array, as in 1.x). A number, text and None cannot be changed
    and are kept; so is an object of any other class, which the check
    refuses where numbers are expected, and an array of objects, which
    only `settings` can hold.

    `deep` is how many lists and tuples the value is in, counted as the
    check counts it (_checks.only_plain: from the field, and for the
    fits and y0_gates from each part of them, so _snapshot starts those
    at -1). A list or a tuple at _checks._DEEPEST is not made again:
    it is noted in `stops`, and the object is refused for it (_checked).
    """
    kind = type(value)
    own = value
    if kind is float or kind is str or kind is int or value is None:
        pass
    elif kind is np.ndarray:
        if (arrays or value.ndim == 0) and not value.dtype.hasobject:
            own = np.ndarray(value.shape, value.dtype, value.tobytes())
    elif kind is list or kind is tuple or _checks.own_tuple(kind):
        if deep >= _checks._DEEPEST:
            stops.append(None)
            return own
        parts = [_own_leaf(part, arrays, deep + 1, stops) for part in value]
        if kind is list:
            own = parts
        elif any(map(operator.is_not, parts, value)):
            own = kind(parts) if kind is tuple else kind(*parts)
    return own


def _plain_shape(shape: Any) -> bool:
    """Whether shape is a tuple itself of ints themselves (scipy's own)."""
    return type(shape) is tuple and all(type(n) is int for n in shape)


def _own_pattern(jac: sparse.csc_array, copies: bool) -> Any:
    """Returns a scipy csc_array itself as a new one of its arrays by value.

    For the jac of a Morphology (_own_field): with `copies`, of
    msoaxon's copy of it; without, when an object is made, the pattern
    is made again of the same arrays only to see that scipy takes it,
    and the one that was given is returned, which _fixed_pattern then
    converts as in 1.x. Its three
    arrays and its shape are read from the object as plain attributes
    and nothing of it is called (no copy.copy, which asks the object how
    to copy it; a shape that is no tuple itself of ints is not walked).
    One whose parts are not that is returned as it is, and _check_jac
    refuses it by the part. One that scipy does not make again of them
    (index arrays that do not fit each other, or the shape) becomes a
    _checks.Unmade with scipy's reason, which _check_jac refuses by
    name: never the object that was given.
    """
    held = jac.__dict__
    parts = [held.get(name) for name in ("data", "indices", "indptr")]
    if not _plain_shape(held.get("_shape")):
        return jac
    for part in parts:
        if type(part) is not np.ndarray or part.dtype.hasobject:
            return jac
    if copies:
        parts = [np.ndarray(a.shape, a.dtype, a.tobytes()) for a in parts]
    try:
        made = sparse.csc_array(tuple(parts), shape=held["_shape"])
    except (TypeError, ValueError, IndexError) as error:
        _checks.let_handlers_pass()
        return _checks.Unmade(error)
    return made if copies else jac


def _take(bundle: Any, seen: dict[int, list[Any]]) -> list[Any] | None:
    """Captures a Membrane or a Morphology itself for one call, unchecked.

    Every value of the object, and of a membrane's morphology, goes into
    storage of msoaxon's own (_snapshot) and nothing of the caller's code
    runs. A function that is given several objects takes them all first
    and only then checks and converts any (_read_once): the conversion
    of the labels can run code of the caller's, and by then every object
    of the call is out of its reach. An object that `seen` holds
    already is not read again, so a morphology that is given by itself
    and in a membrane is one reading.

    Returns:
        The entry of `seen`: the object, msoaxon's copy, whether the copy
        is checked (True; an exception if the check raised), where the
        copy stopped (_own_field), and whether its numbers are checked
        (_examine). None for anything that is not read: None, a class
        of the caller's, a copy of msoaxon's own.
    """
    kind = type(bundle)
    if (kind is not Membrane and kind is not Morphology) or (
        bundle.__dict__.get("_read") is _checks.BUNDLE_READ
    ):
        return None
    known = seen.get(id(bundle))
    if known is not None and known[0] is bundle:
        return known
    stops: list[Any] = []
    own = _snapshot(bundle, kind, True, stops)
    entry = seen[id(bundle)] = [bundle, own, False, stops, False]
    if kind is Membrane:
        _take(own.__dict__.get("morph"), seen)
    return entry


def _inner(entry: list[Any], seen: dict[int, list[Any]]) -> Any:
    """Returns the entry of a captured membrane's morphology, or None.

    None too if that morphology is checked and converted already: the
    membrane's copy then holds its copy.
    """
    held = entry[1].__dict__
    morph = held.get("morph")
    if type(entry[1]) is not Membrane or type(morph) is not Morphology:
        return None
    known = seen.get(id(morph))
    if known is None or known[0] is not morph:
        return None
    if known[2] is True:
        held["morph"] = known[1]
        return None
    return known


def _examine(seen: dict[int, list[Any]]) -> None:
    """Checks the numbers of every object captured so far, converting none.

    For a function that is given several objects (_take): the numbers
    of them all are checked before the labels of any are read, in the
    order in which they were taken, a membrane's morphology with its
    membrane. What is raised is kept in the entry, as in _finish.

    Raises:
        TypeError: As _freeze, for a field that is not plain.
        ValueError: _checks.TooDeepError.
    """
    for entry in list(seen.values()):
        if entry[2] is not False or entry[4]:
            continue
        inner = _inner(entry, seen)
        if inner is not None and inner[2] is not False:
            continue  # raised before: _finish raises it again
        try:
            _examined(
                type(entry[1]),
                entry[1].__dict__,
                None if inner is None or inner[4] else inner[1],
                entry[3] if inner is None else [*inner[3], *entry[3]],
            )
        except BaseException as error:
            _checks.let_handlers_pass()
            if isinstance(error, TypeError):
                _checks.settle(error)
            entry[2] = error
            raise
        entry[4] = True
        if inner is not None:
            inner[4] = True


def _finish(entry: list[Any], seen: dict[int, list[Any]]) -> None:
    """Checks and converts a captured object (_take), and marks the copy.

    A membrane's morphology with it, if it is not checked yet. What the
    check raised is kept in the entry and raised again by a later
    reading: a copy is never checked twice.
    """
    bundle, own, _, stops, examined = entry
    kind, held = type(own), own.__dict__
    morph = held.get("morph")
    inner = _inner(entry, seen)
    try:
        if inner is not None and inner[2] is not False:
            raise inner[2]
        _checked(
            own,
            kind,
            held,
            None if inner is None else inner[1],
            True,
            stops if inner is None else [*inner[3], *stops],
            examined and (inner is None or inner[4]),
        )
    except BaseException as error:
        _checks.let_handlers_pass()
        entry[2] = error
        raise
    if inner is not None:
        inner[1].__dict__["_read"] = _checks.BUNDLE_READ
        inner[1].__dict__["_of"] = morph
        inner[2] = True
        held["morph"] = inner[1]
    held["_read"] = _checks.BUNDLE_READ
    if kind is Morphology:
        held["_of"] = bundle
    entry[2] = True


def _read_once(bundle: Any, seen: dict[int, list[Any]] | None = None) -> Any:
    """Returns the Membrane or Morphology that a function computes with (#487).

    An object of Membrane or Morphology itself is read once, into a copy
    of msoaxon's own that the caller cannot reach: every value into the
    copy's own storage first (_take), those of a membrane's morphology
    too, before anything is checked or converted. The copy is then
    checked as a new object is (_finish, _checked) and the function
    reads it. So a field that was set after the object was made is
    refused by name before anything is done with it, and nothing that
    the caller's code does in the middle of a call, to its object or to
    what a field of it holds, is computed with. The copy takes the
    fields alone: its contents (_contents) are worked out of its own
    values, not taken from the caller's object, which may remember those
    of an earlier state. The copy is marked, and comes back as it is
    when a function hands it on to another; a Morphology's also holds
    the object that it was read from (`_of`: _membrane_for), and the
    caller's object gets no mark.

    `seen` are the objects of one call (_take), by the id of the object
    (each with the object, which keeps the id its own). It is a dict of
    the function that makes the call (_dispatch._run, models._resolve,
    _read_both), handed on as an argument and held nowhere else: a
    public function that the caller's code calls in the middle of
    another has its own, and reads every object as it is then.

    Anything else is returned as it is: None, and an object of a class of
    the caller's (derived from one of the two), which is used as in 1.x.

    Raises:
        TypeError: As _freeze, for a field that is not plain.
    """
    seen = {} if seen is None else seen
    entry = _take(bundle, seen)
    if entry is None:
        return bundle
    if entry[2] is False:
        _finish(entry, seen)
    elif entry[2] is not True:
        raise entry[2]
    return entry[1]


def _handed(bundle: Any, made: dict[int, Any]) -> Any:
    """Returns a Membrane or a Morphology itself as a new object to hand on.

    For what leaves msoaxon with a task (models._handed). An object of
    one of the two classes itself is made again with every value in
    storage of its own (_snapshot), a membrane's morphology too, and
    nothing of the caller's code runs: no copy.deepcopy and no pickle,
    which ask an object in a `key` how it is copied. The new object has
    no mark, so whoever is given it reads and checks it as a caller's
    own. `made` holds the new objects of one call by the id of the old,
    so that a morphology and the membrane that holds it stay one pair.
    Anything else comes back as it is: None, and an object of a class
    of the caller's, which is the caller's to begin with.
    """
    kind = type(bundle)
    if kind is not Membrane and kind is not Morphology:
        return bundle
    own = made.get(id(bundle))
    if own is None:
        own = made[id(bundle)] = _snapshot(bundle, kind, True, [])
        if kind is Membrane:
            own.__dict__["morph"] = _handed(own.__dict__["morph"], made)
    return own


def _read_both(first: Any, second: Any) -> tuple[Any, Any]:
    """_read_once of two objects that one function is given together.

    Both are captured before either is checked or converted (_take), so
    the labels of the one cannot change the other, and a morphology that
    is also the membrane's is read once. They are checked in this order.
    """
    seen: dict[int, list[Any]] = {}
    _take(first, seen)
    _take(second, seen)
    _examine(seen)  # the numbers of both, before any labels are read
    return _read_once(first, seen), _read_once(second, seen)


def _given(
    name: str, value: Any, seen: dict[int, list[Any]] | None = None
) -> Any:
    """Returns what was given as a `mem` or a `morph`, for the function.

    A Membrane or a Morphology itself as msoaxon's own checked copy
    (_read_once). None, and an object of a class of the caller's, as it
    is: the function then does what 1.x did (`morph or LUMPED`). Only None
    is the default.

    Raises:
        TypeError: For what is no object that could be one, by the list of
            built-in kinds of _checks.callers_own (a number, text, a list,
            a dict), and for an object of one of msoaxon's input classes:
            1.x took one that is false to Python ("", 0) as not given.
    """
    if value is None or _checks.callers_own(value):
        return _read_once(value, seen)
    kind = "Membrane" if name == "mem" else "Morphology"
    made = "multi.membrane(...)" if name == "mem" else "multi.LUMPED"
    raise _checks.fault(
        TypeError,
        f"{name} must be a {kind}, got {_checks.shown(value)}. Pass {made}, "
        "or None for the default",
        name,
        "",
    )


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
    labels=("soma", "AIS", "AIS") + ("internode", "node") * 21,
)


def _plain(value: Any) -> Any:
    """Returns a numpy number as a Python one, an iterator as a tuple.

    An iterator is read once, and a cell keeps its settings: one in a list
    or a tuple, at any depth, is a tuple too. Anything else is returned as
    it is.
    """
    if isinstance(value, Iterator | list | tuple) or _is_objects(value):
        return _no_iterators(value)
    if isinstance(value, np.floating):  # longdouble's item() is itself
        return float(value)
    if isinstance(value, np.generic) or (
        isinstance(value, np.ndarray) and value.ndim == 0
    ):
        return value.item()
    return value


def _is_objects(value: Any) -> bool:
    """Whether value is a numpy array of Python objects, not a 0-d one.

    A 0-d array is one value, which _plain and _owned take as such.
    """
    return (
        isinstance(value, np.ndarray)
        and value.dtype.hasobject
        and value.ndim > 0
    )


def _as_it_is(value: Any) -> bool:
    """Whether _plain returns a value as it is, by its class itself.

    Tested first: each two_cpt run has 40 settings.
    """
    kind = type(value)
    return (
        kind is float
        or kind is int
        or kind is str
        or kind is bool
        or value is None
    )


def _no_iterators(value: Any) -> Any:
    """Returns value with every iterator in it, at any depth, as a tuple.

    An array of objects is a tuple too, of its items (as lists: tolist()).

    A list or tuple keeps its type, and is value itself if nothing in it
    changes.
    """
    if _is_objects(value):  # numpy's container of anything: as a tuple
        value = iter(value.tolist())
    if isinstance(value, Iterator):
        return tuple(map(_no_iterators, value))
    if not isinstance(value, list | tuple):
        return value
    items = [_no_iterators(item) for item in value]
    if all(a is b for a, b in zip(items, value, strict=True)):
        return value
    if isinstance(value, list):
        return items
    if hasattr(value, "_make"):  # a NamedTuple
        return value._make(items)
    return type(value)(items)


def _warns(build: Callable[..., "Membrane"]) -> Callable[..., "Membrane"]:
    """Makes membrane() warn of an unstable rest, at the caller's line.

    Apart from membrane() itself, so that models can build a cell's
    membrane once and warn each time the cell is used (#317).
    """

    @functools.wraps(build)
    def wrapper(*args: Any, **kw: Any) -> "Membrane":
        mem = build(*args, **kw)
        if mem.y0_gates is None:  # not rebalanced: nothing to judge
            return mem
        message = _unstable_rest(mem)
        if message is not None:
            _common.warn_outside(message, UnstableRestWarning)
        return mem

    return wrapper


def _plain_numbers(build: Callable[..., Any]) -> Callable[..., Any]:
    """Makes a cell builder compute in double precision, whatever it is given.

    The keys hold Python numbers, but a float32 length used to give
    float32 arithmetic: arrays a little off those of the same length in
    double, under the same key, so the two shared a pre-stimulus cache
    entry (#282). Python numbers are passed on untouched.

    True or False for a number is refused first (_checks.plain_arguments, #431).
    """
    numbers = _checks.numeric_arguments(build)
    where, _, numeric = numbers[:3]
    also, whole, single = numbers.also, numbers.whole, numbers.single
    _checks.FORWARDED.update(numbers.takes)

    @functools.wraps(build)
    def wrapper(*args: Any, **kw: Any) -> Any:
        # one pass over the keywords for both: a model hands its own on
        # here, all of them, already checked
        for k, v in kw.items():
            kind = type(v)
            if kind is float or kind is int or v is None:
                continue
            if k in numeric and not _checks.is_a(v, *also.get(k, ())):
                _checks.only_plain(
                    k, v, where, whole=k in whole, single=k in single
                )
            if kind is not str and kind is not bool:
                kw[k] = _plain(v)
        if args:
            _checks.plain_arguments(numbers, args, _checks.NO_KEYWORDS)
            args = tuple(a if _as_it_is(a) else _plain(a) for a in args)
        try:
            return build(*args, **kw)
        except (TypeError, ValueError) as error:
            _checks.let_handlers_pass()
            # stored tests pin a builder's own text, so only tagged errors
            _checks.name_caller(error, numbers)
            raise

    wrapper.msoaxon_numbers = numbers  # type: ignore[attr-defined]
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

    The paper keeps the soma's KLT, gives h the same gradient, and then
    matches the input resistance and rest to the simpler model by adjusting
    the peak h and leak conductances; neither conserve_totals option takes
    that last step, and True raises the soma's KLT. For Na it keeps the
    total.

    Compartments (1-indexed, as for input_node): 46..45+n_seg lateral
    dendrite, proximal to distal; the next n_seg the medial dendrite.

    Args:
        length: Dendrite length [um].
        diameter: Dendrite diameter [um].
        n_seg: Compartments per dendrite.
        klt_lambda: Length constant of the KLT and h decay [um].
        conserve_totals: True (default, this package's choice) scales
            soma + dendrite KLT and h so their totals equal the lumped
            model's: the somatic EPSG-pair thresholds then stay within
            12% of the lumped model's (Lehnert et al found their
            variant's tuning "almost identical"). False starts the
            gradient at the soma's Table 2 density, as the paper does,
            which halves total KLT (thresholds up to 50% lower, somatic
            spike 21-30 mV); the paper then refits h and leak, which
            neither option does.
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
        + ("lateral dendrite",) * n_seg
        + ("medial dendrite",) * n_seg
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


def _node_count(n_nodes: Any) -> int:
    """Returns with_axon()'s n_nodes as an int.

    Raises:
        ValueError: If it is not a whole number from 1 to 999: a cell of
            2001 compartments at most.
    """
    whole = type(n_nodes) is int or (
        type(n_nodes) is float
        and math.isfinite(n_nodes)
        and n_nodes == math.floor(n_nodes)
    )
    if not whole or not 1 <= n_nodes <= 999:
        raise _checks.fault(
            ValueError,
            f"n_nodes must be a whole number from 1 to 999, got {n_nodes!r}",
            "n_nodes",
            "with_axon",
        )
    return int(n_nodes)


def _pairs(
    name: str, scale: np.ndarray | float | None, pairs: int = N_PAIRS
) -> np.ndarray:
    """Returns a per-pair multiplier: ones by default, else validated."""
    if scale is None:
        return np.ones(pairs)
    out = np.broadcast_to(np.asarray(scale, dtype=float), (pairs,)).copy()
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
    *,
    n_nodes: int = N_PAIRS,
) -> Morphology:
    """Builds the 45-compartment chain with the axon geometry as knobs.

    At the defaults the arrays are bit-identical to LUMPED's (a test
    pins it), so the golden traces hold. Compartments follow the axon
    from the soma out: 1 soma, 2-3 AIS, then 21 internode/node pairs.

    n_nodes makes the axon longer or shorter: that many internode/node
    pairs, each like the default chain's, so 3 + 2 * n_nodes
    compartments. The axon ends at its last node, a closed end: the
    spike speeds up over the last nodes before it. Read a conduction
    speed some nodes away from the end (docs/geometry.md, "Longer
    axons"). The far part of the real MSO axon is poorly measured:
    more nodes are more of the same axon, not a measured shape.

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
            one per pair (21, or n_nodes): distal shortening is a vector
            falling with the index.
        node_scale: As internode_scale, for node_length.
        hold_ld: True multiplies internode_length by diameter / 0.66,
            so the internode L/d stays at internode_length / 0.66
            (100 / 0.66 at the default length) whatever the diameter;
            False (default) leaves the length free.
        hillock_klt: False gives the hillock no KLT (g_KLT 0; its h and
            leak stay). Without a hillock (ais_start 0) it changes
            nothing. KLT conducts at rest, so take rest from
            membrane(..., rebalance_rest=True) to keep the hillock at v0.
        n_nodes: The number of internode/node pairs, 1 to 999 (default:
            21, msoAxon.m's). The first node is compartment 5 (6 with a
            hillock) whatever the number.

    Returns:
        A Morphology, always an unbranched chain.

    Raises:
        ValueError: If a length, diameter, scale or myelin_cap is not
            finite and > 0, or ais_start is not finite and >= 0, or
            n_nodes is not a whole number from 1 to 999.
    """
    pairs = _node_count(n_nodes)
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
    inter_scale = _pairs("internode_scale", internode_scale, pairs)
    nd_scale = _pairs("node_scale", node_scale, pairs)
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
                    [np.full(pairs, myelin_cap), np.full(pairs, _SOMA_CM)]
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
    if pairs != N_PAIRS:
        # each pair as the default chain's first: its pairs are all alike
        n = 3 + 2 * pairs
        g_na, g_kht, g_klt, g_h, g_lk = (
            np.concatenate([g[:3], np.tile(g[3:5], pairs)])
            for g in (g_na, g_kht, g_klt, g_h, g_lk)
        )
        parent, child = np.arange(n - 1), np.arange(1, n)
        labels = (*labels[:3], *labels[3:5] * pairs)
    if ais_start > 0:
        sa = np.insert(sa, 1, np.pi * _AIS_BASE_DIAM * ais_start)
        length = np.insert(length, 1, ais_start)
        cap = np.insert(cap, 1, _SOMA_CM * 1e6 * 1e-8)
        g_na = np.insert(g_na, 1, 0.0)
        g_kht = np.insert(g_kht, 1, 0.0)
        g_klt = np.insert(g_klt, 1, C.G_KLT[1] if hillock_klt else 0.0)
        g_h = np.insert(g_h, 1, C.G_H[1])
        g_lk = np.insert(g_lk, 1, C.G_LK[1])
        n += 1
        parent, child = np.arange(n - 1), np.arange(1, n)
        labels = ("soma", "hillock", *labels[1:])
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
        + (() if hillock_klt or ais_start <= 0 else ("no hillock KLT",))
        + (() if pairs == N_PAIRS else ("nodes", pairs)),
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
        if ais_start <= 0 and pairs == N_PAIRS
        else _tree_jac_sparsity(n, parent, child),
        labels=labels,
    )


# The roles of a cell's compartments (#609). Each compartment is the soma,
# axon or a dendrite. "readout" is where a cell can be read: its node,
# Multi(node=...), is one of these.
ROLES = ("soma", "readout", "axon", "dendrite")


def _dendrite_places(morph: "Morphology") -> tuple[int, np.ndarray]:
    """Returns a cell's number of compartments and where its dendrites are.

    The places are 0-based and sorted: those that `lateral` and `medial`
    name, each once. A number that is no compartment of the cell after
    the soma is not counted, as in _last_node.
    """
    n, lateral, medial = int(morph.n), morph.lateral, morph.medial
    held = [np.ravel(d) for d in (lateral, medial) if d is not None]
    if not held:
        return n, np.arange(0)
    places = np.unique(np.concatenate(held)) - 1
    return n, places[(places >= 1) & (places < n)]


def _places(morph: Any) -> tuple[Any, Any]:
    """Returns where a cell's axon and its dendrites are, to index arrays.

    Of a Morphology itself, by its own `lateral` and `medial`
    (_dendrite_places), not by the default chain's numbers (#648). Where
    the dendrites are numbered after the axon, as with_dendrites() builds
    them, and where there are none, both are slices: what is computed
    is then what the fixed numbers computed, to the bit. Else both are
    arrays of places. A morphology of a class of the caller's keeps the
    default chain's numbers, as in 1.x.
    """
    if type(morph) is not Morphology:
        return slice(1, N), slice(N, None)
    n, places = _dendrite_places(morph)
    first = n - places.size
    if np.array_equal(places, np.arange(first, n)):
        return slice(1, first), slice(first, n)
    return np.setdiff1d(np.arange(1, n), places), places


def _has_dendrites(morph: Any) -> bool:
    """Returns whether a cell has a dendrite, for membrane()'s scales.

    Of a Morphology itself, by `lateral` and `medial` together
    (_dendrite_places): a cell with medial dendrites only has some, and
    one with an empty `lateral` has none (#648). A morphology of a class
    of the caller's is asked as in 1.x: whether it has a `lateral`.
    """
    if type(morph) is not Morphology:
        return morph.lateral is not None
    return bool(_dendrite_places(morph)[1].size)


def _axon_stop(morph: Any) -> int:
    """Returns one past the axon's last place, 0-based: its first is 1.

    For the axon's own h curve (#246), which the equations take for one
    run of compartments.

    Raises:
        ValueError: If a dendrite is numbered before the axon's end.
    """
    axon, dendrites = _places(morph)
    if isinstance(axon, slice):
        return axon.stop
    raise _checks.fault(
        ValueError,
        "ih_axon_curve needs a cell whose axon is compartments 2 to k with "
        "every dendrite after them: this cell's dendrites are compartments "
        f"{', '.join(str(d + 1) for d in dendrites)} and its axon ends at "
        f"{axon[-1] + 1}. Number the dendrites last",
        "ih_axon_curve",
        "membrane",
    )


def _h_axon(fits: C.GateFits, morph: Any) -> slice:
    """Returns where fits.ih_axon applies, for _gates_at: the cell's axon.

    Without that curve nothing is asked of the cell.

    Raises:
        ValueError: As _axon_stop, if the curve is set.
    """
    return slice(1, N if fits.ih_axon is None else _axon_stop(morph))


def compartments(morph: Morphology | None, role: str) -> np.ndarray:
    """Returns the numbers of the compartments of a cell that have a role.

    The roles (ROLES) say what a compartment is, whatever its number:

    - "soma": compartment 1, where a run puts its input by default.
    - "dendrite": the compartments that `lateral` and `medial` name.
    - "axon": every other compartment. A hillock is part of it.
    - "readout": where the cell can be read, the range of Multi(node=...):
      the soma and the compartments up to the first dendrite.

    Each compartment is the soma, axon or a dendrite. The labels of a
    Morphology are finer names ("AIS", "node") and are not used here.

    Args:
        morph: The cell's morphology; None is LUMPED.
        role: One of ROLES.

    Returns:
        The 1-indexed numbers, in rising order, in a new array; an empty
        one if the cell has no such compartment.

    Raises:
        TypeError: If morph is not a Morphology itself. One of a class of
            your own is not read: a run takes the default chain's layout
            for it, as msoaxon 1.x did.
        ValueError: For a role that is not one of ROLES.
    """
    if role not in ROLES:
        raise _checks.fault(
            ValueError,
            f"role must be one of {', '.join(map(repr, ROLES))}, got {role!r}",
            "role",
            "compartments",
        )
    own = _read_once(_given("morph", morph) or LUMPED)
    if type(own) is not Morphology:
        raise _checks.fault(
            TypeError,
            "morph must be a Morphology itself, got "
            f"{_checks.shown(own)}: one of a class of your own has no "
            "roles",
            "morph",
            "compartments",
        )
    if role == "soma":
        return np.array([1])
    n, places = _dendrite_places(own)
    if role == "dendrite":
        return places + 1
    if role == "axon":
        return np.setdiff1d(np.arange(1, n), places) + 1
    # up to the first dendrite: _last_node's rule (#606)
    return np.arange(1, (places[0] if places.size else n) + 1)


def _tree_parents(parents: Any, n: int, where: str = "tree") -> np.ndarray:
    """Returns tree()'s parents 0-based, checked: they form one tree.

    Each part after the soma hangs on one part. So the parts form a tree
    exactly when every part leads to the soma: one that does not is in a
    loop, or hangs on one. `parents` are plain whole numbers (tree()'s
    wrapper). `where` is the function to name in a message.

    Raises:
        ValueError: For another count than n - 1, a number that is not
            whole, an orphan part (its parent is no part of the cell) and
            a loop.
    """
    given = _doubles("parents", parents, where)
    if given.shape != (n - 1,):
        raise _checks.fault(
            ValueError,
            "parents must have one number for each part after the soma, "
            f"{n - 1}, got shape {given.shape}",
            "parents",
            where,
        )
    whole = np.isfinite(given) & (given == np.trunc(given))
    for parent in given[~whole]:
        raise _checks.fault(
            ValueError,
            f"parents must be whole numbers, got {float(parent)!r}",
            "parents",
            where,
        )
    up = [0, 0, *(int(parent) for parent in given)]  # up[part]
    for part in range(2, n + 1):
        if not 1 <= up[part] <= n:
            raise _checks.fault(
                ValueError,
                f"parents must name parts of the cell, 1..{n}: part {part} "
                f"hangs on part {up[part]}, which the cell does not have "
                "(an orphan)",
                "parents",
                where,
            )
    leads = {1}  # the parts known to lead to the soma
    for start in range(2, n + 1):
        path, part = [], start
        while part not in leads and part not in path:
            path.append(part)
            part = up[part]
        if part not in leads:  # back at a part of this path
            loop = [*path[path.index(part) :], part]
            raise _checks.fault(
                ValueError,
                "parents must lead every part to the soma, part 1: parts "
                f"{' -> '.join(map(str, loop))} hang on each other (a loop)",
                "parents",
                where,
            )
        leads.update(path)
    return np.array(up[2:], dtype=np.int64) - 1


def _doubles(name: str, value: Any, where: str) -> np.ndarray:
    """Returns plain numbers as an array of doubles.

    Raises:
        TypeError: For None, which NumPy makes nan.
        ValueError: For a whole number too large for a double and for
            rows of different lengths, which NumPy refuses with errors
            of its own.
    """
    if value is None:
        raise _checks.fault(
            TypeError, f"{name} must be numbers, got None", name, where
        )
    try:
        return np.asarray(value, dtype=float)
    except (OverflowError, ValueError) as error:
        _checks.let_handlers_pass()
        text = (
            f"{name} must be numbers in one row, got rows of different lengths"
        )
        if isinstance(error, OverflowError):
            text = (
                f"{name} must be finite, got a whole number too large for "
                "a double"
            )
        raise _checks.fault(ValueError, text, name, where) from None


def _in_bounds(name: str, a: np.ndarray, zero: bool, where: str) -> None:
    """Raises ValueError unless every number is finite and above zero.

    The one check of tree() and of what is made for it, so that both
    refuse the same values: a cell with one of them does not run, or runs
    with voltages that mean nothing.

    Args:
        name: The argument, for the message.
        a: Its numbers.
        zero: Whether 0 is allowed: a part without that channel.
        where: The function, for the message.
    """
    for bad in a[~np.isfinite(a)]:
        raise _checks.fault(
            ValueError,
            f"{name} must be finite, got {float(bad)!r}",
            name,
            where,
        )
    for bad in a[a < 0 if zero else a <= 0]:
        raise _checks.fault(
            ValueError,
            f"{name} must be {'>= 0' if zero else '> 0'}, got {float(bad)!r}",
            name,
            where,
        )


def _per_part(name: str, value: Any, count: int) -> np.ndarray:
    """Returns one of tree()'s arrays in double, one number for each part.

    `value` is plain numbers (tree()'s wrapper). The area, the
    capacitance, the axial conductance and the leak are above 0: the
    equations divide by the first two, a part with no axial conductance
    is not joined to the cell, and a rest is held by the leak. A channel
    density may be 0.

    Raises:
        ValueError: For another count, a number that is not finite, and
            one that is below these bounds (_in_bounds).
    """
    a = _doubles(name, value, "tree")
    if a.shape != (count,):
        what = "edge" if name == "g_ax" else "part"
        raise _checks.fault(
            ValueError,
            f"{name} must have one number for each {what}, {count}, got "
            f"shape {a.shape}",
            name,
            "tree",
        )
    _in_bounds(name, a, name not in ("sa", "cap", "g_ax", "g_lk"), "tree")
    return a


@_checks.numbers_first
def tree(
    *,
    roles: Sequence[str],
    parents: Sequence[int],
    g_ax: np.ndarray | Sequence[float],
    sa: np.ndarray | Sequence[float],
    cap: np.ndarray | Sequence[float],
    g_na: np.ndarray | Sequence[float],
    g_kht: np.ndarray | Sequence[float],
    g_klt: np.ndarray | Sequence[float],
    g_h: np.ndarray | Sequence[float],
    g_lk: np.ndarray | Sequence[float],
    labels: Sequence[str] | None = None,
    key: str | tuple[Any, ...] = "tree",
) -> Morphology:
    """Builds a Morphology from parts that name their parents (#609).

    A part is one compartment. The parts are numbered from 1 in the order
    given, and that is the number of each compartment: part 1 is the
    soma. Every other part hangs on one part, its parent, and the parts
    must form a tree: a part without a parent in the cell (an orphan) and
    parts that hang on each other (a loop) are refused. A part may come
    before its parent.

    The values are those of a Morphology, in its units. Nothing is
    computed from a geometry here: give the area of each part and the
    conductance of each edge, or make them from lengths and diameters
    with cylinders().

    Args:
        roles: What each part is: "soma" (the first part, and only that
            one), "axon" or "dendrite". See compartments(). Where a cell
            is read is not a role of a part: it is the cell's node.
        parents: For each part after the soma, the number of the part it
            hangs on (1-indexed): n - 1 whole numbers for n parts.
        g_ax: The axial conductance between each of those parts and its
            parent [S], in the same order; above 0.
        sa: Membrane area of each part [um^2]; above 0.
        cap: Capacitance of each part [ms nS/um^2]; above 0.
        g_na: Na density of each part [nS/um^2]; 0 or more, as the
            densities of KHT, KLT and h: 0 is a part without the channel.
        g_kht: KHT density of each part [nS/um^2].
        g_klt: KLT density of each part [nS/um^2].
        g_h: h density of each part [nS/um^2].
        g_lk: Leak density of each part [nS/um^2]; above 0.
        labels: A name for each part; None: its role. membrane() and
            the initiation module go by the labels "AIS" and "node".
            membrane(rebalance_rest=True) holds the parts labelled
            "internode" and "node" at axon_rest: with other labels the
            whole cell rests at v0. A
            dendrite labelled "medial dendrite" is listed in `medial`,
            every other dendrite in `lateral`.
        key: A label that says how the cell was built. Nothing compares
            it.

    Returns:
        The Morphology. Built of the values of one that was built by
        hand, it equals that one to the last bit.

    Raises:
        TypeError: For values that are not plain numbers, and for
            roles or labels given as one text.
        ValueError: For roles that do not start with the one soma or
            hold another word, a parent that is no whole number, an
            orphan part, a loop, a count of values that is not that of
            the parts, a value that is not finite, an area, a
            capacitance, an axial or a leak conductance that is not
            above 0, and another density below 0. A Morphology made
            without tree() is not checked for these.
    """
    for name, words in (("roles", roles), ("labels", labels)):
        if isinstance(words, str | bytes):
            raise _checks.fault(
                TypeError,
                f"{name} must be a list of words, one for each part, got "
                f"the one text {words!r}",
                name,
                "tree",
            )
    roles = tuple(roles)
    n = len(roles)
    for i, role in enumerate(roles):
        if role not in ("soma", "axon", "dendrite"):
            hint = ""
            if role == "readout":
                hint = ": where a cell is read is its node, Multi(node=...)"
            raise _checks.fault(
                ValueError,
                f'roles[{i}] must be "soma", "axon" or "dendrite", got '
                f"{role!r}{hint}",
                "roles",
                "tree",
            )
    if roles[:1] != ("soma",) or "soma" in roles[1:]:
        raise _checks.fault(
            ValueError,
            'roles must start with the one "soma": part 1 is the soma, and '
            f"no other part is, got {list(roles[:3])!r}",
            "roles",
            "tree",
        )
    parent, child = _tree_parents(parents, n), np.arange(1, n)
    densities = {
        name: _per_part(name, value, n)
        for name, value in (
            ("sa", sa),
            ("cap", cap),
            ("g_na", g_na),
            ("g_kht", g_kht),
            ("g_klt", g_klt),
            ("g_h", g_h),
            ("g_lk", g_lk),
        )
    }
    g_ax = _per_part("g_ax", g_ax, n - 1)
    labels = roles if labels is None else tuple(labels)
    if len(labels) != n:
        raise _checks.fault(
            ValueError,
            f"labels must have one name for each part, {n}, got {len(labels)}",
            "labels",
            "tree",
        )
    numbers = np.arange(1, n + 1)
    dendrite = np.array([role == "dendrite" for role in roles])
    medial = dendrite & np.array(
        [label == "medial dendrite" for label in labels]
    )
    sides = (numbers[dendrite & ~medial], numbers[medial])
    lateral, medial = (side if side.size else None for side in sides)
    return Morphology(
        key=key,
        n=n,
        **densities,
        parent=parent,
        child=child,
        g_ax=g_ax,
        chain=bool(np.array_equal(parent, child - 1)),
        jac=_tree_jac_sparsity(n, parent, child),
        labels=labels,
        lateral=lateral,
        medial=medial,
    )


# Outside these, cylinders() warns: no part of a neuron is so small or so
# large, so the value is probably in another unit (um as cm, mS/cm^2 as
# S/cm^2). Real neurons are inside: a squid giant axon (diam 500 to
# 1000 um), the neck of a dendritic spine (0.04 um), a node of Ranvier
# (gbar_na 3 S/cm^2, McIntyre et al 2002), a thick myelin sheath (cm
# 0.0005 uF/cm^2), a node split into parts of 0.05 um. So the ranges are
# wide, and many mistakes pass: see the docstring of cylinders().
_PLAUSIBLE = {
    "L": (0.02, 5000.0, "um"),
    "diam": (0.02, 1000.0, "um"),
    "Ra": (10.0, 1000.0, "Ohm cm"),
    "cm": (1e-4, 10.0, "uF/cm^2"),
    "gbar": (0.0, 10.0, "S/cm^2"),
}


# How the one that cylinders() works for words its warnings: None for a
# caller of cylinders(), or a function of the text (_cell: a Cell's user
# gave g_pas to a Cell, not gbar_lk to cylinders()). Of this context only.
_words: contextvars.ContextVar[Callable[[str], str] | None] = (
    contextvars.ContextVar("_words", default=None)
)


def _per_cylinder(name: str, value: Any, n: int, zero: bool) -> np.ndarray:
    """Returns one of cylinders()' values as a double for each part.

    One number stands for every part, but for L and diam, which say how
    many parts there are. `value` is plain numbers (cylinders()' wrapper).
    A value far from any neuron's gets a warning (_PLAUSIBLE).

    Raises:
        ValueError: For another count, and for a number that tree()
            refuses too (_in_bounds): one that is not finite, one below
            0, and 0 unless `zero` allows it.
    """
    a = _doubles(name, value, "cylinders")
    one = a.ndim == 0 and name not in ("L", "diam")
    if a.shape != (n,) and not one:
        also = "" if name in ("L", "diam") else ", or be one number for all"
        raise _checks.fault(
            ValueError,
            f"{name} must have one number for each part, {n}{also}, got "
            f"shape {a.shape}",
            name,
            "cylinders",
        )
    a = np.full(n, float(a)) if one else a
    _in_bounds(name, a, zero, "cylinders")
    low, high, unit = _PLAUSIBLE[name.partition("_")[0]]
    for i in np.flatnonzero((a < low) | (a > high))[:1]:
        text = (
            f"{name} of part {i + 1} is {float(a[i])!r} {unit}, outside "
            f"{low:g} to {high:g} {unit}, where the parts of neurons are: "
            f"is it in {unit}? ({name} of cylinders())"
        )
        words = _words.get()
        _common.warn_outside(words(text) if words else text, UserWarning)
    return a


@_checks.numbers_first
def cylinders(
    *,
    parents: Sequence[int],
    L: np.ndarray | Sequence[float],
    diam: np.ndarray | Sequence[float],
    Ra: float | np.ndarray | Sequence[float],
    cm: float | np.ndarray | Sequence[float],
    gbar_na: float | np.ndarray | Sequence[float] = 0.0,
    gbar_kht: float | np.ndarray | Sequence[float] = 0.0,
    gbar_klt: float | np.ndarray | Sequence[float] = 0.0,
    gbar_h: float | np.ndarray | Sequence[float] = 0.0,
    gbar_lk: float | np.ndarray | Sequence[float],
    side: Sequence[int] = (),
) -> dict[str, np.ndarray]:
    """Turns the geometry of a tree of cylinders into what tree() takes.

    Each part is a cylinder and one compartment. A long part is not split
    (there is no nseg): give it as several parts. As a rule of thumb, keep
    each part shorter than a tenth of its length constant at 100 Hz,
    1e5 * sqrt(diam / (4 * pi * 100 * Ra * cm)) um (NEURON's d_lambda
    rule).

    The names and units are NEURON's. What is computed, for a part of
    length L and diameter diam:

    - Area [um^2]: pi * diam * L, the side of the cylinder without its
      ends, as in NEURON. The soma is a cylinder too: a sphere has the
      area of a cylinder with L = diam.
    - Axial conductance of a part to its parent [S], from centre to
      centre, half of each part in series, as NEURON connects the end of
      a section to the end of its parent: 1 / (r(part) + r(parent)),
      with r = Ra * (L / 2) / (pi * diam^2 / 4) [Ohm], the lengths in cm
      (1 um = 1e-4 cm). Each half has the Ra of its own part. A part
      named in `side` is a side branch: it leaves the middle of its
      parent, so only its own half is in series, 1 / r(part), as NEURON
      connects a section to the middle of a segment.
    - Capacitance [ms nS/um^2]: cm * 0.01 (1 uF/cm^2 = 0.01 ms nS/um^2).
    - Channel densities [nS/um^2]: gbar * 10 (1 S/cm^2 = 10 nS/um^2).

    Use the result as tree(roles=..., **cylinders(...)).

    Args:
        parents: For each part after the first, the number of the part it
            hangs on (1-indexed), as for tree().
        L: Length of each part [um].
        diam: Diameter of each part [um].
        Ra: Axial resistivity [Ohm cm]: one number, or one for each part.
        cm: Specific capacitance [uF/cm^2]: one number, or one for each
            part.
        gbar_na: Na density [S/cm^2]: one number, or one for each part;
            0 is none. So for the densities of KHT, KLT and h.
        gbar_kht: KHT density [S/cm^2].
        gbar_klt: KLT density [S/cm^2].
        gbar_h: h density [S/cm^2].
        gbar_lk: Leak density [S/cm^2]: one number, or one for each part;
            above 0, since the rest of a cell is held by its leak.
        side: The numbers of the parts (1-indexed, as in parents) that
            are side branches: each leaves the middle of its parent and
            not its far end. Name a part so when the parent goes on past
            it, as an axon on the middle of a dendrite. Then a cable cut
            into shorter parts nears the true cable with the square of
            their length, and not only with the length. None by default.

    Returns:
        The keywords of tree() but for roles, labels and key: "parents",
        "g_ax", "sa", "cap", "g_na", "g_kht", "g_klt", "g_h" and "g_lk",
        each a new array in the units of a Morphology.

    Raises:
        TypeError: For values that are not plain numbers.
        ValueError: For parents that do not form a tree (as tree()), a
            side that names no part after the soma or one twice, a
            count of values that is not that of the parts, a value that
            is not finite, L, diam, Ra, cm or gbar_lk that is not
            > 0, and another density below 0: what tree() refuses, in
            the same words. Also for a value so large or so small that
            what is made of it is not finite or is 0: the message then
            names what tree() takes (sa, g_ax, cap, g_na).

    Warns:
        UserWarning: For a value far from any neuron's, which is
            probably in another unit: L outside 0.02 to 5000 um, diam
            outside 0.02 to 1000 um, Ra outside 10 to 1000 Ohm cm, cm
            outside 0.0001 to 10 uF/cm^2, a density above 10 S/cm^2.
            The ranges hold real neurons, so they are wide, and these
            mistakes get no warning: values in msoaxon's own units
            (nS/um^2 is 10 times too large as S/cm^2, ms nS/um^2 100
            times too small as uF/cm^2), a length in mm, and a small
            density in mS/cm^2 (a leak of 0.2 mS/cm^2 given as 0.2).
    """
    lengths = _doubles("L", L, "cylinders")
    if lengths.ndim != 1 or not lengths.size:
        least = ", 1 at least" if lengths.ndim == 1 else ""
        raise _checks.fault(
            ValueError,
            f"L must have one number for each part{least}, got shape "
            f"{lengths.shape}",
            "L",
            "cylinders",
        )
    n = lengths.size
    up = _tree_parents(parents, n, "cylinders")
    aside = _doubles("side", side, "cylinders")
    known = aside.ndim == 1 and np.isin(aside, np.arange(2, n + 1)).all()
    if not known or len(set(aside.tolist())) < aside.size:
        raise _checks.fault(
            ValueError,
            f"side must name parts after the soma, 2..{n}, each once, got "
            f"{aside.tolist()}",
            "side",
            "cylinders",
        )
    L, diam, Ra, cm = (
        _per_cylinder(name, value, n, zero=False)
        for name, value in (("L", L), ("diam", diam), ("Ra", Ra), ("cm", cm))
    )
    with np.errstate(all="ignore"):  # inf and 0 are refused below
        # half of each cylinder along its axis [Ohm], lengths in cm
        half = Ra * (L * 1e-4 / 2) / (np.pi * (diam * 1e-4) ** 2 / 4)
        above = half[up]  # of the parent: none for a side branch
        above[aside.astype(int) - 2] = 0.0
        found = {
            "g_ax": 1 / (half[1:] + above),
            "sa": np.pi * diam * L,
            "cap": cm * 0.01,
        }
    for name, gbar in (
        ("na", gbar_na),
        ("kht", gbar_kht),
        ("klt", gbar_klt),
        ("h", gbar_h),
        ("lk", gbar_lk),
    ):
        density = _per_cylinder(f"gbar_{name}", gbar, n, zero=name != "lk")
        with np.errstate(over="ignore"):
            found[f"g_{name}"] = 10.0 * density
    # a finite value can make one that is not: what tree() would refuse
    # is refused here, by the name that tree() has for it
    for name, made in found.items():
        above = name in ("sa", "cap", "g_ax", "g_lk")
        _in_bounds(name, made, not above, "cylinders")
    return {"parents": up + 1, **found}


def _klt_to_leak(
    kind: str,
    d: _Densities,
    vlk: np.ndarray,
    v0: float,
    v_rest: np.ndarray | None = None,
) -> tuple[_Densities, np.ndarray]:
    """Moves KLT into the leak (membrane's klt_to_leak).

    Args:
        kind: "chord" or "slope".
        d: The densities, scale factors applied.
        vlk: The leak reversal before the substitution [mV].
        v0: The resting potential [mV].
        v_rest: Each compartment's own rest (Membrane.v_rest), where the
            substitution is made instead of v0; None: v0 everywhere.

    Returns:
        (the densities with no KLT and the larger leak, the new leak
        reversal).

    Raises:
        ValueError: For "slope", if the slope conductance of KLT at v0
            (at v_rest, if given) is not positive (well below E_K).
    """
    g_klt = d.g_klt
    V = np.full(len(g_klt), v0) if v_rest is None else v_rest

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
    g_lk = d.g_lk + g_eff
    # one linear leak standing for the old leak plus g_eff * (V - e)
    vlk = (d.g_lk * vlk + g_eff * e) / g_lk
    return d._replace(g_klt=np.zeros_like(g_klt), g_lk=g_lk), vlk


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
    if knobs["dendrite_kht_scale"] != 0.0 and not _has_dendrites(morph):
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


def _densities(
    morph: Morphology,
    conductance: float,
    klt_scales: tuple[float, float, float],
    ih_density_scale: float,
    dendrite_kht_scale: float,
    soma_kht_density: float | None,
    m_density: tuple[float, float, float],
    ais_scales: tuple[float, float],
) -> _Densities:
    """Returns membrane()'s densities, before any klt_to_leak.

    Args:
        morph: The morphology, whose densities they start from.
        conductance: Multiplies every voltage-gated density (the Q10
            factor of membrane()'s temperature); the leak keeps its own.
        klt_scales: Multiply gKLT at the soma, the AIS and the dendrites.
        ih_density_scale: Multiplies gh everywhere.
        dendrite_kht_scale: The dendrites' gKHT as a multiple of 0.1
            nS/um^2, the default soma's; 0: morph's.
        soma_kht_density: The soma's gKHT [nS/um^2]; None: morph's.
        m_density: The soma's, the AIS's and the nodes' M density
            [nS/um^2]; g_m is None if every one is 0.
        ais_scales: Multiply the AIS's capacitance and leak.

    Raises:
        ValueError: For an M density that is negative or not finite, or an
            AIS scale that is not finite and > 0.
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
    labels = np.asarray(morph.labels)
    ais = labels == "AIS"
    # the order of the multiplications is part of the published numbers
    g_klt = morph.g_klt * conductance
    g_klt[0] *= klt_scales[0]
    g_klt[ais] *= klt_scales[1]
    _, dendrites = _places(morph)  # the cell's own, not 46 and up (#648)
    g_klt[dendrites] *= klt_scales[2]
    g_kht = morph.g_kht.copy()
    if dendrite_kht_scale != 0.0:  # else any that morph has
        g_kht[dendrites] = dendrite_kht_scale * C.G_KHT[0]
    if soma_kht_density is not None:
        g_kht[0] = soma_kht_density
    g_m = None
    if any(m_density):
        g_m = np.zeros(morph.n)
        g_m[0] = m_density[0]
        g_m[ais] = m_density[1]
        g_m[labels == "node"] = m_density[2]
        g_m = g_m * conductance
    cap, leak = map(float, ais_scales)
    return _Densities(
        cap=np.where(ais, morph.cap * cap, morph.cap),
        g_na=morph.g_na * conductance,
        g_kht=g_kht * conductance,
        g_klt=g_klt,
        g_h=morph.g_h * ih_density_scale * conductance,
        g_lk=np.where(ais, morph.g_lk * leak, morph.g_lk),
        g_m=g_m,
    )


@functools.cache
def _defaults() -> dict[str, Any]:
    """Returns membrane()'s keywords and their defaults."""
    parameters = dict(inspect.signature(membrane).parameters)
    del parameters["v0"], parameters["morph"]
    return {name: p.default for name, p in parameters.items()}


def _is_default(value: Any, default: Any) -> bool:
    """Whether a keyword's value is its default; an array never is."""
    if value is default:
        return True
    return not isinstance(value, np.ndarray) and bool(value == default)


def _owned(value: Any) -> Any:
    """Returns a setting as a value of its own, at any depth.

    A list as a tuple, an array as a read-only copy of its own, so that a
    change to what was given changes neither.
    """
    if _is_objects(value):
        return tuple(map(_owned, value.tolist()))
    if isinstance(value, np.ndarray):
        return np.ndarray(value.shape, value.dtype, value.tobytes())
    if type(value) is list or type(value) is tuple:
        return tuple(map(_owned, value))
    if isinstance(value, tuple) and hasattr(value, "_make"):  # NamedTuple
        return value._make(map(_owned, value))
    return value


def _settings(given: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    """Returns Membrane.settings for membrane()'s arguments."""
    return (
        ("v0", float(given["v0"])),
        *(
            (name, _owned(given[name]))
            for name, default in _defaults().items()
            if not _is_default(given[name], default)
        ),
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
    """Builds the densities, gates and rest of one cell of the multi model.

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
            (rest_jacobian: active-full, every gate evolving), and an
            UnstableRestWarning is issued when its leading eigenvalue has
            a positive real part: a small disturbance can then grow, and
            the nodes of Ranvier fire on their own once they rest above
            about -60.5 mV (#128), which is why the axon is not moved to
            v0 by default. A run of a Multi with another model_type judges
            the rest again with its own channels, the other gates held at
            rest. The check is linear only: a rest that is linearly
            stable but fires after a large enough kick is not caught, and
            a run started exactly on an unstable rest can stay there.
        morph: The morphology these arrays are for (default: msoAxon.m's
            chain).
        dendrite_klt_scale: Multiplies gKLT in the dendrite compartments
            (a cell with dendrites only: with_dendrites(), or one built
            by hand). Mathews et al 2010 found dendritic Kv1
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
            which keeps the steady input resistance. With a rebalanced
            rest that is not uniform, each compartment's KLT is replaced
            at its own rest.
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
        dendrite_kht_scale: gKHT in the dendrite compartments (a cell
            with dendrites only), the same along them, as a multiple of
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
            already uses; Rothman & Manis 2003's). One Q10 for every
            channel is an assumption: the one MSO measurement is Mathews
            et al 2010's 3.3, for KLT activation alone.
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
            compartments (1.5 in that scenario); with rebalance_rest the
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
            rest's leak balances the h current it gives. -35 is always
            the module's V_H, also where a script has changed that.
            KHURANA_2012_H sets -38 and KHURANA_2011_H -37.
        ih_axon_curve: The h activation midpoint and slope factor [mV] of
            the cell's axon, in place of ih_vhalf and ih_slope (#246;
            default None: the same curve). In the default cell only the
            AIS (2 and 3) has h. The soma and the dendrites keep ih_vhalf and
            ih_slope, and the time constant is the same everywhere.
            KO_2016_H sets it. The axon must be one run of numbers: a
            cell with a dendrite numbered before the end of its axon is
            refused.

    Returns:
        A Membrane: every density per compartment, final, with the leak
        reversals, the gates and the starting state (y0_gates is None
        unless rebalance_rest, v_rest unless the rebalanced rest is not
        uniform). Its morph is the morphology given, unchanged, so another
        membrane built from mem.morph starts from the original densities.

    Raises:
        ValueError: If rebalance_rest is not True or False, dendrite_klt_scale
            or dendrite_kht_scale is set
            for a morphology without dendrites, ih_axon_curve is set
            for a cell with a dendrite numbered before the end of its
            axon, klt_to_leak is not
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
            or ih_reversal is not between E_K and E_Na.
        RuntimeError: If the steady state of a rebalanced rest cannot
            be found.

    Warns:
        UnstableRestWarning: If a rebalanced rest is unstable.
    """
    given = dict(locals())  # first, so that it is the arguments alone
    # the text "False" is true to Python, and would rebalance (#446)
    _checks.check_flags(rebalance_rest=rebalance_rest)
    # the caller's own object goes into the Membrane, as documented; what
    # is computed with is the one reading of it
    own = _given("morph", morph)
    # None, or an object of a class of the caller's: as in 1.x
    given_morph = (morph or LUMPED) if own is morph else morph
    morph = _read_once(given_morph) if own is morph else own
    if klt_to_leak not in (None, "chord", "slope"):
        raise ValueError(
            f'klt_to_leak must be None, "chord" or "slope", got {klt_to_leak!r}'
        )
    axon_rest = _axon_rest(axon_rest, rebalance_rest)
    if dendrite_klt_scale != 1.0 and not _has_dendrites(morph):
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
        _checks.let_handlers_pass()
        conductance = math.inf
    if not (math.isfinite(conductance) and conductance > 0):
        raise ValueError(
            f"temperature {temperature} with q10_conductance "
            f"{q10_conductance} gives a factor {conductance} that is not "
            "finite and positive"
        )
    d = _densities(
        morph,
        conductance,
        (soma_klt_scale, ais_klt_scale, dendrite_klt_scale),
        ih_density_scale,
        dendrite_kht_scale,
        soma_kht_density,
        (soma_m_density, ais_m_density, node_m_density),
        (ais_cap_scale, ais_leak_scale),
    )
    na_act = (-float(na_act_vhalf), -float(na_act_slope))
    try:
        rate = float(q10) ** ((float(temperature) - 35.0) / 10)
    except OverflowError:
        _checks.let_handlers_pass()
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
            e_h=C.h_reversal(ih_reversal, V_K, V_NA),
            ih_axon=C.h_axon_curve(ih_axon_curve),
        ),
    )
    axon = _h_axon(fits, morph)  # refused here, before any run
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
        with_m = d.g_m is not None
        gates = _gates_at(V, na_vhalf, na_act, ih_vh, with_m, fits, axon)
        vlk = V + _ionic(V, gates, d, fits) / d.g_lk
        if axon_rest != v0:
            V, vlk = _solve_rest(
                *(V, vlk, morph, d, na_vhalf, na_act, ih_vh, rate, ih_rate),
                fits,
            )
            gates, v_rest = (
                _gates_at(V, na_vhalf, na_act, ih_vh, with_m, fits, axon),
                V,
            )
        y0_gates = gates
    if klt_to_leak:
        d, vlk = _klt_to_leak(klt_to_leak, d, vlk, float(v0), v_rest)
    # for a morphology of a class of the caller's: unchecked, as in 1.x
    made = Membrane if type(given_morph) is Morphology else _membrane_1x
    out = made(
        v0=float(v0),
        morph=morph,  # the checked one: not checked again
        **d._asdict(),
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
        settings=_settings(given),
        # the h reversal that was given does not follow V_H
        reversals=(
            (V_NA, V_K, V_H if fits.e_h is None else None)
            if rebalance_rest or klt_to_leak
            else ()
        ),
    )
    object.__setattr__(out, "morph", given_morph)
    return out


def check_built_now(mem: Membrane) -> None:
    """Raises ValueError if V_NA, V_K or V_H changed since mem was built.

    A membrane holds its leak reversals and its rest, which are for the
    reversal potentials of that day: under others it is not at rest, and a
    run would drift (the review of #410). Build it again. One made by hand
    has no record and is not checked; a copy of one from membrane() keeps it.
    Only those that membrane() took from this module count: an h reversal it
    was given does not follow V_H.
    """
    now = (V_NA, V_K, V_H)
    built = _read_once(mem).reversals
    if any(b is not None and b != n for b, n in zip(built, now, strict=False)):
        raise ValueError(
            f"this membrane was built with V_NA, V_K, V_H = {built}, "
            f"and they are {now} now: its rest is not the model's rest. "
            "Build it again with multi.membrane(...), or give membrane= "
            "settings to the cell, which builds it for the constants of the "
            "run"
        )


# membrane() without its warnings
_silent_membrane = membrane.__wrapped__


def _gates_at(
    V: np.ndarray,
    na_vhalf: np.ndarray,
    na_act: tuple[float, float] = (46.0, -11.0),
    ih_vhalf: float = 80.4,
    with_m: bool = False,
    fits: C.GateFits = C.GATE_FITS,
    axon: slice = slice(1, N),
) -> tuple[np.ndarray, ...]:
    """Returns the steady-state gates (m, h, p, w, z, a) at V.

    na_act is (C.minf's vhalf, k) and ih_vhalf C.ainf's vhalf; with_m
    appends the M gate u; fits is Membrane.fits, whose two_gate appends
    the slow h gate b, at a's steady state. `axon` is where the axon is,
    for fits.ih_axon (_ainf).
    """
    gates = (
        C.minf(V, *na_act),
        C.hinf(V, na_vhalf),
        C.pinf(V, fits.kht_vhalf, fits.kht_k),
        C.winf(V),
        C.zinf(V),
        _ainf(V, ih_vhalf, fits, axon),
    )
    gates = (*gates, C.uinf(V)) if with_m else gates
    return gates if fits.two_gate is None else (*gates, gates[5])


def _ainf(
    V: np.ndarray,
    ih_vhalf: float,
    fits: C.GateFits,
    axon: slice = slice(1, N),
) -> np.ndarray:
    """Returns the h activation at V: C.ainf, with fits.ih_axon if set.

    That is the curve of the axon (#246), the compartments `axon`: those
    of the cell's own axon (_axon_stop, #648), by default the default
    chain's 2 to N. The soma and any dendrites keep ih_vhalf and
    fits.ih_k.
    """
    a = C.ainf(V, ih_vhalf, fits.ih_k)
    if fits.ih_axon is not None:
        vhalf, slope = fits.ih_axon
        a[axon] = C.ainf(V[axon], -vhalf, 1.0 / slope)
    return a


def _v_h(fits: C.GateFits) -> float:
    """Returns the h reversal potential [mV]: membrane()'s, or V_H."""
    return V_H if fits.e_h is None else fits.e_h


def _ionic(
    V: np.ndarray,
    gates: tuple[np.ndarray, ...],
    d: _Densities,
    fits: C.GateFits = C.GATE_FITS,
) -> np.ndarray:
    """Returns the ionic current density but the leak, at steady state.

    In pA/um^2. A slow h gate equals a there, so it needs no term.
    In membrane()'s original float order, which the rebalanced golden
    traces depend on; the M current, when d.g_m is set, comes last.
    """
    mi, hi, pi, wi, zi, ai = gates[:6]
    current = (
        C.na_open(mi, hi, d.g_na) * (V - V_NA)
        + d.g_kht * C.p_open(pi, fits.kht_power) * (V - V_K)
        + d.g_klt * wi**4 * zi * (V - V_K)
        + d.g_h * ai * (V - _v_h(fits))
    )
    if d.g_m is not None:
        current = current + d.g_m * gates[6] * (V - V_K)
    return current


def _solve_rest(
    V: np.ndarray,
    vlk: np.ndarray,
    morph: Morphology,
    d: _Densities,
    na_vhalf: np.ndarray,
    na_act: tuple[float, float] = (46.0, -11.0),
    ih_vhalf: float = 80.4,
    rate: float = 1.0,
    ih_rate: float = 1.0,
    fits: C.GateFits = C.GATE_FITS,
) -> tuple[np.ndarray, np.ndarray]:
    """Root-finds a rebalanced rest that is not uniform.

    The unknowns are the soma's leak reversal and every other
    compartment's V; the soma's V stays at V[0] (v0) and the gates
    follow V at steady state, so the zero of dV/dt is a steady state
    of the model with the soma at v0 exactly.

    Args:
        V: The rest each compartment was balanced to [mV]; V[0] is v0.
        vlk: Their leak reversals, balanced compartment by compartment
            (vlk[0] is the starting guess) [mV].
        morph: The morphology.
        d: The densities.
        na_vhalf: Negated Na inactivation midpoint per compartment [mV].
        na_act: Membrane.na_act_vhalf and na_act_k.
        ih_vhalf: Membrane.ih_vhalf.
        rate: Membrane.rate.
        ih_rate: Membrane.ih_rate.
        fits: Membrane.fits.

    Returns:
        (V, vlk) at the steady state.

    Raises:
        RuntimeError: If the solver does not reach the steady state.
    """
    v0 = V[0]
    axon = _h_axon(fits, morph)

    def unpack(u: np.ndarray) -> tuple[np.ndarray, types.SimpleNamespace]:
        """Returns the state and a stand-in Membrane for unknowns u."""
        v = np.concatenate([[v0], u[1:]])
        lk = np.concatenate([u[:1], vlk[1:]])
        gates = _gates_at(
            v, na_vhalf, na_act, ih_vhalf, d.g_m is not None, fits, axon
        )
        x = np.concatenate([v, *gates])
        mem = types.SimpleNamespace(
            **d._asdict(),
            na_vhalf=na_vhalf,
            vlk=lk,
            na_act_vhalf=na_act[0],
            na_act_k=na_act[1],
            ih_vhalf=ih_vhalf,
            rate=rate,
            ih_rate=ih_rate,
            fits=fits,
            blocks=_blocks(d.g_m, fits),
        )
        return x, mem

    def residual(u: np.ndarray) -> np.ndarray:
        """Returns dV/dt at the state the unknowns u describe."""
        x, mem = unpack(u)
        return _fast.quiet(mem, morph)(x)[: morph.n]

    sol = optimize.root(
        residual,
        np.concatenate([vlk[:1], V[1:]]),
        method="hybr",
        options={"xtol": 1e-14},
    )
    x, mem = unpack(sol.x)
    worst = np.abs(_fast.quiet(mem, morph)(x)).max()
    if not worst <= _REST_RESIDUAL:
        raise RuntimeError(
            f"no steady state for a rebalanced rest at v0={v0} mV "
            f"({sol.message}; largest derivative {worst:.3g})"
        )
    return x[: morph.n], mem.vlk


def _column_groups(pattern: sparse.csc_array) -> list[np.ndarray]:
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
    mem = _read_once(mem)
    morph = mem.morph
    x = initial_state(morph, mem, mem.v0)
    rhs = _fast.quiet(mem, morph)
    pattern = sparse.csc_array(jac_sparsity(morph, mem))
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


def _unstable_rest(
    mem: Membrane, active: tuple[bool, ...] = ALL_GATES
) -> str | None:
    """Returns UnstableRestWarning's message for mem, or None if none is due.

    `active` is the evolving gates (m, h, p, w, z, a), as ACTIVE_GATES gives
    them for the run's model_type; the gates of the others stay at their
    rest, so the rest is judged with those alone (A23). The membrane builder
    judges every gate evolving (active-full).

    The verdict is cached by the membrane's contents, the gates and the
    module constants (_watch.key()), so rebuilding a membrane skips the
    eigenvalue problem; an unstable rest still warns every time.
    A verdict reached while a constant changed is not stored (#321).
    """
    mem = _read_once(mem)
    if mem.y0_gates is None:  # not rebalanced
        return None
    axon_rest = float(dict(mem.settings).get("axon_rest", AXON_REST))
    active = tuple(bool(g) for g in active)
    key = axon_rest, _contents(mem), active, _watch.key()
    hit = _STABILITY.get(key)
    if hit is None:
        hit = (_instability(mem, axon_rest, active),)
        if key[3] == _watch.key():
            _solve.store(_STABILITY, _STABILITY_SIZE, key, hit)
    return hit[0]


def _evolving(mem: Membrane, active: tuple[bool, ...]) -> np.ndarray:
    """Returns the state's indices that evolve with these gates.

    V always; each gate block of (m, h, p, w, z, a) that is active; the M
    gate u with w, as the KLT gates it joins, and the slow h gate b with a.
    """
    n = mem.morph.n
    on = [True, *active]
    if mem.g_m is not None:
        on.append(active[3])
    if mem.fits.two_gate is not None:
        on.append(active[5])
    return np.concatenate(
        [np.arange(b * n, (b + 1) * n) for b, o in enumerate(on) if o]
    )


def _instability(
    mem: Membrane, axon_rest: float, active: tuple[bool, ...] = ALL_GATES
) -> str | None:
    """Returns UnstableRestWarning's message for mem, or None if stable.

    Args:
        mem: A membrane built with rebalance_rest.
        axon_rest: The axon's [mV].
        active: The evolving gates (see _unstable_rest).
    """
    J, x = rest_jacobian(mem)
    if not all(active):  # the frozen gates hold: the block of the rest
        keep = _evolving(mem, active)
        J = J[np.ix_(keep, keep)]
    # eigenvalues alone cost a sixteenth of eig: vectors only if unstable
    if np.linalg.eigvals(J).real.max() <= 0:
        return None
    lam, vec = np.linalg.eig(J)
    i = int(np.argmax(lam.real))
    n = mem.morph.n
    k = int(np.argmax(np.abs(vec[:n, i])))  # where the growing mode lives
    family = mem.morph.labels[k]
    rests = x[:n][np.array(mem.morph.labels) == family]
    channels = next(
        (
            name
            for name, g in ACTIVE_GATES.items()
            if tuple(map(bool, g)) == active
        ),
        str(active),
    )
    return (
        f"the rebalanced rest (soma {mem.v0} mV, axon {axon_rest} mV) is "
        f"unstable with the channels of {channels}: the leading eigenvalue "
        f"is {lam[i].real:+.3f} +/- {abs(lam[i].imag):.3f}j /ms, and its "
        f"mode is largest in the {family} compartments (most at compartment "
        f"{k + 1}), which rest at {rests.min():.1f} to {rests.max():.1f} mV. "
        f"A small disturbance can grow away from it, and the cell then fire "
        f"with no input; with every channel active, nodes of Ranvier "
        f"rebalanced above about -60.5 mV do (#128)."
    )


def starts_at_rest(v0: float, mem: Membrane | None) -> bool:
    """Returns whether a run of mem from v0 starts at the cell's rest.

    It does if mem is rebalanced (rebalance_rest) and starts at its own
    rest, or if v0 and the potential mem was built at are -68 mV, where
    msoAxon.m starts. Otherwise the cell drifts first (NotAtRestWarning).

    Args:
        v0: The run's v0 [mV].
        mem: The run's membrane; None is membrane(v0).
    """
    if type(v0) is not float or v0 - v0 != 0.0:  # no bool, nan or inf
        _checks.finite("starts_at_rest", v0=v0)
    mem = _read_once(mem)
    if mem is not None and mem.y0_gates is not None:
        return mem.v_rest is not None or float(v0) == float(mem.v0)
    built = float(v0) if mem is None else float(mem.v0)
    return float(v0) == _V0 and built == _V0


def moves_klt(mem: Membrane | None) -> bool:
    """Returns whether mem was built with klt_to_leak."""
    mem = _read_once(mem)
    return mem is not None and dict(mem.settings).get("klt_to_leak") is not None


def _warn_not_at_rest(
    v0: float, mem: Membrane | None, morph: Morphology
) -> None:
    """Issues NotAtRestWarning for mso_axon called from outside msoaxon.

    A call from msoaxon itself has warned already, once for its cell
    (models._resolve). The text names the membrane to pass instead.
    """
    from msoaxon import models  # noqa: PLC0415  (imports multi)

    kw = {} if mem is None else dict(mem.settings)
    kw.pop("v0", None)
    kw["rebalance_rest"] = True
    args = [models._code(float(v0))]
    args += [f"{name}={models._code(value)}" for name, value in kw.items()]
    if morph is not LUMPED and _contents(morph) != _contents(LUMPED):
        args.append("morph=<your morphology>")
    paste = f"mem=multi.membrane({', '.join(args)})"
    _common.warn_deferred(
        _common.not_at_rest(float(v0), paste, moves_klt(mem)),
        _common.NotAtRestWarning,
    )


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
    if type(v0) is not float or v0 - v0 != 0.0:  # no bool, nan or inf
        _checks.finite("initial_state", v0=v0)
    morph, mem = _read_both(morph, mem)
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


def _check_until(name: str, until: Any) -> None:
    """Refuses a model's private _until, but for a search's own (Stretch).

    Raises:
        TypeError: As for an unknown keyword, unless `until` is None or a
            float from 0 up and finite.
    """
    if until is not None and not (
        type(until) is float and 0 <= until < math.inf
    ):
        raise TypeError(f"{name}() got an unexpected keyword argument '_until'")


def _first_input(
    stim_type: str,
    decide: bool | str,
    s: Any,
    t_end: float,
    until: float | None,
) -> float | None:
    """Up to when a search's run has no input [ms]: the stretch it checks.

    Events of no conductance are no input: the check for a cell that
    spikes before its input (_solve.integrate's `lead`)
    reads up to the first event that has one, and the whole run if none
    has (synaptic.first_input). `until`, given, is that stretch as the
    search gives it for this probe (_dispatch.Stretch): this run's own
    events then do not count, which at an amplitude of zero have no
    conductance where the protocol's have. None for another stimulus,
    whose input starts at the run's first breakpoint, and for a run that
    is no search's.
    """
    if stim_type != "Events" or decide not in ("search", "checked"):
        return None
    if until is not None:
        return until
    return synaptic.first_input(s.events, t_end)


def _cut_at_stretch(
    onsets: Any, start: float, until: float | None, t_end: float
) -> tuple[Any, float]:
    """A run's onsets and start with the end of its checked stretch.

    The end of the stretch that a search's run checks (_first_input) is a
    breakpoint of the run, as an event listed there makes it. It is one
    already, unless the search gave the stretch (_until: its probe at
    zero, whose list may have lost the events that set it). The run is
    then watched by the solver's own spike event from the stretch's end
    on, also before the first event still listed (fifth review of #468).
    No copy of that event reads the stretch's samples. A search's probe
    at zero has the protocol's other onsets too: they come in its event
    list, at no conductance (_dispatch.Stretch, sixth review; a Two's has
    only this one).

    Returns:
        (onsets, start) for _solve.breakpoints and
        _solve.pre_stimulus_is_quiet; unchanged for no stretch and for
        one that is the whole run.
    """
    if until is None or not until < t_end:
        return onsets, start
    return [*onsets, until], min(start, until)


def _last_node(n: int, lateral: Any, medial: Any) -> int:
    """Returns the last compartment that a run reads as its node.

    The cell's own number of compartments `n`, not the default chain's
    45 (#606): 45 for LUMPED and with_axon(), 46 with a hillock, and
    what a Morphology built by hand says. Spikes are read on the soma
    and the axon, so with dendrites (`lateral`, `medial`: 1-indexed
    numbers or None) it is the compartment before the first of them:
    with_dendrites() appends them after the axon, and its last node
    stays 45. A number that is no compartment of the cell after the
    soma is not counted: a Morphology itself refuses one (#648), a
    morphology of a class of the caller's may hold one. `n` may be a
    whole float, which a Morphology takes: the result is an int.
    """
    last = int(n)
    for dendrite in (lateral, medial):
        if dendrite is not None:
            numbers = np.asarray(dendrite)
            numbers = numbers[(numbers >= 2) & (numbers <= last)]
            if numbers.size:
                last = int(numbers.min()) - 1
    return last


def _morphology(mem: Any, morph: Any) -> tuple[Any, Any, Any]:
    """Returns mso_axon's mem, the morphology as 1.x read it, and its copy.

    `mem` and `morph` as they were given. The second is what 1.x computed
    with (`morph or mem.morph`, or LUMPED), read as 1.x read it; the
    third is msoaxon's checked copy of it, or the same object if it is of
    a class of the caller's. A Morphology itself that `mem` holds too is
    read once, for both.

    Raises:
        TypeError: As _given, for what is no membrane or no morphology.
    """
    seen: dict[int, list[Any]] = {}
    _take(mem, seen)  # both, before either is checked or converted
    _take(morph, seen)
    _examine(seen)  # the numbers of both, before any labels are read
    mem, own = _given("mem", mem, seen), _given("morph", morph, seen)
    if own is not morph:  # a Morphology itself: read and checked
        return mem, morph, own
    shape = morph or (mem.morph if mem is not None else LUMPED)
    return mem, shape, _read_once(shape, seen)


def _own_membrane(v0: float, morph: Any) -> "Membrane":
    """Returns membrane(v0, morph=morph) for a run that was given none.

    Built of msoaxon's checked copy of a Morphology itself, it is
    checked as it is made, holds nothing that the caller can reach and
    is not handed out: it is marked as read, and the run does not read
    it again. One of a morphology of a class of the caller's is read as
    any other.
    """
    mem = membrane(v0, morph=morph)
    if type(morph) is Morphology:  # (the membrane holds it as it is)
        mem.__dict__["_read"] = _checks.BUNDLE_READ
    return mem


def _membrane_for(mem: Any, shape: Any, morph: Any) -> Any:
    """Returns the membrane of a run of `morph`, read once.

    Raises:
        ValueError: If the membrane was built for another morphology.
    """
    if type(mem) is Membrane:  # msoaxon's copy, of its morphology too
        mem = _read_once(mem)
        other = mem.morph is not morph and (
            _contents(mem.morph) != _contents(morph)
        )
    else:  # 1.x's statement, reading for reading, with what 1.x read
        theirs = mem.morph
        if type(morph) is Morphology and morph.__dict__.get("_of") is theirs:
            # the cell's morphology, of which `morph` is msoaxon's copy
            theirs = shape
        other = theirs is not shape and (
            _contents(mem.morph) != _contents(morph)
        )
    if other:
        raise ValueError(
            "mem was built for a different morphology; pass morph= to "
            "membrane(), and mem alone or with morph=mem.morph here"
        )
    return mem


@_checks.model
def mso_axon(
    stim: str,
    start: float,
    stop: float,
    amp: float,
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
    *,
    tol: float | None = None,
    input_scaling: str = _common.BY_AREA,
    _decide: bool | str = False,
    _own: Any = None,
    _until: float | None = None,
) -> tuple[np.ndarray, np.ndarray] | _solve.Decision | _solve.Search:
    """Runs the multi-compartment model.

    Compartments are 1-indexed and times in ms, as in msoAxon.m.

    Args:
        stim: One of MSO_STIM_TYPES. What `start`, `stop` and `amp`
            mean depends on it:

            - step: current amp [pA] on from start to stop, into the soma
              whatever input_node is, unless input_scaling="none";
            - sine: amp max(0, sin(2 pi f (t - start) / 1000)) [pA] from
              start to stop (t in ms, f = syn.sine_freq in Hz): half-wave
              rectified, so its mean over a whole cycle is amp/pi;
            - ramp: rises from 0 at start to amp [pA] at stop, then off,
              and only after t = 5 ms (msoAxon.m's hardcoded 5): one that
              starts earlier is off until 5 ms and then jumps on, and one
              that ends by 5 ms gives no input (StimulusWarning);
            - ramp2: rises with slope amp/(stop - start) from start, then
              holds at amp [pA] (a negative amp falls to amp and holds there);
            - EPSG: peak conductance [nS] of the unitary EPSG waveform,
              onset at start (in this model it is also cut off at
              stop);
            - EPSGpair: two EPSGs at input_node, onsets at start and stop;
            - EPSGbilateral: first EPSG at input_node at start, second at
              input_node2 at stop;
            - Synaptic, SynapticPair: amp is ignored; the conductance comes
              from `syn`, applied from start to stop;
            - Events: the event list in `syn.events` (synaptic.Event: any
              number of EPSG-shaped conductances, each with its own
              onset, compartment, peak, kinetics and reversal, never
              cut off); amp scales every peak (1.0 uses them as given);
              start, stop and input_node are ignored. The time the
              events start matters: the default cell is still settling
              early in a run, so events before the usual 5 ms can give
              another answer. mem=membrane(v0, rebalance_rest=True)
              removes this (docs/events.md).
        start: See stim [ms].
        stop: See stim [ms].
        amp: See stim.
        node: The compartment stop_on_spike compares with the soma
            (msoAxon.m itself ignores it). node=1 is the soma, so
            stop_on_spike would never fire.
        model_type: Which channels are active (ACTIVE_GATES).
        t_end: End time [ms].
        v0: Initial and (unless mem says otherwise) leak reversal
            potential [mV].
        input_node: Where the stimulus enters. Only the EPSGs do so as
            their arguments say. A ramp, ramp2, sine, Synaptic or
            SynapticPair at another compartment than the soma is that
            compartment's area over the soma's of what amp or syn says
            (in the default morphology 1/422 at compartment 3 and 1/4220
            at a node of Ranvier), and a step enters the soma (msoAxon.m's,
            kept; StimulusWarning). input_scaling="none" gives all of it.
        syn: Synaptic waveform settings (SynParams), also the EPSG time
            constants.
        max_step: Largest solver step; defaults to 0.1 * t_end, ode15s's
            default MaxStep. The cost of a run grows about as
            t_end / max_step: more than 10 million is a ValueError,
            raised before the run starts.
        stop_on_spike: If given (mV, above 0), stop as soon as compartment
            `node` rises that far above the soma; t then ends before t_end. The
            last sample is the crossing to within rounding, so its
            difference can be a hair under the criterion. The criterion
            is watched from t = 0, before the stimulus too: a cell that
            is not at rest can cross it with no input, and the default
            cell's node rises 0.042 mV above the soma in its first
            0.02 ms, so a criterion at or under that stops the run there.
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
        tol: The BDF's rtol = atol, finite and > 0; None is RTOL and ATOL.
        input_scaling: "area", the default, is msoAxon.m's: a ramp,
            ramp2, sine, Synaptic or SynapticPair away from the soma is
            scaled by its compartment's area over the soma's, and a step
            enters the soma whatever input_node is. "none": a step, ramp,
            ramp2 or sine puts all of amp [pA] into compartment
            input_node, and a Synaptic or SynapticPair there has the
            whole conductance that syn gives (the total that the soma
            gets at input_node=1, not one per area). The two are the same
            at the soma, and for the EPSGs and Events, which are whole
            either way.
        _decide: Private, for _dispatch's spike tests: return
            _solve.spike_decision's Decision instead of (t, x),
            computed in Rust. Needs stop_on_spike. "search": a
            _solve.Search over this run's amplitude, for
            coincidence.coincident_threshold.
        _own: Private, for a search that ends at its own solver failure
            (_bisect.Own): handed to _solve.integrate, whose calls of
            the solver are then that search's own. Nothing else is
            taken: any other value is refused as an unknown keyword.
        _until: Private, for a search over an event source's amplitude
            (_dispatch.Stretch): the end of the stretch without input
            that this probe checks [ms], in place of the one its own
            events give. A float from 0 up, finite, or None; msoaxon.run
            does not take it.

    Returns:
        (t, y) with y shaped (n_times, 7 * n), or with n more columns for
        each of mem's M current and two-gate h current; see the module
        docstring for the state layout.

    Raises:
        ValueError: For unknown names, out-of-range compartments, a
            ramp with stop <= start, an input_node2 that is missing or
            that the stimulus does not use, a mem built for another
            morphology, a t_end, max_step or tol that is
            not > 0, an infinite t_end or tol, a compartment that is not
            a whole number, or a value the stimulus uses that is not
            finite (stop may be inf, except for a ramp: the input then
            stays on), or a stop before start (but for the pairs of
            EPSGs, whose onsets they are).

    Warns:
        msoaxon.ShortInputWarning: If a synaptic input ends early because
            SynParams' t_end was left out.
        msoaxon.StimulusWarning: If the stimulus gives no input or another
            one than its arguments say: an EPSG cut off by a stop that
            removes more than 1% of it, a ramp that starts before 5 ms, a
            sine of f = 0, and a current or a Synaptic input at an
            input_node other than 1 (see input_node), unless
            input_scaling="none". Also if a sine is so fast that it
            forces about a million solver steps or more (docs/models.md,
            "Stimuli"): the run is made all the same.
        msoaxon.NotAtRestWarning: If called from outside msoaxon with a v0
            other than -68 mV and a mem that is not rebalanced
            (starts_at_rest): the cell is then not at rest at v0.
    """
    _own = _bisect.own_or_none("mso_axon", _own)  # nothing of a caller's
    _check_until("mso_axon", _until)
    mem, shape, morph = _morphology(mem, morph)
    if mem is not None:
        check_built_now(mem)
    node, input_node = _common.check_args(
        stim,
        model_type,
        node,
        input_node,
        min_node=1,
        start=start,
        stop=stop,
        stim_types=MSO_STIM_TYPES,
        n_max=morph.n,
        # one of a class of the caller's as in 2.0, which took it for
        # the default chain: its labels, for a hillock, and no other field
        node_max=_last_node(morph.n, morph.lateral, morph.medial)
        if type(morph) is Morphology
        else C.N_CPT + ("hillock" in morph.labels),
        listed=_common.MULTI_MODEL_TYPES,
    )
    _common.check_times(t_end, max_step, tol)
    whole = _common.whole_input(input_scaling)
    if input_node2 is not None:
        input_node2 = _checks.whole("input_node2", input_node2)
    if stim == "EPSGbilateral" and not (
        input_node2 and 1 <= input_node2 <= morph.n
    ):
        raise ValueError(
            f"EPSGbilateral needs input_node2 in 1..{morph.n}, "
            f"got {input_node2}"
        )
    if stim != "EPSGbilateral" and input_node2 is not None:
        raise ValueError(
            'input_node2 is only used by stim "EPSGbilateral", got '
            f"input_node2={input_node2} with {stim!r}"
        )
    if model_type not in ACTIVE_GATES:  # TwoCpt.m's own spelling
        raise ValueError(
            f"unknown model type {model_type!r}; did you mean 'active-sodium'?"
        )
    syn = _common.own_syn(syn, stim, t_end)
    _common.check_stimulus(
        stim, start, stop, amp, v0, stop_on_spike, syn, "mso_axon"
    )
    if stim == "EPSG":  # it ends at stop here; two_cpt ignores stop
        _common.check_span(start, stop)
    if stim == "Events":
        synaptic.check_events(tuple(syn.events), morph.n, t_end)

    _common.warn_short_input(stim, stop, t_end, syn)
    share = float(morph.sa[input_node - 1] / morph.sa[0])
    # the whole input is what the arguments say, as one at the soma is
    site = 1 if whole else input_node
    _common.warn_stimulus("multi", stim, start, stop, syn, site, share)
    # frame 1 is _checks.model's wrapper, 2 the caller
    caller = sys._getframe(2).f_globals.get("__name__", "")
    if not _checks.internal(caller) and not starts_at_rest(v0, mem):
        _warn_not_at_rest(v0, mem, morph)
    s = _common.stimulus(stim, start, stop, amp, t_end, syn)
    if stim == "Events":
        start, stop = s.start, s.stop  # the first and last onset
    active = tuple(bool(g) for g in ACTIVE_GATES[model_type])
    mem = _membrane_for(mem or _own_membrane(v0, morph), shape, morph)
    y0 = initial_state(morph, mem, v0)
    _common.warn_fast_sine(stim, start, stop, amp, t_end, s.f, len(y0))
    until = _first_input(stim, _decide, s, t_end, _until)
    onsets, start = _cut_at_stretch(
        () if s.events is None else s.events["t"], start, until, t_end
    )
    cuts = _solve.breakpoints(stim, start, stop, t_end, onsets=onsets)
    build = _fast.build_native
    rhs = build(
        stim,
        s,
        input_node,
        active,
        mem,
        morph,
        input_node2,
        whole,
    )
    quiet_rhs = build("none", s, input_node, active, mem, morph)
    # unlike two_cpt, step shares the prefix: msoAxon.m switches stimuli on for
    # t > start (the EPSG waveforms are zero at onset), so the equations at
    # t == start are still stimulus-free (on_at_start stays False).
    prepared = _common.Prepared(
        rhs,
        quiet_rhs,
        y0,
        cache_key=("mso", model_type, float(v0), _contents(mem)),
        column=node - 1,
        n_volt=morph.n,
        rtol=RTOL if tol is None else tol,
        atol=ATOL if tol is None else tol,
        max_step=(MAX_STEP_FRACTION * t_end if max_step is None else max_step),
    )
    return _common.run_prepared(
        prepared,
        (stim, amp, max_step, syn),
        s,
        t_end,
        cuts,
        start,
        stop,
        until,
        stop_on_spike,
        stop_when_settled,
        _decide,
        _own,
    )


_watch.watch(__name__)  # caches are keyed by its constants (_watch.key)
