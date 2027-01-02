"""The module constants that a cached result was built with (#321).

A cache of membranes or of stability verdicts is keyed by key(): a digest
of every constant of the modules in WATCHED, so that a result is never
reused under other constants. A constant is a module attribute named in
capitals, with or without a leading underscore. Every one is digested,
whatever it holds, except the caches named in CACHES; a value of a kind
_plain() does not know makes key() raise, so that none is left out
without notice.

The rule, which the modules' docstrings repeat: a constant of SUPPORTED
may be rebound (`multi.V_NA = 74.0`) between runs, not while a run is going
on in another thread; the run then follows it fully: in this process, in
a pool's workers (delta(), adopt(): every task carries what differs from the
import) and in the default morphology (multi._default_morph). Any other
constant is refused (#A1, A2, A18 of the deep review): it is bound at import
into a function's default, a preset, a derived array or a Rust parameter,
and a rebinding would change a part of the model only. A container in one
must not be changed in place (`multi.ACTIVE_GATES["x"] = ...`), and
importlib.reload of an msoaxon module is unsupported: neither is seen. A
cache does not keep a result if the constants changed during its build, but
a change undone before the build ends goes unseen.
"""

import contextlib
import dataclasses
import hashlib
import pickle
import re
import sys
import types
from collections.abc import Iterator
from typing import Any

import numpy as np
from scipy import sparse

from msoaxon import _checks, _pages

WATCHED = (
    "msoaxon.constants",
    "msoaxon.multi",
    "msoaxon.two",
    "msoaxon._fast",
    "msoaxon.synaptic",
)
# the caches among them, which hold results and so are not constants
CACHES = frozenset(
    {
        "msoaxon.multi._STABILITY",
        "msoaxon.multi._M_JAC",
        "msoaxon.two._STABILITY",
    }
)

# What may be rebound between runs. A constant is here only if (a) nothing
# else is derived from it, at the import, in Python or in Rust, (b) no argument
# does the same, and (c) its effect is one step. Each was checked by
# rebind-proof/truth/run.py: the model with the constant rebound at run time
# gives the same bits as the model with the constant edited in the source,
# before the import. Each has a test (tests/test_rebound_constants.py) that a
# run follows it in this process, in workers and in a pool of its own.
# "module.NAME", the module without "msoaxon.".
SUPPORTED = frozenset(
    {
        "multi.V_NA",  # the three reversal potentials, read when a run is made
        "multi.V_K",
        "multi.V_H",
        "constants._P_TEMP",  # the Q10 factors of the p, a and u gates' times
        "constants._A_TEMP",
        "constants._U_TEMP",
    }
)

# Why a constant is refused, by the kind of its binding (REFUSED[name]).
BOUND = {
    "default": "a function's default argument holds its value from the import: "
    "give the value as the argument",
    "preset": "a preset (multi.KHURANA_2011_H, ...) holds its value from the "
    "import, and a preset cannot be rebound either: give the setting",
    "derived": "other constants and arrays were computed from it at the "
    "import (the default morphology, Two's fractions, ...), so the model would "
    "follow it in part only",
    "choice": "it is an argument of the model, or the model's own default: "
    "give the argument",
    "mirrored": "the Rust right-hand side holds a copy of its value: it would "
    "change one side of the model only",
    "structure": "it is the model's structure or a check, not a setting",
}
REFUSED: dict[str, str] = {}
for _kind, _names in {
    "default": (
        "constants.GATE_FITS constants.IH_TAU_DORSAL_BAUMANN_2013 "
        "multi.AXON_REST multi.MAX_STEP_FRACTION "
        "constants.V_REST_REF multi.ATOL multi.RTOL multi._AIS_BASE_DIAM "
        "multi._AIS_LEN multi._AXON_DIAM multi._INTERNODE_LEN "
        "multi._MYELIN_CM multi._NODE_LEN multi._SOMA_CM two.ATOL two.RTOL "
        "two.MAX_STEP two.NA_VHALF two.NA_VHALF_NEG two.R1_DEFAULT "
        "synaptic.EPSG_TAU synaptic.IPSG_E_REV synaptic.IPSG_G "
        "synaptic.IPSG_TAU synaptic.T0 constants.E_H"
    ),
    "preset": (
        "constants.E_H_KHURANA_2011 constants.E_H_KHURANA_2012 "
        "constants.G_KHT_NABEL_2019 constants.IH_AXON_KO_2016 "
        "constants.IH_KHURANA_2011 constants.IH_KHURANA_2012 "
        "constants.IH_KO_2016 constants.IH_TAU_VENTRAL_BAUMANN_2013 "
        "constants.IH_TWO_GATE_KHURANA_2011 constants.IH_VENTRAL_BAUMANN_2013 "
        "constants.KHT_NABEL_2019 constants.KHT_TAU_NABEL_2019 "
        "constants.NA_VHALF_SCOTT_2010 multi.IH_SCALE_70_NS "
        "two.GH_KHURANA_2012"
    ),
    "derived": (
        "constants.G_H constants.G_KHT constants.G_KLT constants.G_LK "
        "constants.G_NA constants.L constants.L_CM constants.R_CYL "
        "constants.SA constants.SA_CM constants.XA constants.XA_CM "
        "multi.CAP multi._AIS_TAPER multi._G_AX multi.R_AXIAL "
        "constants.NA_H_SLOPE constants.AREA_RATIO constants.COUPLING1 "
        "constants.COUPLING2 constants.H_FRAC constants.KHT_FRAC "
        "constants.KLT_FRAC constants.NA_FRAC"
    ),
    "choice": (
        "multi.LUMPED multi.ACTIVE_GATES two.GOLDWYN_2019 "
        + " ".join(
            f"{m}.{n}"
            for m in ("multi", "two")
            for n in [
                "BAUMANN_2013_VENTRAL_H",
                "KHURANA_2011_H",
                "KHURANA_2012_H",
                "KO_2016_H",
                "NABEL_2019_KHT",
                "SCOTT_2010_NA",
            ]
        )
    ),
    "mirrored": (
        "_fast._GATING constants._MAX_EXP multi._GATE0 synaptic.EPSG_NORM "
        "synaptic.EPSG_T_FLOOR"
    ),
    "structure": (
        "constants.N_CPT constants.NA_VHALF_DEFAULT constants._HTAU_LIMITS "
        "multi.C multi.MSO_STIM_TYPES multi.N multi.N_PAIRS "
        "multi._AXON_LABELS multi._CHILD multi._INDICES multi._PARENT "
        "multi._REST_RESIDUAL two.C two._IH_TAU_FIELDS two._REST_KW "
        "two._UNSTABLE_ABOVE _fast.RELEASES _fast.TYPE_CHECKING "
        "synaptic.CURRENT_E_REV multi._STABILITY_SIZE two._STABILITY_SIZE "
        "synaptic.GRID_ALLOWANCE multi._V0 multi.ALL_GATES synaptic.EPSG_NEAR "
        "_fast._INTERFACE synaptic._TABLE_TRIES multi.ROLES "
        "multi._PLAUSIBLE"
    ),
}.items():
    REFUSED.update(dict.fromkeys(_names.split(), _kind))

_CONSTANT = re.compile(r"_?[A-Z][A-Z0-9_]*")
_changes = 0  # attributes set on a watched module so far
_sealed = 0  # _changes when msoaxon was imported
_last: tuple[int, bytes] | None = None  # (_changes, key()) at the last key()
_baseline: dict[tuple[str, str], Any] = {}  # (module, name): value at import
_unlocked = False  # inside unlocked(): any constant may be set


class _Watched(types.ModuleType):
    """A module that counts the attributes set on it."""

    def __setattr__(self, name: str, value: Any) -> None:
        """Sets an attribute, and counts it; a constant must be SUPPORTED.

        Raises:
            AttributeError: For a constant that is not, unless it is set to
                the very object it holds.
        """
        global _changes  # noqa: PLW0603  (the count is this module's state)
        if _CONSTANT.fullmatch(name) and not _unlocked:
            _check(self.__name__, name, vars(self).get(name, _MISSING) is value)
        _changes += 1
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        """Deletes an attribute, and counts it.

        Raises:
            AttributeError: For a constant that is not SUPPORTED.
        """
        global _changes  # noqa: PLW0603
        if _CONSTANT.fullmatch(name) and not _unlocked:
            _check(self.__name__, name, False)
        _changes += 1
        super().__delattr__(name)


_ARR = (
    "give the array: `m = multi.with_axon(); g = m.{f}.copy(); g[0] *= 1.2; "
    "Multi(morph=dataclasses.replace(m, {f}=g))`"
)
_TOL = "give `tol=`: `Multi(tol=1e-8)`, `Two(tol=1e-8)`, or the call's `tol=`"
_NONE = "No argument replaces it"
_SOMA = (
    _NONE + ": the soma's length and cross-section fix its axial coupling, "
    "and only the whole array can be given "
    "(`dataclasses.replace(morph, g_ax=...)`)"
)
# as docs/migration-2.0.md: 1.x's soma area went into its first axial link too
_SOMA_AREA = (
    _NONE + ": the soma's area also fixes its axial coupling. "
    "`dataclasses.replace(morph, sa=...)` changes the membrane area only, "
    f"which is not the same model ({_pages.named('migration-2.0.md')})"
)
_NA_VHALF = "give `Two(params={'soma_na_vhalf': ..., 'axon_na_vhalf': ...})`"
# What to use in place of a refused constant, by name. A name that is not here
# gets its kind's text (_USE_KIND). A test pins that each one is stated.
USE: dict[str, str] = {
    "constants.G_NA": _ARR.format(f="g_na")
    + "; for Two, `Two(params={'gNa2': ...})`",
    "constants.G_KLT": _ARR.format(f="g_klt")
    + "; or `membrane={'soma_klt_scale': ...}`; for Two, "
    "`params={'klt1': ...}`",
    "constants.G_KHT": _ARR.format(f="g_kht")
    + "; or `membrane={'soma_kht_density': ...}`; for Two, "
    "`params={'gKHT': ...}`",
    "constants.G_H": _ARR.format(f="g_h")
    + "; or `membrane={'ih_density_scale': ...}`; for Two, "
    "`params={'h1': ...}`",
    "constants.G_LK": _ARR.format(f="g_lk")
    + "; or `membrane={'ais_leak_scale': ...}`",
    "constants.SA": _SOMA_AREA,
    "constants.SA_CM": _SOMA_AREA,
    "multi.CAP": _ARR.format(f="cap")
    + "; or `membrane={'ais_cap_scale': ...}`",
    "multi._SOMA_CM": _ARR.format(f="cap"),
    "multi._G_AX": _ARR.format(f="g_ax"),
    "multi._AIS_LEN": "give `multi.with_axon(ais_length=...)`",
    "multi._AXON_DIAM": "give `multi.with_axon(diameter=...)`",
    "multi._INTERNODE_LEN": "give `multi.with_axon(internode_length=...)`",
    "multi._NODE_LEN": "give `multi.with_axon(node_length=...)`",
    "multi._MYELIN_CM": "give `multi.with_axon(myelin_cap=...)`",
    "multi.RTOL": _TOL,
    "multi.ATOL": _TOL,
    "two.RTOL": _TOL,
    "two.ATOL": _TOL,
    "two.MAX_STEP": "give `max_step=` to the call: `msoaxon.run`, "
    "`two.two_cpt` and the analysis functions that take a cell have it "
    "(`resonance.best_frequency` in `kw=`); a `Two` cell has none",
    "two.R1_DEFAULT": "give `Two(params={'r1': ...})`",
    "two.NA_VHALF": _NA_VHALF,
    "two.NA_VHALF_NEG": _NA_VHALF,
    "constants.E_H": "give `membrane={'ih_reversal': ...}` or "
    "`Two(params={'ih_reversal': ...})`",
    "constants.IH_TAU_DORSAL_BAUMANN_2013": (
        "give `membrane={'ih_tau_fit': ...}`"
    ),
    "constants.GATE_FITS": (
        "give the settings it holds to `membrane={...}`: `ih_vhalf`, "
        "`ih_slope`, `kht_vhalf`, `kht_slope`, ..."
    ),
    "synaptic.EPSG_TAU": "give `syn=SynParams(epsg_tau=(rise, decay))`, or "
    "`tau=` to the `Event`",
    "synaptic.IPSG_TAU": "give `tau=` to `synaptic.Inhibition`",
    "synaptic.IPSG_G": "give `g=` to `synaptic.Inhibition`",
    "synaptic.IPSG_E_REV": "give `e_rev=` to `synaptic.Inhibition`",
    "constants.L": _SOMA,
    "constants.L_CM": _SOMA,
    "constants.R_CYL": _SOMA,
    "constants.XA": _SOMA,
    "constants.XA_CM": _SOMA,
}
_FRACTIONS = (
    "give `Two(params={...})`: the fractions `klt1`, `klt2`, `h1`, `h2`, "
    "`na1`, `gNa2`, `gKHT`, `area_ratio`, `couple12`, `couple21`"
)
_PRESET = "pass your own dict of settings: `membrane={...}` or `params={...}`"
# for a constant that a preset holds; a test runs both calls
_IN_PRESET = (
    "pass your own dict of settings, which may start from a preset: "
    "`Multi(membrane={**multi.KHURANA_2011_H, 'ih_vhalf': -65.0})` or "
    "`Two(params={**two.KHURANA_2011_H, 'ih_vhalf': -65.0})`"
)
USE |= {
    "multi.R_AXIAL": "for the axon, `m = multi.with_axon(); "
    "Multi(morph=dataclasses.replace(m, g_ax=m.g_ax * 100.0 / ra))`; for the "
    "dendrites, `multi.with_dendrites(dendrite_ra=...)`",
    "multi.LUMPED": "give `Multi(morph=...)` or `multi.mso_axon(morph=...)`",
    "multi.ACTIVE_GATES": "give `model_type=`, one of its keys",
    "multi.MAX_STEP_FRACTION": "give `max_step=` to the call",
    "multi.AXON_REST": "give `membrane={'axon_rest': ...}`",
    "constants.AREA_RATIO": _FRACTIONS,
    "constants.COUPLING1": _FRACTIONS,
    "constants.COUPLING2": _FRACTIONS,
    "constants.H_FRAC": _FRACTIONS,
    "constants.KHT_FRAC": _FRACTIONS,
    "constants.KLT_FRAC": _FRACTIONS,
    "constants.NA_FRAC": _FRACTIONS,
}
_USE_KIND = {
    "choice": _PRESET,
    "preset": _IN_PRESET,
    "structure": _NONE + ": it is the model's structure, not a setting",
}

_MISSING = object()


def _check(module: str, name: str, same: bool) -> None:
    """Raises AttributeError if `module.name` may not be rebound."""
    short = module.removeprefix("msoaxon.")
    full = f"{short}.{name}"
    if full in SUPPORTED or same or f"{module}.{name}" in CACHES:
        return
    kind = REFUSED.get(full)
    reason = BOUND[kind] if kind else "it is not a constant that msoaxon lists"
    use = USE.get(full) or _USE_KIND.get(kind or "", _NONE)
    raise AttributeError(
        f"{module}.{name} cannot be rebound: {reason}. "
        + (f"Instead: {use}" if not use.startswith(_NONE) else use)
        + ". The constants that can be rebound are listed in "
        + _pages.named("models.md")
    )


@contextlib.contextmanager
def unlocked() -> Iterator[None]:
    """Lets any constant be set inside the block (for tests of the key)."""
    global _unlocked  # noqa: PLW0603
    before, _unlocked = _unlocked, True
    try:
        yield
    finally:
        _unlocked = before


def watch(name: str) -> None:
    """Counts every attribute set on module `name` from now on.

    It also notes the module's constants as they are, for delta().
    """
    global _changes  # noqa: PLW0603
    module = sys.modules[name]
    module.__class__ = _Watched
    for attr, value in vars(module).items():
        if _CONSTANT.fullmatch(attr) and f"{name}.{attr}" not in CACHES:
            _baseline[name, attr] = value
    _changes += 1


def seal() -> None:
    """Notes that msoaxon is imported: what is set from now on is a change."""
    global _sealed  # noqa: PLW0603
    _sealed = _changes


def _same(a: Any, b: Any) -> bool:
    """Returns whether two values of a constant are equal, by their digest."""
    if a is b:
        return True
    try:
        return bool(_plain(a) == _plain(b))
    except TypeError:
        _checks.let_handlers_pass()
        return False


def delta() -> tuple[tuple[str, str, Any], ...]:
    """Returns (module, name, value) of the constants changed since the import.

    Nothing, for the cost of a comparison, if nothing was set since the
    import: a pool's tasks carry it (_parallel), so that a worker, which
    imports the defaults, follows the constants of the process that sends
    the task, and goes back to the defaults when they do.
    """
    global _sealed  # noqa: PLW0603
    if _changes == _sealed:
        return ()
    found = []
    for (module, attr), base in _baseline.items():
        now = vars(sys.modules[module]).get(attr, _MISSING)
        if now is not base and not _same(now, base):
            found.append((module, attr, now))
    if not found:  # all back as at the import: the next call costs a comparison
        _sealed = _changes
    return tuple(found)


def adopt(wanted: tuple[tuple[str, str, Any], ...]) -> None:
    """Makes this process's constants the import's, but for those in wanted."""
    if not wanted and _changes == _sealed:
        return
    target = {(m, a): v for m, a, v in wanted}
    mine = {(m, a): v for m, a, v in delta()}
    with unlocked():
        for (m, a), value in target.items():
            if (m, a) in mine and _same(mine[m, a], value):
                continue
            setattr(sys.modules[m], a, value)
        for m, a in mine.keys() - target.keys():
            setattr(sys.modules[m], a, _baseline[m, a])


def changes() -> int:
    """Returns how many attributes have been set on the watched modules."""
    return _changes


def key() -> bytes:
    """Returns a digest of every constant of the WATCHED modules.

    Worked out again only after an attribute was set on one of them, so a
    call costs a comparison otherwise.

    Raises:
        TypeError: If a constant holds a value of a kind _plain() does not
            know, with its name.
    """
    global _last  # noqa: PLW0603
    count = _changes
    last = _last
    if last is not None and last[0] == count:
        return last[1]
    snapshot = [
        (name, attr, _named(name, attr, raw)) for name, attr, raw in constants()
    ]
    digest = hashlib.blake2b(
        pickle.dumps(snapshot, protocol=5), digest_size=16
    ).digest()
    _last = count, digest
    return digest


def constants() -> list[tuple[str, str, Any]]:
    """Returns (module, name, value) of every constant, the caches left out."""
    return [
        (name, attr, raw)
        for name in WATCHED
        if (module := sys.modules.get(name)) is not None
        # copies in one step: another thread may set or store meanwhile
        for attr, raw in sorted(dict.copy(vars(module)).items())
        if _CONSTANT.fullmatch(attr) and f"{name}.{attr}" not in CACHES
    ]


def _named(module: str, name: str, value: Any) -> Any:
    """Returns _plain(value), or raises with the constant's name."""
    try:
        return _plain(value)
    except TypeError as e:
        _checks.let_handlers_pass()
        raise TypeError(f"{module}.{name}: {e}") from None


def _plain(value: Any) -> Any:  # noqa: C901, PLR0911  (one return per kind)
    """Returns a constant as numbers, strings, bytes and tuples.

    Raises:
        TypeError: For a value of a kind it does not know.
    """
    if value is None or isinstance(value, bool | int | float | complex | str):
        return value
    if isinstance(value, bytes):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if type(value) is np.ndarray:  # a subclass (np.ma, ...) is an error
        if value.dtype.hasobject:
            return ("objects", value.shape, _plain(value.tolist()))
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if sparse.issparse(value):
        if not isinstance(value, sparse.sparray):  # a sparse matrix
            value = getattr(sparse, f"{value.format}_array")(value)
        value = sparse.csc_array(value)
        parts = (value.indptr, value.indices, value.data)
        return ("sparse", value.shape, *map(_plain, parts))
    if isinstance(value, tuple | list):
        return (type(value).__name__, *map(_plain, value))
    if isinstance(value, set | frozenset):
        return (type(value).__name__, *sorted(map(_plain, value), key=repr))
    if isinstance(value, dict):
        value = dict.copy(value)  # in one step
        items = ((_plain(k), _plain(v)) for k, v in value.items())
        return (type(value).__name__, *sorted(items, key=repr))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = [getattr(value, f.name) for f in dataclasses.fields(value)]
        return (type(value).__name__, *map(_plain, fields))
    if isinstance(value, types.ModuleType):
        return ("module", value.__name__)
    raise TypeError(
        f"_watch cannot digest a {type(value).__name__}: name it in "
        "_plain(), or in CACHES if it is a cache"
    )
