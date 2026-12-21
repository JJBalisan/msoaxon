"""The optional Rust right-hand sides of both models.

`msoaxon_core` (rust/, the `fast` extra) ports multi._rhs and two._rhs to
Rust, expression for expression in numpy's floating-point order. The numpy
functions stay the reference: mode="exact" runs them, mode="fast" runs the
port under scipy's BDF, and mode="native" runs the port under a Rust BDF
integrator (diffsol), so no Python is left in the time loop (Native).

Mode, per mso_axon or two_cpt call: an explicit mode= wins, then the
MSOAXON_MODE environment variable, then the default, which is "native" when
the extension imports, else "exact" (silently when the extra is not
installed; with a warning when it is installed but fails to load, has
another version than msoaxon or its old name, msoaxon-fast). Every
configuration of either model is ported. Asking for "fast" or "native" (by
argument or environment) when it can't run warns and runs "exact".

The first fast run in a process (of either model) checks both ports,
multi._rhs against MultiRhs and two._rhs against TwoCptRhs, on a few fixed
states each and reports the result per port in a DriftWarning:
bit-identical on the machine the ports were checked on (darwin-arm64), they
may differ in the last bits on other hardware, where numpy and Rust can use
different exp/pow.
The first native run issues its own DriftWarning: its steps are diffsol's,
not scipy's, so it agrees with the reference within the solver tolerance,
not bit for bit.
"""

import contextvars
import dataclasses
import functools
import importlib
import importlib.metadata
import multiprocessing
import os
import pickle
import re
import warnings
from collections.abc import Callable, Hashable, Iterable, Iterator
from typing import TYPE_CHECKING

import numpy as np

from msoaxon import _common, _version, constants, synaptic

if TYPE_CHECKING:  # multi and two import this module
    from msoaxon import multi, two


def _import_ext(
    import_module: Callable[[str], object] = importlib.import_module,
    version: Callable[[str], str] = importlib.metadata.version,
) -> object | None:
    """Imports msoaxon_core, or returns None.

    Not installed (ModuleNotFoundError for the package itself) is the
    numpy-only configuration and stays silent. Anything else, an
    extension that is present but will not load (a wheel built for
    another Python or architecture, a missing symbol), is a broken
    install: it warns with the loader's message, because falling back
    silently would hide a 2.7x slowdown and last-bit differences behind
    results that look fine. An extension of another version than msoaxon
    warns too and is not used: the two exchange the model's constants by
    name, so it fails or, worse, could give wrong results (#325). So does
    the package under its old name, msoaxon-fast, on its own (#321).

    Args:
        import_module: The importer (a parameter for the tests).
        version: Returns an installed package's version (likewise).

    Returns:
        The module, or None.
    """
    try:
        ext = import_module("msoaxon_core")
    except ImportError as e:
        if isinstance(e, ModuleNotFoundError) and e.name == "msoaxon_core":
            _warn_once(_old_name(version))
            return None
        warnings.warn(
            "msoaxon-core is installed but failed to import "
            f'({e}); running mode="exact"',
            stacklevel=2,
        )
        return None
    problem = _mismatch(version)
    if problem is None:
        return ext
    _warn_once(problem)
    return None


def _warn_once(problem: str | None) -> None:
    """Warns of a problem, if any, for the caller of _import_ext."""
    # once, not from every worker: the process that started them said it. The
    # name, as parent_process() is still None while a worker loads the script
    if problem and multiprocessing.current_process().name == "MainProcess":
        warnings.warn(problem, stacklevel=3)


def _old_name(version: Callable[[str], str]) -> str | None:
    """Returns what to do if only msoaxon-fast is installed, or None.

    That was msoaxon-core's name up to 1.14.0 (#321).
    """
    try:
        theirs = version("msoaxon-fast")
    except importlib.metadata.PackageNotFoundError:
        return None
    return _unusable("msoaxon-fast", theirs, "it is now called msoaxon-core")


def _mismatch(version: Callable[[str], str]) -> str | None:
    """Returns what to do if the two packages don't match, or None.

    Ours is the version of the source that runs. Theirs can only come from the
    metadata: the released extensions don't tell the version they were built
    as. They are installed as a whole, so theirs is not out of date.
    """
    try:
        theirs = version("msoaxon-core")
    except importlib.metadata.PackageNotFoundError:
        theirs = "of unknown version"
    if theirs == _version.__version__:
        return None
    return _unusable("msoaxon-core", theirs, "their versions must be equal")


def _unusable(package: str, theirs: str, why: str) -> str:
    """Returns the warning about an installed package that cannot be used."""
    advice = "run `uv sync --extra fast` in the clone (needs cargo)"
    if re.fullmatch(r"[0-9.]+", theirs):
        advice += (
            f", or use the msoaxon that this {package} belongs to: "
            f"`git checkout v{theirs}`, then `uv sync --inexact`"
        )
    return (
        f"msoaxon {_version.__version__} cannot use the installed {package} "
        f'{theirs}: {why}. Running without it, in mode="exact": '
        f"the results are right, but it is slower. To get the fast mode, "
        f"{advice}."
    )


_ext = _import_ext()

MODES = ("fast", "native", "exact")
MODE_ENV = "MSOAXON_MODE"
# the two Rust ports self_check compares with their numpy references:
# multi._rhs (MultiRhs) and two._rhs (TwoCptRhs)
PORTS = ("multi", "two")
_PORT_NAMES = {"multi": "45-compartment", "two": "two-compartment"}

# per process: whether the fast and the native DriftWarning have been issued
# (pool workers inherit the parent's flags, see inherit())
_STATE = {"warned": False, "warned_native": False}

# the mode of a membrane's rest, if set: membrane() takes none, so it follows
# MSOAXON_MODE, which must not reach the self-check of a run given its mode
_REST_MODE: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_REST_MODE", default=None
)

Rhs = Callable[[float, np.ndarray], np.ndarray]


class DriftWarning(UserWarning):
    """The Rust right-hand side is in use (mode="fast" or "native").

    Fast results can differ from the numpy reference (mode="exact") in the
    last bits on hardware where the two use different maths libraries;
    native results, from another integrator, within the solver tolerance.
    Silence it with warnings.filterwarnings("ignore",
    category=msoaxon.DriftWarning).
    """


def available() -> bool:
    """Returns whether the msoaxon_core extension imported."""
    return _ext is not None


def requested(mode: str | None = None) -> str | None:
    """Returns the mode asked for: `mode`, else MSOAXON_MODE, else None.

    Args:
        mode: The mode passed to mso_axon, or None.

    Returns:
        "fast", "native", "exact" or None (no preference).

    Raises:
        ValueError: For any other value.
    """
    if mode is None:
        mode = os.environ.get(MODE_ENV) or None
    if mode is not None and mode not in MODES:
        raise ValueError(f"mode must be one of {MODES} or None, got {mode!r}")
    return mode


def effective(mode: str | None) -> str:
    """Returns the mode a run will use, without warning.

    For cache keys: what mso_axon will run, not what was asked for, so a
    result cached under one MSOAXON_MODE never serves another.

    Args:
        mode: The mode passed to mso_axon, or None.

    Returns:
        "fast" when asked for and the extension imports; "native" when
        nothing or "native" is asked for and it imports; else "exact".
    """
    want = requested(mode)
    if want == "exact" or _ext is None:
        return "exact"
    return "fast" if want == "fast" else "native"


def resolve(mode: str | None) -> str:
    """Returns the mode one run uses, warning if "fast"/"native" can't run.

    Args:
        mode: The mode passed to mso_axon, or None.

    Returns:
        "fast", "native" or "exact".
    """
    got = effective(mode)
    want = requested(mode)
    if got == "exact" and want in ("fast", "native"):
        warnings.warn(
            f'mode="{want}" asked for, but the msoaxon-core extension is '
            "not installed or cannot be used (uv sync --extra fast); running "
            'mode="exact"',
            stacklevel=3,
        )
    return got


def _epsg(tau: tuple[float, float]) -> tuple[float, float, float]:
    """Returns synaptic.epsg_unitary's (1 / peak, decay, rise) for `tau`."""
    if tau == synaptic.EPSG_TAU:
        return 1 / 0.21317, 0.18, 0.1
    rise, decay = tau
    t_peak = np.log(decay / rise) * rise * decay / (decay - rise)
    peak = np.exp(-t_peak / decay) - np.exp(-t_peak / rise)
    return float(1 / peak), float(decay), float(rise)


def _f64(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


# The numbers inside constants.py's gating functions are literals there, so
# they are repeated here once, grouped by the function each belongs to; the
# Rust side (rust/src/lib.rs, `Gating`) has none of its own. A name is the
# function's and the number's role in it, the signs are as the function
# writes them. Changing a literal in constants.py means changing it here;
# the bitwise tests (tests/test_fast.py) fail if the two disagree. The
# values the module does name (the reversal potentials in multi, the Q10
# factors in constants) are read when a run is built, see _gating().
_GATING = {
    # na_open: g * m**4 * (0.993 h + 0.007)
    "na_open_h": 0.993,
    "na_open_floor": 0.007,
    # minf: 1 / (1 + exp((V + 46) / -11))
    "minf_v": 46.0,
    "minf_k": -11.0,
    # taum: (0.141 + -0.0826 / (1 + exp((-20.5 - V) / 10.8))) / 3
    "taum_a": 0.141,
    "taum_b": -0.0826,
    "taum_v": -20.5,
    "taum_k": 10.8,
    "taum_div": 3.0,
    # hinf: 1 / (1 + exp((V + vhalf) / 7.77)); vhalf is Membrane.na_vhalf
    "hinf_k": 7.77,
    # tauh: (4 + -3.74 / (1 + exp((-40.6 - V) / 5.05))) / 3
    "tauh_a": 4.0,
    "tauh_b": -3.74,
    "tauh_v": -40.6,
    "tauh_k": 5.05,
    "tauh_div": 3.0,
    # pinf: 1 / (1 + exp(-(V + 23) / 6))
    "pinf_v": 23.0,
    "pinf_k": 6.0,
    # p_open: p^power (1 or 2)
    "kht_power": 1.0,
    # taup: _P_TEMP * (100 / (4 exp((V + 60) / 32) + 5 exp(-(V + 60) / 22))
    # + 5); both 60s are one value here
    "taup_num": 100.0,
    "taup_a": 4.0,
    "taup_ka": 32.0,
    "taup_b": 5.0,
    "taup_kb": 22.0,
    "taup_v": 60.0,
    "taup_c": 5.0,
    # winf: 1 / (1 + exp((V + 57.34) / -11.7))
    "winf_v": 57.34,
    "winf_k": -11.7,
    # tauw: 21.5 / (6 exp((V + 60) / 7) + 24 exp(-(V + 60) / 50.6)) + 0.35;
    # both 60s are one value here
    "tauw_num": 21.5,
    "tauw_a": 6.0,
    "tauw_ka": 7.0,
    "tauw_b": 24.0,
    "tauw_kb": 50.6,
    "tauw_v": 60.0,
    "tauw_c": 0.35,
    # zinf: (1 - 0.27) / (1 + exp((V + 67) / 6.16)) + 0.27
    "zinf_floor": 0.27,
    "zinf_v": 67.0,
    "zinf_k": 6.16,
    # tauz: 170 / (5 exp((V + 60) / 10) + exp(-(V + 70) / 8)) + 10.7
    "tauz_num": 170.0,
    "tauz_a": 5.0,
    "tauz_va": 60.0,
    "tauz_ka": 10.0,
    "tauz_vb": 70.0,
    "tauz_kb": 8.0,
    "tauz_c": 10.7,
    # ainf: 1 / (1 + exp(0.1 (V + 80.4)))
    "ainf_k": 0.1,
    "ainf_v": 80.4,
    # taua: _A_TEMP * (79 + 417 exp(-(V + 61.5)**2 / 800))
    "taua_c": 79.0,
    "taua_a": 417.0,
    "taua_v": 61.5,
    "taua_k": 800.0,
    # uinf: 1 / (1 + exp(-(V + 30) / 9)) (M-type K, #85)
    "uinf_v": 30.0,
    "uinf_k": 9.0,
    # tauu: _U_TEMP (0.36) * (d / (0.001 x (2 - d))), x = |V + 30|,
    # d = -expm1(-x / 9); _U_TEMP / (2 0.001 9) at x = 0
    "tauu_r": 0.001,
    "tauu_v": 30.0,
    "tauu_k": 9.0,
}


def _gating(mem: 'multi.Membrane | None' = None) -> dict[str, float]:
    """Returns every constant the Rust right-hand side takes from Python.

    Read when a run is built, not at import, so a change to multi's
    reversal potentials or constants' Q10 factors reaches the Rust side
    exactly as it reaches multi._rhs.

    The membrane's Na activation, h and rate settings (multi.membrane's
    na_act_*, ih_* and temperature knobs) are numbers `Gating` already
    takes, so they reach the Rust side with no code of its own, in the
    same float order as constants.py's functions: q multiplies taum's and
    tauh's divisor and divides taup's and taua's temperature factor and
    tauw's and tauz's numerator and constant, and divides tauu's
    temperature factor (x / 1.0 == x, so the default changes no bit).

    Args:
        mem: The channel overrides; None: the defaults.

    Returns:
        name -> value, the names of `Gating` in rust/src/lib.rs.
    """
    multi = importlib.import_module("msoaxon.multi")
    gating = {
        "v_na": float(multi.V_NA),
        "v_k": float(multi.V_K),
        "v_h": float(multi.V_H),
        "taup_temp": float(constants._P_TEMP),
        "taua_temp": float(constants._A_TEMP),
        "tauu_temp": float(constants._U_TEMP),
        **_GATING,
    }
    if mem is None:
        return gating
    _set_fits(gating, mem)
    if mem.fits.e_h is not None:
        gating["v_h"] = mem.fits.e_h
    q, qa = float(mem.rate), float(mem.ih_rate)
    gating["minf_v"] = float(mem.na_act_vhalf)
    gating["minf_k"] = float(mem.na_act_k)
    # taum and tauh divide by 3 q, taup and taua multiply by temp / q
    # (a name missing from _GATING is left for the Rust constructor to name)
    for name in ("taum_div", "tauh_div"):
        if name in gating:
            gating[name] *= q
    gating["taup_temp"] /= q
    gating["taua_temp"] /= qa
    gating["tauu_temp"] /= q
    for name in ("tauw_num", "tauw_c", "tauz_num", "tauz_c"):
        if name in gating:
            gating[name] /= q
    return gating


def _set_fits(
    gating: dict[str, float], cell: 'multi.Membrane | two.TwoCptParams'
) -> None:
    """Writes cell's h and KHT fits over the defaults in gating (#246).

    The fit's numbers only where they are not the default, so _GATING stays
    what a default run sends.
    """
    gating["ainf_v"] = float(cell.ih_vhalf)
    fits, default = cell.fits, constants.GATE_FITS
    if fits.ih_k != default.ih_k:
        gating["ainf_k"] = fits.ih_k
    if fits.ih_tau != default.ih_tau:
        names = ("taua_c", "taua_a", "taua_v", "taua_k")
        gating.update(zip(names, fits.ih_tau, strict=True))
    for name, fit in (("pinf_v", "kht_vhalf"), ("pinf_k", "kht_k")):
        if getattr(fits, fit) != getattr(default, fit):
            gating[name] = getattr(fits, fit)
    if fits.kht_power != default.kht_power:
        gating["kht_power"] = fits.kht_power
    if fits.kht_tau:  # tau * (0 / (...) + 1), constants.taup's constant
        gating.update(taup_temp=fits.kht_tau, taup_num=0.0, taup_c=1.0)


def _axon_h(
    curve: tuple[float, float] | None,
) -> dict[str, tuple[int, float, float]]:
    """Returns the axon's own h curve for the Rust side, or nothing (#246).

    Args:
        curve: GateFits.ih_axon.

    Returns:
        {"axon_h": (multi.N, constants.ainf's vhalf, its k)}: the axon is
        compartments 1 to N - 1, 0-based.
    """
    if curve is None:
        return {}
    n = importlib.import_module("msoaxon.multi").N
    return {"axon_h": (n, -curve[0], 1.0 / curve[1])}


def _two_gate(
    two_gate: constants.TwoGateH | None, q: float = 1.0
) -> dict[str, tuple[object, ...]]:
    """Returns Rust's two_gate_h keyword (#248): none for one h gate."""
    if two_gate is None:
        return {}
    share, *taus = two_gate
    taus = [(tau.num / q, *tau[1:]) for tau in taus]
    return {"two_gate_h": (share, *taus)}


def build(
    stim_type: str,
    s: _common.Stimulus,
    input_node: int,
    active: tuple[bool, ...],
    mem: 'multi.Membrane',
    morph: 'multi.Morphology',
    input_node2: int | None = None,
) -> Rhs:
    """Builds the Rust right-hand side for one run.

    The arguments are multi._rhs's; every per-run constant is copied into
    the Rust object once, here.

    Args:
        stim_type: The stimulus name, or "none".
        s: The stimulus settings (_common.stimulus); for "Events" its
            event table (s.events) goes to Rust whole.
        input_node: Where the stimulus enters, 1-indexed.
        active: Which gates (m, h, p, w, z, a) evolve.
        mem: Channel overrides (multi.membrane()).
        morph: The morphology.
        input_node2: The second input site, for "EPSGbilateral".

    Returns:
        f(t, x) -> dx/dt, bit for bit multi._rhs on darwin-arm64.
    """
    if not _STATE["warned"]:
        _STATE["warned"] = True
        _warn_drift()
    return _build(stim_type, s, input_node, active, mem, morph, input_node2)


def backend(mode: str | None = None) -> str:
    """Returns whose right-hand side a mode uses: "rust" or "numpy".

    For the caches of what quiet() and quiet_two() compute. "fast" and
    "native" share the crate's.

    Args:
        mode: As for effective(); None follows _REST_MODE first.
    """
    mode = _REST_MODE.get() if mode is None else mode
    return "numpy" if effective(mode) == "exact" else "rust"


def quiet(
    mem: 'multi.Membrane', morph: 'multi.Morphology'
) -> Callable[[np.ndarray], np.ndarray] | None:
    """The Rust right-hand side with no input, for the rest of a membrane.

    multi.membrane() solves the rest and tests its stability before any run
    has a mode, so this follows MSOAXON_MODE alone, and it does not issue the
    DriftWarning: the run does.

    Args:
        mem: The membrane, or what _solve_rest stands in for it.
        morph: The morphology.

    Returns:
        f(x) -> dx/dt with every gate evolving, or None where the mode is
        "exact" or the extension is missing.
    """
    if backend() == "numpy":
        return None
    s = _common.stimulus("none", 0.0, 0.0, 0.0, 1.0, synaptic.SynParams())
    rhs = _build("none", s, 1, (True,) * 6, mem, morph)
    return functools.partial(rhs, 0.0)


def quiet_two(
    params: 'two.TwoCptParams', mode: str | None = None
) -> Callable[[np.ndarray], np.ndarray] | None:
    """As quiet(), for two_cpt's right-hand side.

    two_cpt tests the rest of each run, so it passes the run's mode; None
    follows MSOAXON_MODE.
    """
    if backend(mode) == "numpy":
        return None
    s = _common.stimulus("none", 0.0, 0.0, 0.0, 1.0, synaptic.SynParams())
    return functools.partial(_build_two("none", s, params), 0.0)


def build_native(
    stim_type: str,
    s: _common.Stimulus,
    input_node: int,
    active: tuple[bool, ...],
    mem: 'multi.Membrane',
    morph: 'multi.Morphology',
    input_node2: int | None = None,
) -> 'Native':
    """Builds the Rust right-hand side and integrator for one run.

    As build(), for mode="native"; the first call in a process issues the
    native DriftWarning.

    Returns:
        A Native: callable as f(t, x), and solving whole segments in Rust.
    """
    if not _STATE["warned_native"]:
        _STATE["warned_native"] = True
        _warn_native()
    return Native(
        _build(stim_type, s, input_node, active, mem, morph, input_node2)
    )


class Native:
    """A Rust right-hand side whose segments its Rust integrator solves.

    _solve.integrate hands its segments to run_segments() whenever the
    right-hand side has one, and _solve._segment one segment (the quiet
    prefix) to segment(), instead of calling scipy; called as f(t, x) it is the
    plain Rust right-hand side (the settled stop's dv, direct callers).
    The integrator (diffsol's BDF with the run's Jacobian pattern) is
    built on the first segment and reused for every later one.
    """

    def __init__(self, rhs: Rhs) -> None:
        """Wraps `rhs`, an msoaxon_core.MultiRhs or TwoCptRhs."""
        self._rhs = rhs
        self._integrator = None

    def __call__(self, t: float, x: np.ndarray) -> np.ndarray:
        """Returns dx/dt at (t, x), the Rust right-hand side."""
        return self._rhs(t, x)

    def segment(
        self,
        a: float,
        b: float,
        y: np.ndarray,
        rtol: float,
        atol: float,
        max_step: float,
        events: object = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """Solves [a, b] from y in Rust; _solve._segment's contract.

        Args:
            a: Segment start [ms].
            b: Segment end [ms].
            y: The state at a.
            rtol: Relative tolerance.
            atol: Absolute tolerance.
            max_step: Largest step [ms].
            events: None, or one or a list of _solve.spike_event /
                settled_event closures (read through their `spec`).

        Returns:
            (t, y, stopped): t from a (y included) to b or the event, y
            shaped (n_states, len(t)) like solve_ivp's, stopped whether
            an event fired.

        Raises:
            ValueError: For an event without a `spec`.
            RuntimeError: If diffsol fails on the segment (or building
                its problem, on the first), as _solve._segment raises
                for scipy's BDF; the message keeps diffsol's.
        """
        t, ys, stopped = self._run([a, b], y, rtol, atol, max_step, events)
        return t, ys.T, stopped

    def decide_segments(
        self,
        edges: list[float],
        y: np.ndarray,
        rtol: float,
        atol: float,
        max_step: float,
        events: object,
    ) -> tuple[bool, float, float]:
        """run_segments(), read out in Rust as _solve.spike_decision reads.

        Returns (spiked, peak, t_last) for the spike event in `events`,
        with edges[-1] as t_end; no trajectory crosses the binding.

        Raises:
            As run_segments().
        """
        return self._run(
            edges, y, rtol, atol, max_step, events, "decide_segments"
        )

    def search(
        self,
        edges: list[float],
        y: np.ndarray,
        rtol: float,
        atol: float,
        max_step: float,
        events: object,
        prefix_peak: float,
        quiet: tuple['Native', np.ndarray] | None = None,
    ) -> 'NativeSearch':
        """This run's searches, every probe in Rust.

        Each probe is decide_segments() with the amplitude (or an EPSG
        pair's delay or onsets) changed, its peak folded with prefix_peak
        (the quiet prefix's, or -inf). quiet is the run's stimulus-free
        right-hand side and initial state, for probes that move the quiet
        prefix (NativeSearch.pair_trials), or None.

        Returns:
            A NativeSearch.
        """
        spike, settled = _specs(events)
        it = self._integrator_for(edges[:2])
        y = np.ascontiguousarray(y, dtype=np.float64)
        edges = [float(e) for e in edges]
        search = NativeSearch(
            it,
            y,
            edges,
            (float(rtol), float(atol), float(max_step)),
            spike,
            settled,
            float(prefix_peak),
        )
        if quiet is not None:
            rhs, y0 = quiet
            search.quiet = (
                rhs._integrator_for([0.0, edges[0]]),
                np.ascontiguousarray(y0, dtype=np.float64),
            )
        return search

    def event_trials(
        self,
        y0: np.ndarray,
        t_end: float,
        rtol: float,
        atol: float,
        max_step: float,
        events: object,
        quiet: tuple[Hashable, 'Native'],
    ) -> Callable[[bool, list[tuple]], list[tuple[bool, float]]]:
        """This "Events" run's trials, each in Rust with its own events.

        Returns:
            f(settled, tables): for each table (synaptic.event_arrays'
            values), decide_segments()'s (spiked, t_last) on this run with
            those events, and its edges, quiet prefix (quiet's, keyed as
            quiet_prefix() keys it) and settled stop (if settled) rebuilt
            as _solve does (msoaxon_core.Integrator.event_trials).
        """
        return functools.partial(
            self._integrator_for([0.0, t_end]).event_trials,
            quiet[1]._integrator_for([0.0, t_end]),
            pickle.dumps(quiet[0], protocol=5),
            np.ascontiguousarray(y0, dtype=np.float64),
            *(float(x) for x in (t_end, rtol, atol, max_step)),
            _specs(events)[0],
        )

    def quiet_prefix(
        self,
        key: Hashable,
        b: float,
        y0: np.ndarray,
        rtol: float,
        atol: float,
        max_step: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """_solve._quiet_prefix in Rust: [0, b] from y0, cached there.

        The process's native cache (msoaxon_core.Integrator.quiet_prefix)
        is keyed as _quiet_prefix's dict, with `key` pickled: equal bytes
        for the same settings, and never for different ones.

        Returns:
            (t, y), y shaped (n_states, len(t)) like solve_ivp's.

        Raises:
            RuntimeError: If diffsol fails, as segment() does.
        """
        t, ys, _ = self._integrator_for([0.0, b]).quiet_prefix(
            pickle.dumps(key, protocol=5),
            np.ascontiguousarray(y0, dtype=np.float64),
            float(b),
            float(rtol),
            float(atol),
            float(max_step),
        )
        return t, ys.T

    def run_segments(
        self,
        edges: list[float],
        y: np.ndarray,
        rtol: float,
        atol: float,
        max_step: float,
        events: object = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """_solve.integrate's loop over the segments, in one Rust call.

        Solves each segment between consecutive edges (two or more), the
        first from y and each later one from the last state of the one
        before, until edges[-1] or an event; see
        msoaxon_core.Integrator.run_segments. segment() is one of them.

        Returns:
            (t, y, stopped): t from edges[0] (y included), each later
            segment's duplicated start dropped; y shaped (len(t),
            n_states), unlike segment()'s.

        Raises:
            ValueError: For an event without a `spec`, or fewer than two
                edges.
            RuntimeError: If diffsol fails on a segment (or building its
                problem, on the first), naming the segment, as
                _solve._segment raises for scipy's BDF; the message keeps
                diffsol's.
        """
        return self._run(edges, y, rtol, atol, max_step, events)

    def _run(
        self,
        edges: list[float],
        y: np.ndarray,
        rtol: float,
        atol: float,
        max_step: float,
        events: object,
        method: str = "run_segments",
    ) -> object:
        """run_segments(), which segment() and decide_segments() call too.

        Names for one body, so a spy on one sees only its callers; `method`
        is the msoaxon_core.Integrator method that solves.
        """
        spike, settled = _specs(events)
        return getattr(self._integrator_for(edges[:2]), method)(
            np.ascontiguousarray(y, dtype=np.float64),
            [float(e) for e in edges],
            float(rtol),
            float(atol),
            float(max_step),
            spike,
            settled,
        )

    def _integrator_for(self, first: list[float]) -> object:
        """The Rust integrator, built on first use.

        Args:
            first: The first segment's edges, for the error message.

        Raises:
            RuntimeError: If diffsol fails to build the problem, a solver
                failure like one during the run; a check of ours stays
                ValueError.
        """
        if self._integrator is None:
            try:
                self._integrator = self._rhs.integrator()
            except ValueError as e:
                if not str(e).startswith("diffsol:"):
                    raise
                a, b = float(first[0]), float(first[-1])  # as Rust prints them
                raise RuntimeError(
                    f"integration failed on [{a}, {b}]: {e}"
                ) from e
        return self._integrator


class NativeSearch:
    """A run's searches, every probe in Rust (Native.search).

    Called as (guess, ceiling, rel_tol), it is _bisect.smallest_crossing
    over the run's amplitude; halving() is threshold._search over it, and
    delay() coincidence.window's search over an EPSG pair's delay. Each
    raises as _bisect's searches do, and as run_segments() for a failed
    run.
    """

    def __init__(
        self,
        it: object,
        y: np.ndarray,
        edges: list[float],
        tols: tuple[float, float, float],
        spike: tuple,
        settled: tuple | None,
        prefix_peak: float,
    ) -> None:
        """Holds the integrator and the run (from y at edges[0]) to search."""
        self._it, self._y, self._edges = it, y, edges
        self._tols, self._spike, self._settled = tols, spike, settled
        self._prefix_peak = prefix_peak
        # (stimulus-free integrator, initial state), for pair_trials
        self.quiet: tuple[object, np.ndarray] | None = None

    def __call__(
        self,
        guess: float,
        ceiling: float,
        rel_tol: float,
        *,
        descent: float = 1.25,
        scan: bool = False,
    ) -> float:
        """The smallest amplitude that spikes, or inf.

        msoaxon_core.Integrator.smallest_crossing; descent as in
        _bisect.smallest_crossing. With scan it is _bisect.lowest_crossing,
        which has no descent.

        Raises:
            RuntimeError: With scan, if the installed extension was built
                before it had one (#305); other searches still run.
        """
        kw = {"scan": True} if scan else {"descent": float(descent)}
        try:
            return self._it.smallest_crossing(
                self._y,
                self._edges,
                *self._tols,
                self._spike,
                self._settled,
                self._prefix_peak,
                float(guess),
                float(ceiling),
                float(rel_tol),
                **kw,
            )
        except TypeError as e:
            if not scan or "scan" not in str(e):
                raise
            raise RuntimeError(
                "the installed msoaxon-core extension is older than this "
                "msoaxon and cannot search a train's threshold; rebuild it "
                "(uv sync --extra fast --reinstall-package msoaxon-core)"
            ) from e

    def hold(self, n: int) -> 'NativeSearch':
        """Keeps the run's first n events at their peaks; returns self.

        The amplitude then scales only the later events, as an event
        source run with I = 1 scales only some (an "Events" run;
        msoaxon_core.Integrator.hold_events).
        """
        self._it.hold_events(int(n))
        return self

    def halving(self, max_i: float, zoom: float) -> float:
        """BinarySearch.m's search over this run's amplitude.

        threshold._search over the run's yes/no
        (msoaxon_core.Integrator.halving).

        Returns:
            The last amplitude tested.
        """
        return self._it.halving(
            self._y,
            self._edges,
            *self._tols,
            self._spike,
            self._settled,
            float(max_i),
            float(zoom),
        )

    def delay(
        self,
        start: float,
        epsg_tau: tuple[float, float],
        max_delay: float,
        delay_tol: float,
    ) -> tuple[float, float] | None:
        """The delay where an EPSG pair at this amplitude stops spiking.

        The run must be the pair at delay 0 (its settled stop then ends
        soonest); each probe moves the second EPSG to start + delay and
        rebuilds the run's edges and settled stop as _solve does
        (msoaxon_core.Integrator.delay_crossing).

        Returns:
            None if the run at max_delay spiked, else the final
            (x_no, x_yes) bracket of _bisect.crossing from (max_delay, 0)
            to delay_tol, the max_delay run's peak its first point.
        """
        return self._it.delay_crossing(
            self._y,
            (self._edges[0], self._edges[-1]),
            *self._tols,
            self._spike,
            self._settled is not None,
            float(start),
            (float(epsg_tau[0]), float(epsg_tau[1])),
            self._prefix_peak,
            float(max_delay),
            float(delay_tol),
        )

    def pair_trials(
        self,
        epsg_tau: tuple[float, float],
        trials: list[tuple[float, float, float]],
        settled: bool,
    ) -> list[tuple[bool, float]]:
        """(spiked, t_last) of an EPSG pair, per (amp, t1, t2) trial.

        The run must be an EPSG pair with a quiet prefix. Each trial sets
        the amplitude and the onsets (min and max of t1, t2, as
        coincidence._trial passes them) and rebuilds the run's edges,
        quiet prefix (solved, not cached) and settled stop as _solve does
        (msoaxon_core.Integrator.pair_trials): settled is the caller's
        stop_when_settled, which each trial applies when its own input
        ends before t_end (this run's settled stop is not used).
        """
        if self.quiet is None:
            raise ValueError("pair_trials needs a run with a quiet prefix")
        quiet, y0 = self.quiet
        return self._it.pair_trials(
            y0,
            self._edges[-1],
            *self._tols,
            self._spike,
            bool(settled),
            (float(epsg_tau[0]), float(epsg_tau[1])),
            [(float(a), float(t1), float(t2)) for a, t1, t2 in trials],
            quiet,
        )


def _specs(events: object) -> tuple[tuple | None, tuple | None]:
    """The Rust (spike, settled) specs of _solve's stop events.

    Args:
        events: None, or one or a list of _solve.spike_event /
            settled_event closures (read through their `spec`).

    Raises:
        ValueError: For an event without a `spec`.
    """
    spike = settled = None
    if events is not None and not isinstance(events, list | tuple):
        events = [events]
    for event in events or ():
        spec = getattr(event, "spec", None)
        if spec is None:
            raise ValueError(
                'mode="native" runs only _solve.spike_event and '
                f"settled_event, got {event!r}"
            )
        if spec[0] == "spike":
            spike = (int(spec[1]), float(spec[2]))
        else:
            settled = (float(spec[1]), int(spec[2]), float(spec[3]))
    return spike, settled


def _build(
    stim_type: str,
    s: _common.Stimulus,
    input_node: int,
    active: tuple[bool, ...],
    mem: 'multi.Membrane',
    morph: 'multi.Morphology',
    input_node2: int | None = None,
) -> Rhs:
    """build() without the first-use DriftWarning."""
    stim = {
        "stim_type": stim_type,
        "start": float(s.start),
        "stop": float(s.stop),
        "amp": float(s.I),
        "k": input_node - 1,
        "k2": (input_node2 or 1) - 1,
        "epsg": _epsg(tuple(s.epsg_tau)),
    }
    if stim_type == "sine":
        stim["f"] = float(s.f)
    if stim_type in ("Synaptic", "SynapticPair"):
        stim.update(
            t_syn=_f64(s.t_syn),
            g_syn=_f64(s.g_syn),
            vsyn=float(s.VsynE),
            diff=float(s.diff),
        )
    if stim_type == "Events":
        # "amp" is the run's I, which scales every event's peak
        stim.update(
            {
                f"ev_{name}": (
                    np.asarray(a, dtype=np.int64) if name == "k" else _f64(a)
                )
                for name, a in s.events.items()
            }
        )
    return _ext.MultiRhs(
        g_na=_f64(mem.g_na),
        g_kht=_f64(morph.g_kht),
        g_klt=_f64(mem.g_klt),
        g_h=_f64(morph.g_h),
        g_lk=_f64(morph.g_lk),
        vlk=_f64(mem.vlk),
        na_vhalf=_f64(mem.na_vhalf),
        cap=_f64(morph.cap),
        sa=_f64(morph.sa),
        g_ax=_f64(morph.g_ax),
        parent=np.asarray(morph.parent, dtype=np.int64),
        child=np.asarray(morph.child, dtype=np.int64),
        active=tuple(bool(a) for a in active),
        gating=_gating(mem),
        g_m=None if mem.g_m is None else _f64(mem.g_m),
        **_two_gate(mem.fits.two_gate, float(mem.ih_rate)),
        **_axon_h(mem.fits.ih_axon),
        **stim,
    )


def build_two(
    stim_type: str, s: _common.Stimulus, params: 'two.TwoCptParams'
) -> Rhs:
    """Builds the Rust right-hand side of one two_cpt run.

    As build(), for two._rhs; the first call in a process (of either
    model) issues the fast DriftWarning.

    Args:
        stim_type: The stimulus name, or "none".
        s: The stimulus settings (_common.stimulus).
        params: The parameters (two.get_params).

    Returns:
        f(t, x) -> dx/dt, bit for bit two._rhs on darwin-arm64.
    """
    if not _STATE["warned"]:
        _STATE["warned"] = True
        _warn_drift()
    return _build_two(stim_type, s, params)


def build_two_native(
    stim_type: str, s: _common.Stimulus, params: 'two.TwoCptParams'
) -> 'Native':
    """As build_two(), for mode="native" (see build_native)."""
    if not _STATE["warned_native"]:
        _STATE["warned_native"] = True
        _warn_native()
    return Native(_build_two(stim_type, s, params))


def _build_two(
    stim_type: str, s: _common.Stimulus, params: 'two.TwoCptParams'
) -> Rhs:
    """build_two() without the first-use DriftWarning.

    Every parameter goes over as resolved by two.get_params (so the
    'Active-sodium' spelling and the frozen KLT inactivation arrive as
    values), with the stimulus fields two.applied_current reads.
    """
    rise, decay = s.epsg_tau
    stim = {
        "stim_type": stim_type,
        "start": float(s.start),
        "stop": float(s.stop),
        "amp": float(s.I),
        "t_end": float(s.t_end),
        "epsg": (float(s.inv_peak), float(decay), float(rise)),
    }
    if stim_type == "sine" and s.two_pi_f is None:
        raise TypeError("a sine input needs SynParams.f, not None")
    for name in ("slope", "t_top", "two_pi_f"):
        if getattr(s, name) is not None:
            stim[name] = float(getattr(s, name))
    if stim_type in ("Synaptic", "SynapticPair"):
        stim.update(
            t_syn=_f64(s.t_syn),
            g_syn=_f64(s.g_syn),
            vsyn=float(s.VsynE),
            diff=float(s.diff),
        )
    if stim_type == "Events":
        stim.update(
            {
                f"ev_{name}": (
                    np.asarray(a, dtype=np.int64) if name == "k" else _f64(a)
                )
                for name, a in s.events.items()
            }
        )
    gating = _gating()
    _set_fits(gating, params)
    numbers = dataclasses.asdict(params)
    numbers.pop("ih_two_gate", None)  # two.TwoGateParams: a keyword instead
    return _ext.TwoCptRhs(
        params={k: float(v) for k, v in numbers.items()},
        gating=gating,
        **_two_gate(params.ih_two_gate),
        **stim,
    )


def self_check(
    n_states: int = 8, port: str | None = None
) -> tuple[int, int, float]:
    """Compares the Rust and numpy right-hand sides on fixed states.

    Each port is sampled on three configurations, `n_states` seeded random
    states per configuration, while the input is on. The 45-compartment
    port: the chain with an EPSG pair, active-full; a rebalanced membrane
    with a step; the dendrites with bilateral EPSGs. The two-compartment
    port: node 3 with an EPSG pair into the soma; node 5 with a step into
    the axon on Goldwyn et al 2019's calibration; node 4 with KLT replaced
    by a leak and two "Events".

    Args:
        n_states: States per configuration.
        port: "multi" (multi._rhs against MultiRhs), "two" (two._rhs
            against TwoCptRhs), or None for both, their counts summed and
            the worst difference over both.

    Returns:
        (states that differ in any bit, states compared, largest relative
        difference).

    Raises:
        ValueError: For a port that is not in PORTS or None.
    """
    if port is None:
        results = [self_check(n_states, p) for p in PORTS]
        return (
            sum(differ for differ, _, _ in results),
            sum(total for _, total, _ in results),
            max(worst for _, _, worst in results),
        )
    if port not in PORTS:
        raise ValueError(f"port must be one of {PORTS} or None, got {port!r}")
    check = _check_multi if port == "multi" else _check_two
    return _compare(check(n_states))


def _compare(
    pairs: 'Iterable[tuple[np.ndarray, np.ndarray]]',
) -> tuple[int, int, float]:
    """Counts the (Rust, numpy) right-hand sides in `pairs` that differ.

    Returns:
        self_check's (differ, total, worst).
    """
    differ, total, worst = 0, 0, 0.0
    for got, want in pairs:
        total += 1
        if not np.array_equal(got, want):
            differ += 1
            scale = np.maximum(np.abs(want), np.finfo(float).tiny)
            worst = max(worst, float(np.max(np.abs(got - want) / scale)))
    return differ, total, worst


def _check_two(n_states: int) -> 'Iterator[tuple[np.ndarray, np.ndarray]]':
    """Yields (TwoCptRhs, two._rhs) at self_check's two-compartment states."""
    two = importlib.import_module("msoaxon.two")
    common = importlib.import_module("msoaxon._common")
    rng = np.random.default_rng(20261108)
    goldwyn = {k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"}
    events = (synaptic.Event(5.0, 1, 60.0), synaptic.Event(5.2, 3, 40.0))
    # (stimulus, start, stop, I, SynParams keywords), (v0, node, input
    # node, model type, get_params keywords)
    configs = (
        (
            ("EPSGpair", 5.0, 5.2, 100.0, {}),
            (-68.0, 3, 1, "active-full", {}),
        ),
        (
            ("step", 5.0, 10.0, 3000.0, {}),
            (two.GOLDWYN_2019["v0"], 5, 3, "active-full", goldwyn),
        ),
        (
            ("Events", 0.0, 0.0, 1.0, {"events": events}),
            (-68.0, 4, 1, "active-KLT+H", {"klt_to_leak": "slope"}),
        ),
    )
    for (stim, start, stop, amp, syn_kw), (v0, node, k, mt, kw) in configs:
        syn = synaptic.SynParams(t_end=20.0, **syn_kw)
        s = common.stimulus(stim, start, stop, amp, 20.0, syn)
        params = two.get_params(v0, node, k, mt, **kw)
        fast = _build_two(stim, s, params)
        for _ in range(n_states):
            t = float(rng.uniform(5.0, 6.0))
            x = np.concatenate([rng.uniform(-90.0, 30.0, 2), rng.random(9)])
            yield fast(t, x), np.array(two._rhs(t, x, params, stim, s))


def _check_multi(
    n_states: int,
) -> 'Iterator[tuple[np.ndarray, np.ndarray]]':
    """Yields (MultiRhs, multi._rhs) at self_check's 45-compartment states."""
    multi = importlib.import_module("msoaxon.multi")
    common = importlib.import_module("msoaxon._common")
    rng = np.random.default_rng(20261012)
    syn = synaptic.SynParams()
    dend = multi.with_dendrites()
    token = _REST_MODE.set("native")  # on the crate, as the run checked
    try:
        rebalanced = multi.membrane(
            -68.0, soma_klt_scale=3, rebalance_rest=True
        )
    finally:
        _REST_MODE.reset(token)
    configs = (
        ("EPSGpair", multi.membrane(-68.0), multi.LUMPED, 1, None),
        (
            "step",
            rebalanced,
            multi.LUMPED,
            1,
            None,
        ),
        (
            "EPSGbilateral",
            multi.membrane(-68.0, morph=dend),
            dend,
            int(dend.lateral[2]),
            int(dend.medial[2]),
        ),
    )
    active = (True,) * 6
    for stim, mem, morph, k, k2 in configs:
        s = common.stimulus(stim, 5.0, 5.2, 60.0, 20.0, syn)
        fast = _build(stim, s, k, active, mem, morph, k2)
        for _ in range(n_states):
            t = float(rng.uniform(5.0, 6.0))
            x = np.concatenate(
                [rng.uniform(-90.0, 30.0, morph.n), rng.random(6 * morph.n)]
            )
            yield (
                fast(t, x),
                multi._rhs(t, x, stim, s, k, active, mem, morph, k2),
            )


def _warn_drift() -> None:
    """Runs self_check() per port and issues the DriftWarning with it.

    The verdict names the port that drifted (#168): a two_cpt run's
    first-run warning used to report on the 45-compartment port alone.
    """
    results = {port: self_check(port=port) for port in PORTS}
    drifted = [
        f"the {_PORT_NAMES[port]} port differs from the numpy reference in "
        f"{differ} of {total} self-check states (largest relative "
        f"difference {worst:.1e})"
        for port, (differ, total, worst) in results.items()
        if differ
    ]
    if not drifted:
        counts = ", ".join(
            f"{total} states of the {_PORT_NAMES[port]} model"
            for port, (_, total, _) in results.items()
        )
        verdict = (
            f"on this machine both ports are bit-identical to the numpy "
            f"reference (self-check: {counts})"
        )
    else:
        verdict = "on this machine " + " and ".join(drifted)
        for port, (differ, total, _) in results.items():
            if not differ:
                verdict += (
                    f"; the {_PORT_NAMES[port]} port is bit-identical "
                    f"({total} states)"
                )
    warnings.warn(
        f'msoaxon is running its Rust right-hand side (mode="fast", under '
        f"scipy's BDF; the default is mode=\"native\"); "
        f"{verdict}. Results may differ from the numpy reference in the "
        f'last bits on other hardware. Pass mode="exact" (or set '
        f"{MODE_ENV}=exact) to run the reference; silence this with "
        f'warnings.filterwarnings("ignore", category=msoaxon.DriftWarning).',
        DriftWarning,
        stacklevel=4,
    )


def _warn_native() -> None:
    """Issues the native DriftWarning."""
    warnings.warn(
        'msoaxon is running its Rust BDF integrator (mode="native", the '
        "default when the msoaxon-core extension is installed): diffsol's "
        "BDF over the Rust right-hand side, in place of scipy's. Results "
        "agree with the numpy reference within the solver tolerance, not "
        "bit for bit: the steps, and so the last digits and event times, "
        'are its own. Pass mode="fast" (the same right-hand side) or '
        f'mode="exact" (the numpy reference), or set {MODE_ENV}, for '
        "scipy's BDF; silence this with "
        'warnings.filterwarnings("ignore", category=msoaxon.DriftWarning).',
        DriftWarning,
        stacklevel=4,
    )


def parent_state() -> tuple[str | None, tuple[bool, bool]]:
    """Returns what pool workers inherit: MSOAXON_MODE and the warned flags.

    Returns:
        (MSOAXON_MODE or None, (fast warned, native warned)).
    """
    return os.environ.get(MODE_ENV), (
        _STATE["warned"],
        _STATE["warned_native"],
    )


def inherit(env_mode: str | None, warned: bool | tuple[bool, bool]) -> None:
    """Pool-worker initializer: adopts the parent's parent_state().

    A forkserver worker forks from a server started with the environment
    of the pool's first use, so a later MSOAXON_MODE would not reach it
    otherwise. A parent that already issued the DriftWarning spares its
    workers from repeating it.

    Args:
        env_mode: The parent's MSOAXON_MODE (None if unset).
        warned: Whether the parent issued the fast and the native
            DriftWarning, as parent_state() pairs them; a bool is the
            fast one alone.
    """
    if env_mode is None:
        os.environ.pop(MODE_ENV, None)
    else:
        os.environ[MODE_ENV] = env_mode
    fast, native = warned if isinstance(warned, tuple) else (warned, False)
    _STATE["warned"] = _STATE["warned"] or fast
    _STATE["warned_native"] = _STATE["warned_native"] or native
