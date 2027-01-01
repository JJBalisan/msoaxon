"""The Rust right-hand sides of both models, and their integrator.

`msoaxon_core` (rust/, the package msoaxon-core) holds both models' equations,
in the floating-point order of the numpy model in tests/reference, and
integrates them with a Rust BDF (diffsol), so no Python is in the time loop
(Native). msoaxon requires it at its own version: without it `import msoaxon`
fails and says how to repair that (_import_ext).

It is the only mode (#321): _checks.check_environment refuses an
MSOAXON_MODE that asks for another.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/BinarySearch.m
(the other MATLAB files: the same address with their name)
"""

import dataclasses
import functools
import importlib
import importlib.metadata
import inspect
import pathlib
import pickle
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _solve,
    _version,
    _watch,
    constants,
    synaptic,
)

if TYPE_CHECKING:  # multi and two import this module
    from msoaxon import multi, two


RELEASES = "https://github.com/JJBalisan/msoaxon/releases"

# What this package expects of msoaxon_core, as a number: a version covers
# many states of the source. Raise it here and in rust/src/lib.rs (INTERFACE)
# when the two must change together, or a build from before is used unnoticed
_INTERFACE = 3


def _import_ext(
    import_module: Callable[[str], object] = importlib.import_module,
    version: Callable[[str], str] = importlib.metadata.version,
) -> object:
    """Imports msoaxon_core, which msoaxon needs (#321).

    An extension of another version than msoaxon is refused: the two exchange
    the model's constants by name, so it fails or, worse, could give wrong
    results (#325).

    Args:
        import_module: The importer (a parameter for the tests).
        version: Returns an installed package's version (likewise).

    Returns:
        The module.

    Raises:
        ImportError: It is missing, does not load (a wheel built for another
            Python or architecture, a missing symbol), has another version
            or is another build of this one (_INTERFACE); the message says
            which, and the command that repairs it.
    """
    try:
        ext = import_module("msoaxon_core")
    except ImportError as e:
        _checks.let_handlers_pass()
        if isinstance(e, ModuleNotFoundError) and e.name == "msoaxon_core":
            raise _import_error(_missing(version)) from e
        raise _import_error(
            f"cannot load the installed msoaxon-core ({e})"
        ) from e
    # Ours is the version of the source that runs, theirs the one the loaded
    # module was built as. The metadata only tells what is installed now: a
    # Python that stays open keeps the module it loaded before an update.
    ours = _version.__version__
    theirs = getattr(ext, "__version__", None)
    installed = _installed("msoaxon-core", version)
    if theirs == ours and installed in (ours, None):
        if getattr(ext, "INTERFACE", None) == _INTERFACE:
            return ext
        raise _import_error(
            f"cannot use the msoaxon-core {theirs} that is loaded: it was "
            "built from other source of the same version. Restart Python "
            "after the repair"
        )
    if installed != ours:
        raise _import_error(
            "cannot use the installed msoaxon-core "
            f"{installed or theirs or 'of unknown version'}: "
            "their versions must be equal"
        )
    built = theirs or "a version it does not tell, so an older one"
    raise _import_error(
        f"cannot use the msoaxon-core that is loaded, built as {built}, "
        f"although {ours} is installed. Restart Python: it keeps what it "
        "loaded before an update. If the error stays, the installed files are "
        "not of one version"
    )


def _installed(package: str, version: Callable[[str], str]) -> str | None:
    """Returns the package's version, or None if it is not installed."""
    try:
        return version(package)
    except importlib.metadata.PackageNotFoundError:
        _checks.let_handlers_pass()
        return None


def _missing(version: Callable[[str], str]) -> str:
    """Returns the problem when there is no msoaxon_core.

    Up to 1.14.0 the package was called msoaxon-fast (#321).
    """
    old = _installed("msoaxon-fast", version)
    if old is None:
        return "needs its compiled part, msoaxon-core, which is not installed"
    return (
        f"cannot use the installed msoaxon-fast {old}: "
        "it is now called msoaxon-core"
    )


def _import_error(problem: str) -> ImportError:
    """Returns the error for a problem, with the one command that repairs it."""
    ours = _version.__version__
    if (pathlib.Path(__file__).parents[1] / "rust" / "Cargo.toml").exists():
        repair = (
            "In this clone, run `uv sync --reinstall-package msoaxon-core` "
            "(it compiles, which needs Rust: https://rustup.rs)."
        )
    else:
        repair = (
            f"Run `uv pip install --reinstall msoaxon-core=={ours}` (without "
            "uv: `pip install --force-reinstall ...`). If it is not found, run "
            "`uv pip install --reinstall <wheel>` with the msoaxon_core wheel "
            f"of release {ours} for your computer, from {RELEASES}"
        )
    return ImportError(f"msoaxon {ours} {problem}. {repair}")


_ext = _import_ext()
# Any call with an array makes the Rust part load NumPy's C interface, once in
# a process. Here, so that it is done when msoaxon is imported and not in the
# first run (#585). msoaxon_core's own import does not: it needs no NumPy.
_ext.interp(np.zeros(1), np.zeros(1), 0.0)

_Got = TypeVar("_Got")


def _solver(
    call: Callable[..., _Got],
    *args: object,
    own: _bisect.Own | None = None,
    **kw: object,
) -> _Got:
    """Calls into the Rust solver, and claims a failure of it for `own`.

    Own.claim takes only what the extension marked as the solver's: a
    signal's handler can raise any class here. Argument conversions happen
    before this call, so failures there do not belong to this search.
    """
    try:
        return call(*args, **kw)
    except _ext.SolverError as e:
        _checks.let_handlers_pass()
        if own is not None:
            own.claim(e)
        raise


def _plain(call: Callable[..., _Got], /, *args: object, **kw: object) -> _Got:
    """Calls `call`, a failure of the solver raised as a plain RuntimeError.

    For the calls whose error reaches the user as it is: trials and
    searches. The others go through _common.integrate, which makes a
    RuntimeError of its own. A traceback and a failed row of batch() show
    the class, and SolverError is for msoaxon's own code (#343).
    """
    try:
        return call(*args, **kw)
    except _ext.SolverError as e:
        _checks.let_handlers_pass()
        if not _bisect.raised_by_solver(e):
            raise  # a signal handler's
        plain = RuntimeError(*e.args)
        # the solver's mark, its search, the amplitude and any notes
        vars(plain).update(vars(e))
    # out here, so that SolverError does not become its __context__
    raise plain


Rhs = Callable[[float, np.ndarray], np.ndarray]


def _epsg(tau: tuple[float, float]) -> tuple[float, float, float]:
    """Returns synaptic.epsg_unitary's (1 / peak, decay, rise) for `tau`."""
    if tau == synaptic.EPSG_TAU:
        return 1 / 0.21317, 0.18, 0.1
    rise, decay = tau
    return synaptic._inv_peak(tau), float(decay), float(rise)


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
    reversal potentials, constants' Q10 factors or the slope of constants'
    Na inactivation (NA_H_SLOPE, #A1) reaches the Rust side.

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
        # constants.hinf's slope, which the Python side reads at each call
        "hinf_k": float(constants.NA_H_SLOPE),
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


def _two_gating(params: 'two.TwoCptParams') -> dict[str, float]:
    """As _gating(), with the h and KHT fits of a two_cpt run."""
    gating = _gating()
    _set_fits(gating, params)
    return gating


def _prefix_key(key: Hashable, gating: dict[str, float]) -> bytes:
    """A quiet prefix's key for msoaxon_core's cache.

    Pickled: equal bytes for the same settings, and never for different
    ones. `key` names the cell. `gating` is what _gating() gave the prefix's
    own equations, not read again: a constant may have changed since (#321).
    """
    return pickle.dumps((key, tuple(gating.items())), protocol=5)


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
    curve: tuple[float, float] | None, morph: 'multi.Morphology'
) -> dict[str, tuple[int, float, float]]:
    """Returns the axon's own h curve for the Rust side, or nothing (#246).

    Args:
        curve: GateFits.ih_axon.
        morph: The run's morphology: the axon is its own (#648).

    Returns:
        {"axon_h": (stop, constants.ainf's vhalf, its k)}: the axon is
        compartments 1 to stop - 1, 0-based (multi._axon_stop).

    Raises:
        ValueError: If a dendrite is numbered before the axon's end.
    """
    if curve is None:
        return {}
    stop = importlib.import_module("msoaxon.multi")._axon_stop(morph)
    return {"axon_h": (stop, -curve[0], 1.0 / curve[1])}


def _two_gate(
    two_gate: constants.TwoGateH | None, q: float = 1.0
) -> dict[str, tuple[object, ...]]:
    """Returns Rust's two_gate_h keyword (#248): none for one h gate."""
    if two_gate is None:
        return {}
    share, *taus = two_gate
    taus = [(tau.num / q, *tau[1:]) for tau in taus]
    return {"two_gate_h": (share, *taus)}


def quiet(
    mem: 'multi.Membrane', morph: 'multi.Morphology'
) -> Callable[[np.ndarray], np.ndarray]:
    """The Rust right-hand side with no input, for the rest of a membrane.

    Args:
        mem: The membrane, or what _solve_rest stands in for it.
        morph: The morphology.

    Returns:
        f(x) -> dx/dt with every gate evolving.
    """
    s = _common.stimulus("none", 0.0, 0.0, 0.0, 1.0, synaptic.SynParams())
    rhs = _build("none", s, 1, (True,) * 6, mem, morph)
    return functools.partial(rhs, 0.0)


def quiet_two(
    params: 'two.TwoCptParams',
) -> Callable[[np.ndarray], np.ndarray]:
    """As quiet(), for two_cpt's right-hand side."""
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
    whole: bool = False,
) -> 'Native':
    """Builds the Rust right-hand side and integrator for one run.

    Args:
        stim_type: The stimulus name, or "none".
        s: The stimulus settings (_common.stimulus); for "Events" its
            event table (s.events) goes to Rust whole.
        input_node: Where the stimulus enters, 1-indexed ("Events"
            ignore it).
        active: Which gates (m, h, p, w, z, a) evolve.
        mem: Channel overrides (multi.membrane()).
        morph: The morphology.
        input_node2: The second input site, for "EPSGbilateral".
        whole: Whether a current or a Synaptic conductance enters
            input_node whole (multi.mso_axon).

    Returns:
        A Native: callable as f(t, x), and solving whole segments in Rust.
    """
    gating = _gating(mem)
    rhs = _build(
        stim_type,
        s,
        input_node,
        active,
        mem,
        morph,
        input_node2,
        gating,
        whole,
    )
    return Native(rhs, gating)


class Native:
    """A Rust right-hand side whose segments its Rust integrator solves.

    _solve.integrate hands its segments to run_segments() and the quiet
    prefix to quiet_prefix(); called as f(t, x) it is the plain Rust
    right-hand side.
    The integrator (diffsol's BDF with the run's Jacobian pattern) is
    built on the first segment and reused for every later one.
    """

    def __init__(
        self, rhs: Rhs, gating: dict[str, float] | None = None
    ) -> None:
        """Wraps `rhs`, an msoaxon_core.MultiRhs or TwoCptRhs.

        Args:
            rhs: The right-hand side.
            gating: The constants it was built with, for _prefix_key();
                None: those of now.
        """
        self._rhs = rhs
        self._gating = _gating() if gating is None else gating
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
        """Solves [a, b] from y: run_segments() for one segment.

        Args:
            a: Segment start [ms].
            b: Segment end [ms].
            y: The state at a.
            rtol: Relative tolerance.
            atol: Absolute tolerance.
            max_step: Largest step [ms].
            events: None, or one or a list of _solve.spike_event's and
                settled_event's.

        Returns:
            (t, y, stopped): t from a (y included) to b or the event, y
            shaped (n_states, len(t)) like solve_ivp's, stopped whether
            an event fired.

        Raises:
            ValueError: For anything else as an event.
            RuntimeError: If diffsol fails on the segment (or building
                its problem, on the first); the message keeps diffsol's.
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
        own: _bisect.Own | None = None,
    ) -> tuple[bool, float, float]:
        """run_segments(), read out in Rust as _solve.spike_decision reads.

        Returns (spiked, peak, t_last) for the spike event in `events`,
        with edges[-1] as t_end; no trajectory crosses the binding. `own`:
        the search this run is a probe of (_solver).

        Raises:
            As run_segments().
        """
        return self._run(
            edges, y, rtol, atol, max_step, events, "decide_segments", own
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
        own: _bisect.Own | None = None,
    ) -> 'NativeSearch':
        """This run's searches, every probe in Rust.

        Each probe is decide_segments() with the amplitude (or an EPSG
        pair's delay or onsets) changed, its peak folded with prefix_peak
        (the quiet prefix's, or -inf). quiet is the run's stimulus-free
        right-hand side and initial state, for probes that move the quiet
        prefix (NativeSearch.pair_trials), or None. `own`: the search
        that ends at its own solver failure, if this is its search.

        Returns:
            A NativeSearch.
        """
        spike, settled = _specs(events)
        it = self._integrator_for(edges[:2], own)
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
                rhs._integrator_for([0.0, edges[0]], own),
                np.ascontiguousarray(y0, dtype=np.float64),
            )
        search.own = own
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
            _plain,
            self._integrator_for([0.0, t_end]).event_trials,
            quiet[1]._integrator_for([0.0, t_end]),
            _prefix_key(quiet[0], quiet[1]._gating),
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
        own: _bisect.Own | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """The solution on [0, b] from y0, with no stimulus.

        Computed once per (key, y0, b, tolerances) and process, in
        msoaxon_core's own cache (Integrator.quiet_prefix). `key` goes
        there by way of _prefix_key().

        Returns:
            (t, y), y shaped (n_states, len(t)) like solve_ivp's.

        Raises:
            RuntimeError: If diffsol fails, as segment() does.
        """
        t, ys, _ = _solver(
            self._integrator_for([0.0, b], own).quiet_prefix,
            _prefix_key(key, self._gating),
            np.ascontiguousarray(y0, dtype=np.float64),
            float(b),
            float(rtol),
            float(atol),
            float(max_step),
            own=own,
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
        own: _bisect.Own | None = None,
    ) -> tuple[np.ndarray, np.ndarray, bool]:
        """_solve.integrate's loop over the segments, in one Rust call.

        Solves each segment between consecutive edges (two or more), the
        first from y and each later one from the last state of the one
        before, until edges[-1] or an event; see
        msoaxon_core.Integrator.run_segments. segment() is one of them.
        `own`: as for decide_segments().

        Returns:
            (t, y, stopped): t from edges[0] (y included), each later
            segment's duplicated start dropped; y shaped (len(t),
            n_states), unlike segment()'s.

        Raises:
            ValueError: For an event that is not one of _solve's, or fewer
                than two edges.
            RuntimeError: If diffsol fails on a segment (or building its
                problem, on the first), naming the segment; the message
                keeps diffsol's.
        """
        return self._run(
            edges, y, rtol, atol, max_step, events, "run_segments", own
        )

    def _run(
        self,
        edges: list[float],
        y: np.ndarray,
        rtol: float,
        atol: float,
        max_step: float,
        events: object,
        method: str = "run_segments",
        own: _bisect.Own | None = None,
    ) -> object:
        """run_segments(), which segment() and decide_segments() call too.

        Names for one body, so a spy on one sees only its callers; `method`
        is the msoaxon_core.Integrator method that solves.
        """
        spike, settled = _specs(events)
        return _solver(
            getattr(self._integrator_for(edges[:2], own), method),
            np.ascontiguousarray(y, dtype=np.float64),
            [float(e) for e in edges],
            float(rtol),
            float(atol),
            float(max_step),
            spike,
            settled,
            own=own,
        )

    def _integrator_for(
        self, first: list[float], own: _bisect.Own | None = None
    ) -> object:
        """The Rust integrator, built on first use.

        Args:
            first: The first segment's edges, for the error message.
            own: The search whose run this is, which a failure to build
                the problem is then claimed for (_solver).

        Raises:
            RuntimeError: If diffsol fails to build the problem, a solver
                failure like one during the run; a check of ours stays
                ValueError.
        """
        if self._integrator is None:
            try:
                self._integrator = self._rhs.integrator()
            except _ext.SolverBuildError as e:
                _checks.let_handlers_pass()
                if _bisect.marked(e, _ext.SolverBuildError) is not True:
                    raise  # a signal handler's
                a, b = float(first[0]), float(first[-1])  # as Rust prints them
                failed = _ext.SolverError(
                    f"integration failed on [{a}, {b}]: {e}"
                )
                failed.from_solver = vars(e).pop("from_solver")
                if own is not None:
                    own.claim(failed)
                raise failed from e
        return self._integrator


@functools.lru_cache(maxsize=4)
def _can_scan(integrator: type) -> bool:
    """Whether the extension's searches take `scan` (#305).

    Asked before the call: a TypeError of the call may be a caller's.
    """
    return "scan" in inspect.signature(integrator.smallest_crossing).parameters


class NativeSearch:
    """A run's searches, every probe in Rust (Native.search).

    Called as (guess, ceiling, rel_tol), it is _bisect.smallest_crossing
    over the run's amplitude; halving() is threshold._search over it, and
    delay() coincidence.coincidence_window's search over an EPSG pair's delay.
    Each raises as _bisect's searches do, and as run_segments() for a failed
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
        # the search that ends at its own solver failure, if this is its
        # search (Native.search's own)
        self.own: _bisect.Own | None = None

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
        if scan and not _can_scan(type(self._it)):
            raise RuntimeError(
                "the installed msoaxon-core extension is older than this "
                "msoaxon and cannot search a train's threshold; rebuild it "
                "(uv sync --reinstall-package msoaxon-core)"
            )
        kw = {"scan": True} if scan else {"descent": float(descent)}
        # converted once, before the call: what Rust gets is what is kept
        guess, ceiling, rel_tol = float(guess), float(ceiling), float(rel_tol)
        own = self.own
        if own is not None:
            own.native = _bisect.Held(rel_tol, self._spike[1])
            if own.quiet:  # the run with no input is known (#477)
                kw["quiet"] = True
        try:
            found = _plain(
                _solver,
                self._it.smallest_crossing,
                self._y,
                self._edges,
                *self._tols,
                self._spike,
                self._settled,
                self._prefix_peak,
                guess,
                ceiling,
                rel_tol,
                own=own,
                **kw,
            )
            if own is not None and not guess > ceiling:  # else no run at all
                own.quiet = True
            return found
        except RuntimeError as e:
            _checks.let_handlers_pass()
            # Rust makes that run right after the one at the guess
            first = min(max(guess, _bisect.LEAST), _bisect.MOST)
            if (
                own is not None
                and own.failed(e)  # before anything of `e` is read
                and getattr(e, "amplitude", None) not in (None, 0, first)
            ):
                own.quiet = True
            raise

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
        return _plain(
            _solver,
            self._it.halving,
            self._y,
            self._edges,
            *self._tols,
            self._spike,
            self._settled,
            float(max_i),
            float(zoom),
            own=self.own,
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
        return _plain(
            _solver,
            self._it.delay_crossing,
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
        return _plain(
            _solver,
            self._it.pair_trials,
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
    """The Rust (spike, settled) arguments of _solve's stop events.

    Args:
        events: None, or one or a list of _solve.spike_event's and
            settled_event's.

    Raises:
        ValueError: For anything else.
    """
    spike = settled = None
    if events is None:
        events = []
    for event in events if isinstance(events, list) else [events]:
        if isinstance(event, _solve.Spike):
            spike = (int(event.axon_col), float(event.factor))
            if isinstance(event, _solve.BaseStop):  # the pair, and its base
                spike = (*spike, float(event.base))
        elif isinstance(event, _solve.SettledStop):
            settled = (
                float(event.t_off),
                int(event.axon_col),
                float(event.below),
            )
        else:
            raise ValueError(
                "a run stops only on _solve.spike_event and settled_event, "
                f"got {event!r}"
            )
    return spike, settled


def stimulus(
    stim_type: str,
    s: _common.Stimulus,
    input_node: int,
    input_node2: int | None = None,
    whole: bool = False,
) -> dict[str, object]:
    """Returns a stimulus as the keywords of MultiRhs and GeneralRhs."""
    stim = {
        "stim_type": stim_type,
        "start": float(s.start),
        "stop": float(s.stop),
        "amp": float(s.I),
        "k": input_node - 1,
        "k2": (input_node2 or 1) - 1,
        "whole": whole,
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
        # "amp" is the run's amp, which scales every event's peak
        stim.update(
            {
                f"ev_{name}": (
                    np.asarray(a, dtype=np.int64) if name == "k" else _f64(a)
                )
                for name, a in s.events.items()
            }
        )
    return stim


def _build(
    stim_type: str,
    s: _common.Stimulus,
    input_node: int,
    active: tuple[bool, ...],
    mem: 'multi.Membrane',
    morph: 'multi.Morphology',
    input_node2: int | None = None,
    gating: dict[str, float] | None = None,
    whole: bool = False,
) -> Rhs:
    """The right-hand side alone: f(t, x) -> dx/dt, for one run.

    The arguments are build_native()'s; every per-run constant is copied into
    the Rust object once, here. `gating` is _gating(mem)'s, None: read here.
    """
    _checks.check_environment()
    stim = stimulus(stim_type, s, input_node, input_node2, whole)
    return _ext.MultiRhs(
        g_na=_f64(mem.g_na),
        g_kht=_f64(mem.g_kht),
        g_klt=_f64(mem.g_klt),
        g_h=_f64(mem.g_h),
        g_lk=_f64(mem.g_lk),
        vlk=_f64(mem.vlk),
        na_vhalf=_f64(mem.na_vhalf),
        cap=_f64(mem.cap),
        sa=_f64(morph.sa),
        g_ax=_f64(morph.g_ax),
        parent=np.asarray(morph.parent, dtype=np.int64),
        child=np.asarray(morph.child, dtype=np.int64),
        active=tuple(bool(a) for a in active),
        gating=_gating(mem) if gating is None else gating,
        g_m=None if mem.g_m is None else _f64(mem.g_m),
        **_two_gate(mem.fits.two_gate, float(mem.ih_rate)),
        **_axon_h(mem.fits.ih_axon, morph),
        **stim,
    )


def build_two_native(
    stim_type: str, s: _common.Stimulus, params: 'two.TwoCptParams'
) -> 'Native':
    """As build_native(), for one two_cpt run.

    Args:
        stim_type: The stimulus name, or "none".
        s: The stimulus settings (_common.stimulus).
        params: The parameters (two.get_params).
    """
    gating = _two_gating(params)
    return Native(_build_two(stim_type, s, params, gating), gating)


def _build_two(
    stim_type: str,
    s: _common.Stimulus,
    params: 'two.TwoCptParams',
    gating: dict[str, float] | None = None,
) -> Rhs:
    """As _build(), for one two_cpt run.

    Every parameter goes over as resolved by two.get_params (so the
    'Active-sodium' spelling and the frozen KLT inactivation arrive as
    values), with the stimulus fields two.applied_current reads.
    """
    _checks.check_environment()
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
        raise TypeError("a sine input needs SynParams.sine_freq, not None")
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
    if gating is None:
        gating = _two_gating(params)
    numbers = dataclasses.asdict(params)
    numbers.pop("ih_two_gate", None)  # two.TwoGateParams: a keyword instead
    return _ext.TwoCptRhs(
        params={k: float(v) for k, v in numbers.items()},
        gating=gating,
        **_two_gate(params.ih_two_gate),
        **stim,
    )


_watch.watch(__name__)  # caches are keyed by its constants (_watch.key)
