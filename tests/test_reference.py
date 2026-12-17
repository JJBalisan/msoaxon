"""Native mode against the small reference in tests/reference (#28).

The rates of change, the rests with their leaks, and the eigenvalues have to
be identical (JJ, 17 Dec 2026); a trace, a threshold and a spike's time have
the approved tolerances of docs/design/rust-port.md. The reference itself has
to be mode="exact" to the last bit for as long as that exists; on macOS its
runs have those tolerances too, see REPEATS.

On Linux x86_64 numpy's AVX-512 functions round differently from the C
library that the crate uses. There the "identical" tests need them off, for
the whole process:

    NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR" \
        uv run pytest tests/test_reference.py -k identical
"""

import ast
import contextlib
import dataclasses
import functools
import inspect
import json
import os
import pathlib
import platform
import sys
import types

import numpy as np
import pytest
import test_parity
from numpy._core._multiarray_umath import __cpu_features__ as cpu
from reference import cases, inputs, solve
from reference.cases import CASES, T_END
from reference.sites import spike_sites
from test_initiation import SAME_BITS

import msoaxon
from msoaxon import (
    _common,
    _fast,
    coincidence,
    constants,
    initiation,
    models,
    multi,
    synaptic,
    two,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore::msoaxon.multi.UnstableRestWarning"
)
HERE = pathlib.Path(__file__).parent / "reference"
# One number per case, taken from mode="exact" on 17 Dec 2026. Again, in tests/:
#   python -c "import test_reference as t; t.pin()"
PINNED = json.loads((HERE / "pinned.json").read_text(encoding="utf-8"))
TRACE = test_parity.TOLERANCES["P1"]  # mV
THRESHOLD = test_parity.TOLERANCES["P3a"]["rtol"]
CROSSING_MS = 1e-4  # when a spike begins or ends; JJ, 17 Dec 2026

# On an Intel Mac scipy's solver does not repeat itself to the bit: in Apple's
# Accelerate the norm of a vector depends in its last digit on where the vector
# lies in memory, and the solver picks its steps by it. The Rust solver does
REPEATS = sys.platform != "darwin"

NEEDS_EXT = pytest.mark.skipif(
    not _fast.available(), reason="needs the fast extra (msoaxon_fast)"
)
NEEDS_EXACT = pytest.mark.skipif(
    "exact" not in _fast.MODES, reason='mode="exact" is gone'
)
SAME_LIBM = pytest.mark.skipif(
    sys.platform == "linux"
    and platform.machine() == "x86_64"
    and cpu.get("AVX512F", False)
    and "X86_V4" not in os.environ.get("NPY_DISABLE_CPU_FEATURES", ""),
    reason="numpy's AVX-512 is on: see the module docstring",
)


def package_rhs(case, kind, quiet=False):
    """The package's right-hand side of a case: "exact" or "native"."""
    args, cell, run = case.built
    *stim, _, model_type, t_end, _, k, syn = args
    if quiet:
        stim = ["none", 0.0, 0.0, 0.0]
    s = _common.stimulus(*stim, t_end, syn)
    if case.model == "two":
        if kind == "native":
            return _fast._build_two(stim[0], s, cell)
        return lambda t, x: np.array(two._rhs(t, x, cell, stim[0], s))
    active = tuple(map(bool, multi.ACTIVE_GATES[model_type]))
    start = (stim[0], s, k, active, cell, cell.morph, run.get("input_node2"))
    if kind == "native":
        return _fast._build(*start)
    return lambda t, x: multi._rhs(t, x, *start)


def package_run(case, mode):
    args, cell, run = case.built
    if case.model == "two":
        return msoaxon.two_cpt(*args, **case.knobs, **run, mode=mode)
    return msoaxon.mso_axon(*args, mem=cell, **run, mode=mode)


def start(case, quiet=False):
    """The reference's right-hand side and starting state."""
    rhs = case.rhs(quiet)
    return rhs, rhs.start() if case.model == "two" else rhs.start(case.v0)


def points(case):
    """Times and states to compare the rates at.

    At each switch of the input, which is where < and <= differ, and after
    it; at the start, and at made-up states over -90 to 30 mV.
    """
    rhs, x0 = start(case)
    n = 2 if case.model == "two" else case.built[1].morph.n
    i = np.arange(3 * x0.size).reshape(3, -1)
    made = (i * 0.6180339887498949 + 0.1) % 1
    made[:, :n] = -90 + 120 * made[:, :n]
    on = [0.0, *rhs.stimulus.cuts()]
    for at, t in enumerate([*on, *(s + 0.13 for s in on), 5.9, 7.3, 14.9]):
        yield t, made[at % 3]
    yield 5.9, x0


def rates(rhs, case):
    return np.concatenate([rhs(t, x) for t, x in points(case)])


@functools.cache
def package_rates(kind):
    return {k: rates(package_rhs(c, kind), c) for k, c in CASES.items()}


def apart(got, want):
    """{case: the largest difference} wherever the two are not identical."""
    return {
        k: float(np.abs(got[k] - want[k]).max())
        for k in want
        if not np.array_equal(got[k], want[k])
    }


# --- what has to be identical ------------------------------------------------


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("native", marks=[NEEDS_EXT, SAME_LIBM]),
        pytest.param("exact", marks=NEEDS_EXACT),
    ],
)
def test_rates_are_identical(kind):
    here = {k: rates(c.rhs(), c) for k, c in CASES.items()}
    assert apart(package_rates(kind), here) == {}


def rebalanced():
    """The cases with a rebalanced rest that still have their KLT."""
    return {
        k: c
        for k, c in CASES.items()
        if c.knobs.get("rebalance_rest") and "klt_to_leak" not in c.knobs
    }


@SAME_LIBM
def test_rests_are_identical():
    # membrane() solves on the crate in native mode once #28's A4 is in
    wrong = []
    for name, case in rebalanced().items():
        mem = case.built[1]
        V, leak = solve.rest(mem, case.v0, case.knobs.get("axon_rest", -68.0))
        rhs, x0 = start(case, quiet=True)
        same = np.array_equal(x0[: V.size], V) and np.array_equal(mem.vlk, leak)
        same &= np.array_equal(x0[V.size :], np.concatenate(rhs.steady(V)))
        # _REST_RESIDUAL, the largest rate membrane() accepts
        if not same or np.abs(rhs(0.0, x0)).max() > 1e-9:
            wrong.append(name)
    assert wrong == []


@SAME_LIBM
@pytest.mark.parametrize("kind", ["chord", "slope"])
@pytest.mark.parametrize(
    "name", ["multi/-60 mV", "multi/soma klt", "two/default", "two/goldwyn"]
)
def test_klt_to_leak_is_identical(name, kind):
    plain = CASES[name]
    case = dataclasses.replace(plain, knobs=plain.knobs | {"klt_to_leak": kind})
    had, has = plain.built[1], case.built[1]
    rhs, x0 = start(case, quiet=True)
    assert np.abs(rhs(0.0, x0)).max() < 1e-9
    if case.model == "two":  # the leak reverses at rest: only its size changes
        at = kind, np.r_[had.gKLT1, had.gKLT2], had.Vrest, had.EK, had.z_rest
        more, _ = solve.klt_as_leak(*at)
        want = [*(np.r_[had.glk1, had.glk2] + more), had.Elk, 0, 0]
        assert [has.glk1, has.glk2, has.Elk, has.gKLT1, has.gKLT2] == want
        return
    V, leak = solve.rest(had, case.v0)
    assert np.array_equal(x0[: V.size], V)
    assert (np.ptp(V) > 1) == (name == "multi/-60 mV")
    more, e = solve.klt_as_leak(kind, had.g_klt, V)
    total = had.morph.g_lk + more
    assert np.array_equal(has.morph.g_lk, total)
    assert np.array_equal(has.vlk, (had.morph.g_lk * leak + more * e) / total)
    assert not has.g_klt.any()


STABILITY = ("default", "everything", "unstable", "node 5", "-60 mV", "m", "gm")
STABILITY += ("khurana 2011 h", "ko 2016 h", "two h gates, kht and m")


@pytest.mark.parametrize(
    "kind",
    [
        pytest.param("native", marks=[NEEDS_EXT, SAME_LIBM]),
        pytest.param("the package's own", marks=SAME_LIBM),
    ],
)
def test_leading_eigenvalues_are_identical(kind):
    leads = {}
    for name, case in CASES.items():
        if name.split("/")[1] not in STABILITY:
            continue
        rhs, x0 = start(case, quiet=True)
        leads[name] = want = solve.leading_eigenvalue(rhs, x0)
        if kind == "native":
            crate = package_rhs(case, "native", quiet=True)
            got = solve.leading_eigenvalue(crate, x0)
        elif case.model == "two":
            s = _common.stimulus("none", 0, 0, 0, T_END, synaptic.SynParams())
            got = two._leading_eigenvalue(case.built[1], s)
        else:
            J = multi.rest_jacobian(case.built[1])[0]
            got = float(np.linalg.eigvals(J).real.max())
        assert got == want, name
    assert {k for k, v in leads.items() if v > 0} == {
        "multi/unstable",
        "two/unstable",
    }


# --- whole runs --------------------------------------------------------------

# the rest of them run nightly
QUICK = ("default", "step", "noise, twice", "kinetics, reversal, axon")
QUICK += ("stops on the spike", "solver", "active-KHT", "everything")


@NEEDS_EXACT
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            k,
            marks=()
            if k.split("/")[1] in QUICK
            else pytest.mark.exact_equivalence,
        )
        for k in CASES
    ],
)
def test_a_run_is_identical_to_exact_mode(name):
    case = CASES[name]
    runs = case.reference(), package_run(case, "exact")
    if REPEATS:
        for got, want in zip(*runs, strict=True):
            np.testing.assert_array_equal(got, want)
    else:
        compare(case, *runs)


def crossings(t, margin, level):
    """When margin passes level, up and down, on a line between two steps."""
    above = margin >= level
    i = np.flatnonzero(above[:-1] != above[1:])
    part = (level - margin[i]) / (margin[i + 1] - margin[i])
    return t[i] + part * (t[i + 1] - t[i])


def compare(case, got, want):
    """Asserts that two runs (t, x) of a case agree as approved.

    And that neither took a step longer than the case allows.
    """
    (t, x), (s, y) = got, want
    for times in (t, s):  # each rounded, and then their difference
        rounding = 2 * np.spacing(times[-1])
        assert np.diff(times).max() <= case.max_step + rounding
    n, readout, labels = 2, 1, None
    if case.model == "multi":
        labels = case.built[1].morph.labels
        n, readout = len(labels), case.node - 1
    stops = "stop_on_spike" in case.run
    assert abs(t[-1] - s[-1]) <= (CROSSING_MS if stops else 0)
    # between two steps a line is off by more than the tolerance on an
    # upstroke, so both are read at the same times
    at = np.arange(0, min(t[-1], s[-1]), 0.1)
    for c in range(n):
        np.testing.assert_allclose(
            np.interp(at, t, x[:, c]), np.interp(at, s, y[:, c]), **TRACE
        )
    if stops:  # on the crossing itself
        return
    reads = [(lambda x: x[:, readout] - x[:, 0], 10.0)]
    if labels:  # and the last node's spike, as spike_sites finds it
        end = max(i for i, k in enumerate(labels) if k in ("AIS", "node"))
        reads.append((lambda x: x[:, end], y[0, end] + 60.0))
    for read, level in reads:
        a, b = (crossings(t, read(x), level) for t, x in (got, want))
        assert len(a) == len(b)
        np.testing.assert_allclose(a, b, rtol=0, atol=CROSSING_MS)
    if labels:
        found = initiation.spike_sites(t, x, case.built[1].morph)
        sites = spike_sites(s, y, labels)
        assert [f.compartment for f in found] == [c for c, _ in sites]


@NEEDS_EXT
@pytest.mark.parametrize("name", CASES)
def test_native_runs_match(name):
    case = CASES[name]
    compare(case, package_run(case, "native"), case.reference())


@NEEDS_EXT
@pytest.mark.parametrize("name", ["multi/solver", "two/solver"])
def test_the_crates_solver_gets_both_tolerances(name, monkeypatch):
    # the trace hardly shows them, so: what the package hands over, and that
    # each of the two changes the steps
    case, given = CASES[name], []

    def watch(method, first):
        of = getattr(_fast.Native, method)

        def spy(*a):
            given.append(a[first : first + 3])
            return of(*a)

        monkeypatch.setattr(_fast.Native, method, spy)

    watch("_run", 3)
    watch("quiet_prefix", 4)  # up to the input
    t, _ = package_run(case, "native")
    tol, step = case.run["tol"], case.max_step
    assert set(given) == {(tol, tol, step)}
    monkeypatch.undo()
    rhs, x0 = start(case)
    edges = [0.0, *rhs.stimulus.cuts(), T_END]

    def steps(rtol, atol):
        crate = _fast.Native(package_rhs(case, "native"))
        return len(crate.run_segments(edges, x0, rtol, atol, step)[0])

    assert len(t) == steps(tol, tol)
    assert steps(100 * tol, tol) < len(t) > steps(tol, 100 * tol)


def test_the_references_solver_gets_both_tolerances(monkeypatch):
    given, solver = [], solve.integrate.solve_ivp

    def spy(*a, **kw):
        given.append((kw["rtol"], kw["atol"], kw["max_step"]))
        return solver(*a, **kw)

    monkeypatch.setattr(solve.integrate, "solve_ivp", spy)
    for name in ("multi/solver", "two/solver", "two/default"):
        CASES[name].reference()
    assert set(given) == {(1e-10, 1e-10, 0.05), (1e-8, 1e-8, 0.1)}


def same_sites(t, x, morph, monkeypatch):
    """Holds the sites to the package's and returns how many there are.

    Its Python and Rust detectors give the reference's times to the bit where
    scipy's spline is the crate's (test_initiation.SAME_BITS).
    """
    sites = spike_sites(t, x, morph.labels)
    for mode in ["exact"] + ["native"] * _fast.available():
        monkeypatch.setenv(_fast.MODE_ENV, mode)
        found = initiation.spike_sites(t, x, morph)
        assert [f.compartment for f in found] == [c for c, _ in sites]
        np.testing.assert_allclose(
            [f.time for f in found],
            [at for _, at in sites],
            rtol=0,
            atol=0 if SAME_BITS else 1e-9,
        )
    return len(sites)


@NEEDS_EXT
def test_spike_sites_are_identical_on_one_trace(monkeypatch):
    count = 0
    for case in CASES.values():
        if case.model == "two":
            continue
        t, x = package_run(case, "native")
        count += same_sites(t, x, case.built[1].morph, monkeypatch)
    assert count > 30


@pytest.mark.parametrize("gap", [None, 1e-12, 1e-9, 9e-6, 2e-5])
@pytest.mark.parametrize("slope", [0, 16, 100])
def test_spike_sites_are_identical_past_a_straight_rise(
    gap, slope, monkeypatch
):
    # rounding gives the AIS's rise a peak that must not count (#314), above
    # all where two samples are close
    t = np.arange(18) / 32
    if gap is not None:
        t = np.insert(t, [2, 10], t[[1, 9]] + gap)
    x = np.full((len(t), multi.LUMPED.n), -68.0)
    x[:, 2] += slope * t
    for c, t0 in ((4, 0.4375), (-1, 0.5)):
        x[:, c] += 100 / (1 + np.exp(-100 * (t - t0)))
    assert same_sites(t, x, multi.LUMPED, monkeypatch) == 1
    assert spike_sites(t, x, multi.LUMPED.labels)[0][0] == 5


def test_spike_sites_need_a_compartment_that_fires(monkeypatch):
    # the last node reaches the level while its slope still grows
    t = np.arange(11) / 10
    x = np.full((len(t), multi.LUMPED.n), -68.0)
    x[:, -1] += 100 * t * t
    assert same_sites(t, x, multi.LUMPED, monkeypatch) == 0


def test_spike_sites_count_a_close_last_sample(monkeypatch):
    # it is the one above the level, and too close for the splines (#314)
    t = np.r_[np.arange(0, 0.5, 0.002), 0.498 + 5e-6]
    x = np.full((len(t), multi.LUMPED.n), -68.0)
    for c, t0 in ((2, 0.3), (-1, 0.495)):
        x[:, c] += 100 / (1 + np.exp(-100 * (t - t0)))
    x[-1, -1] = -7.9
    assert x[-2, -1] < -8
    assert same_sites(t, x, multi.LUMPED, monkeypatch) == 1


def test_spike_sites_count_a_close_sample_in_a_window(monkeypatch):
    # with the close one the window has three samples, and the spline two (#314)
    t = np.array([0.0, 0.7, 0.75, 0.750005, 0.95, 1.1])
    x = np.full((len(t), multi.LUMPED.n), -68.0)
    x[:, -1] = [-68.0, 22.0, -68.0, -68.0, -8.0, 22.0]
    assert same_sites(t, x, multi.LUMPED, monkeypatch) == 1


@pytest.mark.parametrize("share, at", [(0.4, 0.3), (0.6, 0.42), (1.2, 0.42)])
def test_the_last_rise_half_as_steep_is_the_upstroke(share, at, monkeypatch):
    t = np.arange(0, 1, 0.002)
    x = np.full((len(t), multi.LUMPED.n), -68.0)
    for c, t0, height in ((2, 0.3, 50), (2, 0.42, 50 * share), (-1, 0.5, 100)):
        x[:, c] += height / (1 + np.exp(-100 * (t - t0)))
    assert same_sites(t, x, multi.LUMPED, monkeypatch) == 1
    ((site, time),) = spike_sites(t, x, multi.LUMPED.labels)
    assert (site, time) == (3, pytest.approx(at, abs=1e-3))


@NEEDS_EXT
@pytest.mark.parametrize(
    "name",
    [
        "multi/default",
        "multi/scott 2010 na",
        "multi/-60 mV",
        "two/default",
        "two/everything",
    ],
)
def test_a_threshold_is_the_references_too(name, monkeypatch):
    monkeypatch.setenv(_fast.MODE_ENV, "native")
    case = CASES[name]
    cell = (
        models.Two(v0=case.v0, params=case.knobs)
        if case.model == "two"
        else models.Multi(v0=case.v0, membrane=case.knobs)
    )
    found = coincidence.coincident_threshold(cell, 0.1)
    for size, fires in ((1 + THRESHOLD, True), (1 - THRESHOLD, False)):
        t, _ = dataclasses.replace(
            case,
            stim=("EPSGpair", 5.0, 5.1, found * size),
            run={"stop_on_spike": 10.0},
        ).reference()
        assert (t[-1] < T_END) == fires, size


# --- nothing is left out -----------------------------------------------------


def used(of):
    """Every (keywords, how to take one out) of a function with settings."""
    for case in CASES.values():
        put = functools.partial(dataclasses.replace, case)
        if of is {"two": two.get_params, "multi": multi.membrane}[case.model]:
            yield case.knobs, lambda kw, put=put: put(knobs=kw)
        elif of is synaptic.SynParams:
            yield case.syn, lambda kw, put=put: put(syn=kw)
        elif case.morph and of is getattr(multi, case.morph[0]):
            name = case.morph[0]
            yield (
                case.morph[1],
                lambda kw, put=put, name=name: put(morph=(name, kw)),
            )
        elif of is synaptic.Event:
            events = case.syn.get("events", ())
            for i, e in enumerate(events):
                yield (
                    dataclasses.asdict(e),
                    lambda kw, put=put, es=events, i=i: put(
                        syn={
                            "events": (
                                *es[:i],
                                synaptic.Event(**{"t": 5.5, **kw}),
                                *es[i + 1 :],
                            )
                        }
                    ),
                )


def number(case):
    """One number for a case, which moves with everything that is set."""
    # the root, or the largest rates would hide a small gate's
    every = np.r_[start(case)[1], rates(case.rhs(), case)]
    return float(np.sqrt(np.abs(every)).sum())


@pytest.mark.parametrize(
    "of,no_setting",
    [
        (multi.membrane, {"v0", "morph"}),
        (two.get_params, {"v0", "node", "input_node", "model_type"}),
        (multi.with_dendrites, set()),
        (multi.with_axon, set()),
        (synaptic.SynParams, {"events"}),  # Event's fields, next,
        (synaptic.Event, set()),
    ],
    ids=lambda x: getattr(x, "__name__", ""),
)
def test_every_setting_has_a_case_that_shows_it(of, no_setting):
    # a setting that is new on main fails here, by name
    missing = set(inspect.signature(of).parameters) - no_setting
    for given, without in used(of):
        for key in missing & given.keys():
            rest = {k: v for k, v in given.items() if k != key}
            try:
                less, full = number(without(rest)), number(without(given))
            except ValueError:  # another keyword needs it, or the reference
                continue  # lacks a gate
            if abs(less / full - 1) > 1e-7:
                missing = missing - {key}
    assert missing == set(), (
        f"{of.__name__}: no case in tests/reference/cases.py shows "
        f"{sorted(missing)}; does the reference have it?"
    )


def test_every_stimulus_and_model_type_has_a_case():
    for model, stims in (
        ("multi", multi.MSO_STIM_TYPES),
        ("two", _common.STIM_TYPES),
    ):
        here = [c for c in CASES.values() if c.model == model]
        assert set(stims) - {c.stim[0] for c in here} == set()
        assert set(multi.ACTIVE_GATES) - {c.model_type for c in here} == set()


# Fields that only describe what others hold, or that the package alone needs;
# the Na and KLT densities are the membrane's
DERIVED = {
    "Membrane": {"key", "morph_key"},
    "Morphology": {
        *("key", "chain", "jac", "lateral", "medial", "g_na", "g_klt"),
        "applied",  # the record of which settings the arrays hold (#304)
    },
    "TwoCptParams": {"couple12", "couple21", "gTot1", "gTot2", "tau1", "tau2"},
    "GateFits": set(),
}


def test_the_reference_reads_every_field(monkeypatch):
    # a new field of these classes fails here, by name, until it is read
    read = {k: set() for k in DERIVED}
    for cls in (
        multi.Membrane,
        multi.Morphology,
        two.TwoCptParams,
        constants.GateFits,
    ):

        def get(self, name, seen=read[cls.__name__], get=cls.__getattribute__):
            frame = sys._getframe(1)
            here = pathlib.Path(frame.f_code.co_filename)
            # TwoCptParams.fits reads its fields for the reference
            fits = "fits" in (frame.f_code.co_name, frame.f_back.f_code.co_name)
            if fits or (here.parent == HERE and here.name != "cases.py"):
                seen.add(name)
            return get(self, name)

        monkeypatch.setattr(cls, "__getattribute__", get)
    for case in CASES.values():
        rhs, x0 = start(case)
        with contextlib.suppress(ValueError):  # it lacks a gate: named below
            rhs(5.1, x0)
    for case in (CASES["multi/default"], CASES["multi/everything"]):
        case.rhs().pattern  # noqa: B018
    solve.rest(CASES["multi/default"].built[1], -68.0)
    monkeypatch.undo()
    fields = {
        cls.__name__: {f.name for f in dataclasses.fields(cls)}
        for cls in (multi.Membrane, multi.Morphology, two.TwoCptParams)
    } | {"GateFits": set(constants.GateFits._fields)}
    lacks = {k: fields[k] - read[k] - DERIVED[k] for k in fields}
    assert not any(lacks.values()), f"the reference does not read {lacks}"


def test_the_reference_takes_only_the_noise_table_from_msoaxon():
    allowed = {"numpy", "scipy", "dataclasses", "functools", "reference"}
    for path in HERE.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                assert (
                    name.split(".")[0] in allowed
                    or path.name == "cases.py"
                    or name == "msoaxon.synaptic.synaptic"
                ), (path.name, name)


def pin():
    """Writes pinned.json: exact mode's numbers, which the tests hold equal."""
    for case in CASES.values():
        got = rates(package_rhs(case, "exact"), case)
        assert np.array_equal(got, rates(case.rhs(), case))
    text = json.dumps({k: number(c) for k, c in CASES.items()}, indent=1)
    (HERE / "pinned.json").write_text(text + "\n", encoding="utf-8")


def test_the_numbers_of_every_case_are_as_pinned():
    # What native mode and the reference share (the densities that membrane()
    # computes, get_params, the noise table) can only be wrong in both. For a
    # new case, add the number that it gives.
    got = {k: number(c) for k, c in CASES.items()}
    assert got.keys() == PINNED.keys(), {
        k: v for k, v in got.items() if k not in PINNED
    }
    off = {k: v for k, v in got.items() if abs(v / PINNED[k] - 1) > 1e-9}
    assert off == {}


# --- faults ------------------------------------------------------------------


def far(got, want):
    """Whether two sets of rates are apart by more than any rounding."""
    return any(
        not np.allclose(got[k], want[k], rtol=1e-9, atol=1e-9) for k in want
    )


def other():
    return package_rates("native" if _fast.available() else "exact")


# (file, what is there, what a slip would have made of it)
FAULTS = [
    ("models", "-axial * 1e9", "axial * 1e9"),
    ("models", "+ morph.g_lk * (V - mem.vlk)", "- morph.g_lk * (V - mem.vlk)"),
    ("models", "+ morph.g_lk * (V - mem.vlk)", ""),
    ("models", " + m_type", ""),
    ("models", "(V - E_NA)", "(V - E_NA + 1)"),
    (
        "models",
        "* p_open(p, mem.fits.kht_power) * (V - E_K)",
        "* p * (V - E_K)",
    ),
    ("models", "mem.g_klt * w**4 * z * (V - E_K)", "mem.g_klt * w**4 * z * V"),
    ("models", "mem.g_klt * w**4 * z", "mem.g_klt * z**4 * w"),
    ("models", "+ morph.g_h * a * (V - self.e_h)", ""),
    ("models", "morph.g_h * a * (V - self.e_h)", "morph.g_h * a * (V - E_K)"),
    (
        "models",
        "mem.g_m * more[0] * (V - E_K)",
        "mem.g_m * more[0] * (V - E_H)",
    ),
    (
        "models",
        'MOVES[model_type] + "u" * ("w" in',
        '"u" + MOVES[model_type] * ("w" in',
    ),
    ("models", ' * ("w" in MOVES[model_type])', ""),
    (
        "models",
        ' * ("w" in MOVES[model_type])',
        ' * ("a" in MOVES[model_type])',
    ),
    (
        "models",
        ' * ("w" in MOVES[model_type])',
        ' * ("m" in MOVES[model_type])',
    ),
    *(  # a gate that moves where it should be held
        ("models", "self.moves = MOVES", f"self.moves = {gate!r} + MOVES")
        for gate in "mhpwza"
    ),
    ("models", '"active-KHT": "p"', '"active-KHT": "a"'),
    ("models", '"active-H": "a"', '"active-H": ""'),
    ("models", '"active-KLT": "wz"', '"active-KLT": "w"'),
    ("models", "mem.na_act_vhalf, mem.na_act_k", "46.0, -11.0"),
    ("models", "self.mem.rate, self.mem.ih_rate", "self.mem.rate"),
    ("models", "P.gC * (V1 - V2)", "P.gC * (V2 - V1)"),
    ("models", "-(P.glk1 * (V1 - P.Elk))", "-(P.glk1 * (V1 - P.EK))"),
    ("models", "-(P.glk2 * (V2 - P.Elk))", "-(P.glk1 * (V2 - P.Elk))"),
    ("models", "P.gKLT1 * w1**4 * z", "P.gKLT1 * w2**4 * z"),
    ("models", "(V2 - P.EK) - P.IKLT0_2", "(V2 - P.EK)"),
    ("models", "na_open(m1, h1, P.gNa1)", "na_open(h1, m1, P.gNa1)"),
    ("models", "(V2 - P.ENa) - P.INa0_2", "(V2 - P.ENa) - P.INa0_1"),
    ("models", "P.gh1 * a1", "P.gh1 * a2"),
    ("models", "(V2 - P.Vh)", "(V2 - P.Elk)"),
    ("models", "P.gKHT * p_open(p, P.kht_power)", "P.gKHT * p"),
    ("models", "P.gM1 * x[11]", "P.gM1 * x[12]"),
    ("models", "(V2 - P.EK) - P.IM0_2", "(V2 - P.EK) + P.IM0_2"),
    ("models", "(V2 - P.VK) - P.IKHT0_2", "(V2 - P.VK)"),
    ("models", "P.na_vhalf2", "P.na_vhalf1"),
    (
        "models",
        "[w1, h1, w2, m1, m2, h2, p1, a1, a2]",
        "[w1, h1, w2, m2, m1, h2, p1, a1, a2]",
    ),
    ("inputs", "return -I / soma if on", "return I / soma if on"),
    ("inputs", "k = 0 if self.stim == \"step\" else self.k", "k = self.k"),
    ("inputs", "on = start < t <= stop", "on = start <= t <= stop"),
    ("inputs", "on = start < t <= stop", "on = start < t < stop"),
    ("inputs", "if not RAMP < t <= stop + RAMP", "if not start < t <= stop"),
    ("inputs", "-min(up, I / 1000)", "-up"),
    ("inputs", "-(I * max(wave, 0.0)) / soma", "-(I * wave) / soma"),
    (
        "inputs",
        "i = self.noise(t) * (V - self.syn.VsynE)",
        "i = self.noise(t) * V",
    ),
    ("inputs", "i / soma if on", "i / soma if t > start"),
    (
        "inputs",
        "self.unit(late) / -area if on else 0.0",
        "self.unit(late) / -area",
    ),
    ("inputs", "* both / -area", "* both / -soma"),
    (
        "inputs",
        "late = t - self.start - (at - self.start)",
        "late = t - self.start",
    ),
    ("inputs", "/ sa[self.at]", "/ sa[0]"),
    ("inputs", "(self.e_rev - V)", "(0 - V)"),
    ("inputs", "np.where(soma, V1, V2)", "V1"),
    (
        "inputs",
        "return I if start <= t < stop",
        "return I if start < t <= stop",
    ),
    (
        "inputs",
        "return up * I * late * self.slope",
        "return up * I * t * self.slope",
    ),
    ("inputs", "* I * (t - RAMP) * self.slope", "* I * late * self.slope"),
    ("inputs", "return on * I * max(wave, 0.0)", "return on * I * wave"),
    ("inputs", "self.noise(t, self.t_end)", "self.noise(t)"),
    ("inputs", "* (V1 - self.syn.VsynE)", "* V1"),
    (
        "inputs",
        "return I * (0 - V1) * self.unit(late)",
        "return on * I * (0 - V1) * self.unit(late)",
    ),
    (
        "inputs",
        "return I * (0 - V1) * both",
        "return I * (0 - V1) * self.unit(late)",
    ),
    ("inputs", "(i, 0.0) if into_soma", "(i, 0.0) if True"),
    (
        "inputs",
        "times.append(t + self.syn.diff)",
        "times.append(t - self.syn.diff)",
    ),
    ("gates", "(0.993 * h + 0.007)", "(0.993 * h)"),
    ("gates", "fits.kht_tau / q if fits.kht_tau else ", ""),
    ("gates", "2: p * p", "2: p"),
    ("gates", "b + two_gate[0] * (a - b)", "a + two_gate[0] * (b - a)"),
    (
        "gates",
        "for tau in fits.two_gate[1:]",
        "for tau in fits.two_gate[:0:-1]",
    ),
    ("gates", "np.where(y == 0, 1.0, rise)", "np.where(y == 0, 0.0, rise)"),
    ("gates", "rise + b * np.exp(-(V", "rise + b * np.exp((V"),
    ("gates", "return num / q / (a * ka", "return num / (a * ka"),
    ("models", "else mem.fits.e_h", "else E_H"),
    ("models", "(k > 0) & (k < 45)", "k > 0"),
    ("models", "(k > 0) & (k < 45)", "k < 45"),
    ("models", "gates = (*gates[:5], a, gates[6], a)", ""),
    ("models", "gates[6], a)", "gates[6], gates[7])"),
    ("models", 'self.moves += "b" * ("a" in self.moves)', 'self.moves += "b"'),
    (
        "models",
        '"b" * ("a" in self.moves)',
        '"b" * ("w" in self.moves)',
    ),
    (
        "models",
        '"b" * ("a" in self.moves)',
        '"b" * ("m" in self.moves)',
    ),
    ("models", "a = h_open(a, more[-1], self.two_gate)", "pass"),
    ("models", "zip((a1, a2), x[-2:], strict=True)", "((a1, a1), (a2, a2))"),
    ("models", "[b1, b2] * (self", "[b2, b1] * (self"),
    ("models", "_replace(ih_k=self.P.ih_k2)", "_replace()"),
    ("models", "P.na_vhalf2, P.ih_vhalf2", "P.na_vhalf2, P.ih_vhalf"),
]


@pytest.mark.parametrize("file,right,wrong", FAULTS)
def test_a_fault_is_seen(file, right, wrong, monkeypatch):
    for name in ("gates", "inputs", "models"):
        source = (HERE / f"{name}.py").read_text(encoding="utf-8")
        if name == file:
            assert source.count(right) == 1
            source = source.replace(right, wrong)
        module = types.ModuleType(f"reference.{name}")
        exec(compile(source, f"{name}.py", "exec"), module.__dict__)  # noqa: S102
        monkeypatch.setitem(sys.modules, module.__name__, module)
        for what in ("Input", "Multi", "Two"):
            if getattr(module, what, None):
                monkeypatch.setattr(cases, what, getattr(module, what))
    assert far({k: rates(c.rhs(), c) for k, c in CASES.items()}, other())


@NEEDS_EXT
def test_every_number_the_crate_is_given_matters(monkeypatch):
    # each constant of the gates, off by 1e-6, has to show in the rates
    right, gating = package_rates("native"), _fast._gating
    unseen = []
    for name in gating():
        with monkeypatch.context() as m:
            m.setattr(
                _fast,
                "_gating",
                lambda *a, name=name: (
                    (g := gating(*a)) | {name: g[name] * (1 + 1e-6)}
                ),
            )
            got = (
                (k, rates(package_rhs(c, "native"), c))
                for k, c in CASES.items()
                if name != "kht_power"  # 1 or 2, and refused otherwise
            )
            if not any(far({k: v}, {k: right[k]}) for k, v in got):
                unseen.append(name)
    assert unseen == ["kht_power"]


@NEEDS_EXT
@pytest.mark.parametrize(
    "build,names",
    [
        ("_two_gate", ("multi/two h gates", "dendrites/two h gates")),
        ("_two_gate", ("two/two h gates", "two/two h gates, kht and m")),
        ("_axon_h", ("multi/ko 2016 h",)),
    ],
)
def test_every_number_of_the_h_gates_matters(build, names, monkeypatch):
    # as above; the crate takes these apart from _gating's
    give, unseen = getattr(_fast, build), []
    # the first of the axon's is its length
    for i in range(15) if build == "_two_gate" else (1, 2):

        def slip(*a, i=i):
            ((key, (first, *rest)),) = give(*a).items()
            every = [first, *np.hstack(rest)]
            every[i] *= 1 + 1e-6
            if key == "two_gate_h":
                every[1:] = tuple(every[1:8]), tuple(every[8:])
            return {key: tuple(every)}

        with monkeypatch.context() as m:
            m.setattr(_fast, build, slip)
            got = {
                k: rates(package_rhs(CASES[k], "native"), CASES[k])
                for k in names
            }
        if not apart(got, {k: package_rates("native")[k] for k in names}):
            unseen.append(i)
    assert unseen == []


def test_a_spike_lost_or_late_is_seen():
    case = CASES["multi/default"]
    t, x = case.reference()
    compare(case, (t, x), (t, x))
    quiet = dataclasses.replace(case, stim=("EPSGpair", 5.0, 5.2, 40.0))
    # the last node alone, 2 us late where it falls past the level
    end, at = x[:, 44], crossings(t, x[:, 44], x[0, 44] + 60.0)[-1]
    falls = np.abs(t - at) < 0.03
    slow = x.copy()
    slow[falls, 44] = np.interp(t[falls] - 2e-3, t, end)
    late = np.r_[t[0], t[1:-1] + 2e-4, t[-1]]
    for wrong in (quiet.reference(), (late, x), (t, slow)):
        with pytest.raises(AssertionError):
            compare(case, wrong, (t, x))


def test_the_reference_refuses_an_unknown_stimulus():
    given = inputs.Input("chirp", 5.0, 6.0, 1.0, T_END, synaptic.SynParams())
    with pytest.raises(ValueError, match="no stimulus 'chirp'"):
        given.density(5.5, np.zeros(45), np.ones(45))
    with pytest.raises(ValueError, match="no stimulus 'chirp'"):
        given.currents(5.5, 0.0, 0.0, True)
