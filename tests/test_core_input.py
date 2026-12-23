"""msoaxon_core called directly with bad input (#435).

msoaxon's own functions check their arguments before the extension sees them.
A direct call used to panic (a pyo3 PanicException, which `except Exception`
does not catch), to run without end, or to take a bad value in silence. Each
is a ValueError now, and a trace that initiation.find_spikes cannot copy is a
MemoryError instead of the end of the process.
"""

import dataclasses
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest
import test_fast_arrays

import msoaxon
from msoaxon import _common, _fast, initiation, synaptic, two

pytestmark = [pytest.mark.usefixtures("fresh_quiet_cache")]

nan, inf = float("nan"), float("inf")
EDGES = [0.0, 6.0]
TOLS = {"rtol": 1e-6, "atol": 1e-6, "max_step": 0.5}
SPIKE = (1, 20.0)


def _two_rhs(stim="EPSG", **stim_kw):
    """Returns a TwoCptRhs with an EPSG at 5 ms, and its state at rest."""
    P = two.get_params(-68.0, 3, 1, "active-full")
    if stim_kw:
        rhs = _fast._ext.TwoCptRhs(
            params={k: float(v) for k, v in dataclasses.asdict(P).items()},
            gating=_fast._two_gating(P),
            stim_type=stim,
            **stim_kw,
        )
    else:
        syn = synaptic.SynParams(t_end=8.0)
        s = _common.stimulus(stim, 5.0, 6.0, 30.0, 8.0, syn)
        rhs = _fast._build_two(stim, s, P)
    return rhs, two.initial_state(P)


RHS = {"multi": test_fast_arrays._multi_rhs, "two": _two_rhs}


def _halving(
    it, y0, edges=EDGES, tols=TOLS, spike=SPIKE, max_i=1e4, settled=None
):
    """A halving search from max_i down to steps of 1."""
    stops = {"spike": spike, "settled": settled}
    return it.halving(y0, edges, **tols, **stops, max_i=max_i, zoom=1.0)


def _smallest(it, y0, edges=EDGES, tols=TOLS, ceiling=1e4, **kw):
    """A search from 30 up to the ceiling, to 1%."""
    args = (*tols.values(), SPIKE, None, -inf, 30.0, ceiling, 0.01)
    return it.smallest_crossing(y0, edges, *args, **kw)


@pytest.fixture(params=sorted(RHS))
def run(request):
    """(integrator, y0) of one model, an input from 5 ms."""
    rhs, y0 = RHS[request.param]()
    return rhs.integrator(), y0


# --- the three panics


@pytest.mark.parametrize("xs", [[nan, 1.0, 2.0], [nan, nan, nan], [nan]])
def test_interp_refuses_a_table_that_starts_with_nan(xs):
    ys = np.arange(float(len(xs)))
    with pytest.raises(ValueError, match="^xs must not start with nan$"):
        _fast._ext.interp(np.array(xs), ys, 0.5)


def test_interp_is_numpys_where_it_did_not_panic():
    xs, ys = np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0, 4.0])
    for x in (-1.0, 0.0, 0.25, 1.0, 1.5, 2.0, 3.0):
        assert _fast._ext.interp(xs, ys, x) == np.interp(x, xs, ys, 0.0, 0.0)
    assert np.isnan(_fast._ext.interp(xs, ys, nan))


def test_a_right_hand_side_needs_a_compartment():
    none, edges = np.array([]), np.array([], dtype=np.int64)
    per = ("g_na", "g_kht", "g_klt", "g_h", "g_lk", "vlk", "na_vhalf")
    per += ("cap", "sa", "g_ax")
    with pytest.raises(ValueError, match="^need one compartment or more"):
        _fast._ext.MultiRhs(
            **dict.fromkeys(per, none),
            parent=edges,
            child=edges,
            active=(True,) * 6,
            gating=_fast._gating(),
            stim_type="none",
        )


def test_a_synaptic_table_that_starts_with_nan_is_refused():
    table = {"t_syn": np.array([nan, 1.0, 2.0]), "g_syn": np.ones(3)}
    with pytest.raises(ValueError, match="^t_syn must not start with nan$"):
        _two_rhs("Synaptic", **table, diff=0.0)
    # as it is when the time asked for is a table's first
    rhs, y0 = _two_rhs("Synaptic", t_syn=np.arange(3.0), g_syn=np.ones(3))
    assert np.isfinite(rhs(0.0, y0)).all()


# --- a run without an end


@pytest.mark.parametrize(
    "edges",
    [[0.0, inf], [0.0, nan], [0.0, -inf], [nan, 6.0], [-inf, 6.0]]
    + [[0.0, inf, 6.0], [0.0, 5.0, nan]],
)
def test_an_edge_that_is_not_finite_is_refused(run, edges):
    it, y0 = run
    with pytest.raises(ValueError, match="^every edge must be finite, got"):
        it.run_segments(y0, edges, **TOLS)
    with pytest.raises(ValueError, match="^every edge must be finite, got"):
        it.decide_segments(y0, edges, **TOLS, spike=SPIKE)
    with pytest.raises(ValueError, match="^every edge must be finite, got"):
        _halving(it, y0, edges)
    with pytest.raises(ValueError, match="^every edge must be finite, got"):
        _smallest(it, y0, edges)


@pytest.mark.parametrize("b", [inf, nan, -inf])
def test_a_quiet_prefix_needs_a_finite_end(b):
    rhs, y0 = _two_rhs("none", start=0.0)
    with pytest.raises(ValueError, match="^b must be finite, got"):
        rhs.integrator().quiet_prefix(b"key", y0, b, *TOLS.values())


@pytest.mark.parametrize("t_end", [inf, nan])
def test_trials_need_a_finite_end(t_end):
    pair, y0 = _two_rhs("EPSGpair")
    quiet = _two_rhs("none", start=0.0)[0].integrator()
    with pytest.raises(ValueError, match="^every edge must be finite, got"):
        pair.integrator().pair_trials(
            y0, t_end, *TOLS.values(), SPIKE, False, (0.1, 0.2),
            [(30.0, 5.0, 5.2)], quiet,
        )  # fmt: skip


# --- bad values taken in silence

BAD_TOLS = [
    ("rtol", -1e-6, "rtol must be >= 0 and finite, got -1e-06"),
    ("rtol", nan, "rtol must be >= 0 and finite, got nan"),
    ("rtol", inf, "rtol must be >= 0 and finite, got inf"),
    ("atol", -1e-6, "atol must be >= 0 and finite, got -1e-06"),
    ("atol", nan, "atol must be >= 0 and finite, got nan"),
    ("atol", inf, "atol must be >= 0 and finite, got inf"),
    (
        "max_step",
        -1.0,
        r"max_step must be >= 0 \(0 or inf: no limit\), got -1.0",
    ),
    ("max_step", nan, r"max_step must be >= 0 \(0 or inf: no limit\), got nan"),
]


@pytest.mark.parametrize("name,value,message", BAD_TOLS)
def test_a_bad_tolerance_or_step_is_refused(run, name, value, message):
    it, y0 = run
    tols = {**TOLS, name: value}
    with pytest.raises(ValueError, match=f"^{message}$"):
        it.run_segments(y0, EDGES, **tols)
    with pytest.raises(ValueError, match=f"^{message}$"):
        it.decide_segments(y0, EDGES, **tols, spike=SPIKE)
    with pytest.raises(ValueError, match=f"^{message}$"):
        it.quiet_prefix(b"key", y0, 6.0, *tols.values())
    with pytest.raises(ValueError, match=f"^{message}$"):
        _halving(it, y0, tols=tols)
    with pytest.raises(ValueError, match=f"^{message}$"):
        _smallest(it, y0, tols=tols)
    with pytest.raises(ValueError, match=f"^{message}$"):
        it.delay_crossing(
            y0, (0.0, 8.0), *tols.values(), SPIKE, False, 5.0, (0.1, 0.2),
            -inf, 1.0, 0.01,
        )  # fmt: skip


def test_an_infinite_max_step_is_still_no_limit(run):
    """What a caller of msoaxon may pass: _common lets max_step=inf through."""
    it, y0 = run
    free = it.run_segments(y0, EDGES, 1e-6, 1e-6, inf)
    wide = it.run_segments(y0, EDGES, 1e-6, 1e-6, 1e9)
    assert free[0].tobytes() == wide[0].tobytes()
    assert free[1].tobytes() == wide[1].tobytes()
    # and a tolerance of 0 is one, as before
    assert len(it.run_segments(y0, EDGES, 0.0, 1e-6, 0.5)[0]) > 2
    # a max_step of 0 is no limit too: see the next test
    none = it.run_segments(y0, EDGES, 1e-6, 1e-6, 0.0)
    assert none[0].tobytes() == free[0].tobytes()
    assert none[1].tobytes() == free[1].tobytes()


@pytest.mark.parametrize("t_end", [5e-324, np.float16(1e-7)])
def test_a_default_max_step_that_rounds_to_zero_still_runs(t_end):
    """mso_axon's default is 0.1 * t_end: 0 for these, and a valid call."""
    assert 0.1 * float(np.float64(5e-324)) == 0.0
    args = ("EPSG", 5.0, 6.0, 30.0, 3, "active-full", t_end, -68.0, 1)
    t, x = msoaxon.mso_axon(*args)
    assert t.tolist() == [0.0, float(t_end)]
    assert x.shape == (2, 315)


def test_a_nan_event_level_is_refused(run):
    it, y0 = run
    message = "^the spike factor must be a number, got nan$"
    with pytest.raises(ValueError, match=message):
        it.run_segments(y0, EDGES, **TOLS, spike=(1, nan))
    with pytest.raises(ValueError, match=message):
        it.decide_segments(y0, EDGES, **TOLS, spike=(1, nan))
    with pytest.raises(ValueError, match=message):
        _halving(it, y0, spike=(1, nan))
    with pytest.raises(ValueError, match="^the settled level must be a number"):
        it.run_segments(y0, EDGES, **TOLS, spike=SPIKE, settled=(5.0, 1, nan))
    message = "^the settled t_off must be a number, got nan$"
    for settled in ((nan, 1, 15.0), (nan, 1, nan)):
        with pytest.raises(ValueError, match=message):
            it.run_segments(y0, EDGES, **TOLS, spike=SPIKE, settled=settled)
        with pytest.raises(ValueError, match=message):
            it.run_segments(y0, EDGES, **TOLS, settled=settled)
        with pytest.raises(ValueError, match=message):
            _halving(it, y0, settled=settled)
    # 0, a negative and an infinite level are levels (stop_on_spike allows them)
    for factor in (0.0, -5.0, inf):
        it.run_segments(y0, EDGES, **TOLS, spike=(1, factor))


def test_halving_refuses_a_nan_start(run):
    it, y0 = run
    with pytest.raises(ValueError, match="^max_i must be a number, got nan$"):
        _halving(it, y0, max_i=nan)


@pytest.mark.parametrize("ceiling", [-1.0, 0.0])
def test_a_ceiling_below_every_input_still_finds_nothing(run, ceiling):
    """As _bisect._limits has it, and coincident_threshold(ceiling=...)

    hands on: inf with no run, not an error.
    """
    it, y0 = run
    assert _smallest(it, y0, ceiling=ceiling) == inf
    assert _smallest(it, y0, ceiling=ceiling, scan=True) == inf


# --- the events of find_spikes


def _one_spike():
    """A trace of one compartment with one spike at 5 ms, and the rest."""
    t = np.linspace(0.0, 10.0, 2000)
    x = np.full((len(t), 1), -68.0)
    x[:, 0] += 100.0 * np.exp(-((t - 5.0) ** 2) / 0.02)
    return t, x, 1, [0], 0, None


@pytest.mark.parametrize(
    "rise,lead,message",
    [
        (nan, 0.6, "rise must be a number, got nan"),
        (20.0, nan, "lead must be >= 0, got nan"),
        (20.0, -0.1, "lead must be >= 0, got -0.1"),
    ],
)
def test_find_spikes_refuses_a_rise_or_lead_it_cannot_compare(
    rise, lead, message
):
    """As initiation.find_spikes does. Before: no spike or a site, silently."""
    assert _fast._ext.find_spikes(*_one_spike(), 20.0, 0.6)[0] == [0]
    with pytest.raises(ValueError, match=f"^{message}$"):
        _fast._ext.find_spikes(*_one_spike(), rise, lead)
    # what the public check lets through still runs
    assert _fast._ext.find_spikes(*_one_spike(), inf, 0.0)[0] == []


# --- memory


def test_more_columns_than_fit_is_a_memory_error():
    """Before: PanicException("capacity overflow")."""
    n = 2**59
    x = np.broadcast_to(0.0, (1, n))
    with pytest.raises(MemoryError, match="^Unable to allocate"):
        _fast._ext.find_spikes(np.zeros(1), x, n, [0], 0, None, 1.0, 1.0)


def _spikes(t, x):
    return _fast._ext.find_spikes(t, x, x.shape[1], [0], 0, None, 20.0, 0.6)


def _case_copy():
    """A 64 MB trace with room for a third of its copy; then a small one."""
    rows = 2_000_000
    t = np.linspace(0.0, 10.0, rows)
    x = np.full((rows, 3), -68.0)
    x[:, 1:] += 100.0 * np.exp(-((t[:, None] - 5.0) ** 2) / 0.02)
    args = (3, [1, 2], 2, 0, 20.0, 0.6)
    few = slice(None, None, 100)
    want = _fast._ext.find_spikes(t[few].copy(), x[few].copy(), *args)[:2]
    assert len(want[0]) == 1
    test_fast_arrays._cap_own_memory(24 * 2**20)  # the copy takes 80 MB
    try:
        _fast._ext.find_spikes(t, x, *args)
    except MemoryError as e:
        again = _fast._ext.find_spikes(t[few].copy(), x[few].copy(), *args)
        return f"MemoryError: {e}; the next one is right: {again[:2] == want}"
    return "no error"


def _case_dense_flat():
    """Close samples, few of them kept: no more room than before is needed."""
    t = np.linspace(0.0, 0.02, 262144)
    x = np.broadcast_to(-68.0, (len(t), 45))
    test_fast_arrays._cap_own_memory(96 * 2**20)
    return repr(initiation.spike_sites(t, x))


def _case_crossings():
    """Half a million crossings: the copies fit, the crossings do not."""
    t = np.linspace(0.0, 10.0, 1_000_000)
    x = np.full((len(t), 1), -68.0)
    x[1::2] = 20.0
    test_fast_arrays._cap_own_memory(26 * 2**20)
    try:
        return repr([len(part) for part in _spikes(t, x)])
    except MemoryError as e:
        return f"MemoryError: {e}"


def _case_spline():
    """200 000 rows in 2.4 ms: flat they fit; a spike's spline does not."""
    t = np.linspace(0.0, 2.4, 200_000)
    flat = np.full((len(t), 1), -68.0)
    spike = flat + 100.0 * np.exp(-((t[:, None] - 1.2) ** 2) / 0.02)
    test_fast_arrays._cap_own_memory(16 * 2**20)
    out = [repr(_spikes(t, flat)[:2])]
    try:
        out.append(repr(_spikes(t, spike)[:2]))
    except MemoryError as e:
        out.append(f"MemoryError: {e}")
    out.append(repr(_spikes(t[::100].copy(), spike[::100].copy())[0]))
    return "; ".join(out)


def _case_interp():
    """A table of 5 million rows that only reads one float 5 million times."""
    a = np.broadcast_to(0.0, (5_000_000,))
    test_fast_arrays._cap_own_memory(16 * 2**20)
    try:
        return repr(_fast._ext.interp(a, a, 0.0))
    except MemoryError as e:
        return f"MemoryError: {e}"


NO_ROOM = "MemoryError: Unable to allocate [0-9.]+ MiB for an array of [0-9]+"
UNDER_A_CAP = {
    # before #435 each MemoryError here was the end of the process
    "copy": f"^{NO_ROOM} floats; the next one is right: True$",
    # the base returned this; reserving a slot for every sample did not fit
    "dense_flat": r"^\[\]$",
    "crossings": f"^{NO_ROOM} floats$",
    "spline": rf"^\(\[\], \[\]\); {NO_ROOM} floats; \[0\]$",
    "interp": f"^{NO_ROOM} floats$",
}


@pytest.mark.skipif(sys.platform != "win32", reason="caps by a job object")
@pytest.mark.parametrize("case", sorted(UNDER_A_CAP))
def test_what_does_not_fit_is_a_memory_error_not_the_end(case):
    """Each case in a process of its own, which is killed if it hangs."""
    here = pathlib.Path(__file__).resolve().parent
    code = (
        "import warnings; warnings.simplefilter('ignore'); "
        "import test_core_input as m; "
        f"print('said:', m._case_{case}())"
    )
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        cwd=here,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    said = [line for line in done.stdout.splitlines() if line[:6] == "said: "]
    assert len(said) == 1, done.stdout[-2000:]
    assert re.search(UNDER_A_CAP[case], said[0][6:]), said[0]
