"""msoaxon_core called directly with bad input (#435).

msoaxon's own functions check their arguments before the extension sees them.
A direct call used to panic (a pyo3 PanicException, which `except Exception`
does not catch), to run without end, or to take a bad value in silence. Each
is a ValueError now, and a trace that initiation.find_spikes cannot copy is a
MemoryError instead of the end of the process.
"""

import dataclasses
import functools
import pathlib
import re
import subprocess
import sys
import warnings

import general_cells
import numpy as np
import pytest
import test_fast_arrays

import msoaxon
from msoaxon import (
    _common,
    _fast,
    _general,
    initiation,
    spiking,
    synaptic,
    two,
)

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


@pytest.mark.parametrize("t_end", [5e-324])
def test_a_default_max_step_that_rounds_to_zero_still_runs(t_end):
    """mso_axon's default is 0.1 * t_end: 0 for this, and a valid call.

    np.float16(1e-7) was the other case: 0.1 times it was 0 in float16.
    It is computed as a double now, and its default step is not 0.
    """
    assert 0.1 * float(np.float64(5e-324)) == 0.0
    args = ("EPSG", 5.0, 6.0, 30.0, 3, "active-full", t_end, -68.0, 1)
    t, x = msoaxon.mso_axon(*args)
    assert t.tolist() == [0.0, float(t_end)]
    assert x.shape == (2, 315)


def test_a_float16_t_end_takes_the_default_step_of_its_double():
    """np.float16(1e-7) as t_end: its default max_step is not 0 any more.

    0.1 times it was 0 in float16, and the run was the one with no limit
    on its step. The run is now the one of the same number as a float,
    whose default step is a tenth of it.
    """
    narrow = np.float16(1e-7)
    assert 0.1 * narrow == 0.0 and 0.1 * float(narrow) > 0.0
    args = ("EPSG", 5.0, 6.0, 30.0, 3, "active-full")
    rest = (-68.0, 1)
    want = msoaxon.mso_axon(*args, float(narrow), *rest)
    for t_end in (narrow, np.array(narrow)):
        t, x = msoaxon.mso_axon(*args, t_end, *rest)
        assert t.tobytes() == want[0].tobytes()
        assert x.tobytes() == want[1].tobytes()
    assert want[0][-1] == float(narrow) and want[1].shape[1] == 315
    stepped = msoaxon.mso_axon(
        *args, float(narrow), *rest, max_step=0.1 * float(narrow)
    )
    assert stepped[0].tobytes() == want[0].tobytes()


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


# --- the second review: sequences, tables, keys, digits, times, delays


class _Lying:
    """A sequence that says it is empty and then gives `n` floats."""

    def __init__(self, n):
        self.n = n

    def __len__(self):
        return 0

    def __getitem__(self, i):
        if i >= self.n:
            raise IndexError(i)
        return 0.0


def _event_columns(count, t=None):
    """An "Events" table of `count` events at the soma, as seven columns."""
    one = np.broadcast_to(1.0, (count,))
    t = np.broadcast_to(5.0, (count,)) if t is None else t
    k = np.broadcast_to(np.int64(0), (count,))
    return t, k, one, one * 0.1, one * 0.2, one, one * 0.0


def _events_rhs(count):
    """A TwoCptRhs with `count` events at 5 ms, and its state at rest."""
    names = ("t", "k", "g", "rise", "decay", "inv_peak", "e_rev")
    columns = zip(names, _event_columns(count), strict=True)
    table = {f"ev_{name}": column for name, column in columns}
    return _two_rhs("Events", amp=1.0, **table)


def _with_a_sequence(name, seq):
    """Calls the entry point `name` with `seq` as its sequence argument."""
    ext = _fast._ext
    rhs, y0 = _two_rhs()
    it, tols = rhs.integrator(), tuple(TOLS.values())
    quiet = _two_rhs("none", start=0.0)[0].integrator()
    w = np.arange(4.0)
    table = [[5.0], [0], [1.0], [0.1], [0.2], [1.0], [0.0]]
    calls = {
        "run_segments": lambda: it.run_segments(y0, seq, **TOLS),
        "decide_segments": lambda: it.decide_segments(
            y0, seq, **TOLS, spike=SPIKE
        ),
        "smallest_crossing": lambda: _smallest(it, y0, seq),
        "halving": lambda: _halving(it, y0, seq),
        "pair_trials": lambda: (
            _two_rhs("EPSGpair")[0]
            .integrator()
            .pair_trials(y0, 8.0, *tols, SPIKE, False, (0.1, 0.2), seq, quiet)
        ),
        "event_trials": lambda: (
            _events_rhs(1)[0]
            .integrator()
            .event_trials(quiet, b"k", y0, 8.0, *tols, SPIKE, False, seq)
        ),
        "event_trials column": lambda: (
            _events_rhs(1)[0]
            .integrator()
            .event_trials(
                quiet, b"k", y0, 8.0, *tols, SPIKE, False, [(seq, *table[1:])]
            )
        ),
        "event_trials k column": lambda: (
            _events_rhs(1)[0]
            .integrator()
            .event_trials(
                quiet,
                b"k",
                y0,
                8.0,
                *tols,
                SPIKE,
                False,
                [(table[0], seq, *table[2:])],
            )
        ),  # fmt: skip
        "cubic_spline": lambda: ext.cubic_spline(w, w, w, seq),
        "find_spikes": lambda: ext.find_spikes(
            np.zeros(1), np.zeros((1, 1)), 1, seq, 0, None, 1.0, 1.0
        ),
        "breakpoints": lambda: ext.breakpoints("Events", 1.0, 2.0, 9.0, seq),
        "input_end": lambda: ext.input_end(
            "Events", 1.0, 2.0, 9.0, (0.1, 0.2), seq
        ),
        "pre_stimulus_is_quiet": lambda: ext.pre_stimulus_is_quiet(
            seq, 1.0, 2.0
        ),
        "crossing": lambda: ext.crossing(
            lambda x: (x > 1.0, x), 0.0, 2.0, lambda a, b: 0.1, 1.0, seq
        ),
        # the general cell's channels, and the sequences inside one
        "GeneralRhs channels": lambda: _general_rhs(lambda ch: seq),
        "GeneralRhs gates": lambda: _general_rhs(lambda ch: [(seq, *ch[1:])]),
        "GeneralRhs open": lambda: _general_rhs(
            lambda ch: [(ch[0], seq, *ch[2:])]
        ),
        "GeneralRhs factors": lambda: _general_rhs(
            lambda ch: [(ch[0], [(1.0, seq)], *ch[2:])]
        ),
    }
    return calls[name]()


@functools.cache
def _general_cell():
    """The keywords of a small general cell, as the Rust side gives them."""
    cell = general_cells.small()
    return _general.General(cell, general_cells.FILES).described()


def _general_rhs(channels):
    """A GeneralRhs whose channels are `channels(its first channel)`."""
    cell = _general_cell()
    changed = {**cell, "channels": channels(cell["channels"][0])}
    return _fast._ext.GeneralRhs(**changed, stim_type="none")


SEQUENCES = [
    "run_segments",
    "decide_segments",
    "smallest_crossing",
    "halving",
    "pair_trials",
    "event_trials",
    "event_trials column",
    "event_trials k column",
    "cubic_spline",
    "find_spikes",
    "breakpoints",
    "input_end",
    "pre_stimulus_is_quiet",
    "crossing",
    "GeneralRhs channels",
    "GeneralRhs gates",
    "GeneralRhs open",
    "GeneralRhs factors",
]


@pytest.mark.parametrize("name", SEQUENCES)
def test_a_sequence_too_long_to_hold_is_a_memory_error(name):
    """Before: PanicException("capacity overflow") from pyo3's own Vec."""
    with pytest.raises(MemoryError, match="^Unable to allocate .* sequence"):
        _with_a_sequence(name, range(2**61))


@pytest.mark.parametrize("name", SEQUENCES)
def test_a_sequence_is_still_any_sequence_but_a_string(name):
    """pyo3's rules stay: a str or a set is a TypeError, as before."""
    for seq in ("ab", {1.0, 2.0}, 3.0, None):
        if seq is None and name in ("input_end",):
            continue  # None is "no table" there
        with pytest.raises(TypeError):
            _with_a_sequence(name, seq)


def test_the_sequences_msoaxon_passes_read_as_before():
    """A list, a tuple, an array and a range give the same run."""
    rhs, y0 = _two_rhs()
    it = rhs.integrator()
    want = it.run_segments(y0, [0.0, 3.0, 6.0], **TOLS)
    for edges in ((0.0, 3.0, 6.0), np.array([0.0, 3.0, 6.0]), range(0, 7, 3)):
        got = it.run_segments(y0, edges, **TOLS)
        assert got[0].tobytes() == want[0].tobytes()
        assert got[1].tobytes() == want[1].tobytes()
    assert _fast._ext.cubic_spline(np.arange(4.0), np.arange(4.0), y0, []) == []
    # lists come back, as before
    cuts = _fast._ext.breakpoints("Events", 1.0, 2.0, 9.0, [3.0, 1.0, 3.0])
    assert type(cuts) is list
    assert cuts == [1.0, 2.0, 3.0]


def _under_a_cap(call, cap=16):
    test_fast_arrays._cap_own_memory(cap * 2**20)
    try:
        return repr(call())
    except MemoryError as e:
        return f"MemoryError: {e}"


def _case_seq_edges():
    """5 million edges: 40 MB asked for at once."""
    rhs, y0 = _two_rhs()
    it = rhs.integrator()
    return _under_a_cap(lambda: it.run_segments(y0, range(5_000_000), **TOLS))


def _case_seq_eligible():
    args = (np.zeros(1), np.zeros((1, 1)), 1)
    return _under_a_cap(
        lambda: _fast._ext.find_spikes(
            *args, range(5_000_000), 0, None, 1.0, 1.0
        )
    )


def _case_spline_out():
    """The spline's answers: 12 MB an array, after the copy of `at`."""
    w = np.arange(2.0)
    at = np.broadcast_to(0.0, (1_500_000,))
    return _under_a_cap(lambda: _fast._ext.cubic_spline(w, w, at, [0]))


def _case_synaptic_table():
    """A table of a million rows: the model's own copy does not fit."""
    z = np.broadcast_to(0.0, (1_000_000,))
    return _under_a_cap(lambda: _two_rhs("Synaptic", t_syn=z, g_syn=z), 21)


def _case_event_table():
    """A million events: the model's columns do not fit."""
    return _under_a_cap(lambda: _events_rhs(1_000_000), 90)


def _case_quiet_key():
    """A 24 MB key: the cache's key is that and the state."""
    rhs, y0 = _two_rhs("none", start=0.0)
    it, key = rhs.integrator(), bytes(24_000_000)
    return _under_a_cap(lambda: it.quiet_prefix(key, y0, 1.0, 1e-6, 1e-6, 0.5))


def _case_model_copy():
    """A model with 300 000 events: an integrator and a search copy it."""
    rhs, y0 = _events_rhs(300_000)
    it = rhs.integrator()
    test_fast_arrays._cap_own_memory(8 * 2**20)
    out = []
    for call in (rhs.integrator, lambda: _halving(it, y0, max_i=4.0)):
        try:
            out.append(repr(call()))
        except MemoryError as e:
            out.append(f"MemoryError: {e}")
    return "; ".join(out)


def _case_long_state():
    """A state of 3 million numbers for 11: the run's copy does not fit."""
    it = _two_rhs()[0].integrator()
    y0 = np.broadcast_to(0.0, (3_000_000,))
    return _under_a_cap(lambda: it.run_segments(y0, EDGES, **TOLS), 30)


NO_SEQ = "MemoryError: Unable to allocate [0-9.]+ MiB for a sequence of [0-9]+"
UNDER_A_CAP |= {
    # the second review: each of these ended the process too
    "seq_edges": f"^{NO_SEQ} entries$",
    "seq_eligible": f"^{NO_SEQ} entries$",
    "spline_out": f"^{NO_ROOM} floats$",
    "synaptic_table": f"^{NO_ROOM} floats$",
    "event_table": f"^{NO_ROOM} floats$",
    "quiet_key": f"^{NO_ROOM} floats$",
    "model_copy": f"^{NO_ROOM} floats; {NO_ROOM} floats$",
    "long_state": f"^{NO_ROOM} floats$",
}


def test_a_quiet_prefix_is_still_held_under_its_key():
    """The key is built with its size checked first: the same key as before."""
    rhs, y0 = _two_rhs("none", start=0.0)
    it = rhs.integrator()
    run = it.quiet_prefix(b"key", y0, 1.0, *TOLS.values())
    again = it.quiet_prefix(b"key", y0, 1.0, *TOLS.values())
    assert run[1].tobytes() == again[1].tobytes()
    assert _fast._ext.quiet_cache_len() == 1


@pytest.mark.parametrize("digits", [-(2**31), 2**31 - 1, 309, -309])
def test_matlab_round_refuses_digits_python_has_no_power_for(digits):
    """Before: a panic for the smallest i32 in a debug build, else 0.0."""
    with pytest.raises(OverflowError):
        spiking.matlab_round(1.0, digits)
    with pytest.raises(OverflowError, match="is too large for a float$"):
        _fast._ext.matlab_round(1.0, digits)


@pytest.mark.parametrize("digits", [308, -308, 300, -300, 17, -17, 0])
def test_matlab_round_is_pythons_up_to_the_last_digits(digits):
    for x in (1.0, -2.5, 123.456, 4.9e-324, 0.0):
        got = _fast._ext.matlab_round(x, digits)
        try:
            want = spiking.matlab_round(x, digits)
        except OverflowError:
            # math.floor of inf: x times the power is too large. As for a
            # non-finite x, the port returns it (searches::matlab_round)
            assert not np.isfinite(got), (x, digits)
            continue
        assert got == want or (np.isnan(got) and np.isnan(want)), (x, digits)


@pytest.mark.parametrize(
    "t,message",
    [
        ([0.0, 1.0, 0.0, 2.0], "t must be increasing: after another, got 0.0"),
        ([nan, 1.0, 2.0], "every time must be finite, got nan"),
        ([0.0, 1.0, nan], "every time must be finite, got nan"),
        ([0.0, inf], "every time must be finite, got inf"),
        ([-inf, 0.0], "every time must be finite, got -inf"),
        ([2.0, 1.0], "t must be increasing: after another, got 1.0"),
    ],
)
def test_find_spikes_refuses_times_out_of_order_or_not_finite(t, message):
    """Before: those rows were dropped in silence, and no spike was found."""
    x = np.full((len(t), 1), -68.0)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _spikes(np.array(t), x)
    # as initiation.spike_sites refuses them, before the extension
    with pytest.raises(ValueError, match="^t must be "):
        initiation.spike_sites(np.array(t), x)


def test_find_spikes_still_takes_a_time_twice():
    """The solver repeats a time at a restart: those rows are dropped."""
    t, x, *rest = _one_spike()
    want = _fast._ext.find_spikes(t, x, *rest, 20.0, 0.6)
    twice = np.repeat(np.arange(len(t)), 2)
    got = _fast._ext.find_spikes(t[twice], x[twice], *rest, 20.0, 0.6)
    assert got[:2] == want[:2] == ([0], want[1])
    assert got[2].tobytes() == want[2].tobytes()


def _delay(it, y0, max_delay=1.0, delay_tol=0.01):
    args = (*TOLS.values(), SPIKE, False, 5.0, (0.1, 0.2), -inf)
    # from 5 ms: the pair's onset, where its quiet prefix ends
    return it.delay_crossing(y0, (5.0, 8.0), *args, max_delay, delay_tol)


@pytest.mark.parametrize(
    "name,value,message",
    [
        ("max_delay", inf, "max_delay must be >= 0 and finite, got inf"),
        ("max_delay", nan, "max_delay must be >= 0 and finite, got nan"),
        ("max_delay", -1.0, "max_delay must be >= 0 and finite, got -1.0"),
        ("delay_tol", nan, "delay_tol must be > 0 and finite, got nan"),
        ("delay_tol", inf, "delay_tol must be > 0 and finite, got inf"),
        ("delay_tol", 0.0, "delay_tol must be > 0 and finite, got 0.0"),
        ("delay_tol", -0.01, "delay_tol must be > 0 and finite, got -0.01"),
    ],
)
def test_a_delay_search_refuses_what_coincidence_refuses(name, value, message):
    """Before: (inf, 0.0), (1.0, 0.0), or a search down to the least float."""
    pair, y0 = _two_rhs("EPSGpair")
    it = pair.integrator()
    with pytest.raises(ValueError, match=f"^{message}$"):
        _delay(it, y0, **{name: value})
    # what it takes still runs: a zero delay, and the usual one
    assert _delay(it, y0, max_delay=0.0) in (None, (0.0, 0.0))
    found = _delay(it, y0)
    assert found is None or 0.0 <= found[1] <= found[0] <= 1.0


def test_run_segments_says_what_a_max_step_of_zero_means():
    doc = _fast._ext.Integrator.run_segments.__doc__
    assert "0 and inf both mean no limit" in doc


def test_a_stimulus_name_too_long_to_be_one_is_refused():
    """It is copied, and the error text would hold all of it."""
    long = "x" * 65
    with pytest.raises(ValueError, match="^stim_type must be at most 64 bytes"):
        _two_rhs(long, start=0.0)
    with pytest.raises(ValueError, match='^unknown stim "nope"$'):
        _two_rhs("nope", start=0.0)


def test_the_multis_refusal_of_an_unknown_stimulus_says_stim(monkeypatch):
    real = _fast._ext.MultiRhs
    monkeypatch.setattr(
        _fast._ext, "MultiRhs", lambda **kw: real(**kw | {"stim_type": "nope"})
    )
    with pytest.raises(ValueError, match='^unknown stim "nope"$'):
        test_fast_arrays._multi_rhs()


def _two_dicts():
    P = two.get_params(-68.0, 3, 1, "active-full")
    params = {k: float(v) for k, v in dataclasses.asdict(P).items()}
    return params, _fast._two_gating(P)


@pytest.mark.parametrize("which", ["params", "gating"])
def test_a_dict_of_numbers_is_read_by_the_names_the_model_knows(which):
    """Only known names are copied; any other is refused before a copy."""
    dicts = dict(zip(("params", "gating"), _two_dicts(), strict=True))
    what = {"params": "two_cpt parameter", "gating": "gating constant"}[which]

    def build(**changed):
        return _fast._ext.TwoCptRhs(**{**dicts, **changed}, stim_type="none")

    build()
    with pytest.raises(ValueError, match=f'^unknown {what} "nope"$'):
        build(**{which: {**dicts[which], "nope": 1.0}})
    long = "x" * 65
    with pytest.raises(ValueError, match=f"^unknown {what} of 65 bytes$"):
        build(**{which: {**dicts[which], long: 1.0}})
    first = next(iter(dicts[which]))
    less = {k: v for k, v in dicts[which].items() if k != first}
    if which == "gating":  # every name of it is read
        with pytest.raises(ValueError, match=f'^missing {what} "{first}"$'):
            build(**{which: less})
    with pytest.raises(TypeError):
        build(**{which: {**dicts[which], 1: 1.0}})
    with pytest.raises(TypeError):
        build(**{which: [1.0]})
    with pytest.raises(TypeError):
        build(**{which: {**dicts[which], first: "a"}})
    # ints and numpy numbers are numbers, as before
    build(**{which: {k: np.float64(v) for k, v in dicts[which].items()}})


@pytest.mark.parametrize("which", ["params", "gating"])
def test_a_value_that_empties_its_dict_changes_nothing(which):
    """Before: PanicException("dictionary changed size during iteration").

    Every value is taken from the dict before the first is converted, so
    the model is the one the dict held when the call was made.
    """
    dicts = dict(zip(("params", "gating"), _two_dicts(), strict=True))
    mine = dict(dicts[which])
    name = {"params": "cap1", "gating": next(iter(mine))}[which]
    value = mine[name]

    class Clears:
        def __float__(self):
            mine.clear()
            return value

    mine[name] = Clears()
    y0 = _two_rhs()[1]
    got = _fast._ext.TwoCptRhs(**{**dicts, which: mine}, stim_type="none")
    assert mine == {}
    want = _fast._ext.TwoCptRhs(**dicts, stim_type="none")
    np.testing.assert_array_equal(got(0.0, y0), want(0.0, y0))


class _NoLength:
    """A sequence without a length: three floats by index."""

    def __getitem__(self, i):
        return (0.5, 1.5, 2.5)[i]


class _Endless:
    """A sequence that says it has two entries and never ends."""

    def __len__(self):
        return 2

    def __getitem__(self, i):
        return float(i)


@pytest.mark.parametrize("name", ["breakpoints", "run_segments", "input_end"])
def test_a_sequence_is_as_long_as_it_says(name):
    """Before: one without a length, or longer than it said, was read on."""
    with pytest.raises(TypeError, match="has no len"):
        _with_a_sequence(name, _NoLength())
    message = "^a sequence of 2 entries gave more than 2"
    with pytest.raises(ValueError, match=message):
        _with_a_sequence(name, _Endless())
    with pytest.raises(ValueError, match="^a sequence of 0 entries gave more"):
        _with_a_sequence(name, _Lying(5))


def test_a_column_of_a_table_is_as_long_as_it_says():
    with pytest.raises(ValueError, match="^a sequence of 2 entries gave more"):
        _with_a_sequence("event_trials column", _Endless())


def test_a_sequence_may_give_fewer_entries_than_it_says():
    class Short:
        def __len__(self):
            return 10

        def __getitem__(self, i):
            return (3.0, 1.0)[i]

    ext = _fast._ext
    assert ext.breakpoints("Events", 1.0, 2.0, 9.0, Short()) == [1.0, 2.0, 3.0]


def test_at_most_sixteen_derivatives_a_call():
    w = np.arange(4.0)
    assert len(_fast._ext.cubic_spline(w, w, w, [0, 1, 2, 3] * 4)) == 16
    with pytest.raises(ValueError, match="^nus must be at most 16, got 17$"):
        _fast._ext.cubic_spline(w, w, w, [0] * 17)


def _many_edges_rhs(count=1_000_000):
    """The 45-compartment fixture with the edge 0 - 1 given `count` times."""
    real = _fast._ext.MultiRhs

    def make(**kw):
        ends = {"parent": np.zeros, "child": np.ones}
        kw |= {name: f(count, np.int64) for name, f in ends.items()}
        return real(**{**kw, "g_ax": np.ones(count)})

    _fast._ext.MultiRhs = make
    try:
        return test_fast_arrays._multi_rhs()
    finally:
        _fast._ext.MultiRhs = real


def test_an_edge_given_many_times_is_one_entry_of_the_pattern():
    """The number of edges is the caller's, whatever the compartments are."""
    once = _many_edges_rhs(1)[0].integrator().nnz
    rhs, y0 = _many_edges_rhs(1000)
    assert rhs.integrator().nnz == once
    # and it counts a thousand times in the current
    one = _many_edges_rhs(1)[0]
    y = np.array(y0)
    y[0] += 1.0
    d1, d1000 = one(0.0, y) - one(0.0, y0), rhs(0.0, y) - rhs(0.0, y0)
    assert abs(d1000[1]) > 500 * abs(d1[1]) > 0


def _case_many_names():
    """100 000 names of 64 bytes: none is copied before one is refused."""
    names = {str(i).zfill(64): 1.0 for i in range(100_000)}
    out, params = [], _two_dicts()[0]
    test_fast_arrays._cap_own_memory(8 * 2**20)
    for kw in (
        {"params": names, "gating": {}},
        {"params": params, "gating": names},
    ):
        try:
            out.append(repr(_fast._ext.TwoCptRhs(**kw, stim_type="none")))
        except ValueError as e:
            out.append(f"ValueError: {e}")
    return "; ".join(out)


def _case_many_edges():
    """A million edges on 45 compartments: built, then an integrator."""
    rhs, _ = _many_edges_rhs()
    return _under_a_cap(lambda: rhs.integrator().nnz, 32)


def _case_many_edges_built():
    """The same, built under the cap: the copies fit or are a MemoryError."""
    return _under_a_cap(lambda: _many_edges_rhs()[0].integrator().nnz, 20)


def _case_list_out():
    """A million breakpoints: the list of them does not fit."""
    onsets = np.arange(1.0, 1_000_001.0)
    return _under_a_cap(
        lambda: len(_fast._ext.breakpoints("Events", 1.0, 2.0, 2e6, onsets)), 24
    )


UNDER_A_CAP |= {
    # the third review
    "many_names": (
        '^ValueError: unknown two_cpt parameter "0{64}"; '
        'ValueError: unknown gating constant "0{64}"$'
    ),
    "many_edges": "^[0-9]+$",
    "many_edges_built": "^MemoryError: Unable to allocate ",
    "list_out": "^MemoryError: $",
}


def test_crossing_takes_a_few_points_to_start_from():
    def call(points):
        return _fast._ext.crossing(
            lambda x: (x > 1.0, x), 0.0, 2.0, lambda a, b: 0.1, 1.0, points
        )

    assert call([(0.5, 0.5)]) == call([(0.5, 0.5)] * 1024)
    with pytest.raises(ValueError, match="^points must be at most 1024, got"):
        call([(0.5, 0.5)] * 1025)


# --- the fourth review: arrays, f(t, x), dict subclasses, onsets, counts


def _changing(y, change):
    """A tolerance whose `__float__` changes the array `y`, read before it."""

    class Changes:
        def __float__(self):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # numpy: set by reshape
                if change == "dimensions":
                    y.shape = (len(y), 1)
                elif change == "type":
                    y.dtype = np.float32
                else:
                    y[0] += 1.0
            return TOLS["rtol"]

    return Changes()


@pytest.mark.parametrize("change", ["dimensions", "type"])
def test_an_array_a_later_argument_makes_another_is_refused(run, change):
    """Before: read as the float64 vector it was (a panic, or past its end)."""
    it, y0 = run
    y = np.array(y0)
    with pytest.raises(TypeError, match="^an array argument changed its type"):
        it.run_segments(y, EDGES, _changing(y, change), 1e-6, 0.5)
    y = np.array(y0)
    with pytest.raises(TypeError, match="^an array argument changed its type"):
        it.quiet_prefix(b"k", y, 1.0, _changing(y, change), 1e-6, 0.5)


def test_an_array_a_later_argument_writes_to_is_read_as_it_left_it(run):
    it, y0 = run
    y = np.array(y0)
    _, got, _ = it.run_segments(y, EDGES, _changing(y, "values"), 1e-6, 0.5)
    assert y[0] == y0[0] + 1.0
    _, want, _ = it.run_segments(y, EDGES, **TOLS)
    np.testing.assert_array_equal(got, want)


def test_find_spikes_reads_its_trace_after_every_argument():
    """`eligible` is converted after x; it may leave x another array."""
    t, x, *_ = _one_spike()
    want = _spikes(t, x)
    seen = np.array(x)

    class Reshapes:
        def __index__(self):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                seen.shape = (seen.size,)
            return 0

    with pytest.raises(TypeError, match="^an array argument changed its type"):
        _fast._ext.find_spikes(t, seen, 1, [Reshapes()], 0, None, 20.0, 0.6)

    class Writes:
        def __index__(self):
            seen[...] = x
            return 0

    seen = np.zeros_like(x)
    got = _fast._ext.find_spikes(t, seen, 1, [Writes()], 0, None, 20.0, 0.6)
    assert got[:2] == want[:2] and got[0]


def test_an_array_is_free_again_after_the_call(run):
    """No borrow outlives the call: the caller can change the array."""
    it, y0 = run
    y = np.array(y0)
    it.run_segments(y, EDGES, **TOLS)
    assert y.flags.writeable
    y.resize(len(y0) + 1, refcheck=False)
    with pytest.raises(ValueError):
        it.run_segments(y, EDGES, **TOLS)


def _wide_multi_rhs(n):
    """The 45-compartment fixture as a chain of `n`, and a state for it."""
    real = _fast._ext.MultiRhs
    each = ("g_na", "g_kht", "g_klt", "g_h", "g_lk", "vlk", "na_vhalf")

    def make(**kw):
        kw |= {name: np.resize(kw[name], n) for name in (*each, "cap", "sa")}
        kw["parent"] = np.arange(n - 1, dtype=np.int64)
        kw["child"] = np.arange(1, n, dtype=np.int64)
        return real(**{**kw, "g_ax": np.resize(kw["g_ax"], n - 1)})

    _fast._ext.MultiRhs = make
    try:
        rhs, y0 = test_fast_arrays._multi_rhs()
    finally:
        _fast._ext.MultiRhs = real
    return rhs, np.repeat(y0.reshape(-1, 45)[:, :1], n, axis=1).ravel()


def test_a_wide_model_still_gives_its_derivative():
    rhs, x = _wide_multi_rhs(90)
    narrow, y0 = test_fast_arrays._multi_rhs()
    dx = rhs(0.0, x)
    assert dx.shape == x.shape and np.isfinite(dx).all()
    # the far end is at rest, as the 45-compartment model's is
    np.testing.assert_allclose(dx[89], narrow(0.0, y0)[44], atol=1e-9)


def _case_wide_call():
    """f(t, x) of 400 000 compartments, with less room at each call.

    The answer is 7 vectors of that length, the work space 2: between "all
    fits" and "the answer does not fit" the work space is what does not.
    """
    n = 400_000
    rhs, x = _wide_multi_rhs(n)
    rhs(0.0, x)
    test_fast_arrays._cap_own_memory(40 * 2**20)
    held, calls = [], 0
    while True:
        try:
            rhs(0.0, x)
        except MemoryError as e:
            return f"after {calls > 0} calls, MemoryError: {e}"
        calls += 1
        held.append(bytearray(2**19))


def _case_list_no_memory():
    """A list of 3000 floats, with Python's memory ending at each of its
    last 1500 allocations in turn (`_testcapi.set_nomemory`).

    Those are the list's own: its entries and its growth, after every
    argument is read. An earlier one is pyo3's, which panics for it.
    """
    import _testcapi  # noqa: PLC0415

    onsets = [float(i) for i in range(1, 3001)]

    def call():
        return _fast._ext.breakpoints("Events", 1.0, 2.0, 4000.0, onsets)

    want, first, errors = call(), 6000, 0
    assert len(want) >= 3000
    while errors < 1500:
        _testcapi.set_nomemory(first, 0)
        try:
            got = call()
        except MemoryError:
            got = None
        finally:
            _testcapi.remove_mem_hooks()
        if got is None:
            errors += 1
        else:  # the call makes fewer allocations than `first`
            assert not errors and got == want and first > 1500, first
        first -= 1
    return f"{errors} of {first + errors + 1}"


UNDER_A_CAP |= {
    "wide_call": (
        "^after True calls, MemoryError: Unable to allocate 3.052 MiB "
        "for an array of 400000 floats$"
    ),
    "list_no_memory": "^1500 of [0-9]{4}$",
}


class _Hides(dict):
    """A dict whose own iterator, keys and items hide the name "_typo"."""

    def __iter__(self):
        return (k for k in super().__iter__() if k != "_typo")

    def keys(self):
        return list(self)

    def items(self):
        return [(k, self[k]) for k in self]

    def __contains__(self, name):
        return name != "_typo" and super().__contains__(name)


@pytest.mark.parametrize("which", ["params", "gating"])
def test_a_dict_subclass_is_read_as_the_dict_it_is(which):
    """Before: the names came from its own iterator, the values not."""
    dicts = dict(zip(("params", "gating"), _two_dicts(), strict=True))
    _fast._ext.TwoCptRhs(
        **{**dicts, which: _Hides(dicts[which])}, stim_type="none"
    )
    hidden = _Hides(dicts[which], _typo=1.0)
    assert "_typo" not in list(hidden)
    with pytest.raises(ValueError, match='^unknown .* "_typo"$'):
        _fast._ext.TwoCptRhs(**{**dicts, which: hidden}, stim_type="none")


@pytest.mark.parametrize("bad", [nan, inf, -inf])
def test_an_onset_that_is_no_time_is_refused(bad):
    """Before: a resting run's (False, t_end), or a derivative of NaN."""
    pair = "^every onset of a pair must be finite, got "
    for trial in [(30.0, bad, 5.0), (30.0, 5.0, bad)]:
        with pytest.raises(ValueError, match=pair):
            # the first trial is not run either
            _with_a_sequence("pair_trials", [(30.0, 5.0, 5.5), trial])
    event = "^every event onset must be finite, got "
    with pytest.raises(ValueError, match=event):
        _with_a_sequence("event_trials column", [bad])
    names = ("t", "k", "g", "rise", "decay", "inv_peak", "e_rev")
    columns = _event_columns(2, t=np.array([5.0, bad]))
    table = {f"ev_{n}": c for n, c in zip(names, columns, strict=True)}
    with pytest.raises(ValueError, match=event):
        _two_rhs("Events", amp=1.0, **table)
    real = _fast._ext.MultiRhs
    _fast._ext.MultiRhs = lambda **kw: real(
        **{**kw, **table, "stim_type": "Events"}
    )
    try:
        with pytest.raises(ValueError, match=event):
            test_fast_arrays._multi_rhs()
    finally:
        _fast._ext.MultiRhs = real
    it, y0 = _two_rhs("EPSGpair")[0].integrator(), _two_rhs()[1]
    with pytest.raises(ValueError, match="^start must be finite, got "):
        it.delay_crossing(
            y0, (0.0, 8.0), *TOLS.values(), SPIKE, False, bad, (0.1, 0.2),
            -inf, 1.0, 0.01,
        )  # fmt: skip


def test_a_pair_whose_second_input_never_comes_still_runs():
    """`_common.stimulus` lets stop be inf; that is no trial's onset."""
    syn = synaptic.SynParams(t_end=8.0)
    P = two.get_params(-68.0, 3, 1, "active-full")
    s = _common.stimulus("EPSGpair", 5.0, inf, 30.0, 8.0, syn)
    rhs, y0 = _fast._build_two("EPSGpair", s, P), two.initial_state(P)
    assert np.isfinite(rhs(6.0, y0)).all()
    t, _, _ = rhs.integrator().run_segments(y0, [0.0, 5.0, 8.0], **TOLS)
    assert t[-1] == 8.0


def test_an_entry_too_many_is_not_converted():
    """Before: its `__float__` ran, and then the sequence was refused."""
    ran = []

    class Extra:
        def __float__(self):
            ran.append(1)
            return 9.0

    class Long:
        def __len__(self):
            return 2

        def __getitem__(self, i):
            return (0.0, 6.0, Extra())[i]

    it, y0 = _two_rhs()[0].integrator(), _two_rhs()[1]
    with pytest.raises(ValueError, match="^a sequence of 2 entries gave more"):
        it.run_segments(y0, Long(), **TOLS)
    assert not ran


# --- the fifth review: the first borrow of a process, a stimulus's times

FIRST_CALL = """
import builtins, sys
import msoaxon_core

print("numpy at import:", "numpy" in sys.modules)
import numpy as np

multiarray = sys.modules["numpy._core.multiarray"]
key = "_RUST_NUMPY_BORROW_CHECKING_API"
seen, real = [], builtins.__import__


def watch(name, *args, **kwargs):
    seen.append(name.split(".")[0])
    return real(name, *args, **kwargs)


class Point:
    def __float__(self):
        seen.append("x, ready" if key in vars(multiarray) else "x, not ready")
        return 1.5


x = np.arange(4.0)
for call in ("first", "second"):
    del seen[:]
    builtins.__import__ = watch
    try:
        y = msoaxon_core.interp(x, x, Point())
    finally:
        builtins.__import__ = real
    print(call, "call:", y, sorted(set(seen[:-1])), seen[-1:])
"""

NO_NUMPY = """
import sys

sys.modules["numpy"] = None  # `import numpy` is an ImportError
import msoaxon_core

print(msoaxon_core.matlab_round(1.26, 1))
print(msoaxon_core.breakpoints("Events", 1.0, 2.0, 9.0, [3.0]))
try:
    msoaxon_core.interp([0.0, 1.0], [0.0, 1.0], 0.5)
except ImportError as e:
    print("ImportError")
"""


def _fresh(code):
    """The output lines of `code` in a new Python, killed if it hangs."""
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.splitlines()


def test_the_first_call_with_an_array_sets_numpy_up_before_it_reads():
    """numpy's crate imports numpy and builds its table of borrows at its
    first use: Python's code, which must not run between an array's last
    check and its borrow.

    What this holds: importing the core imports no NumPy; in the first
    call, every import is made before the last argument is converted, and
    the table of borrows is there by then (the arrays are read after it);
    nothing is imported after that conversion, or in the second call.
    """
    assert _fresh(FIRST_CALL) == [
        "numpy at import: False",
        "first call: 1.5 ['numpy'] ['x, ready']",
        "second call: 1.5 [] ['x, ready']",
    ]


def test_the_core_alone_needs_no_numpy():
    """Its package declares no dependency. Before (ca15f20): PanicException
    at import. An array argument without NumPy is an ImportError."""
    assert _fresh(NO_NUMPY) == ["1.3", "[1.0, 2.0, 3.0]", "ImportError"]


def _with_times(model, kind, **times):
    """Builds `model`'s right-hand side with stimulus `kind` at `times`."""
    stim = {"stim_type": kind, "start": 0.1, "stop": 0.6, "amp": 20.0} | times
    if model == "two":
        return _two_rhs(
            kind, **{k: v for k, v in stim.items() if k != "stim_type"}
        )
    real = _fast._ext.MultiRhs
    _fast._ext.MultiRhs = lambda **kw: real(**{**kw, **stim})
    try:
        return test_fast_arrays._multi_rhs()
    finally:
        _fast._ext.MultiRhs = real


@pytest.mark.parametrize("kind", ["step", "sine", "EPSG", "EPSGpair"])
@pytest.mark.parametrize("model", sorted(RHS))
def test_a_stimulus_built_directly_has_its_times_checked(model, kind):
    """As `_common.check_stimulus` checks them. Before: a NaN time gave a
    resting run in silence, or a derivative of NaN."""
    rhs, y0 = _with_times(model, kind)
    assert np.isfinite(rhs(0.25, y0)).all()
    for bad in (nan, inf, -inf):
        with pytest.raises(ValueError, match="^start must be finite, got "):
            _with_times(model, kind, start=bad)
    for bad in (nan, -inf):
        with pytest.raises(ValueError, match="^stop must be finite or inf, "):
            _with_times(model, kind, stop=bad)
    # an input that stays on
    rhs, y0 = _with_times(model, kind, stop=inf)
    assert np.isfinite(rhs(0.25, y0)).all()


@pytest.mark.parametrize("model", sorted(RHS))
def test_a_ramp_needs_a_finite_stop_and_no_input_needs_no_time(model):
    for bad in (nan, inf, -inf):
        with pytest.raises(ValueError, match="^stop must be finite, got "):
            _with_times(model, "ramp", stop=bad)
    _with_times(model, "ramp")
    _with_times(model, "none", start=nan, stop=nan)


# last: its cases are every `_case_` above
@pytest.mark.skipif(sys.platform != "win32", reason="caps by a job object")
@pytest.mark.parametrize("case", sorted(UNDER_A_CAP))
def test_what_does_not_fit_is_a_memory_error_not_the_end(case):
    """Each case in a process of its own, which is killed if it hangs."""
    if case == "list_no_memory":
        pytest.importorskip("_testcapi")  # CPython's own test module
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
