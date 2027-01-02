"""A general cell goes to Rust whole and is refused by name (#618).

msoaxon/_general.py takes a cell as plain data. Cells of chance are built
and read back from the Rust side: every number must be the one that was
sent. A cell that is not as described is refused with a text that names
the key, the channel and the compartment. A run gives the voltage of every
compartment and the gates, and the same bits in a pool of workers.
"""

import copy
import re
import subprocess
import sys
import time
import types
import warnings

import general_cells as cells
import numpy as np
import pytest
import test_channel_file as files

import msoaxon
from msoaxon import _channel_file, _fast, _general, _parallel, _solve

V = np.linspace(-120.0, 60.0, 181)


def chance_files(rng, count):
    """Channel files of one gate of chance each, by name."""
    out = {}
    while len(out) < count:
        gate = files._random_gate(rng)
        try:
            parsed = _channel_file.parse(files.changed(files.X, gate))
        except _channel_file.ChannelFileError:
            continue
        out[f"chance{len(out)}"] = parsed
    return out


def chance_cell(rng, known):
    """A tree of 1 to 30 compartments with 0 to 6 channels of `known`."""
    n = int(rng.integers(1, 31))
    label = rng.permutation(n)  # the root is any compartment
    edges = rng.permutation(n - 1)  # and the edges are in any order
    parent = [int(label[rng.integers(0, c)]) for c in range(1, n)]
    child = [int(label[c]) for c in range(1, n)]
    names = list(known)
    channels = []
    for _ in range(rng.integers(0, 7)):
        name = names[rng.integers(len(names))]
        versions = list(known[name].versions)
        entry = {
            "channel": name,
            "density": {
                int(i): float(rng.choice([0.0, rng.uniform(0.0, 5.0)]))
                for i in rng.permutation(n)[: rng.integers(1, n + 1)]
            },
        }
        if rng.random() < 0.7:
            entry["version"] = versions[rng.integers(len(versions))]
        channels.append(entry)
    cell = {
        "cap": rng.uniform(0.001, 0.02, n),
        "sa": list(rng.uniform(1.0, 9000.0, n)),
        "g_lk": tuple(rng.uniform(0.0, 0.01, n)),
        "vlk": rng.uniform(-90.0, -50.0, n),
        "parent": [parent[e] for e in edges],
        "child": np.array([child[e] for e in edges], dtype=np.int64),
        "g_ax": rng.uniform(0.0, 1e-6, n - 1),
        "channels": channels,
        "e_na_mv": float(rng.uniform(40.0, 80.0)),
        "e_k_mv": float(rng.uniform(-110.0, -70.0)),
        "rest_mv": float(rng.uniform(-80.0, -50.0)),
    }
    if rng.random() < 0.5:
        cell["rest_mv"] = rng.uniform(-80.0, -50.0, n)
    if rng.random() < 0.5:
        cell["temperature_c"] = float(rng.choice([35.0, 22.0, 37.0]))
        cell["q10"] = float(rng.choice([3.0, 2.3]))
    return cell


def as_file(numbers):
    """A gate's table read back: (mode, its parts, (scale, factor)).

    The other way round than _general.table writes it, and on its own: a
    function's fields from its kind, a power of 1 left in.
    """
    mode = list(_channel_file._MODES)[int(numbers[0])]
    rows = numbers[5:].reshape(-1, 6)
    functions = []
    for row in rows:
        kind = list(_general.FIELDS)[int(row[0])]
        fields = _general.FIELDS[kind]
        assert not np.any(row[1 + len(fields) :])
        values = dict(zip(fields, row[1:].tolist(), strict=False))
        functions.append({"function": kind, **values})
    if mode == "inf_tau":
        parts = {"inf": functions[0], "tau_ms": functions[1]}
    elif mode == "inf_rates":
        parts = {
            "inf": functions[0],
            "terms": functions[1:],
            "numerator_ms": numbers[3],
            "base_ms": numbers[4],
        }
    else:
        parts = {"alpha_per_ms": functions[0], "beta_per_ms": functions[1]}
    return mode, parts, (int(numbers[1]), float(numbers[2]))


def with_power(f):
    return {"power": 1.0, **f} if f["function"] == "sigmoid" else dict(f)


def scale_of(scale, rate):
    """What a file's tau_scale and a rate factor multiply tau by."""
    times = 1.0
    if scale is not None and scale["kind"] == "q10":
        degrees = scale["measured_c"] - scale["target_c"]
        times = scale["q10"] ** (degrees / 10.0)
    elif scale is not None:
        value = scale["value"]
        times = value if scale["kind"] == "times" else 1.0 / value
    return times / rate


def test_every_number_of_a_cell_of_chance_comes_back_from_rust():
    rng = np.random.default_rng(618)
    known = {**cells.FILES, **chance_files(rng, 40)}
    gates = 0
    for _ in range(300):
        cell = chance_cell(rng, known)
        sent = copy.deepcopy(cell)
        general = _general.General(cell, known)
        back = general.described()
        n = len(cell["cap"])
        for key in ("cap", "sa", "g_lk", "vlk", "g_ax", "parent", "child"):
            assert np.array_equal(back[key], np.array(cell[key])), key
            assert back[key].dtype == (
                np.int64 if key in ("parent", "child") else np.float64
            )
        assert len(back["channels"]) == len(cell["channels"])
        celsius = cell.get("temperature_c", 35.0)
        rate = cell.get("q10", 3.0) ** ((celsius - 35.0) / 10.0)
        nstates = n
        for at, (entry, got) in enumerate(
            zip(cell["channels"], back["channels"], strict=True)
        ):
            file = known[entry["channel"]]
            version = file.version(entry.get("version"))
            tables, opened, e_mv, where, g = got
            want = sorted(entry["density"])
            assert where.tolist() == want
            assert g.tolist() == [entry["density"][i] for i in want]
            assert (
                e_mv
                == {
                    "na": cell["e_na_mv"],
                    "k": cell["e_k_mv"],
                    "nonspecific": file.reversal_mv,
                }[file.ion]
            )
            names = list(version.gates)
            assert opened == [
                (weight, [(names.index(name), p) for name, p in powers])
                for weight, powers in version.terms
            ]
            assert len(tables) == len(names)
            for k, (name, numbers) in enumerate(
                zip(names, tables, strict=True)
            ):
                gate = version.gates[name]
                mode, parts, (kind, factor) = as_file(numbers)
                assert mode == gate.mode
                for key, part in gate.parts.items():
                    if key == "terms":
                        assert parts[key] == [with_power(f) for f in part]
                    elif isinstance(part, float):
                        assert parts[key] == part
                    else:
                        assert parts[key] == with_power(part)
                # the time constant's factor: the file's own and the
                # temperature's, to the last digits (3e-16 at the most
                # among 10,000 scales of chance)
                times = {0: 1.0, 1: factor, 2: 1.0 / (factor or 1.0)}[kind]
                want = scale_of(gate.scale, rate)
                assert abs(times - want) <= 2e-15 * want, (times, want)
                if celsius == 35.0:  # the file as it is, to the bit
                    as_sent = _general.table(gate.mode, gate.parts, gate.scale)
                    assert np.array_equal(numbers, as_sent)
                first = general.places[at, name]
                assert first[0].tolist() == where.tolist()
                assert first[1] == nstates + k * len(where)
                gates += 1
            nstates += len(names) * len(where)
        assert general.nstates == nstates
        assert general.compartments == n
        # building it changed nothing of the caller's
        assert repr(cell) == repr(sent)
    assert gates > 500


def test_a_temperature_divides_every_time_constant_and_nothing_else():
    warm = _general.General(cells.small(), cells.FILES)
    cold = _general.General(
        cells.small(temperature_c=25.0, q10=2.5), cells.FILES
    )
    rate = 2.5**-1.0
    for was, now in zip(
        warm.described()["channels"], cold.described()["channels"], strict=True
    ):
        for before, after in zip(was[0], now[0], strict=True):
            inf, tau, *_ = _fast._ext._channel_curves(before, V)
            inf_cold, tau_cold, *_ = _fast._ext._channel_curves(after, V)
            assert np.array_equal(inf_cold, inf)
            assert np.allclose(tau_cold, tau / rate, rtol=1e-14, atol=0.0)
    for key in ("cap", "g_lk"):
        assert np.array_equal(cold.described()[key], warm.described()[key])


def one_of(changes):
    cell = cells.small()
    for path, value in changes.items():
        at = cell
        *parents, last = path if isinstance(path, tuple) else (path,)
        for key in parents:
            at = at[key]
        if value is ...:
            del at[last]
        else:
            at[last] = value
    return cell


LOOP = {"parent": [2, 1], "child": [1, 2]}
REFUSED = [
    (
        {("channels", 1, "channel"): "kx"},
        "cell: channels[1]: unknown channel 'kx'; the files given are ih, "
        "ih_khurana_2011, kht, kht_nabel_2019, klt, kv7, na",
    ),
    (
        {("channels", 0, "version"): "v9"},
        "cell: channels[0] (na): unknown version 'v9'; the file has code, "
        "scott_2010",
    ),
    (
        {"sa": [8750.0, 36.0]},
        "cell: sa must have one number per compartment: 3, got 2",
    ),
    ({"g_ax": [2e-7]}, "cell: g_ax must have one number per edge: 2, got 1"),
    ({"child": [1, 2, 0]}, "cell: child must have one number per edge: 2"),
    ({"vlk": [-68.0, np.nan, -68.0]}, "cell: vlk[1] must be finite, got nan"),
    ({"cap": [0.008, np.inf, 0.008]}, "cell: cap[1] must be finite, got inf"),
    ({"cap": [0.008, 0.0, 0.008]}, "cell: cap[1] must be above 0, got 0.0"),
    ({"g_lk": [0.0, 0.0, -1e-9]}, "cell: g_lk[2] must be 0 or more, got"),
    ({"g_ax": [2e-7, -5e-8]}, "cell: g_ax[1] must be 0 or more"),
    (
        {("channels", 2, "density"): {0: 1.0, 1: -0.5}},
        "cell: channels[2] (klt): density[1] must be a finite number of 0 "
        "or more, got -0.5",
    ),
    (
        {("channels", 2, "density"): {2: np.inf}},
        "cell: channels[2] (klt): density[2] must be a finite number of 0 "
        "or more, got inf",
    ),
    (
        {("channels", 3, "density"): {0: np.nan}},
        "cell: channels[3] (ih): density[0] must be a finite number",
    ),
    (
        {("channels", 1, "density"): {0: 0.1, 7: 0.1}},
        "cell: channels[1] (kht): density: compartment 7 does not exist: "
        "the cell has 3",
    ),
    (
        {("channels", 1, "density"): {-1: 0.1}},
        "cell: channels[1] (kht): density: compartment -1 does not exist",
    ),
    (
        {("channels", 1, "density"): {}},
        "cell: channels[1] (kht): density must be a dict of compartment: "
        "density, with one compartment or more",
    ),
    (LOOP, "cell: the edges make a loop through compartment 1"),
    (
        {"parent": [0, 0], "child": [1, 1]},
        "cell: compartment 1 is the child of two edges (0 and 1): the "
        "edges must make a tree",
    ),
    ({"parent": [0, 2]}, "cell: edge 1 joins compartment 2 to itself"),
    (
        {"parent": [0, 3]},
        "cell: parent[1] is compartment 3, which does not exist: the cell "
        "has 3",
    ),
    (
        {"channels": [{"channel": "kht", "density": {0: 0.1}}] * 65},
        "cell: channels must be a list of at most 64 dicts",
    ),
    (
        {"cap": [0.008] * 100_001},
        "cell: cap must be a list of one number per compartment, 1 to "
        "100000 of them, got 100001",
    ),
    ({"cap": []}, "1 to 100000 of them, got 0"),
    ({"e_k_mv": ...}, "cell: channels[1] (kht): its ion is k, so the cell"),
    ({"e_na_mv": np.nan}, "cell: e_na_mv must be from -200 to 200, got nan"),
    ({"temperature_c": 80.0}, "cell: temperature_c must be from 0 to 50"),
    ({"q10": 0.0}, "cell: q10 must be from 1e-06 to 1e+06, got 0.0"),
    ({"rest_mv": np.nan}, "cell: rest_mv[0] must be finite, got nan"),
    ({"rest_mv": [-68.0, -68.0]}, "cell: rest_mv must have one number per"),
    ({"vlk": ...}, "cell: vlk is missing"),
    ({"celsius": 35.0}, "cell: unknown key 'celsius'"),
    (
        {("channels", 0, "gbar"): 1.0},
        "cell: channels[0]: unknown key 'gbar'",
    ),
    (
        {("channels", 0, "density"): ...},
        "cell: channels[0]: density is missing",
    ),
]


@pytest.mark.parametrize(("changes", "said"), REFUSED)
def test_a_cell_that_is_not_as_described_is_refused_by_name(changes, said):
    with pytest.raises(ValueError, match=re.escape(said)):
        _general.General(one_of(changes), cells.FILES)


NOT_PLAIN = [
    ({"cap": {0.008, 0.009, 0.01}}, "cell: cap"),
    ({"sa": [8750.0, "36", 20.0]}, "cell: sa"),
    ({"vlk": [-68.0, True, -68.0]}, "cell: vlk"),
    ({"parent": [0, 1.5]}, "cell: parent[1] must be a whole number, got 1.5"),
    ({"rest_mv": "-68"}, "cell: rest_mv"),
    ({"e_na_mv": 69 + 0j}, "cell: e_na_mv"),
    ({("channels", 0, "density"): {0: True}}, "density[0]"),
    ({("channels", 0, "density"): {0.0: 1.0}}, "a compartment must be an int"),
    ({("channels", 0, "density"): {True: 1.0}}, "a compartment must be an int"),
]


@pytest.mark.parametrize(("changes", "said"), NOT_PLAIN)
def test_a_value_that_is_no_plain_number_is_refused(changes, said):
    with pytest.raises((TypeError, ValueError), match=re.escape(said)):
        _general.General(one_of(changes), cells.FILES)


def test_what_is_no_dict_or_no_channel_file_is_refused():
    with pytest.raises(TypeError, match="cell must be a dict, got list"):
        _general.General([], cells.FILES)
    with pytest.raises(TypeError, match="must be a mapping of name"):
        _general.General(cells.small(), ["na"])
    with pytest.raises(TypeError, match=r"channels\[0\] \(na\): its file"):
        _general.General(cells.small(), {**cells.FILES, "na": {}})
    with pytest.raises(TypeError, match=r"channels\[0\] must be a dict"):
        _general.General(one_of({("channels", 0): "na"}), cells.FILES)
    with pytest.raises(ValueError, match="stim: unknown key 'node'"):
        _general.General(cells.small(), cells.FILES, {"node": 1})
    with pytest.raises(ValueError, match="stim: stim_type is missing"):
        _general.General(cells.small(), cells.FILES, {"amp": 1.0})
    with pytest.raises(ValueError, match='unknown stim "tone"'):
        _general.General(cells.small(), cells.FILES, {"stim_type": "tone"})
    with pytest.raises(ValueError, match="k=3 is not in 0..3"):
        stim = {"stim_type": "EPSG", "start": 1.0, "stop": 2.0, "k": 3}
        _general.General(cells.small(), cells.FILES, stim)


def test_the_gates_start_settled_at_rest():
    general = _general.General(
        cells.small(rest_mv=[-70.0, -64.0, -58.0]), cells.FILES
    )
    y0 = general.rest()
    assert y0[:3].tolist() == [-70.0, -64.0, -58.0]
    slopes = general(0.0, y0)
    assert np.abs(slopes[3:]).max() <= 1e-13
    # the soma's sodium gates are those of the file at -70 mV
    gates = cells.FILES["na"].version().gates
    where, start = general.places[0, "h"]
    assert where.tolist() == [0, 1, 2]
    assert y0[start] == gates["h"].inf(-70.0)


STEP = {"stim_type": "step", "start": 5.0, "stop": 15.0, "amp": 3000.0}


def test_a_run_gives_every_voltage_and_every_gate():
    general = _general.General(cells.small(), cells.FILES, STEP)
    t, y, stopped = general.run([0.0, 5.0, 15.0, 20.0])
    assert not stopped
    assert (t[0], t[-1]) == (0.0, 20.0)
    assert np.all(np.diff(t) > 0.0)
    assert y.shape == (len(t), general.nstates) == (len(t), 3 + 6 + 1 + 6 + 2)
    assert np.all(np.isfinite(y))
    # the step lifts the soma, and the other compartments with it
    during = (t > 6.0) & (t < 15.0)
    assert np.all(y[during, 0] > y[0, 0] + 1.0)
    assert np.all(y[during, 2] > y[0, 2] + 1.0)
    w = general.gate(y, 2, "w")
    assert w.shape == (len(t), 3)
    assert np.all((w >= 0.0) & (w <= 1.0))
    assert np.all(w[during, 0] > w[0, 0])
    # the same call again, and the cell without its stimulus stays put
    again = general.run([0.0, 5.0, 15.0, 20.0])
    assert np.array_equal(again[1], y)
    quiet = _general.General(cells.small(), cells.FILES)
    _, at_rest, _ = quiet.run([0.0, 20.0])
    assert np.abs(at_rest[:, :3] - at_rest[0, :3]).max() < 1.0


def test_a_run_stops_at_a_spike_and_takes_a_state_to_go_on_from():
    stim = {**STEP, "amp": 20000.0}
    general = _general.General(cells.small(), cells.FILES, stim)
    whole = general.run([0.0, 5.0, 15.0, 20.0])
    assert not whole[2]
    assert whole[1][:, 2].max() > 0.0
    stop = _solve.spike_event(2, 30.0)
    t, y, stopped = general.run([0.0, 5.0, 15.0, 20.0], events=stop)
    assert stopped
    assert 5.0 < t[-1] < 15.0
    assert y[-1, 2] - y[-1, 0] == pytest.approx(30.0, abs=1e-6)
    # a run in two parts is the run in one, to the tolerance
    first = general.run([0.0, 5.0])
    rest = general.run([5.0, 15.0, 20.0], first[1][-1], max_step=2.0)
    assert np.abs(rest[1][-1] - whole[1][-1]).max() < 1e-4
    with pytest.raises(ValueError, match="y0 has 4 entries, expected 18"):
        general.run([0.0, 5.0], np.zeros(4))
    with pytest.raises(ValueError, match="need two edges or more"):
        general.run([0.0])


def test_a_pool_of_workers_gives_the_bits_of_one_process():
    edges = [0.0, 5.0, 15.0, 20.0]
    tasks = [
        (cells.small(), cells.FILES, {**STEP, "amp": amp}, edges, {})
        for amp in (0.0, 2000.0, 8000.0, 20000.0, 50000.0)
    ]
    alone = _parallel.map_tasks(_general.run_task, tasks, workers=1)
    pooled = _parallel.map_tasks(_general.run_task, tasks, workers=3)
    for one, other in zip(alone, pooled, strict=True):
        assert np.array_equal(one[0], other[0])
        assert np.array_equal(one[1], other[1])
        assert one[2] == other[2]
    assert not np.array_equal(alone[0][1][-1], alone[1][1][-1])


THREADS = """
import threading
import numpy as np
from msoaxon import _fast

# a long passive chain: numpy lets the GIL go while it copies a long state
n = 50_000
rhs = _fast._ext.GeneralRhs(
    channels=[], g_lk=np.full(n, 0.0005), vlk=np.full(n, -68.0),
    cap=np.full(n, 0.008), sa=np.full(n, 1000.0), g_ax=np.full(n - 1, 1e-7),
    parent=np.arange(n - 1), child=np.arange(1, n), stim_type="none",
)
y = np.linspace(-70.0, -60.0, n)
# numpy copies each of these for the call
strided = np.repeat(y, 2)[::2]
shifted = np.frombuffer(b"." + y.tobytes(), dtype=np.float64, offset=1)
want = rhs(0.0, y).tobytes()
calls = [
    lambda: rhs(0.0, strided).tobytes() == want,
    lambda: rhs(0.0, shifted).tobytes() == want,
    lambda: rhs(0.0, y).tobytes() == want,
    lambda: rhs.block(0, 0) is None,
    lambda: len(rhs.described()["cap"]) == n,
    lambda: rhs.integrator().nnz == 3 * n - 2,
]
wrong = []

def loop(call):
    for _ in range(100):
        if not call():
            wrong.append(call)

threads = [threading.Thread(target=loop, args=(call,)) for call in calls]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print("ended", len(wrong))
"""


def test_threads_on_one_right_hand_side_end_and_agree():
    # before: a call held a lock while numpy copied its state, and a
    # second thread waited for that lock with the GIL: for ever
    cmd = [sys.executable, "-c", THREADS]
    out = subprocess.run(
        cmd, capture_output=True, text=True, timeout=60, check=False
    )
    assert out.stdout == "ended 0\n", out.stderr


def test_nothing_of_it_is_public():
    public = set(dir(msoaxon))
    assert not public & {"General", "general", "run_task", "table"}
    assert "_general" not in getattr(msoaxon, "__all__", ())


# The review of #618: the ways in that were open. A cell, a stimulus and a
# run's numbers are taken in once, as plain numbers, by name.


class Converts:
    """No number: a conversion of the caller's, which must not run."""

    def __float__(self):
        raise AssertionError("the caller's __float__ ran")

    __index__ = __float__


def built(changes=None, stim=None):
    return _general.General(one_of(changes or {}), cells.FILES, stim)


EVENTS = {
    "stim_type": "Events",
    "ev_t": [1.0],
    "ev_k": [0],
    "ev_g": [5.0],
    "ev_rise": [0.1],
    "ev_decay": [0.2],
    "ev_inv_peak": [1.0],
    "ev_e_rev": [0.0],
}
RAGGED = [[0.008], [0.008, 0.009], [0.008]]
EPSG = {"stim_type": "EPSG", "start": 1.0, "stop": 2.0}
WAYS_IN = {
    "a compartment of 0.9": (
        lambda: built(stim={**EVENTS, "ev_k": [0.9]}),
        "stim: ev_k[0] must be a whole number, got 0.9",
    ),
    "a compartment that is not there": (
        lambda: built(stim={**EVENTS, "ev_k": [3]}),
        "stim: ev_k[0] is compartment 3, which does not exist",
    ),
    "a bool for a time": (
        lambda: built(stim={**STEP, "start": False}),
        "stim: start",
    ),
    "a bool for an amplitude": (
        lambda: built(stim={**STEP, "amp": True}),
        "stim: amp",
    ),
    "a bool for a compartment": (
        lambda: built(stim={**STEP, "stim_type": "EPSG", "k": True}),
        "stim: k",
    ),
    "a compartment of 0.5": (
        lambda: built(stim={**STEP, "stim_type": "EPSG", "k": 0.5}),
        "stim: k must be a whole number",
    ),
    "a conversion for an amplitude": (
        lambda: built(stim={**STEP, "amp": Converts()}),
        "stim: amp",
    ),
    "a number for whole": (
        lambda: built(stim={**STEP, "whole": 1}),
        "stim: whole must be True or False",
    ),
    "a stimulus that is no text": (
        lambda: built(stim={"stim_type": 3}),
        "stim: stim_type must be text",
    ),
    "one event column left out": (
        lambda: built(stim={**EVENTS, "ev_t": None}),
        "go together: pass all seven or none",
    ),
    "a compartment of a stimulus of 2**63": (
        lambda: built(stim={**EPSG, "k": 2**63}),
        "stim: k=9223372036854775808 is not in 0..3",
    ),
    "no edges": (lambda: built().run([]), "need two edges or more"),
    "bools for edges": (lambda: built().run([False, True]), "edges"),
    "text for edges": (lambda: built().run(["0.0", "1.0"]), "edges"),
    "a conversion for an edge": (
        lambda: built().run([0.0, Converts()]),
        "edges",
    ),
    "edges that fall": (
        lambda: built().run([10.0, 0.0]),
        "edges must be two times or more, none before the one before it",
    ),
    "an edge of nan": (
        lambda: built().run([0.0, np.nan]),
        "edges[1] must be finite, got nan",
    ),
    "bools for a state": (
        lambda: built().run([0.0, 1.0], [True] * 18),
        "y0",
    ),
    "a bool for a tolerance": (
        lambda: built().run([0.0, 1.0], rtol=True),
        "rtol",
    ),
    "a bool for a step": (
        lambda: built().run([0.0, 1.0], max_step=True),
        "max_step",
    ),
    "a bool for a time of a call": (
        lambda: built()(True, built().rest()),
        "t",
    ),
    "a compartment of 10**30": (
        lambda: built({"parent": [0, 10**30]}),
        "cell: parent[1] is compartment 1000000000000000019884624838656, "
        "which does not exist: the cell has 3",
    ),
    "a compartment of 2**63": (
        lambda: built({"parent": [0, 2**63]}),
        "cell: parent[1] is compartment 9223372036854775808, which",
    ),
    "a list for one number": (
        lambda: built({"e_na_mv": np.array([69.0])}),
        "cell: e_na_mv must be from -200 to 200, got array([69.])",
    ),
    "a list for a density": (
        lambda: built({("channels", 0, "density"): {0: np.array([1.0])}}),
        "cell: channels[0] (na): density[0] must be a finite number",
    ),
    "a ragged cap": (lambda: built({"cap": RAGGED}), "cell: cap"),
    "a ragged vlk": (lambda: built({"vlk": RAGGED}), "cell: vlk"),
    "a ragged rest": (lambda: built({"rest_mv": RAGGED}), "cell: rest_mv"),
    "a cap too large for a float": (
        lambda: built({"cap": [10**400, 0.008, 0.008]}),
        "cell: cap",
    ),
    "a rest too large for a float": (
        lambda: built({"rest_mv": 10**400}),
        "cell: rest_mv",
    ),
    "a reversal too large for a float": (
        lambda: built({"e_na_mv": 10**400}),
        "cell: e_na_mv",
    ),
    "a density too large for a float": (
        lambda: built({("channels", 0, "density"): {0: 10**400}}),
        "cell: channels[0] (na): density[0]",
    ),
}


def test_a_density_takes_numpys_whole_numbers_as_compartments():
    at = {("channels", 0, "density"): {np.int64(0): 1.0}}
    plain = {("channels", 0, "density"): {0: 1.0}}
    assert np.array_equal(built(at).rest(), built(plain).rest())


@pytest.mark.parametrize("way", WAYS_IN)
def test_a_way_in_is_closed_by_name(way):
    call, said = WAYS_IN[way]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises((TypeError, ValueError), match=re.escape(said)):
            call()


def test_a_long_tree_is_checked_in_a_time_that_grows_with_it():
    # a chain whose root is its last compartment, of the most compartments
    # a cell may have: 0.1 s here, and 39 s when each step of a walk
    # looked through the walk so far
    n = _general.MAX_COMPARTMENTS
    parent, child = np.arange(1, n), np.arange(n - 1)
    began = time.perf_counter()
    _general._tree(parent, child, n)
    # its last edge from compartment 0: a ring of all but the root
    ring = parent.copy()
    ring[-1] = 0
    with pytest.raises(ValueError, match="the edges make a loop through"):
        _general._tree(ring, child, n)
    # a chain from compartment 0 whose second half is a ring
    parent, child = np.arange(n - 1), np.arange(1, n)
    parent[n // 2] = n - 1
    with pytest.raises(ValueError, match="the edges make a loop through"):
        _general._tree(parent, child, n)
    assert time.perf_counter() - began < 10.0


def test_a_file_changed_after_the_cell_was_built_changes_nothing():
    files = copy.deepcopy(cells.FILES)
    general = _general.General(cells.small(), files)
    want = general.rest()
    m = files["na"].versions["code"].gates["m"]
    cells.forced(m.parts["inf"], "mid_mv", 50.0)
    assert np.array_equal(general.rest(), want)
    dict.clear(files["na"].versions["code"].gates)
    assert np.array_equal(general.rest(), want)
    # and the state is still the settled one of the run
    assert np.abs(general(0.0, general.rest())[3:]).max() <= 1e-13


def test_a_file_changed_after_it_was_loaded_is_checked_as_a_file_is():
    files = copy.deepcopy(cells.FILES)
    tau = files["na"].versions["code"].gates["m"].parts["tau_ms"]
    cells.forced(tau, "function", "bogus")
    said = "cell: channels[0] (na): versions.code.gates.m.tau_ms"
    with pytest.raises(ValueError, match=re.escape(said)):
        _general.General(cells.small(), files)
    files = copy.deepcopy(cells.FILES)
    h = files["na"].versions["code"].gates["h"].parts["inf"]
    cells.forced(h, "slope_mv", 0.0)
    said = "cell: channels[0] (na): versions.code.gates.h.inf.slope_mv"
    with pytest.raises(ValueError, match=re.escape(said)):
        _general.General(cells.small(), files)


def test_what_a_cell_hands_out_cannot_be_written_to():
    general = _general.General(cells.small(), cells.FILES)
    want = general.rest()
    where, _ = general.places[0, "m"]
    with pytest.raises(ValueError, match="read-only"):
        where[0] = 999
    general.rest()[:] = 0.0  # a copy
    assert np.array_equal(general.rest(), want)


def test_the_files_come_in_a_plain_dict():
    class Mine(dict):
        def __getitem__(self, name):
            raise AssertionError("the caller's __getitem__ ran")

    with pytest.raises(
        TypeError, match="must be a mapping of name.*a dict; got"
    ):
        _general.General(cells.small(), Mine(cells.FILES))
    with pytest.raises(
        TypeError, match="must be a mapping of name.*a dict; got"
    ):
        _general.General(cells.small(), types.MappingProxyType(cells.FILES))
