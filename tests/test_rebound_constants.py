"""A module constant is rebound between runs fully, or it is refused.

The deep review's A1, A2 and A18.

docs/models.md lets a script rebind a constant between runs
(`multi.V_NA = 74.0`). Each one that does not take effect everywhere (the
Rust parameters, the default morphology, a pool's workers) is refused
(_watch.REFUSED); each one that does is _watch.SUPPORTED. These tests walk
every constant of constants, multi, two, _fast and synaptic, not a list of
those someone thought of.
"""

import concurrent.futures as cf
import copy
import dataclasses
import hashlib
import json
import multiprocessing
import os
import pathlib
import pickle  # noqa: S403
import re
import sys

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _fast,
    _pages,
    _parallel,
    _solve,
    _watch,
    coincidence,
    constants,
    models,
    multi,
    run,
    somatic,
    synaptic,
    two,
)

NAMES = [
    f"{module.removeprefix('msoaxon.')}.{name}"
    for module, name, _ in _watch.constants()
]
SUPPORTED = sorted(_watch.SUPPORTED)
REFUSED = sorted(_watch.REFUSED)


def module_of(full: str):
    short, name = full.split(".", 1)
    return sys.modules[f"msoaxon.{short}"], name


def test_every_constant_is_supported_or_refused_and_none_is_both():
    assert set(NAMES) == _watch.SUPPORTED | set(_watch.REFUSED)
    assert not _watch.SUPPORTED & set(_watch.REFUSED)
    assert set(_watch.REFUSED.values()) <= set(_watch.BOUND)


@pytest.mark.repository("docs/")
def test_the_page_lists_what_can_be_rebound():
    root = pathlib.Path(__file__).resolve().parents[1]
    page = (root / "docs" / "models.md").read_text(encoding="utf-8")
    for full in _watch.SUPPORTED:
        assert f"`{full}`" in page, full


@pytest.mark.parametrize("full", REFUSED)
def test_a_refused_constant_says_why_and_keeps_its_value(full):
    module, name = module_of(full)
    value = getattr(module, name)
    with pytest.raises(AttributeError, match="cannot be rebound") as e:
        setattr(module, name, object())
    assert f"{module.__name__}.{name}" in str(e.value)
    assert _watch.BOUND[_watch.REFUSED[full]] in str(e.value)
    # it names what to use, or says that nothing replaces it
    assert "Instead: " in str(e.value) or "No argument replaces it" in str(
        e.value
    )
    if full in _watch.USE:
        assert _watch.USE[full] in str(e.value)
    assert str(e.value).endswith(
        ". The constants that can be rebound are listed in "
        f"{_pages.named('models.md')}"
    )
    assert _pages.url("models.md") in str(e.value)
    with pytest.raises(AttributeError, match="cannot be rebound"):
        delattr(module, name)
    assert getattr(module, name) is value
    setattr(module, name, value)  # the very object: nothing changes


def test_every_replacement_is_for_a_refused_constant():
    assert set(_watch.USE) <= set(REFUSED)


def test_the_replacements_the_page_gives_work():
    """The 2.0 column of docs/migration-2.0.md, "Constants that a script sets".

    The numbers are what 1.14.0 gave for the 1.x line (the constant set, then
    the fresh builder with_axon()); the first six, to the last bit.
    """
    stim = ("step", 5.0, 8.0, 1500.0, 3, "active-full", 12.0, -68.0, 1)

    def peak(stim=stim, **kw):
        return float(np.max(multi.mso_axon(*stim, **kw)[1][:, 0]))

    m = multi.with_axon()
    for field, want in (
        ("g_na", -61.581538638),
        ("g_klt", -62.473041625),
        ("g_kht", -61.696775997),
        ("g_h", -61.66575119),
        ("g_lk", -61.712257892),
    ):
        morph = dataclasses.replace(m, **{field: getattr(m, field) * 1.2})
        assert peak(morph=morph) == pytest.approx(want, abs=1e-6), field
    morph = dataclasses.replace(m, g_ax=m.g_ax * 100.0 / 200.0)  # R_AXIAL 200
    assert peak(morph=morph) == pytest.approx(-61.689217057, abs=1e-6)
    assert peak(tol=1e-4) == pytest.approx(-61.689308189, abs=1e-6)
    mem = multi.membrane(-68.0, ih_reversal=-40.0)
    assert peak(mem=mem) == pytest.approx(-61.825700222, abs=1e-6)
    plain = ("EPSG", 5.0, 10.0, 60.0, *stim[4:])
    syn = synaptic.SynParams(t_end=12.0, epsg_tau=(0.2, 0.6))
    assert peak(plain, syn=syn) == pytest.approx(-54.707620649, abs=1e-6)
    assert peak(morph=multi.with_axon(diameter=1.0)) == pytest.approx(
        -61.700827587, abs=1e-6
    )
    assert peak(morph=multi.with_axon(node_length=2.0)) == pytest.approx(
        -61.695933329, abs=1e-6
    )
    assert synaptic.Inhibition(g=60.0).g == 60.0
    assert synaptic.Inhibition().g == 40.0  # IPSG_G did not move it in 1.x


def perturbed(full: str):
    """Returns another value for a supported constant."""
    module, name = module_of(full)
    value = getattr(module, name)
    return scaled(value)


def scaled(value):
    if isinstance(value, float):
        return value * 1.03 if value else 0.01
    if isinstance(value, np.ndarray):
        return value * 1.03
    if isinstance(value, dict):
        return {k: scaled(v) if scaled_ok(v) else v for k, v in value.items()}
    if hasattr(value, "_fields"):
        return type(value)(*(scaled(v) if scaled_ok(v) else v for v in value))
    if isinstance(value, tuple | list):
        return type(value)(scaled(v) if scaled_ok(v) else v for v in value)
    raise TypeError(f"no other value for {value!r}")


def scaled_ok(value) -> bool:
    return isinstance(
        value, float | np.ndarray | dict | tuple | list
    ) and not dataclasses.is_dataclass(value)


def digest(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=float).tobytes())
    return h.hexdigest()[:12]


def probes(_=None) -> dict:
    """Runs and values that follow every constant; a task for workers."""

    def trace(cell, stim="step", amp=1500.0):
        return digest(*run(cell, stim, 5.0, 8.0, amp, 12.0))

    def membrane(preset):
        return {"rebalance_rest": True, **preset}

    m = multi
    out = {
        "multi step": trace(Multi(), amp=3000.0),
        "multi rest": trace(Multi(membrane={"rebalance_rest": True}), amp=0.0),
        "multi dend": trace(
            Multi(morph=m.with_dendrites(), membrane={"rebalance_rest": True})
        ),
        "multi axon": trace(Multi(morph=m.with_axon())),
        "multi passive": trace(Multi(model_type="passive")),
        "multi epsg": trace(Multi(), "EPSGpair", 40.0),
        "multi m": trace(
            Multi(
                membrane=membrane({"soma_m_density": 1.0, "ais_m_density": 1.0})
            )
        ),
        "two step": trace(Two(), amp=3000.0),
        "two rest": trace(Two(v0=-60.0), amp=0.0),
        "two epsg": trace(Two(), "EPSGpair", 40.0),
        "gating": digest(
            *(
                f(v)
                for f in (
                    constants.hinf,
                    constants.minf,
                    constants.tauh,
                    constants.taum,
                    constants.pinf,
                    constants.taup,
                    constants.winf,
                    constants.tauw,
                    constants.zinf,
                    constants.tauz,
                    constants.ainf,
                    constants.taua,
                    constants.uinf,
                    constants.tauu,
                )
                for v in (-70.0, -50.0)
            )
        ),
        "height multi": coincidence.axon_spike_height(Multi()),
        "height two": coincidence.axon_spike_height(Two()),
        "relative multi": coincidence.coincident_threshold(
            Multi(), 0.0, criterion=coincidence.Relative(0.5), rel_tol=1e-3
        ),
        "relative two": coincidence.coincident_threshold(
            Two(), 0.0, criterion=coincidence.Relative(0.5), rel_tol=1e-3
        ),
        "current event": repr(synaptic.current_event(1.0, 3, 100.0)),
    }
    for module, label in ((multi, "multi"), (two, "two")):
        for preset in (
            "BAUMANN_2013_VENTRAL_H",
            "KHURANA_2011_H",
            "KHURANA_2012_H",
            "KO_2016_H",
            "NABEL_2019_KHT",
            "SCOTT_2010_NA",
            "GOLDWYN_2019",
        ):
            if hasattr(module, preset):
                settings = dict(getattr(module, preset))
                settings.pop("v0", None)  # a cell's own field
                key = "membrane" if label == "multi" else "params"
                cell = (Multi if label == "multi" else Two)(**{key: settings})
                try:
                    out[f"{label} {preset}"] = trace(cell)
                except (ValueError, TypeError, KeyError) as e:
                    out[f"{label} {preset}"] = type(e).__name__
    out["rest"] = rest_residuals()
    return out


def cold() -> None:
    """Empties every cache that holds a result of a run."""
    _solve.clear_quiet_cache()
    models._membrane.cache_clear()
    coincidence._HEIGHTS.clear()  # (the deep review's C2)


def rest_residuals() -> tuple[bool, bool]:
    """Whether every derivative vanishes at each model's starting rest."""
    mem = multi.membrane(-68.0, rebalance_rest=True)
    x = multi.initial_state(mem.morph, mem, -68.0)
    first = float(np.abs(_fast.quiet(mem, mem.morph)(x)).max())
    params = two.get_params(-68.0, 3, 1, "active-full")
    second = float(
        np.abs(_fast.quiet_two(params)(two.initial_state(params))).max()
    )
    return first < 1e-6, second < 1e-6


def test_the_probes_see_the_defaults_at_rest():
    assert probes()["rest"] == (True, True)


@pytest.mark.parametrize("full", SUPPORTED)
def test_a_supported_constant_is_followed_in_this_process(full, monkeypatch):
    module, name = module_of(full)
    before = probes()
    monkeypatch.setattr(module, name, perturbed(full))
    now = probes()
    # what is cached is what a cold run gives: no stale prefix (#A2's kin)
    cold()
    assert probes() == now, "a cache holds a result of the old constants"
    assert now != before, "no run follows it"
    # the model stays at rest where it should: Rust and Python agree
    assert now["rest"] == (True, True)
    monkeypatch.undo()
    assert probes() == before


@pytest.fixture(scope="module")
def pool():
    with _parallel.process_pool(2) as executor:
        yield executor


def in_workers(pool) -> list[dict]:
    return _parallel.map_tasks(probes, [0, 1], executor=pool)


def test_workers_follow_every_constant_and_come_back(pool):
    before = probes()
    assert in_workers(pool) == [before, before]
    assert _watch.delta() == ()
    for full in SUPPORTED:
        module, name = module_of(full)
        old = getattr(module, name)
        setattr(module, name, perturbed(full))
        try:
            cold()
            now = probes()  # the parent's, cold: what a worker must give
            assert in_workers(pool) == [now, now], full
        finally:
            setattr(module, name, old)
        # the same pool, the constant back: its workers go back as well
        assert in_workers(pool) == [before, before], full
        assert _watch.delta() == ()


def test_one_and_two_workers_agree_where_the_page_says_they_differ():
    # the deep review's A2: 69 mV and 74 mV, one worker and two
    cell = Multi(membrane={"rebalance_rest": True})
    for v_na, expected in ((69.0, 3792.7896184504), (74.0, 3682.8295100689)):
        multi.V_NA = v_na
        try:
            rows = [
                msoaxon.batch(somatic.rheobase_current, [cell, cell], workers=w)
                for w in (1, 2)
            ]
        finally:
            multi.V_NA = 69.0
        assert rows[0] == rows[1]
        assert rows[0][0]["value"] == pytest.approx(expected, rel=1e-9)


def test_the_na_slope_is_one_value_in_python_and_rust(unlocked, monkeypatch):
    # the deep review's A1: Python read the slope, Rust held 7.77. The slope
    # is refused now (Two's fractions were computed from it), so this is for
    # whoever lifts the refusal, as the tests of the key do
    monkeypatch.setattr(constants, "NA_H_SLOPE", 5.0)
    assert _fast._gating()["hinf_k"] == 5.0


def test_nothing_is_sent_or_changed_at_the_defaults():
    assert _watch.delta() == ()
    assert _parallel._sendable() == ()


def test_a_constant_that_cannot_go_to_a_worker_is_named(monkeypatch):
    monkeypatch.setattr(multi, "V_NA", lambda: 69.0)  # a closure: no pickle
    with pytest.raises(TypeError, match=r"multi\.V_NA .*cannot go to a worker"):
        _parallel._sendable()


def test_adopt_sets_and_restores(monkeypatch):
    wanted = (("msoaxon.multi", "V_NA", 71.0),)
    _watch.adopt(wanted)
    try:
        assert multi.V_NA == 71.0
        assert _watch.delta() == wanted
    finally:
        _watch.adopt(())
    assert multi.V_NA == 69.0
    assert _watch.delta() == ()


def test_the_message_names_a_constant_by_its_module():
    with pytest.raises(
        AttributeError, match=re.escape("msoaxon.constants.G_NA")
    ):
        constants.G_NA = constants.G_NA * 1.1


# --- a pool of its own: submit() and map() carry the constants (review of #410)


def seen_v_na(_=None) -> float:
    return multi.V_NA


def boom(_=None):
    raise RuntimeError("a task that fails")


def test_a_pool_submit_carries_the_constants_and_puts_them_back():
    cell = Multi(membrane={"rebalance_rest": True})
    with _parallel.process_pool(2) as pool:
        here = [pool.submit(seen_v_na).result() for _ in range(4)]
        assert here == [69.0] * 4
        multi.V_NA = 74.0
        try:
            # old: the workers' own 69.0 (submit sent nothing)
            assert [pool.submit(seen_v_na).result() for _ in range(4)] == [
                74.0
            ] * 4
            assert list(pool.map(seen_v_na, range(4))) == [74.0] * 4
            far = pool.submit(somatic.rheobase_current, cell).result()
            assert far == pytest.approx(3682.8295100689, rel=1e-9)
            assert far == somatic.rheobase_current(cell)
        finally:
            multi.V_NA = 69.0
        # old: a worker that ran a task at 74 kept it
        assert [pool.submit(seen_v_na).result() for _ in range(4)] == [69.0] * 4
        multi.V_NA = 76.0
        try:
            with pytest.raises(RuntimeError, match="a task that fails"):
                pool.submit(boom).result()
        finally:
            multi.V_NA = 69.0
        # old: 76.0, left by the task that failed
        assert [pool.submit(seen_v_na).result() for _ in range(4)] == [69.0] * 4
    assert _watch.delta() == ()


def test_the_constants_come_back_after_a_failed_map_task(pool):
    multi.V_NA = 71.0
    try:
        with pytest.raises(RuntimeError):
            _parallel.map_tasks(boom, [0, 1], executor=pool)
    finally:
        multi.V_NA = 69.0
    assert (
        _parallel.map_tasks(seen_v_na, [0, 1, 2, 3], executor=pool)
        == [69.0] * 4
    )


def test_the_delta_is_empty_again_at_the_cost_of_a_comparison():
    multi.V_NA = 74.0
    multi.V_NA = 69.0
    assert _watch.delta() == ()
    assert _watch.changes() == _watch._sealed  # nothing to compare any more


# --- a membrane built before a change of the reversals (review of #410)


def test_a_membrane_built_before_the_reversals_changed_is_refused(monkeypatch):
    mem = multi.membrane(-68.0, rebalance_rest=True)
    args = ("step", 5.0, 8.0, 1500.0, 3, "active-full", 12.0, -68.0, 1)
    before = multi.mso_axon(*args, mem=mem)
    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_K", -85.0)
    # old: it ran, off its rest (the residual was 4.4 nA at 3% of V_K)
    with pytest.raises(ValueError, match=r"built with V_NA, V_K, V_H"):
        multi.mso_axon(*args, mem=mem)
    fresh = multi.membrane(-68.0, rebalance_rest=True)
    multi.mso_axon(*args, mem=fresh)
    # a cell builds its membrane for the run's constants
    assert probes()["rest"] == (True, True)
    monkeypatch.undo()
    again = multi.mso_axon(*args, mem=mem)
    assert np.array_equal(again[1], before[1])


# --- the rule itself, by script: a constant is supported if it is the same
# --- as the constant set in the source, before anything derives from it


CHILD = """
import json, sys, warnings
warnings.simplefilter("ignore")
sys.path[:0] = [sys.argv[1], sys.argv[2]]
import test_rebound_constants as t
from msoaxon import _watch
if sys.argv[3] != "-":
    module, name = sys.argv[3].rsplit(".", 1)
    with _watch.unlocked():
        setattr(sys.modules["msoaxon." + module], name, float(sys.argv[4]))
print("@@" + json.dumps(t.probes(), default=str))
"""


def edited_source(text: str, name: str, value: float) -> str:
    """Returns the module text with `name` set to value where it is made."""
    one = re.subn(rf"(?m)^{name} = [^\n]*$", f"{name} = {value!r}", text)
    if one[1]:
        return one[0]
    for found in re.finditer(r"(?m)^([A-Za-z_, ]+) = ([^\n#]*)$", text):
        names = [x.strip() for x in found.group(1).split(",")]
        values = [x.strip() for x in found.group(2).split(",")]
        if name in names and len(names) == len(values) > 1:
            values[names.index(name)] = repr(value)
            return (
                text[: found.start(2)]
                + ", ".join(values)
                + text[found.end(2) :]
            )
    raise AssertionError(f"{name} is not made by one line")


def probed(root, tests, what: str, value: float) -> dict:
    import subprocess  # noqa: PLC0415

    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", CHILD, str(root), str(tests), what, repr(value)],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [x for x in done.stdout.splitlines() if x.startswith("@@")]
    assert lines, done.stderr[-2000:]
    return json.loads(lines[-1][2:])


@pytest.mark.parametrize("full", SUPPORTED)
def test_a_supported_constant_equals_the_constant_set_in_the_source(
    full, tmp_path
):
    # the rule (a): nothing is derived from it, here or in Rust. If something
    # were, the package whose source has the new value (everything derived
    # from it recomputed at the import) would differ from one rebound later.
    import shutil  # noqa: PLC0415

    # where the package is, which is not beside the tests of an sdist
    repo = pathlib.Path(multi.__file__).resolve().parents[1]
    short, name = full.split(".", 1)
    value = getattr(module_of(full)[0], name) * 1.03
    shutil.copytree(
        repo / "msoaxon",
        tmp_path / "msoaxon",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    path = tmp_path / "msoaxon" / f"{short}.py"
    path.write_text(
        edited_source(path.read_text(encoding="utf-8"), name, value),
        encoding="utf-8",
    )
    tests = pathlib.Path(__file__).parent
    truth = probed(tmp_path, tests, "-", 0.0)
    rebound = probed(repo, tests, full, value)
    assert rebound == truth
    assert truth != probed(repo, tests, "-", 0.0), "it changes nothing"


# --- review of #419: threads, copies, ih_reversal


def test_a_thread_executor_leaves_the_callers_constants_alone(monkeypatch):

    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_NA", 74.0)
    cell = msoaxon.Multi(membrane={"rebalance_rest": True})
    seen = []

    def read(c):
        seen.append(multi.V_NA)
        return somatic.rheobase_current(c)

    with cf.ThreadPoolExecutor(1) as pool:
        rows = msoaxon.batch(read, [cell], executor=pool)
    assert multi.V_NA == 74.0  # old: the worker's clean-up put back 69
    assert seen == [74.0]
    assert rows[0]["value"] == pytest.approx(
        somatic.rheobase_current(cell), rel=1e-12
    )


def test_threads_and_nested_calls_do_not_touch_the_constants(monkeypatch):

    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_NA", 74.0)
    wanted = _watch.delta()
    here = _parallel._here()
    levels = []

    def inner():
        with _parallel._under(wanted, here):  # a nested call, same process
            levels.append(multi.V_NA)

    def task():
        with _parallel._under(wanted, here):
            inner()
            levels.append(multi.V_NA)

    with cf.ThreadPoolExecutor(4) as pool:
        for f in [pool.submit(task) for _ in range(8)]:
            f.result()
    assert set(levels) == {74.0}
    assert multi.V_NA == 74.0


def test_a_process_is_known_by_more_than_its_id(monkeypatch):
    """Two processes can have one id, in containers or on a cluster (#449).

    Old code: a task sent from a process with this one's id took itself for
    a task of the sender's own and left the constants as it found them, so
    it ran on the worker's and not the sender's.
    """
    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_NA", 74.0)
    sent = _watch.delta()  # what the other process has and sends
    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_NA", 71.0)  # this "worker" has another
    pid, mark = _parallel._here()
    assert pid == os.getpid() and len(mark) == 32
    seen = []
    with _parallel._under(sent, (pid, "another process's mark")):
        seen.append(multi.V_NA)
    assert seen == [74.0]  # old: 71.0
    assert multi.V_NA == 69.0  # and the import's after, as in any worker
    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_NA", 71.0)
    with _parallel._under(sent, (pid, mark)):  # this very process: untouched
        seen.append(multi.V_NA)
    assert seen == [74.0, 71.0]
    assert multi.V_NA == 71.0
    # a call carries its sender's whole name, not the id alone
    carry = _parallel._Carry(len, sent, _parallel._here())
    assert pickle.loads(pickle.dumps(carry)).sender == (pid, mark)  # noqa: S301
    assert _parallel._Carry(len).sender == (-1, "")


def _marks(queue):
    queue.put(_parallel._here())


@pytest.mark.skipif(
    "fork" not in multiprocessing.get_all_start_methods(),
    reason="this platform has no fork",
)
def test_a_forked_child_has_a_mark_of_its_own():
    # a fork copies the module, and with it the parent's mark
    context = multiprocessing.get_context("fork")
    queue = context.Queue()
    child = context.Process(target=_marks, args=(queue,))
    child.start()
    pid, mark = queue.get(timeout=60)
    child.join(timeout=60)
    assert pid != os.getpid()
    assert mark != _parallel._here()[1]


def test_a_spawned_worker_has_a_mark_of_its_own():
    with _parallel.process_pool(1) as pool:
        pid, mark = pool.submit(_parallel._here).result()
    assert (pid, mark) != _parallel._here()
    assert mark != _parallel._here()[1]


def test_a_copy_of_a_membrane_keeps_what_it_was_built_for(monkeypatch):

    mem = multi.membrane(-68.0, rebalance_rest=True)
    args = ("step", 5.0, 8.0, 1500.0, 3, "active-full", 12.0, -68.0, 1)
    copies = {
        "replace": dataclasses.replace(mem),
        "replace with a change": dataclasses.replace(mem, v0=-68.0),
        "copy": copy.copy(mem),
        "deepcopy": copy.deepcopy(mem),
        "pickle": pickle.loads(pickle.dumps(mem)),  # noqa: S301,
    }
    for name, one in copies.items():
        assert one.reversals == mem.reversals, name
    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_K", -85.0)
    for name, one in copies.items():
        with pytest.raises(ValueError, match="built with V_NA"):
            multi.mso_axon(*args, mem=one)
        assert name  # old: replace() lost the record and it ran off its rest


def test_ih_reversal_is_between_the_reversals_of_now(monkeypatch):
    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_K", -80.0)
    with pytest.raises(ValueError, match=r"between E_K \(-80 mV\)"):
        multi.membrane(-68.0, ih_reversal=-85.0)
    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_K", -90.0)
        monkeypatch.setattr(multi, "V_NA", 74.0)
    multi.membrane(-68.0, ih_reversal=70.0)  # old: refused
    with pytest.raises(ValueError, match="ih_reversal"):
        multi.membrane(-68.0, ih_reversal=75.0)


def test_a_membrane_with_its_own_h_reversal_does_not_follow_v_h(monkeypatch):
    own = multi.membrane(-68.0, rebalance_rest=True, ih_reversal=-40.0)
    follows = multi.membrane(-68.0, rebalance_rest=True)
    args = ("step", 5.0, 8.0, 1500.0, 3, "active-full", 12.0, -68.0, 1)
    with _watch.unlocked():
        monkeypatch.setattr(multi, "V_H", -32.0)
    multi.mso_axon(*args, mem=own)  # old: refused, though nothing in it moves
    with pytest.raises(ValueError, match="built with V_NA"):
        multi.mso_axon(*args, mem=follows)
