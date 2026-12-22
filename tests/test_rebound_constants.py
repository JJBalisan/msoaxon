"""A module constant is rebound between runs fully, or it is refused.

The deep review's A1, A2 and A18.

docs/models.md lets a script rebind a constant between runs
(`multi.V_NA = 74.0`). Each one that does not take effect everywhere (the
Rust parameters, the default morphology, a pool's workers) is refused
(_watch.REFUSED); each one that does is _watch.SUPPORTED. These tests walk
every constant of constants, multi, two, _fast and synaptic, not a list of
those someone thought of.
"""

import dataclasses
import hashlib
import pathlib
import re
import sys

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _fast,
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

# a constant that no result follows: how many stability verdicts are kept
NO_RESULT = {"multi._STABILITY_SIZE", "two._STABILITY_SIZE"}


def module_of(full: str):
    short, name = full.split(".", 1)
    return sys.modules[f"msoaxon.{short}"], name


def test_every_constant_is_supported_or_refused_and_none_is_both():
    assert set(NAMES) == _watch.SUPPORTED | set(_watch.REFUSED)
    assert not _watch.SUPPORTED & set(_watch.REFUSED)
    assert set(_watch.REFUSED.values()) <= set(_watch.BOUND)


def test_the_page_lists_what_can_be_rebound():
    page = pathlib.Path("docs/models.md").read_text(encoding="utf-8")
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
    with pytest.raises(AttributeError, match="cannot be rebound"):
        delattr(module, name)
    assert getattr(module, name) is value
    setattr(module, name, value)  # the very object: nothing changes


def test_every_replacement_is_for_a_refused_constant():
    assert set(_watch.USE) <= set(REFUSED)


def test_the_replacements_the_page_gives_work():
    """The calls of docs/migration-2.0.md, section "Constants"."""
    import dataclasses  # noqa: PLC0415

    def peak(cell, **kw):
        stim = ("step", 5.0, 8.0, 1500.0, 12.0)
        return float(np.max(run(cell, *stim, **kw)[1]))

    base = peak(Multi())
    m = multi.with_axon()
    for field in ("g_na", "g_klt", "g_kht", "g_h", "g_lk", "sa", "cap"):
        a = getattr(m, field).copy()
        a[0] *= 1.2
        cell = Multi(morph=dataclasses.replace(m, **{field: a}))
        assert peak(cell) != base, field
    for knob in ("soma_klt_scale", "ih_density_scale", "ais_cap_scale"):
        assert peak(Multi(membrane={knob: 1.2})) != base, knob
    for kw in (
        {"diameter": 1.0},
        {"internode_length": 120.0},
        {"node_length": 2.0},
        {"ais_length": 40.0},
        {"myelin_cap": 0.02},
    ):
        assert peak(Multi(morph=multi.with_axon(**kw))) != base, kw
    assert peak(Multi(tol=1e-4)) != base
    two_base = peak(Two())
    for kw in (
        {"h1": 0.05},
        {"gNa2": 5.0},
        {"gKHT": 0.2},
        {"area_ratio": 0.003},
    ):
        assert peak(Two(params=kw)) != two_base, kw
    stim = ("EPSG", 1.0, 5.0, 1.3e7, 12.0)
    plain = synaptic.SynParams(t_end=12.0)
    slow = synaptic.SynParams(t_end=12.0, epsg_tau=(0.2, 0.6))
    assert not np.array_equal(
        run(Multi(), *stim, syn=plain)[1], run(Multi(), *stim, syn=slow)[1]
    )


def perturbed(full: str):
    """Returns another value for a supported constant."""
    module, name = module_of(full)
    value = getattr(module, name)
    if full == "multi.ACTIVE_GATES":
        return {**value, "active-full": (1, 1, 0, 1, 1, 1)}
    if full == "multi.LUMPED":
        return multi.with_axon(internode_length=90.0)
    if full in NO_RESULT:
        return 32
    if full == "multi.MAX_STEP_FRACTION":
        return value * 0.05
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
        "default morph": digest(multi._default_morph().g_ax),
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
    if full in NO_RESULT:
        assert now == before
    else:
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


def test_the_na_slope_reaches_the_rust_side(monkeypatch):
    # the deep review's A1: Python's slope, 5, and Rust's, once 7.77
    monkeypatch.setattr(constants, "NA_H_SLOPE", 5.0)
    assert _fast._gating()["hinf_k"] == 5.0
    assert probes()["rest"] == (True, True)


def test_the_default_morphology_follows_the_axial_resistivity(monkeypatch):
    # the deep review's A18: it was frozen at the import
    assert multi._default_morph() is multi.LUMPED
    old = multi.LUMPED
    stim = ("step", 5.0, 8.0, 1500.0, 12.0)
    base = run(Multi(), *stim)
    monkeypatch.setattr(multi, "R_AXIAL", 200.0)
    default = run(Multi(), *stim)
    built = run(Multi(morph=multi.with_axon()), *stim)
    assert not np.array_equal(default[1], base[1])
    assert np.array_equal(default[1], built[1])  # the fresh default builder
    # what is explicit stays as it was built
    assert np.array_equal(run(Multi(morph=old), *stim)[1], base[1])
    monkeypatch.undo()
    assert multi._default_morph() is multi.LUMPED
    assert np.array_equal(run(Multi(), *stim)[1], base[1])


def test_a_rebound_morphology_is_the_default(monkeypatch):
    other = multi.with_axon(internode_length=90.0)
    monkeypatch.setattr(multi, "LUMPED", other)
    assert multi._default_morph() is other


def test_nothing_is_sent_or_changed_at_the_defaults():
    assert _watch.delta() == ()
    assert multi._default_morph() is multi.LUMPED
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
