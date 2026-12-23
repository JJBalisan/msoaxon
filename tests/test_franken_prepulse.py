"""scripts/franken_prepulse.py: Franken et al 2015's own protocol (#436)."""

import argparse
import importlib.util
import pathlib

import numpy as np
import pytest

import msoaxon
from msoaxon import coincidence, synaptic

ONE = {"workers": 1}


@pytest.fixture(scope="module")
def script():
    path = pathlib.Path(__file__).parents[1] / "scripts" / "franken_prepulse.py"
    spec = importlib.util.spec_from_file_location("franken_prepulse", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def size(script):
    """The pre-pulse of a 3 mV EPSP in the two-compartment model [nS]."""
    return script.prepulse_size(msoaxon.Two(), 3.0)


def test_the_defaults_are_the_papers_protocol(script):
    a = script.arguments([])
    assert (a.epsp, a.leads) == (3.0, (1.0, 0.75, 0.5))
    assert script.TAU == (0.1, 0.18) == synaptic.EPSG_TAU
    assert (a.trials, a.amp_cv, a.jitter, a.seed) == (200, 0.03, 0.015, 0)
    assert (a.rel_tol, a.max_step, a.sensitivity) == (1e-4, None, False)
    assert script.FRANKEN_NS == {1.0: (7.2, 1.0), 0.75: (6.6, 1.3)}


def test_the_options_are_read(script):
    a = script.arguments(
        [
            *("--epsp", "2", "--leads", "1", "0.25", "--trials", "0"),
            *("--rel-tol", "1e-5", "--max-step", "0.01", "--seed", "3"),
            *("--amp-cv", "0.05", "--jitter", "0", "--sensitivity"),
        ]
    )
    assert (a.epsp, a.leads, a.trials) == (2.0, (1.0, 0.25), 0)
    assert (a.rel_tol, a.max_step, a.seed) == (1e-5, 0.01, 3)
    assert (a.amp_cv, a.jitter, a.sensitivity) == (0.05, 0.0, True)
    quick = script.arguments(["--quick"])
    assert (quick.rel_tol, quick.trials) == (1e-2, 8)


@pytest.mark.parametrize(
    "bad",
    [
        ("--epsp", "0"),
        ("--leads", "-1"),
        ("--rel-tol", "0"),
        ("--max-step", "-0.1"),
        ("--trials", "-1"),
    ],
)
def test_a_setting_out_of_range_is_refused(script, bad, capsys):
    with pytest.raises(SystemExit):
        script.arguments(list(bad))
    assert bad[0] in capsys.readouterr().err


def test_the_source_scales_the_main_epsg_only(script):
    alone = script.MainAfterPre()(0.0, 90.0)
    assert alone == (synaptic.Event(script.START, 1, 90.0, script.TAU),)
    pre, main = script.MainAfterPre(0.75, 16.0)(0.0, 90.0)
    assert (pre.t, pre.g, pre.node) == (script.START - 0.75, 16.0, 1)
    assert (main.t, main.g) == (script.START, 90.0)
    assert script.MainAfterPre(0.75, 16.0)(0.0, 45.0)[0] == pre


def test_the_prepulse_is_sized_by_its_epsp(script, size):
    cell = msoaxon.Two()
    assert script.epsp(cell, size) == pytest.approx(3.0, abs=1e-3)
    assert 10 < size < 25
    # a larger EPSP needs a larger EPSG, and none is no EPSP
    assert script.prepulse_size(cell, 4.0) > size
    assert script.epsp(cell, 0.0) == 0.0
    with pytest.raises(ValueError, match="must be > 0 mV"):
        script.prepulse_size(cell, 0.0)


def test_one_main_epsg_is_the_pair_at_twice_its_peak(script, size):
    """Two EPSGs at one onset and site add to one: the package's own table."""
    cell = msoaxon.Two()
    th0, (th,) = script.thresholds(cell, size, (1.0,), rel_tol=1e-4)
    pair0, (pair,) = coincidence.prepulse_coincident_thresholds(
        cell, (-1.0,), g_pre=size, rel_tol=1e-4, **ONE
    )
    assert th0 == pytest.approx(2 * pair0, rel=3e-4)
    assert th == pytest.approx(2 * pair, rel=3e-4)
    assert th - th0 > 10  # the pre-pulse raises the threshold


def test_the_half_point_of_amplitude_noise_is_the_threshold(script, size):
    """Trial i spikes if amp * x_i reaches the threshold: no new physics."""
    cell, n, cv = msoaxon.Two(), 9, 0.03
    kw = {"n_trials": n, "amp_cv": cv, "jitter": 0.0, "seed": 5, **ONE}
    th0, (th,) = script.thresholds(cell, size, (0.75,))
    x = np.sort(np.random.default_rng(5).normal(1.0, cv, n))
    # half of 9 or more: the 5 largest factors must reach the threshold
    expected = 1 / x[4]
    for lead, near in ((None, th0), (0.75, th)):
        half = script.half_point(cell, lead, size, near, **kw)
        assert half == pytest.approx(near * expected, rel=5e-4)
    # the draws are the seed's: another seed, another point
    other = script.half_point(cell, None, size, th0, **{**kw, "seed": 6})
    assert other != pytest.approx(th0 * expected, rel=1e-6)


def test_the_half_point_must_be_in_its_bracket(script, size):
    kw = {"n_trials": 2, "amp_cv": 0.0, "jitter": 0.0, "seed": 0, **ONE}
    with pytest.raises(ValueError, match="50% point is not between"):
        script.half_point(msoaxon.Two(), None, size, 10.0, **kw)


def test_the_prepulse_leaves_klt_open_at_the_main_onset(script, size):
    left = script.left_at_onset(msoaxon.Two(), 1.0, size)
    # the EPSP is over (within 0.2 mV of rest), the KLT it opened is not
    assert abs(left["depolarisation"]) < 0.2
    assert 1.15 < left["klt"] < 1.5
    assert 0.9 < left["na"] < 1.0


def test_the_sensitivity_rows_change_one_thing_each(script, capsys):
    rows = script.variants()
    assert sum(name.endswith("as above") for name in rows) == 2
    changed = [extra for _, extra in rows.values() if extra]
    assert all(len(extra) == 1 for extra in changed)
    a = argparse.Namespace(
        leads=(1.0, 0.75, 0.5),
        quick=True,
        epsp=3.0,
        rel_tol=1e-2,
        max_step=None,
    )
    out = script.sensitivity(a)
    assert set(out) == {k for k in rows if k.startswith("2-cpt")}
    assert all(
        x["leads_ms"] == [1.0, 0.75] for x in out.values()
    )  # the paper's
    # with KLT it is the pre-pulse that raises the threshold; with a leak
    # in its place the pre-pulse lowers it
    assert min(out["2-cpt, as above"]["rise"]) > 10
    assert max(out["2-cpt, KLT replaced by equal leak"]["rise"]) < 0
    assert "rise / pre-pulse" in capsys.readouterr().out
