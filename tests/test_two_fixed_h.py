"""two_cpt's fixed h conductance `gh` (#246), off by default."""

import dataclasses
import math

import numpy as np
import pytest

import msoaxon
from msoaxon import _common, _fast, coincidence, constants as C, synaptic, two

needs_ext = pytest.mark.skipif(
    not _fast.available(), reason="needs the msoaxon-fast extension"
)
pytestmark = pytest.mark.filterwarnings("ignore::msoaxon._fast.DriftWarning")

FIXED = ("KHURANA_2012_H", "KO_2016_H")
NONE = _common.stimulus("none", 0, 0, 0, 1, synaptic.SynParams())


def _params(v0=-68.0, node=3, model_type="active-full", **kw):
    return two.get_params(v0, node, 1, model_type, **kw)


@pytest.mark.parametrize("node", [3, 5, 9])
@pytest.mark.parametrize("name", FIXED)
def test_the_presets_are_70_ns_at_every_rest(name, node):
    for v0 in (-75.0, -68.0, -58.0):
        P, base = (_params(v0, node, **k) for k in (getattr(two, name), {}))
        assert P.gh1 + P.gh2 == pytest.approx(70.0, rel=1e-14)
        # split as the shared h is
        assert P.gh1 * base.gh2 == pytest.approx(P.gh2 * base.gh1, rel=1e-12)
        assert (P.gh2 == 0.0) == (C.H_FRAC[node - 1] == 0.0)


def test_gh_replaces_the_h_shares_and_moves_nothing_else():
    """The leak keeps its value: h's share does not move into it."""
    for v0 in (-68.0, -58.0):
        P, base = _params(v0, gh=70.0), _params(v0)
        for f in dataclasses.fields(P):
            same = getattr(P, f.name) == getattr(base, f.name)
            assert same == (f.name not in ("gh1", "gh2", "Ih0_1", "Ih0_2")), f
        for k in ("1", "2"):
            want = getattr(P, "gh" + k) * C.ainf(v0) * (v0 - P.Vh)
            assert getattr(P, "Ih0_" + k) == pytest.approx(want, rel=1e-12)


def test_the_shared_conductance_given_as_gh_is_the_default_model():
    base = _params()
    P = _params(gh=base.gh1 + base.gh2)
    assert dataclasses.astuple(P) == pytest.approx(
        dataclasses.astuple(base), rel=1e-12
    )


def test_gh_0_takes_h_out():
    P = _params(gh=0.0)
    assert (P.gh1, P.gh2, P.Ih0_1, P.Ih0_2) == (0.0, 0.0, 0.0, 0.0)
    assert P.glk1 == _params().glk1
    for model_type in ("passive", "active-KLT"):  # no h to take out
        P = _params(model_type=model_type, gh=0.0)
        assert dataclasses.astuple(P) == dataclasses.astuple(
            _params(model_type=model_type)
        )


def test_the_documented_resting_conductances():
    """PYTHON.md, "Whole-cell h presets": the soma's total at rest [nS]."""
    got = {}
    for name in ("", *FIXED):
        for v0 in (-68.0, -58.0):
            P = _params(v0, **(getattr(two, name) if name else {}))
            h = P.gh1 * C.ainf(v0, P.ih_vhalf, P.ih_k)
            got[name, v0] = round((1 - C.H_FRAC[0]) * P.gTot1 + h)
    assert list(got.values()) == [99, 99, 114, 92, 101, 82]


@pytest.mark.parametrize("name", FIXED)
@pytest.mark.parametrize("v0", [-75.0, -58.0])
def test_rest_stays_at_v0(name, v0):
    P = _params(v0, **getattr(two, name))
    d = two._rhs(0.0, two.initial_state(P), P, "none", NONE)
    assert np.abs(d).max() < 1e-9
    t, x = two.two_cpt(
        "step", 0, 1, 0.0, 3, "active-full", 50, v0, 1, **getattr(two, name)
    )
    np.testing.assert_allclose(x[:, :2], v0, atol=1e-6)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"gh": -1.0}, "gh must be >= 0"),
        ({"gh": math.nan}, "gh must be >= 0"),
        ({"gh": math.inf}, "gh must be finite"),
        ({"gh": 1e308}, "gh=1e.308 gives an infinite h current"),
        ({"gh": 70.0, "h1": 0.3}, "pass gh or the h shares h1 and h2"),
        ({"gh": 70.0, "h2": 0.3}, "pass gh or the h shares h1 and h2"),
        ({"gh": 0.0, "h1": 0.0}, "pass gh or the h shares h1 and h2"),
        ({"gh": 70.0, "model_type": "active-KLT"}, "gh needs a model type"),
        ({"gh": 70.0, "model_type": "passive"}, "gh needs a model type"),
    ],
)
def test_errors_name_the_setting(kw, match):
    with pytest.raises(ValueError, match=match):
        _params(**kw)
    mt = kw.pop("model_type", "active-full")
    with pytest.raises(ValueError, match=match):
        two.two_cpt("step", 0, 1, 0.0, 3, mt, 1.0, -68.0, 1, **kw)


@pytest.mark.parametrize("model_type", ["active-H", "active-KLT+H"])
def test_the_other_model_types_with_h_take_it(model_type):
    P = _params(model_type=model_type, gh=70.0)
    assert P.gh1 + P.gh2 == pytest.approx(70.0)


def test_a_gate_shut_at_rest_is_no_hole_with_gh():
    """Without gh it has no maximal conductance and is refused."""
    P = _params(gh=70.0, ih_slope=0.01)
    assert (P.gh1 + P.gh2, P.Ih0_1) == (pytest.approx(70.0), 0.0)
    assert np.isfinite(dataclasses.astuple(P)).all()


def test_the_cell_object_and_the_caches_tell_gh_apart():
    cells = [msoaxon.Two(params=p) for p in ({}, {"gh": 70.0}, {"gh": 71.0})]
    assert len(set(cells)) == 3
    keys = set()
    for cell in cells:
        model, v0, node, kw = msoaxon.models._args(cell)
        keys.add(coincidence._height_key(model, node, v0, (0.1, 0.18), kw))
    assert len(keys) == 3
    th = [coincidence.coincident_threshold(c) for c in (*cells, cells[0])]
    assert th[0] == th[3] and len({round(x, 3) for x in th}) == 3
    # _warn_if_unstable's cache
    two._STABILITY.clear()
    for gh in (None, 70.0, 71.0):
        two._warn_if_unstable(_params(gh=gh), NONE, 3, -68.0)
    assert len(two._STABILITY) == 3


@needs_ext
@pytest.mark.parametrize("name", FIXED)
@pytest.mark.parametrize("v0", [-68.0, -58.0])
def test_fast_and_native_match_exact(name, v0):
    args = ("EPSGpair", 5, 5.2, 120.0, 3, "active-full", 15, v0, 1)
    grid = np.linspace(0, 15, 301)
    te, xe = two.two_cpt(*args, mode="exact", **getattr(two, name))
    want = np.interp(grid, te, xe[:, 1])
    assert want.max() > v0 + 20
    for mode in ("fast", "native"):
        t, x = two.two_cpt(*args, mode=mode, **getattr(two, name))
        got = np.interp(grid, t, x[:, 1])
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=5e-3)
