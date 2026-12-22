"""The settled stop: a run ends once the reference says that it has settled."""

import against_reference
import numpy as np
import pytest

from msoaxon import (
    Multi,
    SynParams,
    Two,
    _common,
    _dispatch,
    _solve,
    models,
    multi,
    run,
    somatic,
    two,
)

D = multi.with_dendrites()
LAT, MED = int(D.lateral[2]), int(D.medial[2])
# (model, stim, start, stop, I, node, t_end, v0, input_node), factor, kw
RUNS = {
    "multi EPSGpair sub": (
        ("multi", "EPSGpair", 5, 5.3, 20.0, 3, 20, -68.0, 1),
        10,
        {},
    ),
    "multi EPSGpair near": (
        ("multi", "EPSGpair", 5, 5.1, 48.0, 3, 20, -68.0, 1),
        10,
        {},
    ),
    "multi ramp factor 30": (
        ("multi", "ramp", 5, 8, 3000.0, 3, 30, -68.0, 1),
        30,
        {},
    ),
    "multi dendrites bilateral": (
        ("multi", "EPSGbilateral", 5, 5.1, 30.0, 3, 20, -68.0, LAT),
        10,
        {"morph": D, "input_node2": MED},
    ),
    "two EPSGpair near": (
        ("two", "EPSGpair", 5, 5.1, 47.0, 3, 20, -68.0, 1),
        10,
        {},
    ),
    "two ramp factor 30": (
        ("two", "ramp", 5, 8, 3000.0, 3, 30, -68.0, 1),
        30,
        {},
    ),
}


# of these only the last is held back by the half margin: the axon is driven
# and still 5 mV above the soma when the input ends
SETTLES = {name: (*run, 0.01) for name, run in RUNS.items()} | {
    "two ramp into the axon": (
        ("two", "ramp", 5, 8, 200.0, 3, 9, -58.0, 3),
        7,
        {},
        0.001,
    )
}


@pytest.mark.parametrize("name", sorted(SETTLES))
def test_a_run_settles_when_the_reference_does(name):
    """The end of a native run is where the reference's condition first holds.

    That is: the input is over, axon - soma is below factor / 2 and does not
    grow, and every voltage is below -50 mV and falls. The reference is read
    at its own steps, at most `step` ms apart.
    """
    args, factor, kw, step = SETTLES[name]
    model, stim, start, stop, amp, node, t_end, v0, input_node = args
    cell = models._Resolved(model, v0, node, {})
    t, y = _dispatch._run(
        *(cell, stim, start, stop, amp, t_end),
        input_node=input_node,
        stop_on_spike=factor,
        stop_when_settled=True,
        **kw,
    )
    axon = node - 1 if model == "multi" else 1
    assert t[-1] < t_end
    assert y[-1, axon] - y[-1, 0] <= factor / 2

    syn, given = SynParams(t_end=t_end), (stim, start, stop, amp, t_end)
    node2 = kw.get("input_node2")
    if model == "multi":
        morph = kw.get("morph", multi.LUMPED)
        mem = multi.membrane(v0, morph=morph)
        rhs = against_reference.multi_reference(
            (*given, syn), mem, input_node=input_node, input_node2=node2
        )
        n_v, cell = morph.n, Multi(v0, node, morph=morph)
    else:
        P = two.get_params(v0, node, input_node, "active-full")
        rhs = against_reference.two_reference((*given, syn), P)
        n_v, cell = 2, Two(v0, node)
    t_off = _solve.input_end(stim, start, stop, t_end, syn.epsg_tau)
    at, x = against_reference.run(
        cell, *given, input_node=input_node, input_node2=node2, max_step=step
    )
    after = at >= t_off
    at, x = at[after], x[after]
    V = x[:, :n_v]
    d = np.array([rhs.voltage(*p)[:n_v] for p in zip(at, x, strict=True)])
    settled = (
        (V[:, axon] - V[:, 0] < factor / 2)
        & (d[:, axon] <= d[:, 0])
        & (V < -50.0).all(axis=1)
        & (d < 0).all(axis=1)
    )
    assert settled.any()
    assert t[-1] == pytest.approx(at[settled.argmax()], abs=1.1 * step)


# runs whose settled stop msoaxon 1.x, which used scipy's solver, could not
# locate (#275): the event's sign at a step's ends differed between the steps
# and the dense output. Which runs these are depends on the last digits, so
# each model type gets a ladder of amplitudes.
UNLOCATED = [
    ("passive", (2000.0, 4000.0, 7709.2, 8000.0)),
    ("active-KHT", (2000.0, 3000.0, 4000.0)),
    ("active-sodium", (500.0, 1000.0, 2000.0, 4000.0)),
]


@pytest.mark.parametrize(("model_type", "amps"), UNLOCATED)
def test_a_settled_stop_scipy_cannot_locate_ends_the_run(
    model_type, amps, monkeypatch
):
    monkeypatch.setattr(_dispatch, "STOP_WHEN_SETTLED", True)
    cell = Multi(model_type=model_type)
    for amp in amps:
        got = somatic.step_response(cell, amp)
        # the same run without the settled stop: the answer
        t, y = run(cell, "step", 5.0, 105.0, amp, 110.0)
        gap = y[:, cell.node - 1] - y[:, 0]
        assert got.spiked == bool(gap.max() >= _common.FACTOR)
