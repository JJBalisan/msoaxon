"""What the tests compare a run with: the reference's own run and rates.

The reference is the small numpy model in tests/reference; test_reference.py
holds the crate to it setting by setting. These are for the tests of one
feature, which have a cell and an input of their own.
"""

import numpy as np
from reference import solve
from reference.inputs import Input
from reference.models import Multi, Two

from msoaxon import SynParams, _common, _fast, models, multi, two


def multi_reference(
    given, mem, model_type="active-full", input_node=1, input_node2=None
):
    """The reference's dx/dt(t, x) of the multi-compartment model.

    given: (stimulus, start, stop, amplitude, t_end, SynParams).
    """
    sites = input_node - 1, (input_node2 or 1) - 1
    return Multi(mem, Input(*given, *sites), model_type)


def two_reference(given, params):
    """The reference's dx/dt(t, x) of the two-compartment model."""
    return Two(params, Input(*given))


def run(
    cell,
    stim,
    start,
    stop,
    amp,
    t_end,
    *,
    input_node=1,
    syn=None,
    input_node2=None,
    max_step=None,
    above=None,
    mem=None,
):
    """As msoaxon.run, by the reference and scipy's solver: (t, x).

    above is stop_on_spike [mV], at the cell's node; mem is mso_axon's.
    """
    syn = syn or SynParams(t_end=t_end)
    model, v0, node, kw = models._resolve(cell)
    given = (stim, start, stop, amp, t_end, syn)
    if model == "two":
        knobs = dict(cell.params or ())
        P = two.get_params(v0, node, input_node, cell.model_type, **knobs)
        rhs = two_reference(given, P)
        x0, step, axon = rhs.start(), 0.1, 1
    else:
        mem = mem or kw.get("mem") or multi.membrane(v0, morph=cell.morph)
        sites = input_node, input_node2
        rhs = multi_reference(given, mem, cell.model_type, *sites)
        x0, step, axon = rhs.start(v0), 0.1 * t_end, node - 1
    at = None if above is None else (axon, above)
    return solve.run(rhs, x0, max_step or step, cell.tol, at)


def _quiet(stim_type, s):
    if stim_type != "none":
        return s
    return _common.stimulus("none", 0.0, 0.0, 0.0, 1.0, SynParams())


def multi_rates(
    t, x, stim_type, s, input_node, active, mem, morph=None, input_node2=None
):
    """The crate's dx/dt of the multi-compartment model at one state."""
    s, morph = _quiet(stim_type, s), morph or mem.morph
    given = (stim_type, s, input_node, active, mem, morph, input_node2)
    return _fast._build(*given)(t, np.asarray(x, float))


def two_rates(t, x, params, stim_type, s):
    """The crate's dx/dt of the two-compartment model at one state."""
    rhs = _fast._build_two(stim_type, _quiet(stim_type, s), params)
    return rhs(t, np.asarray(x, float))


def assert_same_run(got, want, columns, times):
    """Two runs (t, x) agree at the golden traces' tolerance (test_golden)."""
    for c in columns:
        a, b = (np.interp(times, t, x[:, c]) for t, x in (got, want))
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=5e-3)
