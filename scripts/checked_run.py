"""One model run whose trace is whole, for the scripts that read traces (#28).

A nan passes unseen through a comparison, a filter, np.interp beside it,
max() and more, and np.interp holds the last value of a trace that stops too
early. So the trace is checked once, where it comes from, before anything
reads it. Other scripts load this file; it does nothing by itself.

The package's own measurements (measure, resonance) read runs that don't pass
here. tests/test_whole_runs.py checks in the package's tests that each of those
runs is whole, and that a solver that fails raises.
"""

from typing import Any

import numpy as np

import msoaxon
from msoaxon import models, multi, two


def run(
    cell: Any,
    stimulus: str,
    start: float,
    stop: float,
    amp: float,
    t_end: float,
    **kw: Any,
) -> tuple[Any, Any]:
    """msoaxon.run with the same arguments: its (t, x), checked.

    Raises:
        RuntimeError: If the solver fails, or if the trace has a time or a
            state that is not finite, a time that does not increase,
            another start than 0 or end than t_end, or another number of
            states than the cell has.
    """
    t, x = msoaxon.run(cell, stimulus, start, stop, amp, t_end, **kw)
    return whole(t, x, t_end, states(cell))


def states(cell: Any) -> int:
    """The number of states of a Multi or a Two: its initial state's."""
    _, v0, node, kw = models._resolve(cell)
    kw = {k: v for k, v in kw.items() if k != "tol"}  # the solver's
    if isinstance(cell, msoaxon.Two):
        return two.initial_state(two.get_params(v0, node, 1, **kw)).size
    morph = kw.get("morph", multi.LUMPED)
    mem = kw.get("mem") or multi.membrane(v0, morph=morph)
    return multi.initial_state(morph, mem, v0).size


def whole(t: Any, x: Any, t_end: float, n: int) -> tuple[Any, Any]:
    """Any run's (t, x), checked; n is the number of states it should have.

    Raises:
        RuntimeError: As run().
    """
    if np.ndim(x) != 2 or np.shape(x)[1] != n:
        raise RuntimeError(f"the trace has shape {np.shape(x)}, not {n} states")
    if len(t) != len(x) or not (np.isfinite(t).all() and np.isfinite(x).all()):
        raise RuntimeError("the trace has a value that is missing")
    if not (np.diff(t) > 0).all():
        raise RuntimeError("the trace has a time that does not increase")
    if len(t) == 0 or t[0] != 0 or t[-1] != t_end:
        raise RuntimeError(f"the trace does not cover 0 to {t_end} ms")
    return t, x
