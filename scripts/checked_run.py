"""One model run whose trace is whole, for the scripts that read traces (#28).

A nan passes unseen through a comparison, a filter, np.interp beside it,
max() and more, and np.interp holds the last value of a trace that stops too
early. So the trace is checked once, where it comes from, before anything
reads it. Other scripts load this file; it does nothing by itself.
"""

from typing import Any

import numpy as np

import msoaxon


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
            state that is not finite, a time that does not increase, or
            another start than 0 or end than t_end.
    """
    return whole(
        *msoaxon.run(cell, stimulus, start, stop, amp, t_end, **kw), t_end
    )


def whole(t: Any, x: Any, t_end: float) -> tuple[Any, Any]:
    """Any run's (t, x), checked.

    Raises:
        RuntimeError: As run().
    """
    if len(t) != len(x) or not (np.isfinite(t).all() and np.isfinite(x).all()):
        raise RuntimeError("the trace has a value that is missing")
    if not (np.diff(t) > 0).all():
        raise RuntimeError("the trace has a time that does not increase")
    if len(t) == 0 or t[0] != 0 or t[-1] != t_end:
        raise RuntimeError(f"the trace does not cover 0 to {t_end} ms")
    return t, x
