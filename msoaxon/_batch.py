"""msoaxon.batch: one quantity over many cells, a row per cell (#88).

The new API's batch entry point (plan row 15a, API8 (a) and API9 (a)):
parameter sets in, a table of summaries out, with deterministic seeds and
one task per cell through _parallel.map_tasks.
"""

import dataclasses
import functools
import inspect
import sys
import types
from collections.abc import Callable, Sequence
from concurrent import futures
from typing import Any

import numpy as np

from msoaxon import _checks, _parallel, _removed, _watch, models


def _row(
    task: tuple[Callable[..., Any], models.Cell, int | None, dict],
) -> dict:
    """One cell's row: quantity(cell, **kw) and seed=, or the error."""
    quantity, cell, seed, kw = task
    row: dict[str, Any] = {
        "model": "multi" if isinstance(cell, models.Multi) else "two"
    }
    row |= {f.name: getattr(cell, f.name) for f in dataclasses.fields(cell)}
    row["seed"] = seed
    try:
        r = (
            quantity(cell, **kw)
            if seed is None
            else quantity(cell, seed=seed, **kw)
        )
    except Exception as e:  # noqa: BLE001  (one failed run must not lose the rest)
        return {**row, "error": f"{type(e).__name__}: {e}"}
    fields = r._asdict() if hasattr(r, "_asdict") else {"value": r}
    if fields.keys() & {*row, "error"}:  # one would replace the other
        fields = {"value": r}
    return {**row, **fields, "error": None}


def _owned(
    quantity: object, kw: dict[str, Any]
) -> tuple[types.FunctionType, dict[str, Any]] | None:
    """The function of msoaxon under quantity and the keywords given, or None.

    It runs nothing of the caller's, so it cannot raise for what the
    caller defines: every step looks at an object only once its exact
    type says what the step does.

    - Only an exact functools.partial is looked under (its func and
      keywords are C slots there): a subclass may call something else.
    - What is under must be an exact function, so its __name__ is a str.
    - Its __module__ must be an exact str, and name a module of msoaxon's
      that is an exact module (a plain one, or _watch's counted one), whose
      own dict holds this very object under that name. functools.wraps
      copies the module and the name, and both can be set by hand:
      neither makes that object.
      __wrapped__ is not followed. msoaxon's decorated functions are the
      wrapper that their module holds, and a name given twice
      (msoaxon.run, msoaxon._dispatch.run) is one object.

    Every quantity of msoaxon's is such a function
    (tests/test_batch_callables.py holds it).
    """
    given = dict(kw)
    while type(quantity) is functools.partial:
        given.update(quantity.keywords)
        quantity = quantity.func
    if type(quantity) is not types.FunctionType:
        return None
    name = quantity.__module__
    if type(name) is not str or not _checks.internal(name):
        return None
    module = sys.modules.get(name)
    counted = _watch._Watched  # noqa: SLF001
    kind = type(module)  # `is`, not `in`: that asks the class for ==
    if kind is not types.ModuleType and kind is not counted:
        return None
    if vars(module).get(quantity.__name__) is not quantity:
        return None
    return quantity, given


def _hint(quantity: object, kw: dict[str, Any]) -> TypeError | None:
    """The error for a keyword that 2.0.0 removed or renamed, or None.

    As the quantity itself would say it: no call of it gets that far. Only
    for one of msoaxon's own functions, given as it is or under partials
    (functools.partial, nested too), whose own keywords count as given
    (_owned). For anything else the caller gets the error of batch's own
    binding, untouched.

    Args:
        quantity: batch's.
        kw: The keywords batch hands on.
    """
    try:
        found = _owned(quantity, kw)
        if found is None:
            return None
        fn, given = found
        taken = inspect.signature(fn).parameters
        for name in given:
            said = None if name in taken else _removed.keyword(fn, name)
            if said is not None:
                return TypeError(
                    f"{fn.__name__}() got an unexpected keyword argument "
                    f"{name!r}. {said}"
                )
    except Exception:  # noqa: BLE001
        # Deliberate: the hint is an aid, and must never take the place of
        # the real error. _owned should make this unreachable.
        return None
    return None


def batch(
    quantity: Callable[..., Any],
    cells: Sequence[models.Cell],
    *,
    seed: int = 0,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    **kw: Any,
) -> list[dict[str, Any]]:
    """Computes `quantity(cell, **kw)` for each cell: one row per cell.

    Row i holds "model" ("multi" or "two"), the cell's fields (v0, node,
    model_type, ..., tol), "seed", the result's fields (a NamedTuple's
    `_asdict()`; any other result, a float or an initiation.Fractions, is
    under "value") and "error": None, or
    "<ExceptionType>: <message>" when the run raised, in which case the
    row has no result fields and the other rows are unaffected. A
    NamedTuple with a field of one of the row's own names (such as "node",
    "seed" or "error") is not taken apart: it is the row's "value", whole.

    Seeds (API9 (a)): row i's seed is the integer
    SeedSequence(seed).spawn(len(cells))[i].generate_state(1)[0], drawn in
    this process, so rows do not depend on workers or on chunking. It is
    passed as seed= when quantity takes one; otherwise "seed" is None. To
    rerun row i alone, with the same kw: `quantity(cells[i], **kw)` if its
    seed is None, else `quantity(cells[i], seed=rows[i]["seed"], **kw)`.

    Args:
        quantity: A new-API entry point taking the cell first, e.g.
            somatic.rheobase_current; a module-level function when the
            cells run in worker processes.
        cells: The models.Multi or models.Two cells: a list, or anything a
            for loop reads (a generator too).
        seed: The base seed rows' seeds are spawned from.
        workers: Without an executor, the size of a pool made for this
            call: a whole number of at least 1 (2.0 is 2), or None
            (default: all CPUs, or 1 in a process that
            multiprocessing started); 1 runs in-process, and so by
            default do the quantity's own trials (see map_tasks).
        executor: An existing pool, e.g. msoaxon.process_pool().
        **kw: Keywords for every call of quantity.

    Returns:
        The rows, in the order of cells.

    Raises:
        TypeError: If a cell is neither a Multi nor a Two, or quantity does
            not take the cell and kw.
        ValueError: If MSOAXON_MODE asks for a mode that is gone.
    """
    cells = list(cells)  # a generator has no length, and is read once
    for cell in cells:
        if not isinstance(cell, models.Multi | models.Two):
            raise TypeError(f"cells must be Multi or Two, got {cell!r}")
    if _checks.internal(getattr(quantity, "__module__", None) or ""):
        # a quantity of the caller's own may have a `mode` of its own
        _checks.refuse_mode(kw)
    _checks.check_seed("seed", seed, "batch", generator=False)
    _checks.only_plain("workers", workers, "batch", whole=True, single=True)
    if isinstance(workers, float | np.floating):
        _checks.finite("batch", workers=workers)  # as map_tasks
    try:
        # ValueError: a partial that holds a keyword its function lacks
        sig = inspect.signature(quantity)
        seeded = "seed" in sig.parameters
        sig.bind(None, **kw, **({"seed": 0} if seeded else {}))  # not per row
    except (TypeError, ValueError):
        hint = _hint(quantity, kw)
        if hint is None:
            raise  # Python's own refusal, as for any quantity not msoaxon's
        raise hint from None
    spawned = np.random.SeedSequence(seed).spawn(len(cells))
    tasks = [
        (quantity, cell, int(s.generate_state(1)[0]) if seeded else None, kw)
        for cell, s in zip(cells, spawned, strict=True)
    ]
    # About: so that map_tasks can name a quantity that no worker can find
    rows = _parallel.About(_row, "quantity", quantity)
    return _parallel.map_tasks(rows, tasks, workers, executor)
