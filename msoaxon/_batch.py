"""msoaxon.batch: one quantity over many cells, a row per cell (#88).

The new API's batch entry point (plan row 15a, API8 (a) and API9 (a)):
parameter sets in, a table of summaries out, with deterministic seeds and
one task per cell through _parallel.map_tasks.
"""

import dataclasses
import functools
import inspect
import os
import types
from collections.abc import Callable, Sequence
from concurrent import futures
from typing import Any

import numpy as np

from msoaxon import _checks, _parallel, _removed, models


def _head(cell: models.Cell, seed: int | None) -> dict:
    row: dict[str, Any] = {
        "model": "multi" if isinstance(cell, models.Multi) else "two"
    }
    row |= {f.name: getattr(cell, f.name) for f in dataclasses.fields(cell)}
    row["seed"] = seed
    return row


def _row(
    task: tuple[Callable[..., Any], models.Cell, int | None, dict],
) -> dict:
    """One cell's row: quantity(cell, **kw) and seed=, or the error."""
    quantity, cell, seed, kw = task
    row = _head(cell, seed)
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


# How many partials _owned looks under. functools.partial itself folds a
# partial of a partial into one, so more than one level needs partials with
# attributes of their own or __setstate__; a ring of them has no end.
DEPTH = 16


def _names(keywords: object, into: list[str]) -> bool:
    """Adds the keys of keywords to into; False unless all is exact.

    Exact: a dict and nothing else, each key a str and nothing else. A key
    of another type (a subclass of str too) is neither hashed, compared
    nor printed: it may answer any of the three as it likes.
    """
    if type(keywords) is not dict:
        return False
    for key in keywords:
        if type(key) is not str:
            return False
        into.append(key)
    return True


def _owned(
    quantity: object, kw: object
) -> tuple[types.FunctionType, list[str]] | None:
    """The function of msoaxon under quantity and the keywords given, or None.

    It runs nothing of the caller's, so it can neither raise nor go on
    for ever for what the caller defines: every step works on an object
    only once its exact type (`type(x) is ...`, never isinstance) says
    what the step does, and anything else means None. The pull request
    of #438's group A lists each step with the types of its operands.

    - The keywords of the call and of each partial: _names.
    - Only an exact functools.partial is looked under (its func and
      keywords are C slots there; a subclass may call something else), and
      at most DEPTH of them.
    - What is under must be an exact function, whose __name__ is an
      exact str (a function takes a subclass of str, and its hash would
      run).
    - One of msoaxon's own module dicts (_removed.NAMESPACES, which each
      module fills as it is imported) must hold this very object under
      that name: _held. sys.modules is not read, and no dict that other
      code can resize is gone through, so neither a thread nor a
      finalizer that imports something can make the answer fail.
      __module__ is not read: functools.wraps copies the module and the
      name, and both can be set by hand; neither makes that object.
      __wrapped__ is not followed. msoaxon's decorated functions are the
      wrapper that their module holds (its __globals__ are those of the
      module of the decorator, so the globals are not what is asked), and
      a name given twice (msoaxon.run, msoaxon._dispatch.run) is one
      object.

    Trusted, since only tampering with msoaxon itself reaches it: what
    msoaxon's own module dicts hold. A function put into one under its
    own name counts as msoaxon's, and a key put into one that is a
    subclass of str with the hash of a name would be asked for == by the
    lookup. Every quantity of msoaxon's is a function so held
    (tests/test_batch_callables.py holds it).

    Returns:
        The function and every keyword given, the call's first and then
        each partial's from the outside in, or None.
    """
    names: list[str] = []
    if not _names(kw, names):
        return None
    for _ in range(DEPTH):
        if type(quantity) is not functools.partial:
            break
        if not _names(quantity.keywords, names):
            return None
        quantity = quantity.func
    if type(quantity) is not types.FunctionType:
        return None  # also a partial still, past DEPTH or in a ring
    return (quantity, names) if _held(quantity) else None


def _held(fn: types.FunctionType) -> bool:
    """Whether a module dict of msoaxon's holds fn itself by its name.

    The last step of _owned, by the same rule. Each lookup is one get of
    an exact str in an exact dict of msoaxon's own; the list only grows,
    and only while a module of msoaxon's is imported.
    """
    name = fn.__name__
    if type(name) is not str:
        return False
    return any(held.get(name) is fn for held in _removed.NAMESPACES)


def _hint(
    quantity: object, kw: dict[str, Any], bound: bool = False
) -> TypeError | None:
    """The error for a keyword that 2.0.0 removed or renamed, or None.

    As the quantity itself would say it: no call of it gets that far. Only
    for one of msoaxon's own functions, given as it is or under partials
    (functools.partial, nested too), whose own keywords count as given
    (_owned). For anything else the caller gets the error of batch's own
    binding, untouched. The text is msoaxon's own (_removed's tables) but
    for the function's name and the keyword, each an exact str.

    Args:
        quantity: batch's.
        kw: The keywords batch hands on.
        bound: Whether Python bound the call: a function with a **kw takes
            any name, and refuses one of its own table (_removed.KEYWORDS)
            only when it runs, which was in each row (#550).
    """
    try:
        found = _owned(quantity, kw)
        if found is None:
            return None
        fn, names = found
        taken = inspect.signature(fn).parameters
        if bound:
            own = _removed.KEYWORDS.get(_removed._where(fn), {})
            names = [name for name in names if name in own]
        for name in names:
            said = None if name in taken else _removed.keyword(fn, name)
            if said is not None:
                return TypeError(
                    f"{fn.__name__}() got an unexpected keyword argument "
                    f"{name!r}. {said}"
                )
    except Exception:  # noqa: BLE001
        # Deliberate: the hint is an aid, and must never take the place of
        # the real error. _owned makes this unreachable for what the caller
        # defines (it is tested without this guard); only Exception, since
        # nothing here may be what stops a BaseException.
        return None
    return None


def batch(
    quantity: Callable[..., Any],
    cells: Sequence[models.Cell],
    *,
    seed: int = 0,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    parts: tuple[str | os.PathLike, int | None, int] | None = None,
    **kw: Any,
) -> list[dict[str, Any]]:
    """Computes `quantity(cell, **kw)` for each cell: one row per cell.

    Row i holds "model" ("multi" or "two"), the cell's fields (v0, node,
    model_type, ..., tol), "seed", the result's fields (a NamedTuple's
    `_asdict()`, an initiation.Fractions too; any other result, a float, is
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
        parts: (directory, k, n) runs part k of n, numbered from zero.
            Use a dedicated directory shared by all workers. Repeat the
            call to resume, or set k to None to read all n parts in input
            order. Use the same ordered cells, quantity, seed and keywords
            each time. Only data results can be saved (see API reference).
        **kw: Keywords for every call of quantity.

    Returns:
        The selected rows, in the order of cells.

    Raises:
        TypeError: If a cell is neither a Multi nor a Two, or quantity does
            not take the cell and kw, or refuses one of kw by name
            (stop_on_spike of resonance.subthreshold_resonance_scan).
        ValueError: If MSOAXON_MODE asks for a mode that is gone, parts is
            invalid, or saved data is incompatible, damaged or missing
            when joining.
    """
    cells = list(cells)  # a generator has no length, and is read once
    for cell in cells:
        if not isinstance(cell, models.Multi | models.Two):
            raise TypeError(f"cells must be Multi or Two, got {cell!r}")
    if _checks.internal(getattr(quantity, "__module__", None) or ""):
        # a quantity of the caller's own may have a `mode` of its own
        _checks.refuse_mode(kw)
    seed = _checks.check_seed("seed", seed, "batch", generator=False)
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
    refused = _hint(quantity, kw, bound=True)
    if refused is not None:
        raise refused
    if parts is not None:
        from msoaxon import _parts  # noqa: PLC0415 (only queue jobs need it)

        return _parts.run(
            parts, quantity, cells, seed, seeded, kw, workers, executor
        )
    spawned = np.random.SeedSequence(seed).spawn(len(cells))
    tasks = [
        (quantity, cell, int(s.generate_state(1)[0]) if seeded else None, kw)
        for cell, s in zip(cells, spawned, strict=True)
    ]
    # About: so that map_tasks can name a quantity that no worker can find
    rows = _parallel.About(_row, "quantity", quantity)
    return _parallel.map_tasks(rows, tasks, workers, executor)
