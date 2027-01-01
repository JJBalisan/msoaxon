"""msoaxon.batch: one quantity over many cells, a row per cell (#88).

The new API's batch entry point (plan row 15a, API8 (a) and API9 (a)):
parameter sets in, a table of summaries out, with deterministic seeds and
one task per cell through _parallel.map_tasks.
"""

import dataclasses
import functools
import inspect
import types
from collections.abc import Callable, Iterable, Sequence
from concurrent import futures
from typing import Any

import numpy as np

from msoaxon import _checks, _keywords, _namespaces, _parallel, models


def _row(
    task: tuple[Callable[..., Any], models.Cell, int | None, dict],
    fatal: tuple[type[Exception], ...] = (),
) -> dict:
    """One cell's row: quantity(cell, **kw) and seed=, or the error.

    An error of a `fatal` type is raised instead: batch_part's.
    """
    quantity, cell, seed, kw = task
    row: dict[str, Any] = {"model": models._of(cell).name}
    row |= {f.name: getattr(cell, f.name) for f in dataclasses.fields(cell)}
    row["seed"] = seed
    try:
        r = (
            quantity(cell, **kw)
            if seed is None
            else quantity(cell, seed=seed, **kw)
        )
    except Exception as e:  # noqa: BLE001  (one failed run must not lose the rest)
        _checks.let_handlers_pass()  # not the row's: it ends the batch
        if isinstance(e, fatal):
            raise
        return {**row, "error": f"{type(e).__name__}: {e}"}
    fields = r._asdict() if hasattr(r, "_asdict") else {"value": r}
    if fields.keys() & {*row, "error"}:  # one would replace the other
        fields = {"value": r}
    return {**row, **fields, "error": None}


def _held(fn: types.FunctionType) -> bool:
    """Whether a module dict of msoaxon's holds fn itself by its name.

    Each lookup is one get of an exact str in an exact dict of msoaxon's
    own (_namespaces.NAMESPACES); the list only grows, and only while a
    module of msoaxon's is imported.
    """
    name = fn.__name__
    if type(name) is not str:
        return False
    return any(held.get(name) is fn for held in _namespaces.NAMESPACES)


def checked(
    where: str,
    quantity: Callable[..., Any],
    cells: Iterable[models.Cell],
    seed: Any,
    workers: Any,
    kw: dict[str, Any],
) -> tuple[list[models.Cell], Any, bool]:
    """Checks the arguments of batch, or of batch_part (`where`).

    Returns:
        The cells as a list, the seed as NumPy takes it, and whether
        quantity takes a seed.
    """
    cells = list(cells)  # a generator has no length, and is read once
    for cell in cells:
        if models._class_kind(cell) is None:
            raise TypeError(f"cells must be Multi, Two or Cell, got {cell!r}")
    seed = _checks.check_seed("seed", seed, where, generator=False)
    _checks.only_plain("workers", workers, where, whole=True, single=True)
    if isinstance(workers, float | np.floating):
        _checks.finite(where, workers=workers)  # as map_tasks
    sig = inspect.signature(quantity)
    seeded = "seed" in sig.parameters
    sig.bind(None, **kw, **({"seed": 0} if seeded else {}))  # not per row
    refusal = _unknown(quantity, kw)
    if refusal is not None:
        raise refusal
    return cells, seed, seeded


# how many partials, one around the other, are looked under: one can be
# made its own func
DEPTH = 16


def _unknown(quantity: Any, kw: dict[str, Any]) -> TypeError | None:
    """The refusal of a keyword that a quantity with a ** does not take.

    Such a quantity binds any keyword, so batch would learn of a wrong one
    only in each row. What it is known to take through its **
    (_keywords.unknown) is checked here, before any run: the keywords of
    the call, then those of each exact partial around the function. None
    where that is not known: a function of the caller's, and anything that
    is no plain function under exact partials; each row then holds the
    error. So does a keyword of msoaxon.run that only the other model takes.

    Nothing of the caller's runs here: a key is asked for its type alone,
    a partial's keywords are a plain dict, and only a plain function's
    signature is read.
    """
    given = [kw]
    for _ in range(DEPTH):
        if type(quantity) is not functools.partial:
            break
        given.append(quantity.keywords)
        quantity = quantity.func
    if type(quantity) is not types.FunctionType:
        return None
    if _checks.taken(quantity) is not None:
        return None  # no **: batch's own binding has refused what it must
    for keywords in given:
        refusal = _keywords.unknown(quantity, keywords)
        if refusal is not None:
            return refusal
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

    Row i holds "model" ("multi", "two", or "general" for a msoaxon.Cell),
    the cell's fields (v0, node, model_type, ..., tol; for a Cell its own:
    sections, Ra, ..., hold), "seed", the result's fields (a NamedTuple's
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
        cells: The cells, each a Multi, a Two or a msoaxon.Cell: a list,
            or anything a for loop reads (a generator too).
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
        TypeError: If a cell is no Multi, Two or msoaxon.Cell, or quantity
            does not take the cell and kw.
        ValueError: If MSOAXON_MODE asks for a mode that is gone.
    """
    cells, seed, seeded = checked("batch", quantity, cells, seed, workers, kw)
    spawned = np.random.SeedSequence(seed).spawn(len(cells))
    tasks = [
        (quantity, cell, int(s.generate_state(1)[0]) if seeded else None, kw)
        for cell, s in zip(cells, spawned, strict=True)
    ]
    # About: so that map_tasks can name a quantity that no worker can find
    rows = _parallel.About(_row, "quantity", quantity)
    return _parallel.map_tasks(rows, tasks, workers, executor)
