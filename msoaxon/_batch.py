"""msoaxon.batch: one quantity over many cells, a row per cell (#88).

The new API's batch entry point (plan row 15a, API8 (a) and API9 (a)):
parameter sets in, a table of summaries out, with deterministic seeds and
one task per cell through _parallel.map_tasks.
"""

import dataclasses
import inspect
from collections.abc import Callable, Sequence
from concurrent import futures
from typing import Any

import numpy as np

from msoaxon import _checks, _parallel, models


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


@dataclasses.dataclass(frozen=True)
class _Rows:
    """_row, with the quantity that every task holds.

    So that map_tasks can say, before a pool starts, that the quantity
    cannot be sent to a worker process, and name it (#434).
    """

    quantity: Callable[..., Any]

    def __call__(self, task: tuple[Any, ...]) -> dict[str, Any]:
        """Returns _row(task)."""
        return _row(task)

    @property
    def sent_as(self) -> tuple[str, Any]:
        """The caller's argument, for _parallel._importable's message."""
        return "quantity", self.quantity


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
            call: a whole number of at least 1, or None (default: all CPUs,
            or 1 in a process that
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
    sig = inspect.signature(quantity)
    seeded = "seed" in sig.parameters
    sig.bind(None, **kw, **({"seed": 0} if seeded else {}))  # not per row
    spawned = np.random.SeedSequence(seed).spawn(len(cells))
    tasks = [
        (quantity, cell, int(s.generate_state(1)[0]) if seeded else None, kw)
        for cell, s in zip(cells, spawned, strict=True)
    ]
    return _parallel.map_tasks(_Rows(quantity), tasks, workers, executor)
