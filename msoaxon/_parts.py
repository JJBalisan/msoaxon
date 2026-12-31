"""msoaxon.batch_part and join_batch: a batch in saved parts (#346).

One folder holds a batch. Part k has a manifest, `k.json`, which says what
was computed, and a journal for each run of the part, `k-<random>.rows`. A
run writes to its own journal only, so no two processes share a file and
nothing needs a lock. Everything is stored as data: reading it runs no code
that a file names.
"""

import dataclasses
import functools
import hashlib
import importlib
import json
import math
import os
import pathlib
import re
import secrets
import struct
import sys
import types
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent import futures
from typing import Any

import numpy as np
from scipy import sparse

from msoaxon import (
    _batch,
    _checks,
    _parallel,
    _removed,
    _version,
    models,
    multi,
    synaptic,
)

_ATOMS = (str, int, bool)  # as they are in JSON
_LIMIT = 64 * 1024 * 1024  # the most bytes of one row, or of one manifest
_DTYPES = {np.dtype(kind).str for kind in np.typecodes["AllInteger"] + "?efdFD"}
_NAME = re.compile(r"(0|[1-9][0-9]*)(\.json|-[0-9a-f]{16}\.rows)")
# A record: the row's number, the payload's length and a seal of these two;
# the payload; a seal of it all. The first seal tells a wrong length from a
# record that was cut off.
_HEAD = struct.Struct(">QI")
_SEAL = 16

_PLAIN = (
    "must be a function at the top level of a module, or functools.partial "
    "of one. A bound method, an object with __call__, a lambda, a nested "
    "function and what a decorator puts in a function's place can hold values "
    "that a saved batch cannot check: give those as keywords of a top level "
    "function"
)


def _json(value: Any) -> bytes:
    text = json.dumps(
        value, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    # escaped, two halves of a character would be the same as the whole
    return text.encode("utf-8", "surrogatepass")


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value)).hexdigest()


@functools.cache
def _classes() -> dict[str, type]:
    """The package's own named tuples and dataclasses, by their full names."""
    for name in ("coincidence", "measure", "resonance", "somatic"):
        importlib.import_module(f"msoaxon.{name}")  # each adds its own
    return {
        f"{c.__module__}.{c.__qualname__}": c
        for held in _removed.NAMESPACES
        for c in held.values()
        if isinstance(c, type)
        and _checks.internal(c.__module__)
        and (dataclasses.is_dataclass(c) or issubclass(c, tuple))
    }


def _pack(value: Any, given: bool = False) -> Any:  # noqa: PLR0911
    """Returns a value as JSON data that keeps its type and every bit.

    Args:
        value: Plain data, NumPy numbers or arrays, or msoaxon's own classes.
        given: Whether it is an argument of the batch and not a result. It
            is only compared then, never read back: functions are taken too,
            by what identifies them, and an array by its digest.

    Raises:
        TypeError: For anything else, a subclass of these too, and for an
            array or number that a worker process or a file would change.
    """
    pack = functools.partial(_pack, given=given)
    kind = type(value)
    if value is None or any(kind is c for c in _ATOMS):
        return value
    if kind is float or kind is synaptic.DefaultTEnd:
        return [kind.__name__, struct.pack(">d", value).hex()]
    if kind is np.ndarray or (
        isinstance(value, np.generic) and kind is value.dtype.type
    ):
        array = kind is np.ndarray
        code, flags = value.dtype.str, value.flags
        if (
            code not in _DTYPES
            or np.dtype(code).char != value.dtype.char
            or value.dtype.metadata
            or (array and given and not (flags.forc and flags.behaved))
        ):
            raise TypeError(
                f"a numpy.{kind.__name__} of {value.dtype!r} cannot be saved "
                "exactly, or a worker process would get another one. It must "
                "be numeric, of the usual byte order and no second name of a "
                "type (numpy.longlong); an array among the arguments must be "
                "writeable and have no gaps: give a copy, x.copy() or "
                "x.astype(float)"
            )
        # a sum depends on the order in memory, so that is kept too
        order = "F" if array and flags.fnc else "C"
        data = value.tobytes(order)
        bits = hashlib.sha256(data).hexdigest() if given else data.hex()
        return ["array" if array else "scalar", code, value.shape, order, bits]
    if kind is tuple or kind is list:
        return [kind.__name__, [pack(x) for x in value]]
    if kind is dict:
        return ["dict", [[pack(k), pack(v)] for k, v in value.items()]]
    if kind is sparse.csc_array:
        parts = (value.data, value.indices, value.indptr, value.shape)
        return ["csc_array", pack(parts)]
    name = f"{kind.__module__}.{kind.__qualname__}"
    if _classes().get(name) is kind:
        if issubclass(kind, tuple):
            return [name, [pack(x) for x in value]]
        if issubclass(kind, multi._Bundle):  # made its arrays read-only
            pack = _pack
        fields = dataclasses.fields(value)
        return [name, [pack(getattr(value, f.name)) for f in fields]]
    if given and kind is functools.partial:
        return ["partial", pack((value.func, value.args, value.keywords))]
    if given and callable(value):
        return _function(value)
    raise TypeError(
        f"a {name} cannot be saved: only numbers, text, None, tuples, lists, "
        "dicts, numeric NumPy arrays and msoaxon's own results can"
    )


def _unpack(value: Any) -> Any:  # noqa: PLR0911
    """Returns what _pack was given."""
    if value is None or any(type(value) is c for c in _ATOMS):
        return value
    match value:
        case ["float", str(bits)]:
            return struct.unpack(">d", bytes.fromhex(bits))[0]
        case ["DefaultTEnd", str(bits)]:
            return synaptic.DefaultTEnd(_unpack(["float", bits]))
        case ["tuple", list(items)]:
            return tuple(map(_unpack, items))
        case ["list", list(items)]:
            return list(map(_unpack, items))
        case ["dict", list(items)]:
            return {_unpack(k): _unpack(v) for k, v in items}
        case ["csc_array", packed]:
            data, indices, indptr, shape = _unpack(packed)
            return sparse.csc_array((data, indices, indptr), shape=shape)
        case [
            "array" | "scalar" as kind,
            str(code),
            list(shape),
            "C" | "F" as order,
            str(bits),
        ] if (
            code in _DTYPES
            and (kind == "array" or not shape)
            and all(type(d) is int and d >= 0 for d in shape)
            and math.prod(shape) * np.dtype(code).itemsize * 2 == len(bits)
        ):
            data = bytearray.fromhex(bits)  # an array of it can be changed
            array = np.ndarray(shape, code, data, order=order)
            return array[()] if kind == "scalar" else array
        case [str(name), list(items)] if name in _classes():
            return _made(_classes()[name], list(map(_unpack, items)))
    raise ValueError("no data of a batch")


def _made(kind: type, values: list) -> Any:
    """An object of msoaxon's, filled as pickle does: nothing is computed."""
    if issubclass(kind, tuple):
        if len(values) != len(kind._fields):  # type: ignore[attr-defined]
            raise ValueError("another number of fields")
        return tuple.__new__(kind, values)
    names = [f.name for f in dataclasses.fields(kind)]
    state = dict(zip(names, values, strict=True))
    made = object.__new__(kind)
    if hasattr(kind, "__setstate__"):
        made.__setstate__(state)  # makes a morphology's arrays read-only
    else:
        vars(made).update(state)
    return made


def _function(fn: Any) -> list:
    """What identifies a function: its name, and a digest of what is in it.

    Its own code, defaults and attributes.

    msoaxon's own are closures (its argument checks) around the function
    they name with __wrapped__; the package's version stands for the rest.

    Raises:
        TypeError: If an import by its name does not give fn itself, or it
            holds values of its own.
    """
    where = getattr(fn, "__qualname__", type(fn).__qualname__)
    if type(fn) is not types.FunctionType:
        raise TypeError(f"{where}: a batch's function {_PLAIN}")
    own = _batch._held(fn)
    found: Any = sys.modules.get(fn.__module__)
    for name in fn.__qualname__.split("."):
        found = getattr(found, name, None)
    if not own and (found is not fn or fn.__closure__):
        raise TypeError(f"{where}: a batch's function {_PLAIN}")
    layers = [_code(fn.__code__)]
    while own and hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
        layers.append(_code(fn.__code__))
    defaults = None
    if not own:
        try:
            held = (fn.__defaults__, fn.__kwdefaults__, vars(fn))
            defaults = _pack(held, True)
        except TypeError as e:
            raise TypeError(
                f"a default argument of {where}, or an attribute: {e}"
            ) from e
    # a worker process imports the script itself under another name
    module = fn.__module__.replace("__mp_main__", "__main__")
    return ["function", module, fn.__qualname__, _digest([layers, defaults])]


@functools.cache  # asked for again before every row
def _code(code: types.CodeType) -> str:
    """The digest of a function's compiled code, not of its file and lines."""

    def constant(value: Any) -> Any:
        if isinstance(value, types.CodeType):
            return _code(value)
        if isinstance(value, tuple):
            return ["tuple", *map(constant, value)]
        if isinstance(value, frozenset):  # its order differs by process
            return ["frozenset", *sorted(map(constant, value), key=_json)]
        return [type(value).__name__, repr(value)]

    return _digest(
        [
            code.co_name,
            code.co_code.hex(),
            code.co_exceptiontable.hex(),
            [code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount],
            code.co_flags,
            [code.co_names, code.co_varnames],
            [code.co_freevars, code.co_cellvars],
            list(map(constant, code.co_consts)),
        ]
    )


def _part_of(row: int, n: int) -> int:
    """The part of a row: of each n in turn, one a part, rotated by one."""
    return (row + row // n) % n


def _seal(secret: bytes, *data: bytes) -> bytes:
    return hashlib.blake2b(
        b"".join(data), digest_size=_SEAL, key=secret
    ).digest()


def _open(path: pathlib.Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path} is no file of a batch part")
    return path.open("rb")


def _damaged(path: pathlib.Path) -> ValueError:
    return ValueError(
        f"{path} is damaged, or belongs to another batch or part. Move it "
        "away and run its part again"
    )


@dataclasses.dataclass
class _Part:
    """One part of a batch in its folder: the manifest, and what it says.

    Attributes:
        folder: The batch's folder.
        body: The manifest's text, whose digest every record is sealed with.
        says: The same as a dict.
        shapes: The morphologies of its cells, by their digests.
    """

    folder: pathlib.Path
    body: bytes
    says: dict[str, Any]
    shapes: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        self.secret = hashlib.sha256(self.body).digest()

    @classmethod
    def read(cls, folder: pathlib.Path, k: int) -> "_Part":
        """Reads a part's manifest, or raises ValueError with its path."""
        path = folder / f"{k}.json"
        with _open(path) as f:
            data = f.read(_LIMIT + 1)
        digest, _, body = data.partition(b"\n")
        if (
            len(data) > _LIMIT
            or hashlib.sha256(body).hexdigest().encode() != digest
        ):
            raise _damaged(path)
        says = json.loads(body)
        if says.get("format") != 1 or not k == says["part"] < says["count"]:
            raise _damaged(path)
        shapes = {k: _unpack(v) for k, v in says["shapes"].items()}
        return cls(folder, body, says, shapes)

    def publish(self) -> None:
        """Writes the manifest, whole or not at all, or checks the one there.

        Two first runs of a part can both write it: the same bytes. If their
        arguments differ, the rows of one no longer fit it, which is an error
        when they are read, never a mixture.
        """
        path = self.folder / f"{self.says['part']}.json"
        data = hashlib.sha256(self.body).hexdigest().encode() + b"\n"
        if len(data) + len(self.body) > _LIMIT:
            raise ValueError("too many morphologies in a part: use more parts")
        self.folder.mkdir(parents=True, exist_ok=True)
        if not path.exists() and not path.is_symlink():
            draft = self.folder / f".{secrets.token_hex(8)}.tmp"
            try:
                with draft.open("xb") as f:
                    f.write(data + self.body)
                os.replace(draft, path)
            finally:
                draft.unlink(missing_ok=True)
        _same(self.says, _Part.read(self.folder, self.says["part"]).says, path)

    def load(self, names: Iterable[str], rows: list, seals: list) -> None:
        """Puts the saved rows into rows, and their seals into seals."""
        for name in sorted(names):
            path = self.folder / name
            for i, seal, payload in self._records(path):
                if rows[i] is not None and seals[i] == seal:
                    continue
                try:
                    row = _unpack(json.loads(payload))
                    if row["model"] == "multi" and row["morph"] is not None:
                        row["morph"] = self.shapes[row["morph"]]
                    failed = row["error"] is not None
                except (ValueError, TypeError, KeyError, RecursionError) as e:
                    raise _damaged(path) from e
                if rows[i] is not None:
                    if failed:
                        continue
                    if rows[i]["error"] is None:
                        raise ValueError(
                            f"row {i} was saved twice with different results "
                            f"(the second in {path}): the quantity does not "
                            "give the same result each time"
                        )
                rows[i], seals[i] = row, seal

    def _records(
        self, path: pathlib.Path
    ) -> Iterator[tuple[int, bytes, bytes]]:
        """Yields (row, seal, payload) for each whole record of a journal.

        A record cut off at the end is what a killed run leaves: it ends the
        journal. Anything else that is not as it was written is an error.
        """
        size = _HEAD.size + _SEAL
        with _open(path) as f:
            while len(head := f.read(size)) == size:
                if _seal(self.secret, head[: _HEAD.size]) != head[_HEAD.size :]:
                    raise _damaged(path)
                i, length = _HEAD.unpack_from(head)
                if (
                    length > _LIMIT
                    or i >= self.says["rows"]
                    or _part_of(i, self.says["count"]) != self.says["part"]
                ):
                    raise _damaged(path)
                payload, seal = f.read(length), f.read(_SEAL)
                if len(seal) < _SEAL:
                    return
                if _seal(self.secret, head, payload) != seal:
                    raise _damaged(path)
                yield i, seal, payload


class _Journal:
    """The rows that one run saves, in a file of its own.

    Attributes:
        part: The run's part.
        shapes: The digest of each row's morphology, by the row's number.
        file: The journal, made with the first row.
        names: Its name, if it is made.
    """

    def __init__(self, part: _Part, shapes: dict[int, str]) -> None:
        self.part, self.shapes, self.file = part, shapes, None
        self.names: list[str] = []

    def save(self, result: tuple[int, dict[str, Any]]) -> None:
        """Appends a row, and hands it to the system before it returns."""
        i, row = result
        if i in self.shapes:
            row = {**row, "morph": self.shapes[i]}
        try:
            payload = _json(_pack(row))
        except (TypeError, ValueError, RecursionError) as e:
            raise TypeError(f"the result of row {i}: {e}") from e
        if len(payload) > _LIMIT:
            raise ValueError(f"the result of row {i} is over 64 MiB when saved")
        if self.file is None:
            name = f"{self.part.says['part']}-{secrets.token_hex(8)}.rows"
            self.file = (self.part.folder / name).open("xb")
            self.names.append(name)
        head = _HEAD.pack(i, len(payload))
        head += _seal(self.part.secret, head)
        self.file.write(head + payload + _seal(self.part.secret, head, payload))
        self.file.flush()

    def close(self) -> None:
        """Closes the file, if there is one."""
        if self.file is not None:
            self.file.close()


def _same(mine: dict, theirs: dict, path: pathlib.Path) -> None:
    """Raises ValueError unless two manifests are of the same batch."""
    # as text: 1, 1.0 and True are equal in Python
    names = [k for k in mine if _json(mine[k]) != _json(theirs.get(k))]
    if names:
        raise ValueError(
            f"{path} was saved with different inputs or by different code "
            f"({', '.join(names)}). Use a new folder for another batch"
        )


def _asked(quantity: Any, seed: Any, kw: dict[str, Any]) -> dict[str, Any]:
    """What is asked of every cell, and by which code, for the manifest."""
    return {
        "version": _version.__version__,
        "python": "{}.{}".format(*sys.version_info),
        "quantity": _pack(quantity, given=True),
        "arguments": _digest(_pack((seed, kw), given=True)),
    }


def _row(task: tuple[int, tuple, Any, str]) -> tuple[int, dict[str, Any]]:
    """A row of batch with its number, since rows end in any order.

    Raises:
        ValueError: If the function or its arguments, as they are here and
            now, are not those of the manifest.
    """
    i, given, seed, asked = task
    quantity, _, _, kw = given
    if _digest(_asked(quantity, seed, kw)) != asked:
        raise ValueError(
            f"row {i} was not run: the function or its arguments are not "
            "those that this part began with. Either a worker process holds "
            "an older version of the function (make a new pool), or a run "
            "changed a default, an attribute or a keyword, which the next "
            "run would get (copy it in the function)"
        )
    return i, _batch._row(given)


def _described(
    folder: pathlib.Path,
    quantity: Callable[..., Any],
    cells: Sequence[models.Cell],
    k: int,
    n: int,
    seed: Any,
    kw: dict[str, Any],
) -> tuple[_Part, dict[int, str]]:
    """A part of a new batch, and the digest of each row's morphology.

    A morphology is far larger than a row and shared by many, so it is saved
    once, in the manifest.
    """
    digest = hashlib.sha256()
    known: dict[int, tuple[str, Any]] = {}  # by id: packing one is slow
    made: dict[str, Any] = {}
    shapes: dict[str, Any] = {}
    of: dict[int, str] = {}
    for i, cell in enumerate(cells):
        if type(cell) is not models.Multi and type(cell) is not models.Two:
            raise TypeError(
                f"cells of batch_part must be Multi or Two itself, "
                f"not a subclass, got {type(cell).__name__}"
            )
        row = {f.name: getattr(cell, f.name) for f in dataclasses.fields(cell)}
        row["model"] = type(cell).__name__
        shape = row.get("morph")
        if shape is not None:
            if id(shape) not in known:
                packed = _pack(shape)
                known[id(shape)] = _digest(packed), packed
            name, packed = known[id(shape)]
            row["morph"] = name
            if _part_of(i, n) == k:
                of[i] = name
                made[name], shapes[name] = shape, packed
        digest.update(_json(_pack(row, given=True)) + b"\n")
    says = {
        "format": 1,
        **_asked(quantity, seed, kw),
        "cells": digest.hexdigest(),
        "rows": len(cells),
        "count": n,
        "part": k,
        "shapes": shapes,
    }
    body = _json(says)
    return _Part(folder, body, json.loads(body), made), of


def _names(folder: pathlib.Path) -> dict[int, list[str]]:
    """The files of each part, its manifest and journals.

    Hidden files are left out: a manifest being written, or the system's.

    Raises:
        ValueError: For any other file, such as a copy with another name.
    """
    found: dict[int, list[str]] = {}
    for name in sorted(os.listdir(folder)):
        if name.startswith("."):
            continue
        match = _NAME.fullmatch(name)
        if match is None:
            raise ValueError(
                f"unexpected file in a batch's folder: {folder / name}"
            )
        found.setdefault(int(match[1]), []).append(name)
    return found


def _journals(folder: pathlib.Path, k: int, names: list[str]) -> list[str]:
    """The journals of part k, which its first run makes after its manifest."""
    journals = [name for name in names if name.endswith(".rows")]
    if journals and not (folder / f"{k}.json").exists():
        raise ValueError(
            f"{folder / journals[0]} has rows of part {k}, but {k}.json is "
            "missing: copy that too, or move the rows away"
        )
    return journals


def batch_part(
    quantity: Callable[..., Any],
    cells: Sequence[models.Cell],
    folder: str | os.PathLike[str],
    k: int,
    n: int,
    /,
    *,
    seed: int = 0,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    **kw: Any,
) -> list[dict[str, Any]]:
    """Computes part k of n of `batch(quantity, cells, ...)`, and saves it.

    For a sweep that is too long for one job: run each part as a job of its
    own, in any order or at once, then read all rows with join_batch(folder).
    The rows and their seeds are those of batch. Of each n cells in a row,
    every part gets one.

    Each row is saved in folder when it has come back to this process.
    Called again with the same arguments, it computes only the rows that are
    not saved yet. A killed process loses at most the rows in flight; a power
    cut or a crash of the computer can lose more. A row whose run raised is
    saved with its "error", and is not tried again.

    What cannot be saved and compared exactly is refused, and so is what a
    worker process would get as another value (docs/api.md has the list).
    The function, its defaults and its keywords are compared again before
    every row, where it runs.

    The saved part is refused with other cells, seed, keywords, version of
    msoaxon or minor version of Python, or when the code of quantity itself
    was edited. Not seen: a change of the functions it calls, of globals
    (msoaxon's constants too), of files it reads and of numerical libraries.
    Use a new folder after one.

    Args:
        quantity: As for batch, but a function at the top level of a module,
            or functools.partial of one: nothing else can be recognized in
            the next job. So is a function among the keywords. A decorator
            must return the function itself, not one around it.
        cells: All cells of the batch, the same for every part.
        folder: A folder for this batch alone, which all jobs can reach. It
            is made if it is not there.
        k: The part, from 0 to n - 1.
        n: The number of parts.
        seed: As for batch, and not None if quantity takes a seed.
        workers: As for batch.
        executor: As for batch.
        **kw: Keywords for every call of quantity.

    Returns:
        This part's rows, in the order of cells.

    Raises:
        TypeError: As batch does, and for a quantity, a cell, a keyword or a
            result that cannot be saved. All but the last, and a constant of
            msoaxon that was rebound to what no worker can be sent, are
            refused before the folder is touched.
        ValueError: As batch does, for k and n that are no part, for a
            folder that holds another batch or a damaged file, and before a
            row whose function or arguments are not those of the first.
    """
    k = _checks.whole("k", k, "batch_part")
    n = _checks.whole("n", n, "batch_part")
    if not 0 <= k < n <= 2**32:
        raise ValueError(f"part k of n needs 0 <= k < n, got {k} of {n}")
    folder = pathlib.Path(folder)
    cells, seed, seeded = _batch.checked(
        "batch_part", quantity, cells, seed, workers, kw
    )
    if seeded and seed is None:
        raise ValueError("batch_part needs a seed: None differs in each part")
    count = _parallel._whole(workers)
    _checks.check_environment()
    if not isinstance(executor, futures.Executor | None):
        raise TypeError(f"executor must be an Executor, got {executor!r}")
    np.random.SeedSequence(seed)  # refuses what is no seed, with no row too
    mine = [i for i in range(len(cells)) if _part_of(i, n) == k]
    if executor is not None or (count != 1 and len(mine) > 1):
        _parallel._sendable()  # refuses a rebound constant that cannot be sent
    part, shapes = _described(folder, quantity, cells, k, n, seed, kw)
    # before the manifest: nothing is added to a folder of other files
    names = _names(folder).get(k, []) if folder.exists() else []
    names = _journals(folder, k, names)
    part.publish()
    rows: list[Any] = [None] * len(cells)
    seals: list[Any] = [None] * len(cells)
    part.load(names, rows, seals)
    asked = _digest(_asked(quantity, seed, kw))
    tasks = []
    for i in mine:
        if rows[i] is None:
            # spawn(len(cells))[i], without making the other parts' seeds
            child = np.random.SeedSequence(seed, spawn_key=(i,))
            drawn = int(child.generate_state(1)[0]) if seeded else None
            tasks.append((i, (quantity, cells[i], drawn, kw), seed, asked))
    journal = _Journal(part, shapes)
    try:
        _parallel._map_tasks(
            _parallel.About(_row, "quantity", quantity),
            tasks,
            workers,
            executor,
            each=journal.save,
        )
    finally:
        journal.close()
    part.load(journal.names, rows, seals)  # so that a later call gives the same
    return [rows[i] for i in mine]


def join_batch(folder: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Returns the rows that batch_part saved, as batch would have.

    Computes nothing. The version of msoaxon must be the one that saved them.

    Args:
        folder: The folder that every batch_part was given.

    Returns:
        One row per cell, in the order of cells.

    Raises:
        ValueError: If a part is missing or not finished (the error names
            it), the parts are not of one batch, a file is damaged or does
            not belong there, or two runs saved different good results of a
            row (a good one replaces a failed one, and of two failed ones
            the first that is read is kept).
        FileNotFoundError: If there is no such folder.
    """
    folder = pathlib.Path(folder)
    found = sorted(_names(folder).items())
    journals = {k: _journals(folder, k, names) for k, names in found}
    parts = {k: _Part.read(folder, k) for k in journals}
    if not parts:
        raise ValueError(f"no part of a batch in {folder}")
    first = next(iter(parts.values())).says
    if first["version"] != _version.__version__:
        raise ValueError(
            f"{folder} was saved by msoaxon {first['version']}, and this is "
            f"{_version.__version__}: join it with the version that saved it"
        )
    n = first["count"]
    for k, part in parts.items():
        expected = {**first, "part": k, "shapes": part.says["shapes"]}
        _same(expected, part.says, folder / f"{k}.json")
    rows: list[Any] = [None] * first["rows"]
    seals: list[Any] = [None] * first["rows"]
    if len(parts) == n:
        for k, part in parts.items():
            part.load(journals[k], rows, seals)
        left = sorted({_part_of(i, n) for i, r in enumerate(rows) if r is None})
        lacking = len(left)
    else:
        lacking = n - len(parts)
        some = range(min(n, len(parts) + 10))  # n can be very large
        left = [k for k in some if k not in parts]
    if lacking:
        more = ", ..." if lacking > 10 else ""
        raise ValueError(
            f"{lacking} of {n} parts of {folder} missing or not finished: "
            f"{', '.join(map(str, left[:10]))}{more}. Call batch_part again "
            "for each, with the same arguments, then join"
        )
    return rows
