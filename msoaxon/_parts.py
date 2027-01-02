"""msoaxon.batch_part and join_batch: a batch in saved parts (#346).

One folder holds a batch. Part k has a manifest, `k.json`, which says what
was computed, and a journal for each run of the part, `k-<random>.rows`. A
run writes to its own journal only, so no two processes share a file and
nothing needs a lock. Everything is stored as data: reading it runs no code
that a file names.
"""

import collections
import contextlib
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
import time
import types
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent import futures
from typing import Any

import numpy as np
from scipy import sparse

from msoaxon import (
    _batch,
    _channel_file,
    _checks,
    _common,
    _fast,
    _namespaces,
    _parallel,
    _version,
    models,
    multi,
    synaptic,
)

_ATOMS = (str, int, bool)  # as they are in JSON
# floats saved by their bits, each under its own name
_FLOATS = (float, synaptic.DefaultTEnd, _common._PapersHeight)
_LIMIT = 64 * 1024 * 1024  # the most bytes of one row, or of one manifest
_PARTS = 2**32  # the most parts of a batch
_DTYPES = {np.dtype(kind).str for kind in np.typecodes["AllInteger"] + "?efdFD"}
_NAME = re.compile(r"(0|[1-9][0-9]*)(\.json|-[0-9a-f]{16}\.rows)")
# A record: the row's number, the payload's length and a seal of these two;
# the payload; a seal of it all. The first seal tells a wrong length from a
# record that was cut off.
_HEAD = struct.Struct(">QI")
_SEAL = 16
_UNREADABLE = ValueError, TypeError, KeyError, RecursionError, struct.error


def _json(value: Any) -> bytes:
    text = json.dumps(
        value, allow_nan=False, ensure_ascii=False, separators=(",", ":")
    )
    # escaped, two halves of a character would be the same as the whole
    return text.encode("utf-8", "surrogatepass")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value: Any) -> str:
    return _sha(_json(value))


@functools.cache
def _classes() -> dict[str, type]:
    """The package's own named tuples and dataclasses, by their full names."""
    # what the package's import leaves out: these import the others
    for name in (
        "_channel_file",
        "_general",
        "_general_cell",
        "_cable",
        "_swc",
        "channels",
        "resonance",
        "somatic",
        "threshold",
        "trains",
        "chains",
        "populations",
    ):
        importlib.import_module(f"msoaxon.{name}")
    return {
        f"{c.__module__}.{c.__qualname__}": c
        for held in _namespaces.NAMESPACES
        for c in held.values()
        if isinstance(c, type)
        and _checks.internal(c.__module__)
        and (dataclasses.is_dataclass(c) or issubclass(c, tuple))
    }


# of the files that count
_FOLDERS = ("", "data/", "data/cards/", "data/channels/")


def _files() -> str:
    """A digest of msoaxon's modules, data files and compiled part."""
    digest = hashlib.sha256()
    for module in (__file__, _fast._ext.__file__):
        folder = pathlib.Path(os.path.dirname(module))
        found = [folder.glob(f"{sub}[!.]*") for sub in _FOLDERS]
        for path in sorted(path for paths in found for path in paths):
            if path.suffix in (".py", ".json", ".so", ".pyd"):
                digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


_IMPORTED = _files()


@functools.cache
def _package() -> str:
    """The digest of msoaxon's files, as this process first read them.

    A module that is only imported now can be of changed files: an error.
    """
    if not __file__.endswith(".py"):
        raise ValueError("a batch part needs msoaxon's source files (.py)")
    _classes()  # imports the rest
    if _files() != _IMPORTED:
        raise ValueError(
            "msoaxon's own files changed after this process imported them: "
            "restart Python, or make a new pool"
        )
    return _IMPORTED


def _pack(value: Any, name: str = "") -> Any:  # noqa: PLR0911, PLR0912
    """Returns a value as JSON data that keeps its type and every bit.

    Args:
        value: Plain data, NumPy numbers or arrays, or msoaxon's own classes.
        name: What the caller calls it, if it is an argument of the batch
            and not a result. It is only compared then, never read back:
            functions are taken too, and an array by its digest.

    Raises:
        TypeError: For anything else, a subclass of these too, and for what
            a worker process or a file would change.
    """
    kind = type(value)
    if value is None or any(kind is c for c in _ATOMS):
        return value
    if any(kind is c for c in _FLOATS):
        return [kind.__name__, struct.pack(">d", value).hex()]
    if kind is complex:
        return ["complex", struct.pack(">dd", value.real, value.imag).hex()]
    title = f"{kind.__module__}.{kind.__qualname__}"
    prefix = name and f"{name}: "
    array = kind is np.ndarray
    if array or (isinstance(value, np.generic) and kind is value.dtype.type):
        dtype, code, flags = value.dtype, value.dtype.str, value.flags
        kept = code in _DTYPES and np.dtype(code).char == dtype.char
        if not kept or dtype.metadata:
            raise TypeError(
                f"{prefix}a {title} of {dtype!r} cannot be saved "
                "exactly: convert it to a usual type, such as float64"
            )
        if array and name and not (flags.forc and flags.behaved):
            raise TypeError(f"{name} is {_fault(value)}; pass {name}.copy()")
        # a sum depends on the order in memory, so that is kept too
        order = "F" if array and flags.fnc else "C"
        bits = (_sha if name else bytes.hex)(value.tobytes(order))
        return ["array" if array else "scalar", code, value.shape, order, bits]
    fixed = kind is _channel_file.Fixed  # a mapping of a channel file
    if kind is dict or fixed:
        pairs = []
        for k, v in value.items():  # the key first: then its text is safe
            pairs.append([_pack(k, name), _pack(v, name and f"{name}[{k!r}]")])
        return ["Fixed" if fixed else "dict", pairs]
    items = None
    if kind is tuple or kind is list:
        title, items = kind.__name__, value
    elif kind is sparse.csc_array:
        title = "csc_array"
        items = (value.data, value.indices, value.indptr, value.shape)
    elif _classes().get(title) is kind:
        items = value
        if not issubclass(kind, tuple):
            items = [getattr(value, f.name) for f in dataclasses.fields(kind)]
        if issubclass(kind, multi._Bundle):  # made its arrays read-only
            name = ""
    if items is not None:
        items = enumerate(items)
        return [title, [_pack(x, name and f"{name}[{i}]") for i, x in items]]
    if name and kind is functools.partial and not vars(value):
        args = _pack(value.args, f"{name}.args")
        return [_pack(value.func, name), args, _keywords(value.keywords)]
    if name and callable(value):
        return _function(value)
    raise TypeError(
        f"{prefix}a {title} cannot be saved: only numbers, text, None, tuples, "
        "lists, dicts, NumPy arrays and msoaxon's own results can"
    )


def _keywords(given: dict[str, Any]) -> list:
    """The keywords of a call as data, each called by its own name."""
    a = "a keyword"
    return [[_pack(k, a), _pack(v, k or a)] for k, v in given.items()]


def _fault(array: np.ndarray) -> str:
    """Why an array would reach a worker process as another one."""
    sides = zip(array.strides, array.shape, strict=True)
    least = min((step for step, size in sides if size > 1), default=1)
    if least <= 0:
        return "reversed" if least else "broadcast"
    if not array.flags.forc:
        return "a view with gaps or moved axes"
    return "not aligned" if array.flags.writeable else "read-only"


def _unpack(value: Any) -> Any:  # noqa: PLR0911
    """Returns what _pack was given."""
    if value is None or any(type(value) is c for c in _ATOMS):
        return value
    match value:
        case ["float" | "DefaultTEnd" | "_PapersHeight" as kind, str(bits)]:
            number = struct.unpack(">d", bytes.fromhex(bits))[0]
            if kind == "_PapersHeight":  # the default itself, as it was
                return _common.FACTOR
            return number if kind == "float" else synaptic.DefaultTEnd(number)
        case ["complex", str(bits)]:
            return complex(*struct.unpack(">dd", bytes.fromhex(bits)))
        case ["tuple" | "list" as kind, list(items)]:
            return (tuple if kind == "tuple" else list)(map(_unpack, items))
        case ["dict" | "Fixed" as kind, list(items)]:
            made = {_unpack(k): _unpack(v) for k, v in items}
            return made if kind == "dict" else _channel_file.Fixed(made)
        case ["csc_array", list(items)]:
            data, indices, indptr, shape = map(_unpack, items)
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
        return kind._make(values)  # type: ignore[attr-defined]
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

    Its code, defaults and attributes. For msoaxon's own, which are closures
    (its argument checks), _package stands for these.

    Raises:
        TypeError: If an import by its name does not give fn itself, or it
            holds values of its own.
    """
    where = getattr(fn, "__qualname__", type(fn).__qualname__)
    own, found = False, None
    if type(fn) is types.FunctionType:
        own, found = _batch._held(fn), sys.modules.get(fn.__module__)
        for name in fn.__qualname__.split("."):
            found = getattr(found, name, None)
    if not own and (found is not fn or fn.__closure__):
        raise TypeError(
            f"{where}: a batch's function must be a function at the top level "
            "of a module, or functools.partial of one without attributes. A "
            "bound method, an object with __call__, a lambda, a nested "
            "function and what a decorator puts in a function's place can "
            "hold values that a saved batch cannot check: give those as "
            "keywords of a top level function"
        )
    held = [] if own else [_code(fn.__code__)]
    for name in () if own else ("__defaults__", "__kwdefaults__", "__dict__"):
        held.append(_pack(getattr(fn, name), f"{where}.{name}"))
    # a worker process imports the script itself under another name
    module = fn.__module__.replace("__mp_main__", "__main__")
    return ["function", module, fn.__qualname__, _digest(held)]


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

    names = ("name", "flags", "names", "varnames", "freevars", "cellvars")
    counts = ("argcount", "posonlyargcount", "kwonlyargcount")
    data = [getattr(code, f"co_{name}") for name in names + counts]
    data += [code.co_code.hex(), code.co_exceptiontable.hex()]
    return _digest([data, *map(constant, code.co_consts)])


def _part_of(row: int, n: int) -> int:
    """The part of a row: of each n in turn, one a part, rotated by one."""
    return (row + row // n) % n


def _share(k: int, n: int, rows: int) -> int:
    """How many of the first `rows` rows _part_of gives to part k of n."""
    blocks, rest = divmod(rows, n)  # of each n in a row, every part has one
    return blocks + ((k - blocks) % n < rest)


def _seal(secret: bytes, data: bytes) -> bytes:
    return hashlib.blake2b(data, digest_size=_SEAL, key=secret).digest()


# On Windows a file cannot be opened in the moment in which another
# process gives it its name or removes a name of it. _open tries again,
# _OPEN_TRIES times with _OPEN_NAP_S between: a second in all.
_OPEN_TRIES = 100
_OPEN_NAP_S = 0.01


def _open(path: pathlib.Path) -> Any:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path} is no file of a batch part")
    for _ in range(_OPEN_TRIES if sys.platform == "win32" else 0):
        try:
            return path.open("rb")
        except PermissionError:
            _checks.let_handlers_pass()
            time.sleep(_OPEN_NAP_S)
    return path.open("rb")


def _written(
    path: pathlib.Path,
    data: bytes,
    place: Callable[[pathlib.Path, pathlib.Path], None] | None = None,
) -> None:
    """Writes data to path, whole or not at all.

    First to a draft beside it, which then takes its place: a file that
    was there is replaced only by the complete new one, or as `place`
    does it: a manifest's (_place) is never replaced.
    """
    draft = path.with_name(f".{secrets.token_hex(8)}.tmp")
    try:
        with draft.open("xb") as f:
            f.write(data)
        (place or os.replace)(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def _place(draft: pathlib.Path, path: pathlib.Path) -> None:
    """Gives a finished draft the manifest's name, if none is there yet.

    In one step, so a reader finds the whole manifest or none. A manifest
    that is there is never replaced: on Windows, replacing a file that
    another process reads fails for one of the two. There os.rename
    refuses a name that is taken. Elsewhere it would replace it, so the
    draft is linked under the name instead, which is refused in the same
    way. The caller removes the draft.

    On a disk without hard links (not Windows) the draft replaces what is
    there, as before: that is safe where a reader keeps the file it opened.
    """
    try:
        if sys.platform == "win32":
            os.rename(draft, path)
        else:
            os.link(draft, path)
    except FileExistsError:
        _checks.let_handlers_pass()  # another first run's: it is read next
    except OSError:
        _checks.let_handlers_pass()
        if sys.platform == "win32":
            raise
        os.replace(draft, path)


_COMPARED = ("package", "python", "quantity", "arguments", "cells")


def _shapes(says: Any, k: int) -> dict[str, Any]:
    """Checks what is read of part k's manifest; returns its morphologies.

    These are all its fields that msoaxon reads. The others (_COMPARED)
    must be there, and are only compared, as text, with those of this
    batch (_same).

    Raises:
        TypeError, KeyError, ValueError: For a field that is missing, or not
            as batch_part writes it. The caller names the file.
    """
    if type(says) is not dict or type(says["shapes"]) is not dict:
        raise TypeError("no manifest")
    if type(says["version"]) is not str:
        raise TypeError("no version")
    for name in _COMPARED:
        says[name]  # a KeyError if it is missing
    form, part, count, rows = (
        says[name] for name in ("format", "part", "count", "rows")
    )
    if any(type(v) is not int for v in (form, part, count, rows)):
        raise TypeError("no whole number")  # True and 1.0 are none
    if form != 1 or not k == part < count <= _PARTS or rows < 0:
        raise ValueError("no part of a batch")
    return {name: _unpack(packed) for name, packed in says["shapes"].items()}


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
    shapes: dict[str, Any]

    def __post_init__(self) -> None:
        self.secret = hashlib.sha256(self.body).digest()

    @classmethod
    def read(cls, folder: pathlib.Path, k: int) -> "_Part":
        """Reads a part's manifest, or raises ValueError with its path."""
        path = folder / f"{k}.json"
        with _open(path) as f:
            data = f.read(_LIMIT + 1)
        digest, _, body = data.partition(b"\n")
        if len(data) > _LIMIT or _sha(body).encode() != digest:
            raise _damaged(path)
        try:
            says = json.loads(body)
            shapes = _shapes(says, k)
        except _UNREADABLE as e:
            _checks.let_handlers_pass()
            raise _damaged(path) from e
        return cls(folder, body, says, shapes)

    def publish(self) -> "_Part":
        """Writes the manifest, whole or not at all, and returns the one there.

        Two first runs can both write it: the first one's stays (_place).
        If their arguments differ, the rows of the other do not fit it: an
        error here, not a mixture.
        """
        path = self.folder / f"{self.says['part']}.json"
        data = _sha(self.body).encode() + b"\n"
        if len(data) + len(self.body) > _LIMIT:
            raise ValueError("too many morphologies in a part: use more parts")
        self.folder.mkdir(parents=True, exist_ok=True)
        if not path.exists() and not path.is_symlink():
            _written(path, data + self.body, _place)
        there = _Part.read(self.folder, self.says["part"])
        _same(self.says, there.says, path)
        return there

    def load(self, names: Iterable[str], rows: dict[int, tuple]) -> None:
        """Puts (row, seal) of each saved row into rows."""
        for name in sorted(names):
            path = self.folder / name
            for i, seal, payload in self._records(path):
                old, known = rows.get(i, (None, None))
                if seal == known:
                    continue
                try:
                    row = _unpack(json.loads(payload))
                    if row["model"] == "multi" and row["morph"] is not None:
                        row["morph"] = self.shapes[row["morph"]]
                    failed = row["error"] is not None
                except _UNREADABLE as e:
                    _checks.let_handlers_pass()
                    raise _damaged(path) from e
                if old and failed:
                    continue
                if old and old["error"] is None:
                    raise ValueError(
                        f"row {i} was saved twice with different results "
                        f"(the second in {path}): the quantity does not "
                        "give the same result each time"
                    )
                rows[i] = row, seal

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
                payload = f.read(length)
                if len(payload) < length or len(seal := f.read(_SEAL)) < _SEAL:
                    return  # at once: a file that is copied can still grow
                if _seal(self.secret, head + payload) != seal:
                    raise _damaged(path)
                yield i, seal, payload


def _save(
    part: _Part, shapes: dict[int, str], file: Any, result: tuple[int, dict]
) -> None:
    """Appends a row to a run's journal, and hands it to the system."""
    i, row = result
    if i in shapes:
        row = {**row, "morph": shapes[i]}
    try:
        payload = _json(_pack(row))
    except (TypeError, ValueError, RecursionError) as e:
        _checks.let_handlers_pass()
        raise TypeError(f"the result of row {i}: {e}") from e
    if len(payload) > _LIMIT:
        raise ValueError(f"the result of row {i} is over 64 MiB when saved")
    head = _HEAD.pack(i, len(payload))
    head += _seal(part.secret, head)
    file.write(head + payload + _seal(part.secret, head + payload))
    file.flush()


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
        "package": _package(),
        "python": "{}.{}".format(*sys.version_info),
        "quantity": _pack(quantity, "quantity"),
        "arguments": _digest([_pack(seed, "seed"), _keywords(kw)]),
    }


def _row(task: tuple[int, tuple, Any, str]) -> tuple[int, dict[str, Any]]:
    """A row of batch with its number, or ValueError if not as asked."""
    i, given, seed, asked = task

    def check() -> None:
        if _digest(_asked(given[0], seed, given[3])) != asked:
            raise ValueError(
                f"row {i} was not saved: the function, its arguments or "
                "msoaxon's files are not those that this part began with. A "
                "worker process holds older code (make a new pool), or the "
                "run changed a default, an attribute or a keyword (copy it "
                "in the function)"
            )

    check()
    try:
        row = _batch._row(given, (Warning,))
    except Warning as e:
        _checks.let_handlers_pass()
        raise ValueError(
            f"row {i} was not saved: a warning filter makes this warning an "
            f"error. Remove the filter. {type(e).__name__}: {e}"
        ) from e
    check()
    return i, row


def _described(
    asked: dict,
    cells: Sequence[models.Cell],
    folder: pathlib.Path,
    k: int,
    n: int,
) -> tuple[_Part, dict[int, str]]:
    """A part of a new batch, and the digest of each row's morphology.

    A morphology is far larger than a row and shared by many, so it is saved
    once, in the manifest.
    """
    digest = hashlib.sha256()
    known: dict[int, tuple[str, Any]] = {}  # by id: packing one is slow
    shapes: dict[str, Any] = {}
    of: dict[int, str] = {}
    for i, cell in enumerate(cells):
        kind = models._own_kind(cell)
        if kind is None:
            base = models._class_kind(cell)
            papers = base is None or base.name in ("multi", "two")
            own = "Multi or Two" if papers else base.cls.__name__
            raise TypeError(
                f"cells of batch_part must be {own} itself, "
                f"not a subclass, got {type(cell).__name__}"
            )
        reason = kind.lack(models._PARTS, "batch_part", cell)
        if reason is not None:  # before a folder is made
            raise TypeError(reason)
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
                shapes[name] = packed
        digest.update(_json(_keywords(row)) + b"\n")
    says = {
        "format": 1,
        **asked,
        "cells": digest.hexdigest(),
        "rows": len(cells),
        "count": n,
        "part": k,
        "shapes": shapes,
    }
    body = _json(says)
    return _Part(folder, body, json.loads(body), {}), of


def _journals(
    folder: pathlib.Path, only: int | None = None
) -> dict[int, list[str]]:
    """The journals of each part that has a file in the folder.

    Hidden files are left out: a manifest being written, or the system's.

    Raises:
        ValueError: For any other file, such as a copy with another name, and
            for a journal (of part `only`) without the manifest.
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
        k = int(match[1])
        found.setdefault(k, []).extend([name] * (match[2] != ".json"))
        if only in (None, k) and not (folder / f"{k}.json").exists():
            raise ValueError(
                f"{folder / name} has rows of part {k}, but {k}.json is "
                "missing: copy that too, or move the rows away"
            )
    return found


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
    saved with its "error", and is not tried again. Warnings are not saved:
    the run that computes a row shows them, if it is not killed or stopped
    by an error. Arrays come back writeable; flags.owndata is not kept.

    What cannot be saved and compared exactly is refused (docs/api.md). So
    is a saved part with other cells, seed, keywords, files of msoaxon or
    minor version of Python, or if quantity itself was edited; it and its
    arguments are compared again before and after every row. Not seen: a
    change of functions it calls, globals (msoaxon's constants too), files it
    reads and numerical libraries. Use a new folder after one. Do not edit or
    reload msoaxon during a sweep: its files are compared as each process
    first read them. After an edit, start Python again.

    Args:
        quantity: As for batch, but a function at the top level of a module
            or functools.partial of one, as is a function among the keywords.
            A decorator must return the function itself, not one around it.
        cells: All cells of the batch, the same for every part.
        folder: A folder for this batch alone; made if it is not there.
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
            result that cannot be saved. All but the last are refused before
            the folder is touched.
        ValueError: As batch does, for k and n that are no part, for a
            folder of another batch or with a damaged file, and for a row (not
            saved) whose run changed its arguments or made a warning an error.
    """
    k = _checks.whole("k", k, "batch_part")
    n = _checks.whole("n", n, "batch_part")
    if not 0 <= k < n <= _PARTS:
        raise ValueError(
            f"part k of n needs 0 <= k < n <= 2**32, got {k} of {n}"
        )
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
    asked = _asked(quantity, seed, kw)
    part, shapes = _described(asked, cells, folder, k, n)
    # before the manifest: nothing is added to a folder of other files
    names = _journals(folder, k).get(k, []) if folder.exists() else []
    part = part.publish()
    rows: dict[int, tuple] = {}
    part.load(names, rows)
    tasks, asks = [], _digest(asked)
    for i in mine:
        if i not in rows:
            # spawn(len(cells))[i], without making the other parts' seeds
            child = np.random.SeedSequence(seed, spawn_key=(i,))
            drawn = int(child.generate_state(1)[0]) if seeded else None
            tasks.append((i, (quantity, cells[i], drawn, kw), seed, asks))
    if tasks:
        name = f"{k}-{secrets.token_hex(8)}.rows"
        with contextlib.closing((folder / name).open("xb")) as file:
            _parallel._map_tasks(
                _parallel.About(_row, "quantity", quantity),
                tasks,
                workers,
                executor,
                each=functools.partial(_save, part, shapes, file),
            )
        part.load([name], rows)  # so that a later call gives the same
    return [rows[i][0] for i in mine]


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
            row. (A good one replaces a failed one; of two failed, one is kept.)
        FileNotFoundError: If there is no such folder.
    """
    folder = pathlib.Path(folder)
    journals = _journals(folder)
    parts = {k: _Part.read(folder, k) for k in sorted(journals)}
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
    rows: dict[int, tuple] = {}
    for k, part in parts.items():
        part.load(journals[k], rows)
    # counted, not looked for row by row: a manifest can say any number
    have = collections.Counter(_part_of(i, n) for i in rows)
    begun = {k for k in parts if have[k] < _share(k, n, first["rows"])}
    some = range(min(n, len(parts) + 10))  # n can be very large
    left = sorted(begun.union(k for k in some if k not in parts))
    if left:
        lacking = n - len(parts) + len(begun)
        more = ", ..." if lacking > 10 else ""
        raise ValueError(
            f"{lacking} of {n} parts of {folder} missing or not finished: "
            f"{', '.join(map(str, left[:10]))}{more}. Call batch_part again "
            "for each, with the same arguments, then join"
        )
    return [rows[i][0] for i in range(first["rows"])]
