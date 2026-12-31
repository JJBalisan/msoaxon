"""Data-only checkpoints for independent jobs of one batch."""

import dataclasses
import functools
import hashlib
import json
import math
import os
import pathlib
import struct
import tempfile
from collections.abc import Callable, Sequence
from concurrent import futures
from typing import Any

import numpy as np

from msoaxon import _batch, _parallel, _version, models

# Bound each individual read, including the hex representation of arrays.
_LIMIT = 64 * 1024 * 1024
_DTYPES = {
    np.dtype(order + code).str
    for order in "<>"
    for code in [
        "b1",
        "i1",
        "i2",
        "i4",
        "i8",
        "u1",
        "u2",
        "u4",
        "u8",
        "f2",
        "f4",
        "f8",
        "c8",
        "c16",
    ]
}


def _json(value: Any) -> bytes:
    return json.dumps(value, allow_nan=False, separators=(",", ":")).encode()


def _pack(value: Any) -> Any:
    """Preserves float bits, array shapes and container types."""
    if (
        value is None
        or type(value) is str
        or type(value) is int
        or type(value) is bool
    ):
        return value
    if type(value) is float:
        return ["float", struct.pack(">d", value).hex()]
    if (
        (isinstance(value, np.generic) or type(value) is np.ndarray)
        and value.dtype.str in _DTYPES
        and value.nbytes <= _LIMIT // 2
        and value.ndim <= 32
        and all(d <= _LIMIT for d in value.shape)
    ):
        kind = "scalar" if isinstance(value, np.generic) else "array"
        return [kind, value.dtype.str, value.shape, value.tobytes().hex()]
    if type(value) is tuple or type(value) is list:
        return [type(value).__name__, [_pack(x) for x in value]]
    if type(value) is dict:
        return ["dict", [[_pack(k), _pack(v)] for k, v in value.items()]]
    raise TypeError(f"unsupported batch part data: {type(value).__name__}")


def _unpack(value: Any) -> Any:
    if (
        value is None
        or type(value) is str
        or type(value) is int
        or type(value) is bool
    ):
        return value
    match value:
        case ["float", str(bits)]:
            return struct.unpack(">d", bytes.fromhex(bits))[0]
        case ["tuple", list(items)]:
            return tuple(map(_unpack, items))
        case ["list", list(items)]:
            return list(map(_unpack, items))
        case ["dict", list(items)]:
            return {_unpack(k): _unpack(v) for k, v in items}
        case ["array" | "scalar" as kind, str(code), list(shape), str(bits)]:
            if (
                code in _DTYPES
                and len(shape) <= 32
                and (kind == "array" or not shape)
                and all(type(d) is int and 0 <= d <= _LIMIT for d in shape)
                and math.prod(shape) * np.dtype(code).itemsize * 2 == len(bits)
            ):
                a = np.frombuffer(bytes.fromhex(bits), code).reshape(shape)
                return a[()] if kind == "scalar" else a.copy()
    raise ValueError("invalid batch data")


def _input(value: Any) -> Any:
    """Includes declared fields and bound arguments, never callable code."""
    if dataclasses.is_dataclass(value):
        return [
            type(value).__module__,
            type(value).__qualname__,
            [
                [f.name, _input(getattr(value, f.name))]
                for f in dataclasses.fields(value)
            ],
        ]
    if isinstance(value, functools.partial):
        return [
            "partial",
            _input(value.func),
            _input(value.args),
            _input(value.keywords),
        ]
    if callable(value):
        return ["function", value.__module__, value.__qualname__]
    if isinstance(value, tuple | list):
        return [
            type(value).__module__,
            type(value).__qualname__,
            list(map(_input, value)),
        ]
    if isinstance(value, dict):
        return ["mapping", [[_input(k), _input(v)] for k, v in value.items()]]
    return _pack(value)


def _write(path: pathlib.Path, data: bytes) -> None:
    if len(data) > _LIMIT:
        raise ValueError("batch part row exceeds 64 MiB")
    with tempfile.NamedTemporaryFile(
        dir=os.path.dirname(path), prefix=".tmp-", delete=False
    ) as f:
        f.write(data)
    os.replace(f.name, path)


def _read(path: pathlib.Path) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or invalid batch part file {path}")
    with path.open("rb") as f:
        data = f.read(_LIMIT + 1)
    if len(data) > _LIMIT:
        raise ValueError(f"oversized batch part file {path}")
    return data


def _record(header: bytes, index: int, fields: dict) -> bytes:
    payload = _json(_pack(fields))
    digest = hashlib.sha256(header + _json(index) + payload)
    return digest.hexdigest().encode() + b"\n" + payload


def _save(task: tuple) -> dict:
    path, header, index, args = task
    row = _batch._row(args)
    head = _batch._head(*args[1:3])
    fields = {k: v for k, v in row.items() if k not in head}
    _write(path, _record(header, index, fields))
    return row


def _restore(path: pathlib.Path, header: bytes, i: int, head: dict) -> dict:
    data = _read(path)
    try:
        checksum, payload = data.split(b"\n", 1)
        if (
            hashlib.sha256(header + _json(i) + payload).hexdigest().encode()
            != checksum
        ):
            raise ValueError
        fields = _unpack(json.loads(payload))
        if (
            isinstance(fields, dict)
            and all(isinstance(k, str) and k not in head for k in fields)
            and (
                fields["error"] is None
                or (len(fields) == 1 and isinstance(fields["error"], str))
            )
            and _record(header, i, fields) == data
        ):
            return head | fields
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OverflowError,
        RecursionError,
        struct.error,
    ):
        pass
    raise ValueError(f"damaged batch part row {path}")


def _check(folder: pathlib.Path, expected: set[str]) -> None:
    for path in folder.iterdir():
        if path.name not in expected and not path.name.startswith(".tmp-"):
            raise ValueError(f"unexpected or duplicate batch part file {path}")


def _check_root(root: pathlib.Path, n: int) -> None:
    if not root.is_dir():
        raise ValueError("missing batch parts directory")
    for path in root.iterdir():
        if not path.name.isdecimal() or str(int(path.name)) != path.name:
            raise ValueError(f"unexpected or duplicate part {path}")
        if int(path.name) >= n:
            raise ValueError("wrong batch part count")


def _manifest(folder: pathlib.Path, header: bytes, create: bool) -> None:
    manifest = folder / "manifest.json"
    if folder.is_symlink():
        raise ValueError(f"invalid batch part {folder.name}")
    if create:
        folder.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            _check(folder, set())
            _write(manifest, header)
    if _read(manifest) != header:
        raise ValueError(
            f"part {folder.name}: damaged manifest or different inputs, "
            "version, part number or count"
        )


def run(
    parts: tuple[str | os.PathLike, int | None, int],
    quantity: Callable,
    cells: Sequence[models.Cell],
    seed: int,
    seeded: bool,
    kw: dict,
    workers: int | None,
    executor: futures.Executor | None,
) -> list[dict]:
    """Runs one part, or reads all parts without scheduling work."""
    match parts:
        case (str() | os.PathLike() as directory, k, n) if (
            type(n) is int
            and 1 <= n <= 2**32
            and (k is None or (type(k) is int and 0 <= k < n))
        ):
            root = pathlib.Path(directory).resolve()
        case _:
            raise ValueError("parts needs (directory, k, n), 0 <= k < n")
    if seeded and seed is None:
        raise ValueError("seeded batch parts need an explicit integer seed")
    digest = hashlib.sha256(_json(_input((quantity, seed, seeded, kw))))
    for cell in cells:
        digest.update(_json(_input(cell)))
    if k is None:
        _check_root(root, n)
    rows = {}
    pending = []
    for part in range(n) if k is None else [k]:
        folder = root / str(part)
        header = _json(
            {
                "format": 1,
                "version": _version.__version__,
                "inputs": digest.hexdigest(),
                "part": part,
                "count": n,
            }
        )
        _manifest(folder, header, k is not None)
        names = {"manifest.json"}
        # Rotate the starting part each block to spread periodic costs.
        for block, start in enumerate(range(0, len(cells), n)):
            i = start + (part - block) % n
            if i >= len(cells):
                continue
            path = folder / f"{i}.json"
            names.add(path.name)
            # Equivalent to spawn(len(cells))[i], without other parts' work.
            child = np.random.SeedSequence(seed, spawn_key=(i,))
            draw = int(child.generate_state(1)[0]) if seeded else None
            if k is None or path.exists():
                head = _batch._head(cells[i], draw)
                rows[i] = _restore(path, header, i, head)
            else:
                pending.append(
                    (path, header, i, (quantity, cells[i], draw, kw))
                )
        _check(folder, names)
    if k is not None:
        save = _parallel.About(_save, "quantity", quantity)
        results = _parallel.map_tasks(save, pending, workers, executor)
        for task, row in zip(pending, results, strict=True):
            rows[task[2]] = row
    return [rows[i] for i in sorted(rows)]
