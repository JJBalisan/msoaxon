"""The module constants that a cached result was built with (#321).

A cache of membranes or of stability verdicts is keyed by key(): a digest
of every constant of the modules in WATCHED, so that a result is never
reused under other constants, and no name can be left out of the key. A
constant is a module attribute named in capitals (with or without a
leading underscore) whose value is a number, string, array, tuple, a
dict with string keys (not empty: a cache is not a constant) or a frozen
dataclass of those.

Module constants may be changed between runs, not while a run is going on
in another thread: a cache does not keep a result if they changed during
its build, but a change undone before the build ends goes unseen.
"""

import dataclasses
import hashlib
import pickle
import re
import sys
import types
from typing import Any

import numpy as np
from scipy import sparse

WATCHED = ("msoaxon.constants", "msoaxon.multi", "msoaxon.two", "msoaxon._fast")

_CONSTANT = re.compile(r"_?[A-Z][A-Z0-9_]*")
_SKIP = object()  # what is not a constant: a function, class, cache, ...
_changes = 0  # attributes set on a watched module so far
_last: tuple[int, bytes] | None = None  # (_changes, key()) at the last key()


class _Watched(types.ModuleType):
    """A module that counts the attributes set on it."""

    def __setattr__(self, name: str, value: Any) -> None:
        """Sets an attribute, and counts it."""
        global _changes  # noqa: PLW0603  (the count is this module's state)
        _changes += 1
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        """Deletes an attribute, and counts it."""
        global _changes  # noqa: PLW0603
        _changes += 1
        super().__delattr__(name)


def watch(name: str) -> None:
    """Counts every attribute set on module `name` from now on."""
    global _changes  # noqa: PLW0603
    sys.modules[name].__class__ = _Watched
    _changes += 1


def changes() -> int:
    """Returns how many attributes have been set on the watched modules."""
    return _changes


def key() -> bytes:
    """Returns a digest of every constant of the WATCHED modules.

    Worked out again only after an attribute was set on one of them, so a
    call costs a comparison otherwise.
    """
    global _last  # noqa: PLW0603
    count = _changes
    last = _last
    if last is not None and last[0] == count:
        return last[1]
    snapshot = [
        (name, attr, value)
        for name in WATCHED
        if (module := sys.modules.get(name)) is not None
        # copies in one step: another thread may set or store meanwhile
        for attr, raw in sorted(dict.copy(vars(module)).items())
        if _CONSTANT.fullmatch(attr) and (value := _plain(raw)) is not _SKIP
    ]
    digest = hashlib.blake2b(
        pickle.dumps(snapshot, protocol=5), digest_size=16
    ).digest()
    _last = count, digest
    return digest


def _plain(value: Any) -> Any:  # noqa: PLR0911  (one return per kind)
    """Returns a constant as numbers, strings, bytes and tuples, or _SKIP."""
    if value is None or isinstance(value, bool | int | float | complex | str):
        return value
    if isinstance(value, bytes):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return _SKIP
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if sparse.issparse(value):
        value = sparse.csc_matrix(value)
        return _plain(
            ("sparse", value.shape, value.indptr, value.indices, value.data)
        )
    if isinstance(value, tuple | frozenset):
        items = (
            sorted(value, key=repr) if isinstance(value, frozenset) else value
        )
        return _all((type(value).__name__, *items))
    if isinstance(value, dict):
        value = dict.copy(value)  # in one step, as a cache may grow
        if not value or not all(isinstance(k, str) for k in value):
            return _SKIP  # a cache, keyed by cells, empty or not
        return _all(("dict", *sorted(value.items())))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        if not type(value).__dataclass_params__.frozen:
            return _SKIP
        fields = [getattr(value, f.name) for f in dataclasses.fields(value)]
        return _all((type(value).__name__, *fields))
    return _SKIP


def _all(items: tuple[Any, ...]) -> Any:
    """Returns the items _plain, or _SKIP if any of them is not a constant."""
    out = tuple(map(_plain, items))
    return _SKIP if any(x is _SKIP for x in out) else out
