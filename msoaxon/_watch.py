"""The module constants that a cached result was built with (#321).

A cache of membranes or of stability verdicts is keyed by key(): a digest
of every constant of the modules in WATCHED, so that a result is never
reused under other constants. A constant is a module attribute named in
capitals, with or without a leading underscore. Every one is digested,
whatever it holds, except the caches named in CACHES; a value of a kind
_plain() does not know makes key() raise, so that none is left out
without notice.

The rule, which the modules' docstrings repeat: a constant may be
rebound (`multi.V_NA = 74.0`) between runs, not while a run is going on
in another thread. A container in one must not be changed in place
(`_fast._GATING["na_open_h"] = 0`), and importlib.reload of an msoaxon
module is unsupported: neither is seen. A cache does not keep a result
if the constants changed during its build, but a change undone before
the build ends goes unseen.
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
# the caches among them, which hold results and so are not constants
CACHES = frozenset(
    {
        "msoaxon.multi._STABILITY",
        "msoaxon.multi._M_JAC",
        "msoaxon.two._STABILITY",
    }
)

_CONSTANT = re.compile(r"_?[A-Z][A-Z0-9_]*")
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

    Raises:
        TypeError: If a constant holds a value of a kind _plain() does not
            know, with its name.
    """
    global _last  # noqa: PLW0603
    count = _changes
    last = _last
    if last is not None and last[0] == count:
        return last[1]
    snapshot = [
        (name, attr, _named(name, attr, raw)) for name, attr, raw in constants()
    ]
    digest = hashlib.blake2b(
        pickle.dumps(snapshot, protocol=5), digest_size=16
    ).digest()
    _last = count, digest
    return digest


def constants() -> list[tuple[str, str, Any]]:
    """Returns (module, name, value) of every constant, the caches left out."""
    return [
        (name, attr, raw)
        for name in WATCHED
        if (module := sys.modules.get(name)) is not None
        # copies in one step: another thread may set or store meanwhile
        for attr, raw in sorted(dict.copy(vars(module)).items())
        if _CONSTANT.fullmatch(attr) and f"{name}.{attr}" not in CACHES
    ]


def _named(module: str, name: str, value: Any) -> Any:
    """Returns _plain(value), or raises with the constant's name."""
    try:
        return _plain(value)
    except TypeError as e:
        raise TypeError(f"{module}.{name}: {e}") from None


def _plain(value: Any) -> Any:  # noqa: C901, PLR0911  (one return per kind)
    """Returns a constant as numbers, strings, bytes and tuples.

    Raises:
        TypeError: For a value of a kind it does not know.
    """
    if value is None or isinstance(value, bool | int | float | complex | str):
        return value
    if isinstance(value, bytes):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if type(value) is np.ndarray:  # a subclass (np.ma, ...) is an error
        if value.dtype.hasobject:
            return ("objects", value.shape, _plain(value.tolist()))
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if sparse.issparse(value):
        value = sparse.csc_matrix(value)
        parts = (value.indptr, value.indices, value.data)
        return ("sparse", value.shape, *map(_plain, parts))
    if isinstance(value, tuple | list):
        return (type(value).__name__, *map(_plain, value))
    if isinstance(value, set | frozenset):
        return (type(value).__name__, *sorted(map(_plain, value), key=repr))
    if isinstance(value, dict):
        value = dict.copy(value)  # in one step
        items = ((_plain(k), _plain(v)) for k, v in value.items())
        return (type(value).__name__, *sorted(items, key=repr))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = [getattr(value, f.name) for f in dataclasses.fields(value)]
        return (type(value).__name__, *map(_plain, fields))
    if isinstance(value, types.ModuleType):
        return ("module", value.__name__)
    raise TypeError(
        f"_watch cannot digest a {type(value).__name__}: name it in "
        "_plain(), or in CACHES if it is a cache"
    )
