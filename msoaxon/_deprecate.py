"""The old API names' deprecation (plan row 15c; D2b, N1a).

Each function the new API renames keeps working under its old name for one
minor release and goes in 2.0.0. A call of an old name from outside
msoaxon warns DeprecationWarning, naming the new one. msoaxon's own calls
do not warn: the new names wrap the old functions' bodies, and old
functions call each other.
"""

import functools
import inspect
import sys
import warnings
from collections.abc import Callable
from typing import Any

from msoaxon import _checks

# every renamed function: "module.old" -> what replaces it, as a user calls it
RENAMED: dict[str, str] = {}


def internal(module: str) -> bool:
    """Returns whether a module name is msoaxon's own."""
    return module == "msoaxon" or module.startswith("msoaxon.")


def renamed(new: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Marks a function as the old name of `new`, deprecated until 2.0.0.

    Args:
        new: The new name as a user calls it, e.g.
            "coincidence.coincident_threshold" or "msoaxon.run".

    Returns:
        A decorator; the function it returns calls the old one unchanged,
        after warning when its caller's module is not part of msoaxon. It
        first refuses the modes that 2.0.0 removed (#321), so also where the
        old one would answer without a run. The new names pass here too.
    """

    def wrap(fn: Callable[..., Any]) -> Callable[..., Any]:
        old = f"{fn.__module__.removeprefix('msoaxon.')}.{fn.__name__}"
        message = (
            f"{old} is deprecated and goes in msoaxon 2.0.0; use {new} "
            "(PYTHON.md, 'The new API')"
        )
        RENAMED[old] = new
        names = list(inspect.signature(fn).parameters)
        at = names.index("model_kw") if "model_kw" in names else len(names)

        @functools.wraps(fn)
        def deprecated(*args: Any, **kwargs: Any) -> Any:
            caller = sys._getframe(1).f_globals.get("__name__", "")
            if not internal(caller):
                warnings.warn(message, DeprecationWarning, stacklevel=2)
            _checks.check_environment()
            _checks.refuse_mode(kwargs)
            _checks.refuse_mode(
                args[at] if at < len(args) else kwargs.get("model_kw")
            )
            return fn(*args, **kwargs)

        return deprecated

    return wrap
