"""Says which keywords a function takes when given one it does not (#345).

Python's own TypeError names only the one keyword, and a close name at best.
These helpers read the signature after the error, so that a call that works
pays nothing: a try/except costs nothing on the normal path, and the wrapper
below only looks at the types of the numbers and calls the function.
"""

import difflib
import functools
import inspect
import re
from collections.abc import Callable, Iterable
from typing import Any, TypeVar

from msoaxon import _checks, _removed

F = TypeVar("F", bound=Callable[..., Any])

# CPython's: "f() got an unexpected keyword argument 'x'", and from 3.12
# ". Did you mean 'y'?" after it
_UNEXPECTED = re.compile(
    r"^(?P<fn>\S+)\(\) got an unexpected keyword argument '(?P<name>.*?)'"
    r"(?:\. Did you mean .*)?$"
)
# CPython's: "f() got multiple values for argument 'x'" (or "keyword
# argument")
_TWICE = re.compile(
    r"^(?P<fn>\S+)\(\) got multiple values for (?:keyword )?argument "
    r"'(?P<name>.*?)'$"
)
_KEYWORD = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


def keywords(fn: Callable[..., Any], skip: Iterable[str] = ()) -> list[str]:
    """Returns the names fn takes by keyword, in its order.

    Not `skip`, and not the private ones (a leading underscore).
    """
    skip = set(skip)
    return [
        name
        for name, p in inspect.signature(fn).parameters.items()
        if p.kind in _KEYWORD and name not in skip and name[0] != "_"
    ]


def _close(name: str, valid: list[str]) -> list[str]:
    """Returns the close matches of name, closest first, case ignored."""
    by_lower = {v.lower(): v for v in reversed(valid)}
    found = difflib.get_close_matches(
        name.lower(), list(by_lower), n=len(valid)
    )
    return [by_lower[f] for f in found]


def nearest_first(name: str, valid: Iterable[str]) -> list[str]:
    """Returns valid with the close matches of name first, closest first.

    The rest keeps its order. "Close" is difflib's default (ratio 0.6).
    """
    valid = list(valid)
    close = _close(name, valid)
    return close + [v for v in valid if v not in close]


def describe(name: str, valid: Iterable[str]) -> str:
    """Returns "Did you mean 'x'? The keywords are: x, y, z." for a bad name."""
    ordered = nearest_first(name, valid)
    guess = f"Did you mean {ordered[0]!r}? " if _close(name, ordered) else ""
    return f"{guess}The keywords are: {', '.join(ordered)}."


def _wrappers(fn: Callable[..., Any]) -> set[Any]:
    """Returns the code objects of the wrappers around fn's own function."""
    codes: set[Any] = set()
    while hasattr(fn, "__wrapped__"):
        codes.add(getattr(fn, "__code__", None))
        fn = fn.__wrapped__
    return codes


def _binding(error: TypeError, fn: Callable[..., Any]) -> bool:
    """Returns whether error came from binding the call of fn, nowhere deeper.

    Python raises a refused keyword in the frame that calls fn; the only
    frames below that one are fn's own wrappers (functools.wraps ones). A
    frame of fn's body, or of anything it calls, means that the refusal was
    some other call's, which then stays as it was.
    """
    frame = error.__traceback__
    frame = frame.tb_next if frame is not None else None
    wrappers = _wrappers(fn)
    while frame is not None:
        if frame.tb_frame.f_code not in wrappers:
            return False
        frame = frame.tb_next
    return True


def explain(
    error: TypeError,
    fn: Callable[..., Any],
    skip: Iterable[str] = (),
    name: str | None = None,
) -> TypeError | None:
    """Returns the error with the valid keywords, if it is fn's own refusal.

    Args:
        error: A TypeError caught around the call of fn.
        fn: The function called.
        skip: Names of fn that the caller cannot give.
        name: What to call the function in the message, if not what Python
            called it (a private one behind a public one).

    Returns:
        A TypeError that says what the error said and which keywords fn
        takes, closest first, after what replaces it if 2.0.0 removed it
        (_removed.KEYWORDS); None if error is not a refusal of a keyword
        by fn's own call (a call of something else of the same name from
        a body or a callback, see _binding), which then stays as it was.
    """
    text = str(error)
    if " The keywords are: " in text:
        # said once already, by fn's own wrapper (a model's, under
        # msoaxon.run): Python's sentence is its first
        text = text.split(". ", 1)[0]
    found = _UNEXPECTED.match(text)
    if found is None or found["fn"].split(".")[-1] != fn.__name__:
        return None
    if not _binding(error, fn):
        return None
    given = found["name"]
    valid = describe(given, keywords(fn, skip))
    removed = _removed.keyword(fn, given)
    if removed is not None:
        valid = f"{removed} {valid}"
    where = name or found["fn"].removesuffix(".__init__")
    return TypeError(
        f"{where}() got an unexpected keyword argument {given!r}. {valid}"
    )


def unexpected(error: Exception) -> tuple[str, str] | None:
    """Returns (function, keyword) of Python's refusal of a keyword, or None.

    The function as Python names it, without its class or module.
    """
    found = _UNEXPECTED.match(str(error))
    if found is None:
        return None
    return found["fn"].split(".")[-1], found["name"]


def twice(error: Exception) -> tuple[str, str] | None:
    """Returns (function, keyword) of Python's "got multiple values", or None.

    The function as Python names it, without its class or module.
    """
    found = _TWICE.match(str(error))
    if found is None:
        return None
    return found["fn"].split(".")[-1], found["name"]


def refused_by(error: Exception, fn: Callable[..., Any]) -> str | None:
    """Returns the keyword fn's own call refused, as checked() words it.

    The text says it: it survives a worker process, as a traceback does
    not. None for any other error.
    """
    found = _UNEXPECTED.match(str(error).split(". ", 1)[0])
    if found is None or found["fn"].split(".")[-1] != fn.__name__:
        return None
    if " The keywords are: " not in str(error):
        return None
    return found["name"]


def renamed(fn: F) -> F:
    """Makes fn give the new name for a keyword that 2.0.0 removed.

    Nothing else: any other refusal stays Python's, word for word. For a
    function whose refusals were Python's before one of its arguments got
    a new name (#438), under its numbers-only wrapper
    (_checks.numbers_first), which this goes around.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except TypeError as error:
            # the keys first, by type alone: with a key of the caller's own
            # among them, Python's text may hold what its __str__ gave, so
            # nothing is read from it and the error stays Python's
            if not all(type(k) is str for k in kwargs):
                raise
            found = unexpected(error)
            if found is None or found[1] not in kwargs:
                raise
            if _removed.keyword(fn, found[1]) is None:
                raise
            better = explain(error, fn)
            if better is None:
                raise
            raise better from None

    return wrapper  # type: ignore[return-value]


def checked(fn: F) -> F:
    """Makes fn say which keywords it takes when it is given another.

    Only the refusal of a keyword is changed (see explain()): its type, the
    moment it comes and every other error stay Python's.

    It also refuses True or False for a number of fn, before fn runs
    (_checks.plain_arguments, #431). Which arguments are numbers is read here,
    once.
    """
    numbers = _checks.numeric_arguments(fn)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        _checks.plain_arguments(numbers, args, kwargs)
        args, kwargs = _checks.doubles(numbers, args, kwargs)
        try:
            return fn(*args, **kwargs)
        except TypeError as error:
            better = explain(error, fn)
            if better is None:
                _checks.name_caller(error, numbers)
                raise
            raise better from None
        except ValueError as error:
            # an error about an argument names this function, the one the
            # caller used, and not the one inside that found it (#431)
            _checks.name_caller(error, numbers)
            raise

    wrapper.msoaxon_numbers = numbers  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]
