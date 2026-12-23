"""Checks of single arguments, each naming the one at fault (#281)."""

import dataclasses
import functools
import inspect
import math
import numbers
import os
import types
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np


def scalar(value: Any) -> Any:
    """Returns what a 0-d array holds, and anything else as it is.

    Raises:
        ValueError: For a masked one: item() gives the number it hides.
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        if np.ma.is_masked(value):
            raise ValueError("a masked value is not a number")
        return value.item()
    return value


def internal(module: str) -> bool:
    """Returns whether a module name is msoaxon's own."""
    return module == "msoaxon" or module.startswith("msoaxon.")


MODE_ENV = "MSOAXON_MODE"


def check_environment() -> None:
    """Refuses an MSOAXON_MODE that asks for a mode 2.0.0 removed (#321).

    1.x's scripts and shells may still set it, and ignoring it would give
    another result than they ask for. "native" is what every run is.

    Raises:
        ValueError: For any value but "native" and an empty one.
    """
    mode = os.environ.get(MODE_ENV)
    if mode and mode != "native":
        raise ValueError(
            f"{MODE_ENV}={mode}: native is the only mode since msoaxon 2.0.0. "
            f"Unset {MODE_ENV} (msoaxon 1.x has the other modes)"
        )


def refuse_mode(given: Any) -> None:
    """Refuses 1.x's mode= among given keywords, saying what became of it.

    What is no mapping passes: it is the caller's to check.

    Raises:
        TypeError: If "mode" is one of them, whatever its value (#321).
    """
    if isinstance(given, Mapping) and "mode" in given:
        raise TypeError(
            f"mode={given['mode']!r}: native is the only mode since msoaxon "
            "2.0.0. Leave mode out (msoaxon 1.x has the other modes)"
        )


def no_mode(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Refuses 1.x's mode= in fn's keywords (refuse_mode).

    fn's own signature has no mode, so it is one of its keywords only here.
    Also True or False for a number of fn's (refuse_bools): the models have
    this one wrapper, and their warnings count its frame.
    """
    found = numeric_arguments(fn)
    # what a caller's **kw can hand on: not the model's leading arguments
    FORWARDED.update(
        name
        for name, p in inspect.signature(fn).parameters.items()
        if p.default is not p.empty
    )

    @functools.wraps(fn)
    def checked(*args: Any, **kw: Any) -> Any:
        refuse_mode(kw)
        refuse_bools(found, args, kw)
        try:
            return fn(*args, **kw)
        except (TypeError, ValueError) as error:
            name_caller(error, found)
            raise

    checked.msoaxon_numbers = found  # type: ignore[attr-defined]
    return checked


# What most arguments of most calls are: a value of one of these types is no
# bool and holds none, so the checks below pass it without a look
PLAIN = frozenset({float, int, str, type(None)})
# for refuse_bools, where a call has no keywords to look at
NO_KEYWORDS: dict[str, Any] = {}
# what holds no bool to look for: one number, text, a mapping (whose values
# the function that reads them checks by their names), and an iterator,
# which reading would use up
_NO_NUMBERS = (
    numbers.Number,
    np.generic,
    str,
    bytes,
    bytearray,
    memoryview,
    Mapping,
    range,
    Iterator,
)
# the names that a function with **kw hands on to a model or a builder
# (no_mode and multi._plain_numbers add theirs): see name_caller
FORWARDED: set[str] = set()


def refuse_bool(name: str, value: Any, where: str = "") -> None:
    """Raises TypeError for True or False where a number is expected (#431).

    The one place that says what a bool is: every check of a number here,
    every wrapper (refuse_bools) and every input class (refuse_bool_fields)
    asks it, before anything converts or computes with the value.

    Python takes True and False as 1 and 0, so Multi(node=True) was the soma
    and amp=True 1 pA, without a sign of it. A bool is Python's or NumPy's,
    alone or in an array of bools (of any shape, 0-d too). It is also looked
    for inside whatever can hold numbers, at any depth and whatever the
    container's type: a list, a tuple, a named tuple, a subclass of either, a
    deque, a UserList, a set, an array of objects, and anything else that
    can be iterated or made an array of. Not in text, bytes, a range or a
    mapping, and not in an iterator: reading one would use it up, so a
    function that takes one has to read it first and check what it read.

    Args:
        name: The argument's name.
        value: Its value.
        where: The function it is an argument of, if known: the message
            then ends with " (name of where())".

    Raises:
        TypeError: Naming the argument.
    """
    kind = type(value)
    if kind in PLAIN:
        return
    if kind is bool or kind is np.bool_:
        raise fault(
            TypeError,
            f"{name} must be a number, not a bool, got {value!r}",
            name,
            where,
        )
    if isinstance(value, np.ndarray):
        if value.dtype == np.bool_:
            what = (
                "a number, not a bool"
                if value.ndim == 0
                else "numbers, not bools"
            )
            raise fault(
                TypeError, f"{name} must be {what}, got {value!r}", name, where
            )
        if value.dtype == object:
            for item in value.flat:
                if type(item) not in PLAIN:
                    refuse_bool(name, item, where)
        return
    if isinstance(value, _NO_NUMBERS):
        return
    if isinstance(value, Iterable):
        for item in value:
            if type(item) not in PLAIN:
                refuse_bool(name, item, where)
    elif hasattr(value, "__array__"):
        refuse_bool(name, np.asarray(value), where)


def _of(name: str, where: str) -> str:
    """Returns " (node of Multi())": whose argument a message is about."""
    return f" ({name} of {where}())" if where else ""


def fault(
    kind: type[Exception], text: str, name: str, where: str = ""
) -> Exception:
    """Returns an error about one argument that can be given its caller's name.

    The text is followed by " (name of where())". A check deep inside knows
    the function it is in (two_cpt), not the one the caller used
    (msoaxon.run): name_caller, in every public function's wrapper, puts
    that one in as the error passes.

    Args:
        kind: The error's type.
        text: What is wrong, without the function.
        name: The argument.
        where: The function the check is in, if it knows one.
    """
    error = kind(text + _of(name, where))
    error.msoaxon_fault = (text, name)  # type: ignore[attr-defined]
    return error


def settle(error: Exception) -> None:
    """Keeps an error's function as it is, whatever it passes on its way.

    For a field of an input class: t_end of SynParams is not the t_end of
    the msoaxon.run that was given the SynParams (name_caller).
    """
    if hasattr(error, "msoaxon_fault"):
        del error.msoaxon_fault


def _is_number(hint: Any) -> bool:
    """Whether an annotation says a number, or a sequence or array of numbers.

    The forms read: float, int, np.ndarray, a tuple or sequence of them at
    any depth (tuple[float, float], Sequence[float],
    tuple[tuple[float, float], ...]) and a union with one of these
    (float | None, np.ndarray | float | None). Not a union that names bool,
    where a bool is a value. Not Any, a bare tuple or list, or a missing
    annotation: nothing says that these are numbers, and the function's own
    checks are all they get.
    """
    if hint is float or hint is int or hint is np.ndarray:
        return True
    args = typing.get_args(hint)
    if typing.get_origin(hint) in (types.UnionType, typing.Union):
        return bool not in args and any(_is_number(arg) for arg in args)
    return bool(args) and _is_number(args[0])


def _hints(obj: Any) -> dict[str, Any]:
    """Returns obj's annotations as types, also where they are written as text.

    Empty if one of them cannot be resolved: the annotations as written are
    then read, and one that is text is no number (_is_number).
    """
    try:
        return typing.get_type_hints(obj)
    except Exception:  # noqa: BLE001  (any name in an annotation may fail)
        return {}


class Numbers(NamedTuple):
    """The arguments of a function that are numbers (numeric_arguments).

    Attributes:
        where: The function's name, for the message.
        names: Its positional arguments' names, in their order.
        numeric: The names of those that are numbers, keyword-only ones too.
        takes: The names of all its arguments.
        open: Whether it takes further keywords (**kw).
    """

    where: str
    names: tuple[str, ...]
    numeric: frozenset[str]
    takes: frozenset[str] = frozenset()
    open: bool = False


def numeric_arguments(
    fn: Callable[..., Any], where: str | None = None
) -> Numbers:
    """Returns the arguments of fn that are numbers, by its annotations.

    Read once, when a function is defined (refuse_bools). _is_number says
    which annotations count; text annotations are resolved first.

    Args:
        fn: The function.
        where: What to call it in a message; its own name if None.
    """
    hints = _hints(fn)
    parameters = inspect.signature(fn).parameters.values()
    return Numbers(
        where or fn.__name__,
        tuple(
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ),
        frozenset(
            p.name
            for p in parameters
            if p.name[0] != "_" and _is_number(hints.get(p.name, p.annotation))
        ),
        frozenset(p.name for p in parameters),
        any(p.kind is p.VAR_KEYWORD for p in parameters),
    )


def refuse_bools(
    numbers: Numbers, args: Sequence[Any], kw: Mapping[str, Any]
) -> None:
    """Raises TypeError for True or False given as a number of a call (#431).

    A value of a PLAIN type costs one look at its type, so a usual call
    pays next to nothing.

    Args:
        numbers: The function's numbers (numeric_arguments).
        args: The call's positional arguments.
        kw: Its keywords.

    Raises:
        TypeError: Naming the argument and the function (refuse_bool).
    """
    where, names, numeric = numbers[:3]
    for at, value in enumerate(args):
        if type(value) in PLAIN:
            continue
        if at < len(names) and names[at] in numeric:
            refuse_bool(names[at], value, where)
    for name, value in kw.items():
        if type(value) not in PLAIN and name in numeric:
            refuse_bool(name, value, where)


def name_caller(error: Exception, numbers: Numbers) -> None:
    """Puts the function the caller used into an error about an argument.

    For an error made by fault(), as it passes a public function: its end
    becomes " (name of numbers.where())", if the name is an argument of that
    function, or one that its **kw hands on (FORWARDED). Any other error,
    and one about a name that the function does not take, stays as it is.
    """
    found = getattr(error, "msoaxon_fault", None)
    if found is None:
        return
    text, name = found
    if name in numbers.takes or (numbers.open and name in FORWARDED):
        error.args = (text + _of(name, numbers.where),)


def numbers_first(
    fn: Callable[..., Any], where: str | None = None
) -> Callable[..., Any]:
    """Makes fn refuse True or False for its numbers before it runs (#431).

    For a public function that has no other wrapper: its body may compute
    with an argument before any check sees it (amp / 1e5 is a float). An
    error about an argument is given this function's name (name_caller).
    """
    # a method by its class: "PairSource.__call__"
    found = numeric_arguments(fn, where or fn.__qualname__)

    @functools.wraps(fn)
    def checked(*args: Any, **kw: Any) -> Any:
        refuse_bools(found, args, kw)
        try:
            return fn(*args, **kw)
        except (TypeError, ValueError) as error:
            name_caller(error, found)
            raise

    checked.msoaxon_numbers = found  # type: ignore[attr-defined]
    return checked


# the fields of a dataclass that are numbers, read once for each class
_NUMERIC_FIELDS: dict[type, tuple[str, ...]] = {}


def refuse_bool_fields(obj: Any) -> None:
    """Raises TypeError for True or False in a number field of a dataclass.

    For a __post_init__: the fields annotated as numbers (_is_number), as
    refuse_bools reads a function's arguments (#431).
    """
    cls = type(obj)
    names = _NUMERIC_FIELDS.get(cls)
    if names is None:
        hints = _hints(cls)
        names = tuple(
            f.name
            for f in dataclasses.fields(cls)
            if _is_number(hints.get(f.name, f.type))
        )
        _NUMERIC_FIELDS[cls] = names
    for name in names:
        value = getattr(obj, name)
        if type(value) not in PLAIN:
            try:
                refuse_bool(name, value, cls.__name__)
            except TypeError as error:
                settle(error)
                raise


def check_number(**values: Any) -> None:
    """Raises ValueError for a value that is not a number, such as "4000".

    Comparing one raises a TypeError that does not name the argument. A 0-d
    array is what it holds. Any other array passes: its elements are the
    caller's to check.

    Raises:
        TypeError: For True or False (refuse_bool).
    """
    for name, value in values.items():
        refuse_bool(name, value)
        try:
            held = scalar(value)
            if isinstance(held, str | bytes):
                raise TypeError
            if not isinstance(held, np.ndarray):
                float(held)
        except OverflowError:  # an int past any float: a number
            pass
        except TypeError:
            raise ValueError(
                f"{name} must be a number, got {value!r}"
            ) from None


def check_flags(**values: Any) -> None:
    """Raises ValueError unless every value is a bool (NumPy's too).

    Python's truth test takes the text "False", NaN and None as it finds
    them, and a flag read so swaps a channel without a sign of it. A 0-d
    array holding one is that bool.
    """
    for name, value in values.items():
        held = scalar(value)
        if not isinstance(held, bool | np.bool_):
            raise ValueError(f"{name} must be True or False, got {value!r}")


def check_resolved(
    what: str,
    amp: float,
    response: float,
    floor: float,
    drift: float = 0.0,
    drift_factor: float = 10.0,
) -> None:
    """Raises ValueError unless a test current gave a response above floor.

    A response of a few ulp of the membrane voltage (about 1e-14 mV near
    -68 mV) is rounding, and dividing it by an equally small current gives
    a finite resistance of no meaning (#B12). Where a drift of the membrane
    adds to the fitted response, the response to the sine must also exceed
    drift_factor times that drift, which a run without the sine measures.
    The message gives the amp that the response seen would take to reach
    that, with a fifth over for what is not linear, or, where there is no
    response to scale from, the amp that does so at 0.1 MOhm: less than the
    input resistance of any cell here, more than an impedance at some 10 kHz.
    Twice that, as a half-wave sine has half its peak at its frequency.

    Args:
        what: The measurement, for the message.
        amp: The test current [pA].
        response: The size of the response to the current [mV].
        floor: The smallest response worth dividing by [mV].
        drift: The size of the fitted response without the current [mV].
        drift_factor: How many times the drift the response must be.

    Raises:
        ValueError: If response is below its need, or nan.
    """
    need = max(floor, drift_factor * drift)
    if response >= need:
        return
    seen = (
        float(f"{1.2 * abs(amp) * need / response:.2g}")
        if response > need * 1e-3
        else None
    )
    least = (
        f"about {seen:.3g} pA" if seen is not None else f"{need * 2e4:.3g} pA"
    )
    why = (
        f"below the {floor:g} mV the solver resolves"
        if need == floor
        else f"below {drift_factor:g} times the {drift:.3g} mV that the "
        "membrane's drift gives without it"
    )
    raise ValueError(
        f"{what}: a current of {abs(amp):.3g} pA gave a response of "
        f"{float(response):.3g} mV, {why}. Use an amp of at least {least}"
        + (
            ""
            if seen is not None
            else " (for 0.1 MOhm; a larger impedance needs less, a smaller "
            "one more)"
        )
    )


def check_seed(name: str, value: Any) -> None:
    """Raises ValueError naming the argument for a seed below 0.

    NumPy's own message ("expected non-negative integer") does not say which
    argument. Anything it takes but a negative integer (None, a Generator,
    a SeedSequence, a sequence of integers) is left to it.

    Raises:
        TypeError: For True or False (refuse_bool).
    """
    refuse_bool(name, value)
    held = scalar(value)
    if isinstance(held, int | np.integer) and held < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


def check_finite(**values: float | None) -> None:
    """Raises ValueError unless every value is finite (None is skipped).

    The message names the argument, which the solver's own errors don't.
    """
    for name, value in values.items():
        if value is None:
            continue
        check_number(**{name: value})
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")


def check_all_finite(name: str, values: Any) -> None:
    """Raises ValueError unless every one of a sequence is finite.

    Raises:
        TypeError: For True or False among them (refuse_bool).
    """
    refuse_bool(name, values)
    for value in np.ravel(values):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {float(value)!r}")


def check_tau(name: str, tau: Any) -> None:
    """Raises ValueError unless tau is (rise, decay) with 0 < rise < decay."""
    check_all_finite(name, tau)
    rise, decay = tau
    if not 0 < rise < decay:
        raise ValueError(f"{name} must be 0 < rise < decay, got {tuple(tau)}")


def check_finite_or_inf(**values: float) -> None:
    """Raises ValueError for nan and -inf, where +inf has a meaning.

    Also for None and anything else that is not a number.
    """
    check_number(**values)
    for name, value in values.items():
        if not value > -math.inf:
            raise ValueError(f"{name} must be finite or inf, got {value!r}")


def whole(name: str, value: Any) -> int:
    """Returns a whole number as a Python int: 3 for 3.0 or np.array(3).

    Compartments index arrays, enter cache keys and go to Rust, which
    each take other types than the rest.

    Raises:
        ValueError: If value is not one whole number.
        TypeError: For True or False (refuse_bool).
    """
    if type(value) is int:
        return value
    refuse_bool(name, value)
    number = (
        value.item()
        if np.shape(value) == () and hasattr(value, "item")
        else value
    )
    if (
        np.ma.is_masked(value)
        or not isinstance(number, numbers.Real)
        or number % 1 != 0
    ):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return int(number)


def count(name: str, value: Any, least: int = 1) -> int:
    """Returns a whole number of at least `least` as a Python int.

    Raises:
        ValueError: If value is not one.
    """
    number = whole(name, value)
    if number < least:
        raise ValueError(f"{name} must be >= {least}, got {value!r}")
    return number


def check_not_negative(**values: float | None) -> None:
    """Raises ValueError for a value below 0 or nan (None is skipped).

    Raises:
        TypeError: For True or False (refuse_bool).
    """
    for name, value in values.items():
        refuse_bool(name, value)
        if value is not None and not value >= 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")


def whole_array(values: Any) -> np.ndarray:
    """Returns values as float64, aligned and contiguous for Rust.

    One field of a packed record array is neither, and np.asarray keeps it
    so. An ordinary C-ordered array comes back as it is.
    """
    return np.require(values, np.float64, ["A", "C"])


def check_increasing(name: str, values: Any) -> None:
    """Raises ValueError for an empty, 2-D or anywhere falling sequence.

    Interpolation over a falling one gives wrong numbers, not an error.
    A nan passes, as it compares false: see check_finite_increasing.
    Repeated values pass: the solver repeats a time where it restarts.

    Raises:
        TypeError: For True or False among them (refuse_bool).
    """
    refuse_bool(name, values)
    values = np.asarray(values, float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError(
            f"{name} must be one-dimensional and not empty, got shape "
            f"{values.shape}"
        )
    if (np.diff(values) < 0).any():
        raise ValueError(f"{name} must be in increasing order")


def check_finite_increasing(name: str, values: Any) -> None:
    """check_increasing, and ValueError for a value that is not finite."""
    refuse_bool(name, values)
    array = np.asarray(values, float)
    check_all_finite(name, array[~np.isfinite(array)])
    check_increasing(name, array)


def check_curve(x_name: str, x: Any, y_name: str, y: Any) -> None:
    """Raises ValueError unless y has one value at each of increasing x.

    Raises:
        TypeError: For True or False among either (refuse_bool).
    """
    check_finite_increasing(x_name, x)
    refuse_bool(y_name, y)
    if np.shape(y) != np.shape(x):
        raise ValueError(
            f"{y_name} must be one value for each of {x_name}, got shapes "
            f"{np.shape(y)} and {np.shape(x)}"
        )


def check_run(t: Any, x: Any, n: int = 1) -> None:
    """Raises ValueError unless x is a run's state at the times t.

    Args:
        t: The times.
        x: The state, a row for each time.
        n: The number of columns that are read.

    Raises:
        ValueError: As said above.
        TypeError: For bools as t or x, an array of them too (refuse_bool).
    """
    check_finite_increasing("t", t)
    refuse_bool("x", x)  # an array of bools is no voltage: True would be 1 mV
    shape = np.shape(x)
    if len(shape) != 2 or shape[0] != len(t) or shape[1] < n:
        raise ValueError(
            f"x must be a run's state, {len(t)} times by at least {n} "
            f"columns, got shape {shape}"
        )
