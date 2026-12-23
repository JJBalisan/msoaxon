"""Checks of single arguments, each naming the one at fault (#281)."""

import collections
import dataclasses
import functools
import inspect
import math
import numbers
import os
import types
import typing
from collections.abc import Callable, Mapping, Sequence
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
        args = refuse_bools(found, args, kw)  # type: ignore[assignment]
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
# The containers that refuse_bool looks into: Python's own, and the classes
# that keep their way of being read (a named tuple, a plain subclass).
# Reading one runs no code of the caller's and uses nothing up.
_WALKED = frozenset(
    {
        list.__iter__,
        tuple.__iter__,
        set.__iter__,
        frozenset.__iter__,
        collections.deque.__iter__,
    }
)
# NumPy's arrays have no more dimensions than this, so nothing that is
# nested deeper is numbers; what contains itself gets here too
_DEEPEST = 64
# what held() hands back as it is: one number, or text
_ONE = (numbers.Number, np.generic, str, bytes)
# the names that a function with **kw hands on to a model or a builder
# (no_mode and multi._plain_numbers add theirs): see name_caller
FORWARDED: set[str] = set()


# fault()'s kind for a bool: a TypeError that is_bool() knows again
_BOOL = "bool"


def is_bool(error: BaseException) -> bool:
    """Whether an error is refuse_bool's, for True or False as a number.

    For code that turns a failed conversion into a message of its own: it
    lets this one pass.
    """
    return getattr(error, "msoaxon_bool", False)


def refuse_bool(
    name: str, value: Any, where: str = "", _path: tuple[Any, ...] = ()
) -> None:
    """Raises TypeError for True or False where a number is expected (#431).

    The one place that says what a bool is. It only looks: it never reads
    an iterator, never calls a method of the caller's object, and never
    iterates one number. So it is safe on any argument, and it is all that
    one number needs.

    Python takes True and False as 1 and 0, so Multi(node=True) was the soma
    and amp=True 1 pA, without a sign of it. A bool is Python's or NumPy's,
    alone or in an array: an array of bools of any shape, a bool among an
    array of objects (masked ones too), a bool field of a record array. It
    is also looked for inside Python's own containers at any depth: a list,
    a tuple, a set, a deque, a named tuple and a plain subclass of these.

    Anything else that holds numbers (an iterator, a memoryview, a sequence
    class of the caller's) is not read here. The function that takes it
    converts it once, with held() or listed(), and computes from what these
    return.

    Args:
        name: The argument's name.
        value: Its value.
        where: The function it is an argument of, if known: the message
            then ends with " (name of where())".

    Raises:
        TypeError: Naming the argument (is_bool says that it is this one).
        ValueError: For a container that contains itself.
    """
    kind = type(value)
    if kind in PLAIN:
        return
    if kind is bool or kind is np.bool_:
        raise fault(
            _BOOL,
            f"{name} must be a number, not a bool, got {value!r}",
            name,
            where,
        )
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "fiuc":
            _refuse_bool_array(name, value, where, _path)
        return
    if getattr(kind, "__iter__", None) in _WALKED:
        inner = _inside(name, value, where, _path)
        for item in value:
            if type(item) not in PLAIN:
                refuse_bool(name, item, where, inner)


def _inside(
    name: str, value: Any, where: str, path: tuple[Any, ...]
) -> tuple[Any, ...]:
    """Returns the path with value added, for what value contains.

    Raises:
        ValueError: If value is on the path already (it contains itself),
            or the path is longer than any array is deep.
    """
    if len(path) >= _DEEPEST or any(value is seen for seen in path):
        raise fault(
            ValueError,
            f"{name} must not contain itself, nor be nested more than "
            f"{_DEEPEST} deep",
            name,
            where,
        )
    return (*path, value)


def _refuse_bool_array(
    name: str, value: np.ndarray, where: str, path: tuple[Any, ...]
) -> None:
    """refuse_bool for an array that is not of plain numbers."""
    dtype = value.dtype
    if dtype.kind == "b":
        what = (
            "a number, not a bool" if value.ndim == 0 else "numbers, not bools"
        )
        raise fault(_BOOL, f"{name} must be {what}, got {value!r}", name, where)
    if dtype.kind == "O":
        inner = _inside(name, value, where, path)
        # a masked entry is read too: the mask hides it from a sum, not
        # from every conversion
        for item in np.ma.getdata(value).flat:
            if type(item) not in PLAIN:
                refuse_bool(name, item, where, inner)
    elif dtype.names:
        data = np.ma.getdata(value)
        for field in dtype.names:
            refuse_bool(name, data[field], where, path)
    elif dtype.subdtype is not None and dtype.subdtype[0].kind == "b":
        raise fault(
            _BOOL,
            f"{name} must be numbers, not bools, got {value!r}",
            name,
            where,
        )


def held(name: str, value: Any, where: str = "", _depth: int = 0) -> Any:
    """Returns what an argument holds, read once, for NumPy to convert (#431).

    For an argument that the function makes an array of (np.asarray,
    np.shape, np.ravel). The function computes from what this returns and
    never reads the argument again, so nothing is read twice and what was
    checked is what is used.

    An array and Python's own containers come back as they are, checked
    (refuse_bool). What gives its own array (a memoryview and other
    buffers, an object with __array__) is converted as NumPy does, and the
    array is checked and returned. A sequence class of the caller's is read
    once into a list, as NumPy reads it, and so are the sequences in it.
    Everything else comes back untouched and unread: one number, also one
    with only __float__, and an iterator, which NumPy takes as one object.

    Raises:
        TypeError: For True or False among the values (refuse_bool).
        ValueError: For a sequence that contains itself.
    """
    kind = type(value)
    if kind in PLAIN:
        return value
    refuse_bool(name, value, where)
    if (
        isinstance(value, np.ndarray)
        or getattr(kind, "__iter__", None) in _WALKED
        or isinstance(value, _ONE)
    ):
        return value
    if (
        hasattr(kind, "__array__")
        or hasattr(kind, "__array_interface__")
        or hasattr(kind, "__array_struct__")
        or _is_buffer(value)
    ):
        array = np.asarray(value)
        refuse_bool(name, array, where)
        return array
    if (
        not hasattr(kind, "__getitem__")
        or not hasattr(kind, "__len__")
        or isinstance(value, Mapping)
    ):
        return value
    try:
        len(value)
    except Exception:  # noqa: BLE001  (no sequence to NumPy either)
        return value
    if _depth >= _DEEPEST:
        raise fault(
            ValueError,
            f"{name} must not contain itself, nor be nested more than "
            f"{_DEEPEST} deep",
            name,
            where,
        )
    # NumPy reads a subclass of list or tuple from its own storage
    items = (
        list.__iter__(value)
        if isinstance(value, list)
        else tuple.__iter__(value)
        if isinstance(value, tuple)
        else value
    )
    return [held(name, item, where, _depth + 1) for item in items]


def _is_buffer(value: Any) -> bool:
    """Whether value gives its memory as an array (a memoryview does)."""
    try:
        memoryview(value)
    except TypeError:
        return False
    return True


def paired(name: str, value: Any, where: str = "") -> Any:
    """Returns an argument that is a pair or a tuple of numbers, read once.

    For an argument that can only be a tuple (tau: tuple[float, float]).
    An array and Python's own containers come back as they are, checked.
    Anything else that can be read item by item (an iterator, a
    memoryview, a sequence class of the caller's) is read once into a
    tuple, as the function's own tuple(tau) or "rise, decay = tau" read
    it: the items are the same objects as they were. From here on the
    function has a tuple, however often it reads it. What cannot be read
    so is left to held().

    Raises:
        TypeError: For True or False among the items (refuse_bool).
        ValueError: For a container that contains itself.
    """
    kind = type(value)
    if (
        kind is tuple
        or isinstance(value, np.ndarray)
        or getattr(kind, "__iter__", None) in _WALKED
        or isinstance(value, (*_ONE, Mapping))
    ):
        refuse_bool(name, value, where)
        return value
    try:
        items = tuple(value)
    except TypeError:  # one number, or what gives an array and no items
        return held(name, value, where)
    refuse_bool(name, items, where)
    return items


def listed(name: str, value: Any, where: str = "") -> Any:
    """Returns the items of an argument, read once, as a tuple (#431).

    For an argument that the function reads item by item (tuple(tau),
    rise, decay = tau, a loop). The function computes from what this
    returns, so an iterator is read once, here, and what was checked is
    what is used. A tuple, a list and an array come back as they are.

    Raises:
        TypeError: For True or False among the items (refuse_bool), and
            for what cannot be read item by item, as tuple() raises it.
        ValueError: For a container that contains itself.
    """
    kind = type(value)
    if (
        kind is not tuple
        and kind is not list
        and not isinstance(value, np.ndarray)
    ):
        value = tuple(value)
    refuse_bool(name, value, where)
    return value


def _of(name: str, where: str) -> str:
    """Returns " (node of Multi())": whose argument a message is about."""
    return f" ({name} of {where}())" if where else ""


def fault(
    kind: type[Exception] | str, text: str, name: str, where: str = ""
) -> Exception:
    """Returns an error about one argument that can be given its caller's name.

    The text is followed by " (name of where())". A check deep inside knows
    the function it is in (two_cpt), not the one the caller used
    (msoaxon.run): name_caller, in every public function's wrapper, puts
    that one in as the error passes.

    Args:
        kind: The error's type, or _BOOL: a TypeError for a bool.
        text: What is wrong, without the function.
        name: The argument.
        where: The function the check is in, if it knows one.
    """
    if kind == _BOOL:
        error: Exception = TypeError(text + _of(name, where))
        error.msoaxon_bool = True  # type: ignore[attr-defined]
    else:
        error = kind(text + _of(name, where))  # type: ignore[operator]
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
    where a bool is a value. Also a named tuple whose every field is one of
    these (constants.TwoGateH, and the HTau in it): a setting made of
    numbers. Not Any, a bare tuple or list, or a missing annotation: nothing
    says that these are numbers, and the function's own checks are all they
    get.
    """
    if hint is float or hint is int or hint is np.ndarray:
        return True
    if isinstance(hint, type) and issubclass(hint, tuple):
        fields = _hints(hint) if hasattr(hint, "_fields") else {}
        return bool(fields) and all(map(_is_number, fields.values()))
    args = typing.get_args(hint)
    if typing.get_origin(hint) in (types.UnionType, typing.Union):
        return bool not in args and any(_is_number(arg) for arg in args)
    return bool(args) and _is_number(args[0])


def _is_tuple(hint: Any) -> bool:
    """Whether an annotation of numbers allows a tuple and nothing else.

    tuple[float, float] and tuple[float, ...] | None do; float | None,
    np.ndarray and Sequence[float] | np.ndarray do not: there one number or
    an array may be given, which is not read item by item.
    """
    if typing.get_origin(hint) in (types.UnionType, typing.Union):
        members = [a for a in typing.get_args(hint) if a is not type(None)]
        return bool(members) and all(map(_is_tuple, members))
    return typing.get_origin(hint) is tuple and _is_number(hint)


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
        pairs: The names of the numbers that can only be a tuple (paired).
    """

    where: str
    names: tuple[str, ...]
    numeric: frozenset[str]
    takes: frozenset[str] = frozenset()
    open: bool = False
    pairs: frozenset[str] = frozenset()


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
        frozenset(
            p.name
            for p in parameters
            if p.name[0] != "_" and _is_tuple(hints.get(p.name, p.annotation))
        ),
    )


def refuse_bools(
    numbers: Numbers, args: Sequence[Any], kw: dict[str, Any]
) -> Sequence[Any]:
    """Raises TypeError for True or False given as a number of a call (#431).

    Each number is read once, here (held), and the function is to compute
    from what was read: the positional arguments are returned, and kw is
    changed in place. They differ from what was given only for a sequence
    class of the caller's, which is a list from here on, and for what gives
    its own array (a memoryview), which is that array. So what was checked
    is what is used, and nothing is read twice.

    A value of a PLAIN type costs one look at its type, so a usual call
    pays next to nothing.

    Args:
        numbers: The function's numbers (numeric_arguments).
        args: The call's positional arguments.
        kw: Its keywords.

    Returns:
        The positional arguments to call the function with.

    Raises:
        TypeError: Naming the argument and the function (refuse_bool).
    """
    where, names, numeric = numbers[:3]
    pairs = numbers.pairs
    read: list[Any] | None = None
    for at, value in enumerate(args):
        if type(value) in PLAIN:
            continue
        if at < len(names) and names[at] in numeric:
            name = names[at]
            new = (paired if name in pairs else held)(name, value, where)
            if new is not value:
                if read is None:
                    read = list(args)
                read[at] = new
    for name, value in kw.items():
        if type(value) not in PLAIN and name in numeric:
            new = (paired if name in pairs else held)(name, value, where)
            if new is not value:
                kw[name] = new
    return args if read is None else read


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
        args = refuse_bools(found, args, kw)  # type: ignore[assignment]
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
    refuse_bools reads a function's arguments (#431). A sequence class of
    the caller's is read for this (held), as each use of the object will
    read it again; an iterator is not, and what uses the field checks what
    it reads then.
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
                held(name, value, cls.__name__)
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


def check_seed(name: str, value: Any, where: str = "") -> None:
    """Raises ValueError naming the argument for a seed below 0.

    NumPy's own message ("expected non-negative integer") does not say which
    argument. Anything it takes but a negative integer (None, a Generator,
    a SeedSequence, a sequence of integers) is left to it.

    Raises:
        TypeError: For True or False (refuse_bool).
    """
    refuse_bool(name, value, where)
    held = scalar(value)
    if isinstance(held, int | np.integer) and held < 0:
        raise fault(
            ValueError, f"{name} must be >= 0, got {value!r}", name, where
        )


def finite(_where: str = "", /, **values: Any) -> None:
    """Raises ValueError unless every value is one finite number (#431).

    A first argument without a name is the function they are arguments
    of, where no wrapper says it.

    For a number that a function computes with and returns from: nan or inf
    would come out as a result. Unlike check_finite, None is no number
    here, and the error can be given the function that the caller used
    (fault). A float costs one look.

    Raises:
        ValueError: For nan and both infinities.
        TypeError: For True or False (refuse_bool), and for what is no
            number.
    """
    for name, value in values.items():
        kind = type(value)
        if kind is float:
            if math.isfinite(value):
                continue
        elif kind is int:
            continue
        else:
            refuse_bool(name, value, _where)
            try:
                if math.isfinite(scalar(value)):
                    continue
            except OverflowError:  # an int past any float: a number
                continue
            except TypeError:
                raise fault(
                    TypeError,
                    f"{name} must be a number, got {value!r}",
                    name,
                    _where,
                ) from None
        raise fault(
            ValueError, f"{name} must be finite, got {value!r}", name, _where
        )


def all_finite(name: str, values: Any) -> None:
    """finite() for the numbers of a pair that was read already (listed)."""
    for value in values:
        finite(**{name: value})


def check_finite(**values: float | None) -> None:
    """Raises ValueError unless every value is finite (None is skipped).

    The message names the argument, which the solver's own errors don't.
    """
    for name, value in values.items():
        if value is None or (type(value) is float and math.isfinite(value)):
            continue
        check_number(**{name: value})
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")


def check_all_finite(name: str, values: Any) -> Any:
    """Raises ValueError unless every one of a sequence is finite.

    Returns:
        The values as read once (held): compute from these.

    Raises:
        TypeError: For True or False among them (refuse_bool).
    """
    values = held(name, values)
    for value in np.ravel(values):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {float(value)!r}")
    return values


def check_tau(name: str, tau: Any) -> Any:
    """Raises ValueError unless tau is (rise, decay) with 0 < rise < decay.

    Returns:
        The two as read once (listed): compute from these.
    """
    tau = listed(name, tau)
    check_all_finite(name, tau)
    rise, decay = tau
    if not 0 < rise < decay:
        raise ValueError(f"{name} must be 0 < rise < decay, got {tuple(tau)}")
    return tau


def check_finite_or_inf(**values: float) -> None:
    """Raises ValueError for nan and -inf, where +inf has a meaning.

    Also for None and anything else that is not a number.
    """
    check_number(**values)
    for name, value in values.items():
        if not value > -math.inf:
            raise ValueError(f"{name} must be finite or inf, got {value!r}")


def whole(name: str, value: Any, where: str = "") -> int:
    """Returns a whole number as a Python int: 3 for 3.0 or np.array(3).

    Compartments index arrays, enter cache keys and go to Rust, which
    each take other types than the rest.

    Args:
        name: The argument's name.
        value: Its value.
        where: The function it is an argument of, for a bool's message.

    Raises:
        ValueError: If value is not one whole number.
        TypeError: For True or False (refuse_bool).
    """
    if type(value) is int:
        return value
    refuse_bool(name, value, where)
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


def count(name: str, value: Any, least: int = 1, where: str = "") -> int:
    """Returns a whole number of at least `least` as a Python int.

    Raises:
        ValueError: If value is not one.
    """
    number = whole(name, value, where)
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


def check_increasing(name: str, values: Any) -> Any:
    """Raises ValueError for an empty, 2-D or anywhere falling sequence.

    Interpolation over a falling one gives wrong numbers, not an error.
    A nan passes, as it compares false: see check_finite_increasing.
    Repeated values pass: the solver repeats a time where it restarts.

    Returns:
        The values as read once (held): compute from these.

    Raises:
        TypeError: For True or False among them (refuse_bool).
    """
    values = held(name, values)
    array = np.asarray(values, float)
    if array.ndim != 1 or len(array) == 0:
        raise ValueError(
            f"{name} must be one-dimensional and not empty, got shape "
            f"{array.shape}"
        )
    if (np.diff(array) < 0).any():
        raise ValueError(f"{name} must be in increasing order")
    return values


def check_finite_increasing(name: str, values: Any) -> Any:
    """check_increasing, and ValueError for a value that is not finite.

    Returns:
        The values as read once (held): compute from these.
    """
    values = held(name, values)
    array = np.asarray(values, float)
    check_all_finite(name, array[~np.isfinite(array)])
    check_increasing(name, array)
    return values


def check_curve(x_name: str, x: Any, y_name: str, y: Any) -> tuple[Any, Any]:
    """Raises ValueError unless y has one value at each of increasing x.

    Returns:
        x and y as read once (held): compute from these.

    Raises:
        TypeError: For True or False among either (refuse_bool).
    """
    x = check_finite_increasing(x_name, x)
    y = held(y_name, y)
    if np.shape(y) != np.shape(x):
        raise ValueError(
            f"{y_name} must be one value for each of {x_name}, got shapes "
            f"{np.shape(y)} and {np.shape(x)}"
        )
    return x, y


def check_run(t: Any, x: Any, n: int = 1) -> tuple[Any, Any]:
    """Raises ValueError unless x is a run's state at the times t.

    Args:
        t: The times.
        x: The state, a row for each time.
        n: The number of columns that are read.

    Returns:
        t and x as read once (held): compute from these.

    Raises:
        ValueError: As said above.
        TypeError: For bools as t or x, an array of them too (refuse_bool).
    """
    t = check_finite_increasing("t", t)
    x = held("x", x)  # an array of bools is no voltage: True would be 1 mV
    shape = np.shape(x)
    if len(shape) != 2 or shape[0] != len(t) or shape[1] < n:
        raise ValueError(
            f"x must be a run's state, {len(t)} times by at least {n} "
            f"columns, got shape {shape}"
        )
    return t, x
