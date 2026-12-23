"""Checks of single arguments, each naming the one at fault (#281)."""

import cmath
import collections
import dataclasses
import functools
import inspect
import math
import numbers
import os
import sys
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

    Anything else that holds numbers (an iterator, a memoryview, a
    UserList, a sequence class of the caller's) is not read here, and the
    function gets it as it was given. Where a function converts such a
    holder itself, it checks what it converted, if a bool can still be
    seen there. So the refusal is certain for numbers, lists, tuples and
    arrays; other containers are converted as before and checked only
    where that needs no second reading.

    Args:
        name: The argument's name.
        value: Its value.
        where: The function it is an argument of, if known: the message
            then ends with " (name of where())".

    A complex number whose imaginary part is inf or nan is refused here
    too (a ValueError): a conversion drops that part, and every check of a
    number begins with this look, so none can leave it out.

    Raises:
        TypeError: Naming the argument (is_bool says that it is this one).
        ValueError: For a container that contains itself, and for an
            imaginary part that is not finite.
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
        if value.dtype.kind == "c":
            data = np.ma.getdata(value)
            bad = ~np.isfinite(data.imag)
            if bad.any():
                raise _imaginary(name, data[bad].flat[0], where)
        elif value.dtype.kind not in "fiu":
            _refuse_bool_array(name, value, where, _path)
        return
    if getattr(kind, "__iter__", None) in _WALKED:
        inner = _inside(name, value, where, _path)
        for item in value:
            if type(item) not in PLAIN:
                refuse_bool(name, item, where, inner)
    elif isinstance(value, np.void) and value.dtype.names:
        # one row of a record array: an np.void, or the np.record of a
        # recarray; an object field may hold the row itself
        inner = _inside(name, value, where, _path)
        for field in value.dtype.names:
            refuse_bool(name, value[field], where, inner)
    elif isinstance(value, complex | np.complexfloating) and not math.isfinite(
        value.imag
    ):
        raise _imaginary(name, value, where)


def _imaginary(name: str, value: Any, where: str) -> Exception:
    """Returns the error for a complex number with an inf or nan imaginary part.

    A conversion to a float drops the imaginary part, so the checks of the
    real number after it see nothing of an inf or a nan there. refuse_bool
    looks at it, because every check of a number begins there: no place
    that checks a number can leave it out. A complex number that is finite
    is taken as it was.
    """
    return fault(
        ValueError, f"{name} must be finite, got {value!r}", name, where
    )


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
    error.msoaxon_settled = True  # type: ignore[attr-defined]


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
    numbers: Numbers, args: Sequence[Any], kw: dict[str, Any]
) -> None:
    """Raises TypeError for True or False given as a number of a call (#431).

    It only looks (refuse_bool): nothing is converted and nothing is read
    that can be read once, so the function gets its arguments as they were
    given. A value of a PLAIN type costs one look at its type, so a usual
    call pays next to nothing.

    Args:
        numbers: The function's numbers (numeric_arguments).
        args: The call's positional arguments.
        kw: Its keywords.

    Raises:
        TypeError: Naming the argument and the function (refuse_bool).
    """
    where, names, numeric = numbers[:3]
    for at, value in enumerate(args):
        if (
            type(value) not in PLAIN
            and at < len(names)
            and names[at] in numeric
        ):
            refuse_bool(names[at], value, where)
    for name, value in kw.items():
        if type(value) not in PLAIN and name in numeric:
            refuse_bool(name, value, where)


def refuse_imaginary(name: str, value: Any, where: str = "") -> None:
    """Raises ValueError for a complex number with an inf or nan imaginary part.

    For the few places that take a bool on purpose or have refused it
    already: refuse_bool's look, with a bool let through. Many arguments
    take an infinite real number (stop, max_step), so only the imaginary
    part is looked at.
    """
    try:
        refuse_bool(name, value, where)
    except TypeError as error:
        if not is_bool(error):
            raise


# What a model or a builder says to the letter, because stored tests hold
# the whole text: these few stay without the caller's name there. Any
# function above (msoaxon.run, the searches) still names them.
_PINNED = {
    "mso_axon": ("t_end must be finite, got inf", "node must be 1.."),
    "two_cpt": (
        "t_end must be finite, got inf",
        "node must be 2..",
        "input_node must be 1..",
    ),
    "get_params": ("node must be 2..", "input_node must be 1.."),
}


# The name a function gives to what a function below it calls otherwise:
# itd_tuning's itds are the delays of the sweep that it runs.
_OWN_NAMES = {
    "itd_tuning": {"delays": "itds", "n": "n_syn"},
    "fibre_window": {"n": "n_fibres"},
    "prepulse_coincident_thresholds": {"tau": "epsg_tau"},
    "initiation_fractions": {
        "syn.freq": "freq",
        "syn.gE": "g_e",
        "syn.random_in": "random_in",
    },
}


def name_caller(error: Exception, numbers: Numbers) -> None:
    """Puts the function the caller used into an error about an argument.

    For an error as it passes a public function: its end becomes
    " (name of numbers.where())", if the name is an argument of that
    function, or one that its **kw hands on (FORWARDED); the models' I
    is the amp of a function that has one. The error is one
    made by fault(), or one whose text starts with an argument and "must"
    ("t_end must be > 0, got nan", "syn.gE must be finite, got nan": the
    argument is what stands before a dot or a bracket). Any other error,
    one about a name that the function does not take, and one of an input
    class (settle) stays as it is.

    Args:
        error: The error.
        numbers: The function it passes (numeric_arguments).
    """
    found = getattr(error, "msoaxon_fault", None)
    if found is None:
        text = error.args[0] if len(error.args) == 1 else None
        if (
            type(text) is not str
            or getattr(error, "msoaxon_settled", False)
            or text.startswith(_PINNED.get(numbers.where, ()))
        ):
            return
        name, _, rest = text.partition(" ")
        if not rest.startswith(("must ", "needs ")):
            return
        found = (text, name)
    text, name = found
    name = _OWN_NAMES.get(numbers.where, {}).get(name, name)
    base = name.partition(".")[0].partition("[")[0]
    takes = numbers.takes
    if base == "I" and "I" not in takes and "amp" in takes:
        name = "amp"  # the models' I is the amp of every function above them
    elif not (base in takes or (numbers.open and base in FORWARDED)):
        return
    error.args = (text + _of(name, numbers.where),)
    error.msoaxon_fault = found  # type: ignore[attr-defined]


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
    refuse_bools reads a function's arguments (#431). It only looks
    (refuse_bool): a field is never read for this, so what can be read
    once is still whole when the object is used.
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
            except (TypeError, ValueError) as error:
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
        number(name, value)


def number(name: str, value: Any) -> float | None:
    """check_number for one value; returns the float that it made of it.

    None for an array of more than one number and for an int past any
    float. A caller that needs the float has it from the one conversion.
    """
    refuse_bool(name, value)
    try:
        held = scalar(value)
        if isinstance(held, str | bytes):
            raise TypeError
        if not isinstance(held, np.ndarray):
            return float(held)
    except OverflowError:  # an int past any float: a number
        pass
    except TypeError:
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    return None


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


def check_seed(
    name: str, value: Any, where: str = "", generator: bool = True
) -> None:
    """Raises ValueError naming the argument for a seed below 0.

    `generator` is False where neither a Generator nor a SeedSequence is a
    seed (batch, which makes its own SeedSequence of it): the message then
    offers neither.

    NumPy's own message ("expected non-negative integer") does not say which
    argument. Anything it takes but a negative integer (None, a Generator,
    a SeedSequence, a sequence of integers) is left to it.

    Raises:
        TypeError: For True or False (refuse_bool), and for a float, which
            NumPy takes as no seed, whole or not.
    """
    refuse_bool(name, value, where)
    held = scalar(value)
    if isinstance(held, float | np.floating):
        # NumPy's own words name no argument: "SeedSequence expects int or
        # sequence of ints for entropy not nan"
        taken = (
            "an integer >= 0, a sequence of integers, a Generator, a "
            "SeedSequence or None"
            if generator
            else "an integer >= 0, a sequence of integers or None"
        )
        raise fault(
            TypeError,
            f"{name} must be {taken}, got {value!r}: a float is not an integer",
            name,
            where,
        )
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

    It only looks, as all_finite does: a number of the caller's own class
    (one with __float__ or __index__) is not converted here, because a
    conversion is a reading of it and the function makes its own. Such a
    number is checked where the function has converted it.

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
            if not _one_number(value):
                raise fault(
                    TypeError,
                    f"{name} must be a number, got {value!r}",
                    name,
                    _where,
                )
            if _not_finite(value, 0) is _FINE:
                continue
        raise fault(
            ValueError, f"{name} must be finite, got {value!r}", name, _where
        )


def all_finite(name: str, value: Any, where: str = "") -> None:
    """Raises ValueError for nan or inf in a number, list, tuple or array.

    It only looks, as refuse_bool does (#431): one number, an array (the
    values under a mask too: np.interp reads them), and Python's own
    containers at any depth. Anything else is not read, None included.

    Raises:
        ValueError: Naming the argument, and the function if `where` or a
            wrapper says it (fault).
    """
    bad = _not_finite(value, 0)
    if bad is not _FINE:
        shown = bad
        if isinstance(bad, np.generic) and bad.dtype.kind not in "mM":
            shown = bad.item()  # not of NaT, whose item is None
        raise fault(
            ValueError, f"{name} must be finite, got {shown!r}", name, where
        )


# _not_finite's answer for a value that holds no nan and no inf
_FINE = object()


def _one_number(value: Any) -> bool:
    """Whether value is one number, without converting it."""
    if isinstance(value, numbers.Number | np.generic):
        return not isinstance(value, np.void | np.character)
    if isinstance(value, np.ndarray):
        return value.size == 1 and value.dtype.kind in "fiucO"
    kind = type(value)
    return _is_decimal(value) or (
        not isinstance(value, str | bytes)
        and (hasattr(kind, "__float__") or hasattr(kind, "__index__"))
    )


def own(value: Any) -> bool:
    """Whether value is a number of a class of the caller's own.

    One with a __float__ or __index__ that the caller wrote: none of
    Python's, NumPy's, decimal's or fractions' numbers, nor a subclass of
    float or int that keeps their conversion. A subclass with a __float__
    of its own, and a class registered as a numbers.Real, is one.
    Converting it runs the caller's code: a check added by #431 does not
    convert it, so that it is read no more often than before.
    """
    kind = type(value)
    if kind in _BUILT_IN or isinstance(
        value, np.generic | np.ndarray | str | bytes
    ):
        return False
    convert = getattr(kind, "__float__", None)
    if convert is None:
        return hasattr(kind, "__index__") and not isinstance(value, int)
    if convert in _CONVERSIONS:
        return False  # a float or an int of another name
    return not any(
        kind is _loaded(module, name)
        for module, name in (("decimal", "Decimal"), ("fractions", "Fraction"))
    )


# the numbers that are Python's own, and the conversions that are
_BUILT_IN = frozenset({float, int, complex})
_CONVERSIONS = frozenset({float.__float__, int.__float__})


def _loaded(module: str, name: str) -> Any:
    """Returns a class of a module that this one never loads itself."""
    found = sys.modules.get(module)
    return None if found is None else getattr(found, name)


def _is_decimal(value: Any) -> bool:
    """Whether value is a decimal.Decimal."""
    kind = _loaded("decimal", "Decimal")
    return kind is not None and isinstance(value, kind)


def _finite_number(value: Any) -> bool:
    """Whether one number is finite; True for what is none of Python's.

    A number of the caller's own class is not converted: see finite.
    """
    if own(value):
        return True
    try:
        if isinstance(value, np.datetime64 | np.timedelta64):
            # NaT is NumPy's nan of a time; a time span is a whole number
            # to Python, so this is asked first
            return not np.isnat(value)
        if isinstance(value, numbers.Real):
            return math.isfinite(value)
        if isinstance(value, numbers.Complex):
            return cmath.isfinite(value)
        if _is_decimal(value):
            return value.is_finite()
    except (TypeError, OverflowError):  # an int past any float
        pass
    return True


def _not_finite(value: Any, depth: int) -> Any:
    """Returns the first nan or inf that value holds, or _FINE."""
    kind = type(value)
    if kind is float:
        return _FINE if value - value == 0.0 else value
    if isinstance(value, np.ndarray):
        data = np.ma.getdata(value)
        if data.dtype.kind in "fcmM":
            times = data.dtype.kind in "mM"
            bad = np.isnat(data) if times else ~np.isfinite(data)
            return data[bad].flat[0] if bad.any() else _FINE
        if data.dtype.names:  # a record array: each of its fields
            items: Any = [data[field] for field in data.dtype.names]
        else:
            items = data.flat if data.dtype.kind == "O" else ()
    elif getattr(kind, "__iter__", None) in _WALKED:
        # refuse_bool names what contains itself
        items = value if depth < _DEEPEST else ()
    elif isinstance(value, np.void) and value.dtype.names:  # a record's row
        names = value.dtype.names if depth < _DEEPEST else ()
        items = [value[field] for field in names]
    else:
        return _FINE if _finite_number(value) else value
    for item in items:
        bad = _not_finite(item, depth + 1)
        if bad is not _FINE:
            return bad
    return _FINE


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


def check_all_finite(name: str, values: Any) -> None:
    """Raises ValueError unless every one of a sequence is finite.

    Raises:
        TypeError: For True or False among them (refuse_bool).
    """
    refuse_bool(name, values)
    flat = np.ravel(values)
    if flat.dtype.kind == "b":  # what NumPy made of a holder not looked into
        refuse_bool(name, flat)
    for value in flat:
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
        raise fault(
            ValueError,
            f"{name} must be a whole number, got {value!r}",
            name,
            where,
        )
    return int(number)


def count(name: str, value: Any, least: int = 1, where: str = "") -> int:
    """Returns a whole number of at least `least` as a Python int.

    Raises:
        ValueError: If value is not one.
    """
    number = whole(name, value, where)
    if number < least:
        raise fault(
            ValueError, f"{name} must be >= {least}, got {value!r}", name, where
        )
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


def check_run(t: Any, x: Any, n: int = 1) -> tuple[int, ...]:
    """Raises ValueError unless x is a run's state at the times t.

    Returns x's shape, which was read once here: a caller that needs it
    does not read it again.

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
    return shape
