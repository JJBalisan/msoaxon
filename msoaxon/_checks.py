"""Checks of single arguments, each naming the one at fault (#281)."""

import dataclasses
import functools
import inspect
import math
import numbers
import os
import reprlib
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
    Also True or False for a number of fn's (plain_arguments): the models have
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
        plain_arguments(found, args, kw)
        try:
            return fn(*args, **kw)
        except (TypeError, ValueError) as error:
            name_caller(error, found)
            raise

    checked.msoaxon_numbers = found  # type: ignore[attr-defined]
    return checked


# What most arguments of most calls are: a value of one of these types is
# plain, so the checks below pass it without a look
PLAIN = frozenset({float, int, np.float64, type(None)})
# for only_plain_arguments, where a call has no keywords to look at
NO_KEYWORDS: dict[str, Any] = {}
# NumPy's arrays have no more dimensions than this, so nothing that is
# nested deeper is numbers; what contains itself gets here too
_DEEPEST = 64
# the names that a function with **kw hands on to a model or a builder
# (no_mode and multi._plain_numbers add theirs): see name_caller
FORWARDED: set[str] = set()


# fault()'s kind for a bool: a TypeError that is_bool() knows again
_BOOL = "bool"


def is_bool(error: BaseException) -> bool:
    """Whether an error is only_plain's for True or False as a number.

    For code that turns a failed conversion into a message of its own: it
    lets this one pass.
    """
    return getattr(error, "msoaxon_bool", False)


def only_plain(
    name: str,
    value: Any,
    where: str = "",
    _path: tuple[Any, ...] = (),
    *,
    bools: bool = False,
    text: bool = False,
) -> None:
    """Raises TypeError unless value is a plain number or plain numbers (#431).

    The one gate for every number that the package is given. What it takes
    where a number or numbers are expected:

    - a number: a Python int or float, a NumPy integer or floating scalar;
    - a NumPy array (numpy.ndarray itself) of a whole or real dtype, of any
      shape, a 0-d one too;
    - a list or a tuple of these, nested to any depth;
    - None, which the checks after this one take or refuse by name;
    - what msoaxon itself hands out: its named tuples (constants.TwoGateH,
      a Window) and its own float (synaptic.DefaultTEnd).

    Everything else is refused, by name: True and False (Python took them
    as 1 and 0, without a sign of it), a complex number, a Fraction, a
    Decimal, text, bytes, a date or a time span, an object with only
    __float__, __index__ or __array__, a range, an iterator or a
    generator, a set, a dict, a deque, a UserList, a memoryview, an
    array.array, a sequence class of the caller's, a subclass of list,
    tuple, float, int or numpy.ndarray (a masked array, a record array, a
    memmap), and an array of bools, objects, complex numbers, dates, text
    or records. A range or a generator is written list(...) by the caller,
    so that what the function computes with is what the caller sees.

    It only looks: nothing is converted, and a list or a tuple is read as
    a for loop reads it. A value that is nan or inf is no business of this
    gate: +inf and nan are markers for some arguments, and the checks of
    each argument refuse them where they are none.

    Args:
        name: The argument's name.
        value: Its value.
        where: The function it is an argument of, if known: the message
            then ends with " (name of where())".
        bools: Whether True and False are values here: the markers of
            spiking.count_rising_edges.
        text: Whether text is a value here: a setting of a cell.

    Raises:
        TypeError: Naming the argument (is_bool says if it is for a bool).
            For anything but a bool it is a NotPlainError.
        ValueError: For a list or tuple that contains itself.
    """
    kind = type(value)
    if kind in PLAIN:
        return
    if kind is bool or kind is np.bool_:
        if bools:
            return
        raise fault(
            _BOOL,
            f"{name} must be a number, not a bool, got {value!r}",
            name,
            where,
        )
    if kind is np.ndarray:
        code = value.dtype.kind
        if code in "fiu" or (bools and code == "b"):
            return
        if code == "b":
            what = (
                "a number, not a bool"
                if value.ndim == 0
                else "numbers, not bools"
            )
            raise fault(
                _BOOL, f"{name} must be {what}, got {value!r}", name, where
            )
    elif kind is list or kind is tuple or _own(kind, tuple):
        if not PLAIN.issuperset(map(type, value)):  # that is at C speed
            inner = _inside(name, value, where, _path)
            for item in value:
                if type(item) not in PLAIN:
                    only_plain(name, item, where, inner, bools=bools, text=text)
        return
    elif _one_plain(kind, value, text):
        return
    raise fault(NotPlainError, _not_plain(name, value), name, where)


def _one_plain(kind: type, value: Any, text: bool) -> bool:
    """Whether value is one plain number of a type that PLAIN does not list."""
    if isinstance(value, np.generic):
        # NumPy's own, and not a time span, which is an int to NumPy
        return kind.__module__ == "numpy" and value.dtype.kind in "fiu"
    return (text and kind is str) or _own(kind, float)


class NotPlainError(TypeError, ValueError):
    """A value that is no plain number, where one is expected (only_plain).

    A TypeError, which it is. Also a ValueError: before #431 text for a
    number ("4000") was refused as one in most places, and code that
    catches that still does.
    """


def _own(kind: type, base: type) -> bool:
    """Whether kind is a subclass of base that msoaxon itself defines."""
    return issubclass(kind, base) and internal(kind.__module__)


def _not_plain(name: str, value: Any) -> str:
    """Returns the message for a value that is no plain number or numbers."""
    kind = type(value)
    what = kind.__name__
    if kind.__module__ not in ("builtins", "numpy"):
        what = f"{kind.__module__}.{what}"
    shown = " ".join(reprlib.repr(value).split())  # an array's has lines
    if len(shown) > 80:  # holders in a holder
        shown = shown[:77] + "..."
    if isinstance(value, np.ndarray):
        if kind is np.ndarray:
            what = f"an array of dtype {value.dtype}"
        return (
            f"{name} must be a plain array of whole or real numbers, got "
            f"{shown}: {what} is not taken. Pass a numpy.ndarray of floats "
            "or ints (a masked array filled or compressed first)"
        )
    if isinstance(value, str | bytes | bytearray):
        return (
            f"{name} must be a number, got {value!r}: text is not taken. "
            "Pass float(...) of it"
        )
    holds = any(hasattr(kind, how) for how in ("__iter__", "__getitem__"))
    if holds and not isinstance(value, np.generic):
        return (
            f"{name} must be a number, or a list, a tuple or an array of "
            f"numbers, got {shown}: {what} is not taken. Pass list(...) of it"
        )
    if hasattr(kind, "__array__") and not isinstance(value, np.generic):
        return (
            f"{name} must be a number, or a list, a tuple or an array of "
            f"numbers, got {shown}: {what} is not taken. Pass "
            "numpy.asarray(...) of it"
        )
    hint = (
        ". Pass float(...) of it"
        if hasattr(kind, "__float__") or hasattr(kind, "__index__")
        else ""
    )
    return (
        f"{name} must be a number, got {shown}: {what} is not taken, only "
        f"an int or a float (NumPy's too){hint}"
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
        also: For a number that may be something else by its annotation
            (float | str, int | np.random.Generator), the classes of that.
    """

    where: str
    names: tuple[str, ...]
    numeric: frozenset[str]
    takes: frozenset[str] = frozenset()
    open: bool = False
    also: Mapping[str, tuple[type, ...]] = types.MappingProxyType({})


def numeric_arguments(
    fn: Callable[..., Any], where: str | None = None
) -> Numbers:
    """Returns the arguments of fn that are numbers, by its annotations.

    Read once, when a function is defined (plain_arguments). _is_number says
    which annotations count; text annotations are resolved first.

    Args:
        fn: The function.
        where: What to call it in a message; its own name if None.
    """
    hints = _hints(fn)
    parameters = inspect.signature(fn).parameters.values()
    numeric = {
        p.name: _also(hints.get(p.name, p.annotation))
        for p in parameters
        if p.name[0] != "_" and _is_number(hints.get(p.name, p.annotation))
    }
    return Numbers(
        where or fn.__name__,
        tuple(
            p.name
            for p in parameters
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ),
        frozenset(numeric),
        frozenset(p.name for p in parameters),
        any(p.kind is p.VAR_KEYWORD for p in parameters),
        {name: also for name, also in numeric.items() if also},
    )


def _also(hint: Any) -> tuple[type, ...]:
    """Returns the classes that a number's annotation names beside numbers.

    float | str for a setting that is a number or a word, and
    int | np.random.Generator for a seed: a value of such a class is what
    the argument is for, and the gate lets it by.
    """
    if typing.get_origin(hint) not in (types.UnionType, typing.Union):
        return ()
    return tuple(
        member
        for member in typing.get_args(hint)
        if isinstance(member, type)
        and member not in (float, int, np.ndarray, type(None))
        and not issubclass(member, tuple)  # numbers too (TwoGateH)
    )


def plain_arguments(
    numbers: Numbers, args: Sequence[Any], kw: dict[str, Any]
) -> None:
    """Raises TypeError for a number of a call that is not plain (#431).

    It only looks (only_plain): nothing is converted, so the function gets
    its arguments as they were given. A value of a PLAIN type costs one
    look at its type, so a usual call pays next to nothing.

    Args:
        numbers: The function's numbers (numeric_arguments).
        args: The call's positional arguments.
        kw: Its keywords.

    Raises:
        TypeError: Naming the argument and the function (only_plain).
    """
    where, names, numeric = numbers[:3]
    also = numbers.also
    for at, value in enumerate(args):
        if (
            type(value) not in PLAIN
            and at < len(names)
            and names[at] in numeric
            and not isinstance(value, also.get(names[at], ()))
        ):
            only_plain(names[at], value, where)
    for name, value in kw.items():
        if (
            type(value) not in PLAIN
            and name in numeric
            and not isinstance(value, also.get(name, ()))
        ):
            only_plain(name, value, where)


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
        plain_arguments(found, args, kw)
        try:
            return fn(*args, **kw)
        except (TypeError, ValueError) as error:
            name_caller(error, found)
            raise

    checked.msoaxon_numbers = found  # type: ignore[attr-defined]
    return checked


# the fields of a dataclass that are numbers, read once for each class,
# each with the classes that its annotation names beside numbers (_also)
_NUMERIC_FIELDS: dict[type, tuple[tuple[str, tuple[type, ...]], ...]] = {}


def plain_fields(obj: Any) -> None:
    """Raises TypeError for a number field of a dataclass that is not plain.

    For a __post_init__: the fields annotated as numbers (_is_number), as
    plain_arguments reads a function's arguments (#431).
    """
    cls = type(obj)
    names = _NUMERIC_FIELDS.get(cls)
    if names is None:
        hints = _hints(cls)
        names = tuple(
            (f.name, _also(hints.get(f.name, f.type)))
            for f in dataclasses.fields(cls)
            if _is_number(hints.get(f.name, f.type))
        )
        _NUMERIC_FIELDS[cls] = names
    for name, also in names:
        value = getattr(obj, name)
        if type(value) not in PLAIN and not isinstance(value, also):
            try:
                only_plain(name, value, cls.__name__)
            except (TypeError, ValueError) as error:
                settle(error)
                raise


def check_number(**values: Any) -> None:
    """Raises ValueError for a value that is not a number, such as None.

    Comparing one raises a TypeError that does not name the argument. A 0-d
    array is what it holds. Any other array passes: its elements are the
    caller's to check.

    Raises:
        TypeError: For what is no plain number (only_plain).
    """
    for name, value in values.items():
        number(name, value)


def number(name: str, value: Any) -> float | None:
    """check_number for one value; returns the float that it made of it.

    None for an array of more than one number and for an int past any
    float. A caller that needs the float has it from the one conversion.
    """
    only_plain(name, value)
    try:
        held = scalar(value)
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


# what NumPy takes as a seed beside whole numbers
_SEEDS = (
    np.random.Generator,
    np.random.SeedSequence,
    np.random.BitGenerator,
    np.random.RandomState,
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
        TypeError: For what is no plain number (only_plain), and for a
            float, which NumPy takes as no seed, whole or not.
    """
    if generator and isinstance(value, _SEEDS):
        return
    only_plain(name, value, where)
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

    Raises:
        ValueError: For nan and both infinities.
        TypeError: For what is no plain number (only_plain).
    """
    for name, value in values.items():
        kind = type(value)
        if kind is float:
            if math.isfinite(value):
                continue
        elif kind is int:
            continue
        else:
            only_plain(name, value, _where)
            if not (
                isinstance(value, np.generic | float)
                or (kind is np.ndarray and value.size == 1)
            ):
                raise fault(
                    TypeError,
                    f"{name} must be a number, got {value!r}",
                    name,
                    _where,
                )
            if _not_finite(value) is _FINE:
                continue
        raise fault(
            ValueError, f"{name} must be finite, got {value!r}", name, _where
        )


def all_finite(name: str, value: Any, where: str = "") -> None:
    """Raises ValueError for nan or inf in a number, list, tuple or array.

    For what only_plain has let by: one number, an array, and lists and
    tuples at any depth. None is not read.

    Raises:
        ValueError: Naming the argument, and the function if `where` or a
            wrapper says it (fault).
    """
    bad = _not_finite(value)
    if bad is not _FINE:
        shown = bad.item() if isinstance(bad, np.generic) else bad
        raise fault(
            ValueError, f"{name} must be finite, got {shown!r}", name, where
        )


# _not_finite's answer for a value that holds no nan and no inf
_FINE = object()


def _not_finite(value: Any) -> Any:
    """Returns the first nan or inf that plain numbers hold, or _FINE."""
    kind = type(value)
    if kind is float:
        return _FINE if value - value == 0.0 else value
    if kind is np.ndarray:
        if value.dtype.kind == "f":
            bad = ~np.isfinite(value)
            return value[bad].flat[0] if bad.any() else _FINE
    elif isinstance(value, list | tuple):  # only_plain names a loop in one
        try:  # the usual flat list, at C speed
            if all(map(math.isfinite, value)):
                return _FINE
        except (TypeError, OverflowError):  # nested, None, a huge int
            pass
        for item in value:
            bad = _not_finite(item)
            if bad is not _FINE:
                return bad
    elif isinstance(value, np.floating | float) and not math.isfinite(value):
        return value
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
        TypeError: For what are no plain numbers (only_plain).
    """
    only_plain(name, values)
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
        TypeError: For what is no plain number (only_plain).
    """
    if type(value) is int:
        return value
    only_plain(name, value, where)
    number = (
        value.item()
        if np.shape(value) == () and hasattr(value, "item")
        else value
    )
    if not isinstance(number, numbers.Real) or number % 1 != 0:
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
        TypeError: For what is no plain number (only_plain).
    """
    for name, value in values.items():
        only_plain(name, value)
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
        TypeError: For what are no plain numbers (only_plain).
    """
    only_plain(name, values)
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
    only_plain(name, values)
    array = np.asarray(values, float)
    check_all_finite(name, array[~np.isfinite(array)])
    check_increasing(name, array)


def check_curve(x_name: str, x: Any, y_name: str, y: Any) -> None:
    """Raises ValueError unless y has one value at each of increasing x.

    Raises:
        TypeError: For what are no plain numbers (only_plain).
    """
    check_finite_increasing(x_name, x)
    only_plain(y_name, y)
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
        TypeError: For what are no plain numbers (only_plain).
    """
    check_finite_increasing("t", t)
    only_plain("x", x)  # an array of bools is no voltage: True would be 1 mV
    shape = np.shape(x)
    if len(shape) != 2 or shape[0] != len(t) or shape[1] < n:
        raise ValueError(
            f"x must be a run's state, {len(t)} times by at least {n} "
            f"columns, got shape {shape}"
        )
    return shape
