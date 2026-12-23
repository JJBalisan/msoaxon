"""Checks of single arguments, each naming the one at fault (#281)."""

import copy
import dataclasses
import functools
import inspect
import itertools
import math
import numbers
import operator
import os
import reprlib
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
    Also True or False for a number of fn's (plain_arguments): the models have
    this one wrapper, and their warnings count its frame.
    """
    found = numeric_arguments(fn)
    at_syn = found.names.index("syn") if "syn" in found.names else None
    # what a caller's **kw can hand on: not the model's leading arguments
    FORWARDED.update(
        name
        for name, p in inspect.signature(fn).parameters.items()
        if p.default is not p.empty
    )

    @functools.wraps(fn)
    def checked(*args: Any, **kw: Any) -> Any:
        refuse_mode(kw)
        if at_syn is not None:
            # the run's one reading of a syn that is no SynParams itself:
            # the check below and the run then read msoaxon's own copy
            if "syn" in kw:
                kw["syn"] = READ_SYN[0](kw["syn"])
            elif at_syn < len(args):
                own = READ_SYN[0](args[at_syn])
                if own is not args[at_syn]:
                    args = (*args[:at_syn], own, *args[at_syn + 1 :])
        args = plain_arguments(found, args, kw)
        try:
            return fn(*args, **kw)
        except (TypeError, ValueError) as error:
            name_caller(error, found)
            raise

    checked.msoaxon_numbers = found  # type: ignore[attr-defined]
    return checked


# What most arguments of most calls are: a value of one of these types is
# plain, so the checks below pass it without a look
# NumPy's whole and real scalar types, as the type objects themselves: a
# class of the caller's that calls itself numpy.float64 is none of them. Not
# a time span, which is an integer to NumPy.
_NUMPY = frozenset(
    kind
    for kind in set(np.sctypeDict.values())
    if issubclass(kind, np.floating | np.integer)
    and np.dtype(kind).kind in "fiu"
)
PLAIN = frozenset({float, int, type(None)}) | _NUMPY
# inside a list or a tuple None is no number: it is a default, as a whole
_ITEMS = PLAIN - {type(None)}
# msoaxon's own classes of numbers, which it hands out and takes back: its
# named tuples (constants.TwoGateH, a Window) and synaptic.DefaultTEnd
OWN: set[type] = set()
# A class is known by being the class, never by being equal to it: a
# class of the caller's can say that it equals float and has float's hash
# (a metaclass with __eq__ and __hash__), and `kind in PLAIN` would then
# take it. So every test of a value's class is `is`, or the class's id in
# one of these sets: id() and type() ask nothing of the value or its class.
_PLAIN_IDS = frozenset(map(id, PLAIN))
_is = operator.is_
_FLOATS = itertools.repeat(float)  # endless: for map() beside a list's types
_ITEM_IDS = frozenset(map(id, _ITEMS))
_OWN_IDS: set[int] = set()
# NumPy's own whole-number scalar classes, for is_numpy_integer
_NUMPY_INTEGER_IDS = frozenset(
    id(kind) for kind in _NUMPY if issubclass(kind, np.integer)
)


def is_numpy_integer(kind: type) -> bool:
    """Whether a class is one of NumPy's own whole-number scalar classes.

    The class itself: not one derived from it, and not one that says it
    is NumPy's.
    """
    return id(kind) in _NUMPY_INTEGER_IDS


# NumPy's own scalar classes whose text NumPy writes (not numpy.void and
# numpy.object_, which can hold an object of the caller's)
_NUMPY_SHOWN = frozenset(
    id(kind)
    for kind in {*np.sctypeDict.values(), np.bool_, np.str_, np.bytes_}
    if kind is not np.void and kind is not np.object_
)
_NUMPY_COMPLEX = frozenset(
    id(kind)
    for kind in set(np.sctypeDict.values())
    if issubclass(kind, np.complexfloating)
)

# A class's own base classes, name, module and attributes, read from the
# class by type itself: kind.__mro__, isinstance() and hasattr() can be
# answered by code of the caller's (a metaclass, a __class__ property).
_mro = type.__dict__["__mro__"].__get__
_name_of = type.__dict__["__name__"].__get__
_module_of = type.__dict__["__module__"].__get__
_dict_of = type.__dict__["__dict__"].__get__


def is_a(value: Any, *classes: type) -> bool:
    """Whether value's class is one of classes or is derived from one.

    What isinstance says, read from the class of the value alone: no
    __class__ of the value and no __instancecheck__ is asked.
    """
    for base in _mro(type(value)):
        for cls in classes:
            if base is cls:
                return True
    return False


def _defines(kind: type, *names: str) -> bool:
    """Whether a class or one of its bases has one of these attributes.

    What hasattr says of the class, without a __getattr__ of its
    metaclass.
    """
    return any(name in _dict_of(base) for base in _mro(kind) for name in names)


def own(cls: type) -> type:
    """Marks a tuple or float class of msoaxon's as plain numbers (only_plain).

    By the class itself: one of the caller's with the same name or the same
    __module__ is not it.
    """
    OWN.add(cls)
    _OWN_IDS.add(id(cls))
    return cls


# synaptic puts its reader of a run's syn here (no_mode): it imports this
# module, not the other way round
READ_SYN: list[Callable[[Any], Any]] = []
# the ids of the input classes of which a run uses only some fields (a
# SynParams): see _fields_of
PARTLY_USED: set[int] = set()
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
    whole: bool = False,
    single: bool = False,
) -> None:
    """Raises TypeError unless value is a plain number or plain numbers (#431).

    The one gate for every number that the package is given. What it takes
    where a number or numbers are expected:

    - a number: a Python int or float, a NumPy integer or floating scalar;
    - a NumPy array (numpy.ndarray itself) of a whole or real dtype, of any
      shape, a 0-d one too;
    - a list or a tuple of these, nested up to 64 deep (_DEEPEST: no NumPy
      array has more dimensions);
    - None as the whole value, which the checks after this one take or
      refuse by name (inside a list or a tuple it is refused here);
    - what msoaxon itself hands out: its named tuples (constants.TwoGateH,
      a Window) and its own float (synaptic.DefaultTEnd), known by the
      class objects themselves (own).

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
    a for loop reads it. What it refuses it refuses by its class alone:
    no method of a refused object is called to decide (no __float__,
    __index__, __array__, __iter__, __len__, __eq__, __hash__, and no
    __class__), so a conversion of the caller's does not run in a check,
    and an error of it is not taken for a refusal. The message is
    written from the class where msoaxon can tell: it shows a value only
    where Python or NumPy writes it (text, a complex number, a Fraction,
    a NumPy scalar, an array of bools, complex numbers or text when
    NumPy's print options name no function of the caller's), and the
    class's name otherwise. A class is known by being the class, not
    by being equal to it.

    The known limits (docs/port.md lists them; issue for 2.1). This gate
    is for where a number is expected: an argument that is something
    else (a cell, a morphology, a model type or another option) is
    refused by its own check, which may show it with repr() and compare
    it with ==. What holds input objects is read as Python reads it: a
    field by attribute access (a property runs), a holder that is no
    list or tuple by tuple(...), keywords by dict(...). An error raised
    there comes out as it is.

    For the objects that hold numbers the rule is: read once, check,
    compute with what was checked (fields_read, synaptic._own_events,
    _common.own_syn). tests/test_field_reads.py lists every read.

    A value that is nan or inf is no business of this
    gate: +inf and nan are markers for some arguments, and the checks of
    each argument refuse them where they are none.

    Args:
        name: The argument's name.
        value: Its value.
        where: The function it is an argument of, if known: the message
            then ends with " (name of where())".
        bools: Whether True and False are values here: the markers of
            spiking.count_rising_edges.
        whole: Whether the number is a whole one: the message then says
            int(...) and not float(...).
        single: Whether the argument is one number and never a list of
            them: the message then says neither list(...) nor
            numpy.asarray(...), which the argument's own check refuses.

    Raises:
        TypeError: Naming the argument (is_bool says if it is for a bool).
            For anything but a bool it is a NotPlainError.
        ValueError: For a list or tuple that contains itself.
    """
    kind = type(value)
    if id(kind) in _PLAIN_IDS:
        if value is not None or not _path:
            return
        raise fault(
            NotPlainError,
            f"{name} must hold numbers only, got None among them: None is "
            "not taken as a number, only as a whole argument where it is "
            "the default. Write float('nan') where a nan is a documented "
            "marker",
            name,
            where,
        )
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
                _BOOL, f"{name} must be {what}, got {shown(value)}", name, where
            )
    elif kind is list or kind is tuple or id(kind) in _OWN_IDS:
        if issubclass(kind, float):  # msoaxon's own float
            return
        # at C speed: all floats, what most lists are, then by the ids
        if not (
            all(map(_is, map(type, value), _FLOATS))
            or _ITEM_IDS.issuperset(map(id, map(type, value)))
        ):
            inner = _inside(name, value, where, _path)
            for item in value:
                if id(type(item)) not in _ITEM_IDS:
                    only_plain(
                        name, item, where, inner, bools=bools, whole=whole
                    )
        return
    raise fault(
        NotPlainError,
        _not_plain(name, value, whole, single and not _path),
        name,
        where,
    )


class NotPlainError(TypeError, ValueError):
    """A value that is no plain number, where one is expected (only_plain).

    A TypeError, which it is. Also a ValueError: before #431 text for a
    number ("4000") was refused as one in most places, and code that
    catches that still does.
    """


def shown(value: Any) -> str:
    """Returns a value as a message shows it, without code of the caller's.

    repr() of it where Python or NumPy writes that (a number, text, a
    NumPy scalar or array, a range, a Fraction, a Decimal), cut to 80
    characters. For anything else "a module.Class object": its __repr__
    is the caller's code, which may fail or do work.
    """
    kind = type(value)
    if not _safely_shown(value):
        if kind is np.ndarray:  # one that holds objects
            dtype = _dtype_text(value.dtype)
            return f"array(..., dtype={dtype}) of shape {value.shape}"
        name = _class_name(kind)
        return f"{'an' if name[:1] in 'aeiouAEIOU' else 'a'} {name} object"
    text = " ".join(reprlib.repr(value).split())  # an array's has lines
    return text if len(text) <= 80 else text[:77] + "..."


def _safely_shown(value: Any) -> bool:
    """Whether repr(value) runs only Python's and NumPy's own code."""
    kind = type(value)
    key = id(kind)
    if key in _PLAIN_IDS or key in _NUMPY_SHOWN:
        return True
    if kind is np.ndarray:
        # with a formatter of the caller's in NumPy's print options, the
        # text of an array is that function's
        options = np.get_printoptions()
        return (
            _plain_dtype(value.dtype)
            and options.get("formatter") is None
            and options.get("override_repr") is None
        )
    if kind is range:
        return (
            type(value.start) is int
            and type(value.stop) is int
            and type(value.step) is int
        )
    import decimal  # noqa: PLC0415  (only for a refusal)
    import fractions  # noqa: PLC0415

    if kind is fractions.Fraction:
        return type(value.numerator) is int and type(value.denominator) is int
    return any(
        kind is safe
        for safe in (str, bytes, bytearray, complex, bool, decimal.Decimal)
    )


# the kinds of dtype whose text NumPy alone writes: bools, whole, real and
# complex numbers, bytes and text of a fixed length, time spans and dates
_SHOWN_KINDS = frozenset("biufcSUmM")


def _plain_dtype(dtype: Any) -> bool:
    """Whether str(dtype) runs only NumPy's own code.

    Not for a record (a field's title can be any object, whose __repr__
    the text calls), a StringDType (its na_object) or a dtype of objects.
    """
    letter = dtype.kind
    return (
        type(letter) is str and letter in _SHOWN_KINDS and dtype.names is None
    )


def _dtype_text(dtype: Any) -> str:
    """Returns a dtype as a message shows it: its text, or else its class."""
    if _plain_dtype(dtype):
        return str(dtype)
    if dtype.kind == "O" and dtype.names is None:
        return "object"  # NumPy's own word for it
    return _class_name(type(dtype))


def _class_name(kind: type) -> str:
    """Returns a class as "module.Name", as the class itself has it."""
    name = _name_of(kind)
    if type(name) is not str:
        # a name of a text class of the caller's: its letters, by str
        # itself (its __format__ and __str__ are not asked)
        name = str.__str__(name)
    module = _module_of(kind)
    if type(module) is str and module not in ("builtins", "numpy"):
        name = f"{module}.{name}"
    return name if len(name) <= 80 else name[:77] + "..."


def _not_plain(
    name: str, value: Any, whole: bool = False, single: bool = False
) -> str:
    """Returns the message for a value that is no plain number or numbers.

    It is made from the value's class alone (only_plain). It says what
    to pass instead only where that is then taken and loses nothing but
    the type: no float(...) for a complex number with an imaginary part,
    a date, a time span or text that is no number, no int(...) for 3.5
    or for a seed of "7.0", no list(...) for a dict (its keys) or a set
    (no order), and no list(...) at all for an argument that is one
    number (single).
    """
    kind = type(value)
    got = shown(value)
    what = _class_name(kind)
    one = f"{name} must be a number, got {got}"
    only = "an int" if whole else "an int or a float"
    only = f"{one}: {what} is not taken, only {only} (NumPy's too)"
    many = (
        f"{name} must be a number, or a list, a tuple or an array of "
        f"numbers, got {got}: {what} is not taken"
    )
    if is_a(value, np.ndarray):
        if kind is np.ndarray:
            what = f"an array of dtype {_dtype_text(value.dtype)}"
        return (
            f"{name} must be a plain array of whole or real numbers, got "
            f"{got}: {what} is not taken. Pass a numpy.ndarray of floats "
            "or ints (a masked array filled or compressed first)"
        )
    if is_a(value, str, bytes, bytearray):
        to = "int" if whole else "float"
        hint = f". Pass {to}(...) of it" if _text_converts(value, whole) else ""
        return f"{one}: text is not taken{hint}"
    if is_a(value, np.generic):
        return only + _advice(value, whole)
    if _defines(kind, "__iter__", "__getitem__"):
        if is_a(value, dict) or _defines(kind, "keys"):
            hint = "Pass a list of its numbers (list(...) of it is its keys)"
        elif is_a(value, set, frozenset):
            hint = "Pass a list of its numbers, in their order (a set has none)"
        else:
            hint = "Pass list(...) of it"
    elif _defines(kind, "__array__"):
        hint = "Pass numpy.asarray(...) of it"
    else:
        return only + _advice(value, whole)
    # what holds numbers: no number, and no advice where one number is due
    return only if single else f"{many}. {hint}"


def _text_converts(value: Any, whole: bool) -> bool:
    """Whether float(...), or int(...), of text is a number.

    Only for Python's and NumPy's own text classes: a text class of the
    caller's is not read.
    """
    kind = type(value)
    if kind is np.str_:
        value = str(value)
    elif kind is np.bytes_:
        value = bytes(value)
    elif not (kind is str or kind is bytes or kind is bytearray):
        return False
    try:
        number = (int if whole else float)(value)
    except ValueError:
        return False
    if whole or math.isnan(number):  # "nan" is a nan
        return True
    # not "1e500", which float(...) makes inf, nor "1e-999", which it
    # makes 0.0: the text itself must say inf or 0. float() decides, not a
    # reading of the digits here: it knows every digit that it takes
    # ("\u0661e-999" is 1e-999 too)
    return _keeps(value, number)


def _keeps(text: Any, number: float) -> bool:
    """Whether float(text), which is `number`, is what the text says."""
    if number != 0.0 and not math.isinf(number):
        return True
    import decimal  # noqa: PLC0415  (only for a refusal)

    if type(text) is not str:
        text = bytes(text).decode("latin-1")
    # exactly, as a Decimal reads the same text: a float of a part of it
    # would underflow again ("0.000...01" with 324 zeros is no zero)
    try:
        exact = decimal.Decimal(text.strip())
    except decimal.InvalidOperation:
        return False
    return exact.is_infinite() if math.isinf(number) else exact.is_zero()


_TO_FLOAT, _TO_INT = ". Pass float(...) of it", ". Pass int(...) of it"


def _advice(value: Any, whole: bool) -> str:
    """What to pass for one value that is no plain number, or nothing.

    Read from the value's class. A value is looked at only where the
    class is Python's or NumPy's own (a complex number, a Fraction, a
    Decimal) or through float's own method (a class derived from float):
    a conversion of the caller's class is never called. For such a class
    the advice names the conversion that the class has.
    """
    kind = type(value)
    if kind is complex or id(kind) in _NUMPY_COMPLEX:
        advice = _advice_complex(value, whole)
    elif is_a(value, float):
        fits = not whole or float.is_integer(value)
        advice = (_TO_INT if whole else _TO_FLOAT) if fits else ""
    elif is_a(value, int):
        advice = _TO_INT
    elif is_a(value, np.generic, complex):
        advice = ""  # a date, a time span, a record, a class derived from one
    else:
        known = _advice_exact(value, whole)
        if known is not None:
            advice = known
        elif _defines(kind, "__index__") and (
            whole or not _defines(kind, "__float__")
        ):
            advice = _TO_INT
        elif not whole and _defines(kind, "__float__"):
            advice = _TO_FLOAT
        else:
            advice = ""
    return advice


def _advice_complex(value: Any, whole: bool) -> str:
    """_advice for a complex number of Python's or NumPy's own class."""
    if value.imag != 0:
        return ""
    if not whole:
        return ". Pass its real part (.real)"
    if math.isfinite(value.real) and value.real % 1 == 0:
        return ". Pass int(...) of its real part"
    return ""


def _advice_exact(value: Any, whole: bool) -> str | None:
    """_advice for a Fraction or a Decimal; None for any other class."""
    import decimal  # noqa: PLC0415  (only for a refusal)
    import fractions  # noqa: PLC0415

    kind = type(value)
    if kind is fractions.Fraction:
        if (
            type(value.numerator) is not int
            or type(value.denominator) is not int
        ):
            return ""  # changed after it was made: not read
        fits = value.denominator == 1 if whole else _a_float(abs(value))
    elif kind is decimal.Decimal:
        if not value.is_finite():
            fits = not (whole or value.is_snan())
        elif value.is_zero():
            fits = True
        elif whole:
            # by its exponent first: no whole number of 500000 digits is
            # made to find that one is too long to be a count
            fits = (
                value.adjusted() <= _WHOLE_DIGITS
                and value == value.to_integral_value()
            )
        else:
            fits = _FLOAT_LEAST_10 < value.adjusted() < _FLOAT_MOST_10
    else:
        return None
    return (_TO_INT if whole else _TO_FLOAT) if fits else ""


def _a_float(size: Any) -> bool:
    """Whether float(...) of an exact number of this size keeps it a number.

    Not past the largest float (float(...) of a Fraction there is an
    OverflowError, of a Decimal inf) and not so small that it would be
    0.0 without a word.
    """
    import fractions  # noqa: PLC0415  (only for a refusal)

    least = fractions.Fraction(*_FLOAT_LEAST_RATIO)
    return size == 0 or least <= size <= _FLOAT_MOST


# A Decimal's adjusted() exponent between these is a float for certain,
# neither inf nor 0.0 (floats reach from 5e-324 to 1.8e308), and a whole
# number of more digits than this is no count or seed
_FLOAT_LEAST_10, _FLOAT_MOST_10, _WHOLE_DIGITS = -323, 308, 4000
# the largest float and the smallest above zero, as exact whole ratios
_FLOAT_MOST = int(sys.float_info.max)
_FLOAT_LEAST_RATIO = (5e-324).as_integer_ratio()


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
            TooDeepError,
            f"{name} must not contain itself, nor be nested more than "
            f"{_DEEPEST} deep",
            name,
            where,
        )
    return (*path, value)


class TooDeepError(ValueError):
    """A list or a tuple that contains itself or is nested too deep."""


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


@own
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
        whole: The names of the numbers that are whole by their annotation.
        single: The names of those that are one number by their
            annotation, never a list or an array of them.
        holds: For an argument whose annotation names input classes
            (events: tuple[Event, ...], criterion: float | Relative),
            those classes (taken).
    """

    where: str
    names: tuple[str, ...]
    numeric: frozenset[str]
    takes: frozenset[str] = frozenset()
    open: bool = False
    also: Mapping[str, tuple[type, ...]] = types.MappingProxyType({})
    whole: frozenset[str] = frozenset()
    single: frozenset[str] = frozenset()
    holds: Mapping[str, tuple[type, ...]] = types.MappingProxyType({})


# what NumPy takes as a seed beside whole numbers
_SEEDS = (
    np.random.Generator,
    np.random.SeedSequence,
    np.random.BitGenerator,
    np.random.RandomState,
)
# the arguments that are seeds, whatever their annotation says (seed: int):
# np.random.default_rng takes each of _SEEDS there, and check_seed after
# the gate says what the function takes
SEED_NAMES = ("seed", "rng")
# The numbers of every function read here, by name, with the classes each
# may also be: what a function with **kw hands on is checked when the
# function is entered, in its own name, also when nothing is computed (an
# empty list of delays). A name that is a number in one function and
# something else in another is left to the function it reaches.
HANDED_ON: dict[str, tuple[type, ...]] = {}
_NOT_HANDED_ON: set[str] = set()
_HANDED_WHOLE: set[str] = set()
_HANDED_SINGLE: set[str] = set()
_HANDED_MANY: set[str] = set()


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
        + (_SEEDS if p.name in SEED_NAMES else ())
        for p in parameters
        if p.name[0] != "_" and _is_number(hints.get(p.name, p.annotation))
    }
    whole = frozenset(name for name in numeric if _is_whole(hints.get(name)))
    single = frozenset(
        name
        for name in numeric
        if name not in SEED_NAMES and _is_single(hints.get(name))
    )
    for p in parameters:
        if p.name in numeric and p.name not in _NOT_HANDED_ON:
            known = p.name in HANDED_ON
            HANDED_ON[p.name] = tuple(
                {*HANDED_ON.get(p.name, ()), *numeric[p.name]}
            )
            if p.name in whole:
                _HANDED_WHOLE.add(p.name)
            # one number only where every function that has it says so
            if p.name not in single:
                _HANDED_SINGLE.discard(p.name)
                _HANDED_MANY.add(p.name)
            elif not known and p.name not in _HANDED_MANY:
                _HANDED_SINGLE.add(p.name)
        elif p.name not in numeric and p.kind not in (
            p.VAR_KEYWORD,
            p.VAR_POSITIONAL,
        ):
            _NOT_HANDED_ON.add(p.name)
            HANDED_ON.pop(p.name, None)
    FORWARDED.update(numeric)
    holds = {
        p.name: tuple(
            dict.fromkeys(_input_classes(hints.get(p.name, p.annotation)))
        )
        for p in parameters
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
        whole,
        single,
        {name: classes for name, classes in holds.items() if classes},
    )


def _is_whole(hint: Any) -> bool:
    """Whether a number's annotation says a whole one: int, int | None."""
    members = typing.get_args(hint) or (hint,)
    return int in members and float not in members


def _is_single(hint: Any) -> bool:
    """Whether a number's annotation says one number: float, int | None.

    Not one that names an array, a tuple or a sequence (np.ndarray,
    tuple[float, float], Sequence[float], constants.TwoGateH), alone or
    in a union.
    """
    if typing.get_origin(hint) in (types.UnionType, typing.Union):
        return all(map(_is_single, typing.get_args(hint)))
    return (
        isinstance(hint, type)
        and hint is not np.ndarray
        and typing.get_origin(hint) is None
        and not issubclass(hint, tuple | list)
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
) -> Any:
    """Raises TypeError for a number of a call that is not plain (#431).

    It only looks (only_plain): no number is converted, so the function
    gets its numbers as they were given. A value of a PLAIN type costs one
    look at its type, so a usual call pays next to nothing.

    An input object of a class of the caller's (derived from Event,
    SynParams, ...) is not read here: it is put behind a view, which
    reads a field once when the function first uses it (taken). The
    positional arguments are returned, with the view in them, and a
    keyword is replaced in kw.

    Args:
        numbers: The function's numbers (numeric_arguments).
        args: The call's positional arguments.
        kw: Its keywords.

    Raises:
        TypeError: Naming the argument and the function (only_plain).
    """
    names = numbers.names
    plain = _PLAIN_IDS
    seen: dict[int, Any] = {}  # one view for one object in this call
    for at, value in enumerate(args):
        if id(type(value)) not in plain and at < len(names):
            own = _argument(numbers, names[at], value, seen)
            if own is not value:
                args = (*args[:at], own, *args[at + 1 :])
    for name, value in kw.items():
        if id(type(value)) not in plain:
            own = _argument(numbers, name, value, seen)
            if own is not value:
                kw[name] = own  # the key is there: the dict keeps its size
    return args


def _argument(
    numbers: Numbers, name: str, value: Any, seen: dict[int, Any]
) -> Any:
    """plain_arguments for one argument whose type is not in PLAIN.

    A number of the function, or of what its **kw hands on (HANDED_ON),
    must be plain. Anything else is looked at for an input object (an
    Event, a Relative, a list of events): its numbers may have been set
    after it was made, and the function computes with them (held).

    Returns:
        The argument for the function to compute with: value itself, or
        with a view in place of each object of a class of the caller's
        (taken).
    """
    if name in numbers.numeric:
        also = numbers.also.get(name, ())
        whole = name in numbers.whole
        single = name in numbers.single
    elif numbers.open and name in HANDED_ON and name not in numbers.takes:
        also = HANDED_ON[name]
        whole = name in _HANDED_WHOLE
        single = name in _HANDED_SINGLE
    else:
        shown = _name_of(type(value)) if name == "self" else name
        like = numbers.holds.get(name, ())
        value = taken(value, 2, like, seen, shown, numbers.where)
        held(shown, value, numbers.where)
        return value
    if not is_a(value, *also):
        only_plain(name, value, numbers.where, whole=whole, single=single)
    else:  # a Relative as the criterion
        like = numbers.holds.get(name, ())
        value = taken(value, 2, like, seen, name, numbers.where)
        held(name, value, numbers.where)
    return value


def taken(
    value: Any,
    _deep: int = 2,
    like: tuple[type, ...] = (),
    seen: dict[int, Any] | None = None,
    name: str = "",
    where: str = "",
) -> Any:
    """Returns an argument with the caller's input objects as views (#431).

    An object of a class derived from an input class (an Event, an
    Inhibition, a Relative, a PairSource, a Fixed, a SynParams) is not
    read here. It is put behind a view (view_of): an object of msoaxon's
    own that reads a field of the caller's object when the function first
    asks for it, checks it then, and keeps it. So a call reads exactly
    the fields that it uses, each once, and nothing else of the object:
    no field that the function does not use, and no property that the
    caller's class adds. The same object given twice (twice in a list)
    is one view (`seen`, one dict for a call).

    Such objects in a list or a tuple (of lists too), in the events of a
    SynParams or a Fixed and as the inh of a PairSource likewise; the
    list, the tuple or the holder is then a copy with the views.

    Where one input class is expected (`like`: the class that the
    argument's or the field's annotation names), an object that is only
    like it is viewed in the same way, if its class or the object itself
    holds the fields (_like): every field of the class, or, of a class of
    which a run uses only some fields (a SynParams), any of them, the
    others being the defaults.

    Returned as it is: anything with no such object in it, and a source
    of a class that has its own __call__ (the caller's function: it is
    called, never read; what it returns is read once,
    synaptic._own_events).
    """
    kind = type(value)
    if id(kind) in _PLAIN_IDS or id(kind) in _VIEW_IDS:
        return value
    if seen is None:
        seen = {}
    if kind is list or kind is tuple:
        fresh = None
        for at, item in enumerate(value if _deep else ()):
            if id(type(item)) not in _PLAIN_IDS:
                own = taken(item, _deep - 1, like, seen, f"{name}[{at}]", where)
                if own is not item:
                    fresh = list(value) if fresh is None else fresh
                    fresh[at] = own
        return value if fresh is None else kind(fresh)
    cls = input_class_of(value)
    if cls is None:
        if len(like) != 1 or not _like(value, like[0]):
            return value
        cls = like[0]
    elif kind is cls:
        return _taken_in(value, cls, seen, name, where)
    elif _calls_itself(kind, cls):
        return value
    return view_of(value, cls, seen, name, where)


def _calls_itself(kind: type, cls: type) -> bool:
    """Whether a class derived from cls has a __call__ of its own."""
    for base in _mro(kind):
        if base is cls:
            break
        if "__call__" in _dict_of(base):
            return True
    return False


def _taken_in(
    value: Any, cls: type, seen: dict[int, Any], name: str, where: str
) -> Any:
    """Does taken for an object of an input class itself: what it holds.

    Only the events of a SynParams or a Fixed and the inh of a PairSource
    may be the caller's; with a view among them it is a copy.
    """
    known = _NUMERIC_FIELDS.get(id(cls))
    fresh = None
    for field, expected in (known[1] if known else _fields(cls))[1]:
        if expected:
            item = getattr(value, field)
            own = taken(item, 1, expected, seen, f"{name}.{field}", where)
            if own is not item:
                fresh = copy.copy(value) if fresh is None else fresh
                object.__setattr__(fresh, field, own)
    return value if fresh is None else fresh


def _like(value: Any, cls: type) -> bool:
    """Whether value, no object of an input class, has the fields of cls.

    Asked of its class and of what the object itself holds, without
    reading a field: every field of cls, or any for a class in
    PARTLY_USED. An object that gets its fields from a __getattr__ is
    not seen here; the function that is given it reads it as it always
    did (fields_read, synaptic._own_syn).
    """
    kind = type(value)
    try:
        own = object.__getattribute__(value, "__dict__")
    except AttributeError:
        own = {}
    if type(own) is not dict:
        return False
    has = [
        field.name in own or _defines(kind, field.name)
        for field in dataclasses.fields(cls)
    ]
    return any(has) if id(cls) in PARTLY_USED else all(has)


# id(an input class) -> its view class; and the ids of the view classes
_VIEWS: dict[int, type] = {}
_VIEW_IDS: set[int] = set()
_VIEW = "_view"  # in a view's __dict__: (the object, name, where, seen)


def is_view(value: Any, cls: type | None = None) -> bool:
    """Whether value is a view (of an object like a cls, if cls is given)."""
    if cls is None:
        return id(type(value)) in _VIEW_IDS
    return type(value) is _VIEWS.get(id(cls))


def view_of(
    value: Any, cls: type, seen: dict[int, Any], name: str, where: str
) -> Any:
    """Returns the view of a caller's object that is, or is like, a cls.

    An object of a class derived from cls (so every function takes it
    as a cls) that holds no field at first. Asked for a field of cls, or
    for a name that cls does not have (the dt that a PairSource reads of
    an Event given as its inh), it reads that of the caller's object,
    once: a number field is checked as plain then (named as the entry
    check names it: "events[0].g"), an input object in a field becomes a
    view too, and what was read is kept, so every later reading is the
    kept value. Nothing else of the caller's object is touched: its
    methods are not called (but for a source's own __call__, which is
    not viewed at all), and what cls itself defines is cls's.

    One view for one object in a call: `seen` is the call's.
    """
    view = seen.get(id(value))
    if view is None or type(view) is not _VIEWS.get(id(cls)):
        view = object.__new__(_view_class(cls))
        # the object is kept with it: its id stays its own while seen lives
        object.__getattribute__(view, "__dict__")[_VIEW] = (
            value,
            name,
            where,
            seen,
        )
        seen[id(value)] = view
    return view


def viewed(value: Any, cls: type, name: str, where: str = "") -> Any:
    """Returns value's view as a cls, or None if it is neither that nor like.

    For a function that is handed what no entry check has looked at.
    """
    if is_view(value, cls):
        return value
    if is_a(value, cls) or _like(value, cls):
        if type(value) is cls:
            return None
        return view_of(value, cls, {}, name, where)
    return None


def _view_class(cls: type) -> type:
    """Makes, once, the class of the views of objects that are like a cls."""
    known = _VIEWS.get(id(cls))
    if known is not None:
        return known
    found = _NUMERIC_FIELDS.get(id(cls))
    numeric, others = found[1] if found else _fields(cls)
    numbers = {field: rest for field, *rest in numeric}
    holders = dict(others)
    partly = id(cls) in PARTLY_USED
    defaults = {f.name: f.default for f in dataclasses.fields(cls)}
    own = frozenset(dir(cls)) - numbers.keys() - holders.keys()

    def read(self: Any, name: str) -> Any:
        state = object.__getattribute__(self, "__dict__")
        if name in state:
            return state[name]
        link = state.get(_VIEW)
        if link is None or name in own or name[:2] == "__":
            return object.__getattribute__(self, name)
        value, path, where, seen = link
        if partly:  # what an object that is only like one has not
            value = getattr(value, name, _MISSING)
            if value is _MISSING:
                if name not in defaults:
                    return object.__getattribute__(self, name)
                value = defaults[name]
        else:
            value = getattr(value, name)  # the one reading
        if name in numbers:
            also, whole, single = numbers[name]
            if id(type(value)) not in _PLAIN_IDS and not is_a(value, *also):
                try:
                    only_plain(
                        f"{path}.{name}",
                        value,
                        where,
                        whole=whole,
                        single=single,
                    )
                except TooDeepError:
                    if not partly:
                        raise
        elif name in holders:
            value = taken(
                value, 2, holders[name], seen, f"{path}.{name}", where
            )
        state[name] = value
        return value

    view = type(
        f"_{cls.__name__}View",
        (cls,),
        {
            "__getattribute__": read,
            # for a worker process, where this class is made when the
            # first view arrives
            "__reduce__": lambda self: (
                _revived,
                (cls,),
                dict(object.__getattribute__(self, "__dict__")),
            ),
            "__module__": __name__,
            "__doc__": f"A view of a caller's object as a {cls.__name__}.",
        },
    )
    _VIEWS[id(cls)] = view
    _VIEW_IDS.add(id(view))
    return view


def _revived(cls: type) -> Any:
    """Makes an empty view as a cls, for one that comes from another process."""
    return object.__new__(_view_class(cls))


def replaced(obj: Any, **changes: Any) -> Any:
    """dataclasses.replace, of the caller's class for a view of its object.

    What a function hands back to the caller (Fixed's events) is of the
    class that the caller gave, made as dataclasses.replace makes it:
    each field that its __init__ takes, read through the view (once),
    and the class called with them.
    """
    link = (
        object.__getattribute__(obj, "__dict__").get(_VIEW)
        if id(type(obj)) in _VIEW_IDS
        else None
    )
    if link is None or not dataclasses.is_dataclass(type(link[0])):
        return dataclasses.replace(obj, **changes)
    values = {
        f.name: changes[f.name] if f.name in changes else getattr(obj, f.name)
        for f in dataclasses.fields(type(link[0]))
        if f.init
    }
    return type(link[0])(**values)


def handed_on(
    name: str, given: Any, where: str, *targets: Callable[..., Any]
) -> None:
    """Raises TypeError for a number that is not plain in a dict of keywords.

    For a function that is given the keywords of the functions it calls
    as a dict (model_kw, kw): they are checked when the function is
    entered, in its own name ("model_kw['max_step'] ... of
    halving_threshold()"), also when it then runs nothing. A keyword is
    a number if it is one of a target's, or, without targets, of every
    function that has it (HANDED_ON). An input object among them is read
    as an argument is (held).

    Args:
        name: The argument that holds the keywords.
        given: Its value. What is no dict passes: the function's own
            check says so.
        where: The function.
        *targets: The functions that the keywords reach, each with its
            numbers (msoaxon_numbers).
    """
    if type(given) is not dict:
        return
    found = [fn.msoaxon_numbers for fn in targets]  # type: ignore[attr-defined]
    for named, value in given.items():
        key = _as_name(named)
        if id(type(value)) in _PLAIN_IDS or key is None:
            continue
        inner = f"{name}[{key!r}]"
        for target in found:
            if key in target.numeric:
                also = target.also.get(key, ())
                whole = key in target.whole
                single = key in target.single
                break
        else:
            if found or key not in HANDED_ON:
                held(inner, value, where)
                continue
            also = HANDED_ON[key]
            whole = key in _HANDED_WHOLE
            single = key in _HANDED_SINGLE
        if not is_a(value, *also):
            only_plain(inner, value, where, whole=whole, single=single)
        else:
            held(inner, value, where)


def _as_name(key: Any) -> str | None:
    """Returns a keyword's name as a str; None for what is no text.

    Of a text class that is not str (numpy.str_("max_step")) its
    letters, by str itself.
    """
    if type(key) is str:
        return key
    return str.__str__(key) if is_a(key, str) else None


def input_classes_of(value: Any) -> tuple[type, ...]:
    """Returns every input class that value's class is, or is derived from."""
    return tuple(base for base in _mro(type(value)) if id(base) in _HELD_IDS)


def input_class_of(value: Any) -> type | None:
    """Returns the input class that value is an object of, or None.

    The class itself or one derived from it: a function computes with
    the fields of a Relative of the caller's own class as with any
    other.
    """
    for base in _mro(type(value)):
        if id(base) in _HELD_IDS:
            return base
    return None


def held(name: str, value: Any, where: str, _deep: int = 2) -> None:
    """Raises TypeError for a number that is not plain in an input object.

    For an argument that is an Event, an Inhibition, a Relative, a
    PairSource, a Fixed or a SynParams of the class itself, or a list or
    tuple of them (of lists of them too: the event lists of a trial).
    Anything else passes unread, an object of a class derived from one
    of them too: what uses a field of that reads it then (taken).
    """
    kind = type(value)
    if kind is list or kind is tuple:
        if _deep and not _PLAIN_IDS.issuperset(map(id, map(type, value))):
            for at, item in enumerate(value):
                if id(type(item)) not in _PLAIN_IDS:
                    held(f"{name}[{at}]", item, where, _deep - 1)
    elif input_class_of(value) is not None:
        # of the class itself: an object of a derived class is a view by
        # now (taken), or a source with its own __call__, or lies deeper
        # than taken looks; none of these is read here
        if id(kind) in _HELD_IDS:
            plain_fields(value, name, where)
    elif _deep and is_a(value, tuple, list):
        # a named tuple of events, a list class of the caller's: read by
        # tuple's or list's own __iter__, not the class's
        read = tuple.__iter__ if is_a(value, tuple) else list.__iter__
        for at, item in enumerate(read(value)):
            if id(type(item)) not in _PLAIN_IDS:
                held(f"{name}[{at}]", item, where, _deep - 1)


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
    fn: Callable[..., Any], where: str | None = None, *, own: bool = False
) -> Callable[..., Any]:
    """Makes fn refuse True or False for its numbers before it runs (#431).

    For a public function that has no other wrapper: its body may compute
    with an argument before any check sees it (amp / 1e5 is a float). An
    error about an argument is given this function's name (name_caller).

    Args:
        fn: The function.
        where: Its name for the messages, if not its qualified name.
        own: For a method that itself checks every field of self that it
            reads (fields_read): self is then not walked here as well. A
            source is called for every trial of a search.
    """
    # a method by its class: "PairSource.__call__"
    found = numeric_arguments(fn, where or fn.__qualname__)
    looked = found._replace(names=found.names[1:]) if own else found

    @functools.wraps(fn)
    def checked(*args: Any, **kw: Any) -> Any:
        if own:
            args = (*args[:1], *plain_arguments(looked, args[1:], kw))
        else:
            args = plain_arguments(looked, args, kw)
        try:
            return fn(*args, **kw)
        except (TypeError, ValueError) as error:
            name_caller(error, found)
            raise

    checked.msoaxon_numbers = found  # type: ignore[attr-defined]
    return checked


# The fields of an input class: those that are numbers, each with the
# classes that its annotation names beside numbers (_also), whether it is
# whole and whether it is one number, and the names of the others. Read
# once for each class, and kept with the class under its id.
_Fields = tuple[
    tuple[tuple[str, tuple[type, ...], bool, bool], ...],
    tuple[tuple[str, tuple[type, ...]], ...],
]
_NUMERIC_FIELDS: dict[int, tuple[type, _Fields]] = {}
# the input classes whose objects are read where they are an argument
# (held): an Event, an Inhibition, a Relative, a SynParams, a source
HELD: set[type] = set()
_HELD_IDS: set[int] = set()


def input_class(cls: type) -> type:
    """Marks a dataclass of inputs whose numbers a function computes with.

    An object of it, or of a class derived from it, is then read
    wherever it is an argument (held).
    """
    HELD.add(cls)
    _HELD_IDS.add(id(cls))
    return cls


def _input_classes(hint: Any) -> tuple[type, ...]:
    """Returns the input classes an annotation names: tuple[Event, ...]."""
    if isinstance(hint, type):
        return (hint,) if id(hint) in _HELD_IDS else ()
    found: tuple[type, ...] = ()
    for arg in typing.get_args(hint):
        found += _input_classes(arg)
    return found


def _fields(cls: type) -> _Fields:
    """Reads which fields of a dataclass are numbers, once.

    Of an input class every field is, unless its annotation names an
    input class (the events of a SynParams, the inh of a PairSource): a
    field without a number in its annotation too (epsg_tau: tuple), so
    that none is left out because of how it is annotated. Of any other
    dataclass (a cell, with its model_type) those annotated as numbers.
    The other fields come with the input classes that they are to hold.
    """
    hints = _hints(cls)
    every = id(cls) in _HELD_IDS
    numeric, others = [], []
    for f in dataclasses.fields(cls):
        hint = hints.get(f.name, f.type)
        expected = _input_classes(hint)
        if expected or not (every or _is_number(hint)):
            others.append((f.name, expected))
        else:
            numeric.append(
                (f.name, _also(hint), _is_whole(hint), _is_single(hint))
            )
    found = (tuple(numeric), tuple(others))
    _NUMERIC_FIELDS[id(cls)] = (cls, found)
    return found


def plain_fields(obj: Any, name: str = "", where: str = "") -> None:
    """Raises TypeError for a number field of a dataclass that is not plain.

    The fields annotated as numbers (_is_number), as plain_arguments reads
    a function's arguments (#431), and the input objects in its other
    fields (the inh of a PairSource, the events of a SynParams). Of an
    object of an input class, the fields of every input class that its
    class is derived from.

    Args:
        obj: The object.
        name: The argument that it is, with `where`: the message is then
            about "name.field", of that function. For a function that
            reads the object: a field can be set after the object was
            made.
        where: That function. Without it the message is about the field
            of the class, and stays so (settle): for a __post_init__.
    """
    for cls in input_classes_of(obj) or (type(obj),):
        _fields_of(obj, cls, name, where)


def _fields_of(obj: Any, cls: type, name: str, where: str) -> None:
    """plain_fields for the fields that one class declares.

    A field of a class in PARTLY_USED that is nested too deep or contains
    itself passes: it is no number, so the stimulus that uses the field
    refuses it by its own check, and one that does not use it must not
    fail for it (as on `main`).
    """
    known = _NUMERIC_FIELDS.get(id(cls))
    numeric, others = known[1] if known else _fields(cls)
    for field, also, whole, single in numeric:
        value = getattr(obj, field)
        if id(type(value)) in _PLAIN_IDS or is_a(value, *also):
            continue
        try:
            _plain_field(cls, name, where, field, value, whole, single)
        except TooDeepError:
            if id(cls) not in PARTLY_USED:
                raise
    for field, expected in others:
        value = getattr(obj, field)
        if id(type(value)) in _PLAIN_IDS:
            continue
        inner = f"{name}.{field}" if where else field
        if not expected:
            held(inner, value, where or cls.__name__)
        elif is_a(value, tuple, list):
            # by tuple's or list's own __iter__, not that of a class of
            # the caller's derived from it
            read = tuple.__iter__ if is_a(value, tuple) else list.__iter__
            for at, item in enumerate(read(value)):
                _held_as(
                    f"{inner}[{at}]", item, where or cls.__name__, expected
                )
        else:
            _held_as(inner, value, where or cls.__name__, expected)


def _plain_field(
    cls: type,
    name: str,
    where: str,
    field: str,
    value: Any,
    whole: bool,
    single: bool,
) -> None:
    """only_plain for one number field, named as _fields_of's caller reads."""
    if where:
        only_plain(f"{name}.{field}", value, where, whole=whole, single=single)
        return
    try:
        only_plain(field, value, cls.__name__, whole=whole, single=single)
    except (TypeError, ValueError) as error:
        settle(error)
        raise


_MISSING = object()


def _held_as(
    name: str, obj: Any, where: str, expected: tuple[type, ...]
) -> None:
    """Checks an object in a field that is to hold one of these classes.

    An object of such a class is read as that class's (plain_fields).
    Anything else is not known to have the fields that the function
    will read: an Event where an Inhibition is due has no checked dt,
    whatever else of it was checked. So the fields that the expected
    class declares are read from it by name, each as a number. What
    holds the objects otherwise (a deque) has none of them and passes:
    the function that reads it checks what it reads (fields_read).
    """
    if id(type(obj)) not in _HELD_IDS:
        # of a class of the caller's (or a view of one): not read here.
        # What uses a field of it reads it then, once, and checks it
        # (view_of, fields_read)
        return
    if is_a(obj, *expected):
        plain_fields(obj, name, where)
        return
    for cls in expected:
        known = _NUMERIC_FIELDS.get(id(cls))
        numeric, _ = known[1] if known else _fields(cls)
        for field, also, whole, single in numeric:
            value = getattr(obj, field, _MISSING)
            if (
                value is _MISSING
                or id(type(value)) in _PLAIN_IDS
                or is_a(value, *also)
            ):
                continue
            only_plain(
                f"{name}.{field}", value, where, whole=whole, single=single
            )


def column(
    name: str, field: str, values: list[Any], kind: type, where: str
) -> None:
    """Raises TypeError unless one field, read from every object, is plain.

    fields_read for a list of objects of which a function has read the
    same field: `values` are what it read, and what it computes with.
    A list of nothing but `kind` (float or int itself) costs one pass
    at C speed.

    Args:
        name: What holds the objects, for the message: "events".
        field: The field.
        values: Its value in each object, in their order.
        kind: float or int: what nearly every value is.
        where: The function.
    """
    if all(map(_is, map(type, values), itertools.repeat(kind))):
        return
    for i, value in enumerate(values):
        only_plain(
            f"{name}[{i}].{field}",
            value,
            where,
            whole=kind is int,  # a compartment: the advice is int(...)
            single=True,
        )


def fields_read(
    obj: Any,
    fields: tuple[str, ...],
    name: str,
    where: str = "",
    like: type | None = None,
) -> tuple[Any, ...]:
    """Reads fields of an object once; returns them, checked as plain.

    The rule for every function that computes with fields of an object it
    was handed: read once, check, compute with what was checked. It reads
    exactly the fields it uses, by name, whatever the object's class is
    and whatever was checked before, and it computes with the values
    returned here, not with a second reading: a class derived from Event
    can add a dt, a property of such a class can give another value each
    time, and what holds the events may be a deque, which no check at the
    function's entry walks.

    Args:
        obj: The object.
        fields: The names of the fields that are read as numbers.
        name: What the object is, for the message: "events[0]", "inh".
        where: The function, if no wrapper names it.
        like: The input class that declares these fields (Event for
            something like an event): its annotations say which is a
            whole number and which is one number, for the advice.

    Returns:
        The values, in the order of `fields`.

    Raises:
        TypeError: For a value that is no plain number (only_plain).
    """
    values = tuple([getattr(obj, field) for field in fields])
    for field, value in zip(fields, values, strict=True):
        kind = type(value)
        if kind is not float and kind is not int:
            whole, single = _field_kind(like, field)
            only_plain(
                f"{name}.{field}", value, where, whole=whole, single=single
            )
    return values


def _field_kind(like: type | None, field: str) -> tuple[bool, bool]:
    """Whether a field of an input class is whole, and is one number."""
    if like is not None:
        known = _NUMERIC_FIELDS.get(id(like))
        numeric, _ = known[1] if known else _fields(like)
        for name, _, whole, single in numeric:
            if name == field:
                return whole, single
    return False, False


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
    if generator and is_a(value, *_SEEDS):
        return
    only_plain(name, value, where, whole=True)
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
            only_plain(name, value, _where, single=True)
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
    only_plain(name, value, where, whole=True, single=True)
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


def as_arrays(*values: Any) -> tuple[Any, ...]:
    """Returns the values, each list or tuple of numbers as a NumPy array.

    For a function that checks long tables and then computes with them:
    every check and NumPy itself would make an array of a list again. It
    is np.asarray's array, the one NumPy would make. The values come back
    as they were given if one of them is no rectangle of whole or real
    numbers: the checks then say so of what the caller gave.
    """
    out = []
    for value in values:
        if type(value) is list or type(value) is tuple:
            try:
                made = np.asarray(value)
            except (ValueError, TypeError, OverflowError):  # ragged, 10**400
                return values
            if made.dtype.kind not in "fiu":
                return values
            out.append(made)
        else:
            out.append(value)
    return tuple(out)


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
