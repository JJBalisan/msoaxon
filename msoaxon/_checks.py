"""Checks of single arguments, each naming the one at fault (#281)."""

import array
import collections
import dataclasses
import decimal
import fractions
import functools
import inspect
import itertools
import math
import numbers
import operator
import os
import reprlib
import signal
import sys
import threading
import types
import typing
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from msoaxon import _removed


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


def from_handler(error: BaseException) -> bool:
    """Whether `error` came out of a signal handler.

    One rule for every error that msoaxon catches (#646). A signal's
    handler can raise an error of any class with any text while msoaxon
    works, also one of msoaxon's own that it saved from an earlier call.
    Such an error is the caller's, and goes back as it is.

    Python calls a handler with the signal's number and the frame that it
    interrupted, and the error then leaves the handler into that frame. So
    the error is a handler's if a function in its traceback holds, as two
    arguments side by side (also in *args), the number of a signal and the
    frame of an entry further out in the same traceback. How the handler
    is made does not matter: a method, a partial, a decorated function, an
    object. Handlers run in the main thread only: in any other thread the
    answer is no. Functions of msoaxon itself are not looked at.

    A false no, and the error is then read as before: a handler written in
    C, one that rebinds or deletes one of the two arguments before it
    raises, one that takes them by keyword only or in another order, and
    an error that a handler raised and another thread reads. A false yes
    needs a function of the caller's that is given a signal's number and
    then a frame that the error later passes, as a handler is.
    """
    if threading.current_thread() is not threading.main_thread():
        return False
    left: list[Any] = []  # the frames further out
    step = error.__traceback__
    while step is not None:
        frame = step.tb_frame
        step = step.tb_next
        code = frame.f_code
        name = frame.f_globals.get("__name__")
        if (
            left
            # a handler takes two arguments or more, or *args
            and (code.co_argcount > 1 or code.co_flags & inspect.CO_VARARGS)
            and not (isinstance(name, str) and internal(name))
        ):
            held = frame.f_locals
            names = code.co_varnames
            given = [held.get(name) for name in names[: code.co_argcount]]
            if code.co_flags & inspect.CO_VARARGS:
                more = held.get(
                    names[code.co_argcount + code.co_kwonlyargcount]
                )
                if type(more) is tuple:
                    given += more
            for number, there in zip(given, given[1:], strict=False):
                if (
                    type(there) is types.FrameType
                    and isinstance(number, int)
                    and type(number) is not bool  # True is 1
                    and any(there is outer for outer in left)
                    and number in signal.valid_signals()
                ):
                    return True
        left.append(frame)
    return False


def let_handlers_pass() -> None:
    """Raises the error being handled again if a signal handler raised it.

    The first line of every `except` of msoaxon (tests/
    test_handler_places.py looks): before the error is read, changed,
    replaced, swallowed or taken for a reason to try again.
    """
    error = sys.exception()
    if error is not None and from_handler(error):
        raise  # noqa: PLE0704  (the caller's, as it is)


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

    In the sentence that a function without further keywords gives too
    (_removed.keyword), which names the migration guide (#550).
    What is no mapping passes: it is the caller's to check.

    Raises:
        TypeError: If "mode" is one of them, whatever its value (#321).
    """
    if isinstance(given, Mapping) and "mode" in given:
        raise TypeError(_removed.cell_keyword("mode"))


def no_mode(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Refuses 1.x's mode= in fn's keywords (refuse_mode).

    fn's own signature has no mode, so it is one of its keywords only here.
    Also True or False for a number of fn's (plain_arguments): the models have
    this one wrapper, and their warnings count its frame. A keyword that
    2.0.0 renamed is refused with its new name (_removed.KEYWORDS); any
    other refusal of a keyword stays Python's.
    """
    found = numeric_arguments(fn)
    # what a caller's **kw can hand on: not the model's leading arguments
    FORWARDED.update(
        name
        for name, p in inspect.signature(fn).parameters.items()
        if p.default is not p.empty
    )
    names = taken(fn)

    @functools.wraps(fn)
    def checked(*args: Any, **kw: Any) -> Any:
        refuse_mode(kw)
        plain_arguments(found, args, kw)
        args, kw = doubles(found, args, kw)
        try:
            return fn(*args, **kw)
        except TypeError as error:
            let_handlers_pass()
            better = _renamed(error, checked, kw, names)
            if better is None:
                name_caller(error, found)
                raise
            raise better from None
        except ValueError as error:
            let_handlers_pass()
            name_caller(error, found)
            raise

    checked.msoaxon_numbers = found  # type: ignore[attr-defined]
    return checked


# What most arguments of most calls are: a value of one of these types is
# plain, so the checks below pass it without a look
# NumPy's whole and real scalar types, as the type objects themselves: a
# class of the caller's that calls itself numpy.float64 is none of them. Not
# a time span, which is an integer to NumPy.
# NumPy's own scalar classes, each by its name in numpy: never read from
# numpy.sctypeDict, a registry that a caller can add a class to. Some
# names are one class on one machine and two on another (intc and int32)
_NUMPY_SCALARS = tuple(
    {
        *(np.bool_, np.int8, np.int16, np.int32, np.int64),
        *(np.uint8, np.uint16, np.uint32, np.uint64),
        *(np.byte, np.short, np.intc, np.long, np.longlong, np.intp),
        *(np.ubyte, np.ushort, np.uintc, np.ulong, np.ulonglong, np.uintp),
        *(np.float16, np.float32, np.float64, np.longdouble),
        *(np.complex64, np.complex128, np.clongdouble),
        *(np.str_, np.bytes_, np.void, np.datetime64, np.timedelta64),
    }
)
_NUMPY = frozenset(
    kind
    for kind in _NUMPY_SCALARS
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
    id(kind) for kind in _NUMPY_SCALARS if kind is not np.void
)
_NUMPY_COMPLEX = frozenset(
    id(kind) for kind in _NUMPY_SCALARS if issubclass(kind, np.complexfloating)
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

    For the objects that hold numbers the rule is: an object of one of
    msoaxon's input classes themselves is checked where it is an argument
    and again where its fields are read (fields_read); an object of a
    class of the caller's (derived from one, or only like one) is not
    read by any check, and is used as in 1.x (is_input).
    tests/test_field_reads.py lists every read.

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
        let_handlers_pass()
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
        let_handlers_pass()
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
        let_handlers_pass()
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
    """

    where: str
    names: tuple[str, ...]
    numeric: frozenset[str]
    takes: frozenset[str] = frozenset()
    open: bool = False
    also: Mapping[str, tuple[type, ...]] = types.MappingProxyType({})
    whole: frozenset[str] = frozenset()
    single: frozenset[str] = frozenset()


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
    names = numbers.names
    plain = _PLAIN_IDS
    for at, value in enumerate(args):
        if id(type(value)) not in plain and at < len(names):
            _argument(numbers, names[at], value)
    for name, value in kw.items():
        if id(type(value)) not in plain:
            _argument(numbers, name, value)


def _argument(numbers: Numbers, name: str, value: Any) -> None:
    """plain_arguments for one argument whose type is not in PLAIN.

    A number of the function, or of what its **kw hands on (HANDED_ON),
    must be plain. Anything else is looked at for an input object (an
    Event, a Relative, a list of events): its numbers may have been set
    after it was made, and the function computes with them (held).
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
        held(
            _name_of(type(value)) if name == "self" else name,
            value,
            numbers.where,
        )
        return
    if not is_a(value, *also):
        only_plain(name, value, numbers.where, whole=whole, single=single)
    else:  # a Relative as the criterion
        held(name, value, numbers.where)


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


def is_input(value: Any) -> bool:
    """Whether value is an object of one of the input classes themselves.

    An Event, an Inhibition, a Relative, a PairSource, a Fixed or a
    SynParams: only these are read and checked. An object of a class of
    the caller's own, derived from one of them or only like one, is not:
    it is used as in 1.x.
    """
    return id(type(value)) in _HELD_IDS


# What is refused by name as a syn or an inh: an object whose class is,
# itself, one of these kinds of Python's and NumPy's own. An object of
# such a class can hold no attribute (tests/test_unusual_inputs_fifteenth
# sets one on each) and none of the fields can be read through it, so it
# never ran in 1.x but as a false value. A class derived from one of them
# is a class of the caller's, and so is every other class: a function, a
# partial, a module and a class can be given the fields, a bound method
# hands out its function's, and a __getattr__ can supply them. No
# iterator is here but a generator: Python has many kinds of them
_NO_OBJECT = (
    *(bool, int, float, complex, decimal.Decimal, fractions.Fraction),
    *(str, bytes, bytearray, memoryview),
    *(list, tuple, dict, set, frozenset, collections.deque, array.array),
    *(range, slice, type({}.keys()), type({}.values()), type({}.items())),
    *(types.BuiltinFunctionType, object),
    *(np.ndarray, types.GeneratorType),
    *_NUMPY_SCALARS,
)
_NO_OBJECT_IDS = frozenset(id(kind) for kind in _NO_OBJECT)


def callers_own(value: Any) -> bool:
    """Whether value is used as an object of a class of the caller's own.

    Everything is such an object, but: None; an object of one of the
    six input classes themselves (_HELD_IDS: an Event, a Fixed, an
    Inhibition, a PairSource, a Relative, a SynParams), which the caller
    handles when it is the class that is expected and refuses by name
    when it is given in the wrong role (an Event as the inh); and an
    object whose class is itself one of _NO_OBJECT, the kinds of
    Python's and NumPy's own whose objects can hold no attribute
    (docs/port.md has the list): a number of any kind, text and bytes, a
    list, a tuple, a dict, a set, a deque, an array, a range, a built-in
    function or built-in method ([].append), a bare object() and a
    generator. A bound method of a Python-defined function is none of
    them: it follows 1.x's behaviour.

    Told by type(value) alone: nothing of the object is asked, so no
    code of the caller's runs before 1.x's own first read (no property,
    no __getattr__, no __dict__ of its own). What a class says of itself
    (its name, its module) is not asked either.
    """
    key = id(type(value))
    return not (value is None or key in _HELD_IDS or key in _NO_OBJECT_IDS)


def held(name: str, value: Any, where: str, _deep: int = 2) -> None:
    """Raises TypeError for a number that is not plain in an input object.

    For an argument that is an Event, an Inhibition, a Relative, a
    PairSource or a SynParams of the class itself, or a list or tuple of
    them (of lists of them too: the event lists of a trial). Anything
    else passes unread, an object of a class derived from one of them
    too (is_input).
    """
    kind = type(value)
    if kind is list or kind is tuple:
        if _deep and not _PLAIN_IDS.issuperset(map(id, map(type, value))):
            for at, item in enumerate(value):
                if id(type(item)) not in _PLAIN_IDS:
                    held(f"{name}[{at}]", item, where, _deep - 1)
    elif id(kind) in _HELD_IDS:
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
        "syn.syn_freq": "freq",
        "syn.gE": "g_e",
        "syn.random_in": "random_in",
    },
}


def name_caller(error: Exception, numbers: Numbers) -> None:
    """Puts the function the caller used into an error about an argument.

    For an error as it passes a public function: its end becomes
    " (name of numbers.where())", if the name is an argument of that
    function, or one that its **kw hands on (FORWARDED). The error is one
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
    if not (base in takes or (numbers.open and base in FORWARDED)):
        return
    error.args = (text + _of(name, numbers.where),)
    error.msoaxon_fault = found  # type: ignore[attr-defined]


# NumPy's real scalar classes that are not a double. Python's arithmetic
# with one stays in its type: 5.0 + np.float16(0.1) is a float16
_NOT_DOUBLE = frozenset(
    id(kind)
    for kind in _NUMPY
    if issubclass(kind, np.floating) and kind is not np.float64
)
_ARRAY_ID = id(np.ndarray)
_MAY_NOT_BE_DOUBLE = _NOT_DOUBLE | {_ARRAY_ID}


def double(value: Any) -> Any:
    """Returns a real NumPy scalar that is not a double as a float.

    The number that was given, exactly (a longdouble: the nearest
    double), so that what is computed with it is computed in double
    precision. Also for a 0-d array of such a type. Anything else is
    returned as it is, and so is nan or inf: a refusal shows what was
    given.
    """
    key = id(type(value))
    if key in _NOT_DOUBLE or (
        key == _ARRAY_ID
        and value.ndim == 0
        and id(value.dtype.type) in _NOT_DOUBLE
    ):
        number = float(value)
        return number if math.isfinite(number) else value
    return value


def doubles(
    numbers: Numbers, args: Sequence[Any], kw: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    """Returns a call's arguments with its real numbers as doubles.

    A delay given as np.float16(0.1) was added to an onset in its own
    type, so a search ran at another delay than the one given. Every
    number of the function that is not whole by its annotation, and
    every such number that its **kw hands on, goes through double().
    A usual call has no such value and gets its arguments back as they
    are, for one look at each type.

    Args:
        numbers: The function's numbers (numeric_arguments).
        args: The call's positional arguments.
        kw: Its keywords.
    """
    seen = _MAY_NOT_BE_DOUBLE
    if seen.isdisjoint(map(id, map(type, args))) and (
        not kw or seen.isdisjoint(map(id, map(type, kw.values())))
    ):
        return args, kw
    names = numbers.names
    real = numbers.numeric - numbers.whole
    handed = numbers.open
    takes = numbers.takes
    return (
        tuple(
            double(value) if at < len(names) and names[at] in real else value
            for at, value in enumerate(args)
        ),
        {
            name: double(value)
            if name in real
            or (
                handed
                and name in HANDED_ON
                and name not in takes
                and name not in _HANDED_WHOLE
            )
            else value
            for name, value in kw.items()
        },
    )


def taken(fn: Callable[..., Any]) -> frozenset[str] | None:
    """The names fn takes by keyword; None if it takes any (a **kw)."""
    parameters = inspect.signature(fn).parameters.values()
    if any(p.kind is p.VAR_KEYWORD for p in parameters):
        return None
    return frozenset(
        p.name
        for p in parameters
        if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
    )


def refused(kw: Mapping[Any, Any], names: frozenset[str] | None) -> str | None:
    """The keyword of kw that Python refuses first, if the keys show it.

    Python refuses the first key that the function does not take. Only a
    plain str is looked at: its type is tested first, and then it is looked
    up in `names` (taken), which holds msoaxon's own, so no method of a
    caller's key runs here. A key of another type ends the pass with None:
    whether Python takes it cannot be known without its methods.
    """
    if names is None:
        return None
    for key in kw:
        if type(key) is not str:
            return None
        if key not in names:
            return key
    return None


def _renamed(
    error: TypeError,
    fn: Callable[..., Any],
    kw: Mapping[Any, Any],
    names: frozenset[str] | None,
) -> TypeError | None:
    """The error for a keyword of fn that 2.0.0 renamed, or None.

    Only such a keyword changes what fn says (_removed.KEYWORDS): the
    refusal of any other one stays Python's. Which keyword was refused is
    read from the call's own keys (refused), never from the error's text
    (#525): a key that is no plain str can put any name there. The text
    only has to agree, so that the error is the refusal of that keyword.

    Args:
        error: A TypeError caught around the call of fn.
        fn: The wrapper called.
        kw: The call's keywords.
        names: The names fn takes by keyword (taken).
    """
    name = refused(kw, names)
    if name is None:
        return None
    # here, after the error: _keywords imports this module
    from msoaxon import _keywords  # noqa: PLC0415

    if _removed.keyword(fn, name) is None:
        return None
    return _keywords.explain(error, fn, given=name)


def renamed(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Makes fn give the new name for a keyword that 2.0.0 renamed.

    For a public function that has no other wrapper and needs none:
    nothing else about it changes.
    """
    names = taken(fn)

    @functools.wraps(fn)
    def named(*args: Any, **kw: Any) -> Any:
        try:
            return fn(*args, **kw)
        except TypeError as error:
            let_handlers_pass()
            better = _renamed(error, named, kw, names)
            if better is None:
                raise
            raise better from None

    return named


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
    names = taken(fn)

    @functools.wraps(fn)
    def checked(*args: Any, **kw: Any) -> Any:
        plain_arguments(looked, args, kw)
        args, kw = doubles(looked, args, kw)
        try:
            return fn(*args, **kw)
        except TypeError as error:
            let_handlers_pass()
            better = _renamed(error, checked, kw, names)
            if better is None:
                name_caller(error, found)
                raise
            raise better from None
        except ValueError as error:
            let_handlers_pass()
            name_caller(error, found)
            raise

    @functools.wraps(fn)
    def checked_own(*args: Any, **kw: Any) -> Any:
        # a source's call: (self, delay, amp), two floats in nearly every
        # call of a search, which are plain without a further look
        if not (
            len(args) == 3
            and type(args[1]) is float
            and type(args[2]) is float
            and not kw
        ):
            plain_arguments(looked, args[1:], kw)
            rest, kw = doubles(looked, args[1:], kw)
            args = (*args[:1], *rest)
        try:
            return fn(*args, **kw)
        except (TypeError, ValueError) as error:
            let_handlers_pass()
            name_caller(error, found)
            raise

    made = checked_own if own else checked
    made.msoaxon_numbers = found  # type: ignore[attr-defined]
    return made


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

    An object of it, the class itself, is then read wherever it is an
    argument (held). An object of a class derived from it is not: it is
    used as in 1.x (docs/port.md).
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
    object of an input class itself: one of a class derived from it is
    not read (is_input).

    Args:
        obj: The object.
        name: The argument that it is, with `where`: the message is then
            about "name.field", of that function. For a function that
            reads the object: a field can be set after the object was
            made.
        where: That function. Without it the message is about the field
            of the class, and stays so (settle): for a __post_init__.
    """
    _fields_of(obj, type(obj), name, where)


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
            let_handlers_pass()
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
        let_handlers_pass()
        settle(error)
        raise


_MISSING = object()


def _held_as(
    name: str, obj: Any, where: str, expected: tuple[type, ...]
) -> None:
    """Checks an object in a field that is to hold one of these classes.

    An object of such a class itself is read as that class's
    (plain_fields). An object of another input class is not known to
    have the fields that the function will read: an Event where an
    Inhibition is due has no checked dt, whatever else of it was checked.
    So the fields that the expected class declares are read from it by
    name, each as a number. Anything else passes unread: an object of a
    class of the caller's is used as in 1.x, and what holds the objects
    otherwise (a deque) is read by the function that uses it.
    """
    kind = type(obj)
    if any(kind is cls for cls in expected):
        plain_fields(obj, name, where)
        return
    if id(kind) not in _HELD_IDS:
        return  # of a class of the caller's, or no input object: unread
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


def fields_read(
    obj: Any,
    fields: tuple[str, ...],
    name: str,
    where: str = "",
    like: type | None = None,
) -> tuple[Any, ...]:
    """Reads fields of an object once; returns them, checked as plain.

    For a function that computes with fields of an object of one of
    msoaxon's own input classes, the class itself: the object was checked
    whole where the call was entered, but a source of the caller's that a
    search calls may have set a field since, and what holds the events
    may be a deque, which no check at the entry walks. So the fields that
    are used are read here, checked, and computed with as returned.

    Not for an object of a class of the caller's (derived from an input
    class, or only like one): that is read where and as often as 1.x
    read it, and is not checked (docs/port.md).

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
    fields_checked(fields, values, name, where, like)
    return values


# For multi's Membrane and Morphology (#487; multi itself can hold no
# new constant, _watch reads them all). The fields that are one number
BUNDLE_NUMBERS = (
    *("v0", "na_act_vhalf", "na_act_k", "ih_vhalf", "rate", "ih_rate"),
    "n",
)
# what marks msoaxon's own checked copy of one (multi._read_once)
BUNDLE_READ = object()
# what msoaxon keeps on such an object, and a copy or a pickle does not
BUNDLE_NOT_KEPT = ("_known_contents", "_read", "_of")
# the fields that are checked part by part: the depth of what a part
# holds is counted from the part (multi._snapshot, _check_fits)
BUNDLE_PARTS = ("fits", "y0_gates")


class Unmade:
    """A sparse pattern that scipy refused to make again of its arrays.

    What multi._own_pattern gives in its place: the field's check
    refuses it by name, with scipy's reason.
    """

    def __init__(self, error: Exception) -> None:
        self.error = error


def own_tuple(kind: type) -> bool:
    """Whether kind is one of msoaxon's own named tuples (own), by itself."""
    return id(kind) in _OWN_IDS and issubclass(kind, tuple)


@classmethod
def of(cls: type, obj: Any) -> Any:  # noqa: D417  (cls is no argument)
    """Makes an object of this class from one of a class of your own.

    For an object of a derived class, or of any class with the same
    fields (a dataclass, a named tuple). Each field is read once, by its
    name, and checked as the constructor checks it. What is made has
    msoaxon's own class, also where this is called on a derived class, so
    a call reads and checks it as such. An object that is not converted
    is used as before (docs/port.md).

    Events and an Inhibition inside are converted too, the events into a
    tuple, and a list or an array is copied. Only the fields are taken: a
    method of your class, such as a __call__, is not.

    Args:
        obj: The object. One of this class itself is returned as it is,
            with what it holds.

    Returns:
        The object. A field that obj does not have has its default.

    Raises:
        TypeError: If obj lacks a field that has no default, or has none
            of the fields, or is of another of the classes that have this
            method, or is itself a class.
        Exception: What the constructor raises for a field.
    """
    return _converted(_convertible(cls), obj)


def _convertible(kind: type) -> Any:
    """Returns the class with `of` that kind is or is derived from, or None.

    The nine classes whose objects a function takes and reads (#493) each
    have the line `of = _checks.of`, the one object that is looked for.
    """
    for base in _mro(kind):
        if _dict_of(base).get("of") is of:
            return base
    return None


def _is_there(obj: Any, name: str) -> bool:
    """Whether obj has an attribute that failed with an AttributeError.

    A slot that is not set is a missing field.
    """
    static = inspect.getattr_static(obj, name, _MISSING)
    return static is not _MISSING and not is_a(
        static, types.MemberDescriptorType
    )


def field_1x(cls: type, obj: Any, field: str) -> Any:
    """Reads a field from an object of a class of the caller's, once.

    An object that has the field only under the name it had before 2.0.0
    (_removed.RENAMED_FIELDS) is refused: its value would be lost in
    silence. A class derived from cls has every new name from cls, so what
    counts is what the classes derived from it define. That is read from
    the classes; the old name is asked of the object only when it lacks
    the new one.

    Args:
        cls: msoaxon's own class that has the field.
        obj: The object.
        field: The field's name.

    Raises:
        TypeError: For an object with only the old name.
        AttributeError: For an object with neither.
    """
    old = None
    for name, new in _removed.old_fields(cls.__name__).items():
        if new == field:
            old = name
    if old is None:
        return getattr(obj, field)
    if is_a(obj, cls):
        kinds = _mro(type(obj))
        above = [_dict_of(kind) for kind in kinds[: kinds.index(cls)]]
        lost = any(old in d for d in above) and not any(
            field in d for d in above
        )
        if not lost:
            return getattr(obj, field)
    else:
        try:
            return getattr(obj, field)
        except AttributeError:
            let_handlers_pass()
            try:
                getattr(obj, old)
            except AttributeError:
                let_handlers_pass()
                if not _is_there(obj, old):
                    old = None
            except Exception:  # noqa: BLE001, S110  (it is there, and fails)
                let_handlers_pass()
                pass
            if old is None:
                raise
    raise TypeError(
        f"{_class_name(type(obj))} has the field {old!r}. "
        f"{_removed.renamed_field(cls.__name__, old)}"
    )


def _converted(cls: type, obj: Any) -> Any:
    """Returns what of() makes, for one of msoaxon's own classes."""
    if type(obj) is cls:
        return obj
    name = cls.__name__
    if is_a(obj, type):  # its attributes are the defaults of its fields
        raise TypeError(
            f"{name}.of() needs an object, got the class "
            f"{_class_name(obj)}. Give an object of that class"
        )
    if not is_a(obj, cls) and _convertible(type(obj)):
        # they share names of fields: the others would be lost in silence
        raise TypeError(
            f"{name}.of() takes an object with the fields of {name}, got "
            f"{shown(obj)}"
        )
    known = _NUMERIC_FIELDS.get(id(cls))
    _, others = known[1] if known else _fields(cls)
    inputs = {field: kinds[0] for field, kinds in others if kinds}
    values, missing = {}, []
    for f in dataclasses.fields(cls):
        try:
            value = field_1x(cls, obj, f.name)
        except AttributeError:
            let_handlers_pass()
            if _is_there(obj, f.name):
                raise  # the field is there: an error of its property
            if f.default is dataclasses.MISSING:
                missing.append(f.name)
            continue
        if f.name in inputs:
            value = _converted_field(name, f.name, inputs[f.name], value)
        values[f.name] = _apart(value)
    if not values:
        fields = ", ".join(f.name for f in dataclasses.fields(cls))
        raise TypeError(
            f"{name}.of() needs an object with the fields of {name} "
            f"({fields}), got {shown(obj)}"
        )
    if missing:
        raise TypeError(
            f"{name}.of() found no field {' and no field '.join(missing)} "
            f"in {shown(obj)}"
        )
    return cls(**values)


def _converted_field(where: str, field: str, kind: type, value: Any) -> Any:
    """Converts what a field holds: the events, or one Inhibition or None.

    An event that is given twice is read once, and is one object again.
    """
    if field != "events":
        return None if value is None else _converted(kind, value)
    try:
        items = iter(value)
    except TypeError as error:
        let_handlers_pass()
        raise TypeError(
            f"events must be a list or a tuple of events, got {shown(value)} "
            f"(events of {where}.of())"
        ) from error
    items = tuple(items)
    made: dict[int, Any] = {}
    for i, item in enumerate(items):
        if id(item) not in made:
            try:
                made[id(item)] = _converted(kind, item)
            except Exception as error:
                let_handlers_pass()
                error.add_note(f"(events[{i}] of {where}.of())")
                raise
    return tuple(made[id(item)] for item in items)


def _apart(value: Any, deep: int = 2) -> Any:
    """Returns value, or a copy of a list or an array, inside a tuple too.

    So that a later change of the caller's does not reach the new object.
    No field that is taken is nested deeper than `deep` (PairSource.pre).
    """
    kind = type(value)
    if kind is np.ndarray:
        return value.copy()
    if deep and (kind is list or kind is tuple):
        items = [_apart(item, deep - 1) for item in value]
        if kind is list:
            return items
        if any(a is not b for a, b in zip(items, value, strict=True)):
            return tuple(items)
    return value


def own_copy(obj: Any) -> Any:
    """Returns msoaxon's own copy of an object of an input class itself.

    Its fields as they are at this moment, read once, in a new object of
    the same class that the caller cannot reach. What checks it and what
    computes with it afterwards read the copy, so nothing that the
    caller's code does to its own object in between (a property of
    another object, a source that a search calls) is computed with.
    Nothing is checked here, and what the fields hold (events, an
    Inhibition, a morphology) is not copied.

    Only for an object of msoaxon's own class: one of a class of the
    caller's is never copied (it is read as in 1.x).
    """
    own = object.__new__(type(obj))
    own.__dict__.update(obj.__dict__)
    return own


def fields_checked(
    fields: tuple[str, ...],
    values: tuple[Any, ...],
    name: str,
    where: str = "",
    like: type | None = None,
) -> None:
    """Checks as plain the values that were read from fields of an object.

    The check of fields_read, for a function that has read the fields
    into locals itself (once): it checks the locals, and the function
    computes with them. The object is not read here.

    Raises:
        TypeError: For a value that is no plain number (only_plain).
    """
    for field, value in zip(fields, values, strict=True):
        kind = type(value)
        if kind is not float and kind is not int:
            whole, single = _field_kind(like, field)
            only_plain(
                f"{name}.{field}", value, where, whole=whole, single=single
            )


def _field_kind(like: type | None, field: str) -> tuple[bool, bool]:
    """Whether a field of an input class is whole, and is one number."""
    if like is not None:
        known = _NUMERIC_FIELDS.get(id(like))
        numeric, _ = known[1] if known else _fields(like)
        for name, _, whole, single in numeric:
            if name == field:
                return whole, single
    return False, False


# --- as in 1.x -------------------------------------------------------------
# For the numbers of an object of a class of the caller's (derived from an
# input class, or only like one): 2.0 uses such an object as 1.x did, so
# these are 1.x's checks, statement for statement, without only_plain.
# Nothing else may call them.


def number_1x(**values: Any) -> None:
    """check_number as in 1.x: for a value of a caller's own object."""
    for name, value in values.items():
        try:
            held = scalar(value)
            if isinstance(held, str | bytes):
                raise TypeError
            if not isinstance(held, np.ndarray):
                float(held)
        except OverflowError:  # an int past any float: a number
            let_handlers_pass()
            pass
        except TypeError:
            let_handlers_pass()
            raise ValueError(
                f"{name} must be a number, got {value!r}"
            ) from None


def finite_1x(**values: Any) -> None:
    """check_finite as in 1.x: for a value of a caller's own object."""
    for name, value in values.items():
        if value is None:
            continue
        number_1x(**{name: value})
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")


def all_finite_1x(name: str, values: Any) -> None:
    """check_all_finite as in 1.x: for values of a caller's own object."""
    for value in np.ravel(values):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {float(value)!r}")


def whole_1x(name: str, value: Any) -> int:
    """Returns what whole returned in 1.x: for a caller's own object."""
    if type(value) is int:
        return value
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


def count_1x(name: str, value: Any, least: int = 1) -> int:
    """Returns what count returned in 1.x: for a caller's own object."""
    number = whole_1x(name, value)
    if number < least:
        raise ValueError(f"{name} must be >= {least}, got {value!r}")
    return number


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
        let_handlers_pass()
        pass
    except TypeError:
        let_handlers_pass()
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


def default_rng(seed: Any) -> np.random.Generator:
    """np.random.default_rng(seed), with a RandomState on every NumPy.

    NumPy takes a RandomState there from 2.2.0 and makes a Generator over
    the RandomState's own bit generator. NumPy 2.0 and 2.1 raise a
    TypeError ("SeedSequence expects int or sequence of ints for entropy
    not RandomState(MT19937)"); for them this makes the same Generator.
    """
    try:
        return np.random.default_rng(seed)
    except TypeError:
        let_handlers_pass()
        if isinstance(seed, np.random.RandomState):
            return np.random.Generator(seed._bit_generator)
        raise


def check_seed(
    name: str, value: Any, where: str = "", generator: bool = True
) -> Any:
    """Returns a seed as NumPy takes it: 3 for 3.0, any other as it is.

    A whole float is the whole number, as for SynParams.random_in (#550).

    `generator` is False where neither a Generator nor a SeedSequence is a
    seed (batch, which makes its own SeedSequence of it): the message then
    offers neither.

    NumPy's own message ("expected non-negative integer") does not say which
    argument. Anything it takes but a negative integer (None, a Generator,
    a SeedSequence, a sequence of integers) is left to it.

    Raises:
        TypeError: For what is no plain number (only_plain), and for a
            float that is not whole.
        ValueError: For a number below 0.
    """
    if generator and is_a(value, *_SEEDS):
        return value
    only_plain(name, value, where, whole=True)
    seed, held = value, scalar(value)
    if isinstance(held, float | np.floating) and held.is_integer():
        seed = held = int(held)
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
            f"{name} must be {taken}, got {value!r}: a float must be whole",
            name,
            where,
        )
    if isinstance(held, int | np.integer) and held < 0:
        raise fault(
            ValueError, f"{name} must be >= 0, got {value!r}", name, where
        )
    return seed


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
            let_handlers_pass()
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
                let_handlers_pass()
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


def starts_in_run(t_ms: float, t_end_ms: float) -> bool:
    """Whether an input that starts at t_ms starts within the run.

    The run lasts from 0 to t_end_ms, the end excluded: the one rule
    for an Event's onset (synaptic.check_events), for the second EPSG
    of a plain pair and for a sweep's (#459).
    """
    return 0 <= t_ms < t_end_ms
