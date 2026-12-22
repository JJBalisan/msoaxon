"""Checks of single arguments, each naming the one at fault (#281)."""

import functools
import math
import numbers
import os
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np


def scalar(value: Any) -> Any:
    """Returns what a 0-d array holds, and anything else as it is."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return value.item()
    return value


def internal(module: str) -> bool:
    """Returns whether a module name is msoaxon's own."""
    return module == "msoaxon" or module.startswith("msoaxon.")


def check_whole_run(
    fn: str, kw: Mapping[str, Any], t: np.ndarray, t_end: float
) -> None:
    """Refuses a run that its stop_on_spike ended before t_end (#323).

    A function that reads a whole run takes stop_on_spike only so that a
    run may stop on a spike that would make its result meaningless: one
    that stopped gives no result, rather than a wrong one, as 1.x's
    model_kw={"stop_on_spike": ...} silently did.

    Args:
        fn: The public function, for the message.
        kw: The run's keywords; their stop_on_spike, if any, is named.
        t: The run's times.
        t_end: When the run should have ended [ms].

    Raises:
        ValueError: If kw has a stop_on_spike and t ends before t_end.
    """
    stop = kw.get("stop_on_spike")
    if stop is not None and t[-1] < t_end:
        raise ValueError(
            f"{fn}: stop_on_spike={stop!r} stopped the run at "
            f"{float(t[-1]):g} ms, before its end at {float(t_end):g} ms, "
            "so it has no result; leave stop_on_spike out or raise it"
        )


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
    """

    @functools.wraps(fn)
    def checked(*args: Any, **kw: Any) -> Any:
        refuse_mode(kw)
        return fn(*args, **kw)

    return checked


def check_number(**values: Any) -> None:
    """Raises ValueError for a value that is not a number, such as "4000".

    Comparing one raises a TypeError that does not name the argument. A 0-d
    array is what it holds. Any other array passes: its elements are the
    caller's to check.
    """
    for name, value in values.items():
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
    """Raises ValueError unless every one of a sequence is finite."""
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
    """
    if type(value) is int:
        return value
    number = (
        value.item()
        if np.shape(value) == () and hasattr(value, "item")
        else value
    )
    if not isinstance(number, numbers.Real) or number % 1 != 0:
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
    """Raises ValueError for a value below 0 or nan (None is skipped)."""
    for name, value in values.items():
        if value is not None and not value >= 0:
            raise ValueError(f"{name} must be >= 0, got {value!r}")


def check_increasing(name: str, values: Any) -> None:
    """Raises ValueError for an empty, 2-D or anywhere falling sequence.

    Interpolation over a falling one gives wrong numbers, not an error.
    A nan passes, as it compares false: see check_finite_increasing.
    Repeated values pass: the solver repeats a time where it restarts.
    """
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
    array = np.asarray(values, float)
    check_all_finite(name, array[~np.isfinite(array)])
    check_increasing(name, array)


def check_curve(x_name: str, x: Any, y_name: str, y: Any) -> None:
    """Raises ValueError unless y has one value at each of increasing x."""
    check_finite_increasing(x_name, x)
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
    """
    check_finite_increasing("t", t)
    shape = np.shape(x)
    if len(shape) != 2 or shape[0] != len(t) or shape[1] < n:
        raise ValueError(
            f"x must be a run's state, {len(t)} times by at least {n} "
            f"columns, got shape {shape}"
        )
