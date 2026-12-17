"""Checks of single arguments, each naming the one at fault (#281)."""

import math
import numbers
from typing import Any

import numpy as np


def check_finite(**values: float | None) -> None:
    """Raises ValueError unless every value is finite (None is skipped).

    The message names the argument, which the solver's own errors don't.
    """
    for name, value in values.items():
        if value is not None and not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value!r}")


def check_all_finite(name: str, values: Any) -> None:
    """Raises ValueError unless every one of a sequence is finite."""
    for value in np.ravel(values):
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite, got {float(value)!r}")


def check_finite_or_inf(**values: float | None) -> None:
    """Raises ValueError for nan and -inf, where +inf has a meaning."""
    for name, value in values.items():
        if value is not None and not value > -math.inf:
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
