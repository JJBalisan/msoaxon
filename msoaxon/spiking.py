"""Spike detection.

Ports Spiking.m and the inline counters in BinarySearch.m.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Spiking.m
(the other MATLAB files: the same address with their name)
"""

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from msoaxon import _checks

# model name -> number of columns spiking() examines; "Two" and "Mult" are
# the names Spiking.m's callers used, kept for the scripts that port them
_NCOLS = {"two": 2, "Two": 2, "multi": 45, "Mult": 45}


def _floats(
    name: str, values: Any, ndim: int, bools: bool = False
) -> np.ndarray:
    """Returns values as an array of ndim dimensions, all finite.

    True or False among them is refused, in the values as given and in
    the array that NumPy makes of them, unless `bools` says that they are
    markers, which may be bools.

    Whole numbers become float64, so that a difference of two cannot wrap
    round (uint8 10 - 2 is 8, and 2 - 10 is 248); floats keep their type.

    Raises:
        ValueError: If values are not numbers, have another number of
            dimensions or are not all finite.
    """
    if not bools:
        _checks.refuse_bool(name, values)
    try:
        array = made = np.asarray(values)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numbers, got {values!r}") from None
    if made.dtype.kind == "c":
        # before the cast, which drops the imaginary parts with a warning;
        # in markers too, where a bool is a value
        _checks.refuse_imaginary(name, made)
    try:
        if not np.issubdtype(array.dtype, np.floating):
            array = array.astype(float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be numbers, got {values!r}") from None
    if not bools and made.dtype.kind in "bO":
        # what NumPy made of a holder that was not looked into
        _checks.refuse_bool(name, made)
    elif made.dtype.kind == "O":
        _checks.refuse_imaginary(name, made)  # in markers too
    if made.dtype.kind in "mMO":
        _checks.all_finite(name, made)  # NaT: the cast made a number of it
    if array.ndim != ndim:
        raise ValueError(
            f"{name} must be {ndim}-dimensional, got shape {array.shape}"
        )
    for value in array[~np.isfinite(array)].flat:  # as check_all_finite
        raise ValueError(f"{name} must be finite, got {float(value)!r}")
    return array


@_checks.numbers_first
def spiking(x: np.ndarray, factor: float, model: str) -> np.ndarray:
    """Marks where each compartment first exceeds the soma by `factor`.

    Marks the first sample of each excursion. Faithful to Spiking.m,
    including `reset` carrying over from one column to the next rather
    than being cleared per column.

    Args:
        x: A run's state, voltages in the first columns.
        factor: The spike criterion: compartment - soma [mV].
        model: "two" for the two-compartment model (2 columns) or
            "multi" for the 45-compartment one (45 columns); "Two" and
            "Mult" are accepted as aliases, the names Spiking.m used.

    Returns:
        An array like x[:, :ncols] with 1 at each marked sample.

    Raises:
        ValueError: If `model` is not one of those names, x is not a 2-D
            array of finite numbers with that many columns, or factor is
            not finite.
    """
    if model not in _NCOLS:
        raise ValueError(
            f"model must be one of {sorted(_NCOLS)}, got {model!r}"
        )
    ncols = _NCOLS[model]
    _checks.check_finite(factor=factor)
    x = _floats("x", x, 2)
    if x.shape[1] < ncols:
        raise ValueError(
            f"x needs at least {ncols} columns for model {model!r}, got "
            f"shape {x.shape}"
        )
    diff = x[:, :ncols] - x[:, [0]]
    spikes = np.zeros_like(diff)
    reset = False
    for j in range(ncols):
        for i in range(diff.shape[0]):
            if diff[i, j] > factor and not reset:
                spikes[i, j] = 1
                reset = True
            if diff[i, j] <= 0:
                reset = False
    return spikes


def count_rising_edges(col: np.ndarray | Sequence[float]) -> int:
    """Counts 0 -> 1 transitions in a spike-marker column (Combine_all.m).

    Args:
        col: One column of spiking()'s markers.

    Returns:
        The number of rising edges.

    Raises:
        ValueError: If col is not one column of finite numbers (a 2-D
            array would be summed over its columns).
    """
    col = _floats("col", col, 1, bools=True)
    return int(np.sum((col[1:] > 0) & (col[:-1] <= 0)))


@_checks.numbers_first
def spike_indices(
    soma: np.ndarray | Sequence[float],
    axon: np.ndarray | Sequence[float],
    factor: float,
) -> list[int]:
    """Returns the sample at which each spike is counted (BinarySearch.m).

    A spike is the axon above the soma by `factor`; the counter re-arms
    once axon < soma. count_spikes is the length of this list.

    Args:
        soma: Soma voltage per sample [mV].
        axon: Axon voltage per sample [mV].
        factor: The spike criterion: axon - soma [mV].

    Returns:
        The index of each spike's first sample above the criterion.

    Raises:
        ValueError: If soma and axon are not one-dimensional, finite and
            of one length, or factor is not finite.
    """
    _checks.check_finite(factor=factor)
    soma = _floats("soma", soma, 1)
    axon = _floats("axon", axon, 1)
    if len(soma) != len(axon):
        raise ValueError(
            "soma and axon must have one length, got "
            f"{len(soma)} and {len(axon)}"
        )
    out, armed = [], True
    for i, (u1, u2) in enumerate(zip(soma, axon, strict=True)):
        if u2 - u1 > factor and armed:
            out.append(i)
            armed = False
        if u2 < u1:
            armed = True
    return out


@_checks.numbers_first
def count_spikes(soma: np.ndarray, axon: np.ndarray, factor: float) -> int:
    """Counts spikes the way BinarySearch.m does (spike_indices).

    Args:
        soma: Soma voltage per sample [mV].
        axon: Axon voltage per sample [mV].
        factor: The spike criterion: axon - soma [mV].

    Returns:
        The number of spikes.
    """
    return len(spike_indices(soma, axon, factor))


@_checks.numbers_first
def matlab_round(x: float, digits: int = 0) -> float:
    """Rounds like MATLAB's round(x, n): half away from zero.

    Python's round is half-to-even.

    Args:
        x: The value.
        digits: Decimal digits to keep; negative rounds to tens etc.

    Returns:
        The rounded value.
    """
    _checks.finite(x=x, digits=digits)
    scale = 10.0**digits
    n = math.copysign(math.floor(abs(x) * scale + 0.5), x)
    if digits > 0:
        # 10.0**-digits is inexact (0.1 is not a binary fraction), so
        # multiplying by it gave 0.30000000000000004 for (0.3, 1); the
        # division is correctly rounded. digits <= 0 (the only callers)
        # keep the multiplication, bit for bit.
        return n / scale
    return n * 10.0**-digits
