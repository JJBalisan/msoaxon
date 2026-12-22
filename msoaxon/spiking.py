"""Spike detection.

Ports Spiking.m and the inline counters in BinarySearch.m.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Spiking.m
(the other MATLAB files: the same address with their name)
"""

import math
from collections.abc import Sequence

import numpy as np

# model name -> number of columns spiking() examines; "Two" and "Mult" are
# the names Spiking.m's callers used, kept for the scripts that port them
_NCOLS = {"two": 2, "Two": 2, "multi": 45, "Mult": 45}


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
        ValueError: If `model` is not one of those names.
    """
    if model not in _NCOLS:
        raise ValueError(
            f"model must be one of {sorted(_NCOLS)}, got {model!r}"
        )
    ncols = _NCOLS[model]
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
    """
    col = np.asarray(col)
    return int(np.sum((col[1:] > 0) & (col[:-1] <= 0)))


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
    """
    out, armed = [], True
    for i, (u1, u2) in enumerate(zip(soma, axon, strict=False)):
        if u2 - u1 > factor and armed:
            out.append(i)
            armed = False
        if u2 < u1:
            armed = True
    return out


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


def matlab_round(x: float, digits: int = 0) -> float:
    """Rounds like MATLAB's round(x, n): half away from zero.

    Python's round is half-to-even.

    Args:
        x: The value.
        digits: Decimal digits to keep; negative rounds to tens etc.

    Returns:
        The rounded value.
    """
    scale = 10.0**digits
    n = math.copysign(math.floor(abs(x) * scale + 0.5), x)
    if digits > 0:
        # 10.0**-digits is inexact (0.1 is not a binary fraction), so
        # multiplying by it gave 0.30000000000000004 for (0.3, 1); the
        # division is correctly rounded. digits <= 0 (the only callers)
        # keep the multiplication, bit for bit.
        return n / scale
    return n * 10.0**-digits
