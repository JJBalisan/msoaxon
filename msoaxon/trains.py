"""Spike times with their source, and files of them (#610).

A Train is the spike times of one source (a cell or an input fibre) in one
population, in ms. crossing_times reads them from a run: a spike is counted
by the package's one spike rule (spiking.spike_indices: the site rises
`criterion` mV above the soma, and counts again once it has been below the
soma), and its time is where a cubic through the four nearest samples
crosses the criterion. So the time depends little on where the solver's
steps fall: it moved by under a microsecond at a tenth of the tolerance
in every case tried, most for a cell that barely fires (docs/networks.md).

Files. save and load write and read CSV files: the header
`source,population,time_ms`, then one row for each spike, its time as repr
writes a float. A source without spikes has one row with an empty time,
and no other. load also takes a time as other programs write a decimal
number (1E-05, +5.0, .5, spaces around it) and a UTF-8 byte order mark.
From a NumPy array, make a Train: Train("cell", "MSO", array).

The unit is in the name `time_ms`. A file without that name is refused:
nothing else says what its numbers mean. A file is input that msoaxon does
not trust. load checks its size, its names and every time before it
returns. A name is kept as it is, also one that a spreadsheet would read
as a formula.
"""

import csv
import dataclasses
import io
import math
import os
import pathlib
import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from scipy import optimize

from msoaxon import _checks, _common, _parts, spiking, synaptic
from msoaxon._namespaces import register as _register

_register(__name__)  # batch_part saves a Train

CSV_COLUMNS = ("source", "population", "time_ms")
# a time: a decimal number in ASCII digits, with or without a sign, a
# point and an exponent. Not nan, inf, "_" or hex, which float() takes.
_TIME = re.compile(r"[-+]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][-+]?[0-9]+)?")
# What load refuses beyond, so that a wrong or hostile file cannot fill the
# memory. These are limits of the file format, not of the science: a file
# of 64 MiB holds about two million spikes as text.
MAX_BYTES = 64 * 2**20  # the file
MAX_SPIKES = 5_000_000  # in one file
MAX_TRAINS = 100_000  # in one file
MAX_NAME = 200  # characters of a source's or a population's name
MAX_TIME_MS = 1e9  # about 11.6 days


def _name(what: str, value: Any) -> str:
    """Returns a source's or a population's name, checked."""
    if type(value) is not str:
        raise TypeError(f"{what} must be text, got {value!r}")
    if not 0 < len(value) <= MAX_NAME:
        raise ValueError(
            f"{what} must have 1 to {MAX_NAME} characters, got {len(value)}"
        )
    if not value.isprintable() or value != value.strip():
        raise ValueError(
            f"{what} must be printable text with no space at its ends, got "
            f"{value!r}"
        )
    return value


def _times(values: Any, where: str) -> tuple[float, ...]:
    """Returns spike times [ms] as floats: finite, in range and rising."""
    _checks.only_plain("times_ms", values, "Train")
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(
            f"times_ms must be one-dimensional, got shape {array.shape}"
        )
    if len(array) > MAX_SPIKES:
        raise ValueError(
            f"times_ms must be at most {MAX_SPIKES} spikes, got {len(array)}"
        )
    bad = array[~((array >= 0) & (array <= MAX_TIME_MS))]  # nan too
    if len(bad):
        raise ValueError(
            f"times_ms must be from 0 to {MAX_TIME_MS:g} ms, got "
            f"{float(bad[0])!r}"
        )
    if np.any(array[1:] <= array[:-1]):
        raise ValueError(f"times_ms must rise from spike to spike{where}")
    return tuple(array.tolist())


@dataclasses.dataclass(frozen=True)
class Train:
    """The spike times of one source.

    Attributes:
        source: The name of the cell or the fibre that fired.
        population: The name of the group it belongs to, for example a
            nucleus and a side.
        times_ms: The spike times [ms], rising, from 0 to 1e9: a tuple of
            floats, whatever sequence of numbers was given.

    Raises:
        TypeError: For a name that is not text, or times that are not
            plain numbers.
        ValueError: For a name that is empty, longer than 200 characters
            or not printable, or times that are not finite, in range and
            rising.
    """

    source: str
    population: str
    times_ms: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Checks the names and keeps the times as a tuple of floats."""
        _name("source", self.source)
        _name("population", self.population)
        where = f" (source {self.source!r})"
        object.__setattr__(self, "times_ms", _times(self.times_ms, where))


def _cubic(us: Sequence[float], ys: Sequence[float], u: float) -> float:
    """The polynomial through the points (us, ys), at u (Lagrange's form)."""
    total = 0.0
    for j, (uj, yj) in enumerate(zip(us, ys, strict=True)):
        term = yj
        for k, uk in enumerate(us):
            if k != j:
                term *= (u - uk) / (uj - uk)
        total += term
    return total


def _crossing(t: np.ndarray, rise: np.ndarray, i: int) -> float:
    """The time in (t[i - 1], t[i]] at which `rise` passes through 0.

    rise[i - 1] <= 0 < rise[i], and the time is t[i - 1] itself if
    rise[i - 1] is 0. The curve is the cubic through the four samples around
    the step, or the line through its two ends where the run has fewer
    samples there or two of them at one time (a restart). The time is
    t[i] itself where nothing is crossed in the step: at the run's first
    sample, and where rise[i - 1] is above 0 too (a criterion below 0:
    the spike rule counts again from a sample that is already above it).
    """
    if i == 0 or t[i] <= t[i - 1] or rise[i - 1] > 0:
        return float(t[i])
    step = t[i] - t[i - 1]
    lo, hi = max(i - 2, 0), min(i + 2, len(t))
    if hi - lo < 4 or np.any(t[lo + 1 : hi] <= t[lo : hi - 1]):
        lo, hi = i - 1, i + 1
    us = ((t[lo:hi] - t[i - 1]) / step).tolist()
    ys = rise[lo:hi].tolist()
    # the curve is exactly rise[i - 1] at 0 and rise[i] at 1: a root is there
    u = optimize.brentq(lambda u: _cubic(us, ys, u), 0.0, 1.0, xtol=1e-14)
    # rounding can put the sum one step outside its ends
    return float(min(max(t[i - 1] + u * step, t[i - 1]), t[i]))


def crossing_times(
    t: Any, x: Any, site: int, *, criterion: float = _common.FACTOR
) -> tuple[float, ...]:
    """Returns the times at which a run's site crosses the spike criterion.

    The spikes are those of spiking.count_spikes for the same columns: the
    site rises `criterion` mV above the soma, and counts again once it has
    been below the soma. Each time is where the rise passes the criterion
    between two samples, on a cubic through the four samples around it.
    A run that starts above the criterion has its first spike at its first
    time.

    This is the rule of a Multi and a Two. A msoaxon.Cell has another: its
    node rises 23.5 mV above the voltage it had at the start of the run.
    For the spikes of a Cell's run, give the node's voltage beside its
    voltage at the start, in the soma's place:

        own = x[:, cell.node - 1]
        rise = np.column_stack([np.full_like(own, own[0]), own])
        times = crossing_times(t, rise, site=2, criterion=23.5)

    A Chain and a Population read a Cell in this way themselves.

    Args:
        t: The run's times [ms].
        x: The run's state, compartment voltages [mV] in the first
            columns, the soma first.
        site: The compartment that is compared with the soma, 1-indexed:
            a cell's `node` in a Multi's run, and 2 in a Two's run, which
            has one axon compartment.
        criterion: The spike criterion: site - soma [mV].

    Returns:
        The spike times [ms], rising; empty if there is none. Two
        spikes have one time only in a run with three samples or more
        at one time, which no solver here makes: a Train refuses
        them.

    Raises:
        ValueError: If site is not a column of x from 2 up, criterion is
            not finite, or t and x are not a run (finite, t rising, one
            row for each time).
        TypeError: For True, False or text in the place of a number.
    """
    site = _checks.whole("site", site, "crossing_times")
    _checks.check_finite(criterion=criterion)
    shape = _checks.check_run(t, x, 2)
    if not 2 <= site <= shape[1]:
        raise ValueError(
            f"site must be a column of x from 2 to {shape[1]}, got {site}"
        )
    t = np.asarray(t, dtype=float)
    x = np.asarray(x, dtype=float)
    soma, axon = x[:, 0], x[:, site - 1]
    rise = axon - soma - criterion
    return tuple(
        _crossing(t, rise, i)
        for i in spiking.spike_indices(soma, axon, criterion)
    )


def _depressing_times(values: Any) -> np.ndarray:
    """Returns the times of depressing_events [ms]: finite and 0 or more."""
    _checks.only_plain("times_ms", values, "depressing_events")
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(
            f"times_ms must be one-dimensional, got shape {array.shape}"
        )
    _checks.all_finite("times_ms", array, "depressing_events")
    if np.any(array < 0):
        raise ValueError(
            f"times_ms must be 0 or more, got {float(array[array < 0][0])!r}"
        )
    return array


def depressing_events(
    times_ms: Any,
    g: float,
    u: float,
    recovery_ms: float,
    node: int = 1,
    tau: tuple[float, float] = synaptic.EPSG_TAU,
    e_rev: float = 0.0,
) -> tuple[synaptic.Event, ...]:
    """Returns the events of one input with short-term depression.

    An input that is used often gets weaker, and comes back when it
    rests. The rule is the synapse with one exponential recovery of
    Rudnicki and Hemmert 2017 (their equation 2,
    https://doi.org/10.3389/fncom.2017.00016): the input holds a share
    of its full strength, 1 when it is rested. Each event has the peak
    g times the share, and then uses the part u of the share. Between
    events, what is missing from 1 shrinks with the time constant
    recovery_ms. So the first event has the peak g, and events dt ms
    apart settle at g * (1 - e) / (1 - (1 - u) * e), with
    e = exp(-dt / recovery_ms).

    The times are those of ONE input, such as one fibre's Train.times_ms.
    Fibres do not tire each other: call this once for each, and join
    the events. The events are plain msoaxon.Event objects, for the
    "Events" stimulus, a Chain's `inputs` and every other place that
    takes events; nothing in the run knows that they tired.

    u and recovery_ms have no default. Brughera et al 2021
    (https://doi.org/10.1007/s10162-021-00797-0, Table 1) use this rule
    with u = 0.15 and 25 ms for the inputs of their model MSO neuron
    (36 nS when rested), and u = 0.5 and 25 ms for the inputs of their
    model bushy cells. They also model both with u = 0, inputs that do
    not tire. Rudnicki and Hemmert use 90 ms and several u.

    Args:
        times_ms: The onsets of the input's events [ms], each 0 or more,
            in any order.
        g: The peak conductance of a rested input [nS], 0 or more.
        u: The part of its strength that the input uses at each event,
            from 0 (it never tires) to 1 (no unit).
        recovery_ms: The time constant with which the input comes back
            [ms], above 0.
        node: The compartment the events enter, 1-indexed, as Event.node.
        tau: The (rise, decay) time constants of each event [ms].
        e_rev: The reversal potential of each event [mV].

    Returns:
        One Event for each time, in the order of times_ms. The input
        tires in the order of time, whatever the order given; events at
        one time tire each other in the order given, with no recovery
        between them.

    Raises:
        ValueError: If a time is negative or not finite, times_ms is not
            one-dimensional, g is negative, u is not from 0 to 1,
            recovery_ms is not above 0, one of them or e_rev is not
            finite, node is not a whole number, or tau is not
            0 < rise < decay.
        TypeError: For True, False or text in the place of a number.
    """
    where = "depressing_events"
    times = _depressing_times(times_ms)
    _checks.finite(where, g=g, u=u, recovery_ms=recovery_ms, e_rev=e_rev)
    g, u, recovery_ms = float(g), float(u), float(recovery_ms)
    if g < 0:
        raise ValueError(f"g must be 0 or more, got {g!r}")
    if not 0 <= u <= 1:
        raise ValueError(f"u must be from 0 to 1, got {u!r}")
    if recovery_ms <= 0:
        raise ValueError(f"recovery_ms must be above 0, got {recovery_ms!r}")
    node = _checks.whole("node", node, where)
    tau = synaptic._pair("tau", tau)
    _checks.check_tau("tau", tau)
    e_rev = float(e_rev)
    peaks = [0.0] * len(times)
    share, last = 1.0, 0.0  # the share of g that is there, and the last time
    for i in np.argsort(times, kind="stable").tolist():
        t = float(times[i])
        # what is missing from 1 shrinks; nothing is missing at the start
        share = 1.0 - (1.0 - share) * math.exp((last - t) / recovery_ms)
        peaks[i] = g * share
        share *= 1.0 - u
        last = t
    return tuple(
        synaptic.Event(float(t), node, peak, tau, e_rev)
        for t, peak in zip(times.tolist(), peaks, strict=True)
    )


def _trains(trains: Iterable[Train]) -> tuple[Train, ...]:
    """Returns trains as a tuple, each (source, population) once."""
    trains = tuple(trains)
    seen = set()
    for train in trains:
        if type(train) is not Train:
            raise TypeError(f"trains must be Train objects, got {train!r}")
        key = (train.source, train.population)
        if key in seen:
            raise ValueError(
                f"source {key[0]!r} is twice in population {key[1]!r}"
            )
        seen.add(key)
    if len(trains) > MAX_TRAINS:
        raise ValueError(
            f"a file holds at most {MAX_TRAINS} trains, got {len(trains)}"
        )
    if sum(len(train.times_ms) for train in trains) > MAX_SPIKES:
        raise ValueError(f"a file holds at most {MAX_SPIKES} spikes")
    return trains


def _csv_only(path: Any) -> None:
    """Raises for a file whose name does not end in .csv."""
    if os.path.splitext(os.fspath(path))[1].lower() != ".csv":
        raise ValueError(
            f"the file's name must end in .csv, got {path!r}: save and load "
            "write and read CSV files only"
        )


def save(path: str | os.PathLike, trains: Iterable[Train]) -> None:
    """Writes trains to a .csv file.

    The times are written in full, so load returns the same floats. See
    the module's docstring for the format. The file is written whole or
    not at all: one that exists is replaced only by a complete new one.

    Args:
        path: The file; one that exists is replaced.
        trains: The Train objects; a (source, population) only once.

    Raises:
        ValueError: For a name that does not end in .csv, a source that
            is twice in one population, or more trains, spikes or bytes
            than load reads. An old file is then as it was.
        TypeError: For what is no Train.
        OSError: If the file cannot be written; an old file is then as
            it was.
    """
    _csv_only(path)
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for train in _trains(trains):
        for time in map(repr, train.times_ms) if train.times_ms else ("",):
            writer.writerow((train.source, train.population, time))
    data = text.getvalue().encode("utf-8")
    if len(data) > MAX_BYTES:
        raise ValueError(
            f"the file would have {len(data)} bytes, and load reads at most "
            f"{MAX_BYTES}: write the trains to more than one file"
        )
    _parts._written(pathlib.Path(path), data)


def _refuse(path: Any, why: str) -> ValueError:
    return ValueError(f"{os.fspath(path)!r} is no file of spike times: {why}")


def _no_unit(path: Any, names: Iterable[str]) -> ValueError:
    return _refuse(
        path,
        f"it has no times with a unit. The times must be in ms under the "
        f"name 'time_ms'; the file has {sorted(names)}",
    )


def _load_csv(path: Any) -> tuple[Train, ...]:
    """Reads a CSV file's rows; Train checks the names and the times."""
    times: dict[tuple[str, str], list[float]] = {}
    silent, spikes = set(), 0
    # utf-8-sig: with or without a byte order mark, as Excel writes one
    with open(path, encoding="utf-8-sig", newline="") as file:
        rows = csv.reader(file, strict=True)
        try:
            header = next(rows, [])
            if "time_ms" not in header:
                raise _no_unit(path, header)
            if tuple(header) != CSV_COLUMNS:
                raise _refuse(
                    path, f"its first row must be {','.join(CSV_COLUMNS)}"
                )
            for number, row in enumerate(rows, start=2):
                if len(row) != 3:
                    raise _refuse(path, f"row {number} has {len(row)} fields")
                key, time = (row[0], row[1]), row[2].strip(" ")
                if key in silent or (not time and key in times):
                    raise _refuse(
                        path,
                        f"row {number}: a source has either one row with "
                        "no time or a row for each spike",
                    )
                if not time:
                    silent.add(key)
                elif not _TIME.fullmatch(time):
                    raise _refuse(
                        path,
                        f"row {number}: {time!r} is no time. A time is a "
                        "decimal number in ms, for example 5.25 or 1e-05",
                    )
                else:
                    spikes += 1
                train = times.setdefault(key, [])
                if time:
                    train.append(float(time))
                if spikes > MAX_SPIKES or len(times) > MAX_TRAINS:
                    raise _refuse(
                        path,
                        f"more than {MAX_SPIKES} spikes or more than "
                        f"{MAX_TRAINS} trains",
                    )
        except (csv.Error, UnicodeDecodeError) as error:
            _checks.let_handlers_pass()
            raise _refuse(path, str(error)) from None
    return tuple(Train(*key, value) for key, value in times.items())


def load(path: str | os.PathLike) -> tuple[Train, ...]:
    """Reads the trains of a .csv file.

    The file is not trusted: see the module's docstring. Nothing of it is
    returned unless all of it passes.

    Args:
        path: The file.

    Returns:
        The trains, in the file's order.

    Raises:
        ValueError: For a name that does not end in .csv, a file larger
            than 64 MiB, one whose times have no unit (no `time_ms`),
            another layout, a time that is no decimal number, or a train
            that Train refuses.
        OSError: If the file cannot be read.
    """
    _csv_only(path)
    size = os.path.getsize(path)
    if size > MAX_BYTES:
        raise _refuse(path, f"it has {size} bytes, more than {MAX_BYTES}")
    try:
        return _trains(_load_csv(path))
    except (TypeError, ValueError) as error:
        _checks.let_handlers_pass()
        if "is no file of spike times" in str(error):
            raise
        raise _refuse(path, str(error)) from None
