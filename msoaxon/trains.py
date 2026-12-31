"""Spike times with their source, and files of them (#610).

A Train is the spike times of one source (a cell or an input fibre) in one
population, in ms. crossing_times reads them from a run: a spike is counted
by the package's one spike rule (spiking.spike_indices: the site rises
`criterion` mV above the soma, and counts again once it has been below the
soma), and its time is where a cubic through the four nearest samples
crosses the criterion. So the time does not depend on where the solver's
steps fall, to well under a microsecond (tests/test_trains.py).

Files. save and load take two formats, chosen by the file's ending:

- `.csv`: the header `source,population,time_ms`, then one row for each
  spike. A source without spikes has one row with an empty time.
- `.npz`: NumPy's, with `source` and `population` (one text for each
  train), `count` (its number of spikes) and `time_ms` (all times, train
  after train).

The unit is in the name `time_ms`. A file without that name is refused:
nothing else says what its numbers mean. A file is input that msoaxon does
not trust. load checks its size, its names, its types and every time before
it returns, and never reads pickled data (`allow_pickle=False`).
"""

import csv
import dataclasses
import os
import zipfile
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from scipy import optimize

from msoaxon import _checks, _common, spiking

# the columns of a CSV file and the arrays of an .npz file
CSV_COLUMNS = ("source", "population", "time_ms")
NPZ_ARRAYS = ("count", "population", "source", "time_ms")
# What load refuses beyond, so that a wrong or hostile file cannot fill the
# memory. These are limits of the file format, not of the science: a file
# of 64 MiB holds about two million spikes as text.
MAX_BYTES = 64 * 2**20  # the file, and an .npz file's unpacked arrays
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

    rise[i] > 0. The curve is the cubic through the four samples around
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
    return float(t[i - 1] + u * step)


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

    Args:
        t: The run's times [ms].
        x: The run's state, compartment voltages [mV] in the first
            columns, the soma first.
        site: The compartment that is compared with the soma, 1-indexed:
            a cell's `node` in a Multi's run, and 2 in a Two's run, which
            has one axon compartment.
        criterion: The spike criterion: site - soma [mV].

    Returns:
        The spike times [ms], rising; empty if there is none.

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


def _format(path: Any) -> str:
    """Returns "csv" or "npz", by the ending of the file's name."""
    ending = os.path.splitext(os.fspath(path))[1].lower()
    if ending not in (".csv", ".npz"):
        raise ValueError(
            f"the file's name must end in .csv or .npz, got {path!r}"
        )
    return ending[1:]


def save(path: str | os.PathLike, trains: Iterable[Train]) -> None:
    """Writes trains to a .csv or an .npz file, as the name ends.

    The times are written in full, so load returns the same floats. See
    the module's docstring for the two formats.

    Args:
        path: The file; one that exists is replaced.
        trains: The Train objects; a (source, population) only once.

    Raises:
        ValueError: For another ending, a source that is twice in one
            population, or more trains or spikes than a file holds.
        TypeError: For what is no Train.
    """
    trains = _trains(trains)
    if _format(path) == "npz":
        times = [time for train in trains for time in train.times_ms]
        with open(path, "wb") as file:
            np.savez(
                file,
                source=np.array([train.source for train in trains], dtype=str),
                population=np.array(
                    [train.population for train in trains], dtype=str
                ),
                count=np.array(
                    [len(train.times_ms) for train in trains], np.int64
                ),
                time_ms=np.array(times, dtype=np.float64),
            )
        return
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for train in trains:
            for time in map(repr, train.times_ms) if train.times_ms else ("",):
                writer.writerow((train.source, train.population, time))


def _refuse(path: Any, why: str) -> ValueError:
    return ValueError(f"{os.fspath(path)!r} is no file of spike times: {why}")


def _no_unit(path: Any, names: Iterable[str]) -> ValueError:
    return _refuse(
        path,
        f"it has no times with a unit. The times must be in ms under the "
        f"name 'time_ms'; the file has {sorted(names)}",
    )


def _load_csv(path: Any) -> tuple[Train, ...]:
    times: dict[tuple[str, str], list[float]] = {}
    with open(path, encoding="utf-8", newline="") as file:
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
                if number - 1 > MAX_SPIKES:
                    raise _refuse(path, f"more than {MAX_SPIKES} rows")
                train = times.setdefault((row[0], row[1]), [])
                if row[2]:
                    train.append(float(row[2]))
                elif train:
                    raise _refuse(
                        path, f"row {number} has no time, but its source fired"
                    )
        except (csv.Error, UnicodeDecodeError) as error:
            raise _refuse(path, str(error)) from None
        except ValueError as error:
            if "is no file of spike times" in str(error):
                raise
            raise _refuse(path, f"row {number}: {error}") from None
    return tuple(Train(*key, value) for key, value in times.items())


def _load_npz(path: Any) -> tuple[Train, ...]:
    try:
        with zipfile.ZipFile(path) as packed:
            members = packed.infolist()
    except zipfile.BadZipFile as error:
        raise _refuse(path, str(error)) from None
    names = sorted(m.filename.removesuffix(".npy") for m in members)
    if "time_ms" not in names:
        raise _no_unit(path, names)
    if names != list(NPZ_ARRAYS):
        raise _refuse(path, f"its arrays must be {NPZ_ARRAYS}, got {names}")
    if sum(m.file_size for m in members) > MAX_BYTES:
        raise _refuse(path, f"its arrays are larger than {MAX_BYTES} bytes")
    try:
        with np.load(path, allow_pickle=False) as data:
            arrays = {name: data[name] for name in NPZ_ARRAYS}
    except (ValueError, OSError, zipfile.BadZipFile, EOFError) as error:
        raise _refuse(path, str(error)) from None
    count, time_ms = arrays["count"], arrays["time_ms"]
    kinds = "".join(arrays[name].dtype.kind for name in NPZ_ARRAYS)
    if kinds not in ("iUUf", "uUUf") or time_ms.dtype != np.float64:
        raise _refuse(
            path, "count must be whole numbers, the names text, time_ms float64"
        )
    n = len(count) if count.ndim == 1 else -1
    if any(a.ndim != 1 for a in arrays.values()) or not (
        len(arrays["source"]) == len(arrays["population"]) == n
    ):
        raise _refuse(path, "its arrays must be one-dimensional, one per train")
    if np.any(count < 0) or int(count.sum()) != len(time_ms):
        raise _refuse(path, "count does not add up to the number of times")
    ends = np.cumsum(count).tolist()
    return tuple(
        Train(source, population, time_ms[end - k : end])
        for source, population, k, end in zip(
            arrays["source"].tolist(),
            arrays["population"].tolist(),
            count.tolist(),
            ends,
            strict=True,
        )
    )


def load(path: str | os.PathLike) -> tuple[Train, ...]:
    """Reads the trains of a .csv or an .npz file that save wrote.

    The file is not trusted: see the module's docstring. Nothing of it is
    returned unless all of it passes.

    Args:
        path: The file.

    Returns:
        The trains, in the file's order.

    Raises:
        ValueError: For another ending, a file larger than 64 MiB, one
            whose times have no unit (no `time_ms`), another layout or
            type, pickled data, or a train that Train refuses.
        OSError: If the file cannot be read.
    """
    kind = _format(path)
    size = os.path.getsize(path)
    if size > MAX_BYTES:
        raise _refuse(path, f"it has {size} bytes, more than {MAX_BYTES}")
    try:
        trains = _load_npz(path) if kind == "npz" else _load_csv(path)
        return _trains(trains)
    except (TypeError, ValueError) as error:
        if "is no file of spike times" in str(error):
            raise
        raise _refuse(path, str(error)) from None
