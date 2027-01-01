"""Spike times with their source, and files of them (#610)."""

import contextlib
import csv
import io
import math
import os
import pathlib
import pickle
import re
import struct
import zipfile

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, spiking, trains

T_END = 30.0


def five_inputs():
    """Five strong EPSGs, 4 ms apart: each fires the cell once."""
    events = tuple(
        msoaxon.Event(t=5.0 + 4.0 * k, node=1, g=120.0) for k in range(5)
    )
    return msoaxon.SynParams(t_end=T_END, events=events)


def run(cell):
    return msoaxon.run(cell, "Events", 0, 0, 1.0, T_END, syn=five_inputs())


@pytest.mark.parametrize(("cls", "site"), [(Two, 2), (Multi, 3)])
def test_times_move_under_a_microsecond_at_a_tenth_of_the_tolerance(cls, site):
    # Measured on Windows x86-64: 1.5e-4 us (Two) and 4.1e-4 us (Multi), so
    # the limit of 1 us is more than 2000 times away. The five spikes are
    # far from tipping too: 120 nS each, where one EPSG of about 96 nS
    # fires the cell. A cell that barely fires moves more, up to about
    # 0.55 us (the review of 1 January 2027; docs/networks.md).
    cell = cls()
    loose = trains.crossing_times(*run(cell), site)
    tight = trains.crossing_times(*run(cls(tol=cell.tol / 10)), site)
    assert len(loose) == len(tight) == 5
    assert np.abs(np.subtract(loose, tight)).max() < 1e-3  # ms: 1 us


def test_the_spikes_are_those_of_count_spikes():
    t, x = run(Two())
    times = trains.crossing_times(t, x, 2)
    index = spiking.spike_indices(x[:, 0], x[:, 1], 10.0)
    assert len(times) == spiking.count_spikes(x[:, 0], x[:, 1], 10.0)
    for time, i in zip(times, index, strict=True):
        assert t[i - 1] <= time <= t[i]


def test_a_straight_rise_crosses_where_the_line_does():
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    axon = np.array([0.0, 4.0, 8.0, 12.0, 16.0])
    x = np.column_stack([np.zeros(5), axon])
    assert trains.crossing_times(t, x, 2) == (2.5,)
    assert trains.crossing_times(t[:2], x[:2], 2, criterion=3.0) == (0.75,)


def test_a_cubic_rise_is_found_exactly():
    t = np.array([0.0, 0.5, 1.5, 2.0, 3.0, 3.5])
    x = np.column_stack([np.zeros(6), t**3])
    (time,) = trains.crossing_times(t, x, 2, criterion=8.0 * 1.2**3)
    assert time == pytest.approx(2.4, abs=1e-12)


def test_a_run_that_starts_above_the_criterion_spikes_at_its_start():
    x = np.array([[0.0, 20.0], [0.0, -1.0], [0.0, 20.0]])
    assert trains.crossing_times([1.0, 2.0, 3.0], x, 2) == (1.0, 2 + 11 / 21)


def test_a_criterion_below_zero_counts_at_the_sample():
    # The rule counts again once the axon is below the soma. With a
    # criterion below 0 that sample is already above the criterion, so
    # there is no crossing between two samples: the time is the next one.
    x = np.array([[0.0, 5.0], [0.0, -1.0], [0.0, -0.5], [0.0, -3.0]])
    times = trains.crossing_times([1.0, 2.0, 3.0, 4.0], x, 2, criterion=-2.0)
    assert times == (1.0, 3.0)
    assert len(times) == spiking.count_spikes(x[:, 0], x[:, 1], -2.0)


@pytest.mark.parametrize("site", [1, 3, 0, 2.5, True])
def test_a_site_that_is_no_axon_column_is_refused(site):
    with pytest.raises((ValueError, TypeError), match="site"):
        trains.crossing_times([0.0, 1.0], np.zeros((2, 2)), site)


def some_trains():
    return (
        trains.Train("cell 1", "MSO left", [5.25, 9.5, 0.1 + 0.2 + 13.0]),
        trains.Train("cell 2", "MSO left"),
        trains.Train("fibre, a", 'AN "right"', (1e-300, 1e9)),
    )


@pytest.mark.parametrize("ending", ["csv", "npz"])
def test_a_file_gives_back_the_same_trains(tmp_path, ending):
    path = tmp_path / f"spikes.{ending}"
    trains.save(path, some_trains())
    assert trains.load(path) == some_trains()
    assert trains.load(str(path))[0].times_ms[2] == 0.1 + 0.2 + 13.0


def test_the_csv_file_says_its_unit(tmp_path):
    path = tmp_path / "spikes.csv"
    trains.save(path, some_trains()[:2])
    assert path.read_text(encoding="utf-8").splitlines() == [
        "source,population,time_ms",
        "cell 1,MSO left,5.25",
        "cell 1,MSO left,9.5",
        f"cell 1,MSO left,{0.1 + 0.2 + 13.0!r}",
        "cell 2,MSO left,",
    ]


@pytest.mark.parametrize("header", ["source,population,time", "a,b,c", ""])
def test_a_csv_file_without_units_is_refused(tmp_path, header):
    path = tmp_path / "spikes.csv"
    path.write_text(f"{header}\ncell,MSO,5.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no times with a unit"):
        trains.load(path)


def test_an_npz_file_without_units_is_refused(tmp_path):
    path = tmp_path / "spikes.npz"
    np.savez(
        path,
        source=np.array(["cell"]),
        population=np.array(["MSO"]),
        count=np.array([1]),
        time=np.array([5.0]),
    )
    with pytest.raises(ValueError, match="no times with a unit"):
        trains.load(path)


@pytest.mark.parametrize(
    ("rows", "why"),
    [
        ("cell,MSO,nan", "row 2"),
        ("cell,MSO,inf", "row 2"),
        ("cell,MSO,-1.0", "from 0 to"),
        ("cell,MSO,2000000000.0", "from 0 to"),
        ("cell,MSO,five", "row 2"),
        ("cell,MSO,5.0,extra", "row 2 has 4 fields"),
        ("cell,MSO", "row 2 has 2 fields"),
        ("cell,MSO,5.0\ncell,MSO,4.0", "rise"),
        ("cell,MSO,5.0\ncell,MSO,5.0", "rise"),
        ("cell,MSO,5.0\ncell,MSO,", "no time"),
        (",MSO,5.0", "1 to 200 characters"),
        ("cell,,5.0", "1 to 200 characters"),
        ("c" * 201 + ",MSO,5.0", "1 to 200 characters"),
        ('"ce\nll",MSO,5.0', "printable"),
        (" cell,MSO,5.0", "printable"),
        ('"cell,MSO,5.0', "unexpected end"),
    ],
)
def test_a_csv_file_with_a_bad_row_is_refused(tmp_path, rows, why):
    path = tmp_path / "spikes.csv"
    path.write_text(f"source,population,time_ms\n{rows}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no file of spike times") as info:
        trains.load(path)
    assert why in str(info.value)


def npz(path, **changed):
    arrays = {
        "source": np.array(["a", "b"]),
        "population": np.array(["MSO", "MSO"]),
        "count": np.array([2, 1]),
        "time_ms": np.array([1.0, 2.0, 1.5]),
    } | changed
    np.savez(path, **{k: v for k, v in arrays.items() if v is not None})
    return path


def test_a_plain_npz_file_is_read(tmp_path):
    assert trains.load(npz(tmp_path / "s.npz")) == (
        trains.Train("a", "MSO", (1.0, 2.0)),
        trains.Train("b", "MSO", (1.5,)),
    )


@pytest.mark.parametrize(
    "changed",
    [
        {"count": np.array([2, 2])},
        {"count": np.array([4, -1])},
        {"count": np.array([2.0, 1.0])},
        {"count": np.array([[2, 1]])},
        {"count": None},
        {"extra": np.array([1])},
        {"source": np.array(["a"])},
        {"source": np.array([b"a", b"b"])},
        {"population": np.array([1, 2])},
        {"time_ms": np.array([1.0, 2.0, 1.5], dtype=np.float32)},
        {"time_ms": np.array([1, 2, 1])},
        {"time_ms": np.array([2.0, 1.0, 1.5])},
        {"time_ms": np.array([1.0, np.nan, 1.5])},
        {"time_ms": np.array([[1.0, 2.0, 1.5]])},
        {"source": np.array(["a", "a"])},
    ],
)
def test_an_npz_file_of_another_layout_is_refused(tmp_path, changed):
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(npz(tmp_path / "s.npz", **changed))


class Loaded:
    """Unpickling this sets `ran`."""

    ran = False

    def __reduce__(self):
        return (setattr, (Loaded, "ran", True))


def test_pickled_data_is_never_loaded(tmp_path):
    path = tmp_path / "s.npz"
    np.savez(
        path,
        source=np.array([Loaded()], dtype=object),
        population=np.array(["MSO"]),
        count=np.array([0]),
        time_ms=np.array([]),
        allow_pickle=True,
    )
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(path)
    assert not Loaded.ran
    plain = tmp_path / "s.csv"
    plain.write_bytes(pickle.dumps(some_trains()))
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(plain)
    (tmp_path / "t.npz").write_bytes(pickle.dumps(some_trains()))
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(tmp_path / "t.npz")


def test_a_file_that_is_too_large_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "spikes.csv"
    trains.save(path, some_trains())
    monkeypatch.setattr(trains, "MAX_BYTES", path.stat().st_size - 1)
    with pytest.raises(ValueError, match="more than"):
        trains.load(path)
    # an .npz file that is small on disk and large when unpacked
    packed = tmp_path / "spikes.npz"
    monkeypatch.setattr(trains, "MAX_BYTES", 64 * 2**20)
    trains.save(packed, [trains.Train("a", "MSO", np.arange(1.0, 5001.0))])
    with zipfile.ZipFile(packed) as old:
        members = {name: old.read(name) for name in old.namelist()}
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as new:
        for name, data in members.items():
            new.writestr(name, data)
    assert trains.load(packed)[0].times_ms[-1] == 5000.0
    monkeypatch.setattr(trains, "MAX_BYTES", packed.stat().st_size + 1000)
    with pytest.raises(ValueError, match="larger than"):
        trains.load(packed)


def test_too_many_trains_or_spikes_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(trains, "MAX_TRAINS", 2)
    with pytest.raises(ValueError, match="at most 2 trains"):
        trains.save(tmp_path / "s.csv", some_trains())
    monkeypatch.setattr(trains, "MAX_TRAINS", 3)
    monkeypatch.setattr(trains, "MAX_SPIKES", 4)
    with pytest.raises(ValueError, match="at most 4 spikes"):
        trains.save(tmp_path / "s.npz", some_trains())


@pytest.mark.parametrize("name", ["spikes.txt", "spikes", "spikes.npy"])
def test_another_ending_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match="end in .csv or .npz"):
        trains.save(tmp_path / name, some_trains())
    with pytest.raises(ValueError, match="end in .csv or .npz"):
        trains.load(tmp_path / name)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        (("cell", "MSO", [2.0, 1.0]), ValueError),
        (("cell", "MSO", [[1.0, 2.0]]), ValueError),
        (("cell", "MSO", [True]), TypeError),
        (("cell", "MSO", ["1.0"]), (TypeError, ValueError)),
        ((3, "MSO", [1.0]), TypeError),
        (("cell", None, [1.0]), TypeError),
    ],
)
def test_a_train_checks_what_it_holds(fields, error):
    with pytest.raises(error):
        trains.Train(*fields)


def test_a_train_keeps_its_times_as_floats():
    train = trains.Train("cell", "MSO", np.array([1, 2, 3]))
    assert train.times_ms == (1.0, 2.0, 3.0)
    assert all(type(time) is float for time in train.times_ms)
    assert train == trains.Train("cell", "MSO", [1.0, 2.0, 3.0])
    assert hash(train) == hash(trains.Train("cell", "MSO", (1.0, 2.0, 3.0)))


def test_a_source_is_once_in_a_file(tmp_path):
    twice = [trains.Train("a", "MSO"), trains.Train("a", "MSO", [1.0])]
    with pytest.raises(ValueError, match="twice"):
        trains.save(tmp_path / "s.csv", twice)
    trains.save(tmp_path / "s.csv", [twice[0], trains.Train("a", "LSO")])
    with pytest.raises(TypeError, match="Train"):
        trains.save(tmp_path / "s.csv", [("a", "MSO", ())])


PAGE = pathlib.Path(__file__).resolve().parents[1] / "docs" / "networks.md"


def examples(heading):
    """The (code, printed text) pairs of one section of docs/networks.md."""
    text = PAGE.read_text(encoding="utf-8")
    section = re.search(rf"^## {heading}\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return re.findall(
        r"^```python\n(.*?)^```\n\n```text\n(.*?)^```$", section[1], re.M | re.S
    )


def check_examples(heading, folder, monkeypatch):
    """Runs each example of a section alone and compares what it prints."""
    monkeypatch.chdir(folder)  # an example may write a file
    pairs = examples(heading)
    assert pairs
    for code, printed in pairs:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(code, PAGE.name, "exec"), {"__name__": "__main__"})  # noqa: S102
        assert out.getvalue() == printed


@pytest.mark.repository("docs/")
def test_the_page_s_example_prints_what_the_page_shows(tmp_path, monkeypatch):
    check_examples("Spike times and their files", tmp_path, monkeypatch)


# --- the review of 1 January 2027 -------------------------------------------


def npy(array):
    out = io.BytesIO()
    np.save(out, array)
    return out.getvalue()


def header(descr, shape, payload=b""):
    """A .npy file whose header says `shape`, whatever data follows."""
    text = (
        f"{{'descr': {descr!r}, 'fortran_order': False, 'shape': {shape!r}, }}"
    )
    text = text.encode("latin1")
    text += b" " * (64 - (10 + len(text) + 1) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(text)) + text + payload


def packed(path, **members):
    """An .npz file of the four arrays, each as given or as bytes."""
    arrays = {
        "source": np.array(["a"]),
        "population": np.array(["MSO"]),
        "count": np.array([0], dtype=np.int64),
        "time_ms": np.array([], dtype=np.float64),
    } | members
    with zipfile.ZipFile(path, "w") as file:
        for name, value in arrays.items():
            data = value if isinstance(value, bytes) else npy(value)
            file.writestr(name if "." in name else f"{name}.npy", data)
    return path


def names(n):
    return np.array([chr(ord("a") + i) for i in range(n)])


@pytest.mark.parametrize(
    ("count", "times"),
    [
        (np.array([2**62] * 4, dtype=np.int64), []),
        (np.array([2, 2**62, 2**62, 2**63 - 2, 2], dtype=np.int64), [1.0, 2.0]),
        (np.array([2**63, 2**63, 2], dtype=np.uint64), [1.0, 2.0]),
    ],
)
def test_counts_that_overflow_are_refused(tmp_path, count, times):
    n = len(count)
    path = packed(
        tmp_path / "s.npz",
        source=names(n),
        population=np.array(["MSO"] * n),
        count=count,
        time_ms=np.array(times, dtype=np.float64),
    )
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(path)


@pytest.mark.parametrize(
    ("member", "data"),
    [
        ("time_ms", header("<f8", (50_000_000,))),
        ("time_ms", header("<f8", (10**14,))),
        ("source", header("<U0", (1,))),
        ("source", header("<U1", (10**12,))),
        ("count", header("<i8", (10**12,))),
        ("time_ms", header("<f8", (2,), b"\0" * 8)),  # half of the data
        ("time_ms", header("<f8", (1,), b"\0" * 16)),  # twice the data
        ("time_ms", header("<f8", (1, 1), b"\0" * 8)),
        ("time_ms", header("|O", (1,), pickle.dumps([1.0]))),
        ("time_ms", pickle.dumps([1.0])),  # no array at all
        ("time_ms", b"1.0,2.0\n"),
        ("time_ms", b""),
    ],
)
def test_a_header_is_checked_before_its_data_is_read(
    tmp_path, monkeypatch, member, data
):
    def refuse(*args, **kwargs):
        raise AssertionError("an array was made of a file that is refused")

    path = packed(tmp_path / "s.npz", **{member: data})
    monkeypatch.setattr(np.lib.format, "read_array", refuse)
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(path)


def test_a_member_must_be_named_as_numpy_names_it(tmp_path):
    path = packed(tmp_path / "s.npz", **{"time_ms.": npy(np.array([]))})
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(path)


def test_no_train_is_made_of_a_file_with_too_many(tmp_path, monkeypatch):
    path = tmp_path / "s.npz"
    trains.save(path, [trains.Train(name, "MSO") for name in "abc"])
    monkeypatch.setattr(trains, "MAX_TRAINS", 2)
    made = []
    monkeypatch.setattr(trains, "Train", lambda *a: made.append(a))
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(path)
    assert made == []


@pytest.mark.parametrize("ending", ["csv", "npz"])
def test_a_save_that_fails_keeps_the_old_file(tmp_path, monkeypatch, ending):
    path = tmp_path / f"spikes.{ending}"
    trains.save(path, some_trains())
    before = path.read_bytes()

    def full(*args, **kwargs):
        raise OSError("simulated: the disk is full")

    real = csv.writer

    class Writer:
        def __init__(self, file, **kwargs):
            self.rows = real(file, **kwargs)

        def writerow(self, row):
            if row[0] == "cell 2":
                full()
            self.rows.writerow(row)

    # a failure in the middle of the data, and one at the very end
    for target, name, fake in (
        (trains.csv, "writer", Writer),
        (zipfile.ZipFile, "open", full),
        (os, "replace", full),
    ):
        path.write_bytes(before)
        with monkeypatch.context() as patch:
            patch.setattr(target, name, fake)
            try:
                trains.save(path, some_trains()[:2])
            except OSError:
                pass
            else:
                continue  # this failure is not on the way of this format
        assert path.read_bytes() == before
        assert sorted(tmp_path.iterdir()) == [path]  # no draft is left


@pytest.mark.parametrize(
    "rows",
    [
        "cell,MSO,\ncell,MSO,",
        "cell,MSO,\ncell,MSO,5.0",
        "cell,MSO,\nother,MSO,1.0\ncell,MSO,5.0",
    ],
)
def test_a_silent_source_has_one_row(tmp_path, rows):
    path = tmp_path / "spikes.csv"
    path.write_text(f"source,population,time_ms\n{rows}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(path)


def test_a_file_at_the_limits_that_save_wrote_is_read(tmp_path, monkeypatch):
    monkeypatch.setattr(trains, "MAX_SPIKES", 3)
    monkeypatch.setattr(trains, "MAX_TRAINS", 3)
    full = (
        trains.Train("a", "MSO", [1.0, 2.0, 3.0]),
        trains.Train("b", "MSO"),
        trains.Train("c", "MSO"),
    )
    for ending in ("csv", "npz"):
        trains.save(tmp_path / f"s.{ending}", full)
        assert trains.load(tmp_path / f"s.{ending}") == full
    path = tmp_path / "more.csv"
    path.write_text(
        "source,population,time_ms\n" + "a,MSO,1.0\n" * 4, encoding="utf-8"
    )
    with pytest.raises(ValueError, match="more than 3 spikes"):
        trains.load(path)
    path.write_text(
        "source,population,time_ms\n"
        + "".join(f"{name},MSO,\n" for name in "abcd"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="more than 3 trains"):
        trains.load(path)


@pytest.mark.parametrize(
    "time", ["1_000.0", " 5.0", "5.0 ", "٥.٠", "0x10", "+5.0", "5.", ".5"]
)
def test_a_time_is_written_as_save_writes_it(tmp_path, time):
    path = tmp_path / "spikes.csv"
    path.write_text(
        f"source,population,time_ms\ncell,MSO,{time}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="row 2"):
        trains.load(path)


@pytest.mark.parametrize("time", [0.0, -0.0, 5e-324, 1e-300, 0.1 + 0.2, 1e9])
def test_every_time_that_save_writes_is_read(tmp_path, time):
    train = trains.Train("cell", "MSO", [time])
    for ending in ("csv", "npz"):
        trains.save(tmp_path / f"s.{ending}", [train])
        (back,) = trains.load(tmp_path / f"s.{ending}")[0].times_ms
        assert struct.pack("<d", back) == struct.pack("<d", time)


def given(cell, value=None):
    return value


def test_a_train_is_saved_in_a_batch_part(tmp_path):
    train = trains.Train("a", "MSO", [1.0, 2.5])
    msoaxon.batch_part(given, [Two()], tmp_path, 0, 1, workers=1, value=train)
    (row,) = msoaxon.join_batch(tmp_path)
    assert row["value"] == train
    assert type(row["value"]) is trains.Train


def test_a_crossing_lies_in_its_step():
    # t[i - 1] + 1.0 * (t[i] - t[i - 1]) can be one step above t[i]
    a, b = 3.3306690738754696e-16, 1.0000000000000007
    assert a + (b - a) > b
    above = math.nextafter(10.0, 11.0)
    (time,) = trains.crossing_times([a, b], [[0.0, 9.0], [0.0, above]], 2)
    assert a <= time <= b
    x = [[0.0, 9.0], [0.0, above], [0.0, -1.0], [0.0, 15.0]]
    first, second = trains.crossing_times([a, b, b, b], x, 2)
    assert first <= second == b
