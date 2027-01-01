"""Spike times with their source, and files of them (#610)."""

import contextlib
import io
import math
import os
import pathlib
import pickle
import re
import struct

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


def test_a_file_gives_back_the_same_trains(tmp_path):
    path = tmp_path / "spikes.csv"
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


def test_pickled_data_is_never_loaded(tmp_path):
    plain = tmp_path / "s.csv"
    plain.write_bytes(pickle.dumps(some_trains()))
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(plain)


def test_a_file_that_is_too_large_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "spikes.csv"
    trains.save(path, some_trains())
    monkeypatch.setattr(trains, "MAX_BYTES", path.stat().st_size - 1)
    with pytest.raises(ValueError, match="more than"):
        trains.load(path)


def test_too_many_trains_or_spikes_are_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(trains, "MAX_TRAINS", 2)
    with pytest.raises(ValueError, match="at most 2 trains"):
        trains.save(tmp_path / "s.csv", some_trains())
    monkeypatch.setattr(trains, "MAX_TRAINS", 3)
    monkeypatch.setattr(trains, "MAX_SPIKES", 4)
    with pytest.raises(ValueError, match="at most 4 spikes"):
        trains.save(tmp_path / "s.csv", some_trains())


@pytest.mark.parametrize(
    "name", ["spikes.txt", "spikes", "spikes.npy", "spikes.npz"]
)
def test_another_ending_is_refused(tmp_path, name):
    with pytest.raises(ValueError, match="CSV files only"):
        trains.save(tmp_path / name, some_trains())
    assert not (tmp_path / name).exists()
    with pytest.raises(ValueError, match="CSV files only"):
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


def test_no_train_is_made_of_a_file_with_too_many(tmp_path, monkeypatch):
    path = tmp_path / "s.csv"
    trains.save(path, [trains.Train(name, "MSO") for name in "abc"])
    monkeypatch.setattr(trains, "MAX_TRAINS", 2)
    made = []
    monkeypatch.setattr(trains, "Train", lambda *a: made.append(a))
    with pytest.raises(ValueError, match="no file of spike times"):
        trains.load(path)
    assert made == []


def halfway(folder):
    """An open() whose files in `folder` take half a write and then fail."""
    real = io.open

    class Half:
        def __init__(self, file):
            self.file = file

        def write(self, data):
            self.file.write(data[: len(data) // 2])
            self.file.flush()
            raise OSError(28, "simulated: no space left on device")

        def __enter__(self):
            return self

        def __exit__(self, *error):
            self.file.close()

    def opened(file, mode="r", *more, **kw):
        new = real(file, mode, *more, **kw)
        inside = folder in pathlib.Path(os.fspath(file)).resolve().parents
        return Half(new) if inside and set(mode) & set("wxa") else new

    return opened


def test_a_save_that_fails_in_the_middle_keeps_the_old_file(
    tmp_path, monkeypatch
):
    path = tmp_path / "spikes.csv"
    trains.save(path, some_trains())
    before = path.read_bytes()
    with monkeypatch.context() as patch:
        # Path.open calls io.open; a plain open() is builtins.open
        patch.setattr(io, "open", halfway(tmp_path.resolve()))
        patch.setattr("builtins.open", halfway(tmp_path.resolve()))
        with pytest.raises(OSError, match="no space"):
            trains.save(path, some_trains()[:2])
    assert path.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [path]  # no draft is left


def test_a_save_whose_last_step_fails_keeps_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "spikes.csv"
    trains.save(path, some_trains())
    before = path.read_bytes()

    def refused(*args, **kwargs):
        raise OSError("simulated: the file is in use")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", refused)
        # a save that does not replace the file as its last step has no
        # error here
        with pytest.raises(OSError, match="in use"):
            trains.save(path, some_trains()[:2])
    assert path.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [path]


def test_a_save_larger_than_load_reads_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "spikes.csv"
    trains.save(path, some_trains()[:1])
    before = path.read_bytes()
    monkeypatch.setattr(trains, "MAX_BYTES", len(before) + 5)
    with pytest.raises(ValueError, match="bytes"):
        trains.save(path, some_trains())
    assert path.read_bytes() == before
    assert sorted(tmp_path.iterdir()) == [path]
    trains.save(path, some_trains()[:1])  # at the limit or below: written
    assert trains.load(path) == some_trains()[:1]


def test_the_sources_keep_their_order(tmp_path):
    mixed = (
        trains.Train("m", "right", [2.0]),
        trains.Train("z", "left"),
        trains.Train("a", "right", [1.0, 3.0]),
        trains.Train("m", "left", [0.5]),
    )
    path = tmp_path / "spikes.csv"
    trains.save(path, mixed)
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    assert [row.split(",")[0] for row in rows] == ["m", "z", "a", "a", "m"]
    assert trains.load(path) == mixed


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
    trains.save(tmp_path / "s.csv", full)
    assert trains.load(tmp_path / "s.csv") == full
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


def one_time(tmp_path, time, encoding="utf-8"):
    path = tmp_path / "spikes.csv"
    path.write_text(
        f"source,population,time_ms\ncell,MSO,{time}\n", encoding=encoding
    )
    return path


@pytest.mark.parametrize(
    "time",
    ["1_000.0", "٥.٠", "0x10", "nan", "inf", "-inf", "5.0 5", "1e", "."],
)
def test_a_time_that_is_no_plain_decimal_number_is_refused(tmp_path, time):
    with pytest.raises(ValueError, match="row 2") as info:
        trains.load(one_time(tmp_path, time))
    # the refusal says what is expected, with an example
    assert "a decimal number in ms, for example 5.25 or 1e-05" in str(
        info.value
    )


@pytest.mark.parametrize(
    "time",
    ["1E-05", "1e5", "+5.0", "5.", ".5", " 5.25", "5.25 ", "1.25E+02", "5"],
)
def test_a_time_is_read_as_other_programs_write_it(tmp_path, time):
    (train,) = trains.load(one_time(tmp_path, time))
    assert train == trains.Train("cell", "MSO", [float(time)])


def test_a_file_with_a_byte_order_mark_is_read(tmp_path):
    path = one_time(tmp_path, "5.25", encoding="utf-8-sig")
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert trains.load(path) == (trains.Train("cell", "MSO", [5.25]),)


@pytest.mark.parametrize("time", [0.0, -0.0, 5e-324, 1e-300, 0.1 + 0.2, 1e9])
def test_every_time_that_save_writes_is_read(tmp_path, time):
    train = trains.Train("cell", "MSO", [time])
    trains.save(tmp_path / "s.csv", [train])
    (back,) = trains.load(tmp_path / "s.csv")[0].times_ms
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
