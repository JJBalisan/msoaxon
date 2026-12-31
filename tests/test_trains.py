"""Spike times with their source, and files of them (#610)."""

import contextlib
import io
import pathlib
import pickle
import re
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
    # far from tipping too: 120 nS each, where about 48 nS fires the cell.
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
        ("cell,MSO,nan", "from 0 to"),
        ("cell,MSO,inf", "from 0 to"),
        ("cell,MSO,-1.0", "from 0 to"),
        ("cell,MSO,2e9", "from 0 to"),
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
