"""What a second review of batch parts found, each as a test (#346)."""

import compileall
import contextlib
import functools
import importlib
import inspect
import io
import os
import pathlib
import pkgutil
import re
import shutil
import subprocess
import sys
import warnings
from concurrent import futures
from multiprocessing import reduction

import numpy as np
import pytest
from test_batch_parts import bits

import msoaxon as m
from msoaxon import _parts, measure, synaptic

CELLS = [m.Two(node=i + 2) for i in range(4)]


def plus(cell, x=None):
    return cell.v0 + 1


# --- the package's own files -------------------------------------------------

PART = """
import sys
import msoaxon as m
from msoaxon import measure

if __name__ == "__main__":
    cells = [m.Two()] * 2
    if sys.argv[1] == "join":
        print(len(m.join_batch("saved")))
    else:
        k = int(sys.argv[1])
        m.batch_part(measure.passive_response, cells, "saved", k, 2, workers=1)
"""


@pytest.fixture
def copied(tmp_path):
    """A copy of the package that can be edited, and a run of a part with it."""
    shutil.copytree(
        os.path.dirname(m.__file__),
        tmp_path / "msoaxon",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    (tmp_path / "part.py").write_text(PART)

    def run(what):
        return subprocess.run(
            [sys.executable, "part.py", what],
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=100,
            check=False,
        )

    return tmp_path, run


def edit(path, old, new):
    text = path.read_text()
    assert old in text
    path.write_text(text.replace(old, new, 1))


def test_an_edit_of_the_package_is_another_batch(copied):
    folder, run = copied
    assert run("0").returncode == 0
    # files of an editor and of the system, not of the package
    with contextlib.suppress(OSError):  # Windows may refuse a link
        (folder / "msoaxon" / ".#measure.py").symlink_to("nowhere")
    (folder / "msoaxon" / "._measure.py").write_text("x")
    (folder / "saved" / "0.json").rename(folder / "0.json")
    text = (folder / "0.json").read_bytes()
    for path in (folder / "saved").iterdir():
        path.unlink()
    assert run("0").returncode == 0
    assert (folder / "saved" / "0.json").read_bytes() == text
    edit(folder / "msoaxon/measure.py", "amp: float = -2.0", "amp: float = -10")
    again = run("0")
    assert "different code (package)" in again.stderr
    assert run("1").returncode == 0  # it cannot see the other part
    assert "different code (package)" in run("join").stderr


def test_an_edit_after_the_import_is_refused(copied):
    """A module that is only then imported would be of the new files."""
    folder, run = copied
    edit(
        folder / "part.py",
        "if __name__",
        "with open(measure.__file__, 'a') as f:\n    f.write('# more\\n')\n\n"
        "if __name__",
    )
    assert "restart Python" in run("0").stderr
    assert not (folder / "saved").exists()


def test_a_worker_with_other_files_runs_nothing(tmp_path, monkeypatch):
    with m.process_pool(1) as pool:
        m.batch_part(plus, CELLS, tmp_path / "a", 0, 1, executor=pool)
        monkeypatch.setattr(_parts, "_package", lambda: "another")
        with pytest.raises(ValueError, match="row 0 was not saved"):
            m.batch_part(plus, CELLS, tmp_path / "b", 0, 1, executor=pool)
    assert saved(tmp_path / "b") == 0


def saved(folder):
    return sum(p.read_bytes().count(b'"value"') for p in folder.glob("*.rows"))


# --- a run that changes what it was given ------------------------------------


def scaled(cell, x):
    x *= 0.001
    return float(x[0])


def scaled_and_fails(cell, x):
    x *= 0.001
    raise MemoryError


def scaled_default(cell, x=np.ones(1)):  # noqa: B008
    x *= 0.001
    return float(x[0])


@pytest.mark.parametrize("fn", [scaled, scaled_and_fails, scaled_default])
@pytest.mark.parametrize("cells", [CELLS, CELLS[:1]])
@pytest.mark.parametrize("where", ["here", "threads", "processes"])
def test_a_run_that_changes_its_arguments(tmp_path, fn, cells, where):
    """Its own row is not saved either: a part is then like any other."""
    kw = {} if fn is scaled_default else {"x": np.ones(1)}
    scaled_default.__defaults__[0][:] = 1
    if where == "here":
        kw["workers"] = 1
    pool = futures.ThreadPoolExecutor if where == "threads" else m.process_pool
    with pool(1) as executor:
        if where != "here":
            kw["executor"] = executor
        with pytest.raises(ValueError, match="row 0 was not saved"):
            m.batch_part(fn, cells, tmp_path, 0, 1, **kw)
    assert saved(tmp_path) == 0


# --- warnings that a filter makes errors -------------------------------------


def warns(cell):
    if cell.node == 3:
        warnings.warn("odd", m.StimulusWarning, stacklevel=1)
    return 1.0


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("category", [Warning, m.StimulusWarning])
def test_a_filter_that_makes_a_warning_an_error(tmp_path, workers, category):
    args = (warns, CELLS[:2], tmp_path, 0, 1)
    if workers == 2:  # a worker has the filters it is started with
        args = (deferred, *args[1:])
    with warnings.catch_warnings():
        warnings.simplefilter("error", category)
        with pytest.raises(ValueError, match="row 1 .*filter.*StimulusWarning"):
            m.batch_part(*args, workers=workers)
    assert b"StimulusWarning" not in b"".join(
        p.read_bytes() for p in tmp_path.glob("*.rows")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = m.batch_part(*args, workers=1)
    assert [row["error"] for row in rows] == [None, None]
    assert bits(m.join_batch(tmp_path)) == bits(rows)


def deferred(cell):
    if cell.node == 3:
        m._common.warn_deferred("odd", m.StimulusWarning)
    return 1.0


# --- complex numbers, and every public function of a cell --------------------


def give(cell, x):
    return x


@pytest.mark.parametrize(
    "x",
    [
        *(1 + 2j, complex(-0.0, 0.0), complex(0.0, -0.0), [1j, (0j,)]),
        *(complex(float("nan"), float("-inf")), np.complex128(1 - 1j)),
    ],
)
def test_a_complex_number(tmp_path, x):
    (want,) = m.batch(give, CELLS[:1], workers=1, x=x)
    m.batch_part(give, CELLS[:1], tmp_path, 0, 1, workers=1, x=x)
    (got,) = m.join_batch(tmp_path)
    assert parts(got["value"]) == parts(want["value"]) == parts(x)


def parts(x):
    if isinstance(x, complex):
        return type(x), bits(x.real), bits(x.imag)
    return type(x), [parts(v) for v in x]


def functions_of_a_cell():
    found = {"run": m.run}
    for info in pkgutil.iter_modules(m.__path__):
        if info.name.startswith("_"):
            continue
        for name, fn in vars(
            importlib.import_module(f"msoaxon.{info.name}")
        ).items():
            if (
                not name.startswith("_")
                and inspect.isfunction(fn)
                and next(iter(inspect.signature(fn).parameters), "") == "cell"
            ):
                found[name] = fn
    return found


PUBLIC = functions_of_a_cell()
FEW = {"delays": [0.0], "n_trials": 2}
# what each needs, and what makes it quick; a new one has to be added here
SETTINGS = {
    "run": {"stim": "step", "start": 1, "stop": 2, "amp": 9, "t_end": 3},
    "coincident_threshold": {},
    "coincident_threshold_curve": {"delays": [0.0]},
    "coincidence_window": {"margin": 1.2, "delay_tol": 0.1},
    "lowest_threshold": {"span": 0.1, "delay_tol": 0.05},
    "coincidence_window_edges": {
        "margin": 1.2,
        "events": synaptic.PairSource(),
        "delay_tol": 0.1,
    },
    "axon_spike_height": {},
    "spike_criterion": {"criterion": 10.0},
    "calibrated_gna2": {"target": 40.0, "samples": 3, "rel_tol": 0.1},
    "spike_probability": {**FEW, "amp": 60.0},
    "spiking_trials": {"event_lists": [[synaptic.Event(1.0)]]},
    "bilateral_spike_probability": FEW,
    "fibre_window": {**FEW, "repeats": 1},
    "itd_tuning": {"itds": [0.0], "n_trials": 2},
    "prepulse_coincident_thresholds": {"pre_dts": (-0.5,)},
    "initiation_fractions": {"t_end": 5.0},
    "passive_response": {"n_grid": 2001},
    "train_resistance": {"n": 1},
    "soma_impedance": {"freq": 500.0, "cycles": 2},
    "sine_threshold_current": {"freq": 500.0, "dur": 5.0, "rel_tol": 0.1},
    "epsg_train_threshold_conductance": {
        "freq": 500.0,
        "dur": 5.0,
        "rel_tol": 0.1,
    },
    "subthreshold_resonance_scan": {"freqs": (200.0, 400.0), "n_fine": 3},
    "spike_resonance_scan": {"freqs": (200.0, 400.0), "n_fine": 3},
    "epsg_resonance_scan": {"freqs": (200.0, 400.0), "n_fine": 3},
    "step_fires": {"amp": 100.0},
    "step_response": {"amp": 100.0},
    "rheobase_current": {},
    "ap_amplitude": {"amp": 5000.0, "with_trace": True},
}


@pytest.mark.parametrize("name", sorted({*PUBLIC, *SETTINGS}))
def test_every_public_function_of_a_cell(tmp_path, name):
    cell = m.Multi() if name == "initiation_fractions" else m.Two()
    args = (PUBLIC[name], [cell])
    kw = {"workers": 1, **SETTINGS[name]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = m.batch(*args, **kw)
        m.batch_part(*args, tmp_path, 0, 1, **kw)
    assert want[0]["error"] is None
    assert bits(m.join_batch(tmp_path)) == bits(want)


# --- what is refused, in words -----------------------------------------------


def test_a_partial_with_attributes_of_its_own(tmp_path):
    partial = functools.partial(plus, x=1)
    partial.scale = 2
    with pytest.raises(TypeError, match="functools.partial"):
        m.batch_part(partial, CELLS, tmp_path / "x", 0, 1, workers=1)
    with pytest.raises(TypeError, match="functools.partial"):
        m.batch_part(give, CELLS, tmp_path / "x", 0, 1, workers=1, x=partial)
    assert not (tmp_path / "x").exists()


def fixed():
    x = np.arange(3.0)
    x.setflags(write=False)
    return x


GRID = np.arange(24.0).reshape(2, 3, 4)
SHAPED = {
    "read-only": fixed(),
    "a view with gaps or moved axes": GRID[0, :, ::2],
    "reversed": np.arange(3.0)[::-1],
    "broadcast": np.broadcast_to(np.arange(3.0), (2, 3)),
    "not aligned": np.frombuffer(bytearray(17), "f8", 2, offset=1),
}


def odd_default(cell, x=0):
    return 1.0


@pytest.mark.parametrize("fault", SHAPED)
def test_a_refused_array_is_named_with_the_way_out(tmp_path, fault):
    x = SHAPED[fault]
    odd_default.__defaults__ = (x,)

    def refusal(quantity, **kw):
        with pytest.raises(TypeError) as e:
            m.batch_part(quantity, CELLS, tmp_path / "x", 0, 1, **kw)
        assert not (tmp_path / "x").exists()
        return str(e.value)

    assert f"x is {fault}; pass x.copy()" in refusal(give, x=x)
    assert f"x[1]['a'] is {fault}; pass x[1]['a'].copy()" in refusal(
        give, x=[0, {"a": x}]
    )
    assert f"x is {fault}; pass x.copy()" in refusal(
        functools.partial(give, x=x)
    )
    assert f"odd_default.__defaults__[0] is {fault};" in refusal(odd_default)
    m.batch_part(give, CELLS, tmp_path / "y", 0, 1, workers=1, x=x.copy())


@pytest.mark.parametrize(
    "x", [np.arange(3, dtype=">i4"), np.array([None]), np.longdouble(1)]
)
def test_a_refused_type_is_named(tmp_path, x):
    with pytest.raises(TypeError, match=re.escape("x[0]: ")):
        m.batch_part(give, CELLS, tmp_path / "x", 0, 1, x=[x])


# --- with main's handling of a fork server that died (#584) ------------------


@pytest.mark.skipif(sys.platform == "win32", reason="no fork server")
def test_a_fork_server_that_died(tmp_path, monkeypatch):
    class Socket:
        def sendmsg(self, *args):
            pass

        def recv(self, size):
            return b""  # the server has gone

    monkeypatch.setattr(reduction, "ACKNOWLEDGE", True, raising=False)
    with m.process_pool(1) as pool:
        monkeypatch.setattr(
            pool, "_spawn_process", lambda: reduction.sendfds(Socket(), [])
        )
        with pytest.raises(
            futures.process.BrokenProcessPool, match="usual cause"
        ):
            m.batch_part(plus, CELLS, tmp_path, 0, 1, executor=pool)


def test_the_package_is_hashed_once(tmp_path, monkeypatch):
    m.batch_part(measure.passive_response, [], tmp_path, 0, 1)
    monkeypatch.setattr(_parts, "_files", None)
    m.batch_part(measure.passive_response, [], tmp_path, 0, 1)


def test_every_module_is_imported_before_the_files_are_compared():
    """But plotting, which needs matplotlib and computes nothing."""
    code = (
        "import pkgutil, sys, msoaxon; msoaxon._parts._package(); print(*("
        "i.name for i in pkgutil.iter_modules(msoaxon.__path__) "
        "if 'msoaxon.' + i.name not in sys.modules))"
    )
    cmd = [sys.executable, "-c", code]
    assert subprocess.check_output(cmd, text=True, timeout=60) == "plotting\n"


# --- a third review ----------------------------------------------------------


def test_files_that_are_not_the_packages_do_not_count(copied):
    folder, run = copied
    assert run("0").returncode == 0
    package = folder / "msoaxon"
    for name in (
        ".vscode/settings.json",
        ".ipynb_checkpoints/measure-checkpoint.py",
        "data/.ipynb_checkpoints/coupling-checkpoint.json",
        "notes/other.py",
    ):
        (package / name).parent.mkdir(exist_ok=True)
        (package / name).write_text("1")
    assert run("1").returncode == 0
    assert run("join").stdout == "2\n"
    edit(package / "data/coupling.json", "{", "{ ")
    assert "different code (package)" in run("0").stderr


def test_an_edit_of_a_channel_file_is_another_batch(copied):
    folder, run = copied
    assert run("0").returncode == 0
    edit(folder / "msoaxon/data/channels/klt.json", "{", "{ ")
    assert "different code (package)" in run("0").stderr


def test_an_edit_of_a_model_card_is_another_batch(copied):
    folder, run = copied
    assert run("0").returncode == 0
    edit(folder / "msoaxon/data/cards/two.json", "{", "{ ")
    assert "different code (package)" in run("0").stderr


def test_every_module_and_data_file_is_in_a_folder_that_counts():
    root = pathlib.Path(m.__file__).parent
    files = [
        path.relative_to(root)
        for suffix in ("py", "json")
        for path in root.rglob(f"*.{suffix}")
    ]
    folders = {f.parent for f in files if not str(f).startswith(".")}
    data = pathlib.Path("data")
    assert folders == {
        pathlib.Path(),
        data,
        data / "cards",
        data / "channels",
    }


def test_a_package_without_its_source_is_refused(copied):
    folder, run = copied
    compileall.compile_dir(folder / "msoaxon", legacy=True, quiet=2)
    for path in (folder / "msoaxon").glob("*.py"):
        path.unlink()
    assert "source files" in run("0").stderr
    assert not (folder / "saved").exists()


def test_unfinished_and_missing_parts_are_named_at_once(tmp_path):
    for k in (0, 1, 3):
        m.batch_part(plus, CELLS * 3, tmp_path, k, 5, workers=1)
    (path,) = tmp_path.glob("1-*.rows")
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match=r"3 of 5 parts .*: 1, 2, 4\. "):
        m.join_batch(tmp_path)
    m.batch_part(plus, CELLS, tmp_path / "many", 7, 2**32, workers=1)
    m.batch_part(plus, CELLS, tmp_path / "many", 1, 2**32, workers=1)
    next((tmp_path / "many").glob("1-*.rows")).unlink()
    some = r"4294967295 of 4294967296 .*: 0, 1, 2, 3, 4, 5, 6, 8, 9, 10, \.\.\."
    with pytest.raises(ValueError, match=some):
        m.join_batch(tmp_path / "many")


def test_a_journal_that_grows_while_it_is_read(tmp_path, monkeypatch):
    """As one that is being copied: its last record is not there yet."""
    m.batch_part(plus, CELLS, tmp_path, 0, 1, workers=1)
    (path,) = tmp_path.glob("*.rows")
    whole = path.read_bytes()
    there = 0

    class Growing(io.BytesIO):
        """Ends at `there` in one read, and has it all in the next."""

        def read(self, size):
            at = self.tell()
            if at < there < at + size:
                size = there - at
            return super().read(size)

    opened = _parts._open
    monkeypatch.setattr(
        _parts,
        "_open",
        lambda p: Growing(whole) if p.suffix == ".rows" else opened(p),
    )
    cut = 0
    for there in range(1, len(whole)):  # noqa: B007
        try:
            m.join_batch(tmp_path)  # cut between two reads, it has all rows
        except ValueError as e:
            assert "not finished: 0" in str(e)  # never that it is damaged
            cut += 1
    assert cut > len(whole) / 2
