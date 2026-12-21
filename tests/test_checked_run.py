"""scripts/checked_run.py: no script reads a trace with a gap in it (#28)."""

import ast
import pathlib

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, _fast, multi, two

SCRIPTS = pathlib.Path(__file__).resolve().parents[1] / "scripts"
STEP = ("step", 5.0, 10.0, 4000.0, 15.0)


def test_a_whole_trace_is_handed_on(load_script):
    t, x = load_script("checked_run").run(Two(), *STEP)
    want_t, want_x = msoaxon.run(Two(), *STEP)
    assert (t == want_t).all()
    assert (x == want_x).all()


def _nan_time(t, x):
    t[5] = np.nan


def _nan_state(t, x):
    x[5, -1] = np.nan


def _infinite(t, x):
    x[5, 0] = np.inf


def _back(t, x):
    t[5] = t[3]


def _twice(t, x):
    t[5] = t[4]


BROKEN = {_nan_time: "missing", _nan_state: "missing", _infinite: "missing"}
BROKEN |= dict.fromkeys((_back, _twice), "does not increase")


@pytest.mark.parametrize("damage", BROKEN)
def test_a_damaged_trace_is_refused(load_script, damage):
    t, x = (np.array(a) for a in msoaxon.run(Two(), *STEP))
    damage(t, x)
    with pytest.raises(RuntimeError, match=BROKEN[damage]):
        load_script("checked_run").whole(t, x, 15.0, x.shape[1])


CELLS = [
    Two(),
    Two(params={"gM2": 5.0}),
    Two(params={"gKHT2": 5.0}),
    Two(params=two.KHURANA_2011_H),
    Multi(),
    Multi(membrane={"ais_m_density": 1e7}),
    Multi(membrane=multi.KHURANA_2011_H),
    Multi(morph=multi.with_dendrites()),
]


@pytest.mark.parametrize("cell", CELLS)
def test_a_lost_column_is_refused(load_script, monkeypatch, cell):
    """Both modes' first column gone moved the node by one, unseen."""
    checked = load_script("checked_run")
    _, x = checked.run(cell, "step", 1.0, 2.0, 100.0, 3.0)
    assert x.shape[1] == checked.states(cell)
    for part in (slice(1, None), slice(-1)):
        with monkeypatch.context() as m:
            _damaged(m, msoaxon, "run", lambda t, x, p=part: (t, x[:, p]))
            with pytest.raises(RuntimeError, match="states"):
                checked.run(cell, "step", 1.0, 2.0, 100.0, 3.0)


@pytest.mark.skipif(not _fast.available(), reason="needs the fast extra")
def test_a_lost_column_fails_the_random_sweep(
    load_script, monkeypatch, tmp_path
):
    """It reported 0.045 times the tolerance in place of 0.206, and exit 0."""
    script = load_script("random_sweep")
    _damaged(monkeypatch, msoaxon, "run", lambda t, x: (t, x[:, 1:]))
    args = ["--runs", "1", "--workers", "1", "--out-dir", str(tmp_path)]
    with pytest.raises(SystemExit) as e:
        script.main(args)
    assert e.value.code == 1


def test_a_trace_that_lacks_an_end_is_refused(load_script):
    whole = load_script("checked_run").whole
    t, x = msoaxon.run(Two(), *STEP)
    for part in (slice(1, None), slice(-1), slice(0)):
        with pytest.raises(RuntimeError, match="does not cover 0 to 15.0 ms"):
            whole(t[part], x[part], 15.0, x.shape[1])
    with pytest.raises(RuntimeError, match="missing"):
        whole(t, x[:-1], 15.0, x.shape[1])


RUNS = ("run", "mso_axon", "two_cpt", "run_model")


def _own_runs(source):
    """Where `source` names one of the package's runs, under any name.

    Each name is followed to what it was imported or assigned as, so calls and
    uses such as functools.partial(run, cell) both count.
    """
    tree = ast.parse(source)
    known = {}

    def full(node):
        if isinstance(node, ast.Name):
            return known.get(node.id, "")
        if isinstance(node, ast.Attribute) and (head := full(node.value)):
            return f"{head}.{node.attr}"
        return ""

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                top = a.name.split(".")[0]
                known[a.asname or top] = a.name if a.asname else top
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                known[a.asname or a.name] = f"{node.module}.{a.name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and (value := full(node.value)):
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            known |= dict.fromkeys(names, value)
    found = []
    for node in ast.walk(tree):
        path = full(node).split(".")
        if path[0] == "msoaxon" and path[-1] in (*RUNS, "*"):
            found.append((node.lineno, ".".join(path)))
    if "msoaxon.*" in known.values():
        found.append((0, "msoaxon.*"))
    return found


@pytest.mark.parametrize(
    "source",
    [
        "import msoaxon\nmsoaxon.run(c)",
        "import msoaxon as m\nm.run(c)",
        "from msoaxon import run\nrun(c)",
        "from msoaxon import run as go\ngo(c)",
        "def f():\n    from msoaxon import run\n    run(c)",
        "import msoaxon\ngo = msoaxon.run\ngo(c)",
        "import msoaxon\nfunctools.partial(msoaxon.run, c)",
        "from msoaxon import two\ntwo.two_cpt(c)",
        "from msoaxon import two as t\nt.two_cpt(c)",
        "from msoaxon.two import two_cpt\ntwo_cpt(c)",
        "import msoaxon.multi\nmsoaxon.multi.mso_axon(c)",
        "import msoaxon.multi as mu\nmu.mso_axon(c)",
        "from msoaxon import _dispatch\n_dispatch.run_model(c)",
        "from msoaxon import *\nrun(c)",
    ],
)
def test_every_spelling_of_a_run_is_found(source):
    assert _own_runs(source)


@pytest.mark.parametrize(
    "source",
    ["checked.run(c)", "import subprocess\nsubprocess.run(c)", "run(c)"],
)
def test_another_run_is_not_the_package_s(source):
    assert not _own_runs(source)


def test_the_scripts_take_every_trace_from_it():
    """A run of their own would be read unchecked."""
    for name in ("text_numbers", "random_sweep", "axon_geometry"):
        text = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
        assert "checked.run(" in text
        assert not _own_runs(text), name
    text = (SCRIPTS / "jing_deprivation.py").read_text(encoding="utf-8")
    assert len(_own_runs(text)) == text.count("checked.whole(*trace") == 1


def _damaged(monkeypatch, module, name, damage):
    """Lets `damage` change a copy of every trace of module.name."""
    real = getattr(module, name)

    def run(*args, **kw):
        t, x = (np.array(a) for a in real(*args, **kw))
        return damage(t, x)

    monkeypatch.setattr(module, name, run)


def test_a_nan_in_jing_s_axon_is_not_one_spike_less(load_script, monkeypatch):
    """It is not above -20 mV, so a spike could be lost or cut in two."""
    script = load_script("jing_deprivation")
    kw = script.cells()["control"]

    def damage(t, x):
        x[np.argmax(x[:, 1]), 1] = np.nan
        return t, x

    _damaged(monkeypatch, two, "two_cpt", damage)
    with pytest.raises(RuntimeError, match="missing"):
        script.spikes(kw, 4000.0, None)


def test_a_spike_s_first_sample_cannot_go_missing(load_script, monkeypatch):
    """A nan is not above the criterion, so the spike seemed to fire later."""
    tn = load_script("text_numbers")

    def damage(t, x):
        if t[-1] == 20.0:  # the run that the firing time is read from
            axon = 1 if x.shape[1] < 45 else 2
            x[np.argmax(x[:, axon] - x[:, 0] >= tn.co.FACTOR), 0] = np.nan
        return t, x

    _damaged(monkeypatch, msoaxon, "run", damage)
    with pytest.raises(RuntimeError, match="missing"):
        tn.pair_spikes()


def test_a_nan_in_the_geometry_s_pair_is_refused(load_script, monkeypatch):
    script = load_script("axon_geometry")

    def damage(t, x):
        x[len(t) // 2, 44] = np.nan
        return t, x

    _damaged(monkeypatch, msoaxon, "run", damage)
    with pytest.raises(RuntimeError, match="missing"):
        script.pair_run(script.make_cell({}), 60.0)
    with pytest.raises(RuntimeError, match="missing"):
        script.sustained_run({}, script.DRIVES[0], 1, 20.0)
