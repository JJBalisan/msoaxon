"""scripts/checked_run.py: no script reads a trace with a gap in it (#28)."""

import pathlib
import re

import numpy as np
import pytest

import msoaxon
from msoaxon import Two, two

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
        load_script("checked_run").whole(t, x, 15.0)


def test_a_trace_that_lacks_an_end_is_refused(load_script):
    whole = load_script("checked_run").whole
    t, x = msoaxon.run(Two(), *STEP)
    for part in (slice(1, None), slice(-1), slice(0)):
        with pytest.raises(RuntimeError, match="does not cover 0 to 15.0 ms"):
            whole(t[part], x[part], 15.0)
    with pytest.raises(RuntimeError, match="missing"):
        whole(t, x[:-1], 15.0)


def test_the_scripts_take_every_trace_from_it():
    """A run of their own would be read unchecked."""
    call = re.compile(r"\b(msoaxon\.run|mso_axon|two_cpt|run_model)\(")
    for name in ("text_numbers", "random_sweep", "axon_geometry"):
        text = (SCRIPTS / f"{name}.py").read_text(encoding="utf-8")
        assert "checked.run(" in text
        assert not call.search(text), name
    text = (SCRIPTS / "jing_deprivation.py").read_text(encoding="utf-8")
    assert len(call.findall(text)) == text.count("checked.whole(*trace") == 1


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
