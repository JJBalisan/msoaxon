"""scripts/jing_deprivation.py: Jing et al 2025's scenario (#85).

The cells, the spike count, the bisection and the firing type are checked
on their own (the searches replaced where it matters); one cell runs for
real, and the whole script end to end (slow).
"""

import importlib.util
import json
import math
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from msoaxon import two

REPO = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "jing_deprivation.py"


def _script():
    spec = importlib.util.spec_from_file_location("jing_deprivation", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _script()


def test_the_cells_are_jing_s_scenario_on_goldwyn_s_targets():
    cells = script.cells()
    assert list(cells) == [
        "control",
        "deprived (Table 1, +50%)",
        "deprived (text, -50%)",
    ]
    goldwyn = {"r1": 8.5, "tau_est": 0.34, "gKHT": 0.0}
    assert cells["control"] == {**goldwyn, "gKHT2": 150.0}
    for name, g in (("Table 1, +50%", 225.0), ("text, -50%", 75.0)):
        assert cells[f"deprived ({name})"] == {
            **goldwyn,
            "klt_to_m": True,
            "gM2": 21.9,
            "axon_cap_scale": 1.5,
            "axon_leak_scale": 1.5,
            "gKHT2": g,
        }
    assert script.V0 == -58.0
    # the M current carries no temperature factor: gM2 is as given
    P = two.get_params(-58.0, 3, 1, "active-full", **cells["control"])
    D = two.get_params(
        -58.0, 3, 1, "active-full", **cells["deprived (Table 1, +50%)"]
    )
    assert (D.gM2, D.gKLT2, D.gKHT2) == (21.9, 0.0, 225.0)
    assert D.cap2 == pytest.approx(1.5 * P.cap2, rel=1e-12)
    assert D.glk2 == pytest.approx(1.5 * P.glk2, rel=1e-12)


def test_spikes_are_upward_crossings_of_minus_20_from_the_onset():
    t = np.arange(0.0, 70.0, 1.0)
    v = np.full(t.size, -58.0)
    v[5] = 0.0  # before the step: not counted
    v[20:23] = 10.0  # one spike, three samples above
    v[30] = -20.0  # exactly at -20 counts as above
    v[40] = -20.5  # below: no spike
    assert script.count_spikes(v, t) == 2
    # a trace already above at the onset counts once
    v2 = np.full(t.size, 0.0)
    assert script.count_spikes(v2, t) == 1


def test_smallest_bisects_to_the_resolution(monkeypatch):
    # a fake cell that spikes once from 1234.5 pA and twice from 3000
    def fake(kw, amp, mode):
        return (amp >= 1234.5) + (amp >= 3000.0)

    monkeypatch.setattr(script, "spikes", fake)
    one = script.smallest({}, 1, None)
    assert 1234.5 <= one < 1234.5 + script.RESOLUTION_PA
    two_ = script.smallest({}, 2, None)
    assert 3000.0 <= two_ < 3000.0 + script.RESOLUTION_PA
    assert math.isnan(script.smallest({}, 3, None))


@pytest.mark.parametrize(
    ("counts", "kind"),
    [([0, 0, 0], "silent"), ([0, 1, 1], "phasic"), ([0, 1, 3], "tonic")],
)
def test_firing_type(counts, kind):
    assert script.firing_type(counts) == kind


def test_markdown_shows_jing_s_targets_beside_each_row():
    row = {
        "cell": "deprived (text, -50%)",
        "gKHT2_nS": 75.0,
        "single_pA": 4263.0,
        "repetitive_pA": math.nan,
        "counts": [0] * 7,
        "counts_above": [1, 1, 1],
        "type": "phasic",
    }
    table = script.markdown([row]).splitlines()
    assert len(table) == 3
    assert table[2] == (
        "| deprived (text, -50%) | 75 | 4263 | - | 0 0 0 0 0 0 0 | 1 1 1 "
        "| phasic | 500 / 1250 / tonic |"
    )


def test_one_step_for_real():
    # the control cell does not spike at Jing's 2200 pA top step, and does
    # once at twice that
    kw = script.cells()["control"]
    assert script.spikes(kw, 2200.0, "exact") == 0
    assert script.spikes(kw, 8000.0, "exact") == 1


@pytest.mark.slow
def test_the_script_runs_end_to_end(tmp_path):
    r = subprocess.run(  # noqa: S603  (this interpreter on the repo's script)
        [
            sys.executable,
            str(SCRIPT),
            "--mode",
            "exact",
            "--out-dir",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    res = json.loads((tmp_path / "jing_deprivation.json").read_text())
    assert [row["cell"] for row in res["rows"]] == list(script.cells())
    for row in res["rows"]:
        assert row["single_pA"] is not None
        assert len(row["counts"]) == len(script.LADDER_PA)
