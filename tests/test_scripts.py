"""End-to-end runs of the analysis scripts in their quick modes.

--quick coarsens grids and tolerances without changing code paths, so each run
exercises the same code as a full one in seconds. The assertions are invariants
that survive the coarse settings (orderings, broad ranges), not exact values;
the full-mode numbers are documented in PYTHON.md.
"""

import json
import math
import pathlib
import re
import subprocess
import sys

import matplotlib.image
import pytest
import script_env

REPO = pathlib.Path(__file__).resolve().parents[1]

# The scripts don't depend on the Python version, so CI runs these on one
# version only (deselect locally with -m "not slow"). na_availability's
# --quick (pooled; no searches where a rest is unsteady, which cost minutes)
# took 47-56 s wall on 4 workers, 90 CPU-s, with
# this machine at a load average of ~215, while its 45-compartment -58 mV rest
# fired; since #128 every rest is steady and it runs every search (94.5 s
# wall, Rust extension built, load average ~150).
pytestmark = pytest.mark.slow


def run_script(name, *args):
    r = subprocess.run(
        [sys.executable, str(REPO / "scripts" / name), *map(str, args)],
        capture_output=True,
        text=True,
        env=script_env.script_env(),
        check=False,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def assert_says_its_run(res, script, seeds, **args):
    """448: a table's JSON names its script, version, arguments and seeds."""
    meta = res["meta"]
    assert meta["script"] == script and meta["version"]
    assert meta["seeds"] == seeds
    assert args.items() <= meta["args"].items()


def assert_replots(script, json_path):
    """--replot redraws a figure from a copy of its JSON (#139).

    The redrawn PNG has the original's size, the JSON is left as it was,
    and it records the run that made it.
    """
    copy = json_path.parent / "replot" / json_path.name
    copy.parent.mkdir(exist_ok=True)
    copy.write_text(json_path.read_text())
    run_script(script, "--replot", copy)
    shapes = [
        matplotlib.image.imread(p.with_suffix(".png")).shape
        for p in (json_path, copy)
    ]
    assert shapes[0] == shapes[1]
    assert json.loads(copy.read_text()) == json.loads(json_path.read_text())
    meta = json.loads(json_path.read_text())["meta"]
    assert meta["script"] == script
    assert meta["version"]
    assert "out_dir" in meta["args"] or "out" in meta["args"]


@pytest.mark.parametrize(
    "flags, rin_range",
    [
        ((), (2.0, 3.5)),  # totals conserved (default): 2.6 MOhm
        (("--klt-from-soma", "--dendrite-ra", 200), (4.0, 6.0)),  # 5.0 MOhm
    ],
    ids=["default", "klt-from-soma-ra200"],
)
def test_dendrites_script(tmp_path, flags, rin_range):
    run_script("dendrites.py", "--quick", "--out-dir", tmp_path, *flags)
    res = json.loads((tmp_path / "dendrites.json").read_text())
    assert_replots("dendrites.py", tmp_path / "dendrites.json")
    # B's waveforms and E's curves are kept for the replot
    assert set(res["B_traces"]) == set(res["B_epsp"])
    assert len(res["E_curves"]) == 3  # delays and the two kinetics
    assert res["meta"]["args"]["klt_from_soma"] == ("--klt-from-soma" in flags)
    for ext in ("png", "pdf"):
        assert (tmp_path / f"dendrites.{ext}").stat().st_size > 0

    assert (
        rin_range[0]
        < res["A_rin_tau"]["dendritic"]["rin_steady"]
        < rin_range[1]
    )
    B = res[
        "B_epsp"
    ]  # attenuation along the cable, sharpening by dendritic KLT
    assert (
        B["dendritic, EPSG distal (180 um)"]["amp"]
        < B["dendritic, EPSG mid-dendrite (100 um)"]["amp"]
        < B["dendritic, EPSG at soma"]["amp"]
    )
    assert (
        B["mid-dendrite, dendritic KLT removed"]["half_width_us"]
        > B["dendritic, EPSG mid-dendrite (100 um)"]["half_width_us"]
    )
    C = res["C_threshold"]  # Scott et al 2010: bilateral beats unilateral
    assert (
        C["bilateral (one EPSG per dendrite)"]
        < C["unilateral (both on the lateral dendrite)"]
    )
    assert math.isclose(C["both at the soma, lumped model"], 48.0, rel_tol=0.02)
    assert 0.9 < res["D_summation"]["ratio"] < 1.1  # near-linear summation
    for widths in res["E_window_bilateral_dendritic_us"].values():
        assert 50 < widths["margin_0.03"] < 400
    G = res["G_somatic_spike"]
    assert math.isfinite(G["rheobase_pA"])
    assert G["amplitudes_mV"]["3.0"] > G["amplitudes_mV"]["1.5"] > 5


def test_coincidence_window_script(tmp_path):
    run_script(
        "coincidence_window.py", "--quick", "--trials", 8, "--out-dir", tmp_path
    )
    res = json.loads((tmp_path / "coincidence_window.json").read_text())
    assert_replots(
        "coincidence_window.py", tmp_path / "coincidence_window.json"
    )
    for ext in ("png", "pdf"):
        assert (tmp_path / f"coincidence_window.{ext}").stat().st_size > 0

    rows = {(r["model"], r["epsg"]): r for r in res["half_widths_us"]}
    assert len(rows) == 6  # 3 model configurations x 2 EPSG kinetics
    lumped = rows["45-compartment", "model EPSG (decay 0.18 ms)"]
    assert math.isclose(lumped["threshold0"], 48.0, rel_tol=0.02)
    for r in rows.values():
        assert 50 < r["margin_0.03"] < 400
        assert (
            r["margin_0.005"] < r["margin_0.03"]
        )  # larger inputs stay above threshold longer
    for key, (amp_cv, jitter) in (
        ("noisy_check", (0.01, 0.005)),
        ("noisy_check_default_noise", (0.03, 0.015)),
    ):
        noisy = res[key]
        assert (noisy["amp_cv"], noisy["jitter_ms"]) == (amp_cv, jitter)
        assert noisy["n_trials"] == 8
        assert 0 < noisy["peak_probability"] <= 1
        # nan when the few quick trials never fall below half: must still be
        # written
        assert isinstance(noisy["half_width_us"], float)


def test_somatic_spike_script(tmp_path):
    run_script("somatic_spike.py", "--quick", "--out-dir", tmp_path)
    res = json.loads((tmp_path / "somatic_spike.json").read_text())
    assert_replots("somatic_spike.py", tmp_path / "somatic_spike.json")
    del res["meta"]
    for case in res.values():  # the traces the figure draws are kept
        for s in case["spikes"]:
            assert len(s["trace"]["t_ms"]) == len(s["trace"]["soma_mV"]) > 10
            assert min(s["trace"]["t_ms"]) >= 4.8
    for ext in ("png", "pdf"):
        assert (tmp_path / f"somatic_spike.{ext}").stat().st_size > 0

    assert len(res) == 3
    control = res["45-compartment (msoAxon.m)"]
    dtx = res["45-compartment, KLT blocked at soma + AIS (dendrotoxin)"]
    for case in res.values():
        amps = [s["amplitude"] for s in case["spikes"]]
        assert [s["multiple"] for s in case["spikes"]] == [1.5, 3.0]
        assert amps[1] > amps[0] > 0  # graded with the stimulus
    # Scott et al 2005: blocking KLT lowers rheobase and enlarges the spike
    assert dtx["rheobase_pA"] < control["rheobase_pA"]
    assert dtx["spikes"][0]["amplitude"] > control["spikes"][0]["amplitude"]


def test_resonance_script(tmp_path):
    run_script("resonance.py", "--quick", "--out-dir", tmp_path)
    res = json.loads((tmp_path / "resonance.json").read_text())
    assert_replots("resonance.py", tmp_path / "resonance.json")
    for ext in ("png", "pdf"):
        assert (tmp_path / f"resonance.{ext}").stat().st_size > 0

    assert res["quick"]
    assert res["targets_hz"] == {
        "subthreshold": 242.0,
        "spike": 285.0,
        "epsg": 317.0,
    }
    arms = res["results"]
    assert len(arms) == 3
    klt = arms["45-compartment (msoAxon.m)"]
    leak = arms["45-compartment, KLT replaced by its slope conductance"]
    two = arms["2-compartment (TwoCpt.m)"]
    for arm in (klt, two):  # resonant, in the same range as the paper's
        assert arm["subthreshold"]["resonant"]
        assert 200 < arm["subthreshold"]["f_res"] < 500
        assert arm["subthreshold"]["q"] > 1.5
        assert arm["epsg"]["resonant"]
    assert klt["spike"]["resonant"]
    # KLT replaced by a leak: low-pass, and no threshold minimum
    assert not leak["subthreshold"]["resonant"]
    assert leak["subthreshold"]["q"] < 1.05
    assert not leak["spike"]["resonant"]
    assert not leak["epsg"]["resonant"]
    # the slope leak keeps the steady input resistance (to ~10%)
    assert leak["rin"]["rin_steady"] == pytest.approx(
        klt["rin"]["rin_steady"], rel=0.15
    )


def test_na_availability_script(tmp_path):
    run_script("na_availability.py", "--quick", "--out-dir", tmp_path)
    res = json.loads((tmp_path / "na_availability.json").read_text())

    assert_says_its_run(res, "na_availability.py", [], quick=True)
    assert set(res) == {"45-compartment", "2-compartment", "meta"}
    del res["meta"]
    for cells in res.values():
        assert [(c["rest_mV"], c["vhalf_mV"]) for c in cells] == [
            (-68.0, -62.5),
            (-68.0, -77.0),
            (-58.0, -62.5),
            (-58.0, -77.0),
        ]
        # the issue's table: 1 - hinf at rest with the model's own slope
        got = [round(c["inactivated"], 2) for c in cells]
        assert got == [0.33, 0.76, 0.64, 0.92]
        for c in cells:
            # Rin is read from a step only where the rest is steady
            # (RIPPLE_MAX = 0.01 mV in the script)
            assert (c["rin_steady_MOhm"] is None) == (
                c["rest_ripple_mV"] >= 0.01
            )
            if c["rheobase_pA"] is None:
                continue  # --quick skips the searches at an unsteady rest
            assert 50 < c["window_3pct_us"] < 400
            assert 100 < c["epsp_half_width_us"] < 2000
        # less available Na at rest takes more current to fire
        for lo, hi in ((0, 1), (2, 3)):
            if cells[lo]["rheobase_pA"] and cells[hi]["rheobase_pA"]:
                assert cells[hi]["rheobase_pA"] > cells[lo]["rheobase_pA"]
    # the default cells are the published ones (PYTHON.md: 3.8 nA, 2.4 MOhm)
    for model in res.values():
        assert math.isclose(model[0]["rheobase_pA"], 3800, rel_tol=0.03)
        assert math.isclose(model[0]["rin_steady_MOhm"], 2.4, rel_tol=0.05)
    # the 2-compartment model is steady at both rests
    assert all(c["rin_steady_MOhm"] for c in res["2-compartment"])


def test_making_threshold_graphs_script(tmp_path):
    out = run_script(
        "making_threshold_graphs.py",
        "--only",
        "sine",
        "--points",
        1,
        "--node",
        3,
        "--per-stimulus",
        "--out-dir",
        tmp_path,
    )
    # one sweep point, BinarySearch.m's rounding to 10 (unrounded: 11054.08 /
    # 11563.11, see test_analysis.py). One flipped search decision (~1.8) can
    # carry 11054.08 past 11055 and round it to 11060, so compare within one
    # rounding step (rel 1e-3) rather than the printed text
    multi = re.search(r"sine node 3: multi=\[([0-9.]+)\]", out)
    two = re.search(r"two  =\[([0-9.]+)\]", out)
    assert float(multi[1]) == pytest.approx(11054.08, rel=1e-3)
    assert float(two[1]) == pytest.approx(11563.11, rel=1e-3)
    for ext in ("png", "pdf"):
        assert (tmp_path / f"sine_thresholds_cpt3.{ext}").stat().st_size > 0
    res = json.loads((tmp_path / "sine_thresholds_cpt3.json").read_text())
    assert res["multi"] == [float(multi[1])] and res["two"] == [float(two[1])]
    assert res["ceiling"] == 15000 and res["resolution"] == 10
    assert_replots(
        "making_threshold_graphs.py", tmp_path / "sine_thresholds_cpt3.json"
    )
    # the composite, the main output (#140)
    res = json.loads((tmp_path / "thresholds_overview.json").read_text())
    assert res["nodes"] == [3] and list(res["panels"]) == ["sine"]
    sine = res["panels"]["sine"]
    assert sine["thresholds"]["3"] == {
        "multi": [float(multi[1])],
        "two": [float(two[1])],
    }
    assert sine["unit"] == "pA" and sine["x_unit"] == "Hz"
    assert_replots(
        "making_threshold_graphs.py", tmp_path / "thresholds_overview.json"
    )


def test_phase0_harness_script(tmp_path):
    out_json = tmp_path / "phase0.json"
    out = run_script("phase0_harness.py", "--json", out_json)
    assert "| multi/EPSGpair |" in out
    res = json.loads(out_json.read_text())["results"]
    assert res["max_margin"] < 1
    assert res["t_last_all_equal"]
    assert res["threshold_s"] > 0 < res["window_s"]
    assert res["steps_epsgpair_20ms"] > 100
    assert res["steps_step_110ms"] > 100


def test_event_protocols_script(tmp_path):
    out = run_script("event_protocols.py", "--quick", "--out-dir", tmp_path)
    res = json.loads((tmp_path / "event_protocols.json").read_text())
    seeds = {"fibres": 0, "itd": 0}
    assert_says_its_run(res, "event_protocols.py", seeds, quick=True, trials=30)
    for heading in (
        "1. Fibre drive",
        "2. Pre-pulse",
        "3. EPSC trains",
        "4. ITD",
    ):
        assert heading in out

    # Franken et al 2015: a preceding EPSG raises the pair threshold
    for model in ("multi", "two"):
        pre = res["prepulse"][f"{model}_37"]
        assert math.isclose(pre["th0"], 48.0, rel_tol=0.02)
        assert all(r > 0 for r in pre["rise"])
        assert pre["rise"][0] > pre["rise"][2]  # -1.0 ms beats -0.5 ms
        # the faster the train, the more KLT is open and the lower Rin
        assert (
            res["trains"][f"{model}_400"]["change"]
            < (res["trains"][f"{model}_200"]["change"])
        )
        assert res["itd"][model]["peak"] > 0.5
        assert len(res["fibres"][f"{model}_2"]["half_widths_us"]) == 2


def test_inhibition_window_script(tmp_path):
    out = run_script("inhibition_window.py", "--quick", "--out-dir", tmp_path)
    res = json.loads((tmp_path / "inhibition_window.json").read_text())
    assert "noisy-trial check" in out and res["g_inh"] == 40.0
    assert_says_its_run(res, "inhibition_window.py", [0], quick=True)

    case = res["2-cpt, TwoCpt.m, KLT present"]
    # an IPSG that lags by 0.2 ms raises the threshold, and the optimum moves
    # towards the second EPSG leading
    assert case["+0.2"]["th0"] > case["none"]["th0"]
    assert (case["+0.2"]["lo"] + case["+0.2"]["hi"]) / 2 < -0.02
    assert res["noisy_check"]["peak"] > 0


def test_inhibition_window_script_with_myogas_ipsg(tmp_path):
    """#436: 60 nS reversing at -90 mV, as Myoga et al 2014 set it."""
    args = ("--quick", "--g-inh", 60, "--inh-reversal", -90)
    out = run_script("inhibition_window.py", *args, "--out-dir", tmp_path)
    res = json.loads((tmp_path / "inhibition_window.json").read_text())
    assert "IPSG 60 nS" in out and "reversal -90 mV" in out
    assert (res["g_inh"], res["inh_reversal"]) == (60.0, -90.0)
    assert_says_its_run(res, "inhibition_window.py", [0], g_inh=60.0)
    case = res["2-cpt, TwoCpt.m, KLT present"]
    assert case["+0.2"]["th0"] > 1.1 * case["none"]["th0"]


def test_initiation_site_script_says_which_run_its_json_is_from(tmp_path):
    path = tmp_path / "sites.json"
    run_script("initiation_site.py", "--quick", "--json", path)
    res = json.loads(path.read_text())
    assert set(res) == {"sustained", "pair", "meta"}
    # --quick runs the first seed only, and the file says so
    assert_says_its_run(res, "initiation_site.py", [1396], quick=True)
    assert res["meta"]["args"]["seeds"] == [1396, 1, 2]
    assert len(res["sustained"]) == 1 and res["pair"] == []


def test_franken_prepulse_script(tmp_path):
    args = ("--quick", "--sensitivity", "--out-dir", tmp_path)
    out = run_script("franken_prepulse.py", *args)
    res = json.loads((tmp_path / "franken_prepulse.json").read_text())
    assert "Franken 2015" in out and "Sensitivity" in out
    assert res["settings"]["trials"] == 8 and res["settings"]["quick"]
    (model,) = res["models"].values()  # --quick: the two-compartment model
    assert math.isclose(model["epsp_mV"], 3.0, abs_tol=0.01)
    assert math.isclose(model["th0"], 95.5, rel_tol=0.02)
    # a pre-pulse 1.0 or 0.75 ms before raises the threshold more than
    # Franken et al's 7.2 and 6.6 nS, and one 0.5 ms before by less
    assert model["rise"][0] > 10 < model["rise"][1] > model["rise"][2] > 0
    for kind in ("amplitude", "amplitude and onsets"):
        half = model[f"half, {kind}"]
        assert math.isclose(half["th0"], model["th0"], rel_tol=0.05)
        assert all(r > 0 for r in half["rise"])


def test_coupling_plane_script(tmp_path):
    out = run_script("coupling_plane.py", "--quick", "--out-dir", tmp_path)
    res = json.loads((tmp_path / "coupling_plane.json").read_text())
    assert_replots("coupling_plane.py", tmp_path / "coupling_plane.json")
    assert "closest to the 45-compartment model" in out
    for ext in ("png", "pdf"):
        assert (tmp_path / f"coupling_plane.{ext}").stat().st_size > 0
    by = {(p["couple12"], p["couple21"]): p for p in res["points"]}
    # the quick grid (3 x 3, forward >= backward) and the four landmarks
    assert len(by) == 10
    statuses = [p["status"] for p in by.values()]
    assert set(statuses) <= {"fires", "graded", "silent", "spontaneous", "wide"}
    assert "fires" in statuses

    # the lookup's cell is the published one (47.76 nS, 199 us),
    # spikes, and of all the points is closest to the 45-compartment model
    default = res["default"]
    assert default["status"] == "fires"
    assert math.isclose(default["threshold"], 48.0, rel_tol=0.02)
    assert math.isclose(default["window_us"], 199.0, rel_tol=0.03)
    assert res["located"]["couple12"] == default["couple12"]
    assert res["located"]["distance"] < 0.05

    # only a spiking point has a window, and the extremes are over those
    for p in by.values():
        assert (p["status"] == "fires") == (p["window_us"] is not None)
    assert res["extremes"]["window_min"]["status"] == "fires"


def test_kv7_deprivation_script(tmp_path):
    out = run_script("kv7_deprivation.py", "--quick", "--out-dir", tmp_path)
    res = json.loads((tmp_path / "kv7_deprivation.json").read_text())
    assert "1360 -> 500 pA" in out
    rows = res["rows"]
    # two: 4 calibrations x (control + 2 states x 2 gM); multi: 1 + 4;
    # the quick sweep 2 x 2
    assert len(rows) == 4 * 5 + 5 + 4
    for r in rows:
        assert math.isfinite(r["threshold_pA"]) and r["threshold_pA"] > 0
        assert [s["multiple"] for s in r["steps"]] == res["multiples"]
        assert r["type"] in ("phasic", "tonic", "mixed", "1 spike, block")
        for s in r["steps"]:
            assert 0 <= s["min_h"] <= s["end_h"] + 1e-12 <= 1 + 1e-12
            assert s["block"] == (s["end_h"] < 0.05)
            assert math.isfinite(s["end_v_soma_mV"])
        if r["type"] == "phasic":  # one spike each, none in block
            assert not any(s["block"] for s in r["steps"])
    by = {
        (r["model"], r["config"], r["state"], r["m_fraction"]): r
        for r in rows
        if r["state"] != "sweep"
    }
    for (model, config, state, frac), r in by.items():
        if state == "control":
            continue
        control = by[(model, config, "control", None)]["threshold_pA"]
        # less K at the soma (a tenth of KLT's conductance as M) lowers
        # threshold; at 1x the slow M can still hold it near control
        if state == "deprived+soma" and frac == 0.1:
            assert r["threshold_pA"] < 0.5 * control, (model, config)
    sweep = [r for r in rows if r["state"] == "sweep"]
    # the sweep's (0, 0) cell is the rebalanced control
    control = by[("multi", "LUMPED, rebalanced", "control", None)]
    assert sweep[0]["threshold_pA"] == control["threshold_pA"]
    # Kv7 added on top of KLT raises threshold
    assert sweep[-1]["threshold_pA"] > sweep[0]["threshold_pA"]
