"""compare_matlab/report.py on small made-up files, without MATLAB (#329).

The files are made here, tiny, in the shape compare_msoaxon.m and
compare_python.py write. The page must list unexplained differences first,
give each difference a cause, and still be written when a part is missing.
"""

import importlib.util
import json
import pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
DIR = REPO / "scripts" / "compare_matlab"
spec = importlib.util.spec_from_file_location(
    "compare_report", DIR / "report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
CASES = json.loads((DIR / "cases.json").read_text())["runs"]


def tr(peak: float = 20.0, at: float = 5.5, rest: float = -68.0) -> dict:
    t = np.linspace(0, 20, 401)
    v = rest + (peak - rest) * np.exp(-(((t - at) / 0.4) ** 2))
    return {"t": t.tolist(), "soma": v.tolist(), "axon": (v + 1).tolist()}


def speed(side: str, r: int) -> dict:
    sec = [0.1, 0.12, 0.11] if side == "m" else [0.005, 0.006, 0.0055]
    base = {
        "round": r,
        "cpu": "Test CPU",
        "cores": 4,
        "date": "2026-01-02",
        "peak_rss_mb": 500.0,
    }
    if side == "m":
        return {
            **base,
            "matlab": "R2026b",
            "first_call_s": 1.5,
            "runs": [{"multi": sec, "two": sec}] * len(CASES),
            "sweep5": {"seconds": 12.0},
            "sweep25": {"seconds": 60.0, "multi": [20] * 25, "two": [20] * 25},
        }
    return {
        **base,
        "msoaxon": "2.0.0",
        "python": "3.13",
        "numpy": "2",
        "startup": {"import_s": 0.5, "first_run_s": 0.03},
        "runs": [{"multi": sec, "two": sec}] * len(CASES),
        "halving5_1": 0.2,
        "halving5_all": 0.3,
        "halving25_1": 1.0,
        "halving25_all": 0.9,
        "search25_1": 2.0,
    }


def write(d: pathlib.Path, python_peak: float = 20.0, skip: str = "") -> None:
    n = len(CASES)
    mres = {
        "traces": [{"multi": tr(), "two": tr()}] * n,
        "rest": {"multi": tr(), "two": tr()},
        "rheobase": {"multi": 1000, "two": 800},
        "runs": {"points": 5, "multi": 40, "two": 41},
        "synaptic": {"noise_g": [1.0, 2.0, 3.0], "multi": tr(), "two": tr()},
    }
    pres = {
        "traces": [{"multi": tr(python_peak), "two": tr(), "two_compat": tr()}]
        * n,
        "rest": {"multi": tr(), "two": tr(), "two_compat": tr()},
        "halving": {"multi": [20.0] * 25, "two": [20.0] * 25},
        "search": {k: [20.2] * 25 for k in ("multi", "two", "two_compat")},
        "rheobase": {"multi": 1000, "two": 800},
        "own_noise_used": False,
        "own_noise": {"mean": 2.0, "std": 1.0, "max": 3.0},
        "synaptic": {"multi": tr(), "two": tr(), "two_compat": tr()},
    }
    acc_run = {
        "default": {**tr(), "seconds": [0.1]},
        "tight": {**tr(), "seconds": [1.0]},
    }
    acc = {
        "tight_tol": 1e-11,
        "tight_copy": "scratch copy",
        "cases": [{"case": 1, "multi": acc_run, "two": acc_run}],
    }
    files = {
        "matlab_results": mres,
        "python_results": pres,
        "matlab_accuracy": acc,
        "python_accuracy": acc,
    }
    for r in (1, 2):
        files[f"matlab_speed_r{r}"], files[f"python_speed_r{r}"] = (
            speed("m", r),
            speed("p", r),
        )
    for name, body in files.items():
        if name != skip:
            (d / f"{name}.json").write_text(json.dumps(body))


def test_page_without_unexplained_differences(tmp_path):
    write(tmp_path)
    page = report.build(tmp_path, CASES)
    assert "## Unexplained differences\n\n**None.**" in page
    assert page.index("Unexplained") < page.index("## Results")
    for part in (
        "Accuracy for the time spent",
        "Speed and cost",
        "Where MATLAB does as well or better",
    ):
        assert part in page
    assert "R2026b" in page and "msoaxon 2.0.0 native" in page
    assert "8.0 (45 compartments) and 8.2" in page  # 40/5 and 41/5 runs
    tail = page.split("## Where MATLAB does as well or better")[1]
    assert "MATLAB's error 0 mV" in tail  # equal errors: MATLAB does as well
    assert "one run" not in tail  # 20x slower: it does not


def test_unexplained_difference_is_listed_first(tmp_path):
    write(
        tmp_path, python_peak=35.0
    )  # a 15 mV higher peak, in the 45-CPT model
    page = report.build(tmp_path, CASES)
    head = page.split("## Results")[0]
    assert "UNEXPLAINED" in head and "**None.**" not in head


def test_a_missing_part_leaves_the_rest(tmp_path):
    write(tmp_path, skip="python_accuracy")
    page = report.build(tmp_path, CASES)
    assert "Missing: the accuracy part of one side." in page
    assert "## Speed and cost" in page and "one run, 45 compartments" in page
