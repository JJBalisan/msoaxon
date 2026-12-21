"""compare_matlab/report.py on small made-up files, without MATLAB (#329).

A difference may be called "solver" only when msoaxon's own change between its
tolerance and a tight one (times a stated factor) covers it. The page must list
what is not covered first, say "not shown" without the evidence, and still be
written when a part is missing.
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
N = len(CASES)


def tr(peak: float = 20.0, at: float = 5.5) -> dict:
    t = np.linspace(0, 20, 401)
    v = -68 + (peak + 68) * np.exp(-(((t - at) / 0.4) ** 2))
    return {"t": t.tolist(), "soma": v.tolist(), "axon": (v + 1).tolist()}


def curve(shift: float = 0.0) -> list[float]:
    """A threshold curve rising with the delay, so it has a window."""
    return [20 + 100 * i / 25 + shift for i in range(25)]


def body(two: float = 20.0, halving: float = 0.0) -> dict:
    """msoaxon's results; `two` is the shipped 2-CPT's peak."""
    cells = {"multi": tr(), "two": tr(two), "two_compat": tr()}
    return {
        "traces": [cells] * N,
        "rest": cells,
        "halving": {"multi": curve(halving), "two": curve(halving)},
        "search": {k: curve(0.2) for k in cells},
        "rheobase": {"multi": 1000, "two": 800},
        "synaptic": cells,
    }


def speed(side: str, r: int, matlab_th: float) -> dict:
    sec = [0.1, 0.12, 0.11] if side == "m" else [0.005, 0.006, 0.0055]
    base = {"round": r, "cpu": "Test CPU", "cores": 4, "peak_rss_mb": 500.0}
    runs = [{"multi": sec, "two": sec}] * N
    if side == "m":
        sweep = {"seconds": 60.0, "multi": curve(matlab_th), "two": curve()}
        return {
            **base,
            "matlab": "R2026b",
            "first_call_s": 1.5,
            "runs": runs,
            "sweep5": {"seconds": 12.0},
            "sweep25": sweep,
        }
    return {
        **base,
        "msoaxon": "2.0.0",
        "python": "3.13",
        "numpy": "2",
        "startup": {"import_s": 0.5, "first_run_s": 0.03},
        "runs": runs,
        "halving5_1": 0.2,
        "halving5_all": 0.3,
        "halving25_1": 1.0,
        "halving25_all": 0.9,
        "search25_1": 2.0,
    }


def write(d, own=None, tight=None, matlab_th=0.0, skip=""):
    own, tight = own or body(), tight or body()
    mres = {
        "traces": [{"multi": tr(), "two": tr()}] * N,
        "rest": {"multi": tr(), "two": tr()},
        "rheobase": {"multi": 1000, "two": 800},
        "runs": {"points": 5, "multi": 40, "two": 41},
        "synaptic": {"multi": tr(), "two": tr()},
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
        "matlab_accuracy": acc,
        "python_results": {"own": own, "tight": tight, "own_noise_used": False},
        "python_accuracy": acc,
    }
    for r in (1, 2):
        files[f"matlab_speed_r{r}"] = speed("m", r, matlab_th)
        files[f"python_speed_r{r}"] = speed("p", r, matlab_th)
    for name, content in files.items():
        if name != skip:
            (d / f"{name}.json").write_text(json.dumps(content))


def head(page: str) -> str:
    return page.split("## Results", maxsplit=1)[0]


def test_page_with_nothing_unexplained(tmp_path):
    write(tmp_path)
    page = report.build(tmp_path, CASES)
    assert "**None.**" in head(page)
    assert page.index("Unexplained") < page.index("## Results")
    for part in (
        "Accuracy for the time spent",
        "Speed and cost",
        "Where MATLAB does as well or better",
    ):
        assert part in page
    assert "R2026b" in page and "msoaxon 2.0.0 native" in page
    assert "8.0 (45 compartments) and 8.2" in page  # 40/5 and 41/5 runs


def test_one_ns_shift_with_a_small_solver_error_is_unexplained(tmp_path):
    write(tmp_path, matlab_th=1.0)  # msoaxon's own and tight searches agree
    top = head(report.build(tmp_path, CASES))
    assert "UNEXPLAINED" in top and "threshold curve, multi, same search" in top


def test_the_same_shift_is_solver_when_the_solver_moves_it(tmp_path):
    write(
        tmp_path,
        own=body(halving=0.0),
        tight=body(halving=1.0),
        matlab_th=1.0,
    )  # tight differs by 1 nS: allowance 3 nS
    page = report.build(tmp_path, CASES)
    assert "threshold curve, multi, same search" not in head(page)


def test_unexplained_peak_is_listed_first(tmp_path):
    write(tmp_path, own=body(), tight=body())
    d = json.loads((tmp_path / "python_results.json").read_text())
    for k in ("own", "tight"):  # 15 mV higher, and no solver change
        d[k]["traces"][0]["multi"] = tr(35.0)
    (tmp_path / "python_results.json").write_text(json.dumps(d))
    assert "1: EPSGpair 60, node 3, multi" in head(
        report.build(tmp_path, CASES)
    )


def test_the_gkht_cause_needs_the_twin_inside_its_allowance(tmp_path):
    write(tmp_path, own=body(two=35.0), tight=body(two=35.0))
    page = report.build(tmp_path, CASES)
    assert "bug fixed on purpose: `gKHT` of TwoCpt.m" in page
    assert "two with TwoCpt.m's gKHT" not in head(page)


def test_no_evidence_is_not_shown_not_solver():
    m = tr()
    checks = report.trace_checks(m, m, None)
    assert report.verdict(checks) == report.NOT_SHOWN


def test_a_missing_part_leaves_the_rest(tmp_path):
    write(tmp_path, skip="python_accuracy")
    page = report.build(tmp_path, CASES)
    assert "Missing: the accuracy part of one side." in page
    assert "one run, 45 compartments" in page
