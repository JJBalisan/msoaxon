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


def speed(side, r, th=0.0, th_two=0.0, quick_input=None):
    sec = [0.1, 0.12, 0.11] if side == "m" else [0.005, 0.006, 0.0055]
    base = {"round": r, "cpu": "Test CPU", "cores": 4, "peak_rss_mb": 500.0}
    runs = [{"multi": sec, "two": sec}] * N
    if side == "m":
        if quick_input is not None:  # MATLAB as fast as msoaxon on one input
            runs[quick_input] = {"multi": [0.0055] * 3, "two": [0.0055] * 3}
        sweep = {"seconds": 60.0, "multi": curve(th), "two": curve(th_two)}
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


def write(d, own=None, tight=None, skip=(), noise=True, **kw):
    own, tight = own or body(), tight or body()
    mres = {
        "traces": [{"multi": tr(), "two": tr()}] * N,
        "rest": {"multi": tr(), "two": tr()},
        "rheobase": {"multi": 1000, "two": 800},
        "runs": {"points": 5, "multi": 40, "two": 41},
        "synaptic": {"multi": tr(), "two": tr()},
    }
    acc_run = {
        "default": {**tr(), "seconds": [0.1], "file": "o/f.m"},
        "tight": {**tr(), "seconds": [1.0], "file": "t/f.m"},
    }
    acc = {
        "tight_tol": 1e-11,
        "tight_copy": "scratch copy",
        "cases": [{"case": 1, "multi": acc_run, "two": acc_run}],
    }
    files = {
        "matlab_results": mres,
        "matlab_accuracy": acc,
        "python_results": {
            "own": own,
            "tight": tight,
            "gkht": 0.0114,
            "gkht_from_matlab": True,
            "own_noise_used": not noise,
        },
        "python_accuracy": acc,
    }
    for r in (1, 2):
        files[f"matlab_speed_r{r}"] = speed("m", r, **kw)
        files[f"python_speed_r{r}"] = speed("p", r)
    for name, content in files.items():
        if name not in skip:
            (d / f"{name}.json").write_text(json.dumps(content))


def head(page: str) -> str:
    return page.split("## Results", maxsplit=1)[0]


def test_page_with_nothing_unexplained(tmp_path):
    write(tmp_path)
    page = report.build(tmp_path, CASES)
    assert "**None** of the results" in head(page)
    assert page.index("Unexplained") < page.index("## Results")
    for part in (
        "Accuracy for the time spent",
        "Speed and cost",
        "Where MATLAB does as well or better",
    ):
        assert part in page
    assert "R2026b" in page and "msoaxon 2.0.0," in page
    assert "8.0 (45 compartments) and 8.2" in page  # 40/5 and 41/5 runs


def test_one_ns_shift_with_a_small_solver_error_is_unexplained(tmp_path):
    write(tmp_path, th=1.0)  # msoaxon's own and tight searches agree
    top = head(report.build(tmp_path, CASES))
    assert "UNEXPLAINED" in top and "threshold curve, multi, same search" in top


def test_the_same_shift_is_solver_when_the_solver_moves_it(tmp_path):
    write(
        tmp_path,
        own=body(halving=0.0),
        tight=body(halving=1.0),
        th=1.0,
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
    write(tmp_path, skip=("python_accuracy",))
    page = report.build(tmp_path, CASES)
    assert "Not measured: the accuracy part of one side is missing." in page
    assert "one run, 45 compartments" in page


def test_the_gkht_twin_of_the_other_search_does_not_rescue_the_same_search(
    tmp_path,
):
    write(tmp_path, th_two=1.0)  # MATLAB's 2-CPT curve 1 nS off the same search
    line = next(
        x
        for x in report.build(tmp_path, CASES).splitlines()
        if x.startswith("| threshold curve, two, same search")
    )
    assert line.endswith("UNEXPLAINED |")


def test_a_bad_section_is_printed_and_the_run_is_red(tmp_path):
    write(tmp_path)
    d = json.loads((tmp_path / "python_results.json").read_text())
    d["own"]["search"]["multi"] = d["own"]["search"]["multi"][:10]
    (tmp_path / "python_results.json").write_text(json.dumps(d))
    page, complete = report.build_page(tmp_path, CASES)
    assert not complete and "Failed to build" in head(page)
    assert "1: EPSGpair 60, node 3, multi" in page  # the other section stays
    assert "**None**" not in page


def test_losing_matlabs_first_round_loses_neither_rheobase_nor_curve(tmp_path):
    write(tmp_path, skip=("matlab_speed_r1",))
    page = report.build(tmp_path, CASES)
    assert "| rheobase, multi" in page and "threshold curve, multi" in page
    assert "Rounds used, with both sides: 2." in page
    assert "one side only, not used: 1" in page  # rounds go by number


def test_matlab_winning_one_input_in_every_round_is_listed(tmp_path):
    write(tmp_path, quick_input=2)
    tail = report.build(tmp_path, CASES).split("does as well or better")[1]
    assert "one run, 45 compartments, input 3" in tail


def test_missing_files_are_not_measured_never_none_or_never(tmp_path):
    write(
        tmp_path, skip=("python_results", "python_speed_r1", "python_speed_r2")
    )
    page, complete = report.build_page(tmp_path, CASES)
    assert not complete
    assert "**None**" not in page and "never" not in page
    assert "Not assessed" in head(page) and "Not measured" in page


def test_synaptic_without_matlabs_noise_is_not_compared(tmp_path):
    write(tmp_path, noise=False)
    page = report.build(tmp_path, CASES)
    assert "Synaptic (MATLAB's noise trace was not given" in head(page)
    assert "Synaptic, saved noise" not in page


def test_the_matlab_driver_keeps_warnings_and_checks_the_files_it_runs():
    text = (DIR / "compare_msoaxon.m").read_text()
    assert "warning('off'" not in text
    assert "S.cases(n).case" in text  # where the report reads the case number
    assert "functions(fn).file" in text and "str2func(name)" in text
