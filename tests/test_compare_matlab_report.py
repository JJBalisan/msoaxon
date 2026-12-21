"""compare_matlab/report.py on small made-up files, without MATLAB (#329).

One complete fixture is written. The page for it is complete. Then every file,
field and round of it is deleted, emptied, truncated and given a null, one at a
time: each time the page must open with INCOMPLETE, the script must exit with 1
and the page must not say "None", "never" or "no unexplained". A difference is
called "solver" only where msoaxon's own change between its tolerance and a
tight one covers it, at that input and delay.
"""

import copy
import importlib.util
import json
import pathlib

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
DIR = REPO / "scripts" / "compare_matlab"
spec = importlib.util.spec_from_file_location(
    "compare_report", DIR / "report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
CJ = json.loads((DIR / "cases.json").read_text())
N, ROUNDS, REPS = len(CJ["runs"]), CJ["rounds"], CJ["reps"]
ACC = [k for k, c in enumerate(CJ["runs"], 1) if c["accuracy"]]
FORBIDDEN = ("None", "never", "no unexplained")


def tr(peak: float = 20.0, at: float = 5.5) -> dict:
    t = np.linspace(0, 20, 41)
    v = -68 + (peak + 68) * np.exp(-(((t - at) / 0.4) ** 2))
    return {"t": t.tolist(), "soma": v.tolist(), "axon": (v + 1).tolist()}


def curve(shift: float = 0.0) -> list[float]:
    """A threshold curve rising with the delay, so it has a window."""
    return [20 + 4 * i + shift for i in range(25)]


def body() -> dict:
    cells = {"multi": tr(), "two": tr(), "two_compat": tr()}
    return {
        "traces": [cells] * N,
        "rest": cells,
        "halving": {"multi": curve(), "two": curve()},
        "search": {k: curve(0.2) for k in cells},
        "rheobase": {"multi": 1000, "two": 800},
        "synaptic": cells,
    }


def speed(side: str, quick: int | None = None) -> dict:
    sec = [0.1, 0.12, 0.11] if side == "m" else [0.005, 0.006, 0.0055]
    runs = [{"multi": sec, "two": sec}] * N
    base = {"cpu": "Test CPU", "date": "2026-12-21", "peak_rss_mb": 500.0}
    if side == "m":
        if quick is not None:  # MATLAB as fast as msoaxon on one input
            runs = [dict(r) for r in runs]
            runs[quick] = {"multi": [0.0055] * 3, "two": [0.0055] * 3}
        return {
            **base,
            "matlab": "R2026b",
            "first_call_s": 1.5,
            "runs": runs,
            "sweep5": {"seconds": 12.0},
            "sweep25": {"seconds": 60.0, "multi": curve(), "two": curve()},
        }
    return {
        **base,
        "msoaxon": "2.0.0",
        "python": "3.13",
        "numpy": "2",
        "cores": 4,
        "startup": {"import_s": 0.5, "first_run_s": 0.03},
        "runs": runs,
        "halving5_1": 0.2,
        "halving5_all": 0.3,
        "halving25_1": 1.0,
        "halving25_all": 0.9,
        "search25_1": 2.0,
    }


def files(quick: int | None = None) -> dict:
    """A complete run: file name -> content."""
    acc_run = {**tr(), "seconds": [0.1] * REPS}
    mrun = {
        "default": {**acc_run, "file": "o/f.m"},
        "tight": {**acc_run, "file": "t/f.m"},
    }
    case = lambda run, k: {"case": k, "multi": run, "two": run}  # noqa: E731
    out = {
        "matlab_results.json": {
            "traces": [{"multi": tr(), "two": tr()}] * N,
            "rest": {"multi": tr(), "two": tr()},
            "rheobase": {"multi": 1000, "two": 800},
            "runs": {"points": 5, "multi": 40, "two": 41},
            "checked_runs": 72,
            "gkht_two": 0.0114,
            "synaptic": {"multi": tr(), "two": tr()},
        },
        "python_results.json": {
            "own": body(),
            "tight": body(),
            "gkht": 0.0114,
            "gkht_from_matlab": True,
            "own_noise_used": False,
        },
        "matlab_accuracy.json": {
            "tight_tol": 1e-11,
            "tight_copy": "scratch copy",
            "cases": [case(mrun, k) for k in ACC],
        },
        "python_accuracy.json": {
            "tight_tol": 1e-11,
            "cases": [
                case(
                    {"default": acc_run, "tight": acc_run},
                    k,
                )
                for k in ACC
            ],
        },
    }
    for r in range(1, ROUNDS + 1):
        out[f"matlab_speed_r{r}.json"] = speed("m", quick)
        out[f"python_speed_r{r}.json"] = speed("p")
    return copy.deepcopy(out)


def write(d: pathlib.Path, content: dict, raw: dict | None = None) -> None:
    for name, x in content.items():
        (d / name).write_text(json.dumps(x))
    for name, text in (raw or {}).items():
        (d / name).write_text(text)


def page(d: pathlib.Path, content: dict) -> tuple[str, bool]:
    write(d, content)
    return report.build_page(d, CJ)


def head(text: str) -> str:
    return text.split("## Results", maxsplit=1)[0]


def check_incomplete(text: str, complete: bool, what: str) -> None:
    assert not complete, what
    assert text.split("\n\n")[2].startswith("**INCOMPLETE.**"), what
    for word in FORBIDDEN:
        assert word not in text, f"{what}: '{word}' printed"


def test_complete_run(tmp_path):
    text, complete = page(tmp_path, files())
    assert complete
    assert "INCOMPLETE" not in text
    assert "**None** of the results" in head(text)
    assert "Not assessed" not in text


def paths(x, prefix=()):
    """Every place in a JSON value where something can be removed."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield (*prefix, k)
            yield from paths(v, (*prefix, k))
    elif isinstance(x, list) and x:
        yield (*prefix, 0)  # the first item; the list's length is its schema
        yield from paths(x[0], (*prefix, 0))


def mutate(x, path, how):
    """Returns x with the item at path deleted, emptied or nulled."""
    x = copy.deepcopy(x)
    node = x
    for k in path[:-1]:
        node = node[k]
    last = path[-1]
    if how == "delete":
        if isinstance(node, dict):
            del node[last]
        else:
            node.pop(last)
    elif how == "null":
        node[last] = None
    else:  # empty
        node[last] = type(node[last])() if how == "empty" else "x"
    return x


def test_every_gap_is_an_incomplete_page(tmp_path):
    base = files()
    tried = 0
    for name, content in base.items():
        # the file itself: missing, empty, truncated
        for what in ("missing", "empty", "truncated"):
            d = tmp_path / f"{name}-{what}"
            d.mkdir()
            rest = {k: v for k, v in base.items() if k != name}
            raw = (
                {}
                if what == "missing"
                else {name: "" if what == "empty" else json.dumps(content)[:50]}
            )
            write(d, rest, raw)
            text, complete = report.build_page(d, CJ)
            check_incomplete(text, complete, f"{name} {what}")
            tried += 1
        for path in paths(content):
            for how in ("delete", "empty", "null", "text"):
                leaf = _at(content, path)
                if (how == "text" and isinstance(leaf, (str, bool))) or (
                    how == "empty" and isinstance(leaf, (int, float, bool))
                ):
                    continue  # no change, or the number 0 and "false" are valid
                d = tmp_path / f"{name}-{tried}"
                d.mkdir()
                bad = {**base, name: mutate(content, path, how)}
                text, complete = page(d, bad)
                check_incomplete(text, complete, f"{name} {path} {how}")
                tried += 1
    assert tried > 500


def _at(x, path):
    for k in path:
        x = x[k]
    return x


def test_exit_code_and_page_with_gaps(tmp_path, monkeypatch):
    content = files()
    del content["python_speed_r3.json"]
    write(tmp_path, content)
    out = tmp_path / "page.md"
    monkeypatch.setattr("sys.argv", ["report.py", str(tmp_path), str(out)])
    with pytest.raises(SystemExit) as e:
        report.main()
    assert e.value.code
    assert out.read_text().startswith("# ")
    assert "python_speed_r3.json: missing" in out.read_text()


def test_one_struct_is_a_one_item_list(tmp_path):
    content = files()
    for name in ("matlab_accuracy.json", "python_accuracy.json"):
        content[name]["cases"] = content[name]["cases"][:1]
    cj = {
        **CJ,
        "runs": [{**c, "accuracy": k == 0} for k, c in enumerate(CJ["runs"])],
    }
    write(tmp_path, content)
    for name in ("matlab_accuracy.json", "python_accuracy.json"):
        x = json.loads((tmp_path / name).read_text())
        x["cases"] = x["cases"][0]  # MATLAB encodes one struct as an object
        (tmp_path / name).write_text(json.dumps(x))
    text, complete = report.build_page(tmp_path, cj)
    assert complete, text[:600]


def test_noise_not_used_is_a_gap(tmp_path):
    content = files()
    content["python_results.json"]["own_noise_used"] = True
    text, complete = page(tmp_path, content)
    check_incomplete(text, complete, "noise")
    assert "noise trace was not used" in text


def shifted(extra_tight: float = 0.0, **kw) -> dict:
    """Files where msoaxon's halving curve is 1 nS off MATLAB's at delay 7."""
    content = files()
    for key in ("own", "tight"):
        content["python_results.json"][key]["halving"]["multi"][7] += 1.0
    content["python_results.json"]["tight"]["halving"]["multi"][7] += (
        extra_tight
    )
    return content


def test_one_nanosiemens_without_evidence_is_unexplained_and_first(tmp_path):
    text, complete = page(tmp_path, shifted())
    assert complete  # the run is whole; its result is not
    top = head(text)
    assert "UNEXPLAINED" in top
    assert "**None**" not in text
    assert "threshold curve, multi, same search" in top


def test_one_nanosiemens_with_a_tight_run_that_moves_is_solver(tmp_path):
    # the tight run moves by 0.5 nS: allowance 3 * 0.5 covers a 1 nS difference
    content = shifted()
    content["python_results.json"]["tight"]["halving"]["multi"][7] += 0.5
    text, _ = page(tmp_path, content)
    assert "UNEXPLAINED" not in text
    assert "**None**" in head(text)


def test_gkht_only_where_the_twin_is_inside(tmp_path):
    content = files()
    for key in ("own", "tight"):
        # shipped 2-CPT search is 40 nS off MATLAB's at delay 2 only
        content["python_results.json"][key]["search"]["two"][2] += 40.0
    text, _ = page(tmp_path, content)
    assert "gKHT" in text
    assert "UNEXPLAINED" not in text
    # an independent 1 nS-sized miss at another delay is not rescued
    content["python_results.json"]["own"]["search"]["two"][9] += 20.0
    content["python_results.json"]["tight"]["search"]["two"][9] += 20.0
    for key in ("own", "tight"):
        content["python_results.json"][key]["search"]["two_compat"][9] += 20.0
    text2, _ = page(tmp_path, content)
    assert "UNEXPLAINED" in head(text2)


def test_same_search_is_not_rescued_by_the_twin(tmp_path):
    content = files()
    for key in ("own", "tight"):
        content["python_results.json"][key]["halving"]["two"][4] += 40.0
    text, _ = page(tmp_path, content)
    assert "UNEXPLAINED" in head(text)
    assert "threshold curve, two, same search" in head(text)


def location1(other: float = 0.0) -> dict:
    content = files()
    m = content["matlab_results.json"]  # not used for thresholds; the sweep is
    del m
    for r in range(1, ROUNDS + 1):
        sw = content[f"matlab_speed_r{r}.json"]["sweep25"]
        sw["two"][3] = 0.0
        sw["multi"][3] = float(CJ["sweep_max"])
        sw["two"][10] += other
    py = content["python_results.json"]
    for key in ("own", "tight"):
        for tag in ("halving", "search"):
            py[key][tag]["multi"][3] = float(CJ["sweep_max"])
    return content


def test_location1_only_at_its_own_delay(tmp_path):
    text, complete = page(tmp_path, location1())
    assert complete
    assert "location1" in text
    assert "UNEXPLAINED" not in text
    other, _ = page(tmp_path, location1(other=30.0))
    assert "UNEXPLAINED" in head(other)
    assert "delay 0.40 ms" in head(other)


def test_unexplained_peak_is_listed_first(tmp_path):
    content = files()
    for key in ("own", "tight"):
        cells = copy.deepcopy(content["python_results.json"][key]["traces"][0])
        cells["multi"] = tr(35.0)
        content["python_results.json"][key]["traces"][0] = cells
    text, _ = page(tmp_path, content)
    top = head(text)
    assert "UNEXPLAINED" in top
    assert "1: EPSGpair 60, node 3, multi" in top


def test_matlab_as_fast_on_one_input_is_listed_every_round(tmp_path):
    text, _ = page(tmp_path, files(quick=2))
    tail = text.split("## Where MATLAB does as well or better")[1]
    assert "one run, 45 compartments, input 3" in tail
    assert "one run, 45 compartments, input 1" not in tail


def test_driver_checks_what_it_calls():
    m = (DIR / "compare_msoaxon.m").read_text()
    assert "warning('off'" not in m
    for needed in (
        "verify_files",
        "functions(",
        "str2func(name)",
        "S.cases(n).case",
        "checked_runs",
        "addpath(codedir, '-begin')",
    ):
        assert needed in m, needed


def test_workflow_alternates_rounds_and_pins_uv():
    w = (REPO / ".github" / "workflows" / "compare-matlab.yml").read_text()
    assert w.count('compare_python.py" speed') == ROUNDS
    assert "astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951" in w
    assert "persist-credentials: false" in w
