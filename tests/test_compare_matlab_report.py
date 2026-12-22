"""compare_matlab/report.py on small made-up files, without MATLAB (#329).

One complete fixture is written. The page for it is complete and plain: no
cause, no verdict. Then every file, field and round of it is deleted, emptied,
cut, nulled, first item and last item, one at a time: each time the page must
open with INCOMPLETE and the script must exit with 1. The list of what a
complete run holds must agree with the fields the runners write.
"""

import ast
import copy
import importlib.util
import json
import pathlib
import re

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
VERDICT_WORDS = ("None", "never", "UNEXPLAINED", "explained")


def tr(end: float = 20.0) -> dict:
    t = np.linspace(0, end, 41)
    v = -68 + 88 * np.exp(-(((t - 5.5) / 0.4) ** 2))
    return {"t": t.tolist(), "soma": v.tolist(), "axon": (v + 1).tolist()}


def curve(k: int) -> list[float]:
    """A threshold curve rising with the delay, so it has a window."""
    return [20.0 + 4 * i for i in range(k)]


def meta(part: str, rnd: int = 1, side: str = "m") -> dict:
    out = {
        "part": part,
        "round": rnd,
        "cpu": "Test CPU",
        "date": "2026-12-21",
        "cores": 4,
        "peak_rss_mb": 500.0,
        "part_seconds": 3.0,
    }
    if side == "m":
        return out | {
            "matlab": "R2026b",
            "computer": "GLNXA64",
            "last_warning": "",
        }
    return out | {
        "msoaxon": "2.0.0",
        "python": "3.13",
        "numpy": "2",
        "platform": "Linux",
    }


def speed(side: str, rnd: int, quick: int | None = None) -> dict:
    sec = [0.1, 0.12, 0.11] if side == "m" else [0.005, 0.006, 0.0055]
    runs = [{"multi": sec, "two": sec} for _ in range(N)]
    if side == "m":
        if quick is not None:  # MATLAB as fast as msoaxon on one input
            runs[quick] = {"multi": [0.0055] * 3, "two": [0.0055] * 3}
        sw = lambda k, s: {  # noqa: E731
            "seconds": s,
            "multi": curve(k),
            "two": curve(k),
        }
        return meta("speed", rnd) | {
            "first_call_s": 1.5,
            "runs": runs,
            "sweep5": sw(CJ["sweep_small"], 12.0),
            "sweep25": sw(CJ["sweep_big"], 60.0),
        }
    return meta("speed", rnd, "p") | {
        "startup": {"import_s": 0.5, "first_run_s": 0.03},
        "runs": runs,
        "halving5_1": 0.2,
        "halving5_all": 0.3,
        "halving25_1": 1.0,
        "halving25_all": 0.9,
        "search25_1": 2.0,
        "search25_all": 1.5,
    }


def body() -> dict:
    cells = {k: tr() for k in ("multi", "two", "two_compat")}
    rest = {k: tr(CJ["rest_t_end"]) for k in cells}
    big = CJ["sweep_big"]
    return {
        "traces": [cells] * N,
        "rest": rest,
        "halving": {k: curve(big) for k in ("multi", "two")},
        "search": {k: curve(big) for k in cells},
        "rheobase": {"multi": 1000, "two": 800},
        "synaptic": cells,
    }


def files(quick: int | None = None) -> dict:
    """A complete run: file name -> content."""
    run = {**tr(), "seconds": [0.1] * REPS}
    mrun = {
        "default": {**run, "file": "o/f.m"},
        "tight": {**run, "file": "t/f.m"},
    }
    case = lambda r, k: {"case": k, "multi": r, "two": r}  # noqa: E731
    pair = lambda e: {"multi": tr(e), "two": tr(e)}  # noqa: E731
    out = {
        "matlab_results.json": meta("results")
        | {
            "traces": [pair(20.0) for _ in range(N)],
            "rest": pair(CJ["rest_t_end"]),
            "rheobase": {"multi": 1000, "two": 800},
            "runs": {"points": 5, "multi": 40, "two": 41},
            "checked_runs": 72,
            "gkht_two": 0.0114,
            "synaptic": pair(20.0)
            | {"noise_t": tr()["t"], "noise_g": [1.0] * 41},
        },
        "python_results.json": meta("results", 1, "p")
        | {
            "own": body(),
            "tight": body(),
            "gkht": 0.0114,
            "gkht_from_matlab": True,
            "own_noise_used": False,
        },
        "matlab_accuracy.json": meta("accuracy")
        | {
            "tight_tol": 1e-11,
            "tight_copy": "scratch copy",
            "cases": [case(mrun, k) for k in ACC],
        },
        "python_accuracy.json": meta("accuracy", 1, "p")
        | {
            "tight_tol": 1e-11,
            "cases": [case({"default": run, "tight": run}, k) for k in ACC],
        },
    }
    for r in range(1, ROUNDS + 1):
        out[f"matlab_speed_r{r}.json"] = speed("m", r, quick)
        out[f"python_speed_r{r}.json"] = speed("p", r)
    return copy.deepcopy(out)


def write(d: pathlib.Path, content: dict) -> None:
    for name, x in content.items():
        (d / name).write_text(json.dumps(x))


def page(d: pathlib.Path, content: dict) -> tuple[str, bool]:
    write(d, content)
    return report.build_page(d, CJ)


def test_complete_plain_page(tmp_path):
    text, complete = page(tmp_path, files())
    assert complete
    assert "INCOMPLETE" not in text
    assert "Not assessed" not in text
    assert "examined by hand" in text
    for word in VERDICT_WORDS:
        assert word not in text, word
    assert "| 0.00 |" in text  # the threshold table, one row per delay
    assert "were not checked" in text  # the end-time limit is stated


def paths(x, prefix=()):
    """Every place in a JSON value that can be damaged: first and last items."""
    if isinstance(x, dict):
        for k, v in x.items():
            yield (*prefix, k)
            yield from paths(v, (*prefix, k))
    elif isinstance(x, list) and x:
        for i in {0, len(x) - 1}:
            yield (*prefix, i)
            yield from paths(x[i], (*prefix, i))


def at(x, path):
    for k in path:
        x = x[k]
    return x


def mutate(x, path, how):
    x = copy.deepcopy(x)
    node, last = at(x, path[:-1]), path[-1]
    leaf = node[last]
    if how == "delete":
        node.pop(last)  # a key of a dict, or an item of a list
    elif how == "null":
        node[last] = None
    elif how == "empty":
        node[last] = type(leaf)()
    elif how == "cut":
        node[last] = leaf[:2]
    else:  # a text where there is none
        node[last] = "x"
    return x


def applies(leaf, how, path=()):
    if how == "empty" and path[-1:] == ("last_warning",):
        return False  # MATLAB's last warning is empty when there was none
    if how == "empty":
        return not isinstance(leaf, (int, float))  # 0 and false are valid
    if how == "cut":
        return isinstance(leaf, list)
    return not (how == "text" and isinstance(leaf, str))


PARTS = 4  # the damaged files are shared out, so that each test stays short


@pytest.mark.parametrize("part", range(PARTS))
def test_every_gap_is_an_incomplete_page(tmp_path, part):
    base = files()
    write(tmp_path, base)  # one directory; one file is damaged at a time
    seen = tried = 0

    def mine() -> bool:
        nonlocal seen
        seen += 1
        return seen % PARTS == part

    def damaged(name: str, text: str | None, what: object) -> None:
        nonlocal tried
        target = tmp_path / name
        if text is None:
            target.unlink()
        else:
            target.write_text(text)
        _, gaps = report.validate(tmp_path, CJ)
        assert gaps, (name, what)
        if tried % 10 == 0:  # the whole page for one case in ten (slow)
            page_text, complete = report.build_page(tmp_path, CJ)
            assert not complete, (name, what)
            assert "**INCOMPLETE.**" in page_text, (name, what)
            for word in VERDICT_WORDS:
                assert word not in page_text, (name, what, word)
        tried += 1
        target.write_text(json.dumps(base[name]))  # put it back

    for name, content in base.items():
        whole = (
            (None, "missing"),
            ("", "empty"),
            (json.dumps(content)[:50], "truncated"),
        )
        for text, what in whole:
            if mine():
                damaged(name, text, what)
        for path in paths(content):
            for how in ("delete", "empty", "null", "text", "cut"):
                if applies(at(content, path), how, path) and mine():
                    bad = json.dumps(mutate(content, path, how))
                    damaged(name, bad, (path, how))
    assert seen > 1000
    assert tried >= seen // PARTS


def test_a_scalar_where_a_list_belongs_is_a_gap(tmp_path):
    content = files()
    content["matlab_results.json"]["rest"]["multi"]["t"] = 2
    text, complete = page(tmp_path, content)
    assert not complete
    assert "rest.multi" in text


def test_five_files_that_say_round_1_are_not_five_rounds(tmp_path):
    content = files()
    for r in range(2, ROUNDS + 1):
        content[f"python_speed_r{r}.json"]["round"] = 1
    text, complete = page(tmp_path, content)
    assert not complete
    assert "python_speed_r2.json: says round 1" in text


def test_a_trace_cut_to_two_samples_or_short_of_its_end(tmp_path):
    for how in ("two", "short"):
        d = tmp_path / how
        d.mkdir()
        content = files()
        t = content["python_results.json"]["own"]["traces"][0]["multi"]
        keep = 2 if how == "two" else 30
        for k in t:
            t[k] = t[k][:keep]
        text, complete = page(d, content)
        assert not complete, how
        assert "cut short" in text or "not 0 to" in text, how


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
    cj = {
        **CJ,
        "runs": [{**c, "accuracy": k == 0} for k, c in enumerate(CJ["runs"])],
    }
    content = files()
    for name in ("matlab_accuracy.json", "python_accuracy.json"):
        # MATLAB encodes a one-item struct array as an object
        content[name]["cases"] = content[name]["cases"][0]
    write(tmp_path, content)
    text, complete = report.build_page(tmp_path, cj)
    assert complete, text[:600]


def test_noise_not_used_is_a_gap(tmp_path):
    content = files()
    content["python_results.json"]["own_noise_used"] = True
    text, complete = page(tmp_path, content)
    assert not complete
    assert "noise trace was not used" in text


def python_written() -> set[str]:
    """Field names compare_python.py puts in the dicts it writes."""
    tree = ast.parse((DIR / "compare_python.py").read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            for t in targets:
                if (
                    isinstance(t, ast.Name)
                    and t.id == "out"
                    and isinstance(node.value, ast.Dict)
                ):
                    names |= {
                        k.value
                        for k in node.value.keys
                        if isinstance(k, ast.Constant)
                    }
                if (
                    isinstance(t, ast.Subscript)
                    and getattr(t.value, "id", "") == "out"
                    and isinstance(t.slice, ast.Constant)
                ):
                    names.add(t.slice.value)
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "attr", "") == "update"
        ):
            names |= {k.arg for k in node.keywords}
    return names


def test_the_list_agrees_with_what_the_runners_write():
    sch = report.schemas(CJ)
    keys = {
        side: set().union(*(v for k, v in sch.items() if k.startswith(side)))
        for side in ("matlab", "python")
    }
    m = (DIR / "compare_msoaxon.m").read_text()
    first = re.search(r"S = struct\((.*?)\);", m, re.S).group(1)
    written = set(re.findall(r"\bS\.(\w+)", m)) | set(
        re.findall(r"'(\w+)',", first)
    )
    written |= {"sweep5", "sweep25"}  # S.(sprintf('sweep%d', n))
    assert written == keys["matlab"]
    # the f-strings' names (halving5_1 ...) and the results body's own fields
    inner = {"traces", "rest", "halving", "search", "rheobase", "synaptic"}
    dynamic = {
        f"{k}_{w}"
        for k in ("halving5", "halving25", "search25")
        for w in ("1", "all")
    }
    assert python_written() | dynamic == keys["python"] | inner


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


@pytest.mark.repository(".github/workflows")
def test_workflow_rounds_pin_and_summary_before_failing():
    w = (REPO / ".github" / "workflows" / "compare-matlab.yml").read_text()
    assert w.count('compare_python.py" speed') == ROUNDS
    assert "astral-sh/setup-uv@36300bab3f61b84e19f32b6bd26b7897f3c7e951" in w
    assert "persist-credentials: false" in w
    step = w.split("name: Write the page")[1].split("upload-artifact")[0]
    assert step.index("GITHUB_STEP_SUMMARY") < step.index("exit")


def body_of(text: str, title: str) -> str:
    return text.split(f"## {title}\n\n")[1].split("\n## ", maxsplit=1)[0]


def test_spread_is_maximum_minus_minimum(tmp_path):
    content = files()
    for r, v in enumerate((20, 19, 21, 20, 20), 1):
        content[f"matlab_speed_r{r}.json"]["sweep25"]["multi"][0] = float(v)
    text, complete = page(tmp_path, content)
    assert complete
    assert (
        "(maximum minus minimum, over all delays and both models) is 2 nS"
        in text
    )


def test_single_run_times_are_medians_of_round_medians(tmp_path):
    content = files()
    for r in range(1, ROUNDS + 1):  # round medians 0.1 s, 0.1 s, 5 s, 5 s, 5 s
        reps = [0.1] * 3 if r < 3 else [0.05, 5.0, 5.0]
        content[f"matlab_speed_r{r}.json"]["runs"][0]["multi"] = reps
    text, _ = page(tmp_path, content)
    row = next(
        r
        for r in body_of(text, "Speed and cost").splitlines()
        if r.startswith("| 1: EPSGpair 60, node 3 | multi")
    )
    assert "| 5000 (100–5000) ms |" in row  # pooling the repeats would say 100


def test_different_accuracy_ids_show_no_accuracy_table(tmp_path):
    content = files()
    content["python_accuracy.json"]["cases"][0]["case"] = 2
    text, complete = page(tmp_path, content)
    assert not complete
    body = body_of(text, "Accuracy for the time spent")
    assert body.startswith("Not shown: ")
    assert "accuracy inputs differ" in body
    assert "| input |" not in body


def test_an_accuracy_id_that_appears_twice_is_a_gap(tmp_path):
    content = files()
    for side in ("matlab", "python"):
        cases = content[f"{side}_accuracy.json"]["cases"]
        cases[1]["case"] = cases[0]["case"]
    text, complete = page(tmp_path, content)
    assert not complete
    body = body_of(text, "Accuracy for the time spent")
    assert "an accuracy input appears twice" in body
    assert "| input |" not in body


def test_accuracy_is_paired_by_id_not_position(tmp_path):
    content = files()
    content["python_accuracy.json"]["cases"].reverse()
    text, complete = page(tmp_path, content)
    assert complete
    assert "| input |" in body_of(text, "Accuracy for the time spent")


def test_a_section_with_a_gap_shows_only_the_gap(tmp_path):
    content = files()
    content["python_results.json"]["own_noise_used"] = True
    text, complete = page(tmp_path, content)
    assert not complete
    for title in ("Voltage, rest, Synaptic", "Thresholds, window, rheobase"):
        body = body_of(text, title)
        assert body.startswith("Not shown: "), title
        assert "python_results.json" in body
        assert "| delay" not in body
        assert "saved noise" not in body
    assert "| input |" in body_of(text, "Accuracy for the time spent")


def test_a_gap_in_a_speed_file_leaves_the_other_sections(tmp_path):
    content = files()
    del content["python_speed_r3.json"]
    text, _ = page(tmp_path, content)
    assert body_of(text, "Speed and cost").startswith("Not shown: ")
    assert "| delay" in body_of(text, "Thresholds, window, rheobase")


def test_a_huge_integer_is_a_gap(tmp_path):
    content = files()
    content["matlab_results.json"]["rheobase"]["multi"] = 10**350
    text, complete = page(tmp_path, content)
    assert not complete
    assert "rheobase.multi: not a finite number" in text


def gaps_of(text: str) -> str:
    """The lines of the page's opening that list its gaps."""
    return text.split("## ", maxsplit=1)[0]


@pytest.mark.parametrize(
    ("name", "change", "word"),
    [
        ("python_speed_r3.json", {"cpu": "Other machine"}, "cpu differs"),
        ("python_speed_r3.json", {"msoaxon": "1.13.0"}, "msoaxon differs"),
        ("python_results.json", {"numpy": "1"}, "numpy differs"),
        ("python_accuracy.json", {"platform": "Mac"}, "platform differs"),
        ("python_speed_r2.json", {"cores": 2}, "cores differs"),
        ("matlab_speed_r4.json", {"matlab": "R2025b"}, "matlab differs"),
        ("matlab_accuracy.json", {"cpu": "Other machine"}, "cpu differs"),
        ("matlab_results.json", {"date": "2026-11-01"}, "dated 2026-11-01"),
        ("python_speed_r5.json", {"date": "2026-12-30"}, "dated 2026-12-21"),
    ],
)
def test_files_of_different_runs_are_not_a_complete_page(
    tmp_path, name, change, word
):
    # old code: complete, with the header of whichever file came first
    content = files()
    content[name].update(change)
    text, complete = page(tmp_path, content)
    assert not complete
    assert "INCOMPLETE" in text
    assert word in gaps_of(text)


def test_the_two_sides_must_name_one_cpu(tmp_path):
    content = files()
    for n, x in content.items():
        if n.startswith("python"):
            x["cpu"] = "Another CPU"
    text, complete = page(tmp_path, content)
    assert not complete
    assert "not one machine" in gaps_of(text)


def test_a_gkht_that_is_not_the_one_saved_is_a_gap(tmp_path):
    content = files()
    content["python_results.json"]["gkht"] = 875.0  # from Area.mat, it says
    text, complete = page(tmp_path, content)
    assert not complete
    assert "not the one saved from Area.mat" in gaps_of(text)
    assert "875 nS" not in text  # the page does not print what it denies


@pytest.mark.parametrize("ids", [(0, 4, 6), (1, 4, 7), (1, 4), (1, 1, 4, 6)])
def test_the_accuracy_cases_must_be_the_ones_asked_for(tmp_path, ids):
    # old: case 0 read the last input through the index -1
    content = files()
    for side in ("matlab", "python"):
        cases = content[f"{side}_accuracy.json"]["cases"]
        content[f"{side}_accuracy.json"]["cases"] = [
            {**cases[min(i, len(cases) - 1)], "case": c}
            for i, c in enumerate(ids)
        ]
    text, complete = page(tmp_path, content)
    assert not complete
    assert "0: ramp" not in text
    if len(ids) == len(ACC):
        assert f"the cases are not {ACC}" in gaps_of(text)


def test_a_tight_tolerance_that_is_not_cases_json_s_is_a_gap(tmp_path):
    content = files()
    for side in ("matlab", "python"):
        content[f"{side}_accuracy.json"]["tight_tol"] = 1e-9
    text, complete = page(tmp_path, content)
    assert not complete
    assert "tight_tol is not cases.json's" in gaps_of(text)


@pytest.mark.parametrize("where", ["matlab", "python"])
def test_a_zero_threshold_curve_has_no_window_and_is_a_gap(tmp_path, where):
    # old: "two | nan | ..." in the table and a complete page
    content = files()
    if where == "matlab":
        for r in range(1, ROUNDS + 1):
            content[f"matlab_speed_r{r}.json"]["sweep25"]["two"] = [0] * 25
    else:
        content["python_results.json"]["own"]["search"]["two"] = [0.0] * 25
    text, complete = page(tmp_path, content)
    assert not complete
    assert re.search(r"the window of (own )?two", gaps_of(text))
    assert "all zero" in gaps_of(text)
    assert "nan" not in text.split("Coincidence window")[-1].split("##")[0]


def test_the_two_sides_must_be_of_one_date(tmp_path):
    content = files()
    for n, x in content.items():
        if n.startswith("matlab"):
            x["date"] = "2020-01-01"
    text, complete = page(tmp_path, content)
    assert not complete
    assert "not of one run: dated 2020-01-01" in gaps_of(text)


@pytest.mark.parametrize(
    ("t", "g", "word"),
    [
        ([0], [0], "cut short"),
        (tr(10.0)["t"], [1.0] * 41, "not 0 to 20"),
        (tr()["t"], [1.0] * 40, "t and g differ in length"),
        (tr()["t"], [0.0] * 41, "0 throughout"),
    ],
)
def test_a_noise_trace_that_is_not_whole_is_a_gap(tmp_path, t, g, word):
    content = files()
    content["matlab_results.json"]["synaptic"] |= {"noise_t": t, "noise_g": g}
    text, complete = page(tmp_path, content)
    assert not complete
    assert word in gaps_of(text)


def test_a_threshold_below_zero_is_a_gap(tmp_path):
    content = files()
    content["python_results.json"]["own"]["search"]["multi"][0] = -1
    text, complete = page(tmp_path, content)
    assert not complete
    assert "own multi is undefined: the curve is below zero" in gaps_of(text)


def test_the_threshold_grid_is_not_called_one_ns(tmp_path):
    text, _ = page(tmp_path, files())
    assert "1 nS grid" not in text.replace("not on a 1 nS grid", "")
    assert "whole nS" in text
    assert "0.59 nS" in text  # 150/256, the step the bisection ends on
