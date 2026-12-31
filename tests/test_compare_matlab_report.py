"""compare_matlab/report.py on small made-up files, without MATLAB (#329).

One complete fixture is written. The page for it is complete and plain: no
cause, no verdict. Then every file, field and round of it is deleted, emptied,
cut, nulled, one at a time: every item of a list of objects or of lists, and
the first, middle and last number of a list of numbers (#440: only the first
and last item of each list were damaged before). Each time the page must
open with INCOMPLETE and the script must exit with 1. The list of what a
complete run holds must agree with the fields the runners write.
"""

import ast
import copy
import importlib.util
import json
import os
import pathlib
import re
import sys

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
JOB, JOB_ROUNDS = CJ["sweep_job"], CJ["job_rounds"]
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
            "matlabroot": "/opt/matlab",
            "toolboxes": "MATLAB",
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


def job(side: str, rnd: int) -> dict:
    """One round of the larger job."""
    way = lambda s: {"seconds": s, "multi": curve(JOB), "two": curve(JOB)}  # noqa: E731
    order = "one, all" if rnd % 2 else "all, one"
    if side == "m":
        return meta("job", rnd) | {
            "points": JOB,
            "order": order,
            "default_threads": 1,
            "processors": 4,
            "one": way(240.0) | {"threads": 1},
            "all": way(200.0) | {"threads": 4},
        }
    return meta("job", rnd, "p") | {
        "points": JOB,
        "order": order,
        "halving": {"one": way(4.0), "all": way(1.5)},
        "search": {"one": way(7.0), "all": way(2.5)},
        "two_compat": curve(JOB),
    }


def startup() -> dict:
    took = lambda s, mb: {"seconds": s, "peak_rss_mb": mb}  # noqa: E731
    row = {
        "order": "matlab first",
        "matlab_start": took(9.0, 800.0),
        "matlab_first_run": took(11.0, 900.0),
        "python_start": took(0.02, 10.0),
        "python_import": took(0.3, 60.0),
        "python_first_run": took(0.35, 70.0),
    }
    return {
        "part": "startup",
        "round": 1,
        "date": "2026-12-21",
        "part_seconds": 99.0,
        "matlab_command": "matlab -batch",
        "matlab_path": "/usr/bin/matlab",
        "tried": [{"command": "matlab -batch", "seconds": 9.0}],
        "rounds": [copy.deepcopy(row) for _ in range(CJ["startup_rounds"])],
    }


def size() -> dict:
    count = lambda f, n: {"files": f, "lines": n, "code": n - 100}  # noqa: E731
    return {
        "part": "size",
        "round": 1,
        "date": "2026-12-21",
        "part_seconds": 20.0,
        "matlab_code": count(11, 1682),
        "matlab_data_files": 3,
        "python_code": count(25, 20000),
        "rust_code": count(9, 9000),
        "test_code": count(150, 60000),
        "tests_collected": 7000,
        "environment_mb": 600.0,
        "python_mb": 100.0,
        "requires": ["numpy>=2", "msoaxon-core"],
        "packages": 90,
        "matlab_root": "/opt/matlab",
        "matlab_mb": 4000.0,
    }


def body() -> dict:
    cells = {k: tr() for k in ("multi", "two", "two_compat")}
    rest = {k: tr(CJ["rest_t_end"]) for k in cells}
    big = CJ["sweep_big"]
    return {
        "traces": [cells] * N,
        "rest": rest,
        "halving": {k: curve(big) for k in cells},
        "search": {k: curve(big) for k in cells},
        "rheobase": {"multi": 1000, "two": 800, "two_compat": 790},
        "by_hand_same": True,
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
            "rheobase_runs": {"multi": 14, "two": 15},
            "synaptic_error": "",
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
            "counts": {"points": 5}
            | {
                k: {"multi": 40, "two": 45, "same_result": True}
                for k in ("halving", "rheobase", "search", "search_all")
            },
        },
        "matlab_accuracy.json": meta("accuracy")
        | {
            "tight_tol": 1e-11,
            "tight_copy": "scratch copy",
            "cases": [case(mrun, k) for k in ACC],
            "extra_error": "",
            "tight_rest": pair(CJ["rest_t_end"]),
            "tight_rheobase": {"multi": 1000, "two": 800},
            "tight_synaptic": pair(20.0),
            "tight_sweep": {
                "multi": curve(CJ["sweep_big"]),
                "two": curve(CJ["sweep_big"]),
                "file": "t/f.m",
            },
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
    for r in range(1, JOB_ROUNDS + 1):
        out[f"matlab_job_r{r}.json"] = job("m", r)
        out[f"python_job_r{r}.json"] = job("p", r)
    out["startup.json"] = startup()
    out["size.json"] = size()
    # through JSON, so that no two places are one object: a deep copy keeps
    # them one, and damage to the first item then reached every item (#440)
    return json.loads(json.dumps(out))


def test_no_two_places_of_the_fixture_are_one_object():
    seen: dict[int, tuple] = {}
    for name, content in files().items():
        for path in paths(content):
            x = at(content, path)
            if isinstance(x, (dict, list)):
                assert id(x) not in seen, (name, path, seen[id(x)])
                seen[id(x)] = (name, path)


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
    assert text.count("\n## ") == len(report.SECTIONS)
    assert "Not shown" not in text
    assert "Failed to build" not in text
    for word in VERDICT_WORDS:
        assert word not in text, word
    assert "| 0.00 |" in text  # the threshold table, one row per delay
    assert "were not checked" in text  # the end-time limit is stated


def paths(x, prefix=()):
    """Every place in a JSON value that can be damaged.

    Every item of a list of objects or lists; of a list of numbers or texts
    the first, the middle and the last.
    """
    if isinstance(x, dict):
        for k, v in x.items():
            yield (*prefix, k)
            yield from paths(v, (*prefix, k))
    elif isinstance(x, list) and x:
        plain = not isinstance(x[0], (dict, list))
        some = sorted({0, len(x) // 2, len(x) - 1})
        for i in some if plain else range(len(x)):
            yield (*prefix, i)
            yield from paths(x[i], (*prefix, i))


def test_paths_reach_every_item_of_a_list_of_objects():
    found = set(paths({"a": [{"b": 1}, {"b": 2}, {"b": 3}], "c": [1, 2, 3, 4]}))
    assert {("a", i, "b") for i in range(3)} <= found
    assert {("c", 0), ("c", 2), ("c", 3)} <= found
    assert ("c", 1) not in found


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
    if how == "empty" and path[-1] in EMPTY_IS_VALID:
        return False  # MATLAB's last warning is empty when there was none
    if path[0] in ANY_LENGTH:  # a list that may hold any number of items
        if how == "cut" or (how == "delete" and isinstance(path[-1], int)):
            return False
        if path[0] == "tried" and len(path) > 2 and path[-1] != "command":
            return False  # what startup.py tried is free but for its name
    if how == "empty":
        return not isinstance(leaf, (int, float))  # 0 and false are valid
    if how == "cut":
        return isinstance(leaf, list)
    return not (how == "text" and isinstance(leaf, str))


ANY_LENGTH = ("requires", "tried")
SCH = report.schemas(CJ)
EMPTY_IS_VALID = ("last_warning", "toolboxes", "matlab_path")
EMPTY_IS_VALID += ("synaptic_error", "extra_error")
PARTS = 16  # the damaged files are shared out, so that each test stays short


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
        # the file alone first (validate's own check of one file, quick);
        # then the whole run, when the file alone shows nothing
        gaps = None
        if text is not None:
            try:
                gaps = report.file_gaps(name, json.loads(text), SCH[name])[1]
            except ValueError:
                gaps = None
        if not gaps:
            _, gaps = report.validate(tmp_path, CJ)
        assert gaps, (name, what)
        # the whole page for one case in 25 (slow); counted in the eight
        # shares the cases once had, so that the same cases get a page
        # however many parts there are
        if ((seen - 1) // 8) % 25 == 0:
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
    written |= {"one", "all"}  # S.(o{1}), the job's two ways
    assert written == keys["matlab"]
    # the f-strings' names (halving5_1 ...) and the results body's own fields
    inner = {"traces", "rest", "halving", "search", "rheobase", "synaptic"}
    inner |= {"by_hand_same"}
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
    for title in (
        "Voltage, peaks and differences",
        "Thresholds, window, rheobase",
    ):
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


# ---- the parts added for 2.0.0's comparison (#329) -------------------------


def row_of(text: str, title: str, start: str) -> str:
    return next(
        r for r in body_of(text, title).splitlines() if r.startswith(start)
    )


def test_the_run_is_named_when_given(tmp_path):
    write(tmp_path, files())
    text, _ = report.build_page(tmp_path, CJ, "12345")
    assert text.splitlines()[0].endswith("MATLAB code: run 12345")
    _, intro, made = text.split("\n\n")[:3]
    assert f"{intro}\n\n" == report.INTRO
    assert made.startswith(
        "Run 12345 of the `compare-matlab` workflow. MATLAB R2026b"
    )
    made = report.build_page(tmp_path, CJ)[0].split("\n\n")[2]
    assert made.startswith("MATLAB R2026b")
    assert "Run " not in made


def test_a_peak_has_its_time(tmp_path):
    content = files()
    t = content["matlab_results.json"]["traces"][2]["two"]
    t["soma"][7] = 55.0  # the sample at 3.5 ms
    t["axon"][30] = 44.0  # the sample at 15 ms
    text, complete = page(tmp_path, content)
    assert complete
    row = next(
        r
        for r in body_of(text, "Voltage, peaks and differences").splitlines()
        if r.startswith("| 3: EPSGpair 60, node 5 | two")
    )
    cells = [c.strip() for c in row.split("|")[1:-1]]
    # soma peak and its time, MATLAB then msoaxon; then the axon's
    assert cells[2:6] == ["55", "20", "3.5", "5.5"]
    assert cells[6:10] == ["44", "21", "15", "5.5"]


def test_differences_are_between_the_named_runs(tmp_path):
    content = files()
    case = content["matlab_accuracy.json"]["cases"][3]
    assert case["case"] == 4
    case["multi"]["tight"]["soma"][10] += 2.0  # MATLAB's tight run only
    text, complete = page(tmp_path, content)
    assert complete
    body = body_of(text, "Voltage, peaks and differences")
    body = body.split("Largest difference [mV]")[1]
    row = next(r for r in body.splitlines() if r.startswith("| 4: EPSG 60"))
    cells = [c.strip() for c in row.split("|")[1:-1]]
    assert cells[1] == "multi"
    # MATLAB and msoaxon (straight lines, then splines); MATLAB and its
    # tight; msoaxon and its tight; both tight
    assert cells[2:7] == ["0", "0", "2", "0", "2"]
    assert cells[7:] == ["-", "-", "-"]


def test_the_error_of_msoaxon_with_twocpt_s_gkht_has_its_column(tmp_path):
    content = files()
    tight = content["python_results.json"]["tight"]["traces"][3]
    tight["two_compat"]["soma"][10] += 2.0  # that tight run only
    text, complete = page(tmp_path, content)
    assert complete
    body = body_of(text, "Voltage, peaks and differences")
    head, *rows = body.split("Largest difference [mV]")[1].split("\n| ")
    assert "The last three columns are `two` only" in head
    assert rows[0].split("\n")[0].split(" | ")[-2:] == [
        "msoaxon with TwoCpt.m's gKHT and its tight run",
        "both tight runs, msoaxon with TwoCpt.m's gKHT |",
    ]
    row = next(r for r in rows if r.startswith("4: EPSG 60, node 3 | two"))
    cells = [c.strip() for c in row.split("|")[:-1]]
    # MATLAB and it; it and its tight run; both tight runs
    assert cells[7:] == ["0", "2", "2"]


def test_rest_and_drift(tmp_path):
    content = files()
    end = CJ["rest_t_end"]
    t = np.linspace(0, end, 41)
    soma = -68 + 0.3 * t / end  # 0.3 mV up over the run
    content["matlab_results.json"]["rest"]["multi"] = {
        "t": t.tolist(),
        "soma": soma.tolist(),
        "axon": (soma + 0.1 * t / end).tolist(),
    }
    text, complete = page(tmp_path, content)
    assert complete
    row = row_of(text, "Resting potential and drift", "| multi | MATLAB")
    cells = [c.strip() for c in row.split("|")[1:-1]]
    assert cells[2:5] == ["-68", "-67.7", "-67.6"]
    assert cells[5:] == ["0.3", "0.4", "0.03"]  # 10 ms of 100 at the end


def test_runs_per_threshold_of_both_sides(tmp_path):
    content = files()
    content["python_results.json"]["counts"]["search_all"]["two"] = 250
    text, complete = page(tmp_path, content)
    assert complete
    body = body_of(text, "Speed and cost")
    assert "| bisection, EPSG pair, 5 delays | multi | 8.0 | 8.0 |" in body
    assert "| bisection, EPSG pair, 5 delays | two | 8.2 | 9.0 |" in body
    assert "| bisection, rheobase, one step | two | 15.0 | 45.0 |" in body
    assert "| msoaxon's own search, 25 delays | two | - | 10.0 |" in body


@pytest.mark.parametrize(
    ("change", "word"),
    [
        (("counts", "search", "same_result"), "another result"),
        (("own", "by_hand_same"), "written out by hand"),
        (("tight", "by_hand_same"), "written out by hand"),
    ],
)
def test_a_count_or_a_hand_search_that_disagrees_is_a_gap(
    tmp_path, change, word
):
    content = files()
    at(content["python_results.json"], change[:-1])[change[-1]] = False
    text, complete = page(tmp_path, content)
    assert not complete
    assert word in gaps_of(text)


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("matlab_results.json", "synaptic_error"),
        ("matlab_accuracy.json", "extra_error"),
    ],
)
def test_a_part_s_own_failure_is_a_gap_in_its_words(tmp_path, name, key):
    content = files()
    content[name][key] = "sweep: Undefined function 'interp1q'; "
    text, complete = page(tmp_path, content)
    assert not complete
    assert f"{name}: {key}: sweep: Undefined function" in gaps_of(text)


def test_a_tight_sweep_from_the_original_files_is_a_gap(tmp_path):
    content = files()
    content["matlab_accuracy.json"]["tight_sweep"]["file"] = "o/f.m"
    text, complete = page(tmp_path, content)
    assert not complete
    assert "tight sweep did not call its tight runs' file" in gaps_of(text)


def test_the_larger_job(tmp_path):
    content = files()
    content["matlab_job_r2.json"]["one"]["seconds"] = 300.0
    content["python_job_r2.json"]["halving"]["all"]["seconds"] = 3.0
    text, complete = page(tmp_path, content)
    assert complete
    title = "A larger job, one core and all cores"
    assert "| MATLAB, one thread | 240 (240–300) s | 1 (1–1)× |" in text
    assert "| MATLAB, 4 threads | 200 (200–200) s | 1.2 (1.2–1.5)× |" in text
    assert row_of(text, title, "| msoaxon, one core").endswith(
        "| 4 (4–4) s | 60 (60–75)× |"
    )
    assert row_of(text, title, "| msoaxon, all cores").endswith(
        "| 1.5 (1.5–3) s | 160 (100–160)× |"
    )
    assert f"sweep of {JOB} delays" in body_of(text, title)
    assert "`multi` 0 of 100 (largest 0)" in body_of(text, title)


@pytest.mark.parametrize("name", ["matlab_job_r1.json", "python_job_r3.json"])
def test_one_core_and_all_cores_must_agree(tmp_path, name):
    content = files()
    x = content[name]
    (x if "one" in x else x["halving"])["all"]["two"][57] += 1
    text, complete = page(tmp_path, content)
    assert not complete
    assert f"{name}: the results on one core and on all cores" in gaps_of(text)
    title = "A larger job, one core and all cores"
    assert body_of(text, title).startswith("Not shown: ")


@pytest.mark.parametrize(
    ("change", "word"),
    [
        (("all", "threads", 1), "all-threads run was not on every processor"),
        (("one", "threads", 2), "one-thread run was not on 1 thread"),
        (("default_threads", None, 4), "threads or processors differ by round"),
    ],
)
def test_the_threads_of_every_round_are_the_ones_named(tmp_path, change, word):
    # old code: complete, and "4 threads" from round 1, with round 2 on one
    content = files()
    x = content["matlab_job_r2.json"]
    key, inner, value = change
    if inner:
        x[key][inner] = value
    else:
        x[key] = value
    text, complete = page(tmp_path, content)
    assert not complete
    assert word in gaps_of(text)
    title = "A larger job, one core and all cores"
    assert body_of(text, title).startswith("Not shown: ")
    assert body_of(text, "Summary").startswith("Not shown: ")


@pytest.mark.parametrize("name", ["matlab_job_r3.json", "python_job_r2.json"])
def test_every_round_of_the_job_gives_the_same_thresholds(tmp_path, name):
    content = files()
    x = content[name]
    x = x if "one" in x else x["halving"]
    for way in ("one", "all"):  # the round agrees with itself
        x[way]["multi"][40] += 1
    text, complete = page(tmp_path, content)
    assert not complete
    assert "the results differ by round" in gaps_of(text)


def test_the_thresholds_with_twocpt_s_gkht_are_those_of_every_round(tmp_path):
    # old code: complete, "0 of 100" from round 1, with round 2 another value
    content = files()
    content["python_job_r2.json"]["two_compat"][56] += 1
    text, complete = page(tmp_path, content)
    assert not complete
    gap = "python_job_r1.json and python_job_r2.json: the results differ"
    assert gap in gaps_of(text)
    title = "A larger job, one core and all cores"
    assert body_of(text, title).startswith("Not shown: ")


def test_processors_that_change_between_rounds_are_a_gap(tmp_path):
    content = files()
    content["python_job_r3.json"]["cores"] = 2
    text, complete = page(tmp_path, content)
    assert not complete
    assert "the threads or processors differ by round" in gaps_of(text)


def test_the_speed_section_says_the_work_is_not_the_same(tmp_path):
    text, complete = page(tmp_path, files())
    assert complete
    body = body_of(text, "Speed and cost")
    note = body.index("**Not the same work per call.**")
    assert note < body.index("| one run |") < body.index("| sweep |")
    assert "stops a trial at its first spike" in body
    assert "does not integrate it again" in body
    assert "keeps nothing for a step or a Synaptic input" in body
    rows = [r for r in body.splitlines() if r.startswith("| sweep of")]
    assert len(rows) == 6
    assert all("MATLAB serial, msoaxon on" in r for r in rows[:4])
    assert "do not do the same work per call" in body_of(text, "Summary")


def test_memory_and_disk_name_their_units(tmp_path):
    text, complete = page(tmp_path, files())
    assert complete
    start = body_of(text, "Start-up and peak memory")
    assert "MiB (2^20 bytes)" in start
    assert " MB |" not in start
    assert " MB |" not in body_of(text, "Summary")
    size = body_of(text, "Size of the two projects")
    assert "(10^6 bytes)" in size
    assert "MiB" not in size
    assert "does not begin with the language's line-comment sign" in size
    assert "with the test tools and without the documentation tools" in size


def test_start_up_table_and_a_matlab_that_did_not_start(tmp_path):
    content = files()
    text, complete = page(tmp_path, content)
    title = "Start-up and peak memory"
    assert complete
    assert "| MATLAB: start and stop | 9 (9–9) s | 800 (800–800) MiB |" in text
    assert row_of(text, title, "| msoaxon: start, import").endswith(
        "| 0.35 (0.35–0.35) s | 70 (70–70) MiB |"
    )
    # the fourth round's MATLAB failed: startup.py keeps the error text
    content["startup.json"]["rounds"][3]["matlab_start"] = {"error": "exit 1"}
    text, complete = page(tmp_path, content)
    assert not complete
    assert "rounds[3].matlab_start.seconds" in gaps_of(text)
    assert body_of(text, title).startswith("Not shown: ")
    assert "| one run |" in body_of(text, "Speed and cost")


def test_where_matlab_does_as_well_or_better(tmp_path):
    title = "Where MATLAB does as well or better"
    text, complete = page(tmp_path, files())
    assert complete
    body = body_of(text, title)
    n = 2 * N + 4
    assert f"in 0 of the {n} timed rows" in body
    # the rows above are warm; the larger job and a new process have their
    # own smallest ratios, and the new process's is the page's smallest
    assert "the larger job, smallest ratio of any round 60×" in body
    assert "first result, smallest ratio of any round 31.43×" in body
    assert "MATLAB was the faster in 0 of these." in body
    # the fixture's two sides have the same traces: the same error everywhere
    assert f"in {2 * len(ACC)} of the {2 * len(ACC)} rows" in body
    content = files(quick=2)  # MATLAB as fast as msoaxon on input 3
    acc = content["matlab_accuracy.json"]["cases"]
    for c in acc[1:]:
        c["two"]["tight"]["soma"][5] += 0.5  # MATLAB's error larger there
    text, complete = page(tmp_path, content)
    assert complete
    body = body_of(text, title)
    assert f"in 2 of the {n} timed rows" in body
    assert "3: EPSGpair 60, node 5, multi (1 (1–1)×)" in body
    assert "The smallest ratio of any round in those rows is 1×" in body
    late = content["startup.json"]["rounds"][2]
    late["matlab_first_run"]["seconds"] = 0.3  # MATLAB the faster, once
    text, complete = page(tmp_path, content)
    assert complete
    body = body_of(text, title)
    assert "first result, smallest ratio of any round 0.8571×" in body
    assert "MATLAB was the faster in 1 of these." in body
    assert f"in {len(ACC) + 1} of the {2 * len(ACC)} rows" in body
    assert body.count("| two |") == 1  # only the first input's 2-CPT row


def test_size_of_both(tmp_path):
    text, complete = page(tmp_path, files())
    assert complete
    body = body_of(text, "Size of the two projects")
    assert "| the 2020 MATLAB files (`.m`) | 11 | 1682 | 1582 |" in body
    assert "pytest collects 7000 tests" in body
    assert "| MATLAB as installed for this run | 4000 MB |" in body
    assert "requires: numpy>=2, msoaxon-core." in body


def test_a_fault_in_a_later_item_is_a_gap(tmp_path):
    # #440: only the first and last item of each list were damaged before
    content = files()
    del content["python_results.json"]["tight"]["traces"][4]["two"]["axon"]
    content["matlab_speed_r3.json"]["runs"][5]["multi"][1] = None
    text, complete = page(tmp_path, content)
    assert not complete
    assert "tight.traces[4].two: axon" in gaps_of(text)
    assert "matlab_speed_r3.json.runs[5].multi[1]: not" in gaps_of(text)


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_size_counts_code_lines(tmp_path):
    size = load("size")
    (tmp_path / "a.m").write_text("% a comment\n\nx = 1; % kept\n  %% more\n")
    (tmp_path / "b.py").write_text('"""Doc."""\n# note\n\nx = 1\n')
    (tmp_path / "c.rs").write_text("// note\nfn f() {}\n")
    got = size.lines(sorted(tmp_path.iterdir()))
    assert got == {"files": 3, "lines": 10, "code": 4}
    (tmp_path / "d.bin").write_bytes(b"x" * 2_000_000)
    assert size.disk_mb(tmp_path) == pytest.approx(2.0, abs=0.01)


def test_startup_commands_are_one_run_of_the_first_input():
    startup = load("startup")
    c = CJ["runs"][0]
    cmd = startup.matlab_run("/x/original")
    assert cmd.startswith("addpath('/x/original','-begin');")
    assert f"msoAxon('{c['stim']}',{c['start']},{c['stop']},{c['amp']}," in cmd
    assert f"'active-full',{CJ['t_end']},{CJ['v0']},1,Syn)" in cmd
    assert f"msoaxon.Multi(v0={CJ['v0']},node={c['node']})" in startup.PY_RUN


@pytest.mark.skipif(not hasattr(os, "wait4"), reason="os.wait4: not Windows")
def test_startup_measures_a_process_and_keeps_an_error(tmp_path):
    startup = load("startup")
    ok = startup.measure([sys.executable, "-c", "pass"], str(tmp_path))
    assert ok["seconds"] > 0
    assert ok["peak_rss_mb"] > 1
    bad = startup.measure(
        [sys.executable, "-c", "import sys; sys.exit('no licence')"],
        str(tmp_path),
    )
    assert bad == {"error": "exit 1: no licence"}
    gone = startup.measure(["no-such-program-329"], str(tmp_path))
    assert gone["error"].startswith("FileNotFoundError")


@pytest.mark.repository(".github/workflows")
def test_workflow_runs_the_job_start_up_and_size_and_sets_no_mode():
    w = (REPO / ".github" / "workflows" / "compare-matlab.yml").read_text()
    assert "MSOAXON_MODE" not in w  # only 1.x read it (#440)
    assert w.count('compare_python.py" job') == JOB_ROUNDS
    assert w.count("compare_msoaxon('job'") == JOB_ROUNDS
    assert w.count("compare_msoaxon('speed'") == ROUNDS
    for r in range(1, JOB_ROUNDS + 1):  # taking turns: who goes first changes
        m = w.index(f"matlab_job_r{r}.json")
        p = w.index(f"python_job_r{r}.json")
        assert (m < p) == (r % 2 == 1), r
    assert 'startup.py" "$OUT/startup.json"' in w
    assert 'size.py" "$OUT/size.json" "$ORIG"' in w
    assert 'report.py" "$OUT" "$OUT/report.md" "$GITHUB_RUN_ID"' in w
    assert "pull_request" not in w.split("jobs:")[0].split("on:")[1]


def smooth(t):
    """A voltage with a corner at 5 ms, where an input starts."""
    bump = 20 * np.exp(-(((t - 8) / 1.5) ** 2))
    return -68 + bump + 3 * np.maximum(t - 5, 0)


def test_a_run_is_read_between_its_points_by_splines():
    def run(n):
        t = np.linspace(0, 20, n)
        return {"t": t.tolist(), "soma": smooth(t), "axon": smooth(t) + 1}

    ref, other = run(201), run(173)
    lines = report.gap(other, ref)
    splines = report.gap(other, ref, (5.0, 10.0))
    across = report.gap(other, ref, (50.0,))  # no knot at the corner
    assert lines > 1e-2
    assert splines < 1e-4
    assert across > 10 * splines
    # on the reference's own points nothing is read between points
    assert report.gap(ref, ref, (5.0, 10.0)) < 1e-12
    assert report.max_diff(other, ref, (5.0, 10.0)) >= splines
    # a stretch with too few samples for a spline keeps the straight lines
    few = report.at_times(ref, "soma", np.array([0.05]), (0.2, 10.0))
    assert few[0] == pytest.approx(np.interp(0.05, ref["t"], ref["soma"]))


def test_the_error_is_at_the_run_s_own_points(tmp_path):
    content = files()
    t = np.linspace(0, 20, 41)
    fine = np.linspace(0, 20, 401)
    for side in ("matlab", "python"):
        run = content[f"{side}_accuracy.json"]["cases"][0]["multi"]
        run["default"] |= {
            "t": t.tolist(),
            "soma": smooth(t).tolist(),
            "axon": smooth(t).tolist(),
        }
        run["tight"] |= {
            "t": fine.tolist(),
            "soma": smooth(fine).tolist(),
            "axon": smooth(fine).tolist(),
        }
    content["matlab_accuracy.json"]["cases"][0]["multi"]["default"]["soma"][
        20
    ] += 0.25
    text, complete = page(tmp_path, content)
    assert complete
    title = "Accuracy for the time spent"
    row = row_of(text, title, "| 1: EPSGpair 60 | multi | MATLAB")
    cells = [c.strip() for c in row.split("|")[1:-1]]
    assert float(cells[3]) == pytest.approx(0.25, abs=1e-3)  # the fault alone
    assert float(cells[4]) > 0.4  # and what straight lines add to it
    assert cells[5] == "41"
    row = row_of(text, title, "| 1: EPSGpair 60 | multi | msoaxon")
    cells = [c.strip() for c in row.split("|")[1:-1]]
    assert float(cells[3]) < 1e-3
    assert float(cells[4]) > 0.1
    # the summary and the list of where MATLAB is better use the first
    better = body_of(text, "Where MATLAB does as well or better")
    assert "| 1: EPSGpair 60 | multi |" not in better
    assert "0–0.25 mV" in row_of(
        text, "Summary", "| Solver's error at its own tolerance, 45"
    )


def test_summary_has_every_headline(tmp_path):
    text, complete = page(tmp_path, files(quick=2))
    assert complete
    body = body_of(text, "Summary")
    assert text.index("## Summary") < text.index("## Voltage")
    for row in (
        "| One run, 45 compartments: range over the 8 inputs "
        "| 5.5–110 ms | 5.5–5.5 ms | 20× (1–20) |",
        "| Sweep of 25 delays, both models, bisection: MATLAB serial, "
        "msoaxon on all cores "
        "| 60 (60–60) s | 0.9 (0.9–0.9) s | 66.67 (66.67–66.67)× |",
        "| Sweep of 100 delays, both models, bisection: MATLAB on one "
        "thread, msoaxon on one core | 240 (240–240) s | 4 (4–4) s "
        "| 60 (60–60)× |",
        "| Sweep of 100 delays, both models, bisection: MATLAB on 4 "
        "threads, msoaxon on all cores | 200 (200–200) s | 1.5 (1.5–1.5) s "
        "| 133.3 (133.3–133.3)× |",
        "| A new process: start, one 45-compartment run, stop "
        "| 11 (11–11) s | 0.35 (0.35–0.35) s | 31.43 (31.43–31.43)× |",
        "| Peak memory of that process | 900 (900–900) MiB | 70 (70–70) MiB "
        "| 12.86 (12.86–12.86)× |",
    ):
        assert row in body, row
    content = files()
    del content["startup.json"]
    (tmp_path / "x").mkdir()
    text, complete = page(tmp_path / "x", content)
    assert not complete
    assert body_of(text, "Summary").startswith("Not shown: startup.json")
