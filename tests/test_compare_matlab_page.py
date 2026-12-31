"""The comparison's page agrees with the page of the run it names (#329).

docs/compare-matlab-run.md is what scripts/compare_matlab/report.py wrote
from the artifact of one run of the workflow. docs/compare-matlab.md is
written by hand around it. These tests keep the two together, and with them
docs/compare-matlab-residuals.md, which residuals.py wrote from the same
files; that script's change to the model is tested here too.
"""

import dataclasses
import importlib
import importlib.util
import json
import pathlib
import re
import sys

import pytest

from msoaxon import two

pytestmark = pytest.mark.repository("docs/")

REPO = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "compare_report_page", REPO / "scripts" / "compare_matlab" / "report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def text(name: str) -> str:
    return (REPO / "docs" / name).read_text(encoding="utf-8")


def run_id() -> str:
    first = text("compare-matlab-run.md").splitlines()[0]
    found = re.fullmatch(r"# .*: run (\d+)", first)
    assert found, first
    return found.group(1)


def table(page: str, heading: str) -> list[str]:
    """The table rows under a heading, up to the next heading."""
    body = page.split(f"## {heading}\n", 1)[1].split("\n## ", 1)[0]
    return [line for line in body.splitlines() if line.startswith("|")]


def test_the_run_s_page_is_complete_and_has_every_section():
    page = text("compare-matlab-run.md")
    assert "INCOMPLETE" not in page
    assert "Not shown" not in page
    titles = [title for title, _ in report.SECTIONS]
    assert re.findall(r"^## (.*)$", page, re.M) == titles


def test_the_page_names_the_run_of_the_run_s_page():
    page = text("compare-matlab.md")
    ids = set(re.findall(r"actions/runs/(\d+)", page))
    assert ids == {run_id()}
    assert f"run {run_id()}" in page
    assert "compare-matlab-run.md" in page


def test_the_headline_table_is_the_run_s_summary():
    rows = table(text("compare-matlab-run.md"), "Summary")
    assert len(rows) > 5
    assert table(text("compare-matlab.md"), "Headline numbers") == rows


def test_the_page_says_how_to_repeat_it_and_what_is_not_known():
    page = text("compare-matlab.md")
    assert "gh workflow run compare-matlab.yml" in page
    assert "v1.14.0" in page
    assert "UNEXPLAINED" in page
    # No place is left that was to be filled in from the run.
    left = r"\b(RUN[A-Z]+|[A-Z]+MB|[A-Z]+TABLE|CAPABILITY|ACCTIMES"
    left += r"|SMALLEST|SWEEP5[A-Z]+|START[MP]|MEM[MP])\b"
    assert not re.search(left, page)


def test_the_page_of_what_remains_is_of_the_same_run():
    page = text("compare-matlab-residuals.md")
    first = page.splitlines()[0]
    assert first == f"# What remains between the tight runs: run {run_id()}"
    assert "compare-matlab-residuals.md" in text("compare-matlab.md")
    assert "scripts/compare_matlab/residuals.py" in text("compare-matlab.md")


def test_the_page_says_the_two_codes_do_not_do_the_same_work():
    page = text("compare-matlab.md")
    # before the headline table, as the review of #329 asked
    note = page.index("do not do the same work per call")
    assert note < page.index("## Headline numbers")
    assert "stops a trial at its first spike" in page
    assert "MiB (2^20 bytes)" in page
    assert "MATLAB serial, msoaxon on all cores" in page


@pytest.fixture
def residuals(monkeypatch):
    """scripts/compare_matlab/residuals.py, loaded from its folder."""
    folder = REPO / "scripts" / "compare_matlab"
    monkeypatch.syspath_prepend(str(folder))
    for name in ("residuals", "compare_python", "report"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("residuals")
    yield module
    for name in ("residuals", "compare_python", "report"):
        sys.modules.pop(name, None)


def opening(page: str) -> list[str]:
    """The title and the introduction, the page's first two paragraphs."""
    return page.split("\n\n", 2)[:2]


def test_the_run_s_page_opens_as_report_py_writes_it():
    # the title and the introduction need no data
    written = report.header({}, run_id())
    assert opening(text("compare-matlab-run.md")) == opening(written)
    assert opening(written)[1] == report.INTRO.strip()


def test_the_page_of_what_remains_opens_as_residuals_py_writes_it(
    residuals, monkeypatch, tmp_path
):
    # main() writes the page; its two tables, which take the run's files and
    # new runs of the model, are left out
    for name in ("matlab_results", "matlab_accuracy", "python_results"):
        content = {"tight_tol": residuals.TIGHT}
        (tmp_path / f"{name}.json").write_text(json.dumps(content))
    for name in ("rest_and_inputs", "synaptic_runs"):
        monkeypatch.setattr(residuals, name, lambda *_: "")
    out = tmp_path / "page.md"
    argv = ["residuals.py", str(tmp_path), str(out), run_id()]
    monkeypatch.setattr(sys, "argv", argv)
    residuals.main()
    written = out.read_text(encoding="utf-8")
    assert opening(text("compare-matlab-residuals.md")) == opening(written)
    assert opening(written)[1] == residuals.INTRO.strip()


@pytest.mark.parametrize("name", ["report", "residuals"])
def test_an_introduction_states_no_result(residuals, name):
    # it is the same for every run, so a number in it could become wrong
    intro = (report if name == "report" else residuals).INTRO
    assert not re.search(r"\d", intro)


def test_twocptode_s_resting_kht_is_put_back_and_taken_out(residuals):
    shipped = two.get_params
    args, kw = (-68.0, 3, 1, "active-full"), {"gKHT": 0.0114}
    p, q = shipped(*args, **kw), residuals.matlab_way(*args, **kw)
    assert p.IKHT0 != 0
    assert q.IKHT0 == 0
    # the leak has KHT's resting conductance again
    assert q.glk1 - p.glk1 == pytest.approx(p.IKHT0 / (p.Vrest - p.VK))
    changed = {
        f.name
        for f in dataclasses.fields(p)
        if repr(getattr(p, f.name)) != repr(getattr(q, f.name))
    }
    assert changed == {"IKHT0", "glk1"}
    seen = residuals.with_params(residuals.matlab_way, lambda: two.get_params)
    assert seen is residuals.matlab_way
    assert two.get_params is shipped


def test_rest_drifts_only_with_twocptode_s_resting_kht(residuals):
    cell = residuals.compat(3, 0.0114, 1e-9)

    def rest():
        return residuals.cp.trace(cell, residuals.REST, 30)

    assert residuals.drift(rest()) == 0
    moved = residuals.drift(residuals.with_params(residuals.matlab_way, rest))
    assert -1e-6 < moved < 0
