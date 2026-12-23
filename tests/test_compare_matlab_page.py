"""The comparison's page agrees with the page of the run it names (#329).

docs/compare-matlab-run.md is what scripts/compare_matlab/report.py wrote
from the artifact of one run of the workflow. docs/compare-matlab.md is
written by hand around it. These tests keep the two together.
"""

import importlib.util
import pathlib
import re

import pytest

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
