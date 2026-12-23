"""The weekly audit of the locked packages (#445) runs, and blocks nothing."""

import pathlib
import re

import pytest

pytestmark = pytest.mark.repository(".github/workflows")
WORKFLOWS = pathlib.Path(__file__).resolve().parents[1] / ".github/workflows"


def _triggers(text):
    """Returns the keys of a workflow's `on:` block."""
    block = text.split("\non:\n")[1].split("\n\n")[0]
    return re.findall(r"^  (\w+):", block, re.M)


def test_the_audit_is_scheduled_and_no_check_of_a_pull_request():
    text = (WORKFLOWS / "audit.yml").read_text(encoding="utf-8")
    assert _triggers(text) == ["schedule", "workflow_dispatch"]
    # both locks, each as it is in the repository
    assert "audit --file rust/Cargo.lock --deny yanked" in text
    assert "uv audit --locked" in text


def test_a_red_audit_opens_an_issue():
    report = (WORKFLOWS / "nightly-report.yml").read_text(encoding="utf-8")
    audit = (WORKFLOWS / "audit.yml").read_text(encoding="utf-8")
    name = re.search(r"^name: (.+)$", audit, re.M)
    listed = re.search(r"^    workflows: \[(.+)\]$", report, re.M).group(1)
    assert name.group(1) in [w.strip(' "') for w in listed.split(",")]
    assert '"audit.yml/runs?event=schedule&"' in report


def test_no_other_workflow_waits_for_the_audit():
    for path in WORKFLOWS.glob("*.y*ml"):
        if path.name not in ("audit.yml", "nightly-report.yml"):
            text = path.read_text(encoding="utf-8")
            assert "audit.yml" not in text, path.name
