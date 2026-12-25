"""The weekly audit of the locked packages (#445) runs, and blocks nothing.

The workflows are read as text, without their comments and blank lines: the
tests have no YAML reader. Each check below was tried against the fault it is
there for (a `pull_request:` trigger, a daily schedule, `echo` before a
command, a report on `push`, another workflow started by this one).
"""

import pathlib
import re

import pytest

pytestmark = pytest.mark.repository(".github/workflows")
WORKFLOWS = pathlib.Path(__file__).resolve().parents[1] / ".github/workflows"


def _lines(name):
    """Returns a workflow's lines that say something, comments cut off."""
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    cut = (re.sub(r"(^|\s+)#.*$", "", line) for line in text.splitlines())
    return [line.rstrip() for line in cut if line.strip()]


def _block(lines, head):
    """Returns the line `head` and the deeper-indented lines after it."""
    start = lines.index(head)
    depth = len(head) - len(head.lstrip())
    end = start + 1
    while end < len(lines) and re.match(rf" {{{depth + 1},}}\S", lines[end]):
        end += 1
    return lines[start:end]


def _runs(job):
    """Returns each `run:` of a job's lines, a script as its lines."""
    out = []
    for i, line in enumerate(job):
        if found := re.fullmatch(r"\s+(- )?run: (.+)", line):
            if found.group(2) != "|":
                out.append([found.group(2)])
                continue
            depth = len(line) - len(line.lstrip())
            depth += 2 if found.group(1) else 0
            script = []
            for later in job[i + 1 :]:
                if not re.match(rf" {{{depth + 1},}}\S", later):
                    break
                script.append(later.strip())
            out.append(script)
    return out


def _started_by(name):
    """Returns the workflow names whose runs start the workflow `name`."""
    text = "\n".join(_lines(name))
    listed = re.findall(r"\bworkflows:\s*\[([^\]]*)\]", text)
    listed += re.findall(r"\bworkflows:\n((?:\s+- .*\n?)+)", text)
    names = re.split(r"[,\n]", ",".join(listed))
    return sorted({n.strip(" -\"'") for n in names} - {""})


def test_the_audit_runs_on_mondays_and_by_hand_only():
    """All of `on:`: no pull request, push or tag starts it."""
    assert _block(_lines("audit.yml"), "on:") == [
        "on:",
        "  schedule:",
        '    - cron: "23 5 * * 1"',
        "  workflow_dispatch:",
    ]


# what would let a finding pass, or skip a job or a step
_PASSES = (
    r"continue-on-error|\|\|\s*true|\|\|\s*:"
    r"|^\s*(?:-\s+)?[\"']?if[\"']?\s*:"
)


@pytest.mark.parametrize(
    "line",
    [
        "    if: false",
        "      - if: false",
        "      -  if: false",
        "      -\tif: false",
        '      - "if": false',
        "      - if : false",
        "        if: ${{ false }}",
        "        continue-on-error: true",
        "        run: uv audit --locked || true",
        "        run: uv audit --locked ||:",
    ],
)
def test_the_pattern_finds_each_way_to_pass(line):
    """`- if: false` first in a step was not found (review of #455)."""
    assert re.search(_PASSES, f"jobs:\n{line}\n", re.M)


def test_both_jobs_run_their_audit_and_can_fail():
    lines = _lines("audit.yml")
    assert lines[0] == "name: audit"
    crates = _runs(_block(lines, "  crates:"))
    assert len(crates) == 1
    assert crates[0][0] == "set -euo pipefail"
    assert sum(line.endswith("| sha256sum -c -") for line in crates[0]) == 1
    audit = '"$RUNNER_TEMP/$name/cargo-audit" audit'
    assert crates[0][-1] == f"{audit} --file rust/Cargo.lock --deny yanked"
    python = _runs(_block(lines, "  python:"))
    # the only flags besides these are the listed ignores, each one
    # advisory (#473; tests/test_audit_ignores.py)
    assert python == [
        [
            "set -euo pipefail",
            "ignores=$(uv run --no-project python -I .github/audit_ignores.py)",
            'read -ra flags <<< "$ignores"',
            "uv audit --locked --preview-features audit-command "
            '"${flags[@]}"',
        ]
    ]
    # nothing that would let a finding pass, or leave a job out
    text = "\n".join(lines)
    assert not re.search(_PASSES, text, re.M)
    assert not re.search(r"--ignore|--no-dev|--no-group|--only-", text)
    jobs = "\n".join(_block(lines, "jobs:"))
    assert re.findall(r"^  (\w+):$", jobs, re.M) == ["crates", "python"]


def test_a_red_scheduled_audit_opens_an_issue():
    lines = _lines("nightly-report.yml")
    assert "audit" in _started_by("nightly-report.yml")
    # a scheduled run of any of them, and nightly's by hand
    condition = " ".join(x.strip() for x in _block(lines, "    if: >-")[1:])
    assert condition == (
        "${{ github.event.workflow_run.event == 'schedule'"
        " || (github.event.workflow_run.event == 'workflow_dispatch'"
        " && github.event.workflow_run.name == 'nightly') }}"
    )
    # the reports of the last 7 days that failed are made up for
    assert '"audit.yml/runs?event=schedule&"' in "\n".join(lines)


def test_no_other_workflow_waits_for_the_audit():
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        if path.name in ("audit.yml", "nightly-report.yml"):
            continue
        assert "audit" not in _started_by(path.name), path.name
        assert "audit.yml" not in "\n".join(_lines(path.name)), path.name


def test_the_readers_read_these_files():
    """They find what is there: the tests above do not pass on nothing."""
    assert _started_by("rerun-dropped.yml") == [
        "nightly",
        "tests",
        "wheels",
        "wheels (macOS)",
        "wheels (main)",
    ]
    block = ["a:", "  workflows:", "    - audit", '    - "x y"', "b:"]
    text = "\n".join(block)
    assert re.findall(r"\bworkflows:\n((?:\s+- .*\n?)+)", text)
    job = ["    steps:", "      - run: |", "          a", "          b"]
    assert _runs(job) == [["a", "b"]]
