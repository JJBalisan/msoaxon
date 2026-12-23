"""The two workflows that look after red runs keep their limits (#440).

rerun-dropped.yml starts dropped jobs again, and nightly-report.yml opens
and closes the issue of a red night. Neither can be tried before it is on
main, so what must hold is read from their text, as
test_audit_workflow.py does.
"""

import re

import pytest
from test_audit_workflow import _block, _lines

pytestmark = pytest.mark.repository(".github/workflows")


def _text(name):
    return "\n".join(_lines(name))


def test_dropped_jobs_start_again_six_times_and_no_more():
    lines = _lines("rerun-dropped.yml")
    condition = " ".join(x.strip() for x in _block(lines, "    if: >-")[1:])
    # the attempt's number is the only count: attempt 7 is never restarted
    assert condition == (
        "${{ contains(fromJSON('[\"failure\", \"cancelled\"]'),"
        " github.event.workflow_run.conclusion)"
        " && github.event.workflow_run.run_attempt < 7 }}"
    )
    text = _text("rerun-dropped.yml")
    assert text.count("run_attempt") == 2  # the condition, and ATTEMPT
    # one restart a run of this workflow, of the failed jobs only
    assert len(re.findall(r"actions/runs/\$RUN/rerun", text)) == 1
    assert "actions/runs/$RUN/rerun-failed-jobs" in text
    # the report tells the reader the same number
    assert "six times at most" in _text("nightly-report.yml")


def test_a_job_that_was_not_dropped_leaves_the_run_alone():
    text = _text("rerun-dropped.yml")
    # every red job is either dropped, or the gate, or the end of it
    assert '*) leave "$name ($conclusion) was not dropped" ;;' in text
    assert "coverage:failure) gate=$steps ;;" in text
    assert '[ "$dropped" -gt 0 ] || leave "no dropped job"' in text
    assert '*) leave "coverage has a problem of its own ($gate)" ;;' in text


def test_the_gate_s_steps_have_the_names_the_restart_knows():
    """A dropped Mac job turns `coverage` red at its last step only.

    rerun-dropped.yml lets that red job through by the step's name, and
    the restart of the failed jobs then runs `coverage` again too. A step
    renamed in test.yml would end that without a sign.
    """
    known = re.search(
        r'case "\$gate:\$file" in\n\s*:\* \| "([^"]+):"\* \| "([^"]+):yes"\)',
        _text("rerun-dropped.yml"),
    )
    assert known.groups() == (
        "Every needed job succeeded",
        "No data file is missing",
    )
    lines = _lines("test.yml")
    job = _block(lines, "  coverage:")
    names = [x.strip() for x in job if x.strip().startswith("- name: ")]
    for name in known.groups():
        assert f"- name: {name}" in names
    # the last step, so that no other red step can come with it
    assert names[-1] == "- name: Every needed job succeeded"
    assert not any("always()" in x or "failure()" in x for x in job)


def test_the_report_may_write_issues_and_nothing_else():
    lines = _lines("nightly-report.yml")
    assert "permissions: {}" in lines
    assert _block(lines, "    permissions:") == [
        "    permissions:",
        "      actions: read",
        "      issues: write",
    ]
    assert sum("permissions:" in x for x in lines) == 2
    assert "secrets." not in _text("nightly-report.yml")
    assert _block(lines, "on:")[:2] == ["on:", "  workflow_run:"]
    assert len([x for x in _block(lines, "on:") if re.match(r"  \S", x)]) == 1


def test_a_green_run_closes_its_issue_only():
    text = _text("nightly-report.yml")
    assert text.count("gh issue close") == 1
    # of the run's own workflow and branch, by the key the red runs have
    key = r'"\(.name | @uri)/\(.head_branch | @uri)"'
    assert text.count(key) == 2  # RED and GREEN
    assert 'select(.status == "completed" and .conclusion == "success")' in text
    assert 'gh issue close "${issue[$key]}" --comment' in text
    # not when a list could not be read, nor when a later attempt is red
    assert 'if [ "$status" = 0 ] && [ -n "$green" ]; then' in text
    assert 'if [ -n "${issue[$key]:-}" ] && [ -z "$later" ]; then' in text
    assert text.index("done < red.tsv") < text.index("gh issue close")
