"""The two workflows that look after red runs keep their limits (#440).

rerun-dropped.yml starts dropped jobs again, and nightly-report.yml opens
and closes the issue of a red night. Neither can be tried before it is on
main, so what must hold is read from their text, as
test_audit_workflow.py does. Where bash and jq are there (CI's Linux), the
two decisions are also run: the script of the workflow itself, with a
stand-in for `gh` that answers from files and notes every call.
"""

import json
import os
import re
import shutil
import subprocess
import sys

import pytest
from test_audit_workflow import WORKFLOWS, _block, _lines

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
    # the condition, ATTEMPT, and the look at the run before the restart
    assert text.count("run_attempt") == 3
    check = '[ "$now" = "$ATTEMPT completed" ] || leave'
    assert text.index(check) < text.index("rerun-failed-jobs")
    between = text[text.index(check) : text.index("rerun-failed-jobs")]
    assert between.count("\n") == 1  # nothing between the two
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
    # not when a list could not be read, and only when the newest run, asked
    # for after everything else, is complete and green
    assert 'if [ "$status" = 0 ] && [ -n "$green" ]; then' in text
    assert 'elif [ "$state" = completed/success ]; then' in text
    assert text.index("done < red.tsv") < text.index('--jq "$NEWEST"')
    assert text.index('--jq "$NEWEST"') < text.index("gh issue close")


# Git Bash on Windows is not found by its name (that is WSL's launcher), so
# there the tests run only when MSOAXON_BASH names it
BASH = os.environ.get("MSOAXON_BASH") or (
    shutil.which("bash") if sys.platform == "linux" else None
)
runs_scripts = pytest.mark.skipif(
    not (BASH and shutil.which("jq")), reason="needs bash and jq"
)
# `gh`, from files: runs.json for a workflow's runs, run.json for one run,
# jobs.json, ref.json, and messages-ID.json for a job's messages. Every call
# goes to calls.txt. jq on Windows ends its lines with \r\n. A POST is
# refused if refused.json is there; after one, run-after.json and
# ref-after.json answer for run.json and ref.json where they are there.
STAND_IN = r"""
jq() { command jq "$@" | tr -d '\r'; }
gh() {
  printf '%s\n' "gh $*" >> calls.txt
  [ "$1" = issue ] && return 0
  local path= filter=. method=GET file=
  shift
  while [ $# -gt 0 ]; do
    case "$1" in
      --jq) filter=$2; shift ;;
      --method) method=$2; shift ;;
      -f) shift ;;
      --*) ;;
      *) path=$1 ;;
    esac
    shift
  done
  if [ "$method" = POST ]; then
    : > posted
    [ ! -f refused.json ]
    return
  fi
  case "$path" in
    */jobs\?*) file=jobs.json ;;
    */annotations) file=${path%/annotations}; file=messages-${file##*/}.json ;;
    */git/ref/*) file=ref.json ;;
    */actions/workflows/*/runs) file=runs.json ;;
    */actions/runs/*) file=run.json ;;
  esac
  if [ -f posted ] && [ -f "${file%.json}-after.json" ]; then
    file=${file%.json}-after.json
  fi
  [ -f "$file" ] || return 1
  jq -r "$filter" "$file"
}
"""


def _raw(name):
    text = (WORKFLOWS / name).read_text(encoding="utf-8")
    return text.replace("\r\n", "\n").split("\n")


def _script(name):
    """Returns the workflow's one `run: |` script, as bash gets it."""
    lines = _raw(name)
    start = lines.index("        run: |") + 1
    end = lines.index("        env:")
    return "\n".join(line[10:] for line in lines[start:end])


def _folded(name, key):
    """Returns the value of a `KEY: >-` under `env:`, as YAML folds it."""
    lines = _raw(name)
    start = lines.index(f"          {key}: >-") + 1
    out = []
    for line in lines[start:]:
        if not line.startswith("            "):
            break
        out.append(line.strip())
    return " ".join(out)


def _bash(tmp_path, script, files, code=0, **env):
    """Runs script after the stand-in; returns (its output, gh's calls)."""
    for old in tmp_path.glob("*.json"):
        old.unlink()
    (tmp_path / "posted").unlink(missing_ok=True)
    for name, content in files.items():
        (tmp_path / name).write_text(json.dumps(content), encoding="utf-8")
    (tmp_path / "calls.txt").write_text("")
    (tmp_path / "script.sh").write_text(
        STAND_IN + script, encoding="utf-8", newline="\n"
    )
    done = subprocess.run(  # noqa: S603
        [BASH, "script.sh"],
        cwd=tmp_path,
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == code, done.stderr
    return done.stdout, (tmp_path / "calls.txt").read_text().splitlines()


def _run(number, conclusion, event="schedule", name="nightly", attempt=1):
    return {
        "id": number,
        "run_attempt": attempt,
        "status": "completed" if conclusion else "in_progress",
        "conclusion": conclusion,
        "event": event,
        "name": name,
        "head_branch": "main",
        "workflow_id": 7,
        "html_url": f"https://github.com/o/r/actions/runs/{number}",
    }


def _close(tmp_path, event, runs, status=0, key="nightly/main"):
    """Runs the report's last part; returns (its status, gh's calls)."""
    script = _script("nightly-report.yml")
    part = script[script.index("green=$(jq") : script.index('exit "$status"')]
    start = (
        f"set -euo pipefail\nstatus={status}\ndeclare -A issue\n"
        f'issue["{key}"]=77\n'
    )
    files = {"event.json": {"workflow_run": event}}
    if runs is not None:
        files["runs.json"] = {"workflow_runs": runs}
    out, calls = _bash(
        tmp_path,
        start + part + '\necho "status $status"\n',
        files,
        GH_REPO="o/r",
        GITHUB_EVENT_PATH="event.json",
        GREEN=_folded("nightly-report.yml", "GREEN"),
        NEWEST=_folded("nightly-report.yml", "NEWEST"),
    )
    return out.strip(), calls


@runs_scripts
def test_the_newest_green_run_closes_the_issue(tmp_path):
    out, calls = _close(
        tmp_path,
        _run(100, "success"),
        [_run(100, "success"), _run(90, "failure")],
    )
    assert out == "status 0"
    assert calls[0] == (
        "gh api --method GET repos/o/r/actions/workflows/7/runs"
        " -f branch=main -f per_page=100 --jq "
        + _folded("nightly-report.yml", "NEWEST")
    )
    assert calls[1].startswith(
        "gh issue close 77 --comment Run 100, attempt 1, the newest, is green:"
        " <https://github.com/o/r/actions/runs/100/attempts/1>."
    )
    assert len(calls) == 2


@runs_scripts
@pytest.mark.parametrize(
    "event, runs",
    [
        # 484: two red nights, 12 and 10 days ago; the older one is started
        # again today and is green. The newer is still red, and is in no
        # list of the last seven days
        (
            _run(90, "success", attempt=2),
            [_run(95, "failure"), _run(90, "success", attempt=2)],
        ),
        # 484: a night that failed after this report's lists were read
        (_run(100, "success"), [_run(101, "failure"), _run(100, "success")]),
        (_run(100, "success"), [_run(101, "cancelled"), _run(100, "success")]),
        # a later night that is still going: its own report decides
        (_run(100, "success"), [_run(101, None), _run(100, "success")]),
        # this run itself was started again and is red, or going, by now
        (_run(100, "success"), [_run(100, "failure", attempt=2)]),
        (_run(100, "success"), [_run(100, None, attempt=2)]),
        # nightly by hand counts as a night
        (
            _run(100, "success"),
            [_run(101, "failure", "workflow_dispatch"), _run(100, "success")],
        ),
        # nothing that counts is in the list
        (_run(100, "success"), [_run(102, "success", "push")]),
        (_run(100, "success"), []),
    ],
)
def test_a_newer_run_that_is_not_green_keeps_the_issue_open(
    tmp_path, event, runs
):
    out, calls = _close(tmp_path, event, runs)
    assert out == "status 0"
    assert len(calls) == 1 and calls[0].startswith("gh api --method GET")


@runs_scripts
def test_what_no_report_counts_does_not_keep_it_open(tmp_path):
    # a wheels run by hand, a skipped nightly by hand (a tag), a push
    runs = [
        _run(103, "failure", "workflow_dispatch", "wheels"),
        _run(102, "skipped", "workflow_dispatch"),
        _run(101, "failure", "push"),
        _run(100, "success"),
    ]
    out, calls = _close(tmp_path, _run(100, "success"), runs)
    assert out == "status 0"
    assert calls[1].startswith(
        "gh issue close 77 --comment Run 100, attempt 1,"
    )


@runs_scripts
def test_nothing_is_closed_without_a_green_run_a_clean_report_and_an_issue(
    tmp_path,
):
    runs = [_run(100, "success")]
    # a red run's report asks nothing
    assert _close(tmp_path, _run(100, "failure"), runs) == ("status 0", [])
    # a list above could not be read
    assert _close(tmp_path, _run(100, "success"), runs, status=1) == (
        "status 1",
        [],
    )
    # the open issue is another branch's
    assert _close(tmp_path, _run(100, "success"), runs, key="nightly/dev") == (
        "status 0",
        [],
    )
    # the newest run could not be asked for: red, and not closed
    (tmp_path / "runs.json").unlink()
    out, calls = _close(tmp_path, _run(100, "success"), None)
    assert out == "status 1" and len(calls) == 1


MAC = {
    "id": 11,
    "conclusion": "cancelled",
    "name": "tests / pytest (macos-26, 3.12)",
    "steps": [],
}
GATE = {
    "id": 12,
    "conclusion": "failure",
    "name": "tests / coverage",
    "steps": [
        {"name": "No data file is missing", "conclusion": "success"},
        {"name": "Every needed job succeeded", "conclusion": "failure"},
    ],
}
REAL = {
    "id": 13,
    "conclusion": "failure",
    "name": "tests / pytest (ubuntu-24.04, 3.13)",
    "steps": [{"name": "Run pytest", "conclusion": "failure"}],
}
DROPPED = [{"message": "The job was not acquired by Runner of type hosted"}]


def _restart(
    tmp_path, jobs, now, attempt="1", code=0, event="pull_request", **more
):
    """Runs rerun-dropped.yml's script; returns (its summary, the POSTs).

    `more`: further files of the stand-in, as name=content (refused,
    run_after, ref_after).
    """
    out, calls = _bash(
        tmp_path,
        _script("rerun-dropped.yml"),
        {
            "jobs.json": {"jobs": jobs},
            "messages-11.json": DROPPED,
            "ref.json": {"object": {"sha": "abc"}},
            "run.json": {"run_attempt": now[0], "status": now[1]},
            **{f"{k.replace('_', '-')}.json": v for k, v in more.items()},
        },
        code=code,
        GITHUB_REPOSITORY="o/r",
        GITHUB_STEP_SUMMARY="summary.txt",
        WORKFLOW="tests",
        RUN="5",
        ATTEMPT=attempt,
        EVENT=event,
        SHA="abc",
        BRANCH="a-branch",
        HEAD_REPO="o/r",
        RED=_folded("rerun-dropped.yml", "RED"),
    )
    return out.strip(), [c for c in calls if "--method POST" in c]


@runs_scripts
def test_a_dropped_mac_job_restarts_the_gate_with_it(tmp_path):
    out, posts = _restart(tmp_path, [MAC, GATE], (1, "completed"))
    assert out == "Run 5: 1 dropped job(s) started again, as attempt 2"
    assert posts == [
        "gh api --method POST repos/o/r/actions/runs/5/rerun-failed-jobs"
        " --silent"
    ]
    # a job that really failed, with or without a dropped one
    for jobs in ([MAC, GATE, REAL], [REAL]):
        out, posts = _restart(tmp_path, jobs, (1, "completed"))
        assert "(failure) was not dropped" in out and posts == []


@runs_scripts
@pytest.mark.parametrize(
    "now",
    [
        # 484: started again by hand meanwhile, and that attempt is done
        # (with a real failure, which this report never looked at) ...
        (2, "completed"),
        # ... or still going
        (2, "in_progress"),
        (1, "in_progress"),
        # an old event that comes again when the run is at its last attempt
        (7, "completed"),
    ],
)
def test_a_run_that_has_moved_on_is_not_restarted(tmp_path, now):
    out, posts = _restart(tmp_path, [MAC, GATE], now)
    assert out == (
        f"Run 5, attempt 1, left alone: the run has moved on "
        f"(attempt and status now: {now[0]} {now[1]})"
    )
    assert posts == []


# --- the moment between the last reading and the restart (#341) ---------------

STARTED = "Run 5: 1 dropped job(s) started again, as attempt 2"
POST = (
    "gh api --method POST repos/o/r/actions/runs/5/rerun-failed-jobs --silent"
)


@runs_scripts
@pytest.mark.parametrize("after", [(2, "in_progress"), (2, "completed")])
def test_a_restart_that_github_refuses_because_the_run_moved_is_no_failure(
    tmp_path, after
):
    """Someone started the run in the moment after it was read."""
    out, posts = _restart(
        tmp_path,
        [MAC, GATE],
        (1, "completed"),
        refused={},
        run_after={"run_attempt": after[0], "status": after[1]},
    )
    assert out == (
        "Run 5, attempt 1, left alone: the run moved on while it was "
        f"restarted (attempt and status now: {after[0]} {after[1]})"
    )
    assert posts == [POST]  # asked once, and not again


@runs_scripts
def test_any_other_refusal_of_the_restart_stays_red(tmp_path):
    """The run is as it was: a permission, or GitHub itself."""
    out, posts = _restart(
        tmp_path, [MAC, GATE], (1, "completed"), code=1, refused={}
    )
    assert out == "Run 5, attempt 1: GitHub refused the restart"
    assert posts == [POST]


@runs_scripts
@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_a_push_during_the_restart_is_said(tmp_path, event):
    out, posts = _restart(
        tmp_path,
        [MAC, GATE],
        (1, "completed"),
        event=event,
        ref_after={"object": {"sha": "newer"}},
    )
    lines = out.splitlines()
    assert lines[0] == STARTED and posts == [POST]
    assert lines[1].startswith(
        "::warning title=A push came during the restart::"
    )
    assert lines[2].startswith("Run 5: its branch got a newer commit")
    assert len(lines) == 3
    # the branch's name is the run's text: in no workflow command
    assert "a-branch" not in lines[1]
    summary = (tmp_path / "summary.txt").read_text().splitlines()
    assert summary == [lines[0], lines[2]]


@runs_scripts
@pytest.mark.parametrize("event", ["pull_request", "push"])
def test_a_branch_that_cannot_be_read_after_the_restart_is_said(
    tmp_path, event
):
    # a ref that has no commit to give: the stand-in's `gh` fails on it
    out, posts = _restart(
        tmp_path, [MAC, GATE], (1, "completed"), event=event, ref_after="gone"
    )
    lines = [x for x in out.splitlines() if not x.startswith("jq: ")]
    assert lines[0] == STARTED and posts == [POST]
    assert lines[1].startswith(
        "::warning title=The newest commit could not be read::"
    )
    assert lines[2].startswith("Run 5: its branch could not be read after")
    assert len(lines) == 3
    assert "a-branch" not in lines[1]
    assert "newer commit during the restart" not in out
    summary = (tmp_path / "summary.txt").read_text().splitlines()
    assert summary == [lines[0], lines[2]]


def test_a_failed_reading_after_the_restart_is_not_taken_for_no_push():
    text = _text("rerun-dropped.yml")
    assert "|| after=$SHA" not in text
    assert (
        'if ! after=$(gh api "repos/$HEAD_REPO/git/ref/heads/$BRANCH"' in text
    )
    assert text.index("if ! after=$(") < text.index(
        'elif [ "$after" != "$SHA" ]'
    )


@runs_scripts
def test_a_restart_with_no_push_says_no_more(tmp_path):
    out, posts = _restart(tmp_path, [MAC, GATE], (1, "completed"))
    assert out == STARTED and posts == [POST]
    # a nightly run has no newer commit to look for, and none is asked for
    out, posts = _restart(
        tmp_path,
        [MAC, GATE],
        (1, "completed"),
        event="schedule",
        ref_after={"object": {"sha": "newer"}},
    )
    assert out == STARTED and posts == [POST]
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert sum("/git/ref/heads/" in c for c in calls) == 1


def test_the_restart_is_asked_for_once_and_looked_at_after():
    text = _text("rerun-dropped.yml")
    restart = text.index("rerun-failed-jobs")
    # the run is read through one function, before and after the request
    assert text.count("now=$(state)") == 2
    assert text.index("now=$(state)") < restart < text.rindex("now=$(state)")
    # and the branch after it, without a write: nothing is cancelled here
    assert text.count("git/ref/heads/$BRANCH") == 2
    assert restart < text.rindex("git/ref/heads/$BRANCH")
    assert text.count("--method") == 1
    assert "/cancel" not in text
