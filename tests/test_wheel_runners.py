"""Exercise the wheel planner with the real workflow callers."""

import json
import os
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.repository(".github")
ROOT = pathlib.Path(__file__).resolve().parents[1] / ".github"
WORKFLOWS = ROOT / "workflows"
PLANNER = ROOT / "wheel_runners.py"
TARGETS = {
    "linux-x86_64": ("ubuntu-24.04", "Linux", "X64"),
    "linux-aarch64": ("ubuntu-24.04-arm", "Linux", "ARM64"),
    "windows-x86_64": ("windows-2025-vs2026", "Windows", "X64"),
    "macos-arm64": ("macos-26", "macOS", "ARM64"),
    "macos-x86_64": ("macos-15-intel", "macOS", "X64"),
}


def platforms(caller):
    text = (WORKFLOWS / caller).read_text(encoding="utf-8")
    return json.loads(text.split("platforms: |")[1].split("]")[0] + "]")


def plan(tmp_path, rows, config="", event="push", ref="refs/heads/main"):
    output = tmp_path / "output"
    result = subprocess.run(
        [sys.executable, "-I", str(PLANNER)],
        env={
            **os.environ,
            "GITHUB_EVENT_NAME": event,
            "GITHUB_REF": ref,
            "GITHUB_OUTPUT": str(output),
            "PLATFORMS": json.dumps(rows),
            "CI_RUNNER_WHEELS": config,
        },
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        assert not output.exists()
        assert "invalid wheel" in result.stderr
        return None
    (line,) = output.read_text(encoding="utf-8").splitlines()
    assert line.startswith("platforms=")
    return json.loads(line.removeprefix("platforms="))


def test_workflow_consumes_planner():
    workflow = (WORKFLOWS / "wheel-build.yml").read_text(encoding="utf-8")
    assert "runs-on: ubuntu-24.04" in workflow
    assert "vars.CI_RUNNER_WHEELS" in workflow
    assert "fromJSON(needs.plan.outputs.platforms)" in workflow
    assert "github.event_name == 'pull_request' && matrix.os" in workflow


@pytest.mark.parametrize(
    "caller", ["wheels.yml", "wheels-main.yml", "wheels-macos.yml"]
)
def test_missing_map_preserves_each_hosted_target(tmp_path, caller):
    rows = platforms(caller)
    result = plan(tmp_path, rows)
    for row, planned in zip(rows, result, strict=True):
        runner = json.loads(planned.pop("runner"))
        assert planned == row
        assert runner == row["os"] == TARGETS[row["name"]][0]


@pytest.mark.parametrize("name", TARGETS)
def test_only_the_named_target_moves(tmp_path, name):
    rows = platforms("wheels.yml") + platforms("wheels-macos.yml")
    config = json.dumps({name.split("-")[0]: {name: "wheel-pc"}})
    for row in plan(tmp_path, rows, config):
        runner = json.loads(row["runner"])
        if row["name"] == name:
            _, system, arch = TARGETS[name]
            assert runner == ["self-hosted", system, arch, "wheel-pc"]
        else:
            assert runner == row["os"]


@pytest.mark.parametrize(
    ("event", "ref"),
    [
        ("pull_request", "refs/pull/123/merge"),
        ("pull_request_target", "refs/heads/main"),
        ("workflow_dispatch", "refs/heads/topic"),
    ],
)
def test_untrusted_runs_ignore_even_malformed_overrides(tmp_path, event, ref):
    rows = platforms("wheels.yml")
    result = plan(tmp_path, rows, "invalid", event, ref)
    assert all(json.loads(row["runner"]) == row["os"] for row in result)


@pytest.mark.parametrize(
    "config",
    [
        "[]",
        "{",
        '{"linux":null}',
        '{"other":{}}',
        '{"linux":{},"linux":{}}',
        '{"linux":{"windows-x86_64":"wrong"}}',
        '{"linux":{"linux-x86_64":42}}',
        '{"linux":{"linux-x86_64":"X64"}}',
        '{"linux":{"linux-x86_64":"x\\ny"}}',
        json.dumps({"linux": {"linux-x86_64": "a" * 64}}),
        "{}" + " " * 2047,
    ],
)
def test_invalid_maps_fail_before_outputs(tmp_path, config):
    assert plan(tmp_path, platforms("wheels.yml"), config) is None


@pytest.mark.parametrize("field", ["name", "os", "target", "runner"])
def test_reject_unrecognised_caller_platforms(tmp_path, field):
    rows = platforms("wheels.yml")
    rows[0][field] = "unexpected"
    assert plan(tmp_path, rows) is None
