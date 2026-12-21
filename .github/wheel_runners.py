"""Validate wheel runner overrides before scheduling native builds."""

import json
import os
import re
from typing import Any

# Exact caller contracts: hosted image, maturin target, runner OS and CPU.
TARGETS = {
    "linux-x86_64": ("ubuntu-24.04", "x86_64", "Linux", "X64"),
    "linux-aarch64": ("ubuntu-24.04-arm", "aarch64", "Linux", "ARM64"),
    "windows-x86_64": ("windows-2025-vs2026", "x64", "Windows", "X64"),
    "macos-arm64": ("macos-26", "aarch64-apple-darwin", "macOS", "ARM64"),
    "macos-x86_64": ("macos-15-intel", "x86_64-apple-darwin", "macOS", "X64"),
}
GROUPS = {name.split("-")[0] for name in TARGETS}
RESERVED = GROUPS | {"self-hosted", "x64", "arm", "arm64", "x86"}
LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject ambiguous JSON objects, including duplicate nested keys."""
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError
    return result


def _parse(text: str) -> Any:
    """Bound the size before parsing either input on the hosted runner."""
    if len(text.encode("utf-8")) > 2048:
        raise ValueError
    return json.loads(text, object_pairs_hook=_unique)


def _overrides(text: str) -> dict[str, list[str]]:
    """Require an exact OS group, wheel name and custom runner label."""
    groups = _parse(text or "{}")
    if not isinstance(groups, dict) or groups.keys() - GROUPS:
        raise ValueError
    result = {}
    for group, labels in groups.items():
        if not isinstance(labels, dict):
            raise ValueError
        for name, label in labels.items():
            if (
                name not in TARGETS
                or not name.startswith(group + "-")
                or not isinstance(label, str)
                or not LABEL.fullmatch(label)
                or label.lower() in RESERVED
            ):
                raise ValueError
            _, _, system, cpu = TARGETS[name]
            result[name] = ["self-hosted", system, cpu, label]
    return result


def _platforms(text: str, overrides: str) -> list[dict[str, str]]:
    """Keep each caller's native hosted default unless explicitly routed."""
    runners = _overrides(overrides)
    rows = _parse(text)
    if not isinstance(rows, list) or not 1 <= len(rows) <= len(TARGETS):
        raise ValueError
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError
        name = row.get("name")
        if not isinstance(name, str) or name not in TARGETS or name in seen:
            raise ValueError
        seen.add(name)
        hosted, target, _, _ = TARGETS[name]
        if row != {"name": name, "os": hosted, "target": target}:
            raise ValueError
        # runs-on accepts a string or an array. Keep the matrix field scalar.
        row["runner"] = json.dumps(runners.get(name, hosted))
    return rows


def main() -> None:
    """Emit a single matrix output only after validating all rows."""
    event = os.environ["GITHUB_EVENT_NAME"]
    ref = os.environ["GITHUB_REF"]
    trusted = event in {"push", "schedule", "workflow_dispatch"} and (
        ref == "refs/heads/main" or ref.startswith("refs/tags/v")
    )
    config = os.environ.get("CI_RUNNER_WHEELS", "") if trusted else ""
    try:
        rows = _platforms(os.environ["PLATFORMS"], config)
    except (ValueError, RecursionError):
        raise SystemExit(
            "invalid wheel platforms or CI_RUNNER_WHEELS mapping"
        ) from None
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"platforms={json.dumps(rows)}\n")


if __name__ == "__main__":
    main()
