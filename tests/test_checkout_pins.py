"""Guard against floating checkout tags across the CI workflows."""

import pathlib
import re

import pytest

WORKFLOWS = pathlib.Path(__file__).resolve().parents[1] / ".github/workflows"


@pytest.mark.repository(".github/workflows")
def test_checkout_uses_one_pinned_revision():
    refs = {
        ref
        for path in WORKFLOWS.glob("*.y*ml")
        for ref in re.findall(
            r"uses:\s+actions/checkout@(\S+)", path.read_text(encoding="utf-8")
        )
    }
    assert len(refs) == 1
    assert re.fullmatch(r"[0-9a-f]{40}", refs.pop())
