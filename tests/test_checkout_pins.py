"""Guard against floating action tags across the CI workflows."""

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


@pytest.mark.repository(".github/workflows")
def test_every_outside_action_is_pinned_with_its_version():
    """A tag or a branch can be moved by its owner; a commit cannot (#341).

    The version stays in the comment after the commit, which is what
    Dependabot moves along with it.
    """
    uses = [
        (path.name, line.strip())
        for path in WORKFLOWS.glob("*.y*ml")
        for line in path.read_text(encoding="utf-8").splitlines()
        if re.match(r"\s*(- )?uses:", line)
        and not re.match(r"\s*(- )?uses:\s+\./", line)
    ]
    assert uses
    bad = [
        use
        for use in uses
        if not re.search(r"uses:\s+[\w./-]+@[0-9a-f]{40} # \S", use[1])
    ]
    assert not bad
