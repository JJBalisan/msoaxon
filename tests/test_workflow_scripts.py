"""Runs the Python that the CI workflows keep in a SCRIPT variable.

The wheels' scripts run only for a release, so a name removed from msoaxon
would otherwise show there first.
"""

import pathlib
import re
import subprocess
import sys
import textwrap

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
NAMES = ("test.yml", "wheel-build.yml", "wheels.yml")

pytestmark = pytest.mark.repository(".github/workflows")


def scripts(name: str) -> list[str]:
    """The SCRIPT blocks of one workflow that import msoaxon."""
    text = (ROOT / ".github" / "workflows" / name).read_text("utf-8")
    blocks = re.findall(
        r"^( *)SCRIPT: \|\n((?:\1 +.*\n|[ ]*\n)+)", text, flags=re.MULTILINE
    )
    return [
        textwrap.dedent(body)
        for _, body in blocks
        if "import msoaxon" in body or "from msoaxon" in body
    ]


@pytest.mark.parametrize("name", NAMES)
def test_the_workflows_smoke_script_runs(name, tmp_path):
    (script,) = scripts(name)
    path = tmp_path / "smoke.py"
    path.write_text(script, "utf-8")
    r = subprocess.run(
        [sys.executable, str(path)], capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stderr
    assert "threshold(delay 0.1) 49.4" in r.stdout


def test_no_other_workflow_has_such_a_script():
    found = {
        p.name
        for p in (ROOT / ".github" / "workflows").glob("*.yml")
        if scripts(p.name)
    }
    assert found == set(NAMES)
