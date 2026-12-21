"""Verify the hosted parity image choice and its artifact guard."""

import json
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.repository(".github")
ROOT = pathlib.Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github/workflows/parity-fixtures.yml"
CHECK = ROOT / ".github/check_parity_image.py"


def test_hosted_parity_only():
    text = WORKFLOW.read_text()
    runner = text.split("    runs-on: ")[1].split("    timeout-minutes:")[0]
    assert " ".join(runner.split()) == (
        ">- ${{ vars.CI_RUNNER_PARITY == 'ubuntu-latest' && "
        "'ubuntu-latest' || 'ubuntu-24.04' }}"
    )
    guard = "python3 -I .github/check_parity_image.py"
    assert text.index("scripts/parity.py --out") < text.index(guard)
    assert text.index(guard) < text.index("uses: actions/upload-artifact")
    assert "if: vars.CI_RUNNER_PARITY == 'ubuntu-latest'" in text


@pytest.mark.parametrize("edit", ["metadata", "missing", "different"])
def test_reference_values(tmp_path, edit):
    reference = ROOT / "tests/parity_fixtures.json"
    fixtures = json.loads(reference.read_text())
    fixtures["provenance"] = {"source": "different host"}
    if edit == "missing":
        del fixtures["P3"]
    if edit == "different":
        fixtures["P1"] = {}
    (tmp_path / "parity_fixtures.json").write_text(json.dumps(fixtures))
    assert CHECK.is_file()
    result = subprocess.run(
        [sys.executable, "-I", str(CHECK)], cwd=tmp_path, check=False
    )
    assert result.returncode == (0 if edit == "metadata" else 1)
