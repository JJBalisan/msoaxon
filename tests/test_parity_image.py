"""Verify the hosted parity image choice and its artifact guard."""

import json
import pathlib
import re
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
    assert "needs: compare" in text
    # pinned by commit, its version in the comment (#341)
    assert re.search(r"actions/download-artifact@[0-9a-f]{40} # v8\.", text)
    assert "if: needs.compare.result == 'success'" in text


@pytest.mark.parametrize(
    "edit", ["metadata", "missing", "different", "old", "alias", "remade"]
)
def test_reference_values(tmp_path, edit):
    reference = ROOT / "tests/parity_fixtures.json"
    fixtures = json.loads(reference.read_text())
    other = tmp_path / "review"
    other.mkdir()
    data = fixtures["provenance"]["P1"]  # the one that the job makes
    data["commit"] = "a" * 40
    data["github_run"] = "123"
    data["runner_image"]["ImageOS"] = "ubuntu24"
    (other / reference.name).write_text(json.dumps(fixtures))
    if edit != "alias":
        data["runner_image"]["ImageOS"] = "ubuntu26"
    if edit == "old":
        data["commit"] = "b" * 40
    if edit == "remade":
        fixtures["provenance"]["P2"]["commit"] = "b" * 40
    if edit == "missing":
        del fixtures["P3"]
    if edit == "different":
        fixtures["P1"] = {}
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / reference.name).write_text(json.dumps(fixtures))
    assert CHECK.is_file()
    result = subprocess.run(
        [sys.executable, "-I", str(CHECK)], cwd=tmp_path, check=False
    )
    assert result.returncode == (0 if edit == "metadata" else 1)
