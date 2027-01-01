"""Check that each hosted-only override maps to a literal Ubuntu label."""

import pathlib

import pytest

pytestmark = pytest.mark.repository(".github")
WORKFLOWS = pathlib.Path(__file__).resolve().parents[1] / ".github/workflows"


@pytest.mark.parametrize(
    "workflow,job,setting",
    [
        ("wheels-main", "changes", "CHANGES"),
        ("nightly", "neuroml", "NEUROML"),
        ("nightly", "dask", "NATIVE"),
        ("nightly", "native-pythons", "NATIVE"),
        ("nightly", "random-searches", "NATIVE"),
        ("nightly", "text-numbers-full", "NATIVE"),
        ("nightly", "published", "PUBLISHED"),
    ],
)
def test_hosted_image_allowlist(workflow, job, setting):
    text = (WORKFLOWS / f"{workflow}.yml").read_text(encoding="utf-8")
    body = text.split(f"\n  {job}:\n")[1].split("    steps:")[0]
    runner = body.split("    runs-on: ")[1].split("\n    timeout-")[0]
    runner = runner.split("\n    container:")[0]
    assert " ".join(runner.split()) == (
        ">- ${{ vars.CI_RUNNER_" + setting + " == 'ubuntu-latest' && "
        "'ubuntu-latest' || 'ubuntu-24.04' }}"
    )
