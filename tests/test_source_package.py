"""What the source package holds, against git's list of files (#320).

The sdist job of wheels.yml compares the built package itself, but it does not
run for every pull request: a new folder in scripts/ got through that way.
"""

import pathlib
import re
import subprocess
import tomllib

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]


def _matcher(pattern: str) -> re.Pattern[str]:
    """One of hatch's include patterns; all of ours start at the root."""
    assert pattern.startswith("/"), pattern
    parts = re.split(r"(\*\*/|\*)", pattern[1:])
    wild = {"**/": "(?:.*/)?", "*": "[^/]*"}
    return re.compile("".join(wild.get(p) or re.escape(p) for p in parts))


@pytest.mark.repository("git's list of files")
def test_the_source_package_has_every_file_of_its_folders():
    project = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    sdist = tomllib.loads(project)["tool"]["hatch"]["build"]["targets"]["sdist"]
    include = [_matcher(p) for p in sdist["include"]]
    left_out = {p.removeprefix("/") for p in sdist["exclude"]}
    files = subprocess.run(
        ["git", "ls-files", "msoaxon", "scripts", "tests"],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert files
    assert not [
        f
        for f in files
        if f not in left_out and not any(p.fullmatch(f) for p in include)
    ]


def test_a_test_file_that_reads_what_is_left_out_is_marked():
    """The sdist job runs the tests in the unpacked package, but not on every
    pull request. By file: one mark is enough here, the job sees the rest."""
    packed = {"msoaxon", "scripts", "tests"}
    packed |= {"README.md", "CHANGELOG.md", "pyproject.toml", "LICENSE"}
    path = re.compile(r'(?:REPO|ROOT|parents\[1\]) / "([^"]+)"')
    found = {}
    for file in sorted((REPO / "tests").rglob("test_*.py")):
        text = file.read_text(encoding="utf-8")
        outside = {p.split("/")[0] for p in path.findall(text)} - packed
        if outside:
            found[file.name] = "mark.repository(" in text
    assert found.get("test_docs.py"), "the pattern finds nothing"
    assert all(found.values()), found


@pytest.mark.repository("the pull request workflow")
def test_pull_requests_run_the_suite_in_the_source_package():
    workflow = REPO / ".github" / "workflows" / "test.yml"
    text = workflow.read_text(encoding="utf-8")
    assert "  pull_request:" in text
    assert '"os": "ubuntu-24.04-arm"' in text
    build = text.index("uv build --sdist")
    unpack = text.index("tar -xzf", build)
    enter = text.index("cd msoaxon-*/", unpack)
    assert 'python" -m pytest -q tests' in text[enter:]
    assert 'pytest -q -m repository' in text
