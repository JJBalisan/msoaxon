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
