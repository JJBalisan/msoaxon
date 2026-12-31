"""What the source package holds, against git's list of files (#320).

The sdist job of wheels.yml compares the built package itself, but it does not
run for every pull request: a new folder in scripts/ got through that way.
"""

import json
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


WORKFLOW = REPO / ".github" / "workflows" / "test.yml"
# The step of the workflow, whole: any other text of it, a comment or a key
# included, fails the test, since most edits can leave tests out without an
# error. A deliberate change of the step means changing this text too.
PACKAGE_STEP = """\
      - name: Test the unpacked source package
        if: matrix.os == 'ubuntu-24.04-arm'
        shell: bash
        run: |
          uv run pytest -q -m repository
          python=$(uv run python -c 'import sys; print(sys.executable)')
          folder=$(mktemp -d)
          uv build --sdist --out-dir "$folder"
          cd "$folder"
          tar -xzf msoaxon-*.tar.gz
          cd msoaxon-*/
          "$python" -m pytest -q tests
        env:
          MPLBACKEND: Agg
"""
STEP = PACKAGE_STEP.splitlines()[0].strip()


def _block(text: str, head: str) -> str:
    """The lines under the one that is `head`, as far as they are indented.

    Without the lines that are only a comment, or empty.
    """
    lines = [
        line
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert lines.count(head) == 1, head
    start = lines.index(head) + 1
    depth = len(head) - len(head.lstrip())
    end = start
    while end < len(lines) and lines[end].startswith(" " * (depth + 1)):
        end += 1
    return "\n".join(lines[start:end]) + "\n"


def _check_package_run(text: str) -> None:
    """Asserts that the workflow runs every test on a pull request.

    By its exact text: no YAML parser is among the tests' dependencies.
    """
    assert text.count(PACKAGE_STEP + "      - ") == 1
    job = _block(_block(text, "jobs:"), "  pytest:")
    assert STEP in job
    keys = re.findall(r"""^    ["']?([\w-]+)["']?\s*:""", job, re.M)
    assert "steps" in keys
    assert not {"if", "continue-on-error"} & set(keys)
    # the step's own condition is this row of the job's list
    assert (
        "        include: ${{ fromJSON(needs.changes.outputs.suite) }}\n" in job
    )
    rows = _block(_block(text, "jobs:"), "          SUITE: |")
    assert "ubuntu-24.04-arm" in [row["os"] for row in json.loads(rows)]
    # every pull request: no filter under the trigger
    assert _block(_block(text, "on:"), "  pull_request:") == "\n"
    # options that every pytest call gets: none may leave tests out
    assert re.findall("PYTEST_ADDOPTS.*", text) == [
        "PYTEST_ADDOPTS: --durations=25"
    ]


@pytest.mark.repository("the pull request workflow")
def test_pull_requests_run_the_suite_in_the_source_package():
    _check_package_run(WORKFLOW.read_text(encoding="utf-8"))


@pytest.mark.repository("the pull request workflow")
@pytest.mark.parametrize(
    ("call", "less"),
    [
        ("-m pytest -q tests\n", '-m pytest -q tests -m "not slow"\n'),
        ("-m pytest -q tests\n", "-m pytest -q tests \\\n  -k docs\n"),
        ("-m pytest -q tests\n", "-m pytest -q tests/test_docs.py\n"),
        ("-m pytest -q tests\n", "-m pytest -q tests || true\n"),
        ("pytest -q -m repository\n", "pytest -q -m repository -k docs\n"),
        ("--durations=25\n", "--durations=25 -m 'not slow'\n"),
        ("if: matrix.os == 'ubuntu-24.04-arm'\n", "if: false\n"),
        ("  pytest:\n", "  pytest:\n    if: false\n"),
        ("  pytest:\n", "  pytest:\n    'continue-on-error': true\n"),
        (f"{STEP}\n", f"{STEP}\n        continue-on-error: true\n"),
        (f"      {STEP}\n", f"      # {STEP}\n"),
        ("  pull_request:\n", "#  pull_request:\n"),
        ("  pull_request:\n", "  pull_request:\n    paths: [rust/**]\n"),
        ("          folder=", "          exit 0\n          folder="),
        ("          python=$(", "          python=true\n          : $("),
        ('          cd "$folder"\n', '          # cd "$folder"\n'),
        ('{"os": "ubuntu-24.04-arm",', '{"os": "ubuntu-24.04",'),
    ],
)
def test_a_call_that_leaves_tests_out_is_found(call, less):
    text = WORKFLOW.read_text(encoding="utf-8")
    assert text.count(call) == 1
    with pytest.raises(AssertionError):
        _check_package_run(text.replace(call, less))
