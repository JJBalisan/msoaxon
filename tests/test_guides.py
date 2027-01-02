"""Every Python example of the guides runs on its own (#344).

A reader copies one example, so each block of docs/cells.md and
docs/inputs.md gets a scope of its own: it may not use a name of another
block. The pages are not in scripts/manual.py's PAGES, whose examples
test_python_md.py runs in one scope.
"""

import pathlib
import re

import pytest

DOCS = pathlib.Path(__file__).resolve().parents[1] / "docs"
PAGES = ("cells.md", "inputs.md", "general-cell.md", "channel-files.md")


def blocks(page: pathlib.Path) -> list[str]:
    """The page's Python blocks; none without docs/ (the source package)."""
    if not page.is_file():
        return []
    text = page.read_text(encoding="utf-8")
    return re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)


def run_alone(page: pathlib.Path, number: int) -> None:
    """Runs block `number` of the page, counted from 1, in a new scope."""
    code = compile(blocks(page)[number - 1], f"{page.name}:{number}", "exec")
    exec(code, {"__name__": "__main__"})  # noqa: S102 -- our own page


EXAMPLES = [
    pytest.param(name, number, id=f"{name}-{number}")
    for name in PAGES
    for number in range(1, len(blocks(DOCS / name)) + 1)
]


@pytest.mark.repository("docs/")
@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize(("name", "number"), EXAMPLES)
def test_an_example_runs_on_its_own(name, number):
    run_alone(DOCS / name, number)


@pytest.mark.repository("docs/")
@pytest.mark.parametrize("name", PAGES)
def test_every_code_fence_of_a_guide_is_an_example_that_runs(name):
    text = (DOCS / name).read_text(encoding="utf-8")
    fences = re.findall(r"^\s*```", text, re.M)
    assert len(fences) == 2 * len(blocks(DOCS / name)) > 0


@pytest.mark.parametrize(
    ("second", "error"),
    [
        ("print(cell)", NameError),  # a name of the block before
        ("from msoaxon import Multi\nMulti(nodes=3)", TypeError),
        ("from msoaxon import Two\nTwo(node=1)", ValueError),
        ("print(", SyntaxError),
    ],
)
def test_a_broken_example_fails(tmp_path, second, error):
    page = tmp_path / "page.md"
    page.write_text(
        "```python\nfrom msoaxon import Two\n\ncell = Two()\n```\n\n"
        f"```python\n{second}\n```\n",
        encoding="utf-8",
    )
    run_alone(page, 1)
    with pytest.raises(error):
        run_alone(page, 2)
