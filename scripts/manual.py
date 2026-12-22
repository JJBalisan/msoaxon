"""The pages that hold what PYTHON.md held until #324, in its old order.

text_numbers.py and check_published.py read their numbers from them, and
the tests read them too: `text()` joins them as one text. The order is
PYTHON.md's: a table or a quote is found whichever page it is on.
"""

import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]

# docs/<name>.md, in the order the sections stood in PYTHON.md
PAGES = (
    "port",
    "rust",
    "models",
    "validation",
    "literature",
    "spike-and-resonance",
    "events",
    "geometry",
)


def paths(repo: pathlib.Path = REPO) -> list[pathlib.Path]:
    """The pages' files."""
    return [repo / "docs" / f"{name}.md" for name in PAGES]


def text(repo: pathlib.Path = REPO) -> str:
    """The pages as one text, each ending with a blank line."""
    return "\n".join(p.read_text(encoding="utf-8") for p in paths(repo))
