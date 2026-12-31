"""The pages that hold what PYTHON.md held until #324, in its old order.

text_numbers.py and check_published.py read their numbers from them, and
the tests read them too: `text()` joins them as one text. The order is
PYTHON.md's: a table or a quote is found whichever page it is on. The pages are
in the repository only, not in msoaxon's source package.
"""

import pathlib
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]

# docs/<name>.md, in the order the sections stood in PYTHON.md
PAGES = (
    "port",
    "rust",
    "models",
    "validation",
    "literature",
    "spike-criterion",
    "spike-and-resonance",
    "events",
    "geometry",
    "provenance",
    "input-checks",
    "releasing",
)


def paths(repo: pathlib.Path = REPO) -> list[pathlib.Path]:
    """The pages' files."""
    return [repo / "docs" / f"{name}.md" for name in PAGES]


def text(repo: pathlib.Path = REPO) -> str:
    """The pages as one text, each ending with a blank line.

    Raises:
        SystemExit: If a page is not there, as in the source package.
    """
    if missing := [p.name for p in paths(repo) if not p.is_file()]:
        sys.exit(
            f"this script needs a checkout of the repository: {repo / 'docs'} "
            f"has no {', '.join(missing)}. The source package leaves the "
            "pages out: git clone https://github.com/JJBalisan/msoaxon"
        )
    return "\n".join(p.read_text(encoding="utf-8") for p in paths(repo))
