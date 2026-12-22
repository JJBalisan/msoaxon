"""The Python examples of PYTHON.md's old text run in order, with its numbers.

That text is in the pages of docs/ since #324 (scripts/manual.py); #342.
"""

import ast
import pathlib
import re
import runpy

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
MANUAL = runpy.run_path(str(REPO / "scripts" / "manual.py"))
QUOTED = re.compile(r"#\s*(\d+(?:\.(\d+))?)\s*(?:pA|MΩ)")


def run_block(block, scope, name):
    """Runs a block; returns what its quoted lines show and give."""
    lines, quoted = block.splitlines(), []
    for node in ast.parse(block).body:
        shown = QUOTED.search(lines[node.end_lineno - 1])
        if shown and isinstance(node, ast.Expr):
            code = compile(ast.Expression(node.value), name, "eval")
            quoted.append((shown, eval(code, scope)))  # noqa: S307 -- our page
        else:
            code = compile(ast.Module([node], []), name, "exec")
            exec(code, scope)  # noqa: S102 -- our own page
    return quoted


@pytest.mark.repository("docs/")
@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_the_examples_run_in_page_order_with_their_quoted_numbers():
    blocks = [
        (path.name, block)
        for path in MANUAL["paths"](REPO)
        for block in re.findall(
            r"^```python\n(.*?)^```$",
            path.read_text(encoding="utf-8"),
            re.M | re.S,
        )
    ]
    assert len(blocks) >= 3  # the new API, batch, Events
    scope = {"__name__": "__main__"}  # the batch example's `if __name__`
    quoted = []
    for name, block in blocks:
        quoted += run_block(block, scope, name)
    assert len(quoted) == 2  # 3851 pA and 4.7633 MΩ
    for shown, value in quoted:
        assert f"{value:.{len(shown[2] or '')}f}" == shown[1]
