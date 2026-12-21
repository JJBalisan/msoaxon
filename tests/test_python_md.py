"""PYTHON.md's Python examples run in page order, with its numbers (#342)."""

import ast
import pathlib
import re
import warnings

import pytest

import msoaxon

PAGE = pathlib.Path(__file__).resolve().parents[1] / "PYTHON.md"
QUOTED = re.compile(r"#\s*(\d+(?:\.(\d+))?)\s*(?:pA|MΩ)")


def run_block(block, scope):
    """Runs a block; returns what its quoted lines show and give."""
    lines, quoted = block.splitlines(), []
    for node in ast.parse(block).body:
        shown = QUOTED.search(lines[node.end_lineno - 1])
        if shown and isinstance(node, ast.Expr):
            code = compile(ast.Expression(node.value), "PYTHON.md", "eval")
            quoted.append((shown, eval(code, scope)))  # noqa: S307 -- our page
        else:
            code = compile(ast.Module([node], []), "PYTHON.md", "exec")
            exec(code, scope)  # noqa: S102 -- our own page
    return quoted


@pytest.mark.repository("PYTHON.md")
@pytest.mark.filterwarnings("error::DeprecationWarning")
def test_the_examples_run_in_page_order_with_their_quoted_numbers(native):
    text = PAGE.read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)
    assert len(blocks) >= 4  # the new API, batch, silencing, Events
    scope = {"__name__": "__main__"}  # the batch example's `if __name__`
    quoted = []
    with warnings.catch_warnings():  # one example silences DriftWarning
        warnings.simplefilter("ignore", msoaxon.DriftWarning)
        for block in blocks:
            quoted += run_block(block, scope)
    assert len(quoted) == 2  # 3851 pA and 4.7633 MΩ
    for shown, value in quoted:
        assert f"{value:.{len(shown[2] or '')}f}" == shown[1]
