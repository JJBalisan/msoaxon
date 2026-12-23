"""What the extension module declares to Python (#445)."""

import pathlib
import re

import pytest

LIB = pathlib.Path(__file__).resolve().parents[1] / "rust/src/lib.rs"


@pytest.mark.repository("rust/")
def test_the_extension_says_that_it_needs_the_gil():
    """As pyo3 0.25 said for it; from 0.28 a bare `#[pymodule]` says no.

    Nothing here was tested on a free-threaded Python, so that Python must
    turn its GIL on when it loads the module.
    """
    text = LIB.read_text(encoding="utf-8")
    modules = re.findall(r"^#\[pymodule(.*)\]$", text, re.M)
    assert modules == ["(gil_used = true)"]
