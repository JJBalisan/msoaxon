"""docs/coming-from-neuron.md: the msoaxon example prints what it shows.

NEURON is no dependency of msoaxon. Its half of the example is text here: it
is read, never run or imported.
"""

import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "docs" / "coming-from-neuron.md"


def blocks(language):
    text = PAGE.read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```$", text, re.M | re.S)


def example():
    """The msoaxon code, NEURON's code, and what the page shows for each."""
    ours, theirs = blocks("python")
    assert "neuron" not in ours
    assert "from neuron import h" in theirs
    shown, neuron_shown = blocks("text")
    return ours, theirs, shown, neuron_shown


@pytest.mark.repository("docs/")
def test_the_msoaxon_example_prints_what_the_page_shows(capsys):
    ours, _, shown, _ = example()
    exec(compile(ours, "example", "exec"), {})  # noqa: S102 -- our own page
    assert capsys.readouterr().out == shown


@pytest.mark.repository("docs/")
def test_the_neuron_half_is_the_same_cell_with_the_same_result():
    _, theirs, shown, neuron_shown = example()
    cell, voltages = shown.splitlines()[:2], shown.splitlines()[2:]
    # every number of the cell that msoaxon prints is in NEURON's code
    numbers = re.findall(r"\d+\.\d+", " ".join(cell))
    assert len(numbers) == 5
    assert [n for n in numbers if n not in theirs] == []
    assert len(voltages) == 2
    assert neuron_shown.splitlines() == voltages


@pytest.mark.repository("docs/")
def test_the_page_is_on_the_site_and_in_the_table_of_pages():
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert index.count("\nquickstart\ncoming-from-neuron\n") == 1
    assert index.count("| [Coming from NEURON](coming-from-neuron.md) |") == 1
