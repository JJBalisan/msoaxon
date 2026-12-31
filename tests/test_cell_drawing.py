"""docs/images/cell.svg, the drawing of the cell on docs/models.md.

The drawing's numbers are read from the package (docs/cell_drawing.py). These
tests keep the stored picture, its alt text and the compartment numbers of
docs/glossary.md equal to what the package gives, so that none goes out of
date.
"""

import importlib.util
import pathlib
import re
import xml.etree.ElementTree as ET

import pytest

import msoaxon
from msoaxon import multi

ROOT = pathlib.Path(__file__).resolve().parents[1]
SVG = "{http://www.w3.org/2000/svg}"

pytestmark = pytest.mark.repository("docs/")


@pytest.fixture(scope="module")
def drawing():
    spec = importlib.util.spec_from_file_location(
        "cell_drawing", ROOT / "docs" / "cell_drawing.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def texts(svg):
    """Every line of text in the drawing."""
    return [t.text for t in ET.fromstring(svg).iter(f"{SVG}text")]  # noqa: S314


def test_the_stored_picture_is_what_the_script_draws(drawing):
    stored = (ROOT / "docs" / "images" / "cell.svg").read_text(encoding="utf-8")
    assert stored == drawing.svg()


def test_the_numbers_are_the_packages_and_those_the_pages_give(drawing):
    p = drawing.parts()
    # the package's, read here another way than the script reads them
    labels = multi.with_dendrites().labels
    where = {
        name: [i + 1 for i, label in enumerate(labels) if label == name]
        for name in set(labels)
    }
    assert [p.soma] == where["soma"]
    assert list(p.ais) == where["AIS"]
    assert [a for a, _ in p.pairs] == where["internode"]
    assert [b for _, b in p.pairs] == where["node"]
    assert list(p.lateral) == where["lateral dendrite"]
    assert list(p.medial) == where["medial dendrite"]
    assert len(multi.LUMPED.labels) == p.pairs[-1][1]
    # what docs/models.md and docs/glossary.md say in words
    assert (p.soma, p.ais, p.pairs[0], p.pairs[1]) == (
        1,
        (2, 3),
        (4, 5),
        (6, 7),
    )
    assert p.pairs[-1] == (44, 45)
    assert (p.lateral[0], p.medial[0], p.medial[-1]) == (46, 51, 55)
    assert (p.read, p.enter, p.two_node) == (3, 1, 3)


def test_the_picture_names_every_part_with_its_number(drawing):
    lines = texts(drawing.svg())
    for line in (
        "Multi: 45 compartments",
        "inputs enter here (default: 1)",
        "2  AIS (axon initial segment)",
        "3  AIS",
        "(default: node=3)",
        "4  internode",
        "5  node of Ranvier (“node 1”)",
        "7  node of Ranvier (“node 2”)",
        "8 to 43: 18 more pairs",
        "45  node of Ranvier (“node 21”)",
        "lateral dendrite",
        "medial dendrite",
        "with_dendrites()",
        "2 compartments",
    ):
        assert line in lines, line
    for number in range(46, 56):  # each dendrite compartment has its box
        assert str(number) in lines


def test_a_dendrite_takes_an_input_but_reads_no_spike(drawing):
    """As the picture has it: no "spikes are read here" on a dendrite."""
    p = drawing.parts()
    with pytest.raises(ValueError, match=r"1\.\.45"):
        msoaxon.Multi(node=p.lateral[0], morph=multi.with_dendrites())


def test_the_glossary_gives_the_same_numbers(drawing):
    p = drawing.parts()
    text = (ROOT / "docs" / "glossary.md").read_text(encoding="utf-8")
    text = " ".join(text.split())
    (first, _), (second, _), last = p.pairs[0], p.pairs[1], p.pairs[-1]
    for sentence in (
        f"In `Multi(node={p.read})`: the compartment where spikes are read, "
        f"1 to {last[1]}.",
        f"In `Event(node={p.enter})`: the compartment where an input enters",
        f"which is compartment {p.pairs[0][1]} of the default cell "
        f'("node 2" is compartment {p.pairs[1][1]})',
        f"compartments {p.ais[0]} and {p.ais[1]} of the default cell",
        f"compartments {first}, {second}, ... {last[0]} of the default cell",
        f"`x[:, {p.read - 1}]` is compartment {p.read}",
    ):
        assert sentence in text, sentence


def test_the_picture_stands_alone(drawing):
    """Its own background, a title and a description, and no outside file."""
    svg = drawing.svg()
    root = ET.fromstring(svg)  # noqa: S314
    assert root.find(f"{SVG}title").text
    assert root.find(f"{SVG}desc").text == drawing.describe(drawing.parts())
    panel = root.find(f"{SVG}rect")
    assert panel.get("fill") == drawing.PANEL  # readable on a dark page
    assert "href" not in svg and "<style" not in svg and "<image" not in svg
    width = int(root.get("viewBox").split()[2])
    assert width <= 400  # a phone shows it whole
    assert all(int(t.get("font-size")) >= 11 for t in root.iter(f"{SVG}text"))


def test_the_page_shows_it_with_its_description(drawing):
    page = (ROOT / "docs" / "models.md").read_text(encoding="utf-8")
    (alt,) = re.findall(r"^!\[([^\]]+)\]\(images/cell\.svg\)$", page, re.M)
    assert alt == drawing.describe(drawing.parts())
    assert "not to scale" in page.split("images/cell.svg)")[1][:200]


def test_the_glossary_is_on_the_site():
    index = (ROOT / "docs" / "index.md").read_text(encoding="utf-8")
    assert "(glossary.md)" in index
    assert "\nglossary\n" in index.split("```{toctree}")[1]
