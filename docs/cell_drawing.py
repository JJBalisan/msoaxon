"""Writes docs/images/cell.svg, the drawing of the two models (models.md).

A schematic, not to scale. Every compartment number in it is read from the
package (`multi.LUMPED`, `multi.with_dendrites()`, the defaults of `Multi`,
`Two` and `Event`), so the drawing follows the code. The file is plain SVG
with whole coordinates and no fonts of its own: the same code gives the same
bytes everywhere, and tests/test_cell_drawing.py compares them.

    uv run python docs/cell_drawing.py          # writes the file
    uv run python docs/cell_drawing.py --check  # fails if the file is stale

The drawing has its own light panel: a picture in a page cannot follow the
page's light or dark theme. The parts differ in shape and each has its label,
so nothing is told by colour alone.
"""

import argparse
import dataclasses
import html
import pathlib
import sys

import msoaxon
from msoaxon import multi

OUT = pathlib.Path(__file__).parent / "images" / "cell.svg"

WIDTH, HEIGHT = 400, 356  # the viewBox: narrow, so a phone shows it whole
INK, PANEL, EDGE = "#1a1a1a", "#ffffff", "#b4b4b4"
# Okabe and Ito's colours, which stay apart for colour-blind readers
SOMA, AIS, NODE, MYELIN = "#d9d9d9", "#e69f00", "#0072b2", "#f3ecd3"

X_AXON = 146  # the axon runs down this line
X_TEXT = 170  # its labels start here
SHOWN_PAIRS = 2  # internode-node pairs drawn before the dots
FONT = "font-family='Helvetica, Arial, sans-serif'"


@dataclasses.dataclass(frozen=True)
class Parts:
    """The compartment numbers of the drawing, 1-indexed.

    Attributes:
        soma: The soma's number.
        ais: The numbers of the axon initial segment.
        pairs: Each (internode, node of Ranvier), along the axon.
        lateral: The lateral dendrite, from the soma outwards.
        medial: The medial dendrite, from the soma outwards.
        read: Where a Multi reads its spikes by default.
        enter: Where an input enters by default.
        two_node: The compartment a default Two's axon stands for.
    """

    soma: int
    ais: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...]
    lateral: tuple[int, ...]
    medial: tuple[int, ...]
    read: int
    enter: int
    two_node: int


def parts() -> Parts:
    """Reads the compartment numbers from the package.

    Returns:
        The numbers.

    Raises:
        ValueError: If the default cell is no longer a soma, an initial
            segment and internode-node pairs, with the dendrites on the
            soma: the drawing would then be wrong.
    """
    labels = multi.LUMPED.labels
    ais = tuple(i + 1 for i, name in enumerate(labels) if name == "AIS")
    rest = labels[1 + len(ais) :]
    first = 2 + len(ais)
    pairs = tuple((k, k + 1) for k in range(first, len(labels), 2))
    expected = (
        ("soma",)
        + ("AIS",) * len(ais)
        + ("internode", "node") * (len(rest) // 2)
    )
    if labels != expected or len(pairs) <= SHOWN_PAIRS + 1:
        raise ValueError(f"not the chain this drawing shows: {labels}")
    tree = multi.with_dendrites()
    lateral = tuple(int(k) for k in tree.lateral)
    medial = tuple(int(k) for k in tree.medial)
    onto = {
        int(c) + 1: int(p) + 1
        for p, c in zip(tree.parent, tree.child, strict=True)
    }
    for dendrite in (lateral, medial):
        chain = (1, *dendrite[:-1])
        if tuple(onto[k] for k in dendrite) != chain:
            raise ValueError(f"not a dendrite on the soma: {dendrite}")
    if tree.labels[: len(labels)] != labels:
        raise ValueError("with_dendrites() changed the axon's numbers")
    return Parts(
        soma=1,
        ais=ais,
        pairs=pairs,
        lateral=lateral,
        medial=medial,
        read=msoaxon.Multi().node,
        enter=msoaxon.Event(0.0).node,
        two_node=msoaxon.Two().node,
    )


def _text(
    x: int,
    y: int,
    text: str,
    size: int = 12,
    anchor: str = "start",
    **more: str,
) -> str:
    """One line of text; `more` are further attributes."""
    extra = "".join(f" {k.replace('_', '-')}='{v}'" for k, v in more.items())
    return (
        f"<text x='{x}' y='{y}' font-size='{size}' text-anchor='{anchor}'"
        f"{extra}>{html.escape(text)}</text>"
    )


def _box(x: int, y: int, w: int, h: int, fill: str, **more: str | int) -> str:
    """A rectangle with the ink's outline; `more` are further attributes."""
    extra = "".join(f" {k.replace('_', '-')}='{v}'" for k, v in more.items())
    return (
        f"<rect x='{x}' y='{y}' width='{w}' height='{h}' fill='{fill}'"
        f" stroke='{INK}'{extra}/>"
    )


def _arrow(x1: int, y1: int, x2: int, y2: int) -> str:
    """A line from the first point with an arrow head at the second."""
    return (
        f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='{INK}'"
        " stroke-width='2' marker-end='url(#head)'/>"
    )


def _span(numbers: tuple[int, ...]) -> str:
    """'46 to 50' for a run of numbers."""
    return f"{numbers[0]} to {numbers[-1]}"


def _dendrite(numbers: tuple[int, ...], x: int, step: int) -> list[str]:
    """A dendrite's boxes, from `x` in steps of `step` (22 wide each)."""
    out = []
    for i, number in enumerate(numbers):
        left = x + i * step
        out.append(_box(left, 61, 22, 18, PANEL, stroke_dasharray="4 2"))
        out.append(_text(left + 11, 74, str(number), 11, "middle"))
    return out


def _multi(p: Parts) -> list[str]:
    """The 45-compartment model, with its dendrites."""
    out = [
        _text(12, 18, f"Multi: {p.pairs[-1][1]} compartments", 12, **BOLD),
        _arrow(X_AXON, 27, X_AXON, 45),
        _text(X_AXON + 10, 40, f"inputs enter here (default: {p.enter})"),
        _text(67, 54, "lateral dendrite", 11, "middle"),
        _text(225, 54, "medial dendrite", 11, "middle"),
        *_dendrite(p.lateral, X_AXON - 46, -22),
        *_dendrite(p.medial, X_AXON + 24, 22),
        _text(12, 94, "dashed: only with", 11),
        _text(12, 107, "with_dendrites()", 11),
        f"<circle cx='{X_AXON}' cy='70' r='22' fill='{SOMA}' stroke='{INK}'/>",
        _text(X_AXON, 67, "soma", 11, "middle"),
        _text(X_AXON, 81, str(p.soma), 12, "middle", **BOLD),
    ]
    y = 96
    for number in p.ais:
        out.append(_box(X_AXON - 11, y, 22, 22, AIS))
        note = "AIS (axon initial segment)" if number == p.ais[0] else "AIS"
        out.append(_text(X_TEXT, y + 15, f"{number}  {note}"))
        if number == p.read:
            out.append(_arrow(X_TEXT + 66, y + 11, X_TEXT + 48, y + 11))
            out.append(_text(X_TEXT + 72, y + 9, "spikes are read here", 11))
            out.append(
                _text(X_TEXT + 72, y + 22, f"(default: node={number})", 11)
            )
        y += 24
    y += 2
    shown = [*p.pairs[:SHOWN_PAIRS], None, p.pairs[-1]]
    for k, pair in enumerate(shown):
        if pair is None:
            hidden = p.pairs[SHOWN_PAIRS:-1]
            for dot in (6, 14, 22):
                out.append(
                    f"<circle cx='{X_AXON}' cy='{y + dot}' r='2' fill='{INK}'/>"
                )
            more = (
                f"{hidden[0][0]} to {hidden[-1][1]}: {len(hidden)} more pairs"
            )
            out.append(_text(X_TEXT, y + 18, more))
            y += 30
            continue
        internode, node = pair
        out.append(_box(X_AXON - 13, y, 26, 40, MYELIN, rx=9))
        out.append(_text(X_TEXT, y + 24, f"{internode}  internode"))
        y += 42
        out.append(_box(X_AXON - 5, y, 10, 10, NODE))
        name = len(p.pairs) if pair is p.pairs[-1] else k + 1
        label = f"{node}  node of Ranvier (“node {name}”)"
        out.append(_text(X_TEXT, y + 9, label))
        y += 14
    return out


def _two(p: Parts) -> list[str]:
    """The two-compartment model, to the left of the axon."""
    return [
        _text(12, 166, "Two:", 12, **BOLD),
        _text(12, 180, "2 compartments", 12, **BOLD),
        f"<circle cx='34' cy='212' r='20' fill='{SOMA}' stroke='{INK}'/>",
        _text(34, 216, "1", 12, "middle", **BOLD),
        _text(62, 216, "soma"),
        f"<line x1='34' y1='232' x2='34' y2='240' stroke='{INK}'/>",
        _box(23, 240, 22, 22, AIS),
        _text(34, 255, "2", 12, "middle", **BOLD),
        _text(62, 255, "axon"),
        _text(12, 284, "Its axon stands", 11),
        _text(12, 298, "for one axon", 11),
        _text(12, 312, "compartment of", 11),
        _text(12, 326, f"the Multi ({p.two_node} by", 11),
        _text(12, 340, "default).", 11),
    ]


BOLD = {"font_weight": "bold"}
TITLE = "The compartments of the two models"


def describe(p: Parts) -> str:
    """The drawing in words: its <desc>, and the page's alt text."""
    first, last = p.pairs[0], p.pairs[-1]
    return (
        f"Schematic, not to scale. The Multi is a chain: soma ({p.soma}), "
        f"axon initial segment ({', '.join(map(str, p.ais))}), first "
        f"internode ({first[0]}), first node of Ranvier ({first[1]}), then "
        f"internode-node pairs up to {last[1]}. Inputs enter compartment "
        f"{p.enter} and spikes are read in compartment {p.read} by default. "
        f"With with_dendrites() a lateral dendrite ({_span(p.lateral)}) and "
        f"a medial dendrite ({_span(p.medial)}) join the soma. The Two has "
        "a soma (1) and one axon compartment (2)."
    )


def svg() -> str:
    """Returns the drawing as SVG text."""
    p = parts()
    body = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {WIDTH} "
        f"{HEIGHT}' width='{WIDTH}' height='{HEIGHT}' role='img' "
        f"aria-labelledby='cell-title cell-desc' {FONT} fill='{INK}'>",
        f"<title id='cell-title'>{TITLE}</title>",
        f"<desc id='cell-desc'>{html.escape(describe(p))}</desc>",
        "<defs><marker id='head' viewBox='0 0 8 8' refX='7' refY='4' "
        "markerWidth='5' markerHeight='5' orient='auto'>"
        f"<path d='M0 0 L8 4 L0 8 z' fill='{INK}'/></marker></defs>",
        f"<rect x='1' y='1' width='{WIDTH - 2}' height='{HEIGHT - 2}' rx='8' "
        f"fill='{PANEL}' stroke='{EDGE}'/>",
        *_multi(p),
        *_two(p),
        "</svg>",
    ]
    return "\n".join(body) + "\n"


def main() -> int:
    """Writes the file, or with --check says whether it is up to date."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="write nothing; fail if stale"
    )
    args = parser.parse_args()
    if not args.check:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(svg(), encoding="utf-8")
        return 0
    if OUT.is_file() and OUT.read_text(encoding="utf-8") == svg():
        return 0
    sys.exit(f"{OUT} is stale: run docs/cell_drawing.py")


if __name__ == "__main__":
    sys.exit(main())
