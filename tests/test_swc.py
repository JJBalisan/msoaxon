"""Cell shapes from SWC files (#641).

Every shape here is written by its test: no file of a real cell is in
the repository. The closed formulas: a cylinder's side is pi d L; the
side of a cone without its tip is pi (r0 + r1) sqrt(H^2 + (r0 - r1)^2)
and the integral of dx / (pi r^2) along it is H / (pi r0 r1).
"""

import math
import re

import numpy as np
import pytest
import test_cable

from msoaxon import _cable, _general, _swc, multi

SOMA = "1 1 0 0 0 1 -1\n"


def swc(tmp_path, text):
    path = tmp_path / "cell.swc"
    path.write_bytes(text if type(text) is bytes else text.encode())
    return path


def run(xs, radii, first=2, parent=1, sort=3):
    """The lines of a run of points along x, each on the one before."""
    rows = zip(range(first, first + len(xs)), xs, radii, strict=True)
    return "".join(
        f"{i} {sort} {x!r} 0 0 {r!r} {parent if i == first else i - 1}\n"
        for i, x, r in rows
    )


@pytest.fixture
def cylinder(tmp_path):
    xs = 1.0 + 100.0 * np.arange(41) / 40
    return _swc.read(swc(tmp_path, SOMA + run(xs.tolist(), [0.5] * 41)))


def test_a_cylinder_has_its_area_length_and_distances(cylinder):
    parts = cylinder
    assert parts["roles"] == ["soma"] + ["dendrite"] * 40
    assert parts["parents"] == list(range(1, 41))
    assert parts["ids"] == [1, *range(3, 43)]
    # the soma: the cylinder with the area of the sphere, 4 pi r^2
    assert (parts["L"][0], parts["diam"][0]) == (2.0, 2.0)
    np.testing.assert_allclose(parts["L"][1:].sum(), 100.0, rtol=1e-13)
    np.testing.assert_allclose(parts["diam"][1:], 1.0, rtol=1e-13)
    area = math.pi * (parts["L"] * parts["diam"])[1:].sum()
    np.testing.assert_allclose(area, math.pi * 1.0 * 100.0, rtol=1e-13)
    far = 1.0 + 2.5 * np.arange(1, 41)
    want = np.column_stack([far - 2.5, far])
    np.testing.assert_allclose(parts["distance"][1:], want, rtol=1e-13)
    assert parts["distance"][0].tolist() == [0.0, 1.0]
    assert parts["side"] == []


def test_a_cone_keeps_its_area_and_its_axial_resistance(tmp_path):
    r0, r1, height = 2.0, 0.5, 120.0
    along = np.array([0.0, 0.05, 0.2, 0.25, 0.6, 0.7, 0.95, 1.0])  # uneven
    radii = (r0 + (r1 - r0) * along).tolist()
    xs = (1.0 + height * along).tolist()
    parts = _swc.read(swc(tmp_path, SOMA + run(xs, radii, sort=2)))
    assert parts["roles"][1:] == ["axon"] * 7
    np.testing.assert_allclose(parts["L"][1:].sum(), height, rtol=1e-13)
    area = math.pi * (parts["L"] * parts["diam"])[1:].sum()
    side = math.pi * (r0 + r1) * math.hypot(height, r0 - r1)
    np.testing.assert_allclose(area, side, rtol=1e-13)
    whole = height / (math.pi * r0 * r1)  # [1/um]
    np.testing.assert_allclose(parts["axial"][1:].sum(), whole, rtol=1e-13)
    assert parts["distance"][-1, 1] == pytest.approx(1.0 + height, rel=1e-13)
    # the first piece: 6 um, the radius 2 at its near end, 1.925 at its far
    halves = [3.0 / (math.pi * 2.0 * 1.9625), 3.0 / (math.pi * 1.9625 * 1.925)]
    np.testing.assert_allclose(parts["axial"][1], halves, rtol=1e-12)
    # and so the edges that _cable.cylinders() makes of it: from the
    # middle of the soma to the middle of the last piece
    ra = 150.0
    made = _cable.cylinders(parts, Ra=ra, cm=1.0, gbar_lk=5e-4)
    ohm = ra * 1e4 * (1.0 / math.pi + whole - parts["axial"][-1, 1])
    np.testing.assert_allclose((1.0 / made["g_ax"]).sum(), ohm, rtol=1e-12)
    np.testing.assert_allclose(made["sa"][1:].sum(), side, rtol=1e-12)


def test_a_y_with_a_soma_of_three_points_has_its_path_distances(tmp_path):
    text = (
        "\ufeff# a comment, and the line ends of Windows\r\n"
        "10 1 0 0 0 5 -1\r\n"
        "11 1 0 5 0 5 10 # the soma of three points\r\n"
        "12 1 0 -5 0 5 10\r\n"
        "\r\n"
        "20 3 5 0 0 1 10\r\n"  # on the soma: where the trunk begins
        "21 3 35 0 0 1 20\r\n"  # the trunk, 30 um
        "22 3 65 40 0 1 21\r\n"  # 30, 40: 50 um
        "23 4 35 -12 -16 1 21\r\n"  # 12, 16: 20 um
        "30 2 -5 0 0 1.0 12\r\n"  # on the soma
        "31 2 -12 0 2.4e1 1 30\r\n"  # 7, 24: 25 um
        "40 3 0 0 5 1 10\r\n"  # on the soma, and nothing hangs on it
    )
    parts = _swc.read(swc(tmp_path, text))
    assert parts["roles"] == [
        "soma",
        "dendrite",
        "dendrite",
        "dendrite",
        "axon",
    ]
    assert parts["parents"] == [1, 2, 2, 1]
    assert parts["ids"] == [10, 21, 22, 23, 31]
    np.testing.assert_allclose(parts["L"], [10.0, 30.0, 50.0, 20.0, 25.0])
    np.testing.assert_allclose(parts["diam"], [10.0, 2.0, 2.0, 2.0, 2.0])
    area = math.pi * parts["L"] * parts["diam"]
    np.testing.assert_allclose(area[0], 4.0 * math.pi * 25.0, rtol=1e-13)
    np.testing.assert_allclose(area[1:].sum(), math.pi * 2.0 * 125.0)
    want = [(0, 5), (5, 35), (35, 85), (35, 55), (5, 30)]
    np.testing.assert_allclose(parts["distance"], want, rtol=1e-13)


def test_a_cylinder_of_points_is_the_cylinder_of_split_and_of_theory(tmp_path):
    d, half, n = test_cable.D, (test_cable.LEN - test_cable.D) / 2, 150
    xs = (d / 2 + half * np.arange(n + 1) / n).tolist()
    text = SOMA + run(xs, [d / 2] * (n + 1))
    text += run([-x for x in xs], [d / 2] * (n + 1), first=1000)
    parts = _swc.read(swc(tmp_path, text))
    dendrite = {"L": half, "diam": d, "nseg": n, "role": "dendrite"}
    sections = [{"L": d, "diam": d, "nseg": 1, "role": "soma"}]
    sections += [{**dendrite, "parent": 1}] * 2
    values = {
        "Ra": test_cable.RA,
        "cm": test_cable.CM,
        "gbar_lk": test_cable.GM,
    }
    found = []
    for each in (parts, _cable.split(sections)):
        made = _cable.cylinders(each, **values)
        morph = multi.tree(roles=each["roles"], **made)
        found.append(test_cable.steady(morph)[0])
    assert found[0] == pytest.approx(found[1], rel=1e-11)
    x = test_cable.LEN / 2 / test_cable.length_constant(d)
    theory = 1.0 / (2.0 * test_cable.endless(d) * math.tanh(x))
    assert found[0] == pytest.approx(theory, rel=2e-5)


REFUSED = {
    "no point": ("# only a comment\n", "the file has no point, so no soma"),
    "no soma": (
        "# c\n1 3 0 0 0 1 -1\n",
        "line 2: the first point must be of the soma (type 1) with the",
    ),
    "no root": (
        "1 1 0 0 0 1 0\n",
        "line 1: the first point must be of the soma (type 1) with the",
    ),
    "two trees": (
        SOMA + "2 3 5 0 0 1 -1\n",
        "line 2: a second tree begins here (parent -1); a file holds one cell",
    ),
    "a parent that comes later": (
        SOMA + "2 3 1 0 0 1 3\n3 3 2 0 0 1 1\n",
        "line 2: the parent 3 of point 2 is on no earlier line: it is",
    ),
    "a parent that is missing": (
        SOMA + "\n2 3 1 0 0 1 9\n",
        "line 3: the parent 9 of point 2 is on no earlier line: it is missing",
    ),
    "a cycle of one": (
        SOMA + "2 3 1 0 0 1 2\n",
        "line 2: point 2 is its own parent",
    ),
    "a cycle of two": (
        SOMA + "2 3 1 0 0 1 3\n3 3 2 0 0 1 2\n",
        "line 2: the parent 3 of point 2 is on no earlier line",
    ),
    "a radius of 0": (
        SOMA + "2 3 1 0 0 0.0 1\n",
        "line 2: the radius must be finite and above 0, got 0.0",
    ),
    "a radius below 0": (
        SOMA + "2 3 1 0 0 -1 1\n",
        "line 2: the radius must be finite and above 0, got -1.0",
    ),
    "a radius that is not finite": (
        SOMA + "2 3 1 0 0 1e999 1\n",
        "line 2: the radius must be finite and above 0, got inf",
    ),
    "a radius nan": (
        SOMA + "2 3 1 0 0 nan 1\n",
        "line 2: radius must be a number, got 'nan'",
    ),
    "a place that is not finite": (
        SOMA + "2 3 1 -1e999 0 1 1\n",
        "line 2: x, y and z must be finite",
    ),
    "six columns": (
        SOMA + "2 3 1 0 0 1\n",
        "line 2 has 6 columns; a point has 7: id, type, x, y, z, radius,",
    ),
    "eight columns": (
        "1 1 0 0 0 1 -1 0\n",
        "line 1 has 8 columns; a point has 7",
    ),
    "text": (
        SOMA + "2 3 1 zero 0 1 1\n",
        "line 2: y must be a number, got 'zero'",
    ),
    "an underscore": (
        SOMA + "2 3 1_0 0 0 1 1\n",
        "line 2: x must be a number, got '1_0'",
    ),
    "an id that is no whole number": (
        SOMA + "2.0 3 1 0 0 1 1\n",
        "line 2: id must be a whole number, got '2.0'",
    ),
    "an id of 5000 digits": (
        "9" * 5000 + " 1 0 0 0 1 -1\n",
        "line 1: id must be a whole number, got '" + "9" * 30 + "'",
    ),
    "a type that is undefined": (
        SOMA + "2 0 1 0 0 1 1\n",
        "line 2: type 0 is not read; 1 is the soma, 2 an axon, 3 and 4 a",
    ),
    "a custom type": (SOMA + "2 7 1 0 0 1 1\n", "line 2: type 7 is not read"),
    "an id twice": (
        SOMA + "2 3 1 0 0 1 1\n2 3 2 0 0 1 1\n",
        "line 3: a second point with the id 2",
    ),
    "a soma on a dendrite": (
        SOMA + "2 3 1 0 0 1 1\n3 1 2 0 0 1 2\n",
        "line 3: a point of the soma must hang on the soma",
    ),
    "a piece without a length": (
        SOMA + "2 3 1 0 0 1 1\n3 3 1 0 0 2 2\n",
        "line 3: point 3 is at the place of its parent: a piece needs a",
    ),
    "not UTF-8": (
        b"# caf\xc3\xa9\n" + SOMA.encode() + b"2 3 \xff 0 0 1 1\n",
        "line 3 is not UTF-8 text",
    ),
    "UTF-16": (SOMA.encode("utf-16"), "line 1 is not UTF-8 text"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_a_file_that_is_not_as_described_is_refused_by_its_line(tmp_path, case):
    text, message = REFUSED[case]
    with pytest.raises(ValueError, match=re.escape(message)):
        _swc.read(swc(tmp_path, text))


def test_a_file_above_the_bounds_is_refused(tmp_path, monkeypatch):
    assert _swc.MAX_POINTS == _general.MAX_COMPARTMENTS
    assert _swc.MAX_BYTES == 64 * 2**20
    path = swc(tmp_path, SOMA + run([1.0, 2.0, 3.0], [1.0] * 3))
    monkeypatch.setattr(_swc, "MAX_POINTS", 3)
    with pytest.raises(ValueError, match="line 4: more than 3 points"):
        _swc.read(path)
    monkeypatch.setattr(_swc, "MAX_BYTES", path.stat().st_size - 1)
    with pytest.raises(ValueError, match="the file is larger than 68 bytes"):
        _swc.read(path)


# The review of #641 (Antigravity, 1 January 2027).


def test_a_soma_of_points_that_is_no_sphere_has_the_area_of_its_cones(tmp_path):
    # two points of the radius 5, 30 um apart: a cylinder's side (S4)
    text = "1 1 0 0 0 5 -1\n2 1 0 30 0 5 1\n3 3 5 0 0 1 1\n4 3 9 0 0 1 3\n"
    parts = _swc.read(swc(tmp_path, text))
    size = math.sqrt(2.0 * 5.0 * 30.0)
    assert parts["L"][0] == pytest.approx(size, rel=1e-14)
    assert parts["diam"][0] == pytest.approx(size, rel=1e-14)
    assert parts["distance"][1].tolist() == pytest.approx(
        [size / 2, size / 2 + 4]
    )


def test_every_piece_has_the_ra_of_its_own_halves(tmp_path):  # C3
    xs, radii = [1.0, 4.0, 9.0, 11.0], [2.0, 1.5, 1.0, 0.5]
    parts = _swc.read(swc(tmp_path, SOMA + run(xs, radii)))
    ra = np.array([100.0, 150.0, 200.0, 250.0])
    made = _cable.cylinders(parts, Ra=ra, cm=1.0, gbar_lk=5e-4)
    halves = parts["axial"] * ra[:, None] * 1e4  # [Ohm]
    want = 1.0 / (halves[1:, 0] + halves[:-1, 1])
    np.testing.assert_allclose(made["g_ax"], want, rtol=1e-13)


def test_a_file_with_the_line_ends_of_an_old_mac_is_read(tmp_path):
    text = "# a comment\r" + SOMA.strip() + "\r2 3 1 0 0 1 1\r3 3 5 0 0 1 2\r"
    assert _swc.read(swc(tmp_path, text))["L"].tolist() == [2.0, 4.0]
    with pytest.raises(ValueError, match="line 3: type 0 is not read"):
        _swc.read(swc(tmp_path, "# c\r" + SOMA.strip() + "\r2 0 1 0 0 1 1\r"))


REVIEWED = {
    "an id of 0": ("0 1 0 0 0 1 -1\n", "line 1: id must be 1 or more, got 0"),
    "an id below 0": (
        SOMA + "-5 3 1 0 0 1 1\n",
        "line 2: id must be 1 or more, got -5",
    ),
    "a place too far": (
        SOMA + "2 3 1 0 1e308 1 1\n",
        "line 2: x, y and z must be finite, from -1e+06 to 1e+06 um",
    ),
    "a radius too large": (
        "1 1 0 0 0 1e155 -1\n",
        "line 1: the radius must be finite and above 0, got 1e+155: from "
        "0.0005 to 500000 um",
    ),
    "a radius too small": (
        SOMA + "2 3 1 0 0 1e-305 1\n",
        "line 2: the radius must be finite and above 0, got 1e-305: from",
    ),
    "a NUL in a comment": (
        b"# made\x00by\n" + SOMA.encode(),
        "line 1 is not text: it holds a NUL byte",
    ),
}


@pytest.mark.parametrize("case", REVIEWED)
def test_what_the_review_found_is_refused_by_its_line(tmp_path, case):
    text, message = REVIEWED[case]
    with pytest.raises(ValueError, match=re.escape(message)):
        _swc.read(swc(tmp_path, text))


def test_a_path_is_text_or_a_path_and_a_long_token_costs_no_time(tmp_path):
    for path in (0, -99, True, None, b"cell.swc"):
        with pytest.raises(TypeError, match="path must be a str or a path"):
            _swc.read(path)
    # 200,000 digits and a letter: once through, not once for each digit
    assert not _swc._NUMBER.fullmatch("1" * 200_000 + "x")
    assert _swc._NUMBER.pattern.count("[0-9]+(\\.[0-9]*)?") == 1
