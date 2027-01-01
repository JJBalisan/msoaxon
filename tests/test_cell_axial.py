"""A section's own axial resistance: the key `axial_diam` (#622).

A section is a cylinder. With `axial_diam` its two halves have the
axial resistance of cylinders of other diameters, as a piece that
tapers has. Every edge is worked out by hand here.
"""

import math
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import _cable, _cell, _parts, somatic

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")

KEY = _cable.AXIAL
RA = 150.0
REST = {"Ra": RA, "cm": 1.0, "g_pas": 5e-5, "e_pas": -68.0, "v0": -68.0}
SOMA = {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}


def piece(length, diam, parent, **more):
    role = more.pop("role", "dendrite")
    return {"role": role, "L": length, "diam": diam, "nseg": 1} | {
        "parent": parent,
        **more,
    }


def half(length, diam):
    """The resistance of half a cylinder [Ohm]: sizes in um."""
    return RA * 1e4 * 2.0 * length / (math.pi * diam**2)


def built(sections):
    _cell.built.cache_clear()
    return _cell.built(msoaxon.Cell(sections=sections, **REST))[0]


def chain(**keys):
    """A soma, a piece of 30 um with the keys, and a piece of 40 um."""
    return [SOMA, piece(30.0, 2.0, 1, **keys), piece(40.0, 1.0, 2)]


def test_the_name_is_kept_in_one_place():
    assert KEY == "axial_diam" and KEY in _cell._SECTION


def test_without_the_key_an_edge_is_of_two_half_cylinders():
    want = [
        1.0 / (half(20.0, 20.0) + half(30.0, 2.0)),
        1.0 / (half(30.0, 2.0) + half(40.0, 1.0)),
    ]
    assert np.allclose(built(chain())["g_ax"], want, rtol=1e-12, atol=0.0)


def test_each_half_has_the_resistance_of_its_own_diameter():
    data = built(chain(**{KEY: [3.0, 1.5]}))
    want = [
        1.0 / (half(20.0, 20.0) + half(30.0, 3.0)),  # its near half
        1.0 / (half(30.0, 1.5) + half(40.0, 1.0)),  # its far half
    ]
    assert np.allclose(data["g_ax"], want, rtol=1e-12, atol=0.0)
    # a tuple and an array are the list; whole numbers are numbers
    for value in ((3.0, 1.5), np.array([3.0, 1.5]), [3, 1.5]):
        again = built(chain(**{KEY: value}))
        assert np.array_equal(again["g_ax"], data["g_ax"])


def test_area_capacitance_and_leak_stay_those_of_l_and_diam():
    plain = built(chain())
    data = built(chain(**{KEY: [3.0, 1.5]}))
    assert plain.keys() == data.keys()
    for key in plain.keys() - {"g_ax"}:
        assert np.array_equal(plain[key], data[key]), key
    assert not np.allclose(plain["g_ax"], data["g_ax"], rtol=0.1)


def test_the_diameter_itself_is_the_cell_without_the_key():
    plain = built(chain())
    data = built(chain(**{KEY: [2.0, 2.0]}))
    assert np.allclose(plain["g_ax"], data["g_ax"], rtol=1e-14, atol=0.0)
    # an edge that touches no section with the key is as it was, to the bit
    more = [*chain(), piece(50.0, 1.0, 3), piece(10.0, 0.5, 4)]
    plain = built(more)
    more[4] = piece(10.0, 0.5, 4, **{KEY: [0.7, 0.4]})
    data = built(more)
    assert np.array_equal(plain["g_ax"][:3], data["g_ax"][:3])
    want = 1.0 / (half(50.0, 1.0) + half(10.0, 0.7))
    assert data["g_ax"][3] == pytest.approx(want, rel=1e-12)


def test_a_side_branch_has_its_own_near_half_alone():
    # on the middle of a section with the key: none of that one's halves
    sections = [*chain(**{KEY: [3.0, 1.5]}), piece(25.0, 0.8, 2, at=1)]
    data = built(sections)
    assert data["g_ax"][2] == pytest.approx(1.0 / half(25.0, 0.8), rel=1e-12)
    # to the bit the edge of the cell without the key: it reads no half
    assert data["g_ax"][2] == built([*chain(), sections[3]])["g_ax"][2]
    # with the key itself: its near half, on the soma too
    for up in (1, 2):
        sections[3] = piece(25.0, 0.8, up, at=1, **{KEY: [0.5, 0.9]})
        data = built(sections)
        want = 1.0 / half(25.0, 0.5)
        assert data["g_ax"][2] == pytest.approx(want, rel=1e-12)
    # and a piece on its far end has that far half
    sections.append(piece(5.0, 0.6, 4))
    want = 1.0 / (half(25.0, 0.9) + half(5.0, 0.6))
    assert built(sections)["g_ax"][3] == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize(
    ("value", "error", "said"),
    [
        ([2.0], ValueError, "two numbers"),
        ([2.0, 2.0, 2.0], ValueError, "two numbers"),
        (2.0, ValueError, "two numbers"),
        ([[2.0, 2.0]], ValueError, "two numbers"),
        ([2.0, 1e-4], ValueError, "must be from 0.001 to 1e\\+06"),
        ([1e7, 2.0], ValueError, "must be from 0.001 to 1e\\+06"),
        ([2.0, math.nan], ValueError, "axial_diam"),
        ([2.0, -1.0], ValueError, "must be from 0.001 to 1e\\+06"),
        ([2.0, "2"], TypeError, "axial_diam"),
        ([True, 2.0], TypeError, "True is no number"),
        ([2.0, None], TypeError, "axial_diam"),
    ],
)
def test_a_wrong_value_is_refused_by_its_section(value, error, said):
    with pytest.raises(error, match=said) as refused:
        built(chain(**{KEY: value}))
    assert "sections[2]" in str(refused.value)


def test_it_needs_one_compartment_and_is_not_for_the_soma():
    sections = chain(**{KEY: [3.0, 1.5]})
    sections[1]["nseg"] = 2
    with pytest.raises(
        ValueError, match="sections.2.: axial_diam needs nseg 1"
    ):
        built(sections)
    with pytest.raises(ValueError, match="sections.1.: .*not for the soma"):
        built([SOMA | {KEY: [20.0, 20.0]}, *chain()[1:]])


def test_the_key_is_part_of_the_cells_value(tmp_path):
    def make(value, **more):
        return msoaxon.Cell(sections=chain(**{KEY: value}), **REST, **more)

    cell = make([3.0, 1.5])
    assert cell == make((3.0, 1.5)) and hash(cell) == hash(make((3.0, 1.5)))
    assert cell != make([3.0, 1.6])
    assert cell != msoaxon.Cell(sections=chain(), **REST)
    assert "('axial_diam', (3.0, 1.5))" in repr(cell)
    assert eval(repr(cell), {"Cell": msoaxon.Cell}) == cell  # noqa: S307
    again = pickle.loads(pickle.dumps(cell))  # noqa: S301
    assert again == cell and hash(again) == hash(cell)
    assert _parts._unpack(_parts._pack(cell.sections)) == cell.sections
    both = [cell, make([3.0, 1.6])]
    for k in range(2):
        msoaxon.batch_part(
            somatic.rheobase_current, both, tmp_path / "parts", k, 2, workers=1
        )
    rows = msoaxon.join_batch(tmp_path / "parts")
    assert [row["error"] for row in rows] == [None, None]
    assert [row["sections"] for row in rows] == [c.sections for c in both]
    want = [somatic.rheobase_current(c) for c in both]
    assert [row["value"] for row in rows] == want and want[0] != want[1]
