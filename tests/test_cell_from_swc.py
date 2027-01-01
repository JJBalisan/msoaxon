"""msoaxon.Cell.from_swc: a cell with the shape of an SWC file (#622).

A file of plain cylinders is compared with the same cell written by
hand, section for section. The shapes with cones are test_swc_merge's.
"""

import math
import pickle
import re

import numpy as np
import pytest
import test_swc_merge as shapes

import msoaxon
from msoaxon import _cable, _cell, _swc, coincidence

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")

# a soma of 20 um; a trunk of 100 um that forks into 80 and 60 um, all of
# the diameter 2 um; an axon of 300 um and the diameter 1 um
PLAIN = """# made by hand
1 1 0 0 0 10 -1
2 3 10 0 0 1 1
3 3 60 0 0 1 2
4 3 110 0 0 1 3
5 3 110 80 0 1 4
6 3 110 -30 0 1 4
7 3 110 -60 0 1 6
8 2 0 10 0 0.5 1
9 2 0 110 0 0.5 8
10 2 0 310 0 0.5 9
"""
RUNS = (("dendrite", 100.0, 2.0, 1), ("dendrite", 80.0, 2.0, 2))
RUNS += (("dendrite", 60.0, 2.0, 2), ("axon", 300.0, 1.0, 1))
REST = {
    "Ra": 150.0,
    "cm": 1.0,
    "g_pas": 5e-5,
    "e_pas": -68.0,
    "channels": [
        {"channel": "klt", "gbar": 0.015},
        {"channel": "na", "gbar": 0.3, "role": "axon"},
        {
            "channel": "ih",
            "role": "dendrite",
            "gbar": {"rule": "line", "gbar": 1e-5, "slope": 2e-7},
        },
    ],
    "ena": 69.0,
    "ek": -90.0,
    "v0": -68.0,
}
STEP = ("step", 5.0, 10.0, 500.0, 20.0)


@pytest.fixture(autouse=True)
def _built_anew():
    _cell.built.cache_clear()
    yield
    _cell.built.cache_clear()


@pytest.fixture
def plain(tmp_path):
    (tmp_path / "plain.swc").write_text(PLAIN)
    return tmp_path / "plain.swc"


@pytest.fixture
def mso(tmp_path):
    (tmp_path / "cell.swc").write_text(shapes.SHAPES["mso"])
    return tmp_path / "cell.swc"


def by_hand(counts):
    """The cell of PLAIN as sections, each run cut into its count."""
    soma = {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}
    return [soma] + [
        {"role": role, "L": length, "diam": diam, "nseg": n, "parent": up}
        for (role, length, diam, up), n in zip(RUNS, counts, strict=True)
    ]


def counts(cut=0.05, frequency=100.0, ra=150.0, cm=1.0):
    """How many compartments each run of PLAIN gets, by the rule."""
    return [
        math.ceil(
            length
            / (
                cut
                * 1e5
                * math.sqrt(diam / (4 * math.pi * frequency * ra * cm))
            )
        )
        for _, length, diam, _ in RUNS
    ]


def same_cell(cell, other):
    """Whether two cells are built into the same compartments."""
    one, files = _cell.built(cell)
    two, files_2 = _cell.built(other)
    assert files == files_2 and one.keys() == two.keys()
    for key, value in one.items():
        if key == "channels":
            assert [c["channel"] for c in value] == [
                c["channel"] for c in two[key]
            ]
            for a, b in zip(value, two[key], strict=True):
                assert a["density"].keys() == b["density"].keys()
                assert np.allclose(
                    list(a["density"].values()),
                    list(b["density"].values()),
                    rtol=1e-12,
                    atol=0.0,
                )
        else:
            assert np.allclose(value, two[key], rtol=1e-12, atol=0.0), key
    return True


def test_a_cell_from_a_file_is_the_cell_of_the_same_sections(plain):
    cell = msoaxon.Cell.from_swc(plain, **REST, node=40)
    assert counts() == [7, 5, 4, 27]  # 0.05 length constants at 100 Hz
    hand = msoaxon.Cell(sections=by_hand([7, 5, 4, 27]), **REST, node=40)
    assert len(cell.sections) == 1 + 7 + 5 + 4 + 27
    assert same_cell(cell, hand)
    t, x = msoaxon.run(cell, *STEP)
    t_hand, x_hand = msoaxon.run(hand, *STEP)
    assert x[:, 39].max() > 0.0  # a spike in the axon
    at = np.linspace(0.0, 20.0, 401)
    for k in (0, 12, 39):
        got = np.interp(at, t, x[:, k])
        assert np.abs(got - np.interp(at, t_hand, x_hand[:, k])).max() < 0.05
    # and it is the cell of its own sections, written out
    own = [dict(section) for section in cell.sections]
    assert all(section["nseg"] == 1 for section in own)
    again = msoaxon.Cell(sections=own, **REST, node=40)
    assert again == cell and hash(again) == hash(cell)
    back = pickle.loads(pickle.dumps(cell))  # noqa: S301
    assert back == cell and type(back) is msoaxon.Cell
    assert msoaxon.Cell.from_swc(str(plain), **REST, node=40) == cell


@pytest.mark.parametrize(
    ("rule", "want"),
    [
        ({"cut": 0.1}, counts(cut=0.1)),
        ({"cut": 0.2, "frequency": 1000.0}, counts(0.2, 1000.0)),
        ({"frequency": 10.0}, counts(frequency=10.0)),
        ({"longest": 10.0}, [10, 8, 6, 30]),
        ({"longest": 1000.0}, [1, 1, 1, 1]),
    ],
)
def test_the_cut_is_by_the_length_constant_or_by_a_length(plain, rule, want):
    cell = msoaxon.Cell.from_swc(plain, **REST, **rule)
    hand = msoaxon.Cell(sections=by_hand(want), **REST)
    assert len(cell.sections) == 1 + sum(want)
    assert same_cell(cell, hand)


def test_the_length_constant_is_that_of_the_cells_ra_and_cm(plain):
    other = {**REST, "Ra": 300.0, "cm": 2.0}
    cell = msoaxon.Cell.from_swc(plain, **other)
    want = counts(ra=300.0, cm=2.0)
    assert want != counts() and len(cell.sections) == 1 + sum(want)
    # by a length, a value for each compartment can be given
    n = 1 + sum([10, 8, 6, 30])
    each = {**REST, "Ra": [150.0] * n, "cm": np.full(n, 1.0)}
    listed = msoaxon.Cell.from_swc(plain, **each, longest=10.0)
    assert same_cell(listed, msoaxon.Cell.from_swc(plain, **REST, longest=10.0))


def test_a_shape_of_cones_keeps_its_area_its_lengths_and_its_forks(mso):
    cell = msoaxon.Cell.from_swc(mso, **REST)
    parts = _swc.read(mso)
    merged = _swc.merge(parts, fraction=0.05, Ra=150.0, cm=1.0)
    data, _ = _cell.built(cell)
    area = math.pi * (parts["L"] * parts["diam"]).sum()  # [um^2]
    assert data["sa"].sum() == pytest.approx(area, rel=1e-12)
    split = _cable.split([dict(section) for section in cell.sections])
    assert split["roles"] == merged["roles"]
    assert split["parents"] == merged["parents"] and split["side"] == []
    assert np.allclose(split["distance"], merged["distance"], atol=1e-9)
    assert np.array_equal(split["L"], merged["L"])
    assert np.array_equal(split["diam"], merged["diam"])
    # an edge has the resistance of the cones themselves
    exact = _cable.cylinders(merged, Ra=150.0, cm=1.0, gbar_lk=5e-5)
    assert np.allclose(data["g_ax"], exact["g_ax"], rtol=1e-9, atol=0.0)
    assert any(_cable.AXIAL in dict(section) for section in cell.sections)


# a cone from the radius 4 to 0.5 um over 5 um, then 200 um of 0.5 um
STEEP = "1 1 0 0 0 10 -1\n2 3 10 0 0 4.0 1\n3 3 15 0 0 0.5 2\n"
STEEP += "4 3 215 0 0 0.5 3\n"
# 100 um of the radius 3 um, a step of 0.5 um, 200 um of 0.5 um
STAIR = "1 1 0 0 0 10 -1\n2 3 10 0 0 3 1\n3 3 110 0 0 3 2\n"
STAIR += "4 3 110.5 0 0 0.5 3\n5 3 310.5 0 0 0.5 4\n"
PASSIVE = {"Ra": 150.0, "cm": 1.0, "g_pas": 5e-3, "e_pas": -68.0, "v0": -68.0}


def noisy():
    """A dendrite of 150 um whose radius jumps by up to 0.25 um each um,
    and an axon that begins with a cone from 2.5 to 0.5 um over 5 um."""
    jitter = np.random.default_rng(622).uniform(-0.25, 0.25, 151)
    lines = ["1 1 0 0 0 10 -1"]
    for i, off in enumerate(jitter):
        lines.append(f"{i + 2} 3 {10 + i} 0 0 {1.0 + off:.6f} {i + 1}")
    lines += ["200 2 0 10 0 2.5 1", "201 2 0 15 0 0.5 200"]
    lines.append("202 2 0 115 0 0.5 201")
    return "\n".join(lines) + "\n"


def resistances(made, parents):
    """The steady voltage of the soma and of the last compartment for a
    current into the soma, in the units of 1 / (g_lk sa)."""
    g = np.diag(made["g_lk"] * made["sa"])
    for child, (up, edge) in enumerate(
        zip(parents, made["g_ax"] * 1e9, strict=True), start=1
    ):
        g[up - 1, up - 1] += edge
        g[child, child] += edge
        g[up - 1, child] -= edge
        g[child, up - 1] -= edge
    unit = np.zeros(len(g))
    unit[0] = 1.0
    found = np.linalg.solve(g, unit)
    return np.array([found[0], found[-1]])


@pytest.mark.parametrize(
    "shape", [STEEP, STAIR, noisy()], ids=["steep", "stair", "noisy"]
)
@pytest.mark.parametrize("rule", [{}, {"cut": 0.2}, {"longest": 3.0}])
def test_the_axial_resistance_is_that_of_the_files_cones(tmp_path, shape, rule):
    (tmp_path / "cones.swc").write_text(shape)
    cell = msoaxon.Cell.from_swc(tmp_path / "cones.swc", **rule, **PASSIVE)
    data, _ = _cell.built(cell)
    merged = _swc.merge(
        _swc.read(tmp_path / "cones.swc"),
        rule.get("longest"),
        fraction=None if rule.get("longest") else rule.get("cut", 0.05),
        Ra=150.0,
        cm=1.0,
    )
    exact = _cable.cylinders(merged, Ra=150.0, cm=1.0, gbar_lk=5e-3)
    assert len(data["g_ax"]) == len(exact["g_ax"]) > 3
    assert np.allclose(data["g_ax"], exact["g_ax"], rtol=1e-9, atol=0.0)
    for key in ("sa", "cap", "g_lk"):
        assert np.allclose(data[key], exact[key], rtol=1e-12, atol=0.0)
    # far from what the cylinders of the same area would give
    sections = [
        {k: v for k, v in dict(section).items() if k != _cable.AXIAL}
        for section in cell.sections
    ]
    _cell.built.cache_clear()
    plain, _ = _cell.built(msoaxon.Cell(sections=sections, **PASSIVE))
    assert np.abs(plain["g_ax"] / exact["g_ax"] - 1.0).max() > 0.05


def test_a_steep_cone_converges_as_the_cut_falls(tmp_path):
    (tmp_path / "steep.swc").write_text(STEEP)
    fine = _swc.merge(_swc.read(tmp_path / "steep.swc"), 0.25)
    exact = _cable.cylinders(fine, Ra=150.0, cm=1.0, gbar_lk=5e-3)
    want = resistances(exact, fine["parents"])
    off = []
    for cut in (0.05, 0.01, 0.002):
        _cell.built.cache_clear()
        cell = msoaxon.Cell.from_swc(tmp_path / "steep.swc", cut=cut, **PASSIVE)
        data, _ = _cell.built(cell)
        got = resistances(data, (data["parent"] + 1).tolist())
        off.append(np.abs(got / want - 1.0))
    off = np.array(off)  # of the soma and of the far end, for each cut
    # measured 2.4e-3 and 2.7e-3, 3.9e-5 and 2.3e-4, 1.0e-6 and 6.8e-6;
    # as cylinders the far end was 9.3e-2, 6.3e-3 and 3.8e-3
    assert (off[0] < 6e-3).all() and (off[1] < 6e-4).all()
    assert (off[2] < 2e-5).all()
    assert (off[1:] < off[:-1] / 5.0).all()


def test_a_file_of_cylinders_gives_sections_without_the_key(plain):
    cell = msoaxon.Cell.from_swc(plain, **REST)
    assert all(_cable.AXIAL not in dict(s) for s in cell.sections)


@pytest.mark.parametrize(
    ("text", "rule", "said"),
    [
        (  # a piece of 0.0005 um
            "1 1 0 0 0 10 -1\n2 3 10 0 0 1 1\n3 3 10.0005 0 0 1 2\n",
            {},
            "point 3: L must be from 0.001 to 1e+06 um, got 0.0005",
        ),
        (  # 0.002 um long from the radius 500 to 1 um: the area's diameter
            "1 1 0 0 0 10 -1\n2 3 10 0 0 500 1\n3 3 10.002 0 0 1 2\n",
            {},
            "point 3: diam must be from 0.001 to 1e+06 um, got 124999500.",
        ),
        (  # a soma of two points, smaller than 0.001 um
            "1 1 0 0 0 0.0005 -1\n2 1 0.0001 0 0 0.0005 1\n",
            {},
            "the soma (point 1): L must be from 0.001 to 1e+06 um, got 0.0003",
        ),
        (  # a soma of three points, larger than 1e6 um
            "1 1 0 0 0 500000 -1\n2 1 0 1000000 0 500000 1\n"
            "3 1 0 -1000000 0 500000 1\n",
            {},
            "the soma (point 1): L must be from 0.001 to 1e+06 um, got 14142",
        ),
        (  # a path of 2e6 um
            "1 1 -1000000 0 0 10 -1\n2 3 -999990 0 0 10 1\n"
            "3 3 1000000 0 0 10 2\n",
            {"longest": 500000.0},
            "point 3: its far end is more than 1e+06 um from the soma",
        ),
    ],
    ids=["short", "wide", "small soma", "large soma", "far"],
)
def test_a_size_out_of_bounds_is_refused_by_the_file_and_its_point(
    tmp_path, text, rule, said
):
    (tmp_path / "odd.swc").write_text(text)
    with pytest.raises(ValueError, match=re.escape(said)) as refused:
        msoaxon.Cell.from_swc(tmp_path / "odd.swc", **rule, **PASSIVE)
    assert str(refused.value).startswith("odd.swc: ")
    assert "sections[" not in str(refused.value)


def test_ra_and_cm_that_are_no_plain_numbers_are_refused_by_name(plain):
    make = msoaxon.Cell.from_swc
    ragged = [[150.0], [150.0, 150.0]]
    masked = np.ma.masked_array([150.0, 150.0], mask=[False, True])
    for name in ("Ra", "cm"):
        with pytest.raises((TypeError, ValueError), match=f"^{name} "):
            make(plain, **{**REST, name: ragged})
        said = f"^{name} must be a plain array .*MaskedArray is not taken"
        with pytest.raises(TypeError, match=said):
            make(plain, **{**REST, name: masked})
        with pytest.raises(TypeError, match=said):
            make(plain, longest=10.0, **{**REST, name: masked})


def test_a_path_of_bytes_is_refused_and_the_path_is_checked_first(plain):
    class Bytes:
        def __fspath__(self):
            return bytes(plain)

    with pytest.raises(TypeError, match="path must be a str or a path"):
        msoaxon.Cell.from_swc(Bytes(), **REST)
    without = {key: value for key, value in REST.items() if key != "Ra"}
    with pytest.raises(TypeError, match="path must be a str or a path"):
        msoaxon.Cell.from_swc(7, **without)
    with pytest.raises(TypeError, match="path must be a str or a path"):
        msoaxon.Cell.from_swc(b"plain.swc", **without)


def test_example_c_of_the_plan_runs(mso, monkeypatch):
    monkeypatch.chdir(mso.parent)
    grown = msoaxon.Cell.from_swc(
        "cell.swc",
        Ra=150.0,
        cm=1.0,
        g_pas=5e-5,
        e_pas=-68.0,
        channels=[
            {"channel": "klt", "gbar": 0.015},
            {
                "channel": "ih",
                "role": "dendrite",
                "gbar": {"rule": "line", "gbar": 1e-5, "slope": 2e-7},
            },
        ],
        ek=-90.0,
        v0=-68.0,
    )
    data, files = _cell.built(grown)
    assert sorted(files) == ["ih", "klt"] and len(data["cap"]) == 58
    # Ih rises along the dendrites: the mean of a line is its middle's
    split = _cable.split([dict(section) for section in grown.sections])
    middle = split["distance"].mean(axis=1)
    dendrite = np.array(split["roles"]) == "dendrite"
    ih = data["channels"][1]["density"]
    assert sorted(ih) == np.flatnonzero(dendrite).tolist()
    want = (1e-5 + 2e-7 * middle[dendrite]) * 10.0  # [nS/um^2]
    assert np.allclose([ih[k] for k in sorted(ih)], want, rtol=1e-12)
    with pytest.warns(msoaxon.NotAtRestWarning):
        t, x = msoaxon.run(grown, *STEP)
    assert x.shape[1] >= 58 and t[-1] == 20.0
    assert np.isfinite(x).all() and x[:, 0].max() > -60.0
    pair = coincidence.coincident_threshold(grown, 0.1)
    assert 1.0 < pair < 1000.0


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (PLAIN.replace("6 3 110 -30", "6 7 110 -30"), "bad.swc: line 7: "),
        (
            PLAIN.replace("9 2 0 110 0 0.5 8", "9 2 0 110 0 0.5"),
            "bad.swc: line 10 has 6 columns",
        ),
        (PLAIN.replace("10 2 0 310 0 0.5 9", "10 2 0 310 0 0.5 77"), "line 11"),
        ("# nothing\n", "bad.swc: the file has no point"),
    ],
)
def test_a_wrong_file_is_refused_by_its_name_and_line(tmp_path, text, said):
    (tmp_path / "bad.swc").write_text(text)
    with pytest.raises(ValueError, match=re.escape(said)) as refused:
        msoaxon.Cell.from_swc(tmp_path / "bad.swc", **REST)
    assert str(refused.value).startswith("bad.swc: ")
    assert str(tmp_path) not in str(refused.value)


def test_what_from_swc_is_given_is_checked(plain, tmp_path):
    make = msoaxon.Cell.from_swc
    with pytest.raises(FileNotFoundError):
        make(tmp_path / "none.swc", **REST)
    with pytest.raises(TypeError, match="path must be a str or a path"):
        make(7, **REST)
    with pytest.raises(TypeError, match="takes no sections: the file"):
        make(plain, sections=by_hand([1, 1, 1, 1]), **REST)
    with pytest.raises(ValueError, match="longest .um., or cut and freq"):
        make(plain, cut=0.1, longest=10.0, **REST)
    with pytest.raises(ValueError, match="longest .um., or cut and freq"):
        make(plain, frequency=100.0, longest=10.0, **REST)
    for name, value in (("cut", 0.0), ("cut", 2.0), ("frequency", 0.0)):
        with pytest.raises(ValueError, match=f"{name} must be from"):
            make(plain, **{name: value}, **REST)
    with pytest.raises(ValueError, match="longest must be from"):
        make(plain, longest=0.0, **REST)
    with pytest.raises(TypeError, match="cut"):
        make(plain, cut="0.1", **REST)
    # the cut by the length constant needs one Ra and one cm
    with pytest.raises(TypeError, match="Ra must be one number for the"):
        make(plain, **{**REST, "Ra": [150.0] * 44})
    without = {key: value for key, value in REST.items() if key != "cm"}
    with pytest.raises(TypeError, match="cm is missing: the cut by"):
        make(plain, **without)
    with pytest.raises(ValueError, match="plain.swc: the cut needs"):
        make(plain, longest=0.001, **REST)
    # and the rest as Cell does
    with pytest.raises(ValueError, match="node must be a compartment"):
        make(plain, **REST, node=45)
    with pytest.raises(TypeError, match="colour"):
        make(plain, **REST, colour="red")
