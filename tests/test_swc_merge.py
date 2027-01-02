"""Pieces of an SWC shape merged into fewer compartments (#641).

Every shape is written here. The cell with a compartment for each piece
(0.5 or 1 um) is the reference: merge() must keep its area, its length
and its axial resistance, and come near its input resistance and its
answer to a step of current as the compartments get shorter.
"""

import math
import re

import numpy as np
import pytest
import test_cable

from msoaxon import _cable, _swc, multi

RA, CM, GM = test_cable.RA, test_cable.CM, test_cable.GM
T1 = 0.3 * test_cable.TAU  # [ms]
SOMA = "1 1 0 0 0 10 -1\n"


def run(first, up, start, step, n, radii, sort=3, fork=False):
    """n pieces from `start`, each a `step` on, the radius a line.

    fork: `start` is the place of the point `up`, which is not the soma.
    """
    rows = []
    for j in range(int(fork), n + 1):
        x, y = start[0] + step[0] * j, start[1] + step[1] * j
        r = radii[0] + (radii[1] - radii[0]) * j / n
        above = first + j - 1 if j > int(fork) else up
        rows.append(f"{first + j} {sort} {x!r} {y!r} 0 {r!r} {above}\n")
    return "".join(rows)


SHAPES = {
    # one cone of 150 um in 300 pieces
    "tapered": SOMA + run(2, 1, (10.0, 0.0), (0.5, 0.0), 300, (2.0, 0.75)),
    # a trunk of 60 um that forks into 90 and 120 um
    "forked": SOMA
    + run(2, 1, (10.0, 0.0), (0.5, 0.0), 120, (1.5, 1.5))
    + run(1000, 122, (70.0, 0.0), (0.3, 0.4), 180, (1.0, 1.0), fork=True)
    + run(2000, 122, (70.0, 0.0), (0.3, -0.4), 240, (0.75, 0.75), fork=True),
    # of the size of an MSO cell: two dendrites, one forked, and an axon
    "mso": SOMA
    + run(2, 1, (10.0, 0.0), (1.0, 0.0), 150, (2.0, 0.75))
    + run(200, 1, (-10.0, 0.0), (-1.0, 0.0), 100, (2.0, 1.2))
    + run(400, 300, (-110.0, 0.0), (-0.6, 0.8), 50, (1.0, 0.75), fork=True)
    + run(500, 300, (-110.0, 0.0), (-0.6, -0.8), 50, (1.0, 0.75), fork=True)
    + run(600, 1, (0.0, 10.0), (0.0, 1.0), 400, (0.5, 0.5), sort=2),
}
BY_LAMBDA = {"fraction": 0.1, "Ra": RA, "cm": CM}  # NEURON's d_lambda


@pytest.fixture(scope="module")
def pieces(tmp_path_factory):
    found = {}
    for name, text in SHAPES.items():
        path = tmp_path_factory.mktemp("swc") / f"{name}.swc"
        path.write_text(text, encoding="utf-8")
        found[name] = _swc.read(path)
    return found


def answers(parts):
    """For 1 pA into the soma: the steady voltage of the soma [mV], the
    soma's at T1, and those of the farthest end over the soma's steady.
    """
    made = _cable.cylinders(parts, Ra=RA, cm=CM, gbar_lk=GM)
    morph = multi.tree(roles=parts["roles"], **made)
    g = np.diag(morph.g_lk * morph.sa)  # [nS]
    edges = zip(morph.parent, morph.child, morph.g_ax * 1e9, strict=True)
    for p, c, edge in edges:
        g[[p, c], [p, c]] += edge
        g[[p, c], [c, p]] -= edge
    root = 1.0 / np.sqrt(morph.cap * morph.sa)  # [1/sqrt(pF)]
    rates, modes = np.linalg.eigh(g * root[:, None] * root[None, :])
    modes = modes * root[:, None]
    steady = modes @ (modes[0] / rates)
    now = modes @ (modes[0] * -np.expm1(-rates * T1) / rates)
    far = int(np.argmax(parts["distance"][:, 1]))
    return np.array([steady[0], now[0], steady[far], now[far]]) / (
        1.0,
        1.0,
        steady[0],
        steady[0],
    )


def errors(parts, rules):
    want = answers(parts)
    return np.array(
        [answers(_swc.merge(parts, **rule)) / want - 1.0 for rule in rules]
    )


RULES = [
    {"longest": 27.0},
    {"longest": 0.3},
    BY_LAMBDA,
    {**BY_LAMBDA, "odd": 1},
]


@pytest.mark.parametrize("name", SHAPES)
@pytest.mark.parametrize("rule", RULES)
def test_a_merged_shape_keeps_its_area_length_and_resistance(
    pieces, name, rule
):
    old = pieces[name]
    new = _swc.merge(old, **rule)
    for parts in (old, new):  # a compartment begins where its parent ends
        above = np.array(parts["parents"]) - 1
        begins = np.where(above, parts["distance"][above, 1], 10.0)
        np.testing.assert_allclose(parts["distance"][1:, 0], begins, rtol=1e-12)
    for role in ("soma", "dendrite", "axon"):
        a, b = (np.array(p["roles"]) == role for p in (old, new))
        if a.any():
            totals = [
                (
                    p["L"][i].sum(),
                    (math.pi * p["L"] * p["diam"])[i].sum(),
                    p["axial"][i].sum(),  # from end to end, over pi r^2
                    p["distance"][i, 1].max(),
                )
                for p, i in ((old, a), (new, b))
            ]
            np.testing.assert_allclose(totals[1], totals[0], rtol=1e-11)
    assert new["side"] == [] and set(new) == set(old) - {"radii"}
    if "odd" in rule:  # the runs of the shapes: 1, 3 and 5
        assert (
            len(new["L"]) - 1 - {"tapered": 1, "forked": 3}.get(name, 5)
        ) % 2 == 0


def test_a_border_inside_a_cone_cuts_the_cone(pieces):
    new = _swc.merge(pieces["tapered"], 150.0 / 7)  # 300 pieces into 7
    assert len(new["L"]) == 8 and new["parents"] == list(range(1, 8))
    ends = np.arange(8) * 150.0 / 7
    radius = 2.0 - 1.25 * ends / 150.0
    near, far, middle = (
        radius[:-1],
        radius[1:],
        0.5 * (radius[:-1] + radius[1:]),
    )
    side = math.pi * (near + far) * np.hypot(150.0 / 7, near - far)
    np.testing.assert_allclose(math.pi * (new["L"] * new["diam"])[1:], side)
    half = 75.0 / 7 / math.pi
    halves = np.stack([half / (near * middle), half / (middle * far)], 1)
    np.testing.assert_allclose(new["axial"][1:], halves, rtol=1e-11)
    np.testing.assert_allclose(new["distance"][1:, 1], 10.0 + ends[1:])
    assert new["ids"][1:] == [45, 88, 131, 174, 217, 260, 302]


def test_a_cone_converges_with_the_square_of_a_compartments_length(pieces):
    found = errors(
        pieces["tapered"], [{"longest": 150.0 / n} for n in (3, 9, 27)]
    )
    print(found, test_cable.orders(found))
    assert np.abs(found[-1]).max() < 4e-4
    assert np.all(np.abs(test_cable.orders(found) - 2.0) < 0.15)


def test_a_fork_converges_with_the_length_of_a_compartment(pieces):
    # the pieces of 0.5 um have the same error, so no shorter than 3 um
    rules = [{"longest": 30.0 / n} for n in (1, 3, 9)]
    found = errors(pieces["forked"], rules)
    print(found, test_cable.orders(found))
    assert np.all(np.abs(test_cable.orders(found)[1] - 1.0) < 0.25)
    # its size with NEURON's rule: 11 compartments for 541 pieces
    new = _swc.merge(pieces["forked"], **BY_LAMBDA)
    at_rule = errors(pieces["forked"], [BY_LAMBDA])[0]
    print(len(new["L"]), at_rule)
    assert len(new["L"]) == 11
    assert 1e-3 < np.abs(at_rule[:2]).max() < 5e-3  # the soma
    assert np.abs(at_rule[2:]).max() < 5e-2  # the farthest end


def test_a_cell_of_mso_size_by_neurons_rule(pieces):
    for fraction, count, limit in ((0.1, 31, 2e-3), (0.05, 58, 4e-4)):
        rule = {**BY_LAMBDA, "fraction": fraction}
        found = errors(pieces["mso"], [rule])[0]
        print(fraction, found)
        assert len(_swc.merge(pieces["mso"], **rule)["L"]) == count
        assert np.abs(found[:3]).max() < limit  # 751 pieces are the reference


REFUSED = [
    ({}, "give longest [um] or fraction, one of the two"),
    ({"longest": 5.0, "fraction": 0.1}, "give longest [um] or fraction"),
    ({"longest": 0.0}, "longest must be from 0.001 to 1e+06, got 0.0"),
    ({"fraction": 2.0, "Ra": RA, "cm": CM}, "fraction must be from 0.001 to 1"),
    ({"fraction": 0.1, "cm": CM}, "Ra must be from 1e-06 to 1e+09, got None"),
    ({"fraction": 0.1, "Ra": RA, "cm": True}, "cm"),
    ({**BY_LAMBDA, "frequency": 0.0}, "frequency must be from 1e-06"),
    (
        {"longest": 27.0, "most": 29},
        "the cut needs 30 compartments, more than 29: take a larger longest",
    ),
]


@pytest.mark.parametrize("case", range(len(REFUSED)))
def test_a_rule_that_is_not_as_described_and_a_cut_above_the_limit(
    pieces, case
):
    rule, said = REFUSED[case]
    with pytest.raises((TypeError, ValueError), match=re.escape(said)):
        _swc.merge(pieces["mso"], **rule)
    assert len(_swc.merge(pieces["mso"], 27.0, most=30)["L"]) == 30


def test_a_run_ends_where_the_role_changes(tmp_path):
    path = tmp_path / "cell.swc"
    text = SOMA + run(2, 1, (10.0, 0.0), (1.0, 0.0), 10, (1.0, 1.0))
    path.write_text(
        text + run(20, 12, (20.0, 0.0), (1.0, 0.0), 10, (1.0, 0.5), 2, 1)
    )
    new = _swc.merge(_swc.read(path), 1000.0)
    assert new["roles"] == ["soma", "dendrite", "axon"]
    assert new["parents"] == [1, 2] and new["L"].tolist() == [20.0, 10.0, 10.0]


# The review of merge() (Antigravity, 1 January 2027).


def read(tmp_path, text):
    path = tmp_path / "cell.swc"
    path.write_text(text)
    return _swc.read(path)


def test_a_cell_that_is_only_a_soma_stays_one(tmp_path):  # P2-1
    three = SOMA + "2 1 0 10 0 10 1\n3 1 0 -10 0 10 1\n"
    for text in (SOMA, three, SOMA + "2 3 10 0 0 1 1\n"):
        old = read(tmp_path, text)
        new = _swc.merge(old, 20.0)
        assert new["roles"] == ["soma"] and new["parents"] == []
        assert new["L"].tolist() == old["L"].tolist() == [20.0]
        assert new["axial"].tolist() == old["axial"].tolist()


@pytest.mark.parametrize("last", ["1010.000000000001 0", "1010.0 1e-15"])
def test_a_run_that_ends_in_a_very_short_piece_keeps_it(tmp_path, last):  # P3-1
    text = SOMA + f"2 3 10 0 0 2 1\n3 3 1010 0 0 2 2\n4 3 {last} 0 10 3\n"
    old = read(tmp_path, text)
    new = _swc.merge(old, 2000.0)
    assert len(new["L"]) == 2 and new["ids"] == [1, 4]
    for key in ("L", "axial"):
        assert new[key][1:].sum() == pytest.approx(
            old[key][1:].sum(), rel=1e-12
        )
    area = [(p["L"] * p["diam"])[1:].sum() for p in (old, new)]
    assert area[1] == pytest.approx(area[0], rel=1e-12)
    assert np.all(new["axial"] > 0.0) and np.all(new["diam"] > 0.0)


def test_the_count_is_by_the_diameter_at_a_pieces_middle(tmp_path):  # P3-5
    # one steep piece of 1 um, the radius from 2 to 0.5: the ends and the
    # cylinder of its area give other counts (22, 44, 21)
    old = read(tmp_path, SOMA + "2 3 10 0 0 2 1\n3 3 11 0 0 0.5 2\n")
    rule = {"fraction": 1e-3, "frequency": 1e4, "Ra": RA, "cm": CM}
    constant = 1e5 * math.sqrt(2.5 / (4 * math.pi * 1e4 * RA * CM))  # [um]
    want = math.ceil(1.0 / (1e-3 * constant))
    assert want == 28 and len(_swc.merge(old, **rule)["L"]) == 1 + want
    # and a run far shorter than `longest` is one compartment, not none
    short = read(tmp_path, SOMA + "2 3 10 0 0 2 1\n3 3 10.0001 0 0 2 2\n")
    assert _swc.merge(short, 1e6)["L"].tolist() == pytest.approx([20.0, 1e-4])


def test_what_the_review_of_merge_found_is_refused_by_name(pieces):
    old = pieces["tapered"]
    for most in (math.nan, "10", None, 11.5, True, 0):  # P3-2
        with pytest.raises((TypeError, ValueError), match="most"):
            _swc.merge(old, 27.0, most=most)
    said = "parts must be what read() returned: merge() cuts no shape twice"
    with pytest.raises(ValueError, match=re.escape(said)):  # P3-4
        _swc.merge(_swc.merge(old, 27.0), 50.0)
    flat = {**old, "axial": old["axial"] * 0.0}  # P3-3
    said = "g_ax of part 2 must be finite and above 0, got inf"
    with pytest.raises(ValueError, match=re.escape(said)):
        _cable.cylinders(flat, Ra=RA, cm=CM, gbar_lk=GM)
