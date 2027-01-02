"""multi.cylinders(side=...): a branch on the middle of its parent (#667).

The theory is tests/test_cable.py's: a cylinder with the soma in its
middle and an axon of 100 um on a dendrite, 400/3 um from the soma. The
attenuation from the soma to the axon's end is the cable equation's.
"""

import math
import re

import numpy as np
import pytest
import test_cable

from msoaxon import _cable, multi

TREE = {
    "parents": [1, 2, 2, 1, 5],
    "L": [20.0, 30.0, 40.0, 50.0, 60.0, 15.0],
    "diam": [20.0, 2.0, 1.0, 3.0, 2.0, 0.7],
    "Ra": [100.0, 150.0, 200.0, 120.0, 90.0, 170.0],
    "cm": 1.0,
    "gbar_lk": 5e-4,
}


def halves(tree):  # of each part along its axis [Ohm]
    length, diam, ra = (np.array(tree[key]) for key in ("L", "diam", "Ra"))
    return ra * (length * 1e-4 / 2) / (np.pi * (diam * 1e-4) ** 2 / 4)


def test_without_side_every_value_is_the_one_of_before():
    # the formula of 2.1, written out: the same bits
    half = halves(TREE)
    up = np.array(TREE["parents"]) - 1
    plain = multi.cylinders(**TREE)
    assert np.array_equal(plain["g_ax"], 1 / (half[1:] + half[up]))
    for side in ((), [], np.array([])):
        empty = multi.cylinders(**TREE, side=side)
        assert plain.keys() == empty.keys()
        assert all(np.array_equal(plain[key], empty[key]) for key in plain)


def test_a_side_branch_has_its_own_half_alone_in_series():
    plain = multi.cylinders(**TREE)
    made = multi.cylinders(**TREE, side=[3, 6])
    want = plain["g_ax"].copy()
    want[[1, 4]] = 1 / halves(TREE)[[2, 5]]  # the edges of parts 3 and 6
    assert np.array_equal(made["g_ax"], want)
    assert np.all(made["g_ax"][[1, 4]] > plain["g_ax"][[1, 4]])
    for key in plain:
        if key != "g_ax":
            assert np.array_equal(plain[key], made[key])
    # and it is the one correction: _cable has no formula of its own
    parts = test_cable.cell(9, site={"at": 2})[0]
    values = {"Ra": test_cable.RA, "cm": 1.0, "gbar_lk": 5e-4}
    side = [i + 1 for i in parts["side"]]
    names = ("parents", "L", "diam")
    direct = multi.cylinders(
        **{k: parts[k] for k in names}, **values, side=side
    )
    assert side == [10]
    assert np.array_equal(
        _cable.cylinders(parts, **values)["g_ax"], direct["g_ax"]
    )


def errors(side):
    """Of the attenuation to the axon's end, the cylinder in 9, 27 and 81
    parts; the axon is on the part whose middle is at 400/3 um.
    """
    d, lam = test_cable.D, test_cable.length_constant
    place, found = 400.0 / 3.0, []
    load = test_cable.endless(1.0) * math.tanh(100.0 / lam(1.0))
    rest = math.tanh((test_cable.LEN / 2 - place) / lam(d))
    x = place / lam(d)
    want = 1.0 / (
        math.cosh(x) + (rest + load / test_cable.endless(d)) * math.sinh(x)
    )
    want /= math.cosh(100.0 / lam(1.0))
    for n, k in zip(test_cable.COUNTS, (2, 6, 18), strict=True):
        h = test_cable.LEN / n
        m = n // 2  # parts of each dendrite; then the axon's n
        parents = [1, *range(2, m + 1), 1, *range(m + 2, 2 * m + 1)]
        parents += [1 + k, *range(2 * m + 2, 2 * m + n + 1)]
        made = multi.cylinders(
            parents=parents,
            L=[h] * (2 * m + 1) + [100.0 / n] * n,
            diam=[d] * (2 * m + 1) + [1.0] * n,
            Ra=test_cable.RA,
            cm=test_cable.CM,
            gbar_lk=test_cable.GM,
            side=[2 * m + 2] if side else (),
        )
        roles = ["soma"] + ["dendrite"] * (2 * m) + ["axon"] * n
        v = test_cable.steady(multi.tree(roles=roles, **made))
        found.append(v[-1] / v[0] / want - 1.0)
    return np.array(found)


def test_with_side_a_branch_in_the_middle_has_the_order_two():
    exact, plain = errors(True), errors(False)
    print(exact, plain, test_cable.orders(exact), test_cable.orders(plain))
    assert np.all(np.abs(test_cable.orders(exact) - 2.0) < 0.15)
    assert np.all(np.abs(test_cable.orders(plain) - 1.0) < 0.2)
    assert abs(exact[-1]) < 1e-4 < 1e-3 < abs(plain[-1])


@pytest.mark.parametrize(
    "side", [[1], [7], [0], [3, 3], [2.5], [[3]], 3, [math.nan]]
)
def test_a_side_that_names_no_part_after_the_soma_once_is_refused(side):
    said = "side must name parts after the soma, 2..6, each once, got"
    with pytest.raises(ValueError, match=re.escape(said)):
        multi.cylinders(**TREE, side=side)
    for unplain in (None, "3", [True]):
        with pytest.raises(TypeError, match="side"):
            multi.cylinders(**TREE, side=unplain)
