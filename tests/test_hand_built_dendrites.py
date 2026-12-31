"""Cells built by hand find their dendrites by role, not by number (#648).

Some code found the dendrites by the default chain's numbers (compartment
46 and up). A Morphology built by hand with another number of compartments
then got wrong values without an error. The cells here are with_dendrites()
with one compartment in each dendrite, cut short, made longer or numbered
in another order.
"""

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, constants as C, multi

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
FIELDS = ("sa", "cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk")
BUILT = multi.with_dendrites(n_seg=1)  # lateral 46, medial 47


def renumbered(order):
    """BUILT's compartments `order` (0-based, soma first) as a cell.

    Each axon compartment hangs on the axon compartment before it in
    `order`, each dendrite on the soma. An internode and a node may be
    named more than once, for a longer axon: BUILT's are all alike.
    """
    order = np.asarray(order)
    parents, g_ax = [], []
    last, last_old = 1, 0  # the axon so far: its end, and what that is
    for number, old in enumerate(order.tolist()[1:], start=2):
        if old >= 45:  # a dendrite
            parents.append(1)
            g_ax.append(BUILT.g_ax[old - 1])
            continue
        parents.append(last)
        # BUILT's edge 4 is one from a node to the next internode
        g_ax.append(BUILT.g_ax[old - 1 if last_old == old - 1 else 4])
        last, last_old = number, old
    return multi.tree(
        roles=["soma"]
        + ["dendrite" if old >= 45 else "axon" for old in order[1:]],
        parents=parents,
        g_ax=g_ax,
        labels=[BUILT.labels[old] for old in order],
        **{name: getattr(BUILT, name)[order] for name in FIELDS},
    )


ORDER = np.r_[0:3, 45, 3:45, 46]  # the lateral dendrite as compartment 4
OTHER_ORDER = renumbered(ORDER)
SHORT = renumbered(np.r_[0:5, 45, 46])  # dendrites 6 and 7
LONG = renumbered(np.r_[0:3, np.tile([3, 4], 43), 45, 46])  # dendrites 90, 91


def refusal(call):
    with pytest.raises(ValueError) as caught:
        call()
    return str(caught.value)


def test_the_cells_are_what_they_are_meant_to_be():
    assert renumbered(np.arange(47)) == BUILT
    assert (SHORT.n, SHORT.lateral.tolist(), SHORT.medial.tolist()) == (
        7,
        [6],
        [7],
    )
    assert (LONG.n, LONG.lateral.tolist(), LONG.medial.tolist()) == (
        91,
        [90],
        [91],
    )
    assert OTHER_ORDER.lateral.tolist() == [4]
    assert OTHER_ORDER.medial.tolist() == [47]


# --- KLT and KHT scaling -----------------------------------------------------

SCALES = {"dendrite_klt_scale": 2.0, "dendrite_kht_scale": 2.0}


@pytest.mark.parametrize("morph", [SHORT, LONG, OTHER_ORDER, BUILT])
def test_the_dendrite_scales_change_the_dendrites_and_nothing_else(morph):
    plain = multi.membrane(-68.0, morph=morph)
    scaled = multi.membrane(-68.0, morph=morph, **SCALES)
    dendrites = multi.compartments(morph, "dendrite") - 1
    assert dendrites.size == 2
    rest = np.setdiff1d(np.arange(morph.n), dendrites)
    assert np.array_equal(scaled.g_klt[dendrites], 2.0 * plain.g_klt[dendrites])
    assert np.array_equal(scaled.g_kht[dendrites], [2.0 * C.G_KHT[0]] * 2)
    assert np.array_equal(scaled.g_klt[rest], plain.g_klt[rest])
    assert np.array_equal(scaled.g_kht[rest], plain.g_kht[rest])


def test_another_order_has_the_membrane_of_the_default_order():
    settings = {**SCALES, "rebalance_rest": True}
    default = multi.membrane(-68.0, morph=BUILT, **settings)
    other = multi.membrane(-68.0, morph=OTHER_ORDER, **settings)
    for name in ("cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk"):
        assert np.array_equal(
            getattr(other, name), getattr(default, name)[ORDER]
        ), name
    np.testing.assert_allclose(other.vlk, default.vlk[ORDER], rtol=1e-13)


def test_another_order_runs_as_the_default_order():
    settings = {**SCALES, "rebalance_rest": True}
    # an EPSG into the lateral dendrite, read at the soma and at node 3
    run = ("EPSG", 1.0, 2.0, 150.0, 6.0)
    t, x = msoaxon.run(
        Multi(node=3, morph=BUILT, membrane=settings), *run, input_node=46
    )
    t2, x2 = msoaxon.run(
        Multi(node=3, morph=OTHER_ORDER, membrane=settings),
        *run,
        input_node=4,
    )
    assert x[:, 0].max() - x[0, 0] > 5.0  # an EPSP of some size [mV]
    for old, new in ((0, 0), (2, 2), (45, 3), (46, 46)):
        again = np.interp(t, t2, x2[:, new])
        assert np.abs(again - x[:, old]).max() < 1e-3, (old, new)
