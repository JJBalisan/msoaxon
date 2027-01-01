"""Cells built by hand find their dendrites by role, not by number (#648).

Some code found the dendrites by the default chain's numbers (compartment
46 and up). A Morphology built by hand with another number of compartments
then got wrong values without an error. The cells here are with_dendrites()
with one compartment in each dendrite, cut short, made longer or numbered
in another order.
"""

import dataclasses

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, constants as C, initiation, multi, plotting, spiking

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
FIELDS = ("sa", "cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk")
BUILT = multi.with_dendrites(n_seg=1)  # lateral 46, medial 47
HILLOCK = multi.with_axon(ais_start=4.0)  # 46 compartments, no dendrite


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


# --- h-current activation ----------------------------------------------------

# the axon's own h curve (#246), at a rest that is an exact steady state
CURVE = {"ih_axon_curve": (-95.0, 9.0), "rebalance_rest": True}


def h_gate(morph):
    """The h activation that a membrane starts each compartment with."""
    return multi.membrane(-68.0, morph=morph, **CURVE).y0_gates[5]


@pytest.mark.parametrize("morph", [SHORT, LONG, BUILT, HILLOCK, multi.LUMPED])
def test_the_axon_s_h_curve_is_for_the_axon_whatever_its_length(morph):
    a = h_gate(morph)
    soma, axon = a[0], a[1]
    assert abs(soma - axon) > 0.1  # the two curves differ at rest
    for number in multi.compartments(morph, "axon"):
        assert a[number - 1] == axon, number
    for number in multi.compartments(morph, "dendrite"):
        assert a[number - 1] == soma, number


def test_the_last_node_of_a_cell_with_a_hillock_has_the_axon_s_curve():
    # with_axon(ais_start > 0) has 46 compartments. Before #648 its last
    # node had the soma's curve, 0.2244 at rest: the owner took the fix.
    a = h_gate(HILLOCK)
    # the curve (-95, 9) at the axon's rest, -68 mV: 1 / (1 + e^3)
    assert a[45] == a[1] == pytest.approx(1 / (1 + np.exp(3.0)), abs=1e-12)
    assert a[0] == pytest.approx(0.22443599, abs=1e-8)


@pytest.mark.parametrize("morph", [SHORT, LONG, HILLOCK])
def test_a_run_holds_each_compartment_at_the_rest_of_its_own_curve(morph):
    # the equations take the axon's curve for the same compartments as the
    # membrane: where they did not, the h gate would leave its rest
    n = morph.n
    cell = Multi(node=3, morph=morph, membrane=CURVE)
    _, x = msoaxon.run(cell, "step", 1.0, 2.0, 1e-6, 40.0)
    a = x[:, 6 * n : 7 * n]
    assert np.array_equal(a[0], h_gate(morph))
    assert np.abs(a - a[0]).max() < 1e-6


def test_the_axon_s_h_curve_needs_an_axon_in_one_run_of_numbers():
    assert refusal(
        lambda: multi.membrane(-68.0, morph=OTHER_ORDER, **CURVE)
    ) == (
        "ih_axon_curve needs a cell whose axon is compartments 2 to k with "
        "every dendrite after them: this cell's dendrites are compartments "
        "4, 47 and its axon ends at 46. Number the dendrites last "
        "(ih_axon_curve of membrane())"
    )
    # without the axon's own curve the order does not matter
    assert multi.membrane(-68.0, morph=OTHER_ORDER, rebalance_rest=True)


# --- spiking.py and plotting.py: the default layout only ---------------------

STEP = ("step", 1.0, 2.0, 4000.0, 3.0)
GRAPH = {"node": 3, "tEnd": 3.0, "start": 1.0}
MULTI_GRAPHS = ("Contour", "MultiCompartment", "ModelComparison")
MULTI_GRAPHS += ("NodeComparison", "Multigraph")


def test_spiking_refuses_a_run_of_a_shorter_cell():
    _, x = msoaxon.run(Multi(node=3, morph=SHORT), *STEP)
    assert x.shape[1] == 49  # 7 voltages and 42 gates
    assert refusal(lambda: spiking.spiking(x, 10.0, "multi")) == (
        "x has 49 columns, which is no run of the default layout: that "
        "has 45 columns for its voltages alone, or 7, 8 or 9 for each of "
        "45 compartments and more with the gates. The first 45 columns are "
        "read as the voltages of the "
        "default chain, and of a shorter cell some would be gates"
    )


@pytest.mark.parametrize("columns", [46, 100, 314])
def test_spiking_refuses_what_may_hold_gates_in_its_first_45_columns(columns):
    text = refusal(
        lambda: spiking.spiking(np.zeros((4, columns)), 10.0, "Mult")
    )
    assert text.startswith(f"x has {columns} columns, which is no run of")


@pytest.mark.parametrize("morph", [None, HILLOCK, BUILT])
def test_spiking_takes_a_run_of_45_compartments_and_more(morph):
    _, x = msoaxon.run(Multi(node=3, morph=morph), *STEP)
    assert spiking.spiking(x, 10.0, "multi").shape == (len(x), 45)
    assert spiking.spiking(x[:, :45], 10.0, "multi").shape == (len(x), 45)


@pytest.mark.parametrize("kind", MULTI_GRAPHS)
def test_graphing_refuses_a_run_of_a_shorter_cell(kind):
    t, y = msoaxon.run(Multi(node=3, morph=SHORT), *STEP)
    t2, x = msoaxon.run(msoaxon.Two(node=3), *STEP)
    text = refusal(
        lambda: plotting.graphing({**GRAPH, "Type": kind}, t, y, t2, x, t2, x)
    )
    assert text.startswith("y has 49 columns, which is no run of the default")


def test_the_event_window_refuses_a_run_of_a_shorter_cell():
    t, y = msoaxon.run(Multi(node=3, morph=SHORT), *STEP)
    graph = {**GRAPH, "Type": "Contour"}
    text = refusal(
        lambda: plotting.graph_window(graph, t, y, None, None, "event")
    )
    assert text.startswith("y has 49 columns, which is no run of the default")
    # a window that was given is not read from the run
    assert plotting.graph_window(graph, t, y, None, None, (0.0, 2.0)) == (
        0.0,
        2.0,
    )


def test_a_two_compartment_graph_is_no_run_of_the_default_layout():
    t2, x = msoaxon.run(msoaxon.Two(node=3), *STEP)
    for kind in ("TwoCompartment", "ModelComparison2"):
        fig = plotting.graphing({**GRAPH, "Type": kind}, t2, x, t2, x, t2, x)
        plotting.plt.close(fig)


# --- initiation.py: spikes of another cell -----------------------------------


def test_site_fractions_refuses_the_spikes_of_another_cell():
    t, x = msoaxon.run(Multi(node=4, morph=HILLOCK), "step", 1.0, 2.0, 6e3, 6.0)
    spikes = initiation.spike_sites(t, x, HILLOCK)
    assert len(spikes) == 1
    assert spikes[0].times.shape == (46,)
    assert refusal(lambda: initiation.site_fractions(spikes)) == (
        "spikes[0] is of a run of a cell of 46 compartments, and morph has "
        "45: pass the morph that the run used (spikes of site_fractions())"
    )
    assert initiation.site_fractions(spikes, HILLOCK).n_spikes == 1


@pytest.mark.parametrize("morph", [SHORT, BUILT])
def test_site_fractions_names_the_number_of_the_given_morph(morph):
    spike = initiation.Spike(3, 1.0, np.full(45, 1.0))
    text = refusal(lambda: initiation.site_fractions([spike], morph))
    assert f"of 45 compartments, and morph has {morph.n}" in text


def test_site_fractions_takes_the_spikes_of_its_own_cell():
    spike = initiation.Spike(3, 1.0, np.full(45, 1.0))
    assert initiation.site_fractions([spike]).ais == 1.0
    assert initiation.site_fractions([]).n_spikes == 0


# --- Morphology: dendrites that the cell does not have -----------------------

FIVE = renumbered(np.arange(5))


@pytest.mark.parametrize("name", ["lateral", "medial"])
@pytest.mark.parametrize(
    ("numbers", "wrong"),
    [([0], 0), ([1], 1), ([6], 6), ([4, 9], 9), ([-2], -2)],
)
def test_a_morphology_refuses_a_dendrite_that_it_does_not_have(
    name, numbers, wrong
):
    assert refusal(
        lambda: dataclasses.replace(FIVE, **{name: np.array(numbers)})
    ) == (
        f"{name} must hold compartments of the cell after the soma, 2..5 "
        f"(1-indexed), got {wrong} ({name} of Morphology())"
    )


def test_a_morphology_takes_any_dendrite_that_it_has():
    morph = dataclasses.replace(
        FIVE, lateral=np.array([5, 2]), medial=np.array([4])
    )
    assert multi.compartments(morph, "dendrite").tolist() == [2, 4, 5]
    assert dataclasses.replace(FIVE, lateral=[3]).lateral.tolist() == [3]


def test_a_dendrite_set_behind_the_morphology_is_refused_at_its_use():
    morph = dataclasses.replace(FIVE, lateral=np.array([5]))
    object.__setattr__(morph, "lateral", np.array([9]))
    text = refusal(lambda: multi.membrane(-68.0, morph=morph))
    assert text.startswith("lateral must hold compartments of the cell")


# --- review p609: the dendrite scales ask for dendrites, not for `lateral` ---

# SHORT with both dendrites in `medial`, and SHORT's parts with no dendrite
MEDIAL_ONLY = dataclasses.replace(SHORT, lateral=None, medial=np.array([6, 7]))
EMPTY_LATERAL = dataclasses.replace(
    SHORT, lateral=np.array([], dtype=int), medial=None
)


def test_a_cell_with_medial_dendrites_only_takes_the_dendrite_scales():
    assert multi.compartments(MEDIAL_ONLY, "dendrite").tolist() == [6, 7]
    scaled = multi.membrane(-68.0, morph=MEDIAL_ONLY, **SCALES)
    same = multi.membrane(-68.0, morph=SHORT, **SCALES)
    plain = multi.membrane(-68.0, morph=MEDIAL_ONLY)
    for name in ("g_klt", "g_kht"):
        assert np.array_equal(getattr(scaled, name), getattr(same, name))
    assert np.array_equal(scaled.g_klt[5:], 2.0 * plain.g_klt[5:])
    assert np.array_equal(scaled.g_klt[:5], plain.g_klt[:5])


def test_a_run_treats_medial_dendrites_as_lateral_ones():
    run = ("EPSG", 1.0, 2.0, 150.0, 6.0)
    settings = {**SCALES, "rebalance_rest": True}
    _, x = msoaxon.run(
        Multi(node=3, morph=SHORT, membrane=settings), *run, input_node=6
    )
    _, x2 = msoaxon.run(
        Multi(node=3, morph=MEDIAL_ONLY, membrane=settings), *run, input_node=6
    )
    assert x[:, 0].max() - x[0, 0] > 5.0  # an EPSP of some size [mV]
    assert np.array_equal(x, x2)


@pytest.mark.parametrize("name", ["dendrite_klt_scale", "dendrite_kht_scale"])
@pytest.mark.parametrize("morph", [EMPTY_LATERAL, multi.LUMPED, HILLOCK])
def test_a_cell_without_dendrites_refuses_the_dendrite_scales(name, morph):
    assert multi.compartments(morph, "dendrite").size == 0
    text = refusal(lambda: multi.membrane(-68.0, morph=morph, **{name: 2.0}))
    assert text.startswith(f"{name} needs a morphology with dendrites")


# --- review p609: widths that no run of the default layout has ---------------

# a whole run has 7, 8 or 9 numbers for each compartment (the M current
# and the slow h gate add one each): of 45 compartments and more, it has
# 7 n, 8 n or 9 n columns with n >= 45


@pytest.mark.parametrize("columns", [320, 324, 328, 352, 369, 396])
def test_spiking_refuses_a_width_that_only_a_shorter_cell_has(columns):
    # 320 = 8 * 40 and 352 = 8 * 44: a cell of 40 or 44 with the M current
    text = refusal(
        lambda: spiking.spiking(np.zeros((4, columns)), 10.0, "multi")
    )
    assert text.startswith(f"x has {columns} columns, which is no run of")


@pytest.mark.parametrize("columns", [45, 315, 322, 360, 385, 405, 440, 495])
def test_spiking_takes_each_width_of_45_compartments_and_more(columns):
    x = np.zeros((4, columns))
    assert spiking.spiking(x, 10.0, "multi").shape == (4, 45)


def test_a_run_of_forty_compartments_with_the_m_current_is_refused():
    morph = renumbered(np.r_[0:3, np.tile([3, 4], 18), 3])
    assert morph.n == 40
    cell = Multi(node=3, morph=morph, membrane={"soma_m_density": 0.05})
    _, x = msoaxon.run(cell, *STEP)
    assert x.shape[1] == 320
    assert refusal(lambda: spiking.spiking(x, 10.0, "multi")).startswith(
        "x has 320 columns, which is no run of the default layout"
    )


FIVE_RUN = msoaxon.run(Multi(node=3, morph=renumbered(np.arange(5))), *STEP)


@pytest.mark.parametrize("kind", MULTI_GRAPHS)
def test_graphing_refuses_a_run_of_a_cell_of_five_compartments(kind):
    # 35 columns: 5 voltages and 30 gates, which were drawn as voltages
    t, y = FIVE_RUN
    assert y.shape[1] == 35
    t2, x = msoaxon.run(msoaxon.Two(node=3), *STEP)
    text = refusal(
        lambda: plotting.graphing({**GRAPH, "Type": kind}, t, y, t2, x, t2, x)
    )
    assert text.startswith("y has 35 columns, which is no run of the default")


@pytest.mark.parametrize("kind", MULTI_GRAPHS)
def test_the_event_window_refuses_a_run_of_five_compartments(kind):
    t, y = FIVE_RUN
    t2, x = msoaxon.run(msoaxon.Two(node=3), *STEP)
    graph = {**GRAPH, "Type": kind}
    text = refusal(lambda: plotting.graph_window(graph, t, y, t2, x, "event"))
    assert text.startswith("y has 35 columns, which is no run of the default")


# --- review p609: three messages ---------------------------------------------


def test_site_fractions_names_the_shape_of_times_that_are_no_row():
    spike = initiation.Spike(3, 1.0, np.full((1, 45), 1.0))
    assert refusal(lambda: initiation.site_fractions([spike])) == (
        "spikes[0].times must have one time for each compartment of morph, "
        "shape (45,), got shape (1, 45) (spikes of site_fractions())"
    )


def test_a_cell_of_one_compartment_has_no_place_for_a_dendrite():
    one = multi.tree(
        roles=["soma"],
        parents=[],
        g_ax=[],
        **{name: getattr(BUILT, name)[:1] for name in FIELDS},
    )
    assert refusal(lambda: dataclasses.replace(one, lateral=[1])) == (
        "lateral must hold compartments of the cell after the soma, and "
        "this cell has none, got 1 (lateral of Morphology())"
    )


def test_the_docstring_of_membrane_is_about_any_cell_with_dendrites():
    text = " ".join(multi.membrane.__doc__.split())
    assert "with_dendrites only" not in text
    assert "compartments 2 to 45" not in text
    assert "a dendrite numbered before the end of its axon" in text


# --- review p609: a hillock and dendrites ------------------------------------


def test_the_last_node_of_a_hillock_cell_with_dendrites_has_the_axon_s_curve():
    # HILLOCK and two dendrites on the soma, as compartments 47 and 48.
    # An exception for the chain with a hillock, now gone, reached this
    # cell: its last node, compartment 46, had the soma's curve.
    both = multi.tree(
        roles=["soma"] + ["axon"] * 45 + ["dendrite"] * 2,
        parents=[*range(1, 46), 1, 1],
        g_ax=np.r_[HILLOCK.g_ax, BUILT.g_ax[-2:]],
        labels=[*HILLOCK.labels, *BUILT.labels[-2:]],
        **{
            name: np.r_[getattr(HILLOCK, name), getattr(BUILT, name)[-2:]]
            for name in FIELDS
        },
    )
    assert (both.n, both.labels[1]) == (48, "hillock")
    assert multi.compartments(both, "axon").tolist() == list(range(2, 47))
    a = h_gate(both)
    assert np.all(a[1:46] == a[1])
    assert a[45] == pytest.approx(1 / (1 + np.exp(3.0)), abs=1e-12)
    assert a[46] == a[47] == a[0] != a[1]


def test_the_refusal_of_a_width_above_315_does_not_say_315_and_more():
    text = refusal(lambda: spiking.spiking(np.zeros((4, 320)), 10.0, "multi"))
    assert "315 and more" not in text
    assert "7, 8 or 9 for each of 45 compartments and more" in text
