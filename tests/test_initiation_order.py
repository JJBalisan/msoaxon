"""The order of an axon is that of its connections, not its numbers (#666).

initiation read the axon's compartments in the order of their numbers:
the last node was the one with the largest number, node 1 the one with
the smallest. A chain numbered from its far end was then read the wrong
way round. The cells here are the default chain, numbered in other
orders, and the same chain with a side branch.
"""

import dataclasses
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, initiation, multi

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
FIELDS = ("sa", "cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk")
N = multi.LUMPED.n
FORWARD = np.arange(N)
BACKWARD = np.r_[0, N - 1 : 0 : -1]  # the last node is compartment 2
MIXED = np.r_[0, 1 + np.random.default_rng(666).permutation(N - 1)]
ORDERS = {"backward": BACKWARD, "mixed": MIXED}
SLOW = multi.with_axon(internode_length=150)  # the default lead is short
# Sustained input that starts spikes in the AIS and at nodes 1 and 2.
# How far the sites are from tipping: a cell in another order takes other
# solver steps, and its rises then differ by up to 4e-5 ms as observed
# (backward and mixed). The site of each of the 10 spikes leads the next
# compartment by 3.3e-3 ms or more, 80 times that. SAME_TIME is between.
SAME_TIME = 5e-4  # ms
MIXED_STARTS = {"freq": 450.0, "g_e": 2e7, "t_end": 60.0}
STEP = ("step", 1.0, 2.0, 6000.0, 6.0)


def renumbered(order, morph=multi.LUMPED, branch=(), labels=None):
    """A chain's compartments `order` (0-based, soma first) as a cell.

    Each compartment hangs on the one that it hangs on in `morph`,
    whatever number that has now. `branch` is compartments of `morph`
    once more, as a side branch at the end of the cell's numbers: its
    first hangs on the compartment that comes before it in `morph`.
    `labels` are the branch's; None is those of its compartments.
    """
    order = np.asarray(order)
    new = {int(old): number for number, old in enumerate(order, start=1)}
    old = [*order.tolist(), *branch]
    parents = [new[o - 1] for o in order.tolist()[1:]]
    if branch:
        parents += [new[branch[0] - 1], *range(len(order) + 1, len(old))]
    names = [morph.labels[o] for o in old]
    if labels is not None:
        names[len(order) :] = labels
    return multi.tree(
        roles=["soma"] + ["axon"] * (len(old) - 1),
        parents=parents,
        g_ax=[morph.g_ax[o - 1] for o in old[1:]],
        labels=names,
        **{name: getattr(morph, name)[old] for name in FIELDS},
    )


def read(morph, order, lead=initiation.LEAD):
    """Returns a run's (sites, times, every time), in morph's numbers."""
    cell = Multi(node=2, morph=renumbered(order, morph))
    syn = msoaxon.SynParams(t_end=60.0, syn_freq=450.0, gE=2e7)
    t, x = msoaxon.run(cell, "Synaptic", 5.0, 60.0, 0.0, 60.0, syn=syn)
    spikes = initiation.spike_sites(t, x, cell.morph, lead=lead)
    return (
        [int(order[s.compartment - 1]) for s in spikes],
        np.array([s.time for s in spikes]),
        np.array([s.times[np.argsort(order)] for s in spikes]),
    )


def fractions(morph, order, **settings):
    """Returns initiation_fractions' result and its warnings' texts."""
    cell = Multi(node=2, morph=renumbered(order, morph))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", msoaxon.ShortLeadWarning)
        result = initiation.initiation_fractions(cell, **settings)
    return result, [
        str(w.message) for w in caught if w.category is msoaxon.ShortLeadWarning
    ]


def test_the_cells_are_what_they_are_meant_to_be():
    assert renumbered(FORWARD) == multi.LUMPED
    back = renumbered(BACKWARD)
    assert back.labels[1] == "node" and back.labels[-1] == "AIS"
    assert sorted(MIXED.tolist()) == FORWARD.tolist()
    assert not np.array_equal(MIXED, FORWARD)


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS)
def test_a_chain_in_another_order_has_the_spikes_of_the_forward_one(order):
    sites, times, every = read(multi.LUMPED, FORWARD)
    # 0-based: 1 and 2 are the AIS, 4 is node 1 and 6 is node 2
    assert {1, 2} & set(sites) and {4, 6} & set(sites)
    assert len(sites) >= 5
    other_sites, other_times, other_every = read(multi.LUMPED, order)
    assert other_sites == sites
    assert np.abs(other_times - times).max() < SAME_TIME
    both = np.isfinite(every)
    assert np.array_equal(np.isfinite(other_every), both)
    assert np.abs(other_every[both] - every[both]).max() < SAME_TIME


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS)
def test_a_chain_in_another_order_has_the_fractions_of_the_forward_one(order):
    forward, texts = fractions(multi.LUMPED, FORWARD, **MIXED_STARTS)
    assert forward.n_spikes >= 5
    assert 0 < forward.ais < 1 and 0 < forward.distal < 1
    assert fractions(multi.LUMPED, order, **MIXED_STARTS) == (forward, texts)


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS)
def test_a_short_lead_is_told_in_another_order_as_in_the_forward_one(order):
    # The doubts go by the compartments up and down the axon of a site.
    # Far from tipping: leads of 0.3 to 0.5 ms give these fractions and
    # this warning, and 1.495 to 1.505 ms those of 1.5 ms (the default
    # lead, 0.6 ms, is 0.0006 ms from a change and is not used here).
    forward, texts = fractions(SLOW, FORWARD, lead=0.45)
    assert forward.n_spikes == 25 and forward.other == 1.0
    assert len(texts) == 1 and "lead=0.45 ms" in texts[0]
    assert fractions(SLOW, order, lead=0.45) == (forward, texts)
    longer = fractions(SLOW, FORWARD, lead=1.5)
    assert longer == (msoaxon.Fractions(25, 1.0, 0.0, 0.0, 0.0), [])
    assert fractions(SLOW, order, lead=1.5) == longer


def test_the_reference_is_the_last_node_along_the_axon():
    # given as a number, the last node is the default in each order
    cell = Multi(node=2, morph=renumbered(BACKWARD))
    t, x = msoaxon.run(cell, *STEP)
    default = initiation.spike_sites(t, x, cell.morph)
    assert len(default) == 1
    assert cell.morph.labels[default[0].compartment - 1] == "AIS"
    named = initiation.spike_sites(t, x, cell.morph, reference=2)
    assert named[0].compartment == default[0].compartment
    assert named[0].time == default[0].time


# --- a branched axon ---------------------------------------------------------

# node 2's internode and node once more, as a side branch on node 1
BRANCH = (5, 6)
BRANCHED = renumbered(FORWARD, branch=BRANCH)
OWN_LABELS = renumbered(
    FORWARD, branch=BRANCH, labels=("internode", "branch node")
)
REFUSAL = (
    "the order along the axon is not defined: the compartments labelled "
    '"AIS" or "node" are on more than one branch (compartment 47 is not '
    "on the way from the soma to compartment 45). A spike is read along "
    "one path: give spike_sites a `reference`, the end of the branch to "
    "read, or give the compartments of the other branches labels of their "
    'own, such as "branch node"'
)


def refusal(call):
    with pytest.raises(ValueError) as caught:
        call()
    return str(caught.value)


def test_the_branched_cell_is_what_it_is_meant_to_be():
    assert BRANCHED.n == 47
    assert BRANCHED.labels[45:] == ("internode", "node")
    assert BRANCHED.parent[-2:].tolist() == [4, 45]  # on node 1, 0-based
    assert OWN_LABELS.labels[45:] == ("internode", "branch node")


def test_a_branched_axon_with_no_reference_is_refused_by_spike_sites():
    # with a reference it is read along the way to it (#640): below
    t, x = msoaxon.run(Multi(node=3, morph=BRANCHED), *STEP)
    assert refusal(lambda: initiation.spike_sites(t, x, BRANCHED)) == REFUSAL


def test_a_branched_axon_is_sorted_by_site_fractions():
    # no refusal since #640: a node is numbered along its own way
    spike = msoaxon.Spike(3, 1.0, np.zeros(47))
    assert initiation.site_fractions([spike], BRANCHED).ais == 1.0


def test_a_branched_axon_is_refused_by_initiation_fractions():
    cell = Multi(node=3, morph=BRANCHED)
    assert (
        refusal(lambda: initiation.initiation_fractions(cell, t_end=20.0))
        == REFUSAL
    )


def test_a_branch_with_labels_of_its_own_leaves_one_path_to_read():
    # the branch's node is no site: the main axon is read as without it
    t, x = msoaxon.run(Multi(node=3, morph=OWN_LABELS), *STEP)
    spikes = initiation.spike_sites(t, x, OWN_LABELS)
    assert [s.compartment for s in spikes] == [3]
    assert initiation.site_fractions(spikes, OWN_LABELS).ais == 1.0
    # and the branch may be the path that is read
    side = initiation.spike_sites(
        t, x, OWN_LABELS, labels=("AIS", "branch node"), reference=47
    )
    assert [s.compartment for s in side] == [3]
    fractions = initiation.initiation_fractions(
        Multi(node=3, morph=OWN_LABELS), t_end=30.0
    )
    assert fractions.n_spikes >= 2


def test_a_dendrite_labelled_as_a_node_is_a_branch():
    built = multi.with_dendrites(n_seg=1)
    morph = multi.tree(
        roles=["soma"] + ["axon"] * 44 + ["dendrite"] * 2,
        parents=(built.parent + 1).tolist(),
        g_ax=built.g_ax,
        labels=(*built.labels[:45], "node", "node"),
        **{name: getattr(built, name) for name in FIELDS},
    )
    t, x = msoaxon.run(Multi(node=3, morph=built), *STEP)
    assert "more than one branch" in refusal(
        lambda: initiation.spike_sites(t, x, morph)
    )
    # read to the end of the axon, the dendrites are left out (#640)
    read = initiation.spike_sites(t, x, morph, reference=45)
    plain = initiation.spike_sites(t, x, built)
    assert [(s.compartment, s.time) for s in read] == [
        (s.compartment, s.time) for s in plain
    ]
    assert len(plain) == 1


# --- after the review e648 ---------------------------------------------------


def test_an_ais_on_two_branches_is_refused_where_no_reference_is():
    # one more AIS compartment, as a side branch on the soma
    morph = renumbered(FORWARD, branch=(1,))
    assert morph.labels[45] == "AIS" and morph.parent[44] == 0
    text = REFUSAL.replace("compartment 47", "compartment 46")
    t, x = msoaxon.run(Multi(node=3, morph=morph), *STEP)
    for call in (
        lambda: initiation.spike_sites(t, x, morph),
        lambda: initiation.initiation_fractions(
            Multi(node=3, morph=morph), t_end=20.0
        ),
    ):
        assert refusal(call) == text


@pytest.mark.parametrize("order", ORDERS.values(), ids=ORDERS)
def test_a_lead_that_the_ais_tells_is_told_in_another_order(order):
    # The warning of this read comes from _ais_led alone (its comment
    # in initiation.py): the AIS leads a spike that is named at node 1.
    # Steady for leads of 0.55 to 0.605 ms, 0.02 ms or more either side.
    case = {"freq": 600.0, "g_e": 3e7, "lead": 0.58}
    forward, texts = fractions(multi.LUMPED, FORWARD, **case)
    assert forward == msoaxon.Fractions(4, 0.25, 0.25, 0.25, 0.25)
    assert len(texts) == 1 and "lead=0.58 ms" in texts[0]
    assert fractions(multi.LUMPED, order, **case) == (forward, texts)


@pytest.mark.parametrize("order", [FORWARD, BACKWARD, MIXED])
def test_of_two_sites_that_rise_together_the_one_nearer_the_soma_wins(order):
    # a run made by hand: each site rises 0.02 ms after the one before
    # it along the axon, but the two AIS compartments rise together
    t = np.linspace(0.0, 6.0, 6001)
    x = np.full((t.size, N), -60.0)
    x[:, 0] += 10.0 / (1.0 + np.exp(-(t - 2.0) / 0.3))  # the soma: slow
    for number, old in enumerate(order.tolist()):
        if multi.LUMPED.labels[old] in initiation.SITE_LABELS:
            rank = (old + 1) // 2  # AIS 1, 1; node k: k + 1
            start = 3.0 + 0.02 * (rank - 1)
            x[:, number] += 100.0 / (1.0 + np.exp(-(t - start) / 0.05))
    morph = renumbered(order)
    spikes = initiation.spike_sites(t, x, morph)
    assert len(spikes) == 1
    assert int(order[spikes[0].compartment - 1]) == 1  # the first AIS
    both = np.flatnonzero(np.isin(order, (1, 2)))
    assert spikes[0].times[both[0]] == spikes[0].times[both[1]]  # a tie


LABELS_TEXT = (
    "morph has 51 labels for its 47 compartments: each compartment has one"
)


def too_many_labels():
    morph = multi.with_dendrites(n_seg=1)
    return dataclasses.replace(morph, labels=("soma",) + ("node",) * 50)


def test_labels_of_the_wrong_number_are_refused_in_plain_words():
    morph = too_many_labels()
    assert refusal(lambda: initiation.site_fractions([], morph)) == LABELS_TEXT
    assert (
        refusal(
            lambda: initiation.initiation_fractions(
                Multi(node=3, morph=morph), t_end=20.0
            )
        )
        == LABELS_TEXT
    )


# --- a branched axon is read along the way to the reference (#640) -----------

MAIN_END, SIDE_END = 45, 47  # 1-indexed: the last node of each branch
BEFORE_THE_FORK = (
    "reference 5 is before a fork of the axon: beyond it, the compartments "
    'labelled "AIS" or "node" are on more than one branch (compartment 47 '
    "is not on the way from the soma to compartment 45). Give a "
    "`reference` beyond the fork, at the end of the branch to read"
)
OFF_THE_WAY = (
    'no compartment labelled "branch node" is on the way from the soma to '
    "reference 45, or beyond it (compartment 47 is on another branch). To "
    "read it, give a `reference` at it or beyond it"
)


def made_by_hand(order=FORWARD, first=6):
    """A run of BRANCHED in another order, and where its spike starts.

    Each site rises 0.01 or 0.02 ms after the one before it. But
    node 2 of the main axon (compartment 6 of the forward cell, 0-based)
    rises first of all, 0.1 ms before the AIS: no real cell does that,
    and so the two branches are told apart. Read to the end of the main
    axon the spike starts there; read to the end of the side branch it
    starts in the first AIS compartment, 0.06 ms before the branch's node.
    """
    t = np.linspace(0.0, 6.0, 6001)
    x = np.full((t.size, 47), -60.0)
    x[:, 0] += 10.0 / (1.0 + np.exp(-(t - 2.0) / 0.3))  # the soma: slow
    starts = {1: 3.0, 2: 3.02, 4: 3.04, 6: 2.9}
    starts.update({old: 3.06 + 0.01 * (old - 8) for old in range(8, 45, 2)})
    starts.update({6: 3.05, first: 2.9})  # `first` rises first instead
    new = {int(old): number for number, old in enumerate(order)}
    new[46] = 46  # the branch's node keeps its number in each order
    starts[46] = 3.06
    for old, start in starts.items():
        x[:, new[old]] += 100.0 / (1.0 + np.exp(-(t - start) / 0.05))
    return t, x, {number + 1: old for old, number in new.items()}


@pytest.mark.parametrize("order", [FORWARD, BACKWARD, MIXED])
def test_a_branched_axon_is_read_along_the_way_to_the_reference(order):
    morph = renumbered(order, branch=BRANCH)
    t, x, old = made_by_hand(order)
    ends = {o: number for number, o in old.items() if o in (44, 46)}
    main = initiation.spike_sites(t, x, morph, reference=ends[44])
    side = initiation.spike_sites(t, x, morph, reference=ends[46])
    assert [old[s.compartment] for s in main] == [6]
    # node 2 of the main axon is off the way to the side branch's end:
    # it is left out, though it rises first, and it keeps its time
    assert [old[s.compartment] for s in side] == [1]
    first = main[0].compartment - 1
    assert side[0].times[first] == main[0].times[first] < side[0].time


def test_the_main_axon_is_read_as_if_the_branch_had_labels_of_its_own():
    cell = Multi(node=2, morph=BRANCHED)
    syn = msoaxon.SynParams(t_end=60.0, syn_freq=450.0, gE=2e7)
    t, x = msoaxon.run(cell, "Synaptic", 5.0, 60.0, 0.0, 60.0, syn=syn)
    read = initiation.spike_sites(t, x, BRANCHED, reference=MAIN_END)
    plain = initiation.spike_sites(t, x, OWN_LABELS)
    assert len(plain) >= 5 and len({s.compartment for s in plain}) >= 2
    assert [(s.compartment, s.time) for s in read] == [
        (s.compartment, s.time) for s in plain
    ]
    # and the side branch as if the main axon beyond the fork had
    main_node = tuple(
        "main node" if name == "node" and 5 < c < 45 else name
        for c, name in enumerate(BRANCHED.labels)
    )
    other = dataclasses.replace(BRANCHED, labels=main_node)
    read = initiation.spike_sites(t, x, BRANCHED, reference=SIDE_END)
    plain = initiation.spike_sites(t, x, other)
    assert len(plain) >= 5
    assert [(s.compartment, s.time) for s in read] == [
        (s.compartment, s.time) for s in plain
    ]
    assert {s.compartment for s in read} <= {2, 3, 5, 47}


def test_the_sites_beyond_a_reference_past_the_fork_are_read():
    # node 5 of the main axon (compartment 13) rises first, 0.16 ms
    # before node 3, the reference: it is beyond the reference and in
    # line with it, and so it is read, as on an axon with no branch
    t, x, _ = made_by_hand(first=12)
    spikes = initiation.spike_sites(t, x, BRANCHED, reference=9)
    assert [s.compartment for s in spikes] == [13]
    assert spikes[0].times[8] - spikes[0].time == pytest.approx(0.16, abs=1e-3)


@pytest.mark.parametrize("reference", [1, 3, 5])
def test_a_reference_before_the_fork_is_refused(reference):
    t, x, _ = made_by_hand()
    text = refusal(
        lambda: initiation.spike_sites(t, x, BRANCHED, reference=reference)
    )
    assert text == BEFORE_THE_FORK.replace(
        "reference 5", f"reference {reference}"
    )


def test_a_reference_out_of_range_is_told_as_such_on_a_branched_axon():
    t, x, _ = made_by_hand()
    for reference in (0, 48):
        assert (
            refusal(
                lambda r=reference: initiation.spike_sites(
                    t, x, BRANCHED, reference=r
                )
            )
            == f"reference must be 1..47, got {reference} "
            "(reference of spike_sites())"
        )


def test_a_named_label_that_is_off_the_way_is_refused():
    t, x, _ = made_by_hand()
    names = ("node", "branch node")
    assert (
        refusal(
            lambda: initiation.spike_sites(
                t, x, OWN_LABELS, labels=names, reference=MAIN_END
            )
        )
        == OFF_THE_WAY
    )
    # with a reference beyond it, it is read: node 1 leads the branch
    side = initiation.spike_sites(
        t, x, OWN_LABELS, labels=names, reference=SIDE_END
    )
    assert [s.compartment for s in side] == [5]


def test_a_node_has_its_number_along_its_own_way_from_the_soma():
    # 3 the AIS, 5 node 1, 7 and 47 node 2 of either branch, 9 node 3
    spikes = [msoaxon.Spike(c, 1.0, np.zeros(47)) for c in (3, 5, 7, 47, 9)]
    assert initiation.site_fractions(spikes, BRANCHED) == msoaxon.Fractions(
        5, 0.2, 0.2, 0.4, 0.2
    )
    for order in (BACKWARD, MIXED):
        morph = renumbered(order, branch=BRANCH)
        new = {int(o) + 1: number + 1 for number, o in enumerate(order)}
        new[47] = 47
        moved = [
            msoaxon.Spike(new[s.compartment], 1.0, s.times) for s in spikes
        ]
        assert initiation.site_fractions(moved, morph) == msoaxon.Fractions(
            5, 0.2, 0.2, 0.4, 0.2
        )


@pytest.mark.parametrize("order", [FORWARD, BACKWARD, MIXED])
def test_of_two_sites_that_tie_on_a_branch_the_nearer_one_wins(order):
    t, x, old = made_by_hand(order)
    new = {o: number for number, o in old.items()}
    x[:, new[2] - 1] = x[:, new[1] - 1]  # the two AIS compartments
    morph = renumbered(order, branch=BRANCH)
    side = initiation.spike_sites(t, x, morph, reference=new[46])
    assert [old[s.compartment] for s in side] == [1]
    assert side[0].times[new[1] - 1] == side[0].times[new[2] - 1]  # a tie


def test_a_node_that_is_not_joined_to_the_soma_is_refused():
    # no builder makes such a cell: the last edge is taken away by hand
    built = multi.with_dendrites(n_seg=1)
    morph = dataclasses.replace(
        built,
        parent=built.parent[:-1],
        child=built.child[:-1],
        g_ax=built.g_ax[:-1],
        labels=(*built.labels[:-1], "node"),
    )
    spike = msoaxon.Spike(5, 1.0, np.zeros(47))
    assert refusal(lambda: initiation.site_fractions([spike], morph)) == (
        "compartment 47 is not joined to the soma: its place along the axon "
        "is not defined"
    )
