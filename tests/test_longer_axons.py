"""Longer axons and a side branch (#640).

with_axon(n_nodes=...) gives the axon more nodes than msoAxon.m's 21. The
first nodes then give what they give today, and the conduction speed in
the middle of the axon no longer changes with the number of nodes. A side
branch is built with multi.tree() of the same compartments.

How far the numbers are from tipping is said at each test. The runs that
are compared are made on one machine; a cell of another size takes other
solver steps, which moved a node's time by 0.003 us at most as observed.
"""

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, coincidence, initiation, multi

pytestmark = pytest.mark.filterwarnings("ignore::msoaxon.NotAtRestWarning")
FIELDS = ("sa", "cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk")
PITCH = 101.0  # um from the middle of a node to that of the next
STEP = ("step", 1.0, 2.0, 6000.0, 8.0)  # one spike, started at the soma


def crossing(t, v, level=-20.0):
    """The time [ms] at which v first rises through level [mV]."""
    i = int(np.argmax(v >= level))
    assert i > 0 and v[i] >= level, "no spike"
    return t[i - 1] + (level - v[i - 1]) * (t[i] - t[i - 1]) / (v[i] - v[i - 1])


def node_times(morph, first=5, count=None):
    """When the spike passes each node [ms]: node k is compartment 3 + 2k."""
    t, x = msoaxon.run(Multi(node=3, morph=morph), *STEP)
    count = (morph.n - first) // 2 + 1 if count is None else count
    return np.array(
        [crossing(t, x[:, first - 1 + 2 * k]) for k in range(count)]
    )


def speed(times, a, b):
    """The conduction speed from node a to node b [m/s]."""
    return (b - a) * PITCH / (times[b - 1] - times[a - 1]) * 1e-3


def with_branch(axon, node, pairs):
    """`axon` with a side branch of `pairs` pairs on its node `node`.

    The recipe of docs/geometry.md: the branch is the pairs after that
    node once more, with labels of its own.
    """
    at = 3 + 2 * node  # the node's number
    copy = np.arange(at, at + 2 * pairs)  # 0-based: the pairs after it
    n = axon.n
    return multi.tree(
        roles=["soma"] + ["axon"] * (n - 1 + copy.size),
        parents=[*range(1, n), at, *range(n + 1, n + copy.size)],
        g_ax=np.r_[axon.g_ax, axon.g_ax[copy - 1]],
        labels=[*axon.labels, *("branch internode", "branch node") * pairs],
        **{f: np.r_[getattr(axon, f), getattr(axon, f)[copy]] for f in FIELDS},
    )


TIMES = {
    n: node_times(multi.with_axon(n_nodes=n)) for n in (8, 16, 21, 26, 41, 61)
}


# --- the cell ----------------------------------------------------------------


def test_the_default_number_of_nodes_is_the_default_cell_to_the_bit():
    same = multi.with_axon(n_nodes=21)
    assert same == multi.LUMPED
    assert same.key == multi.with_axon().key
    assert same.jac is multi.LUMPED.jac
    for name in (*FIELDS, "g_ax", "parent", "child"):
        assert (
            getattr(same, name).tobytes()
            == getattr(multi.LUMPED, name).tobytes()
        )


@pytest.mark.parametrize("n_nodes", [1, 8, 40, 999])
def test_a_longer_axon_is_more_of_the_same_pairs(n_nodes):
    morph = multi.with_axon(n_nodes=n_nodes)
    n = 3 + 2 * n_nodes
    assert (morph.n, len(morph.labels), morph.chain) == (n, n, True)
    assert (
        morph.labels == ("soma", "AIS", "AIS") + ("internode", "node") * n_nodes
    )
    assert morph.key != multi.LUMPED.key
    assert morph.parent.tolist() == list(range(n - 1))
    shared = min(n, 45)
    for name in FIELDS:
        got = getattr(morph, name)
        assert got.shape == (n,)
        assert np.array_equal(
            got[:shared], getattr(multi.LUMPED, name)[:shared]
        )
        assert np.array_equal(got[3::2], np.full(n_nodes, got[3]))
        assert np.array_equal(got[4::2], np.full(n_nodes, got[4]))
    assert np.array_equal(
        morph.g_ax[: shared - 1], multi.LUMPED.g_ax[: shared - 1]
    )


def test_the_other_knobs_go_with_any_number_of_nodes():
    hillock = multi.with_axon(ais_start=4.0, n_nodes=30)
    assert hillock.n == 64 and hillock.labels[1] == "hillock"
    assert hillock.labels[-1] == "node" and hillock.labels.count("node") == 30
    falling = multi.with_axon(
        n_nodes=30, internode_scale=np.linspace(1, 0.5, 30)
    )
    assert falling.sa[-2] == pytest.approx(0.5 * falling.sa[3])
    with pytest.raises(ValueError):
        multi.with_axon(n_nodes=30, internode_scale=np.ones(21))


@pytest.mark.parametrize("n_nodes", [0, -1, 1000, 2.5, None, float("nan")])
def test_a_number_of_nodes_that_is_none_is_refused(n_nodes):
    with pytest.raises(ValueError) as caught:
        multi.with_axon(n_nodes=n_nodes)
    assert str(caught.value) == (
        f"n_nodes must be a whole number from 1 to 999, got {n_nodes!r} "
        "(n_nodes of with_axon())"
    )


# --- the first nodes as today ------------------------------------------------


@pytest.mark.parametrize("n_nodes", [26, 41, 61])
def test_the_first_nodes_fire_when_they_fire_today(n_nodes):
    # observed: 0.003 us at most; allowed: 0.1 us. An axon that is too
    # short is 7.7 us away (8 nodes), 80 times the allowance
    today, longer = TIMES[21][:6], TIMES[n_nodes][:6]
    assert np.abs(longer - today).max() < 1e-4
    assert np.abs(TIMES[8][:6] - today).max() > 5e-3


@pytest.mark.parametrize("node", [3, 5, 15])
def test_the_first_nodes_have_the_thresholds_of_today(node):
    # a search ends within 1e-4 of its value; observed: 5e-6 apart
    today = coincidence.coincident_threshold(Multi(node=node))
    longer = coincidence.coincident_threshold(
        Multi(node=node, morph=multi.with_axon(n_nodes=41))
    )
    assert longer == pytest.approx(today, rel=1e-4)
    assert 30.0 < today < 70.0  # nS: found, not a limit of the search


# --- the conduction speed ----------------------------------------------------


def test_the_speed_no_longer_changes_from_26_nodes():
    # nodes 11 to 16: 4.9010 m/s with 26, 41 and 61 nodes (2e-5 apart as
    # a share; allowed 5e-4). With 21 nodes the end is felt there: 4.9076
    steady = [speed(TIMES[n], 11, 16) for n in (26, 41, 61)]
    assert max(steady) / min(steady) - 1 < 5e-4
    assert 4.85 < steady[0] < 4.95
    assert 1e-3 < speed(TIMES[21], 11, 16) / steady[0] - 1 < 2e-3
    # a closed end 0 nodes away: a third faster (6.50 m/s)
    assert speed(TIMES[16], 11, 16) > 1.25 * steady[0]


def test_the_speed_is_steady_between_the_start_and_the_end():
    local = PITCH / np.diff(TIMES[61]) * 1e-3  # from each node to the next
    middle = local[16:53]  # from node 17 to node 54
    # 4.893 to 4.903 m/s as observed: 0.2%; allowed 0.5%
    assert middle.max() / middle.min() - 1 < 5e-3
    assert local[0] > 1.3 * middle.mean()  # out of the AIS: 6.7 m/s
    assert local[-1] > 3.0 * middle.mean()  # into the closed end: 17 m/s
    assert local[-6] < 1.02 * middle.mean()  # six nodes before it: steady


# --- a side branch -----------------------------------------------------------

AXON = multi.with_axon(n_nodes=40)
BRANCHED = with_branch(AXON, node=20, pairs=20)


def test_the_branched_cell_is_what_it_is_meant_to_be():
    assert BRANCHED.n == 123 and not BRANCHED.chain
    assert BRANCHED.parent[82:85].tolist() == [42, 83, 84]  # on node 20
    assert BRANCHED.labels[83:85] == ("branch internode", "branch node")
    assert BRANCHED.labels[:83] == AXON.labels


def test_a_spike_goes_down_both_branches_alike():
    t, x = msoaxon.run(Multi(node=3, morph=BRANCHED), *STEP)
    main = np.array([crossing(t, x[:, 44 + 2 * k]) for k in range(20)])
    side = np.array([crossing(t, x[:, 84 + 2 * k]) for k in range(20)])
    # two equal branches: the same equations, so the same times
    assert np.abs(main - side).max() < 1e-9
    assert x[:, 82].max() == pytest.approx(x[:, 122].max(), abs=1e-9)
    assert x[:, 82].max() > 20.0  # mV: a full spike at each end


def test_a_branch_point_delays_the_spike_behind_it_only():
    plain = node_times(AXON)
    branched = node_times(BRANCHED, count=40)
    late = branched - plain
    assert np.abs(late[:10]).max() < 1e-4  # the first nodes: as without
    # 23 us behind the branch point as observed (node 21 on: 23.0 to 25.0)
    assert late[20:].min() > 0.015 and late[20:].max() < 0.035


def test_the_start_of_a_spike_is_read_with_a_near_reference():
    t, x = msoaxon.run(Multi(node=3, morph=BRANCHED), *STEP)
    spikes = initiation.spike_sites(t, x, BRANCHED, reference=45)
    assert [BRANCHED.labels[s.compartment - 1] for s in spikes] == ["AIS"]


def test_the_branch_is_read_with_its_label_and_its_end_as_reference():
    # docs/geometry.md: the sites are then on two branches, and those in
    # line with the reference are read (#640). The spike takes 0.81 ms
    # from the AIS to the branch's end, so the lead of 1.0 ms has 0.19 ms
    # to spare; with the default 0.6 ms node 11 is named.
    t, x = msoaxon.run(Multi(node=3, morph=BRANCHED), *STEP)
    names = ("AIS", "node", "branch node")
    end = BRANCHED.n
    spikes = initiation.spike_sites(
        t, x, BRANCHED, labels=names, reference=end, lead=1.0
    )
    assert [BRANCHED.labels[s.compartment - 1] for s in spikes] == ["AIS"]
    assert 0.7 < spikes[0].times[end - 1] - spikes[0].time < 0.9
    with pytest.raises(ValueError, match="give spike_sites a `reference`"):
        initiation.spike_sites(t, x, BRANCHED, labels=names)
    with pytest.raises(ValueError, match="reference 43 is before a fork"):
        initiation.spike_sites(t, x, BRANCHED, labels=names, reference=43)
