"""A Multi's node is one of its own morphology's compartments (#606).

The readout node was checked against the default chain's 45 compartments
whatever the cell's Morphology: a shorter cell read a gate as its axon's
voltage, and a longer one could not name its own compartments.
"""

import dataclasses
import pickle
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, coincidence, constants as C, multi, somatic, synaptic

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
STEP = ("step", 1.0, 2.0, 100.0, 3.0)
FIELDS = ("sa", "cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk")


def chain(idx):
    """An unbranched cell of the default chain's compartments `idx`."""
    idx = np.asarray(idx)
    n = len(idx)
    parent, child = np.arange(n - 1), np.arange(1, n)
    l_cm, xa_cm = C.L_CM[idx], C.XA_CM[idx]
    return multi.Morphology(
        key=("chain", n),
        n=n,
        **{name: getattr(multi.LUMPED, name)[idx] for name in FIELDS},
        parent=parent,
        child=child,
        g_ax=(2 / multi.R_AXIAL)
        / (l_cm[:-1] / xa_cm[:-1] + l_cm[1:] / xa_cm[1:]),
        chain=True,
        jac=multi._tree_jac_sparsity(n, parent, child),
        labels=tuple(multi.LUMPED.labels[i] for i in idx),
    )


FIVE = chain(np.arange(5))  # the default chain cut to its first 5
NINETY = chain(np.r_[0:3, np.tile([3, 4], 43), 4])  # 43 pairs and a node
DENDRITES = multi.with_dendrites()  # 45 and 2 x 5 dendrite compartments
HILLOCK = multi.with_axon(ais_start=4.0)


def refusal(call):
    with pytest.raises(ValueError) as caught:
        call()
    return str(caught.value)


# --- the four rows of the issue ----------------------------------------------


def test_a_short_cell_takes_a_node_that_it_has():
    cell = Multi(node=3, morph=FIVE)
    assert somatic.rheobase_current(cell) == pytest.approx(3580.39, rel=1e-5)


@pytest.mark.parametrize("node", [6, 9, 45])
def test_a_short_cell_refuses_a_node_that_it_does_not_have(node):
    assert refusal(lambda: Multi(node=node, morph=FIVE)) == (
        f"node must be 1..5 (1-indexed), got {node} (node of Multi())"
    )


def test_a_long_cell_takes_a_node_past_45():
    cell = Multi(node=48, morph=NINETY)
    rheobase = somatic.rheobase_current(cell)
    assert 3000.0 < rheobase < 4000.0
    assert somatic.step_fires(cell, 1.01 * rheobase)
    assert not somatic.step_fires(cell, 0.99 * rheobase)


# --- the last node, with a real result ---------------------------------------


def test_a_long_cell_takes_its_last_node_and_reads_that_compartment():
    cell = Multi(node=90, morph=NINETY)
    rheobase = somatic.rheobase_current(cell)
    assert rheobase != somatic.rheobase_current(Multi(node=3, morph=NINETY))
    rise = []
    for amp in (0.99 * rheobase, 1.01 * rheobase):
        _, y = msoaxon.run(cell, "step", 5.0, 105.0, amp, 110.0)
        assert y.shape[1] == 7 * 90
        rise.append(float((y[:, 89] - y[:, 0]).max()))
    # the rheobase is where compartment 90 rises 10 mV above the soma
    assert rise[0] < somatic.FACTOR < rise[1]
    assert refusal(lambda: Multi(node=91, morph=NINETY)) == (
        "node must be 1..90 (1-indexed), got 91 (node of Multi())"
    )


# --- where the cell is used: mem=, membrane=, a changed or pickled cell ------


def test_a_run_refuses_the_node_for_the_morphology_of_its_mem():
    mem = multi.membrane(-68.0, morph=FIVE)
    assert refusal(
        lambda: msoaxon.mso_axon(
            *STEP[:4], 9, "active-full", 3.0, -68.0, 1, mem=mem
        )
    ) == ("node must be 1..5 (1-indexed), got 9")
    # the cell has no morphology of its own: the run's mem decides
    with pytest.raises(ValueError, match=r"node must be 1\.\.5 .*got 9"):
        msoaxon.run(Multi(node=9), *STEP, mem=mem)
    assert msoaxon.run(Multi(node=5), *STEP, mem=mem)[1].shape[1] == 35


def test_a_run_takes_a_node_past_45_of_its_mem():
    mem = multi.membrane(-68.0, morph=NINETY)
    args = ("active-full", 3.0, -68.0, 1)
    _, y = msoaxon.mso_axon(*STEP[:4], 90, *args, mem=mem)
    assert y.shape[1] == 7 * 90
    assert refusal(lambda: msoaxon.mso_axon(*STEP[:4], 91, *args, mem=mem)) == (
        "node must be 1..90 (1-indexed), got 91"
    )


def test_a_cell_with_membrane_settings_goes_by_its_own_morphology():
    rest = {"rebalance_rest": True}
    with pytest.raises(ValueError, match=r"node must be 1\.\.5 .*got 9"):
        Multi(node=9, morph=FIVE, membrane=rest)
    cell = Multi(node=90, morph=NINETY, membrane=rest)
    assert msoaxon.run(cell, *STEP)[1].shape[1] == 7 * 90


def test_a_node_set_behind_the_cell_is_refused_at_its_use():
    cell = Multi(node=3, morph=FIVE)
    object.__setattr__(cell, "node", 9)  # as an old pickle could hold it
    cell = pickle.loads(pickle.dumps(cell))  # noqa: S301
    assert refusal(lambda: msoaxon.run(cell, *STEP)) == (
        "node must be 1..5 (1-indexed), got 9 (node of msoaxon.run())"
    )
    with pytest.raises(ValueError, match=r"node must be 1\.\.5 .*got 9"):
        somatic.rheobase_current(cell)


# --- a small batch, which pickles the cells and their morphologies -----------


def test_a_batch_gives_each_cell_its_own_range():
    cells = [Multi(node=90, morph=NINETY), Multi(node=3, morph=FIVE)]
    assert pickle.loads(pickle.dumps(cells))  # noqa: S301 == cells
    bad = Multi(node=3, morph=FIVE)
    object.__setattr__(bad, "node", 9)
    rows = msoaxon.batch(somatic.rheobase_current, [*cells, bad], workers=2)
    serial = [somatic.rheobase_current(cell) for cell in cells]
    assert [row["value"] for row in rows[:2]] == serial
    assert rows[2]["error"] == (
        "ValueError: node must be 1..5 (1-indexed), got 9"
    )


# --- the sites of an input ---------------------------------------------------


@pytest.mark.parametrize(("morph", "past"), [(FIVE, 6), (NINETY, 91)])
def test_an_input_past_the_end_is_refused(morph, past):
    cell, n = Multi(morph=morph), morph.n
    assert msoaxon.run(cell, *STEP, input_node=n)[1].shape[1] == 7 * n
    with pytest.raises(
        ValueError, match=rf"input_node must be 1\.\.{n} .*got {past}"
    ):
        msoaxon.run(cell, *STEP, input_node=past)
    with pytest.raises(
        ValueError, match=rf"input_node2 in 1\.\.{n}, got {past}"
    ):
        msoaxon.run(cell, "EPSGbilateral", 1.0, 1.0, 5.0, 3.0, input_node2=past)

    def events(node):
        syn = synaptic.SynParams(
            events=(synaptic.Event(1.0, node, 5.0),), t_end=3.0
        )
        return msoaxon.run(cell, "Events", 0.0, 0.0, 1.0, 3.0, syn=syn)

    assert events(n)[1].shape[1] == 7 * n
    assert refusal(lambda: events(past)) == (
        f"events[0].node must be 1..{n} (1-indexed), got {past}"
    )


def test_a_pair_past_the_end_is_refused():
    kw = {"n_trials": 1, "jitter": 0.0, "amp_cv": 0.0}
    with pytest.raises(ValueError, match=r"input_node must be 1\.\.5 .*got 6"):
        coincidence.spike_probability(
            Multi(morph=FIVE), [0.0], 40.0, input_node=6, **kw
        )
    with pytest.raises(ValueError, match=r"node must be 1\.\.5 .*got 6"):
        coincidence.spike_probability(
            Multi(morph=FIVE),
            [0.0],
            40.0,
            events=synaptic.PairSource(node=1, node2=6),
            **kw,
        )


# --- the cells that msoaxon builds keep their range --------------------------


@pytest.mark.parametrize(
    ("morph", "last"),
    [
        (None, 45),
        (multi.LUMPED, 45),
        (multi.with_axon(), 45),
        (HILLOCK, 46),
        (DENDRITES, 45),  # spikes are read on the axon: not at 46 to 55
    ],
)
def test_the_range_of_a_built_cell_is_as_it_was(morph, last):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert msoaxon.run(Multi(node=last, morph=morph), *STEP)[0].size
    assert refusal(lambda: Multi(node=last + 1, morph=morph)) == (
        f"node must be 1..{last} (1-indexed), got {last + 1} (node of Multi())"
    )
    cell = Multi(morph=morph)
    object.__setattr__(cell, "node", last + 1)
    assert refusal(lambda: msoaxon.run(cell, *STEP)) == (
        f"node must be 1..{last} (1-indexed), got {last + 1} "
        "(node of msoaxon.run())"
    )


# --- dendrites of a cell built by hand ---------------------------------------


def test_the_last_node_is_the_one_before_the_first_dendrite():
    morph = dataclasses.replace(FIVE, lateral=np.array([4, 5]))
    assert msoaxon.run(Multi(node=3, morph=morph), *STEP)[1].shape[1] == 35
    assert refusal(lambda: Multi(node=4, morph=morph)) == (
        "node must be 1..3 (1-indexed), got 4 (node of Multi())"
    )


@pytest.mark.parametrize("numbers", [[0], [1], [9]])
def test_a_dendrite_that_the_cell_does_not_have_leaves_its_range(numbers):
    morph = dataclasses.replace(FIVE, medial=np.array(numbers))
    assert msoaxon.run(Multi(node=5, morph=morph), *STEP)[1].shape[1] == 35
    assert refusal(lambda: Multi(node=6, morph=morph)) == (
        "node must be 1..5 (1-indexed), got 6 (node of Multi())"
    )
