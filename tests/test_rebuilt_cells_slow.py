"""Every rebuilt cell with every input, and its thresholds (#623).

The nightly set: each test here is marked slow. The fast core is
tests/test_rebuilt_cells.py, which also says how the comparison is made.

Every cell of the fast core's list (42: a Multi and a Two with their
settings and shapes) is run with a current step, a pair of EPSGs, a
conductance at the axon and a train of events, each below threshold and
with a spike where the cell can fire; and its threshold is searched for
each of the four. A Multi without rebalance_rest is run from its own
start by the cell's equations (see the fast core).

One run of the 336 is not within the rule at the models' own tolerance,
and the cause is the solver, not the cell: see BEYOND_THE_SOLVER.

On the PC these were written on (1 Jan 2027, Windows): the other 335
runs use at most 51 % of the rule (a conductance at the axon of
"Multi, another axon"), 168 of them with a spike. Of the 168 threshold
pairs, 4 are of cells that cannot fire, 158 are equal and 6 are one
last interval of the search apart (2.5e-5 of the value).
"""

import dataclasses
import math
import warnings

import pytest
import rebuilt_compare as compare
import test_rebuilt_cells as core

from msoaxon import models, multi, somatic, synaptic

pytestmark = pytest.mark.slow

Input = compare.Input


def _train(sites):
    """Six events 2 ms apart, by turns at the two sites."""
    events = tuple(
        synaptic.Event(5.0 + 2.0 * i, sites[i % 2], 10.0) for i in range(6)
    )
    return synaptic.SynParams(events=events)


# for a Multi and for a Two: the input, and its amplitude below threshold
# and with a spike (of the default cell: another cell may stay silent)
INPUTS = {
    "step": {
        models.Multi: (Input("step", 5.0, 15.0, 1.0), 2000.0, 8000.0),
        models.Two: (Input("step", 5.0, 15.0, 1.0), 3000.0, 6000.0),
    },
    "EPSG pair": {
        models.Multi: (Input("EPSGpair", 5.0, 5.2, 1.0), 30.0, 60.0),
        models.Two: (Input("EPSGpair", 5.0, 5.2, 1.0), 40.0, 80.0),
    },
    # at the first node of Ranvier; at the Two's axon compartment
    "conductance at the axon": {
        models.Multi: (Input("EPSG", 5.0, 20.0, 1.0, node=5), 0.5, 2.0),
        models.Two: (Input("EPSG", 5.0, 20.0, 1.0, node=2), 5.0, 10.0),
    },
    # at the soma and the second AIS compartment; at soma and axon
    "event train": {
        models.Multi: (
            Input("Events", 5.0, 15.0, 1.0, syn=_train((1, 3))),
            1.0,
            4.0,
        ),
        models.Two: (
            Input("Events", 5.0, 15.0, 1.0, syn=_train((1, 2))),
            0.5,
            1.0,
        ),
    },
}
# The runs that the solver's tolerance, not the cell, puts outside the
# rule. Without KLT this cell fires three times in the step. At the
# models' tolerance (1e-8) the Multi's own run is 0.021 mV, 3.4 times the
# rule, from its run at 1e-11 in the third spike; the general cell is
# 0.012 mV from that run, and 0.0093 mV (1.5 times the rule) from the
# Multi. The two take other steps: the cell has 97 numbers in its state,
# the Multi 315. At 1e-9 they are 9.5e-4 mV apart, at 1e-10 1.1e-4.
BEYOND_THE_SOLVER = {("Multi, KLT as a slope leak", "step", True)}
# the search's first guess, in the input's unit
GUESS = {
    "step": 2000.0,
    "EPSG pair": 20.0,
    "conductance at the axon": 1.0,
    "event train": 0.5,
}
# a rheobase is a step of 100 ms, as somatic.rheobase_current's
RHEOBASE = Input("step", 5.0, 105.0, 2000.0, 110.0)


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _read_at_the_last_node(cell):
    """A Multi read at the end of its axon: the last node of Ranvier.

    A conductance at the axon starts the spike there. The AIS, the
    default read compartment, then rises less than 5 mV above the soma,
    so the papers' rule never sees it; the last node is all or none.
    """
    if isinstance(cell, models.Multi):
        last = multi.compartments(cell.morph, "axon").max()
        return dataclasses.replace(cell, node=int(last))
    return cell


@pytest.mark.parametrize("name", core.CELLS)
@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("spike", [False, True])
def test_every_cell_runs_as_its_model_within_the_rule(name, kind, spike):
    cell, rebuilt = core.made(name)
    given, below, above = INPUTS[kind][type(cell)]
    got = compare.both(cell, given.scaled(above if spike else below), rebuilt)
    fired = compare.fires(got.want, rebuilt.node)
    print(
        f"{name}, {kind}: highest voltage {got.want.max():.1f} mV"
        f"{', a spike' if fired else ''}; {got.apart_mv:.1e} mV apart, "
        f"{got.share:.3f} of the rule, at {got.worst}; {got.steps} steps; "
        f"{1e3 * got.seconds[0]:.0f} and {1e3 * got.seconds[1]:.0f} ms"
    )
    if (name, kind, spike) not in BEYOND_THE_SOLVER:
        assert got.share <= 1.0


@pytest.mark.parametrize(("name", "kind", "spike"), sorted(BEYOND_THE_SOLVER))
def test_a_run_beyond_the_solver_is_within_the_rule_at_a_finer_tolerance(
    name, kind, spike
):
    """The rule stays as it is: the two runs are made more exact.

    The limits have room for another platform: the pair is at 0.15 of the
    rule at 1e-9 and at 0.017 at 1e-10, and the Multi at 1e-8 is 3.4
    times the rule from its own run at 1e-11.
    """
    given, below, above = INPUTS[kind][models.Multi]
    given = given.scaled(above if spike else below)
    runs = {}
    for tol in (1e-8, 1e-9, 1e-10, 1e-11):
        cell = dataclasses.replace(core.CELLS[name](), tol=tol)
        runs[tol] = compare.both(cell, given)
        print(f"{name} at {tol:g}: {runs[tol].share:.3f} of the rule")
    assert runs[1e-9].share <= 0.5
    assert runs[1e-10].share <= 0.2
    # the Multi's own run at its tolerance is not within the rule of
    # its run at 1e-11, and the cell's is no farther from that run
    exact = runs[1e-11].want
    room = compare.RULE_MV + compare.RULE_SHARE * abs(exact)
    own = (abs(runs[1e-8].want - exact) / room).max()
    mine = (abs(runs[1e-8].got - exact) / room).max()
    print(f"from the Multi at 1e-11: {own:.2f} and {mine:.2f}")
    assert own > 1.0
    assert mine <= 1.5 * own


@pytest.mark.parametrize("name", core.CELLS)
@pytest.mark.parametrize("kind", INPUTS)
def test_every_threshold_is_the_models(name, kind):
    cell = core.CELLS[name]()
    if kind == "conductance at the axon":
        cell = _read_at_the_last_node(cell)
    given = INPUTS[kind][type(cell)][0]
    if kind == "step":
        given = RHEOBASE
    given = given.scaled(GUESS[kind])
    want, got, seconds = compare.thresholds(cell, given)
    print(
        f"{name}, {kind}: {want:.6g} and {got:.6g}; the searches took "
        f"{seconds[0]:.2f} and {seconds[1]:.2f} s"
    )
    if math.isinf(want):  # a cell that cannot fire: neither does
        assert math.isinf(got)
    else:
        assert abs(got - want) <= compare.REL_TOL * want


@pytest.mark.parametrize("name", ["Multi, rebalanced", "Two"])
@pytest.mark.parametrize("kind", INPUTS)
def test_every_threshold_moves_with_one_conductance_1_percent_off(name, kind):
    cell, rebuilt = core.made(name)
    if kind == "conductance at the axon":
        cell = _read_at_the_last_node(cell)
        if isinstance(cell, models.Multi):
            rebuilt = dataclasses.replace(rebuilt, node=cell.node)
    given = RHEOBASE if kind == "step" else INPUTS[kind][type(cell)][0]
    given = given.scaled(GUESS[kind])
    # the sodium where the spike starts: the AIS, the Two's axon; for a
    # conductance at a Multi's axon, the node that it enters
    at = 2 if isinstance(cell, models.Two) else 3
    if kind == "conductance at the axon" and isinstance(cell, models.Multi):
        at = 5
    want, got, _ = compare.thresholds(cell, given, rebuilt)
    wrong = compare.planted(rebuilt, "na", at)
    _, off, _ = compare.thresholds(cell, given, wrong)
    print(f"{name}, {kind}: {want:.6g}, {got:.6g}; planted: {off:.6g}")
    assert abs(got - want) <= compare.REL_TOL * want
    # twice what the agreement allows; the least seen is 4.7 times it
    assert abs(off - want) > 2.0 * compare.REL_TOL * want


@pytest.mark.parametrize("name", ["Multi, rebalanced", "Two", "Two, node 5"])
def test_the_search_here_finds_the_public_rheobase(name):
    """The rule of this comparison is the models' own.

    The halving here and somatic.rheobase_current, on the model, end
    within their two tolerances of each other.
    """
    cell, _ = core.made(name)
    public = somatic.rheobase_current(cell)

    def model_fires(amp):
        node = 2 if isinstance(cell, models.Two) else cell.node
        t, x = compare.run_model(cell, RHEOBASE.scaled(amp))
        return compare.fires(x, node, t)

    here = compare.threshold(model_fires, RHEOBASE.amp)
    print(f"{name}: {public:.6g} by the public search, {here:.6g} here")
    assert abs(here - public) <= 2.0 * compare.REL_TOL * public


# [mV]: the height of a spike for a cell without a paper, the owner's
# choice (#622), given by name here so that the test holds whatever the
# default of a general cell is
HEIGHT_MV = 23.5
# of the model's rheobase: the most that the two rules may differ by.
# Seen: +0.5 % (Multi, rebalanced) and -0.4 % (Two), so half of it is left
RULES_APART = 0.01


@pytest.mark.parametrize("name", ["Multi, rebalanced", "Two"])
def test_the_public_search_of_a_general_cell_is_near_the_models(name):
    """The public rheobase of a rebuilt cell, by a general cell's rule.

    A general cell's spike is a height above the voltage that the read
    compartment starts at (_general_cell); a Multi's and a Two's is 10 mV
    above the soma at that time. The rules differ, so the numbers do, but
    with a height of HEIGHT_MV by less than RULES_APART: 3811.36 against
    3792.79 pA (Multi, rebalanced) and 3836.45 against 3850.79 pA (Two).
    The papers' own 10 mV read as a height above the start is no such
    rule: it gives 2338.43 pA for that Multi, 38 % less, since the node
    rises 10 mV above its start long before it leaves the soma behind.
    """
    cell, rebuilt = core.made(name)
    model = somatic.rheobase_current(cell)
    general = somatic.rheobase_current(rebuilt.cell, criterion=HEIGHT_MV)
    # the plain number: FACTOR itself is the default, 23.5 mV for a Cell
    ten = float(compare.FACTOR)
    low = somatic.rheobase_current(rebuilt.cell, criterion=ten)
    print(
        f"{name}: {model:.6g} pA by the papers' rule; as a general cell "
        f"{general:.6g} pA at {HEIGHT_MV} mV "
        f"({100.0 * (general / model - 1.0):+.2f} %) and {low:.6g} pA at "
        f"{compare.FACTOR} mV ({100.0 * (low / model - 1.0):+.1f} %)"
    )
    assert abs(general - model) <= RULES_APART * model
    # the example: seen 38 % and 39 % below the model's
    assert low < 0.8 * model
