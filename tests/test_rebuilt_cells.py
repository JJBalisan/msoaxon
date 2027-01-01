"""Multi and Two rebuilt as general cells agree with them (#623).

The fast core, for every pull request. tests/test_rebuilt_cells_slow.py
has every cell with every input, and the thresholds.

A model and its general cell (rebuilt_cells.of) are compared three ways:

- the derivatives, on states of chance: to the last digits;
- the voltages of a run, on a grid: within 0.005 mV plus 1e-4 of the
  value (rebuilt_compare.Both.share is 1 or less);
- a threshold, searched with the papers' spike rule for both: within
  the public searches' tolerance, 1e-4 of the value. The searches here
  end four times nearer, so two cells with one threshold give the same
  number or numbers 2.5e-5 apart.

Each comparison is also made with an error planted in the general cell,
one conductance 1 % larger, and must then fail.

On the PC these were written on (1 Jan 2027, Windows) the derivatives
use at most 13 % of their limit (1.3e-13 of 1e-12, a passive Two), the
runs at most 6 % of the rule (a default Multi's spike), and every
threshold pair is equal. A planted error of 1 % in the soma's KLT gives
3.9 to 8.3 times the rule in a run.

What does not agree, and why: a Multi without rebalance_rest starts from
gates rounded to two decimals (multi._GATE0), and a general cell starts
settled. Run by msoaxon.run, its cell is 1 mV from it at a spike. See
test_a_multi_that_starts_rounded_is_not_its_cell_by_msoaxon_run.
"""

import warnings

import numpy as np
import pytest
import rebuilt_cells
import rebuilt_compare as compare

from msoaxon import (
    _cable,
    constants as C,
    models,
    multi,
    synaptic,
    two,
)

Input = compare.Input
REBALANCED = {"rebalance_rest": True}


def _tree_of_cylinders():
    """A Multi of a shape of its own: sections cut into cylinders.

    A soma, an axon of six parts read at its end, two dendrites, and a
    side branch on the middle of the first dendrite (#667). The axon
    comes before the dendrites: a Multi is read in its axon, which ends
    where the first dendrite is numbered.
    """
    sections = [
        {"L": 20.0, "diam": 20.0, "nseg": 1, "role": "soma"},
        {"L": 60.0, "diam": 1.0, "nseg": 6, "role": "axon", "parent": 1},
        {"L": 150.0, "diam": 3.0, "nseg": 4, "role": "dendrite", "parent": 1},
        {"L": 100.0, "diam": 2.0, "nseg": 3, "role": "dendrite", "parent": 1},
        {
            **{"L": 50.0, "diam": 1.5, "nseg": 2, "role": "dendrite"},
            **{"parent": 3, "at": 2},
        },
    ]
    parts = _cable.split(sections)
    roles = np.array(parts["roles"])
    axon = roles == "axon"
    made = _cable.cylinders(
        parts,
        Ra=150.0,
        cm=1.0,
        gbar_na=np.where(axon, 0.04, 0.002),
        gbar_klt=0.015,
        gbar_h=np.where(axon, 0.0, 2e-4),
        gbar_kht=np.where(roles == "soma", 1e-3, 0.0),
        gbar_lk=5e-5,
    )
    return models.Multi(
        node=int(np.flatnonzero(axon)[-1]) + 1,
        morph=multi.tree(roles=parts["roles"], **made),
        membrane=REBALANCED,
    )


# Every cell of the comparison, made when asked: a membrane warns of an
# unstable rest when it is built.
CELLS = {
    # Multi: the default and the start
    "Multi": models.Multi,
    "Multi, rebalanced": lambda: models.Multi(membrane=REBALANCED),
    "Multi, rebalanced at -60 mV": lambda: models.Multi(
        v0=-60.0, membrane=REBALANCED
    ),
    "Multi, axon at its own rest": lambda: models.Multi(
        v0=-60.0, membrane={**REBALANCED, "axon_rest": -66.0}
    ),
    "Multi, read at node 5": lambda: models.Multi(node=5, membrane=REBALANCED),
    # Multi: KLT
    "Multi, KLT scaled": lambda: models.Multi(
        membrane={"soma_klt_scale": 2.0, "ais_klt_scale": 0.5, **REBALANCED}
    ),
    "Multi, KLT as a chord leak": lambda: models.Multi(
        membrane={"klt_to_leak": "chord", **REBALANCED}
    ),
    "Multi, KLT as a slope leak": lambda: models.Multi(
        membrane={"klt_to_leak": "slope"}
    ),
    "Multi, M current": lambda: models.Multi(
        membrane={"soma_m_density": 1.0, "node_m_density": 1.0, **REBALANCED}
    ),
    # Multi: KHT
    "Multi, Nabel 2019 KHT": lambda: models.Multi(
        membrane={**multi.NABEL_2019_KHT, **REBALANCED}
    ),
    "Multi, KHT moved": lambda: models.Multi(
        membrane={"kht_vhalf": -30.0, "kht_slope": 8.0, "kht_power": 2}
    ),
    # Multi: h
    "Multi, Khurana 2011 h": lambda: models.Multi(
        membrane=multi.KHURANA_2011_H
    ),
    "Multi, Khurana 2012 h": lambda: models.Multi(
        membrane=multi.KHURANA_2012_H
    ),
    "Multi, Ko 2016 h": lambda: models.Multi(membrane=multi.KO_2016_H),
    "Multi, Baumann ventral h": lambda: models.Multi(
        membrane=multi.BAUMANN_2013_VENTRAL_H
    ),
    "Multi, h slower and denser": lambda: models.Multi(
        membrane={"ih_tau_scale": 2.0, "ih_density_scale": 2.0, **REBALANCED}
    ),
    # Multi: sodium, temperature
    "Multi, Scott 2010 Na": lambda: models.Multi(membrane=multi.SCOTT_2010_NA),
    "Multi, Na activation moved": lambda: models.Multi(
        membrane={"na_act_vhalf": -44.0, "na_act_slope": 9.0, **REBALANCED}
    ),
    "Multi, 30 C": lambda: models.Multi(
        membrane={"temperature": 30.0, **REBALANCED}
    ),
    # Multi: shapes
    "Multi, dendrites": lambda: models.Multi(
        morph=multi.with_dendrites(), membrane=REBALANCED
    ),
    "Multi, short thin dendrites": lambda: models.Multi(
        morph=multi.with_dendrites(length=120.0, diameter=3.0, n_seg=8),
        membrane={"dendrite_klt_scale": 2.0, **REBALANCED},
    ),
    "Multi, another axon": lambda: models.Multi(
        morph=multi.with_axon(internode_length=80.0, diameter=0.8),
        membrane=REBALANCED,
    ),
    "Multi, axon starts 10 um out": lambda: models.Multi(
        morph=multi.with_axon(ais_start=10.0), membrane=REBALANCED
    ),
    "Multi, a tree of cylinders": _tree_of_cylinders,
    # Two
    "Two": models.Two,
    "Two, node 5": lambda: models.Two(node=5),
    "Two, at -58 mV": lambda: models.Two(v0=-58.0),
    "Two, Goldwyn 2019": lambda: models.Two(
        v0=two.GOLDWYN_2019["v0"],
        params={k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"},
    ),
    "Two, Scott 2010 Na": lambda: models.Two(params=two.SCOTT_2010_NA),
    "Two, Khurana 2011 h": lambda: models.Two(params=two.KHURANA_2011_H),
    "Two, Khurana 2012 h": lambda: models.Two(params=two.KHURANA_2012_H),
    "Two, Ko 2016 h": lambda: models.Two(params=two.KO_2016_H),
    "Two, Baumann ventral h": lambda: models.Two(
        params=two.BAUMANN_2013_VENTRAL_H
    ),
    "Two, Nabel 2019 KHT": lambda: models.Two(params=two.NABEL_2019_KHT),
    "Two, M current": lambda: models.Two(params={"gM1": 5.0, "gM2": 2.0}),
    "Two, KLT to M": lambda: models.Two(params={"klt_to_m": True}),
    "Two, KHT in the axon": lambda: models.Two(params={"gKHT2": 3.0}),
    "Two, KLT as a chord leak": lambda: models.Two(
        params={"klt_to_leak": "chord"}
    ),
    "Two, coupling and leak moved": lambda: models.Two(
        params={"couple12": 0.9, "axon_leak_scale": 1.5, "axon_cap_scale": 1.5}
    ),
    "Two, passive": lambda: models.Two(model_type="passive"),
    "Two, active-KLT": lambda: models.Two(model_type="active-KLT"),
    "Two, Active-sodium": lambda: models.Two(model_type="Active-sodium"),
}
# the cells whose runs are in the fast core
CORE = ("Multi", "Multi, rebalanced", "Multi, dendrites", "Two", "Two, node 5")
# an input that is there at the times the derivatives are asked at
STEP = Input("step", 5.0, 15.0, 3000.0)
# (below threshold, with a spike) for a Multi and for a Two
STEPS = {
    models.Multi: (Input("step", 5.0, 15.0, 2000.0), 8000.0),
    models.Two: (Input("step", 5.0, 15.0, 3000.0), 6000.0),
}
PAIRS = {
    models.Multi: (Input("EPSGpair", 5.0, 5.2, 30.0), 60.0),
    models.Two: (Input("EPSGpair", 5.0, 5.2, 40.0), 80.0),
}
# the derivatives: the largest seen is 1.3e-13 (see the top)
DERIVATIVES = 1e-12


@pytest.fixture(autouse=True)
def _quiet():
    """The cells here warn of their rest and of their inputs' sites."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def made(name):
    cell = CELLS[name]()
    return cell, rebuilt_cells.of(cell)


@pytest.mark.parametrize("name", CELLS)
@pytest.mark.parametrize("node", [1, 2])
def test_the_derivatives_are_the_models_to_the_last_digits(name, node):
    cell, rebuilt = made(name)
    given = Input(STEP.stim, STEP.start, STEP.stop, STEP.amp, node=node)
    apart = compare.derivatives_apart(cell, rebuilt, given)
    print(f"{name}, input at {node}: {apart:.1e} of the largest derivative")
    assert apart <= DERIVATIVES


@pytest.mark.parametrize("name", CELLS)
def test_a_cell_starts_where_its_model_starts_if_that_is_settled(name):
    _, rebuilt = made(name)
    settled = rebuilt.general().rest()
    apart = np.abs(settled - rebuilt.start)
    n = len(rebuilt.data["sa"])
    # the voltages of every cell: rest_mv is the model's start
    assert apart[:n].max() <= 1e-12
    if rebuilt.settled:
        assert apart[n:].max(initial=0.0) <= 1e-12  # a cell may have none
    else:  # msoAxon.m's gates, rounded to two decimals
        assert 1e-3 < apart[n:].max() < 1e-2


@pytest.mark.parametrize("name", CORE)
@pytest.mark.parametrize("kind", ["step", "EPSG pair"])
@pytest.mark.parametrize("spike", [False, True])
def test_a_run_is_the_models_within_the_rule(name, kind, spike):
    cell, rebuilt = made(name)
    given, strong = (STEPS if kind == "step" else PAIRS)[type(cell)]
    given = given.scaled(strong) if spike else given
    got = compare.both(cell, given, rebuilt)
    print(
        f"{name}, {kind}: highest voltage {got.want.max():.1f} mV; "
        f"{got.apart_mv:.1e} mV apart, {got.share:.3f} of the rule, at "
        f"{got.worst}; {got.steps} steps"
    )
    fired = compare.fires(got.want, rebuilt.node)
    assert fired == spike
    assert got.share <= 1.0


@pytest.mark.parametrize("name", CORE)
def test_a_run_with_one_conductance_1_percent_off_breaks_the_rule(name):
    cell, rebuilt = made(name)
    wrong = compare.planted(rebuilt, "klt", 1)
    assert compare.derivatives_apart(cell, wrong, STEP) > 1e-6
    for table in (STEPS, PAIRS):
        given, _ = table[type(cell)]
        share = compare.both(cell, given, wrong).share
        print(f"{name}, {given.stim}: {share:.1f} of the rule")
        assert share > 2.0


@pytest.mark.parametrize(
    ("name", "channel", "at"),
    [
        ("Multi, rebalanced", "na", 3),
        ("Multi, rebalanced", "leak", 2),
        ("Multi, rebalanced", "ih", 1),
        ("Multi, rebalanced", "kht", 1),
        ("Multi, dendrites", "klt", 50),
        ("Two", "na", 2),
        ("Two", "leak", 2),
        ("Two", "ih", 1),
        ("Two", "kht", 1),
    ],
)
def test_any_conductance_1_percent_off_shows_in_the_derivatives(
    name, channel, at
):
    cell, rebuilt = made(name)
    wrong = compare.planted(rebuilt, channel, at)
    apart = compare.derivatives_apart(cell, wrong, STEP)
    print(f"{name}, {channel} at {at}: {apart:.1e}")
    # the smallest seen is 2.2e-6, the leak of a Multi's first AIS part
    assert apart > 100.0 * DERIVATIVES


@pytest.mark.parametrize(
    ("name", "given"),
    [
        ("Two", Input("step", 5.0, 105.0, 2000.0, 110.0)),
        ("Two", Input("EPSGpair", 5.0, 5.2, 20.0)),
        ("Two, node 5", Input("EPSG", 5.0, 20.0, 5.0, node=2)),
        ("Multi, rebalanced", Input("EPSGpair", 5.0, 5.2, 20.0)),
    ],
)
def test_a_threshold_is_the_models_and_1_percent_off_moves_it(name, given):
    cell, rebuilt = made(name)
    want, got, _ = compare.thresholds(cell, given, rebuilt)
    print(f"{name}, {given.stim}: {want:.6g} and {got:.6g}")
    assert abs(got - want) <= compare.REL_TOL * want
    wrong = compare.planted(rebuilt, "klt", 1)
    _, off, _ = compare.thresholds(cell, given, wrong)
    print(f"with the soma's KLT 1 % larger: {off:.6g}")
    # twice what the agreement allows; the least seen is 4.7 times it
    assert abs(off - want) > 2.0 * compare.REL_TOL * want


def test_a_multi_that_starts_rounded_is_not_its_cell_by_msoaxon_run():
    """The one disagreement, and its cause.

    A Multi without rebalance_rest starts from msoAxon.m's gates, rounded
    to two decimals. A general cell starts settled at rest_mv and takes
    no other start. From the Multi's own start the cell's equations give
    the Multi's run; from the settled start, msoaxon.run's, they do not.
    The KLT gates carry it: z (0.67 for 0.6754 at the soma) moves the
    spike at the last node by 1 mV, w (0.28 for 0.2868) the first
    millisecond by 0.4 mV.
    """
    cell, rebuilt = made("Multi")
    assert not rebuilt.settled
    given = STEPS[models.Multi][0].scaled(STEPS[models.Multi][1])
    own = compare.both(cell, given, rebuilt)
    public = compare.both(cell, given, rebuilt, own_start=False)
    print(
        f"from the Multi's start {own.share:.3f} of the rule; from the "
        f"settled start {public.share:.0f} ({public.apart_mv:.2f} mV at "
        f"{public.worst})"
    )
    assert own.share <= 1.0
    assert public.share > 50.0
    # with rebalance_rest the Multi starts settled, and msoaxon.run agrees
    cell, rebuilt = made("Multi, rebalanced")
    assert rebuilt.settled
    assert compare.both(cell, given, rebuilt, own_start=False).share <= 1.0


def test_a_file_is_changed_only_where_no_file_has_the_curve():
    assert made("Multi")[1].derived == ()
    assert made("Multi, Scott 2010 Na")[1].derived == ()
    assert made("Multi, Nabel 2019 KHT")[1].derived == ()
    # Khurana et al. 2011's h has a file, but the preset's density does
    # not need one: only the curve is the file's
    assert made("Multi, Khurana 2011 h")[1].derived == ()
    assert len(made("Multi, Khurana 2012 h")[1].derived) == 1
    assert len(made("Multi, Ko 2016 h")[1].derived) == 2  # soma and axon
    # a Two holds z: its KLT is a file without that gate
    assert made("Two")[1].derived == ("klt_c0",)


CANNOT = {
    "held gates": lambda: models.Multi(model_type="active-KLT"),
    "rate of one channel": lambda: models.Multi(
        membrane={**multi.KHURANA_2011_H, "ih_tau_scale": 2.0}
    ),
    "another two-gate h": lambda: models.Multi(
        membrane={
            "ih_two_gate": C.IH_TWO_GATE_KHURANA_2011._replace(fast_share=0.5)
        }
    ),
    "no leak": lambda: models.Two(
        params={"klt1": 0.5, "h1": 0.4, "na1": 0.1, "gKHT": 0.0}
    ),
}


def test_every_reason_of_the_list_has_a_cell():
    assert set(CANNOT) == set(rebuilt_cells.CANNOT)


@pytest.mark.parametrize("key", CANNOT)
def test_what_a_general_cell_cannot_say_is_refused_in_words(key):
    words = rebuilt_cells.CANNOT[key].split("{")[0][:30]
    with pytest.raises(rebuilt_cells.CannotSayError, match=words):
        rebuilt_cells.of(CANNOT[key]())


_SINE = synaptic.SynParams(sine_freq=300.0)
# every kind of input of a Two, where the two sets of rules are one
TWO_INPUTS = {
    "step at the axon": Input("step", 5.0, 15.0, 300.0, node=2),
    "ramp from 5 ms": Input("ramp", 5.0, 12.0, 4000.0),
    "ramp from 7 ms": Input("ramp", 7.0, 12.0, 4000.0),
    "ramp2 from 5 ms": Input("ramp2", 5.0, 12.0, 4000.0),
    "sine": Input("sine", 5.0, 15.0, 2000.0, syn=_SINE),
    "Synaptic": Input("Synaptic", 5.0, 15.0, 1.0),
    "SynapticPair": Input("SynapticPair", 5.0, 15.0, 1.0),
    "EPSG to the end": Input("EPSG", 5.0, 20.0, 5.0),
}
# and where they are not (rebuilt_cells.TWO_INPUTS)
TWO_INPUTS_APART = {
    "ramp before 5 ms": Input("ramp", 3.0, 12.0, 4000.0),
    "ramp2 not from 5 ms": Input("ramp2", 7.0, 12.0, 4000.0),
    "EPSG that stops early": Input("EPSG", 5.0, 6.0, 5.0),
}
_TIMES = (4.0, 5.1, 5.5, 6.3, 9.0, 14.0, 16.0)


@pytest.mark.parametrize("name", TWO_INPUTS)
def test_an_input_of_a_two_is_its_cells_where_the_rules_are_one(name):
    cell, rebuilt = made("Two")
    given = TWO_INPUTS[name]
    apart = compare.derivatives_apart(cell, rebuilt, given, _TIMES)
    share = compare.both(cell, given, rebuilt).share
    print(f"{name}: derivatives {apart:.1e}, run {share:.3f} of the rule")
    assert apart <= DERIVATIVES
    assert share <= 1.0


def test_every_input_rule_that_differs_has_a_case():
    assert set(TWO_INPUTS_APART) == set(rebuilt_cells.TWO_INPUTS)


@pytest.mark.parametrize("name", TWO_INPUTS_APART)
def test_an_input_of_a_two_is_a_multis_in_its_cell_where_they_differ(name):
    """The cell is the Two; its input follows msoAxon.m's rules.

    Seen: the derivatives 9.8e-2 (ramp), 1.2e-2 (ramp2) and 7.6e-6 (the
    EPSG's tail after its stop) of the largest derivative apart, a
    million times the limit and more; the ramps' runs 2.5 and 3.9 mV.
    """
    cell, rebuilt = made("Two")
    given = TWO_INPUTS_APART[name]
    apart = compare.derivatives_apart(cell, rebuilt, given, _TIMES)
    print(f"{name}: derivatives {apart:.1e}")
    assert apart > 1e-8


def test_of_takes_a_multi_or_a_two_only():
    with pytest.raises(TypeError, match="a Multi or a Two"):
        rebuilt_cells.of(synaptic.SynParams())
