"""Densities by rule and cables through msoaxon.Cell (#629).

tests/test_cable.py holds the same for the private parts (_cable and
multi.tree). Here a user's cell is asked: msoaxon.Cell and msoaxon.run.
Each density is compared with its integral worked out by hand. Each
cable is compared with the cable equation: its closed solution, or for
a leak that changes along the cable test_cable.reference(), which
integrates the equation with SciPy and uses nothing of msoaxon.
"""

import math

import numpy as np
import pytest
import test_cable as theory

import msoaxon
from msoaxon import _cell

RA, CM, GM = theory.RA, theory.CM, theory.GM
D, LEN = theory.D, theory.LEN
REST = -68.0
PA = 10.0  # the step into the soma [pA]
LONG = 60.0 * theory.TAU  # [ms]: settled to 1e-12 and better
SOMA = {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}
# its 15 compartments are 20 um long and begin 10 um from the middle
DENDRITE = {"role": "dendrite", "L": 300.0, "diam": 2.0, "nseg": 15}
G = 4e-4  # [S/cm^2]

# each rule with its mean over (near, far), worked out by hand [S/cm^2]
BY_HAND = {
    "constant": (
        {"rule": "constant", "gbar": G},
        lambda lo, hi: G * (hi - lo),
    ),
    "step": (
        {"rule": "step", "gbar": G, "gbar_far": 3 * G, "at": 116.0},
        lambda lo, hi: (
            G * (min(hi, 116.0) - min(lo, 116.0))
            + 3 * G * (max(hi, 116.0) - max(lo, 116.0))
        ),
    ),
    "line": (
        {"rule": "line", "gbar": G, "slope": G / 50},
        lambda lo, hi: (G + G / 50 * (lo + hi) / 2) * (hi - lo),
    ),
    "line between": (
        {
            "rule": "line",
            "gbar": 0.03,
            "slope": -1e-4,
            "begin": 44.0,
            "end": 237,
        },
        lambda lo, hi: (0.03 - 1e-4 * (lo + hi) / 2) * (hi - lo),
    ),
    "exponential": (
        {"rule": "exponential", "gbar": G, "length": 80.0},
        lambda lo, hi: G * 80.0 * (math.exp(-lo / 80.0) - math.exp(-hi / 80.0)),
    ),
    "exponential that grows": (
        {"rule": "exponential", "gbar": G, "length": -150.0, "begin": 100.0},
        lambda lo, hi: (
            G * 150.0 * (math.exp(hi / 150.0) - math.exp(lo / 150.0))
        ),
    ),
}
ENDS = [(10.0 + 20.0 * k, 30.0 + 20.0 * k) for k in range(15)]


@pytest.fixture(autouse=True)
def _built_anew():
    _cell.built.cache_clear()
    yield
    _cell.built.cache_clear()


def dendrite_cell(**values):
    given = {"Ra": RA, "cm": CM, "g_pas": GM, "e_pas": REST, "v0": REST}
    sections = [SOMA, {**DENDRITE, "parent": 1}]
    return msoaxon.Cell(sections=sections, **{**given, **values})


@pytest.mark.parametrize("name", BY_HAND)
def test_a_density_of_a_cell_is_the_rule_s_integral_by_hand(name):
    rule, integral = BY_HAND[name]
    begin, end = rule.get("begin", 0.0), rule.get("end", math.inf)
    mean, centre = [], []
    for near, far in ENDS:
        lo, hi = max(near, begin), min(far, end)
        mean.append(integral(lo, hi) / (far - near) if hi > lo else 0.0)
        middle = (near + far) / 2
        inside = begin <= middle <= end
        centre.append(integral(middle, middle + 1e-6) * 1e6 if inside else 0.0)
    for take, want in (("mean", mean), ("centre", centre)):
        asked = rule if take == "mean" else {**rule, "take": "centre"}
        # a channel in the dendrite, and the leak of the whole cell
        entry = {"channel": "ih", "role": "dendrite", "gbar": asked}
        data, _ = _cell.built(dendrite_cell(channels=[entry]))
        got = data["channels"][0]["density"]  # [nS/um^2]
        held = {k + 1: 10.0 * value for k, value in enumerate(want) if value}
        assert got.keys() == held.keys()
        rel = 1e-6 if take == "centre" else 1e-12
        assert [got[k] for k in held] == pytest.approx(
            list(held.values()), rel=rel
        )
        if all(want):  # a leak must be above 0 everywhere
            leak = _cell.built(dendrite_cell(g_pas=asked))[0]["g_lk"]
            other = _cell.built(dendrite_cell(g_pas=[GM, *want]))[0]["g_lk"]
            assert leak[1:] == pytest.approx(other[1:], rel=rel)


def test_three_densities_in_numbers():
    # the compartment from 110 to 130 um, the sixth of the dendrite
    def sixth(rule):
        entry = {"channel": "ih", "role": "dendrite", "gbar": rule}
        data, _ = _cell.built(dendrite_cell(channels=[entry]))
        return data["channels"][0]["density"][6] / 10.0  # [S/cm^2]

    # 6 um at 4e-4 and 14 um at 12e-4
    step = BY_HAND["step"][0]
    assert sixth(step) == pytest.approx((6 * 4e-4 + 14 * 12e-4) / 20)
    assert sixth({**step, "take": "centre"}) == pytest.approx(12e-4)
    # a line: the value at the middle, 120 um
    assert sixth(BY_HAND["line"][0]) == pytest.approx(4e-4 + 8e-6 * 120)
    # an exponential: 4e-4 * 80 * (e^-1.375 - e^-1.625) / 20
    want = 4e-4 * 80 * (0.252839596 - 0.196911675) / 20
    assert sixth(BY_HAND["exponential"][0]) == pytest.approx(want, rel=1e-7)
    centre = sixth({**BY_HAND["exponential"][0], "take": "centre"})
    assert centre == pytest.approx(4e-4 * 0.22313016, rel=1e-7)  # e^-1.5


def cable(n, leak=GM, site=None):
    """The cylinder of test_cable in n compartments, the soma its middle.

    site: an axon hangs on the first dendrite as the site says.
    """
    h = LEN / n
    half = {"L": (LEN - h) / 2, "diam": D, "nseg": n // 2, "parent": 1}
    sections = [{"role": "soma", "L": h, "diam": D, "nseg": 1}]
    sections += [{**half, "role": "dendrite"}] * 2
    if site is not None:
        sections.append({**theory.AXON, "nseg": n, **site})
    return msoaxon.Cell(
        sections=sections,
        **{"Ra": RA, "cm": CM, "g_pas": leak, "e_pas": REST, "v0": REST},
        tol=1e-11,
    )


def settled(cell):
    """The rise of each compartment per current into the soma [mV/pA]."""
    _, x = msoaxon.run(cell, "step", 0.0, LONG, PA, LONG)
    count = sum(dict(section)["nseg"] for section in cell.sections)
    return (x[-1, :count] - REST) / PA


LEAKS = {
    "step": theory.STEP,
    "line": {"rule": "line", "gbar": GM, "slope": GM / 50},
    "exponential": theory.DECAY,
    "exponential that grows": {**theory.DECAY, "gbar": GM, "length": -150.0},
}


@pytest.mark.parametrize("name", LEAKS)
def test_a_cable_with_a_changing_leak_nears_the_cable_equation(name):
    rule = LEAKS[name]
    want = theory.reference(rule)  # input resistance, attenuation
    errors = []
    for n in theory.COUNTS:
        rise = settled(cable(n, rule))
        errors.append(np.array([rise[0], rise[n // 2] / rise[0]]) / want - 1)
    errors = np.array(errors)
    orders = theory.orders(errors)
    print(name, errors, orders)
    assert np.abs(errors[-1]).max() < 2e-3
    # 3 times finer: the error falls by more than 3 times, and in the
    # end with the square (a step wanders inside its compartment)
    assert np.all(np.abs(errors[1:]) < 0.3 * np.abs(errors[:-1]))
    assert np.all(np.abs(orders[-1] - 2.0) < 0.4)


def test_a_uniform_cable_of_a_cell_is_the_closed_solution():
    x = LEN / 2 / theory.length_constant(D)
    want = np.array(
        [1.0 / (2.0 * theory.endless(D) * math.tanh(x)), 1.0 / math.cosh(x)]
    )
    errors = []
    for n in theory.COUNTS:
        rise = settled(cable(n))
        errors.append(np.array([rise[0], rise[n // 2] / rise[0]]) / want - 1)
    assert np.abs(errors[-1]).max() < 1e-3
    assert np.all(np.abs(theory.orders(errors) - 2.0) < 0.1)


SITES = {
    "the soma": lambda k: ({"parent": 1, "at": 1}, 0.0),
    "a third of the dendrite": lambda k: ({"at": k}, 400.0 / 3.0),
    "the dendrite's end": lambda k: ({}, LEN / 2),
}


@pytest.mark.parametrize("name", SITES)
def test_an_axon_on_any_site_of_a_dendrite_nears_theory(name):
    lam, lam_axon = theory.length_constant(D), theory.length_constant(1.0)
    load = theory.endless(1.0) * math.tanh(100.0 / lam_axon)
    errors = []
    for n, k in zip(theory.COUNTS, (2, 6, 18), strict=True):
        site, place = SITES[name](k)
        rise = settled(cable(n, site=site))
        # from the soma to the site: a cable that ends in the rest of the
        # dendrite and the axon; then along the sealed axon
        rest = math.tanh((LEN / 2 - place) / lam)
        ends_in = rest + load / theory.endless(D)
        x = place / lam
        want = 1.0 / (math.cosh(x) + ends_in * math.sinh(x))
        want /= math.cosh(100.0 / lam_axon)
        errors.append(rise[-1] / rise[0] / want - 1.0)
    orders = theory.orders(errors)
    print(name, errors, orders)
    assert abs(errors[-1]) < 1e-3
    assert np.all(np.abs(orders - 2.0) < 0.15)
