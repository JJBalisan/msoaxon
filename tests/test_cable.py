"""Cables of many compartments and densities by distance (#629).

The theory here is the cable equation's, written out in this file: a
cylinder of diameter d with the axial resistivity Ra and the membrane
conductance gm has the length constant sqrt(d / (4 Ra gm)), the input
conductance of an endless one (pi / 2) d^1.5 sqrt(gm / Ra), and the time
constant cm / gm. The cell of most tests is one straight cylinder with
the soma as its middle compartment, so a current into the soma sees two
sealed cables of half the length.
"""

import math
import re

import numpy as np
import pytest
from scipy import integrate

from msoaxon import _cable, _general, multi

RA, CM, GM = 150.0, 1.0, 5e-4  # [Ohm cm], [uF/cm^2], [S/cm^2]
D, LEN = 2.0, 600.0  # [um]
AXON = {"L": 100.0, "diam": 1.0, "role": "axon", "parent": 2}
TAU = CM * 1e-6 / GM * 1e3  # [ms]
COUNTS = (9, 27, 81)  # each three times finer


def length_constant(d):  # [um]
    return 1e4 * math.sqrt(d * 1e-4 / (4 * RA * GM))


def endless(d):  # input conductance of an endless cylinder [nS]
    return math.pi / 2 * (d * 1e-4) ** 1.5 * math.sqrt(GM / RA) * 1e9


def cell(n, rule=None, take="mean", site=None, sections=None):
    """The cylinder in n compartments; with `site`, an axon that hangs
    on the first dendrite as the site says.
    """
    h = LEN / n
    dendrite = {"L": (LEN - h) / 2, "diam": D, "nseg": n // 2, "parent": 1}
    if sections is None:
        sections = [{"L": h, "diam": D, "nseg": 1, "role": "soma"}]
        sections += [{**dendrite, "role": "dendrite"}] * 2
    if site is not None:
        sections.append({**AXON, "nseg": n, **site})
    parts = _cable.split(sections)
    gbar = GM if rule is None else _cable.density(rule, parts["distance"], take)
    made = _cable.cylinders(parts, Ra=RA, cm=CM, gbar_lk=gbar)
    return parts, multi.tree(roles=parts["roles"], **made)


def steady(morph):
    """The voltage of each compartment for 1 pA into the soma [mV]."""
    g = np.diag(morph.g_lk * morph.sa)  # [nS]
    edges = zip(morph.parent, morph.child, morph.g_ax * 1e9, strict=True)
    for p, c, edge in edges:
        g[[p, c], [p, c]] += edge
        g[[p, c], [c, p]] -= edge
    return np.linalg.solve(g, np.eye(morph.n)[0])


def orders(errors):
    """The order of each fall of the error, the compartments 3 times finer."""
    ratios = np.abs(np.array(errors[:-1]) / np.array(errors[1:]))
    return np.log(ratios) / math.log(3.0)


def test_a_passive_cable_is_the_cable_equations_with_the_order_two():
    x = LEN / 2 / length_constant(D)  # a half, in length constants
    t1 = 0.3 * TAU
    # the far end at t1: the modes cos(k pi X / x) of a sealed cable, each
    # rising with the rate (1 + (k pi / x)^2) / tau
    rates = 1.0 + (np.arange(1, 4000) * math.pi / x) ** 2
    signs = (-1.0) ** np.arange(1, 4000)
    modes = 2.0 * signs * -np.expm1(-rates * t1 / TAU) / rates
    want = {
        "input resistance": 1.0 / (2.0 * endless(D) * math.tanh(x)),
        "attenuation": 1.0 / math.cosh(x),
        "end at t1": (modes.sum() - math.expm1(-t1 / TAU)) / x / 2 / endless(D),
    }
    errors = {name: [] for name in want}
    for n in COUNTS:
        _, morph = cell(n)
        v = steady(morph)
        passive = {
            **{key: getattr(morph, key) for key in ("cap", "sa", "g_ax")},
            **{"parent": morph.parent, "child": morph.child, "channels": []},
            **{"g_lk": morph.g_lk, "vlk": [0.0] * n, "rest_mv": 0.0},
        }
        stim = {"stim_type": "step", "start": 0.0, "stop": 1e9, "amp": 1.0}
        run = _general.General(passive, {}, stim).run
        tols = {"rtol": 1e-11, "atol": 1e-13}
        got = {
            "input resistance": v[0],
            "attenuation": v[n // 2] / v[0],
            "end at t1": run([0.0, t1], **tols)[1][-1, n // 2],
        }
        for name, value in want.items():
            errors[name].append(got[name] / value - 1.0)
        # the engine's steady state is the one of the matrix
        settled = run([0.0, 40 * TAU], **tols)[1][-1, :n]
        assert np.abs(settled / v - 1.0).max() < 1e-9
    for name, found in errors.items():
        print(name, found, orders(found))
        assert abs(found[-1]) < 1e-3
        assert np.all(np.abs(orders(found) - 2.0) < 0.1)


def formula(rule, x):
    if rule["rule"] == "step":
        return rule["gbar"] if x < rule["at"] else rule["gbar_far"]
    if rule["rule"] == "line":
        return rule["gbar"] + rule["slope"] * x
    if rule["rule"] == "exponential":
        return rule["gbar"] * math.exp(-x / rule["length"])
    return rule["gbar"]


STEP = {"rule": "step", "gbar": GM, "gbar_far": 4 * GM, "at": 113.0}
DECAY = {"rule": "exponential", "gbar": 4 * GM, "length": 80.0}
RULES = [
    {"rule": "constant", "gbar": 0.01},
    STEP,
    {"rule": "line", "gbar": GM, "slope": GM / 50},
    {"rule": "line", "gbar": 0.03, "slope": -1e-4, "begin": 40.0, "end": 290},
    DECAY,
    {"rule": "exponential", "gbar": GM, "length": -150.0, "begin": 100.0},
]


@pytest.mark.parametrize("rule", RULES)
def test_a_density_is_the_formulas_mean_over_the_compartment(rule):
    # compartments of many lengths, a soma's half first
    distance = np.cumsum([0.0, 11.0, *np.linspace(3.0, 40.0, 14)])
    distance = np.stack([distance[:-1], distance[1:]], axis=1)
    begin, end = rule.get("begin", 0.0), rule.get("end", math.inf)
    got = _cable.density(rule, distance)
    centre = _cable.density(rule, distance, "centre")
    for i, (near, far) in enumerate(distance):
        lo, hi = max(near, begin), min(far, end)
        cuts = [rule["at"]] if lo < rule.get("at", -1.0) < hi else None
        area = integrate.quad(lambda x: formula(rule, x), lo, hi, points=cuts)
        assert got[i] == pytest.approx(max(area[0], 0.0) / (far - near))
        mid = 0.5 * (near + far)
        value = formula(rule, mid) if begin <= mid <= end else 0.0
        assert centre[i] == pytest.approx(value, rel=1e-13)
    if rule["rule"] in ("constant", "line") and len(rule) == 3:
        assert np.allclose(got, centre, rtol=1e-13)


def reference(rule):
    """Input resistance and attenuation of the cylinder with the rule as
    its leak, by the cable equation from the sealed end to the soma.
    """
    axial = math.pi * (D * 1e-4) ** 2 / (4 * RA)  # [S cm]

    def slope(x, y):
        leak = math.pi * D * 1e-4 * formula(rule, x * 1e4)
        return [y[1] / axial, leak * y[0]]

    y = [1.0, 0.0]
    cuts = [LEN / 2 * 1e-4, rule.get("at", 0.0) * 1e-4, 0.0]
    for a, b in zip(cuts, cuts[1:], strict=False):
        if a > b:
            tols = {"rtol": 1e-12, "atol": 1e-14}
            y = integrate.solve_ivp(slope, (a, b), y, **tols).y[:, -1]
    return np.array([-y[0] / (2 * y[1]) * 1e-9, 1.0 / y[0]])


def errors_of(rule, take, counts=(*COUNTS, 243)):
    found = []
    for n in counts:
        v = steady(cell(n, rule, take)[1])
        found.append(np.array([v[0], v[n // 2] / v[0]]) / reference(rule) - 1)
    return np.array(found)


def test_the_mean_is_the_better_value_of_a_compartment():
    # a step: the mean falls with the square, the centre value does not
    mean, centre = errors_of(STEP, "mean"), errors_of(STEP, "centre")
    print(orders(mean), orders(centre))
    assert np.all(np.abs(orders(mean)[1:] - 2.0) < 0.4)
    assert np.all(np.abs(mean[1:]) < 0.3 * np.abs(centre[1:]))
    assert orders(centre)[1:, 0].mean() < 1.5
    # an exponential: both fall with the square. The mean is the nearer in
    # the attenuation. In the input resistance the centre value is seven
    # times farther (30 um) or nearer (80 um: its error has the other
    # sign than the cable's own, and cancels it)
    ratios = {}
    for length in (30.0, 80.0, -150.0):
        rule = {**DECAY, "length": length}
        mean = errors_of(rule, "mean", COUNTS)
        centre = errors_of(rule, "centre", COUNTS)
        print(length, mean[-1], centre[-1], orders(mean))
        assert np.all(np.abs(orders(mean)[-1] - 2.0) < 0.1)
        assert np.all(np.abs(mean[:, 1]) < np.abs(centre[:, 1]))
        ratios[length] = abs(centre[-1, 0] / mean[-1, 0])
    assert ratios[30.0] > 5.0
    assert ratios[80.0] < 0.1
    # and the whole conductance of the cable is exact with the mean only
    parts, morph = cell(9, DECAY)
    whole = -2 * 80.0 * 4 * GM * math.expm1(-LEN / 2 / 80.0) * math.pi * D * 10
    assert (morph.g_lk * morph.sa).sum() == pytest.approx(whole, rel=1e-13)
    other = cell(9, DECAY, "centre")[1]
    assert (other.g_lk * other.sa).sum() < 0.99 * whole


def attenuations(hang):
    """The error of the attenuation from the soma to the axon's end, for
    each count of compartments and each site: hang(n, k) is where the
    axon hangs for the dendrite's compartment k, whose middle is at
    400/3 um with each count.
    """
    load = endless(AXON["diam"]) * math.tanh(100.0 / length_constant(1.0))
    errors = []
    for n, k in zip(COUNTS, (2, 6, 18), strict=True):
        for site, place in hang(n, k):
            parts, morph = cell(n, site=site)
            assert parts["distance"][-n, 0] == pytest.approx(place)
            area = math.pi * (D * LEN + AXON["diam"] * AXON["L"])
            assert morph.sa.sum() == pytest.approx(area, rel=1e-13)
            # from the soma to the site: a cable that ends in the rest of
            # the dendrite and the axon; then along the sealed axon
            x = place / length_constant(D)
            rest = math.tanh((LEN / 2 - place) / length_constant(D))
            ends_in = rest + load / endless(D)
            want = 1.0 / (math.cosh(x) + ends_in * math.sinh(x))
            want /= math.cosh(100.0 / length_constant(1.0))
            v = steady(morph)
            errors.append(v[-1] / v[0] / want - 1.0)
    return np.array(errors).reshape(3, -1)


def test_an_axon_on_another_site_keeps_the_area_and_attenuates_as_theory():
    # on the soma's middle, on a dendrite's compartment and on its end
    errors = attenuations(
        lambda n, k: (
            ({"parent": 1, "at": 1}, 0.0),
            ({"at": k}, 400.0 / 3.0),
            ({}, LEN / 2),
        )
    )
    print(errors, orders(errors))
    assert np.abs(errors[-1]).max() < 1e-3
    assert np.all(np.abs(orders(errors) - 2.0) < 0.15)
    assert np.all(np.abs(np.diff(errors[-1])) > 1e-5)  # the sites differ


def test_a_side_branch_on_the_end_of_a_compartment_has_the_order_one():
    # why `at` is the middle: hung on the far end of the compartment
    # before, as multi.cylinders() joins parts, the axon has half of that
    # compartment in series, and so has the dendrite that goes on
    half = {"L": 400.0 / 3.0, "diam": D, "role": "dendrite", "parent": 1}
    errors = []
    for n in COUNTS:
        h = LEN / n
        sections = [
            {"L": h, "diam": D, "nseg": 1, "role": "soma"},
            {**half, "L": half["L"] - h / 2, "nseg": n * 2 // 9},
            {
                **half,
                "L": LEN / 2 - half["L"],
                "nseg": n * 5 // 18,
                "parent": 2,
            },
            {**AXON, "nseg": n},
            {**half, "L": (LEN - h) / 2, "nseg": n // 2},
        ]
        morph = cell(n, sections=sections)[1]
        v = steady(morph)
        errors.append(v[-1 - n // 2] / v[0])
    print(orders(np.diff(errors)))
    assert abs(orders(np.diff(errors))[0] - 1.0) < 0.2


SOMA = {"L": 20.0, "diam": 20.0, "nseg": 1, "role": "soma"}
TWO = [(0.0, 10.0), (10.0, 20.0)]
REFUSED = [
    (lambda: _cable.split([]), "sections must be a list"),
    (lambda: _cable.split([{**SOMA, "nseg": 2}]), "sections[1]: the first"),
    (lambda: _cable.split([SOMA, SOMA]), "sections[2]: the first section"),
    (lambda: _cable.split([{**SOMA, "L": 0.0}]), "sections[1]: L must be"),
    (lambda: _cable.split([{**SOMA, "diam": np.nan}]), "sections[1]: diam"),
    (lambda: _cable.split([SOMA, {**AXON, "nseg": 0}]), "nseg must be >= 1"),
    (lambda: _cable.split([SOMA, {**AXON, "nseg": 2.5}]), "sections[2]: nseg"),
    (lambda: _cable.split([SOMA, {**AXON, "nseg": 10**6}]), "more compartm"),
    (lambda: _cable.split([SOMA, {**AXON, "nseg": 1}]), "1 to 1, got 2"),
    (
        lambda: _cable.split([SOMA, {**AXON, "nseg": 1, "parent": 1, "at": 2}]),
        "sections[2]: at must be a compartment of section 1, 1 to 1, got 2",
    ),
    (lambda: _cable.split([{**SOMA, "length": 1.0}]), "unknown key 'length'"),
    (lambda: _cable.density({"rule": "ramp", "gbar": 1.0}, TWO), "one of"),
    (lambda: _cable.density({"rule": "step", "gbar": 1.0}, TWO), "is missing"),
    (lambda: _cable.density({**STEP, "slope": 1.0}, TWO), "unknown key"),
    (lambda: _cable.density({**DECAY, "length": 0.0}, TWO), "must not be 0"),
    (lambda: _cable.density({**DECAY, "gbar": True}, TWO), "rule: gbar"),
    (lambda: _cable.density({**DECAY, "gbar": -1.0}, TWO), "compartment 1 a"),
    (lambda: _cable.density({**DECAY, "gbar": np.inf}, TWO), "rule: gbar"),
    (lambda: _cable.density({**DECAY, "length": -0.01}, TWO), "compartment 1"),
    (
        lambda: _cable.density(
            {"rule": "line", "gbar": 1.0, "slope": -0.06}, TWO
        ),
        "the rule gives compartment 2 a density of -0.19999",
    ),
    (
        lambda: _cable.density({**DECAY, "begin": 30.0}, TWO),
        "the rule gives no compartment a density: none is between its "
        "begin, 30 um, and its end, inf um",
    ),
    (lambda: _cable.density(DECAY, [(0.0, 10.0), (20.0, 10.0)]), "(near, far)"),
    (lambda: _cable.density(DECAY, TWO, "middle"), "take must be"),
]


@pytest.mark.parametrize("case", range(len(REFUSED)))
def test_what_is_not_as_described_is_refused_by_name(case):
    call, said = REFUSED[case]
    with pytest.raises((TypeError, ValueError), match=re.escape(said)):
        call()
