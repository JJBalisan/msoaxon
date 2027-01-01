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
    (lambda: _cable.split([{**SOMA, "nseg": 2}]), "section 1: the first"),
    (lambda: _cable.split([SOMA, SOMA]), "section 2: the first section"),
    (lambda: _cable.split([{**SOMA, "L": 0.0}]), "section 1: L must be"),
    (lambda: _cable.split([{**SOMA, "diam": np.nan}]), "section 1: diam"),
    (lambda: _cable.split([SOMA, {**AXON, "nseg": 0}]), "nseg must be >= 1"),
    (lambda: _cable.split([SOMA, {**AXON, "nseg": 2.5}]), "section 2: nseg"),
    (lambda: _cable.split([SOMA, {**AXON, "nseg": 10**6}]), "more compartm"),
    (lambda: _cable.split([SOMA, {**AXON, "nseg": 1}]), "1 to 1, got 2"),
    (
        lambda: _cable.split([SOMA, {**AXON, "nseg": 1, "parent": 1, "at": 2}]),
        "section 2: at must be a compartment of section 1, 1 to 1, got 2",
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


# The review of #629 (Antigravity, 1 January 2027): each was wrong before.


def test_an_exponential_far_from_the_soma_keeps_its_digits():
    # its mean over 300 to 350 um, written from the two ends
    for length in (8.0, 10.0):
        rule = {"rule": "exponential", "gbar": 1.0, "length": length}
        got = _cable.density(rule, [(0.0, 10.0), (300.0, 350.0)])[1]
        want = length * (math.exp(-300 / length) - math.exp(-350 / length)) / 50
        assert got == pytest.approx(want, rel=1e-12)
    rule = {"rule": "exponential", "gbar": 10.0, "length": 1e6}
    assert _cable.density(rule, [(0.0, 10.0)])[0] == pytest.approx(
        -1e6 * math.expm1(-1e-5), rel=1e-12
    )
    rule = {"rule": "line", "gbar": 1.0, "slope": 1e-3}
    got = _cable.density(rule, [(1e5, 1e5 + 1.0)])[0]
    assert got == pytest.approx(1.0 + 1e-3 * (1e5 + 0.5), rel=1e-15)


def test_a_rule_is_asked_only_where_it_applies():
    rule = {"rule": "exponential", "gbar": 1e-3, "length": -1.0, "end": 10.0}
    far = [(0.0, 10.0), (10.0, 2000.0)]
    assert _cable.density(rule, far, "centre")[1] == 0.0
    assert _cable.density(rule, far)[1] == 0.0
    rule["end"] = 1000.0
    assert _cable.density(rule, [(0.0, 10.0), (1000.0, 1100.0)])[1] == 0.0
    # a step that is below 0 only from the compartment's far end on
    rule = {"rule": "step", "gbar": 1.0, "gbar_far": -1.0, "at": 20.0}
    assert _cable.density(rule, TWO).tolist() == [1.0, 1.0]


def test_the_borders_of_a_rule_belong_to_it():
    # a step takes its far value at `at` itself (M1)
    rule = {**STEP, "at": 15.0}
    assert _cable.density(rule, TWO, "centre").tolist() == [GM, 4 * GM]
    assert _cable.density(rule, [(0.0, 10.0), (15.0, 15.0)])[1] == 4 * GM
    # a compartment without a length has the value at its place (M9)
    got = _cable.density(DECAY, [(0.0, 10.0), (50.0, 50.0)])[1]
    assert got == pytest.approx(4 * GM * math.exp(-50.0 / 80.0), rel=1e-14)
    # a centre on the begin or on the end is inside (M12)
    rule = {"rule": "constant", "gbar": GM, "begin": 5.0, "end": 15.0}
    assert _cable.density(rule, TWO, "centre").tolist() == [GM, GM]


def test_a_side_branch_has_the_ra_of_its_own_compartment():  # M11
    parts = cell(9, site={"at": 2})[0]
    n = len(parts["L"])
    ra = np.linspace(100.0, 200.0, n)
    made = _cable.cylinders(parts, Ra=ra, cm=CM, gbar_lk=GM)
    (i,) = parts["side"]
    area = math.pi * (AXON["diam"] * 1e-4) ** 2 / 4
    want = area / (ra[i] * parts["L"][i] * 1e-4 / 2)
    assert made["g_ax"][i - 1] == pytest.approx(want, rel=1e-13)
    assert ra[i] != ra[0]


BRANCH = {"L": 100.0, "diam": 2.0, "nseg": 2, "role": "dendrite", "parent": 1}
FLAT = {"rule": "constant", "gbar": 1.0}
REVIEWED = [
    (lambda: _cable.density(FLAT, [(0.0, True)]), TypeError, "distance"),
    (lambda: _cable.density(FLAT, [[0, np.True_]]), TypeError, "distance"),
    (
        lambda: _cable.density(FLAT, memoryview(np.array([[0.0, 10.0]]))),
        TypeError,
        "distance",
    ),
    (
        lambda: _cable.density(FLAT, None),
        ValueError,
        "distance must be (near, far) [um] of each compartment, got None",
    ),
    (
        lambda: _cable.density(FLAT, [[0.0, 10.0], [10.0]]),
        ValueError,
        "distance[1] must be (near, far), two numbers, got 1 of them",
    ),
    (
        lambda: _cable.density(FLAT, [0.0, 10.0]),
        ValueError,
        "distance[0] must be (near, far), two numbers, got 0.0",
    ),
    (
        lambda: _cable.density(FLAT, [(-5.0, 10.0)]),
        ValueError,
        "distance[0] must be (near, far) with 0 <= near <= far <= 1e+06 "
        "um, got (-5.0, 10.0)",
    ),
    (
        lambda: _cable.density(FLAT, [(0.0, 1e7)]),
        ValueError,
        "distance[0] must be (near, far) with 0 <= near <= far <= 1e+06",
    ),
    (
        lambda: _cable.density({**DECAY, "length": -0.01}, TWO),
        ValueError,
        "the rule gives compartment 1 a density of inf: it must be",
    ),
    (
        lambda: _cable.density({**DECAY, "length": 1e308}, TWO),
        ValueError,
        "rule: length must not be 0: from 0.001 to 1e+06 um, above or "
        "below 0, got 1e+308",
    ),
    (
        lambda: _cable.density({**STEP, "at": -1e20}, TWO),
        ValueError,
        "rule: at must be from 0 to 1e+06, got -1e+20",
    ),
    (
        lambda: _cable.density({"rule": "constant", "gbar": 1e308}, TWO),
        ValueError,
        "rule: gbar must be from -1000 to 1000, got 1e+308",
    ),
    (
        lambda: _cable.density({"rule": "line", "gbar": 1, "slope": 1e9}, TWO),
        ValueError,
        "rule: slope must be from -1000 to 1000, got 1000000000.0",
    ),
    (lambda: _cable.split([]), ValueError, "sections must be a list of dicts"),
    (
        lambda: _cable.split([{**SOMA, "at": 1}]),
        ValueError,
        'section 1: the first section, and no other, is the "soma", '
        "with nseg 1, no parent and no at",
    ),
    (
        lambda: _cable.split([SOMA, {**BRANCH, "role": "banana"}]),
        ValueError,
        'section 2: role must be "soma", "dendrite" or "axon", got \'banana\'',
    ),
    (
        lambda: _cable.split([SOMA, {**BRANCH, "role": 123}]),
        ValueError,
        'section 2: role must be "soma", "dendrite" or "axon", got 123',
    ),
    (
        lambda: _cable.split([SOMA, {**BRANCH, "L": 1e6}]),
        ValueError,
        "section 2: its far end is more than 1e+06 um from the soma",
    ),
    (
        lambda: _cable.cylinders(
            cell(9, site={"at": 2})[0],
            Ra=[150.0] * 9 + [1e-318] + [150.0] * 8,  # the branch's first
            cm=CM,
            gbar_lk=GM,
        ),
        ValueError,
        "g_ax",
    ),
]


@pytest.mark.filterwarnings("ignore:Ra of part")
@pytest.mark.parametrize("case", range(len(REVIEWED)))
def test_what_the_review_found_is_refused_by_name(case):
    call, kind, said = REVIEWED[case]
    with pytest.raises(kind, match=re.escape(said)):
        call()


# The review of the repairs of #629 (Antigravity, 1 January 2027).


def test_no_channel_is_no_channel_at_any_length():
    rule = {"rule": "exponential", "gbar": 0.0, "length": -0.01}
    flat = {"rule": "constant", "gbar": 1.0}
    for take in ("mean", "centre"):
        assert _cable.density(rule, [(0.0, 10.0)], take).tolist() == [0.0]
    with pytest.raises(ValueError, match=re.escape("distance[2] must be fin")):
        _cable.density(flat, [(0.0, 1.0), (1.0, 2.0), (2.0, math.nan)])
    # an end has no upper bound: it is where the rule stops
    assert _cable.density({**flat, "end": 1e7}, TWO).tolist() == [1.0, 1.0]
    assert "end has no upper bound" in " ".join(_cable.__doc__.split())


def test_a_rule_taken_at_the_centres_is_asked_at_the_centres_only():
    # a line that is above 0 at each centre, 5 and 15 um, and below 0
    # from 18 um on, inside the second compartment
    rule = {"rule": "line", "gbar": 0.018, "slope": -0.001}
    ends = [(0.0, 10.0), (10.0, 20.0)]
    found = _cable.density(rule, ends, "centre")
    assert found.tolist() == pytest.approx([0.013, 0.003], rel=1e-12)
    # the mean is of the whole compartment, which the rule must cover
    with pytest.raises(ValueError, match="compartment 2 a density of -0.002"):
        _cable.density(rule, ends, "mean")
    # a centre below 0 is refused as before
    with pytest.raises(ValueError, match="compartment 2 a density of -0.00"):
        _cable.density({**rule, "gbar": 0.012}, ends, "centre")
