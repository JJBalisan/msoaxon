"""Densities by the distance from the soma (#629)."""

import math
import re

import numpy as np
import pytest
from scipy import integrate

from msoaxon import _cable

GM = 5e-4  # [S/cm^2]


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


TWO = [(0.0, 10.0), (10.0, 20.0)]
REFUSED = [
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
