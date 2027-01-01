"""Cables of many compartments, and densities that change along them (#629).

Private: no name here is public before the general cell is (#622).

density() gives each compartment of a cell a channel density by a
rule of its distance from the soma. The words and units are NEURON's: L
and diam [um], nseg, gbar [S/cm^2], distance [um].

The distance of a place is the length of the path to it from the middle
of the soma, along the tree.

A rule is a dict. gbar(x) at the distance x [um]:

    {"rule": "constant", "gbar": g}                   g
    {"rule": "step", "gbar": g, "gbar_far": f,        g before x = at,
     "at": a}                                         f from there on
    {"rule": "line", "gbar": g, "slope": s}           g + s * x
    {"rule": "exponential", "gbar": g, "length": l}   g * exp(-x / l)

and, in any rule, "begin" and "end" [um]: no channel before and after.

Every rule gives a compartment the MEAN of gbar(x) over its length, by
the rule's integral, not the value at its centre. So the whole
conductance of a cable is exact for any nseg. For a constant and a line
the two are the same number. For a step the mean converges with the
square of a compartment's length and the centre value only with the
length. For an exponential both converge with the square: the mean is
the nearer in the attenuation along the cable in every case tried, and
the centre value is sometimes the nearer in the input resistance, where
its error can cancel the cable's own, and sometimes seven times farther
(tests/test_cable.py measures these). take="centre" is kept for that
comparison.
"""

import math
from typing import Any

import numpy as np

from msoaxon import _general

RULES = {
    "constant": (),
    "step": ("gbar_far", "at"),
    "line": ("slope",),
    "exponential": ("length",),
}
_UM = (1e-3, 1e6)  # [um]: a length or a diameter


def _value(rule: dict[str, float], x: np.ndarray) -> np.ndarray:
    """The rule's gbar at the distances x [S/cm^2]."""
    g, kind = rule["gbar"], rule["rule"]
    if kind == "step":
        return np.where(x < rule["at"], g, rule["gbar_far"])
    if kind == "line":
        return g + rule["slope"] * x
    if kind == "exponential":
        return g * np.exp(-x / rule["length"])
    return g + 0.0 * x


def _integral(rule: dict[str, float], x: np.ndarray) -> np.ndarray:
    """The integral of the rule's gbar from 0 to x [S/cm^2 um]."""
    g, kind = rule["gbar"], rule["rule"]
    if kind == "step":
        far = np.maximum(x - rule["at"], 0.0)
        return g * (x - far) + rule["gbar_far"] * far
    if kind == "line":
        return g * x + 0.5 * rule["slope"] * x * x
    if kind == "exponential":
        return -g * rule["length"] * np.expm1(-x / rule["length"])
    return g * x


def density(
    rule: dict[str, Any], distance: Any, take: str = "mean"
) -> np.ndarray:
    """Returns the density of each compartment by a rule [S/cm^2].

    Args:
        rule: The rule (see the top of this file).
        distance: The distances [um] of the two ends of each compartment,
            distance[i] = (near, far).
        take: "mean" (see the top of this file) or "centre".

    Raises:
        ValueError: For a rule or distances that are not as described, a
            density that is below 0 or not finite in a compartment, and
            a rule that gives no compartment a density (its begin and
            end hold none).
        TypeError: For a value that is no plain number.
    """
    if type(rule) is not dict:
        raise TypeError("rule must be a dict")
    named = rule.get("rule")
    if type(named) is not str or named not in RULES:
        raise ValueError(f"rule: rule must be one of {', '.join(RULES)}")
    needed = ("rule", "gbar", *RULES[named])
    _general._keys(rule, f"rule ({named})", needed, ("begin", "end"))
    own = {
        key: _general._finite(f"rule: {key}", rule[key])
        for key in ("gbar", *RULES[named])
    }
    if own.get("length") == 0.0:
        raise ValueError("rule: length must not be 0")
    begin = _general._number("rule: begin", rule.get("begin", 0.0), 0, _UM[1])
    end = _general._number("rule: end", rule.get("end", math.inf), 0, math.inf)
    ends = _general._floats("distance", np.ravel(distance), None, "end")
    near, far = ends[0::2], ends[1::2]
    if np.shape(distance) != (len(near), 2) or (far < near).any():
        raise ValueError("distance must be (near, far) of each compartment")
    if take not in ("mean", "centre"):
        raise ValueError('take must be "mean" or "centre"')
    own["rule"] = named
    lo, hi = np.clip(near, begin, end), np.clip(far, begin, end)
    mid = 0.5 * (near + far)
    # a compartment without a length has the value at its place
    has = (hi > lo) if take == "mean" else (mid >= begin) & (mid <= end)
    has |= (far == near) & (near >= begin) & (near <= end)
    if not has.any():
        raise ValueError(
            "the rule gives no compartment a density: none is between "
            f"its begin, {begin:g} um, and its end, {end:g} um"
        )
    with np.errstate(all="ignore"):
        found = has * _value(own, mid)
        if take == "mean":
            whole = (_integral(own, hi) - _integral(own, lo)) / (far - near)
            found = np.where(far > near, whole, found)
        # a line can fall below 0 inside a compartment whose mean is above
        least = np.minimum(
            found, has * np.minimum(*_value(own, np.array([lo, hi])))
        )
    for i in np.flatnonzero(~(np.isfinite(found) & (least >= 0.0))):
        raise ValueError(
            f"the rule gives compartment {i + 1} a density of "
            f"{min(found[i], least[i])}: it must be finite and 0 or more"
        )
    return found
