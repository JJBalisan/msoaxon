"""Cables of many compartments, and densities that change along them (#629).

Private: no name here is public before the general cell is (#622).

split() turns sections (a soma, dendrites, an axon) into parts, each
section cut into nseg equal compartments; cylinders() makes of them what
multi.tree() takes. density() gives each compartment a channel density by a
rule of its distance from the soma. The words and units are NEURON's: L
and diam [um], nseg, gbar [S/cm^2], distance [um].

The distance of a place is the length of the path to it from the middle
of the soma, along the tree. A section begins at the far end of its
parent, which is where multi.cylinders() joins a part to its parent: half
of each in series. Or, with `at`, it is a side branch on the middle of a
compartment of its parent, with its own half alone in series, as NEURON
connects a section to a place inside another. (With the parent's half in
series too, a cable with a side branch converges with the length of a
compartment and not with its square: tests/test_cable.py.)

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

from msoaxon import _checks, _general, multi

RULES = {
    "constant": (),
    "step": ("gbar_far", "at"),
    "line": ("slope",),
    "exponential": ("length",),
}
_SECTION = (("L", "diam", "nseg", "role"), ("parent", "at"))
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
            as split() gives them: distance[i] = (near, far).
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


def split(sections: Any) -> dict[str, Any]:
    """Cuts sections into compartments for multi.cylinders() and tree().

    Args:
        sections: A list of dicts, the soma first:
            L, diam: the section's length and diameter [um].
            nseg: into how many equal compartments it is cut; 1 for the
                soma.
            role: "soma", "dendrite" or "axon" (multi.tree()).
            parent: the number of the section it hangs on (1-indexed),
                an earlier one; not for the soma.
            at: the compartment of the parent on whose middle it hangs,
                as a side branch, 1 to the parent's nseg; left out: it
                hangs on the parent's far end. So an axon hangs on any
                compartment of a dendrite, or on the soma.

    Returns:
        "roles", "parents", "L" and "diam" of every compartment, and
        "side", the compartments that begin a side branch (0-based):
        for multi.tree(roles=roles, **cylinders(parts, ...)). And
        "distance": the (near, far) distances [um] of each compartment
        from the middle of the soma, for density(). The soma's is
        (0, L / 2).

    Raises:
        ValueError: For sections that are not as described, by number.
        TypeError: For a value that is no plain number.
    """
    if type(sections) is not list or not sections:
        raise TypeError("sections must be a list of dicts, the soma first")
    roles, parents, lengths, diams, ends, side = [], [], [], [], [], []
    first: list[int] = []  # the first compartment of each section, 0-based
    for i, section in enumerate(sections):
        where = f"sections[{i + 1}]"
        _general._keys(section, where, *_SECTION)
        nseg = _checks.count(f"{where}: nseg", section["nseg"])
        soma = section["role"] == "soma"
        if (i == 0) != soma or (soma and (nseg > 1 or "parent" in section)):
            raise ValueError(
                f'{where}: the first section, and no other, is the "soma", '
                "with nseg 1 and no parent"
            )
        if len(roles) + nseg > _general.MAX_COMPARTMENTS:
            raise ValueError(f"{where}: more compartments than a cell may have")
        length = _general._number(f"{where}: L", section["L"], *_UM) / nseg
        near = 0.0
        if not soma:
            up = _checks.whole(f"{where}: parent", section.get("parent"))
            if not 1 <= up <= i:
                raise ValueError(
                    f"{where}: parent must be an earlier section, 1 to {i}, "
                    f"got {up}"
                )
            most = first[up] - first[up - 1]
            at = _checks.whole(f"{where}: at", section.get("at", most))
            if not 1 <= at <= most:
                raise ValueError(
                    f"{where}: at must be a compartment of section {up}, 1 "
                    f"to {most}, got {at}"
                )
            on = first[up - 1] + at - 1  # the compartment, 0-based
            parents.append(on + 1)
            near = ends[on][1]
            if "at" in section:  # the soma's middle is the distance 0
                near = sum(ends[on]) / 2 if on else 0.0
                side.append(len(roles))
            parents += range(len(roles) + 1, len(roles) + nseg)
        first[i:] = [len(roles), len(roles) + nseg]
        roles += [section["role"]] * nseg
        lengths += [length] * nseg
        diam = _general._number(f"{where}: diam", section["diam"], *_UM)
        diams += [diam] * nseg
        half = 0.5 if soma else 1.0
        ends += [
            (near + k * half * length, near + (k + 1) * half * length)
            for k in range(nseg)
        ]
    return {
        "roles": roles,
        "parents": parents,
        "L": np.array(lengths),
        "diam": np.array(diams),
        "distance": np.array(ends),
        "side": side,
    }


def cylinders(parts: dict[str, Any], **values: Any) -> dict[str, np.ndarray]:
    """multi.cylinders() of split()'s parts, with its side branches.

    Args:
        parts: What split() returned.
        **values: Ra, cm and the gbar_* of multi.cylinders().

    Returns:
        What multi.cylinders() returns. The edge of a side branch has
        the conductance of the branch's own first half alone [S]. With
        "axial" in the parts (_swc.read()), every edge is made of the
        far half of the parent and the near half of the part as given
        there [1/um], times Ra.
    """
    names = ("parents", "L", "diam")
    made = multi.cylinders(**{key: parts[key] for key in names}, **values)
    ra = np.broadcast_to(values["Ra"], len(parts["L"]))  # checked above
    for i in parts["side"]:
        area = math.pi * (parts["diam"][i] * 1e-4) ** 2 / 4  # [cm^2]
        made["g_ax"][i - 1] = area / (ra[i] * parts["L"][i] * 1e-4 / 2)
    if "axial" in parts:  # pieces that taper (_swc): their own halves
        half = np.asarray(parts["axial"]) * ra[:, None] * 1e4  # [Ohm]
        up = np.array(parts["parents"], dtype=int) - 1
        made["g_ax"] = 1.0 / (half[1:, 0] + half[up, 1])
    return made
