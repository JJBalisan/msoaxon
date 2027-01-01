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

Where the error falls only with the length of a compartment, not with
its square (measured in the review of #629):

- two or more sections on the far end of one parent, without `at` (a
  dendrite that forks; three dendrites on a soma that shrinks with
  them): multi.cylinders() puts the parent's half in series with each;
- `at` as the first or the last compartment, meant as the parent's end:
  the place is the compartment's middle, which moves as nseg grows;
- a soma that shrinks with the compartments, with a dendrite of another
  diameter on its end.

A section is a cylinder. A piece that tapers has the area of one
cylinder and the axial resistance of another, and a resistance for each
of its halves. So a section of one compartment may have `axial_diam`:
the diameters [um] of the two cylinders that have, over half its
length, the axial resistance of its near and of its far half. Only the
edges read it: the area, the capacitance, the densities and the length
constant stay those of L and diam. The near half is in the edge to the
section's parent, also for a side branch. The far half is in the edge
to each section on its far end. A side branch on its middle takes
neither. The soma has none: its near half would be in no edge.

And the soma is one compartment (nseg 1). A soma of another size than
its dendrites is so a lumped one: the cable converges with the square
to that cell, not to a soma that is itself a cable.

Bounds, wide enough for any cell: a length, a diameter and the length
of an exponential from 0.001 to 1e6 um; a distance, `at` and begin
from 0 to 1e6 um (end has no upper bound: it is where the rule
stops); gbar, gbar_far and slope [S/cm^2 um] from -1000 to 1000.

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
AXIAL = "axial_diam"  # the key's one name: see split()
_SECTION = (("L", "diam", "nseg", "role"), ("parent", "at", AXIAL))
_UM = (1e-3, 1e6)  # [um]: a length or a diameter; 0 to 1e6: a distance
_DENSE = 1e3  # [S/cm^2]: a density, and a slope [S/cm^2 um], from -1e3


def _value(
    rule: dict[str, float], x: np.ndarray, left: bool = False
) -> np.ndarray:
    """The rule's gbar at the distances x [S/cm^2]; left: just before x."""
    g, kind = rule["gbar"], rule["rule"]
    if kind == "step":
        before = x <= rule["at"] if left else x < rule["at"]
        return np.where(before, g, rule["gbar_far"])
    if kind == "line":
        return g + rule["slope"] * x
    if kind == "exponential":
        return g * np.exp(-x / rule["length"])
    return g + 0.0 * x


def _mean(rule: dict[str, float], lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """The mean of the rule's gbar from lo to hi > lo [S/cm^2].

    From the compartment's own ends, not as a difference of two
    integrals from 0, which loses the digits far from the soma.
    """
    g, kind = rule["gbar"], rule["rule"]
    if kind == "step":
        at = np.clip(rule["at"], lo, hi)
        return (g * (at - lo) + rule["gbar_far"] * (hi - at)) / (hi - lo)
    if kind == "line":
        return g + rule["slope"] * 0.5 * (lo + hi)
    if kind == "exponential":
        # from the end with the larger value: w is the width, above 0
        length = rule["length"]
        w = np.maximum((hi - lo) / abs(length), 1e-300)
        top = lo if length > 0.0 else hi
        return g * np.exp(-top / length) * -np.expm1(-w) / w
    return g + 0.0 * lo


def _ends(distance: Any) -> tuple[np.ndarray, np.ndarray]:
    """The near and far ends of each compartment: the one form taken."""
    _checks.only_plain("distance", distance)
    rows = distance
    if type(rows) is np.ndarray and rows.ndim == 2:
        rows = rows.tolist()
    if type(rows) is not list and type(rows) is not tuple:
        raise ValueError(
            "distance must be (near, far) [um] of each compartment, got "
            f"{_checks.shown(distance)}"
        )
    for i, row in enumerate(rows):
        pair = type(row) is list or type(row) is tuple
        if not pair or len(row) != 2:
            raise ValueError(
                f"distance[{i}] must be (near, far), two numbers, got "
                f"{f'{len(row)} of them' if pair else _checks.shown(row)}"
            )
    flat = [x for row in rows for x in row]
    for j, x in enumerate(flat):
        if isinstance(x, float | np.floating) and not math.isfinite(x):
            raise ValueError(f"distance[{j // 2}] must be finite, got {x}")
    ends = _general._floats("distance", flat, None, "end")
    near, far = ends[0::2], ends[1::2]
    for i in np.flatnonzero(~((near >= 0.0) & (near <= far) & (far <= _UM[1]))):
        raise ValueError(
            f"distance[{i}] must be (near, far) with 0 <= near <= far <= "
            f"{_UM[1]:g} um, got ({near[i]}, {far[i]})"
        )
    return near, far


def density(
    rule: dict[str, Any],
    distance: Any,
    take: str = "mean",
    only: np.ndarray | None = None,
) -> np.ndarray:
    """Returns the density of each compartment by a rule [S/cm^2].

    Args:
        rule: The rule (see the top of this file).
        distance: The distances [um] of the two ends of each compartment,
            as split() gives them: distance[i] = (near, far).
        take: "mean" (see the top of this file) or "centre".
        only: Which compartments the rule is for, as an array of bools;
            None: all. The others get 0 and are not checked.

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
    limits = {"at": (0.0, _UM[1]), "length": (-math.inf, math.inf)}
    own = {
        key: _general._number(
            f"rule: {key}", rule[key], *limits.get(key, (-_DENSE, _DENSE))
        )
        for key in ("gbar", *RULES[named])
    }
    if not _UM[0] <= abs(own.get("length", 1.0)) <= _UM[1]:
        raise ValueError(
            f"rule: length must not be 0: from {_UM[0]:g} to {_UM[1]:g} "
            f"um, above or below 0, got {own['length']:g}"
        )
    begin = _general._number("rule: begin", rule.get("begin", 0.0), 0, _UM[1])
    end = _general._number("rule: end", rule.get("end", math.inf), 0, math.inf)
    near, far = _ends(distance)
    if take not in ("mean", "centre"):
        raise ValueError('take must be "mean" or "centre"')
    own["rule"] = named
    if own["gbar"] == 0.0 and named == "exponential":
        own["rule"] = "constant"  # no channel: 0 times inf is no number
    lo, hi = np.clip(near, begin, end), np.clip(far, begin, end)
    mid = 0.5 * (near + far)
    # a compartment without a length has the value at its place
    has = (hi > lo) if take == "mean" else (mid >= begin) & (mid <= end)
    has |= (far == near) & (near >= begin) & (near <= end)
    if only is not None:
        has &= only
    if not has.any():
        raise ValueError(
            "the rule gives no compartment a density: none is between "
            f"its begin, {begin:g} um, and its end, {end:g} um"
        )
    found, least = np.zeros(len(near)), np.zeros(len(near))
    # asked only where the rule applies: at the middle, or as the mean
    point = has if take == "centre" else has & (far == near)
    wide = has & (far > near)
    with np.errstate(all="ignore"):
        found[point] = _value(own, mid[point])
        lo, hi, width = lo[wide], hi[wide], (far - near)[wide]
        if take == "mean":
            found[wide] = _mean(own, lo, hi) * ((hi - lo) / width)
            # a line can fall below 0 inside a compartment whose mean is
            # above. "centre" asks the rule at the centres only
            least[wide] = np.minimum(
                _value(own, lo), _value(own, hi, left=True)
            )
    least = np.minimum(least, found)
    for i in np.flatnonzero(~(np.isfinite(found) & (least >= 0.0))):
        raise ValueError(
            f"the rule gives compartment {i + 1} a density of "
            f"{least[i] if np.isfinite(found[i]) else found[i]}: it must "
            "be finite and 0 or more"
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
            axial_diam: two numbers, for its near and its far half: the
                diameter [um] of the cylinder that has, over half of L,
                the axial resistance of that half. Left out: diam. It
                needs nseg 1 and is not for the soma.

    Returns:
        "roles", "parents", "L" and "diam" of every compartment, and
        "side", the compartments that begin a side branch (0-based):
        for multi.tree(roles=roles, **cylinders(parts, ...)). And
        "distance": the (near, far) distances [um] of each compartment
        from the middle of the soma, for density(). The soma's is
        (0, L / 2). With an axial_diam in any section also "axial",
        the integral of dx / (pi r^2) over the two halves of every
        compartment [1/um], and "given", the compartments that have
        the key (0-based).

    Raises:
        ValueError: For sections that are not as described, by number.
        TypeError: For a value that is no plain number.
    """
    if type(sections) is not list:
        raise TypeError("sections must be a list of dicts, the soma first")
    if not sections:
        raise ValueError("sections must be a list of dicts: it is empty")
    roles, parents, lengths, diams, ends, side = [], [], [], [], [], []
    first: list[int] = []  # the first compartment of each section, 0-based
    for i, section in enumerate(sections):
        where = f"section {i + 1}"
        _general._keys(section, where, *_SECTION)
        nseg = _checks.count(f"{where}: nseg", section["nseg"])
        role = section["role"]
        if type(role) is not str or role not in ("soma", "dendrite", "axon"):
            raise ValueError(
                f'{where}: role must be "soma", "dendrite" or "axon", got '
                f"{_checks.shown(role)}"
            )
        soma = role == "soma"
        bare = nseg == 1 and "parent" not in section and "at" not in section
        if (i == 0) != soma or (soma and not bare):
            raise ValueError(
                f'{where}: the first section, and no other, is the "soma", '
                "with nseg 1, no parent and no at"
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
        if ends[-1][1] > _UM[1]:
            raise ValueError(
                f"{where}: its far end is more than {_UM[1]:g} um from the soma"
            )
    parts = {
        "roles": roles,
        "parents": parents,
        "L": np.array(lengths),
        "diam": np.array(diams),
        "distance": np.array(ends),
        "side": side,
    }
    return parts | _axial(sections, first, parts)


def _axial(
    sections: list[dict[str, Any]], first: list[int], parts: dict[str, Any]
) -> dict[str, Any]:
    """Returns split()'s "axial" and "given", if a section has AXIAL.

    Args:
        sections: The sections, checked but for AXIAL.
        first: The first compartment of each section, 0-based, and
            after the last the number of all.
        parts: The other parts of split().
    """
    given: dict[int, tuple[float, float]] = {}
    for i, section in enumerate(sections):
        if AXIAL in section:
            if i == 0 or first[i + 1] - first[i] != 1:
                raise ValueError(
                    f"section {i + 1}: {AXIAL} needs nseg 1 and is not "
                    "for the soma: it is of the two halves of one "
                    "compartment"
                )
            given[first[i]] = _halves(f"section {i + 1}", section[AXIAL])
    if not given:
        return {}
    diam = np.repeat(parts["diam"][:, None], 2, axis=1)  # [um]
    diam[list(given)] = list(given.values())
    axial = 2.0 * parts["L"][:, None] / (math.pi * diam**2)  # [1/um]
    return {"axial": axial, "given": list(given)}


def _halves(where: str, value: Any) -> tuple[float, float]:
    """Returns the two diameters of a section's axial_diam [um]."""
    _checks.only_plain(f"{where}: {AXIAL}", value)
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, list | tuple) or len(value) != 2:
        raise ValueError(
            f"{where}: {AXIAL} must be two numbers [um], for the near "
            f"and the far half, got {_checks.shown(value)}"
        )
    near, far = (
        _general._number(f"{where}: {AXIAL}", one, *_UM) for one in value
    )
    return near, far


def cylinders(parts: dict[str, Any], **values: Any) -> dict[str, np.ndarray]:
    """multi.cylinders() of split()'s parts, with its side branches.

    Args:
        parts: What split() returned.
        **values: Ra, cm and the gbar_* of multi.cylinders().

    Returns:
        What multi.cylinders() returns, the side branches given to it
        as its `side`. With "axial" in the parts (_swc.read(), or a
        section with axial_diam), an edge is made of the far half of
        the parent and the near half of the part as given there
        [1/um], times Ra; for a side branch of its own near half
        alone. With "given" in the parts only the edges of those
        compartments are: every other edge is multi.cylinders()'s own,
        to the bit.
    """
    names = ("parents", "L", "diam")
    side = [i + 1 for i in parts["side"]]
    made = multi.cylinders(
        **{key: parts[key] for key in names}, **values, side=side
    )
    ra = np.broadcast_to(values["Ra"], len(parts["L"]))  # checked above
    if "axial" in parts:  # pieces that taper (_swc): their own halves
        half = np.asarray(parts["axial"]) * ra[:, None] * 1e4  # [Ohm]
        up = np.array(parts["parents"], dtype=int) - 1
        above = half[up, 1]  # the far half of each part's parent
        branch = np.zeros(len(up) + 1, dtype=bool)
        branch[parts["side"]] = True
        above[branch[1:]] = 0.0  # a side branch: its own half alone
        with np.errstate(all="ignore"):
            edges = 1.0 / (half[1:, 0] + above)
        if "given" in parts:  # only the edges that such a half is in
            has = np.zeros(len(up) + 1, dtype=bool)
            has[parts["given"]] = True
            edges = np.where(
                has[1:] | (has[up] & ~branch[1:]), edges, made["g_ax"]
            )
        made["g_ax"] = edges
        ok = np.isfinite(made["g_ax"]) & (made["g_ax"] > 0.0)
        for i in np.flatnonzero(~ok):
            raise ValueError(
                f"g_ax of part {i + 2} must be finite and above 0, got "
                f"{made['g_ax'][i]}"
            )
    return made
