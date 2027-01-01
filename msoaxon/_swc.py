"""Cell shapes from SWC files (#641).

Private. msoaxon.Cell.from_swc is the public way in (#622): it takes
sections(), the shape of a file as the sections of a Cell.

read() gives the parts of _cable.split(), for _cable.cylinders() and
multi.tree(). The format is that of the SWC specification of the INCF,
https://swc-specification.readthedocs.io/en/latest/swc.html (read on
1 January 2027): text; lines that begin with # are comments; every other
line is one point with 7 columns,

    id  type  x  y  z  radius  parent

The first point has the parent -1, and a parent stands on an earlier
line than its points. x, y, z and the radius are in um, and are taken
so: nothing is scaled. diam is twice the radius. An id is 1 or more.
Bounds, wide enough for any cell: x, y and z from -1e6 to 1e6 um, a
radius from 0.0005 to 500000 um (a diameter as _cable takes it). Lines
end as on Unix, Windows or an old Mac.

Types: 1 is the soma, 2 an axon, 3 a dendrite and 4 an apical dendrite,
which is a "dendrite" here. 0 (undefined) and 5 and above (custom) are
refused, by the line: which role they have is not in the file.

The soma is ONE compartment, the first. All points of the type 1 make
it, and they must hang together, the first point among them. One point
is a sphere of its radius. Several are a chain, the piece between two
of them a cone without its tip (as the specification says), and the
areas add up; the soma of three points of NeuroMorpho.Org (the centre
and two points one radius away) so has the area of the sphere. The
compartment is the cylinder with L = diam of that area, as
multi.cylinders() takes a sphere. A soma drawn as a contour, points
around its outline, cannot be told from a chain and is read as one:
its area is then wrong.

Every other point makes one compartment: the piece from its parent to
itself, a cone without its tip between the two radii. Its area is that
of the cone's side, and "diam" is the diameter of the cylinder of the
same length and area. "axial" holds the integral of dx / (pi r^2) over
its near and its far half [1/um]; times Ra it is the resistance of the
half, so the resistance along a run of points is exact. But a point
that hangs on the soma makes no compartment: it is where a branch
begins, on the soma's surface, and its own distance to the soma's
middle is not used. Such a point without points of its own is left out.

read() makes no coarser cut: a compartment for each piece. merge() cuts
each run of pieces anew, into compartments of one length. A run is what
lies between the soma, a fork, a change of the role and an end, so a
fork stays at the end of a compartment. A border may fall inside a
cone: the area and the two halves of the axial resistance of each new
compartment are the integrals over its own length, so the area of a run
and its resistance from end to end do not change. How many: the run's
length over `longest` [um], rounded up; or, with `fraction`, its length
in length constants at a frequency over that fraction, which is NEURON's
d_lambda rule with lambda_f = 1e5 sqrt(diam / (4 pi f Ra cm)) um (Hines
and Carnevale 2001, The Neuroscientist 7:123-135; NEURON's own default
is the fraction 0.1 at 100 Hz, and an odd number).

A fork keeps the order 1 of #629: the far half of its parent is in
series with each branch (_cable.cylinders()), so the error there falls
with the length of a compartment, not with its square.
tests/test_swc_merge.py measures it.
"""

import math
import os
import re
from typing import Any

import numpy as np

from msoaxon import _cable, _checks, _general

MAX_BYTES = 64 * 2**20  # of a file
MAX_POINTS = _general.MAX_COMPARTMENTS
SAME = 1e-9  # a half this near its cylinder's diameter is the cylinder
CUT = 0.05  # of a length constant: the default length of a compartment
FREQUENCY_HZ = 100.0  # at which that length constant is taken
ROLES = {1: "soma", 2: "axon", 3: "dendrite", 4: "dendrite"}
_WHOLE = re.compile(r"[-+]?[0-9]{1,18}")
_NUMBER = re.compile(r"[-+]?([0-9]+(\.[0-9]*)?|\.[0-9]+)([eE][-+]?[0-9]+)?")
_FAR = 1e6  # [um]: x, y and z from -1e6 to 1e6
_RADIUS = (5e-4, 5e5)  # [um]: a diameter as _cable takes it
_COLUMNS = ("id", "type", "x", "y", "z", "radius", "parent")


def _point(where: str, line: str) -> tuple[int, int, tuple, float, int] | None:
    """The id, type, place, radius and parent of a line; None: no point."""
    if any("\udc80" <= letter <= "\udcff" for letter in line):
        raise ValueError(f"{where} is not UTF-8 text")
    if "\x00" in line:
        raise ValueError(f"{where} is not text: it holds a NUL byte")
    fields = line.split("#", 1)[0].split()
    if not fields:
        return None
    if len(fields) != 7:
        raise ValueError(
            f"{where} has {len(fields)} columns; a point has 7: "
            f"{', '.join(_COLUMNS)}"
        )
    for name, field in zip(_COLUMNS, fields, strict=True):
        whole = name in ("id", "type", "parent")
        if not (_WHOLE if whole else _NUMBER).fullmatch(field):
            raise ValueError(
                f"{where}: {name} must be a {'whole ' * whole}number, got "
                f"{field[:30]!r}"
            )
    place = tuple(float(field) for field in fields[2:5])
    radius = float(fields[5])
    if not all(abs(x) <= _FAR for x in place):
        raise ValueError(
            f"{where}: x, y and z must be finite, from {-_FAR:g} to {_FAR:g} um"
        )
    if not _RADIUS[0] <= radius <= _RADIUS[1]:
        raise ValueError(
            f"{where}: the radius must be finite and above 0, got {radius}: "
            f"from {_RADIUS[0]:g} to {_RADIUS[1]:g} um"
        )
    return int(fields[0]), int(fields[1]), place, radius, int(fields[6])


def _above(where: str, point: tuple, seen: dict[int, int]) -> int | None:
    """The number of the point's parent; None for the first point."""
    ident, sort, _, _, up = point
    if sort not in ROLES:
        raise ValueError(
            f"{where}: type {sort} is not read; 1 is the soma, 2 an "
            "axon, 3 and 4 a dendrite"
        )
    if ident < 1:
        raise ValueError(f"{where}: id must be 1 or more, got {ident}")
    if ident in seen:
        raise ValueError(f"{where}: a second point with the id {ident}")
    if not seen:
        if up != -1 or sort != 1:
            raise ValueError(
                f"{where}: the first point must be of the soma (type "
                f"1) with the parent -1, got type {sort}, parent {up}"
            )
        return None
    if up == -1:
        raise ValueError(
            f"{where}: a second tree begins here (parent -1); a file "
            "holds one cell"
        )
    if up == ident:
        raise ValueError(f"{where}: point {ident} is its own parent")
    if up not in seen:
        raise ValueError(
            f"{where}: the parent {up} of point {ident} is on no "
            "earlier line: it is missing, or comes later, or the "
            "points form a cycle"
        )
    return seen[up]


def read(path: str | os.PathLike) -> dict[str, Any]:
    """Reads the shape of a cell from an SWC file (see the top).

    Args:
        path: The file.

    Returns:
        What _cable.split() returns, a compartment for each piece,
        "side" empty, and: "axial", the two halves of each compartment
        for _cable.cylinders(); "ids", the id of the point at the far
        end of each compartment (the soma: of the first point);
        "radii", the radius at its near and at its far end [um], for
        merge().

    Raises:
        ValueError: For a file that is too large or is not as the top of
            this file describes; the message names the line.
        OSError: For a file that cannot be read.
        TypeError: For a path that is no str and no path.
    """
    with open(_named(path), "rb") as file:
        raw = file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"the file is larger than {MAX_BYTES} bytes")
    text = raw.decode("utf-8-sig", "surrogateescape")
    seen: dict[int, int] = {}  # id: the number of the point
    points: list[tuple] = []  # type, place, radius, compartment, far end
    # role, parent, L, diam, (near, far), the two halves, id of each piece
    pieces: list[tuple] = []
    soma = 0.0  # [um^2]
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for number, line in enumerate(text.split("\n"), 1):
        where = f"line {number}"
        point = _point(where, line)
        if point is None:
            continue
        if len(points) == MAX_POINTS:
            raise ValueError(f"{where}: more than {MAX_POINTS} points")
        up = _above(where, point, seen)
        ident, sort, place, radius, _ = point
        if up is None:
            seen[ident] = 0
            points.append((1, place, radius, 0, 0.0))
            continue
        above = points[up]
        h = math.dist(place, above[1])  # [um]
        side = math.pi * (above[2] + radius) * math.hypot(h, above[2] - radius)
        seen[ident] = len(points)
        if sort == 1:
            if above[0] != 1:
                raise ValueError(
                    f"{where}: a point of the soma must hang on the soma"
                )
            soma += side
            points.append((1, place, radius, 0, 0.0))
        elif above[0] == 1:  # where a branch begins, on the soma
            points.append((sort, place, radius, 0, 0.0))
        else:
            if h == 0.0:
                raise ValueError(
                    f"{where}: point {ident} is at the place of its "
                    "parent: a piece needs a length"
                )
            far = above[4] + h
            points.append((sort, place, radius, len(pieces) + 1, far))
            half = 0.5 * h / (math.pi * 0.5 * (above[2] + radius))
            pieces.append(
                (
                    ROLES[sort],
                    above[3] + 1,
                    h,
                    side / (math.pi * h),
                    (above[4], far),
                    (half / above[2], half / radius),
                    ident,
                    (above[2], radius),
                )
            )
    if not points:
        raise ValueError("the file has no point, so no soma")
    size = math.sqrt((soma or 4.0 * math.pi * points[0][2] ** 2) / math.pi)
    whole = ("soma", 0, size, size, (-0.5 * size, 0.0))
    whole += ((2.0 / (math.pi * size),) * 2, next(iter(seen)))
    whole += ((0.5 * size,) * 2,)
    roles, parents, lengths, diams, ends, axial, ids, radii = zip(
        whole, *pieces, strict=True
    )
    return {
        "roles": list(roles),
        "parents": list(parents[1:]),
        "L": np.array(lengths),
        "diam": np.array(diams),
        "distance": np.array(ends) + 0.5 * size,
        "side": [],
        "axial": np.array(axial),
        "ids": list(ids),
        "radii": np.array(radii),
    }


def _named(path: Any) -> str:
    """Returns a path as text.

    Raises:
        TypeError: For what is no str and no path, and for a path of
            bytes: the file's name goes into the messages.
    """
    kind = type(path).__name__
    if type(path) is str or isinstance(path, os.PathLike):
        path = os.fspath(path)
        kind = f"a path of {type(path).__name__}"
    if type(path) is not str:
        raise TypeError(f"path must be a str or a path, got {kind}")
    return path


def _counts(parts: dict[str, Any], rule: dict[str, Any]) -> np.ndarray:
    """How many compartments each piece asks for, by its length."""
    if (rule["longest"] is None) == (rule["fraction"] is None):
        raise ValueError("give longest [um] or fraction, one of the two")
    if rule["fraction"] is None:
        longest = _general._number("longest", rule["longest"], 1e-3, 1e6)
        return parts["L"] / longest
    fraction = _general._number("fraction", rule["fraction"], 1e-3, 1.0)
    f, ra, cm = (
        _general._number(name, rule[name], 1e-6, 1e9)
        for name in ("frequency", "Ra", "cm")
    )
    diam = parts["radii"].sum(axis=1)  # of the middle of each piece [um]
    constant = 1e5 * np.sqrt(diam / (4.0 * math.pi * f * ra * cm))  # [um]
    return parts["L"] / (fraction * constant)


def _runs(parts: dict[str, Any]) -> tuple[np.ndarray, list, list]:
    """The piece each piece hangs on, the runs, and each piece's run."""
    up = np.array([0, *parts["parents"]]) - 1  # the piece each hangs on
    forks = np.bincount(up[1:], minlength=len(up))
    runs: list[list[int]] = []
    run_of = [-1] * len(up)
    for i in range(1, len(up)):
        p = int(up[i])
        same = parts["roles"][p] == parts["roles"][i]
        if p and forks[p] == 1 and same:
            run_of[i] = run_of[p]
            runs[run_of[i]].append(i)
        else:
            run_of[i] = len(runs)
            runs.append([i])
    return up, runs, run_of


def merge(
    parts: dict[str, Any],
    longest: float | None = None,
    *,
    fraction: float | None = None,
    frequency: float = 100.0,
    Ra: float | None = None,  # noqa: N803
    cm: float | None = None,
    odd: bool = False,
    most: int = MAX_POINTS,
) -> dict[str, Any]:
    """Cuts each run of read()'s pieces into compartments of one length.

    Args:
        parts: What read() returned.
        longest: The largest length of a compartment [um]; or
        fraction: The largest length as a fraction of the length
            constant at `frequency` [Hz], with Ra [Ohm cm] and cm
            [uF/cm^2] (see the top of this file).
        frequency: See fraction.
        Ra: See fraction.
        cm: See fraction.
        odd: Whether every run gets an odd number, as in NEURON.
        most: How many compartments the cell may have.

    Returns:
        What read() returns, of the new compartments, but no "radii":
        a merged shape is not cut again. "ids" is the id of the point
        at or after the far end of each.

    Raises:
        ValueError: For a rule that is not as described, for a cut
            that needs more than `most` compartments, and for parts
            that merge() itself returned.
        TypeError: For a value that is no plain number.
    """
    if "radii" not in parts:
        raise ValueError(
            "parts must be what read() returned: merge() cuts no shape twice"
        )
    most = _checks.count("most", most)
    rule = {"longest": longest, "fraction": fraction, "frequency": frequency}
    asked = _counts(parts, {**rule, "Ra": Ra, "cm": cm})
    up, runs, run_of = _runs(parts)
    counts = [max(1, math.ceil(asked[run].sum() - 1e-9)) for run in runs]
    if odd:
        counts = [count + 1 - count % 2 for count in counts]
    if 1 + sum(counts) > most:
        raise ValueError(
            f"the cut needs {1 + sum(counts)} compartments, more than "
            f"{most}: take a larger longest or fraction"
        )
    kept = ("roles", "L", "diam", "distance", "axial", "ids")
    new: dict[str, list] = {key: [parts[key][0]] for key in kept}
    new["parents"] = []
    last: list[int] = []  # the last new compartment of each run, 0-based
    for run, count in zip(runs, counts, strict=True):
        h = parts["L"][run]
        r1, r2 = parts["radii"][run].T
        x = np.concatenate([[0.0], np.cumsum(h)])
        slant = math.pi * (r1 + r2) * np.hypot(h, r1 - r2)  # a piece's side
        sides = np.concatenate([[0.0], np.cumsum(slant)])
        along = np.concatenate([[0.0], np.cumsum(h / (math.pi * r1 * r2))])
        # the ends and the middles of the new compartments, along the run
        q = x[-1] * np.arange(2 * count + 1) / (2 * count)
        k = np.clip(np.searchsorted(x, q, side="left") - 1, 0, len(h) - 1)
        k[-1] = len(h) - 1  # the run's end is the end of its last piece
        t = np.clip((q - x[k]) / h[k], 0.0, 1.0)  # how far into its piece
        r = r1[k] + (r2[k] - r1[k]) * t
        # a part of a cone is a cone: its side and its resistance
        area = sides[k] + slant[k] * t * (r1[k] + r) / (r1[k] + r2[k])
        axial = along[k] + t * h[k] / (math.pi * r1[k] * r)
        area[-1], axial[-1] = sides[-1], along[-1]  # the whole run, exactly
        length = x[-1] / count
        near = parts["distance"][run[0]][0]
        first = len(new["L"])
        above = last[run_of[up[run[0]]]] if up[run[0]] else 0
        new["parents"] += [above + 1, *range(first + 1, first + count)]
        last.append(first + count - 1)
        new["roles"] += [parts["roles"][run[0]]] * count
        new["L"] += [length] * count
        new["diam"] += (
            (area[2::2] - area[:-1:2]) / (math.pi * length)
        ).tolist()
        new["distance"] += zip(near + q[:-1:2], near + q[2::2], strict=True)
        new["axial"] += zip(
            axial[1::2] - axial[:-1:2], axial[2::2] - axial[1::2], strict=True
        )
        new["ids"] += [parts["ids"][run[j]] for j in k[2::2]]
    arrays = ("L", "diam", "distance", "axial")
    return {
        **{
            key: np.array(new[key]) if key in arrays else new[key]
            for key in new
        },
        "side": [],
    }


def sections(
    path: str | os.PathLike[str],
    *,
    cut: float | None = None,
    frequency: float | None = None,
    longest: float | None = None,
    Ra: float | None = None,  # noqa: N803
    cm: float | None = None,
) -> list[dict[str, Any]]:
    """Returns the shape of an SWC file as the sections of a msoaxon.Cell.

    read(), then merge(). Every compartment is a section of its own with
    nseg 1: the soma first, each other on the far end of its parent. Its
    diam is that of the cylinder with its length and its area, so the
    area of the cell is the file's. A section is a cylinder, with
    the length and the area of its compartment. Where the radius
    changes inside a compartment, the section also has `axial_diam`
    (_cable.AXIAL): so its two halves keep the axial resistance of the
    cones, as merge() has it, and the resistance along a run is the
    file's. A section whose halves are those of its own cylinder, to 1
    part in 1e9 of the diameter, has no such key: so has every section
    of a file of cylinders, and the soma.

    The sizes are checked here, with the bounds of _cable.split(), so
    that a message names the file and a point of it.

    Args:
        path: The file.
        cut: How long a compartment may be, as a fraction of the
            length constant at `frequency`, 0.001 to 1; None is CUT.
            Each run is cut into compartments of one length, as many
            as its length in length constants over cut, rounded up. So
            cut holds on average over a run: where a run is thinner
            than its average, a compartment is more than cut of the
            length constant there. It needs Ra and cm, one number each
            for the whole cell.
        frequency: See cut [Hz]; None is FREQUENCY_HZ.
        longest: In place of cut and frequency, the largest length of a
            compartment [um].
        Ra: Axial resistivity [Ohm cm], for cut.
        cm: Capacitance [uF/cm^2], for cut.

    Raises:
        ValueError: For a file that is not an SWC file, with its name
            and the line; for a size out of bounds, with the file's
            name and the point; for a cut that is not as described.
        TypeError: For a value that is no plain number, and for a path
            that is no str and no path of text.
        OSError: For a file that cannot be read.
    """
    name = os.path.basename(_named(path))
    if longest is not None:
        if cut is not None or frequency is not None:
            raise ValueError(
                "give longest [um], or cut and frequency, not both"
            )
        rule = {"longest": _general._number("longest", longest, 1e-3, 1e6)}
    else:
        for word, value in (("Ra", Ra), ("cm", cm)):
            if value is None:
                raise TypeError(
                    f"{word} is missing: the cut by the length constant "
                    f"needs one {word} for the whole cell"
                )
            _checks.only_plain(word, value)
            if isinstance(value, list | tuple) or np.ndim(value):
                raise TypeError(
                    f"{word} must be one number for the whole cell, since "
                    "the cut is by the length constant. With longest [um] "
                    f"it can be one for each compartment. Got "
                    f"{_checks.shown(value)}"
                )
        rule = {
            "fraction": _general._number(
                "cut", CUT if cut is None else cut, 1e-3, 1.0
            ),
            "frequency": _general._number(
                "frequency",
                FREQUENCY_HZ if frequency is None else frequency,
                1e-6,
                1e9,
            ),
            "Ra": _general._number("Ra", Ra, 1e-6, 1e9),
            "cm": _general._number("cm", cm, 1e-6, 1e9),
        }
    try:
        parts = merge(read(path), **rule)
        # the diameters of the cylinders with the halves' resistances
        with np.errstate(all="ignore"):
            halves = np.sqrt(
                2.0 * parts["L"][:, None] / (math.pi * parts["axial"])
            )
        _bounded(parts, halves)
    except ValueError as error:
        _checks.let_handlers_pass()
        raise ValueError(f"{name}: {error}") from None
    sizes = zip(parts["L"].tolist(), parts["diam"].tolist(), strict=True)
    made = [
        {"role": role, "L": length, "diam": diam, "nseg": 1}
        for role, (length, diam) in zip(parts["roles"], sizes, strict=True)
    ]
    for section, parent in zip(made[1:], parts["parents"], strict=True):
        section["parent"] = parent
    tapers = np.abs(halves / parts["diam"][:, None] - 1.0).max(axis=1)
    for i in np.flatnonzero(tapers[1:] > SAME) + 1:
        made[i][_cable.AXIAL] = halves[i].tolist()
    return made


def _bounded(parts: dict[str, Any], halves: np.ndarray) -> None:
    """Checks the sizes of merge()'s parts as _cable.split() would.

    Args:
        parts: What merge() returned.
        halves: The two diameters of each part's _cable.AXIAL [um].

    Raises:
        ValueError: For a length or a diameter out of _cable._UM, or an
            end farther from the soma, with the point of the file.
    """
    low, high = _cable._UM
    sizes = [("L", parts["L"]), ("diam", parts["diam"])]
    sizes += [(_cable.AXIAL, halves[:, 0]), (_cable.AXIAL, halves[:, 1])]
    for word, size in sizes:
        for i in np.flatnonzero(~((size >= low) & (size <= high))):
            raise ValueError(
                f"{_at(parts, i)}: {word} must be from {low:g} to {high:g} "
                f"um, got {size[i]}"
            )
    for i in np.flatnonzero(~(parts["distance"][:, 1] <= high)):
        raise ValueError(
            f"{_at(parts, i)}: its far end is more than {high:g} um from "
            "the soma"
        )


def _at(parts: dict[str, Any], i: int) -> str:
    """Names compartment i of merge()'s parts by a point of the file."""
    point = f"point {parts['ids'][i]}"
    return f"the compartment at {point}" if i else f"the soma ({point})"
