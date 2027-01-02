"""msoaxon.Cell: a cell of any shape, with its channels from files (#622).

The class is public as msoaxon.Cell. This module holds its data and its
checks, and turns it into what _general.General takes (built()); the
kind that runs it is in _general_cell. The words and units are NEURON's
where the quantity is the same: L and diam [um], nseg, Ra [Ohm cm], cm
[uF/cm^2], g_pas and gbar [S/cm^2], e_pas, ena and ek [mV], celsius.
"""

import copy
import dataclasses
import functools
import os
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from msoaxon import (
    _bisect,
    _cable,
    _channel_file,
    _checks,
    _common,
    _general,
    _swc,
    channels,
    multi,
)

_SECTION = frozenset(_cable._SECTION[0] + _cable._SECTION[1])
_PLACED = frozenset(("channel", "version", "gbar", "g", "role"))
_S_CM2 = 10.0  # 1 S/cm^2 in nS/um^2
_KEPT = (int, float, str)  # what a cell keeps as it is
_REVERSALS = {"na": "ena", "k": "ek"}  # of an ion: the cell's argument


def _own(where: str, value: Any) -> Any:
    """Returns a value as the cell's own, which nothing outside can change.

    A dict is its sorted (key, value) pairs, a list or an array a tuple,
    a NumPy number Python's, and a channel file a copy.

    Raises:
        TypeError: For a masked array, whose numbers may be hidden ones,
            for True and False, which are no numbers, and for any other
            value that is none of these.
    """
    if isinstance(value, _channel_file.Channel):
        return copy.deepcopy(value)
    if isinstance(value, np.ma.MaskedArray):
        raise TypeError(
            f"{where}: a masked array is not taken: fill or compress it first"
        )
    if isinstance(value, Mapping):
        if not all(type(key) is str for key in value):
            raise TypeError(f"{where}: every key must be text")
        return tuple((k, _own(where, value[k])) for k in sorted(value))
    if hasattr(value, "__array__") and not isinstance(value, np.generic):
        value = np.asarray(value).tolist()
    if isinstance(value, list | tuple):
        return tuple(_own(where, item) for item in value)
    if isinstance(value, np.generic):
        value = value.item()
    kind = type(value)  # the class itself: no == of a class is asked
    if value is None or any(kind is plain for plain in _KEPT):
        return value
    if kind is bool:
        raise TypeError(f"{where}: {value} is no number")
    raise TypeError(
        f"{where} must be a number, text, or a list or a dict of them, "
        f"got {value!r}"
    )


def _dicts(name: str, value: Any, keys: frozenset[str]) -> tuple[Any, ...]:
    """Returns a list of dicts as the cell's own, its keys checked."""
    if isinstance(value, Mapping | str) or not hasattr(value, "__iter__"):
        raise TypeError(f"{name} must be a list of dicts, got {value!r}")
    out = []
    for i, entry in enumerate(value):
        where = f"{name[:-1]} {i + 1}"
        if not isinstance(entry, Mapping) and not _is_rule(entry):
            raise TypeError(f"{where} must be a dict, got {entry!r}")
        given = dict(entry)  # a dict, or a cell's own pairs of one
        unknown = [key for key in given if key not in keys]
        if unknown:
            raise ValueError(
                f"{where}: unknown key {unknown[0]!r}. The keys are "
                f"{', '.join(sorted(keys))}"
            )
        out.append(_own(where, given))
    return tuple(out)


def _is_rule(value: Any) -> bool:
    """Whether a kept value is a rule: the pairs of a dict."""
    return (
        isinstance(value, tuple)
        and bool(value)
        and all(isinstance(item, tuple) and len(item) == 2 for item in value)
    )


def _number(value: Any) -> Any:
    """Returns a number as Python's own: of a 0-d array or of NumPy."""
    value = _checks.scalar(value)
    return value.item() if isinstance(value, np.generic) else value


def _dense(
    where: str,
    value: Any,
    parts: dict[str, Any],
    has: np.ndarray | None = None,
) -> np.ndarray:
    """Returns a density in each compartment [S/cm^2].

    Of one number, one number per compartment, or a rule (_cable). A
    rule is asked only in the compartments of `has` (None: in all), and
    gives the others 0; numbers are given back for every compartment.
    """
    if _is_rule(value):
        rule = dict(value)
        take = rule.pop("take", "mean")
        try:
            return _cable.density(rule, parts["distance"], take, has)
        except (TypeError, ValueError) as error:
            _checks.let_handlers_pass()
            raise type(error)(f"{where}: {error}") from None
    given = list(value) if isinstance(value, tuple) else value
    return _general._floats(
        where, given, len(parts["L"]), "compartment", fill=True
    )


def _file(where: str, channel: Any) -> _channel_file.Channel:
    """Returns the channel file that an entry of `channels` names.

    The one place where a name becomes a channel: a loaded file is
    itself, and a name is one of msoaxon's own files (msoaxon.channels).
    """
    if isinstance(channel, _channel_file.Channel):
        return channel
    if type(channel) is not str:
        raise TypeError(
            f"{where}: channel must be the name of one of msoaxon's "
            f"channels or a loaded channel file, got {channel!r}"
        )
    if channel not in channels.names():
        raise ValueError(
            f"{where}: msoaxon ships no channel {channel!r}: it has "
            f"{', '.join(channels.names())}. Your own file: "
            "msoaxon.channels.load(path)"
        )
    return channels.get(channel)


def _placed(
    i: int,
    entry: dict[str, Any],
    parts: dict[str, Any],
    sa: np.ndarray,
    reversals: dict[str, float | None],
) -> tuple[_channel_file.Channel, dict[str, Any]]:
    """Returns one entry of `channels` as its file and _general's entry."""
    where = f"channel {i + 1}"
    if "channel" not in entry:
        raise ValueError(f"{where}: channel is missing")
    file = _file(where, entry["channel"])
    if file.ion in _REVERSALS and reversals[file.ion] is None:
        raise ValueError(
            f"{where}: {file.name} is a channel of the ion {file.ion}, so "
            f"the cell needs {_REVERSALS[file.ion]}, its reversal [mV]"
        )
    if ("gbar" in entry) == ("g" in entry):
        raise ValueError(
            f"{where} needs one of gbar, a density [S/cm^2], and g, the "
            "whole conductance of each compartment [nS]"
        )
    version = entry.get("version")
    known = type(version) is str and version in file.versions
    if version is not None and not known:
        raise ValueError(
            f"{where}: {file.name} has no version {version!r}. Its versions "
            f"are {', '.join(file.versions)}"
        )
    role = entry.get("role")
    has = np.array([role in (None, r) for r in parts["roles"]])
    if not has.any():
        raise ValueError(
            f"{where}: no section has the role {role!r}. The cell's roles "
            f"are {', '.join(sorted(set(parts['roles'])))}"
        )
    key, what, unit = "g", "g: the conductance", "nS"
    if "gbar" in entry:
        key, what, unit = "gbar", "the density", "S/cm^2"
    elif _is_rule(entry["g"]):
        raise TypeError(
            f"{where}: g must be one number or one number per compartment "
            "[nS]: a rule is for gbar"
        )
    given = _dense(f"{where}: {key}", entry[key], parts, has)
    # every number that was given, also where the role leaves it out
    for k in np.flatnonzero(given < 0.0):
        raise ValueError(
            f"{where}: {what} of compartment {k + 1} must be 0 or above, "
            f"got {given[k]} {unit}"
        )
    density = given * _S_CM2 if key == "gbar" else given / sa
    held = {k: float(density[k]) for k in np.flatnonzero(has & (density > 0))}
    if not held:
        raise ValueError(f"{where} puts the channel in no compartment")
    out = {
        "channel": file.name,
        "density": {int(k): v for k, v in held.items()},
    }
    if version is not None:
        out["version"] = version
    return file, out


def _above_zero(name: str, value: Any, n: int) -> np.ndarray:
    """Returns Ra or cm of each compartment, in a Cell's own words."""
    given = list(value) if isinstance(value, tuple) else value
    a = _general._floats(name, given, n, "compartment", fill=True)
    for k in np.flatnonzero(a <= 0.0):
        raise ValueError(
            f"{name} must be above 0 in every compartment: got {a[k]} in "
            f"compartment {k + 1}"
        )
    return a


def _cells_words(text: str) -> str:
    """Returns a warning of multi.cylinders() in the words of a Cell."""
    text = re.sub(r" \(\w+ of cylinders\(\)\)$", "", text)
    return text.replace("gbar_lk", "g_pas").replace(" part ", " compartment ")


def _kinds(cell: "Cell") -> Any:
    """Returns the type of every value of a cell, in its fields' order."""
    return _types(
        tuple(getattr(cell, field.name) for field in dataclasses.fields(cell))
    )


def _types(value: Any) -> Any:
    if type(value) is tuple:
        return tuple(_types(item) for item in value)
    return type(value)


def built(cell: "Cell") -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns a cell as _general.General takes it: (cell, files).

    Checks everything that making the compartments can find. Kept per
    cell and per type of each of its values: 1, 1.0 and True are equal
    and hash alike, so a cell with one is equal to a cell with another,
    and each is still built and checked for itself. The caller must not
    change what comes back.

    Raises:
        ValueError, TypeError: For a cell that is not as Cell describes.
    """
    return _built(cell, _kinds(cell))


HELD_MV_MS = 1e-9  # a held voltage moves less than this at v0 [mV/ms]


def _hold(data: dict[str, Any], files: dict[str, Any], v0: float) -> None:
    """Gives each compartment the leak reversal that holds it at v0.

    A constant current into a compartment is a moved leak reversal:
    g (V - e) - I = g (V - (e + I / g)). The current is the one that
    stops the voltage at v0, every gate settled there. It is worked out
    with the leak at v0, where the leak passes nothing: the reversal is
    the one that adding to e_pas gives, without e_pas and its rounding.

    Raises:
        ValueError: If a compartment then still moves at v0: its leak
            is too small to pass the current in numbers a float holds.
    """
    n = len(data["cap"])
    data["vlk"] = np.full(n, float(v0))
    slope = _moves(data, files)
    with np.errstate(all="ignore"):
        data["vlk"] = v0 - data["cap"] * slope / data["g_lk"]  # [mV]
        fine = np.isfinite(data["vlk"])
        if fine.all():
            left = np.abs(_moves(data, files))
            fine = left <= HELD_MV_MS + 1e-6 * np.abs(slope)
    for k in np.flatnonzero(~fine):
        raise ValueError(
            f'hold="offset" cannot hold compartment {k + 1} at v0 = {v0} mV: '
            "its leak is too small to pass the current that this takes. "
            "Give the compartment a larger g_pas, or leave hold out"
        )


def _moves(data: dict[str, Any], files: dict[str, Any]) -> np.ndarray:
    """Returns dV/dt of each compartment at the cell's start [mV/ms]."""
    still = _general.General(data, files)
    return still(0.0, still.rest())[: len(data["cap"])]


@functools.lru_cache(maxsize=64)
def _built(cell: "Cell", _kinds: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """built() for a cell and the types of its values: the cache's key."""
    parts = _cable.split([dict(section) for section in cell.sections])
    n = len(parts["L"])
    node = cell.node
    if not 1 <= node <= n:
        raise ValueError(
            f"node must be a compartment of the cell, 1 to {n}, got {node}"
        )
    leak = _dense("g_pas", cell.g_pas, parts)
    for k in np.flatnonzero(~(leak > 0.0)):
        raise ValueError(
            f"g_pas must be above 0 in every compartment, since the leak "
            f"holds the cell's rest: got {leak[k]} in compartment {k + 1}"
        )
    passive = {
        name: _above_zero(name, value, n)
        for name, value in (("Ra", cell.Ra), ("cm", cell.cm))
    }
    words = multi._words.set(_cells_words)  # its warnings, as a Cell's
    try:
        made = _cable.cylinders(parts, **passive, gbar_lk=leak)
    finally:
        multi._words.reset(words)
    if len(cell.channels) > _general.MAX_CHANNELS:
        raise ValueError(
            f"channels must be a list of at most {_general.MAX_CHANNELS} "
            f"dicts, got {len(cell.channels)}"
        )
    e_pas = list(cell.e_pas) if isinstance(cell.e_pas, tuple) else cell.e_pas
    files: dict[str, Any] = {}
    channels = []
    places: dict[str, dict[int, int]] = {}  # of a channel: who has it where
    reversals = {"na": cell.ena, "k": cell.ek}
    for i, pairs in enumerate(cell.channels):
        file, entry = _placed(i, dict(pairs), parts, made["sa"], reversals)
        if files.setdefault(file.name, file) != file:
            raise ValueError(
                f"channel {i + 1}: another channel file of this cell is "
                f"named {file.name!r} too, and is not the same file"
            )
        here = places.setdefault(file.name, {})
        for k in entry["density"]:
            if here.setdefault(k, i) != i:
                raise ValueError(
                    f"channel {i + 1}: the channel {file.name} is in "
                    f"compartment {k + 1} already, by channel {here[k] + 1}"
                    ". Give one entry per place: add the densities up, or "
                    "give each entry its own role"
                )
        channels.append(entry)
    data = {
        "cap": made["cap"],
        "sa": made["sa"],
        "g_lk": made["g_lk"],
        "vlk": _general._floats("e_pas", e_pas, n, "compartment", fill=True),
        "parent": np.array(parts["parents"], dtype=int) - 1,
        "child": np.arange(1, n),
        "g_ax": made["g_ax"],
        "channels": channels,
        "rest_mv": cell.v0,
        "temperature_c": cell.celsius,
    }
    for ion, value in reversals.items():
        if value is not None:
            data[f"e_{ion}_mv"] = value
    _general._checked(data, files)
    if cell.hold == "offset":
        _hold(data, files, cell.v0)
    return data, files


built.cache_clear = _built.cache_clear  # type: ignore[attr-defined]
built.cache_info = _built.cache_info  # type: ignore[attr-defined]


@dataclasses.dataclass(frozen=True, kw_only=True)
class Cell:
    """A cell of any shape: sections, passive numbers and channels.

    It goes wherever a Multi goes: msoaxon.run, the protocols, batch, a
    Chain and a Population. Compartment 1 is the soma, where an input
    enters unless the call says otherwise; the compartments of each
    section follow in the order of `sections`. An input goes whole into
    the compartment that the call's input_node names, and an "EPSG" is
    never cut off: its stop means nothing. A spike is `node` rising
    a criterion [mV] above the voltage it had at the start of the run,
    by default 23.5 mV. No height fits every cell: for a cell of one
    compartment with small spikes it is not reliable, so give your own
    `criterion` there.

    Every argument is a keyword. A cell is checked when it is made, and
    it keeps its own copy of what it was given: a dict as its sorted
    (key, value) pairs and a list as a tuple. Two cells with the same
    values are equal and have the same hash. Cell.from_swc makes a
    cell with the shape of an SWC file.

    Attributes:
        sections: A list of dicts, the soma first. L and diam: length
            and diameter [um]. nseg: the number of equal compartments
            the section is cut into, 1 for the soma. role: "soma",
            "dendrite" or "axon". parent: the number of the section it
            hangs on, counted from 1. at: the compartment of the parent
            on whose middle it hangs, as a side branch; left out, it
            hangs on the parent's far end. axial_diam: for a section
            that tapers, two numbers [um], of its near and its far
            half: the diameter of the cylinder that has, over half of
            L, the axial resistance of that half. Left out, both are
            diam. It needs nseg 1 and is not for the soma. Only the
            edges read it: the near half is in the edge to the parent
            (alone, for a side branch) and the far half in the edge
            to each section on its far end. The area, the capacitance
            and the densities stay those of L and diam.
        Ra: Axial resistivity [Ohm cm]: one number, or one for each
            compartment.
        cm: Capacitance [uF/cm^2], likewise.
        g_pas: Leak density [S/cm^2], above 0: one number, one for each
            compartment, or a rule (see `channels`).
        e_pas: Leak reversal [mV]: one number, or one for each
            compartment.
        v0: The voltage every compartment starts at [mV], from -150 to
            50. The gates start at their steady state there.
        channels: A list of dicts. channel: the name of a channel that
            msoaxon ships (msoaxon.channels.names()), or a file of your
            own, loaded with msoaxon.channels.load().
            version: one of the file's versions; left out, its default.
            gbar: the density [S/cm^2]: one number, one for each
            compartment, or a rule of the distance from the soma, such
            as {"rule": "line", "gbar": 1e-5, "slope": 2e-7}. The rules
            are "constant", "step" (gbar_far, at), "line" (slope) and
            "exponential" (length), each with an optional begin and end
            [um]. A rule gives a compartment the mean over its length;
            "take": "centre" in the rule gives the value at its middle.
            g: in place of gbar, the whole conductance of each
            compartment [nS]: one number, or one for each compartment.
            role: only the sections of that role; left out, everywhere.
            A rule is asked only there; numbers must be 0 or above in
            every compartment. A channel has one entry per compartment:
            two entries for it must have separate places.
        ena: Reversal of the sodium channels [mV]; needed if the cell
            has one.
        ek: Reversal of the potassium channels [mV], likewise.
        celsius: The temperature of the run [C], 0 to 50. The channel
            files hold at 35; every time constant is divided by
            3 ** ((celsius - 35) / 10).
        node: The compartment where a spike is read, counted from 1.
        tol: The solver's relative and absolute tolerance, above 0;
            None is the package's.
        hold: None, or "offset". A cell rests where its currents
            cancel, which need not be v0: it then drifts from v0 before
            any input, and its first run warns
            (msoaxon.NotAtRestWarning). "offset" adds to each
            compartment the constant current that cancels the others
            at v0, so that v0 is a rest. That current is in no paper.
            If that rest is unstable, the first run warns
            (msoaxon.UnstableRestWarning); a cell of more than 2000
            state variables, its compartments and gates, is not judged.

    Raises:
        ValueError: For a value that is not as described; the message
            names the argument and the entry.
        TypeError: For a value of the wrong kind.
    """

    sections: Any
    Ra: float | Sequence[float]
    cm: float | Sequence[float]
    g_pas: Any
    e_pas: float | Sequence[float]
    v0: float
    channels: Any = ()
    ena: float | None = None
    ek: float | None = None
    celsius: float = _general.FILES_C
    node: int = 1
    tol: float | None = None
    hold: str | None = None

    def __post_init__(self) -> None:
        """Keeps the values as the cell's own, and checks the cell."""
        _checks.plain_fields(self)
        put = functools.partial(object.__setattr__, self)
        put("sections", _dicts("sections", self.sections, _SECTION))
        put("channels", _dicts("channels", self.channels, _PLACED))
        for name in ("Ra", "cm", "g_pas", "e_pas"):
            put(name, _own(name, getattr(self, name)))
        put("node", _checks.whole("node", self.node, "Cell"))
        for name in ("v0", "celsius", "ena", "ek", "tol"):
            put(name, _number(getattr(self, name)))
        _common.check_v0(self.v0, "Cell")
        _general._number("celsius", self.celsius, *_general._CELSIUS)
        for name in ("ena", "ek"):
            if getattr(self, name) is not None:
                _general._number(name, getattr(self, name), -200.0, 200.0)
        hold = self.hold
        if type(hold) is np.str_:
            hold = str(hold)  # plain text, as a saved batch keeps it
        if hold is not None and (type(hold) is not str or hold != "offset"):
            raise ValueError(f'hold must be None or "offset", got {hold!r}')
        put("hold", hold)
        tol = self.tol
        if tol is not None:
            _bisect.check_positive("tol", tol)
        built(self)

    @classmethod
    def from_swc(
        cls,
        path: str | os.PathLike[str],
        *,
        cut: float | None = None,
        frequency: float | None = None,
        longest: float | None = None,
        **values: Any,
    ) -> "Cell":
        """Returns a cell with the shape of an SWC file.

        The file gives the sections, and `values` the rest of the cell.
        The soma is one compartment, the first. Each stretch between
        the soma, a fork, a change of the role and an end is cut into
        compartments of one length. Each is a section of the cell with
        nseg 1: `cell.sections` shows them, with the numbers that
        `node` and a list for each compartment count by.

        A compartment is as long as `cut` of the length constant at
        `frequency` allows, or as `longest` says. Its diam is that of
        the cylinder with its length and its area, so the cell has the
        area of the file. Where the radius changes inside a
        compartment, the section also has `axial_diam`, so that the
        axial resistance is that of the file's cones. The types of
        the file are the roles: 1 is the soma, 2 an axon, 3 and 4 a
        dendrite. Lengths are taken in um, as the file has them.

        Args:
            path: The file.
            cut: How long a compartment may be, as a fraction of the
                length constant at `frequency`, 0.001 to 1; None is
                0.05. The length constant is 1e5 sqrt(diam / (4 pi
                frequency Ra cm)) um, as for NEURON's d_lambda. Each
                run (what lies between the soma, a fork, a change of
                the role and an end) is cut into compartments of one
                length. So cut holds on average over a run: where a
                run is thinner than its average, a compartment is
                more than cut of the length constant there. Ra and cm
                must then be one number each.
            frequency: See cut [Hz]; None is 100.
            longest: In place of cut and frequency, the largest length
                of a compartment [um].
            **values: The arguments of Cell but `sections`.

        Raises:
            ValueError: For a file that is not an SWC file, with its
                name and the line; for a length or a diameter out of
                Cell's bounds, with the file's name and the point;
                and as Cell.
            TypeError: For `sections`, for a path that is no str and
                no path of text, and as Cell.
            OSError: For a file that cannot be read.
        """
        if "sections" in values:
            raise TypeError("from_swc() takes no sections: the file gives them")
        made = _swc.sections(
            path,
            cut=cut,
            frequency=frequency,
            longest=longest,
            Ra=values.get("Ra"),
            cm=values.get("cm"),
        )
        return cls(sections=made, **values)

    def __hash__(self) -> int:
        """Of every value of the cell."""
        return hash(_hashed(dataclasses.astuple(self)))


def _hashed(value: Any) -> Any:
    """Returns a cell's values as one thing that can be hashed."""
    if isinstance(value, Mapping):
        return tuple((k, _hashed(v)) for k, v in sorted(value.items()))
    if isinstance(value, list | tuple):
        return tuple(_hashed(item) for item in value)
    return value


Cell.__module__ = "msoaxon"  # where a pickle and a message find it
