"""A Multi or a Two rebuilt as a general cell (#623). Test code only.

of(cell) takes a models.Multi or a models.Two and gives the general cell
that is the same model: the same compartments, passive numbers and
densities, its channels from the files of msoaxon/data/channels. Where a
cell has a curve that no file has (a moved midpoint, another reversal
potential), the file is changed here, in a copy, and read again by the
loader's own checks (_channel_file.parse): the file format can say it,
and only the file is missing. What the format or the general cell cannot
say at all is refused with CannotSayError; CANNOT lists each with what is
missing.

Nothing here is public, and nothing here is used by the package.

What a comparison of a model with its cell from here cannot see: the
shape and every parameter of the cell are read from the model's own
multi.membrane() and two.get_params(), so an error there is in both. A
Multi and its cell also share the code of the stimulus (a Two has its
own), and all of them the solver. What is compared is the equations of
the channels and of the cable: the files and the general engine against
the models' own.

A Two is two compartments of area 1 um^2 each, so that a density is the
whole conductance in nS and a capacitance is in pF. Three things of a Two
are written in another form that is the same equation:

- TwoCpt.m takes each current's value at rest away. The sum of these
  constants goes into the leak's reversal potential:
  g (V - E) - I0 is g (V - (E + I0 / g)).
- Its KLT has no inactivation: z stays at its value at rest. That is a
  KLT file without the gate z, and the density times that value.
- Its input is not scaled by area and enters the compartment that
  input_node names: run the general cell with input_scaling="none".
"""

import copy
import dataclasses
import json
import pathlib
from typing import Any

import numpy as np

from msoaxon import (
    _channel_file,
    _general,
    _general_cell,
    constants as C,
    models,
    multi,
    two,
)

FOLDER = pathlib.Path(_channel_file.__file__).parent / "data" / "channels"
RAW = {
    path.stem: json.loads(path.read_text(encoding="utf-8"))
    for path in sorted(FOLDER.glob("*.json"))
}
FILES = {name: _channel_file.parse(data, name) for name, data in RAW.items()}

# What a Multi or a Two can be and a general cell cannot say yet, with
# what is missing. of() refuses each with CannotSayError and the text here.
CANNOT = {
    "held gates": "model_type {model_type!r} of a Multi holds some gates "
    "at their start. A general cell has no gate that stays where it "
    "starts. Missing: a way to hold a gate of a placed channel",
    "rate of one channel": "ih_tau_scale with the two-gate h current "
    "changes the speed of one channel. Missing: a file of the two-gate h "
    "with that factor (the cell has one temperature for every channel)",
    "another two-gate h": "only Khurana et al. 2011's two time constants "
    "have a file. Missing: a file for {two_gate!r}",
    "no leak": "compartment {at} of a Two has currents taken away at rest "
    "and no leak to carry them. Missing: a constant current per "
    "compartment",
}

# Inputs that a Two takes by TwoCptODE.m's rules and a general cell by
# msoAxon.m's, which are a Multi's (two.py has the table of the two).
# The cell is the same; the run is another. Missing for each: the Two's
# own rule as a choice of the general cell's stimulus.
TWO_INPUTS = {
    "ramp before 5 ms": "a Two's ramp rises from its start. A Multi's "
    "is on only after 5 ms, so a start before 5 ms is cut",
    "ramp2 not from 5 ms": "a Two's ramp2 rises from 5 ms whatever its "
    "start is. A Multi's rises from its start",
    "EPSG that stops early": "a Two's EPSG is never cut off. A Multi's "
    "ends at `stop`",
}


class CannotSayError(ValueError):
    """A setting that a general cell cannot say yet (CANNOT)."""


def _cannot(key: str, **what: Any) -> CannotSayError:
    return CannotSayError(CANNOT[key].format(**what))


@dataclasses.dataclass(frozen=True)
class Rebuilt:
    """A model as a general cell.

    Attributes:
        data: The cell as _general.General takes it.
        files: Its channel files by name.
        node: The compartment where a spike is read, from 1.
        tol: The model's tolerance.
        places: For each number of the general cell's state, where it is
            in the model's own state.
        start: The state that the model starts at, in the general cell's
            order.
        settled: Whether the model starts with settled gates, which is
            the only start a general cell has. False for a Multi without
            rebalance_rest: msoAxon.m starts from rounded gates.
        scaling: The input_scaling that a run of the general cell needs
            to take its input as the model does.
        derived: The names of the files that were changed here.
    """

    data: dict[str, Any]
    files: dict[str, _channel_file.Channel]
    node: int
    tol: float
    places: np.ndarray
    start: np.ndarray
    settled: bool
    scaling: str
    derived: tuple[str, ...]

    @property
    def cell(self) -> _general_cell.Cell:
        """The cell as msoaxon.run and the searches take it."""
        return _general_cell.Cell(self.data, self.files, self.node, self.tol)

    def general(self, stim: dict[str, Any] | None = None) -> _general.General:
        """The cell with a stimulus, to run from `start`."""
        return _general.General(self.data, self.files, stim)


class _Files:
    """The files of one cell: today's, and the copies changed for it."""

    def __init__(self) -> None:
        self.files: dict[str, _channel_file.Channel] = {}
        self.derived: list[str] = []
        self._made: dict[str, str] = {}

    def get(self, name: str, version: str | None = None, change: Any = None):
        """Returns (file name, version) of a file with `change` applied.

        Args:
            name: A file of msoaxon/data/channels.
            version: One of its versions; None: its default.
            change: None, or a function of (the file's data, the
                version's data) that changes them in place.

        Returns:
            The file itself where the change leaves it as it is, or where
            another of its versions is the result; else a copy with the
            one version, under a name of its own.
        """
        raw = RAW[name]
        version = version or raw["default"]
        data = copy.deepcopy(raw)
        if change is not None:
            change(data, data["versions"][version])
        top = {k: v for k, v in data.items() if k != "versions"}
        same_top = top == {k: v for k, v in raw.items() if k != "versions"}
        wanted = _numbers(data["versions"][version])
        for known, other in raw["versions"].items():
            if same_top and _numbers(other) == wanted:
                self.files[name] = FILES[name]
                return name, known
        key = json.dumps([top, wanted], sort_keys=True)
        if key not in self._made:
            new = f"{name}_c{len(self.derived)}"
            data["name"], data["default"] = new, version
            data["versions"] = {version: data["versions"][version]}
            self.files[new] = _channel_file.parse(data, new)
            self.derived.append(new)
            self._made[key] = new
        return self._made[key], version


def _numbers(version: dict[str, Any]) -> dict[str, Any]:
    """A version without its note: what the equations read."""
    return {k: v for k, v in version.items() if k != "note"}


def _density(g: Any) -> dict[int, float]:
    return {i: float(x) for i, x in enumerate(g) if x != 0.0}


def _sodium(inact_mv: float, act: tuple[float, float]):
    """The change for a sodium channel: its midpoints and slope [mV]."""

    def change(_, version):
        version["gates"]["h"]["inf"]["mid_mv"] = inact_mv
        m = version["gates"]["m"]["inf"]
        m["mid_mv"], m["slope_mv"] = act

    return change


def _kht(fits: C.GateFits):
    """The KHT file and the change for a cell's KHT gate."""
    constant = fits.kht_tau != 0.0

    def change(_, version):
        gate = version["gates"]["p"]
        gate["inf"]["mid_mv"] = -fits.kht_vhalf
        gate["inf"]["slope_mv"] = -fits.kht_k
        if constant:
            gate["tau_ms"]["value"] = fits.kht_tau
        version["open"][0]["powers"]["p"] = int(fits.kht_power)

    return ("kht_nabel_2019" if constant else "kht"), change


def _h(fits: C.GateFits, curve: tuple[float, float], e_mv: float, slow: float):
    """The h file and the change for one h curve.

    Args:
        fits: The cell's GateFits.
        curve: The midpoint and the slope factor of the activation [mV].
        e_mv: The reversal potential [mV].
        slow: What ih_tau_scale multiplies the time constant by.

    Raises:
        CannotSayError: For a two-gate h that has no file.
    """
    if fits.two_gate is not None:
        if fits.two_gate != C.IH_TWO_GATE_KHURANA_2011:
            raise _cannot("another two-gate h", two_gate=fits.two_gate)
        if slow != 1.0:
            raise _cannot("rate of one channel")

        def change(data, version):
            data["reversal_mv"] = e_mv
            for gate in version["gates"].values():
                gate["inf"]["mid_mv"], gate["inf"]["slope_mv"] = curve

        return "ih_khurana_2011", change

    def change(data, version):
        data["reversal_mv"] = e_mv
        gate = version["gates"]["a"]
        gate["inf"]["mid_mv"], gate["inf"]["slope_mv"] = curve
        c, a, v, w = fits.ih_tau
        gate["tau_ms"].update(base=c, scale=a, mid_mv=-v, width_mv2=w)
        if slow != 1.0:
            gate["tau_scale"] = {"kind": "times", "value": C._A_TEMP * slow}

    return "ih", change


def _slope(over: float) -> float:
    """The slope factor [mV] of an h curve that is held as one over it.

    The models hold 1 / slope. 1 / (1 / 7.3) is not 7.3 to the last
    digit, which would make a file of today's look changed.
    """
    slope = 1.0 / over
    tidy = round(slope, 9)
    return tidy if abs(tidy - slope) <= 1e-12 * abs(slope) else slope


def _no_z(_, version):
    """KLT without inactivation: the Two holds z at rest."""
    del version["gates"]["z"]
    del version["open"][0]["powers"]["z"]


@dataclasses.dataclass
class _Entry:
    """One channel of a cell: its file, densities and gates' places."""

    name: str
    version: str
    g: np.ndarray
    # gate name -> where the gate of each compartment is in the model's
    # own state
    gates: dict[str, np.ndarray]


def _finish(
    entries: list[_Entry],
    files: _Files,
    cell: dict[str, Any],
    own_start: np.ndarray,
    **fields: Any,
) -> Rebuilt:
    """The Rebuilt of a cell's entries: its channels and its places."""
    entries = [entry for entry in entries if np.any(entry.g != 0.0)]
    cell["channels"] = [
        {"channel": e.name, "version": e.version, "density": _density(e.g)}
        for e in entries
    ]
    used = {e.name for e in entries}
    kept = {name: file for name, file in files.files.items() if name in used}
    general = _general.General(cell, kept)
    places = np.arange(general.nstates)
    for (at, name), (where, start) in general.places.items():
        places[start : start + len(where)] = entries[at].gates[name][where]
    return Rebuilt(
        data=cell,
        files=kept,
        places=places,
        start=own_start[places],
        derived=tuple(name for name in files.derived if name in used),
        **fields,
    )


def _multi(cell: models.Multi) -> Rebuilt:
    if cell.model_type != "active-full":
        raise _cannot("held gates", model_type=cell.model_type)
    morph = cell.morph or multi.LUMPED
    mem = multi.membrane(cell.v0, morph=morph, **dict(cell.membrane or ()))
    n, fits, files = morph.n, mem.fits, _Files()
    block = lambda k: k * n + np.arange(n)  # noqa: E731
    entries = []
    act = (-mem.na_act_vhalf, mem.na_act_k)
    for vhalf in sorted(set(mem.na_vhalf.tolist())):
        name, version = files.get("na", None, _sodium(-vhalf, act))
        g = np.where(mem.na_vhalf == vhalf, mem.g_na, 0.0)
        entries.append(_Entry(name, version, g, {"m": block(1), "h": block(2)}))
    name, version = files.get(*_kht_of(fits))
    entries.append(_Entry(name, version, mem.g_kht, {"p": block(3)}))
    name, version = files.get("klt")
    gates = {"w": block(4), "z": block(5)}
    entries.append(_Entry(name, version, mem.g_klt, gates))
    m = mem.g_m is not None
    gates = {"a": block(6)}
    if fits.two_gate is not None:
        gates["b"] = block(7 + m)
    slow = mem.rate / mem.ih_rate
    axon = np.zeros(n, dtype=bool)
    curves = [(-mem.ih_vhalf, _slope(fits.ih_k))]
    if fits.ih_axon is not None:
        axon[multi._h_axon(fits, morph)] = True
        curves.append(tuple(fits.ih_axon))
    for curve, there in zip(curves, (~axon, axon), strict=False):
        base, change = _h(fits, curve, multi._v_h(fits), slow)
        name, version = files.get(base, None, change)
        g = np.where(there, mem.g_h, 0.0)
        entries.append(_Entry(name, version, g, gates))
    if m:
        name, version = files.get("kv7")
        entries.append(_Entry(name, version, mem.g_m, {"u": block(7)}))
    settings = dict(mem.settings)
    data = {
        "cap": mem.cap,
        "sa": morph.sa,
        "g_lk": mem.g_lk,
        "vlk": mem.vlk,
        "parent": morph.parent,
        "child": morph.child,
        "g_ax": morph.g_ax,
        "e_na_mv": multi.V_NA,
        "e_k_mv": multi.V_K,
        "temperature_c": float(settings.get("temperature", 35.0)),
        "q10": float(settings.get("q10", 3.0)),
        "rest_mv": cell.v0 if mem.v_rest is None else mem.v_rest,
    }
    return _finish(
        entries,
        files,
        data,
        multi.initial_state(morph, mem, float(cell.v0)),
        node=cell.node,
        tol=cell.tol,
        settled=mem.y0_gates is not None,
        scaling="area",
    )


def _kht_of(fits: C.GateFits):
    name, change = _kht(fits)
    return name, None, change


def _two(cell: models.Two) -> Rebuilt:
    P = two.get_params(  # noqa: N806  (the model's own name)
        cell.v0, cell.node, 1, cell.model_type, **dict(cell.params or ())
    )
    fits, files = P.fits, _Files()
    n_own = len(two.initial_state(P))
    at = lambda soma, axon: np.array([soma, axon])  # noqa: E731
    entries = []
    act = (-46.0, -11.0)
    g_na, vhalf = np.array([P.gNa1, P.gNa2]), (P.na_vhalf1, P.na_vhalf2)
    for value in sorted(set(vhalf)):
        name, version = files.get("na", None, _sodium(-value, act))
        g = np.where(np.array(vhalf) == value, g_na, 0.0)
        entries.append(_Entry(name, version, g, {"m": at(5, 6), "h": at(3, 7)}))
    name, version = files.get(*_kht_of(fits))
    g = np.array([P.gKHT, P.gKHT2])
    entries.append(_Entry(name, version, g, {"p": at(8, 13)}))
    name, version = files.get("klt", None, _no_z)
    g = np.array([P.gKLT1, P.gKLT2]) * P.z_rest
    entries.append(_Entry(name, version, g, {"w": at(2, 4)}))
    gates = {"a": at(9, 10)}
    if P.ih_two_gate is not None:
        gates["b"] = at(n_own - 2, n_own - 1)
        fits = fits._replace(two_gate=P.ih_two_gate)
    curves = ((P.ih_vhalf, P.ih_k), (P.ih_vhalf2, P.ih_k2))
    for k, (mid, over_slope) in enumerate(curves):
        base, change = _h(fits, (-mid, _slope(over_slope)), P.Vh, 1.0)
        name, version = files.get(base, None, change)
        g = np.where(np.arange(2) == k, [P.gh1, P.gh2], 0.0)
        entries.append(_Entry(name, version, g, gates))
    name, version = files.get("kv7")
    g = np.array([P.gM1, P.gM2])
    entries.append(_Entry(name, version, g, {"u": at(11, 12)}))
    # the currents that TwoCpt.m takes away at rest, per compartment [pA]
    away = np.array(
        [
            P.INa0_1 + P.IKLT0_1 + P.Ih0_1 + P.IKHT0 + P.IM0_1,
            P.INa0_2 + P.IKLT0_2 + P.Ih0_2 + P.IKHT0_2 + P.IM0_2,
        ]
    )
    g_lk = np.array([P.glk1, P.glk2])
    for k in np.flatnonzero((g_lk == 0.0) & (away != 0.0)):
        raise _cannot("no leak", at=k + 1)
    vlk = P.Elk + np.divide(away, g_lk, out=np.zeros(2), where=g_lk != 0.0)
    assert P.VK == P.EK  # one potassium reversal: get_params sets both
    data = {
        "cap": [P.cap1, P.cap2],
        "sa": [1.0, 1.0],
        "g_lk": g_lk,
        "vlk": vlk,
        "parent": [0],
        "child": [1],
        # nS, as multi.Morphology.g_ax holds a conductance: 1e-9 of it
        "g_ax": [P.gC * 1e-9],
        "e_na_mv": P.ENa,
        "e_k_mv": P.EK,
        "rest_mv": P.Vrest,
    }
    return _finish(
        entries,
        files,
        data,
        two.initial_state(P),
        node=2,
        tol=cell.tol,
        settled=True,
        scaling="none",
    )


def of(cell: Any) -> Rebuilt:
    """Returns a Multi or a Two as a general cell.

    Raises:
        CannotSayError: For a cell that a general cell cannot say yet.
        TypeError: For what is neither a Multi nor a Two.
    """
    if isinstance(cell, models.Multi):
        return _multi(cell)
    if isinstance(cell, models.Two):
        return _two(cell)
    raise TypeError(f"of() takes a Multi or a Two, got {cell!r}")
