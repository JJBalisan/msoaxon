"""Writes data/cell.txt and data/channels.txt for the trial of #614.

    uv run python prototype/channel-data/dump.py

cell.txt is what msoaxon hands its Rust engine for one threshold search of
the default 45-compartment cell (BinarySearch.m's halving search for a
current step, as scripts/benchmark_search.py runs it): the arrays of
`MultiRhs`, the gating constants, the state at rest, the segment edges,
tolerances and events of the search, and the threshold that search found.
One line per array, `name value value ...`; a gating constant is `gating
name value`.

channels.txt is the channel files of #613 (tests/data/channels), flattened
so that the Rust prototype needs no JSON reader:

    channel NAME G E         the density is cell.txt's array G; E [mV]
    open WEIGHT BLOCK:POWER ...
    gate BLOCK MODE SCALE VALUE NUMERATOR_MS BASE_MS
    f FUNCTION NUMBER ...    the gate's functions, in the order of its mode

BLOCK is the gate's place in the state (m, h, p, w, z, a are 0 to 5). A
function's numbers are in the order of FIELDS; a q10 is written as the
factor that multiplies tau.
"""

import pathlib
from typing import Any
from unittest import mock

import numpy as np

from msoaxon import _channel_file, _fast, threshold

HERE = pathlib.Path(__file__).parent
FILES = HERE.parents[1] / "tests" / "data" / "channels"
# the search: the stimulus, the sweep point, the axon compartment whose
# voltage is compared with the soma's, the spike criterion [mV], the
# ceiling and the last step [pA]
SEARCH = ("step", 1, 3, 30.0, 15000.0, 1.0)
BLOCKS = {"m": 0, "h": 1, "p": 2, "w": 3, "z": 4, "a": 5}
# file: (the density's array, the reversal's gating constant)
CHANNELS = {
    "na": ("g_na", "v_na"),
    "kht": ("g_kht", "v_k"),
    "klt": ("g_klt", "v_k"),
    "ih": ("g_h", "v_h"),
}
FIELDS = {
    "constant": ("value",),
    "sigmoid": ("base", "scale", "mid_mv", "slope_mv", "power"),
    "exponential": ("scale", "mid_mv", "slope_mv"),
    "linoid": ("scale_per_mv", "mid_mv", "slope_mv"),
    "gaussian": ("base", "scale", "mid_mv", "width_mv2"),
}
ORDER = {
    "inf_tau": ("inf", "tau_ms"),
    "inf_rates": ("inf", "terms"),
    "alpha_beta": ("alpha_per_ms", "beta_per_ms"),
}


def numbers(values: Any) -> str:
    """Returns the values as text that reads back to the same doubles."""
    flat = np.asarray(values, dtype=float).ravel()
    return " ".join(repr(float(x)) for x in flat)


def capture() -> tuple[dict[str, Any], dict[str, Any], float]:
    """Runs the search; returns what Rust was given, and the threshold."""
    built, searched = {}, {}
    rhs, halving = _fast._ext.MultiRhs, _fast.NativeSearch.halving

    def keep_rhs(**kw: Any) -> object:
        if kw["stim_type"] == "step":  # not the run without input
            built.update(kw)
        return rhs(**kw)

    def keep_search(self: Any, max_i: float, zoom: float) -> float:
        searched.update(
            y0=self._y,
            edges=self._edges,
            tols=self._tols,
            spike=self._spike,
            settled=self._settled,
            search=(max_i, zoom),
        )
        return halving(self, max_i, zoom)

    stim, point, node, factor, max_i, zoom = SEARCH
    with (
        mock.patch.object(_fast._ext, "MultiRhs", keep_rhs),
        mock.patch.object(_fast.NativeSearch, "halving", keep_search),
    ):
        found = threshold._point(
            ("multi", stim, point, node, factor, max_i, zoom, 1 / 25, {})
        )
    return built, searched, found


def cell_lines(
    built: dict[str, Any], searched: dict[str, Any], found: float
) -> list[str]:
    """Returns cell.txt's lines; refuses a cell the prototype cannot hold."""
    gating = built.pop("gating")
    if built.pop("g_m") is not None or built.pop("stim_type") != "step":
        raise ValueError("the prototype has no M current, and a step only")
    if not all(built["active"]) or built.pop("whole"):
        raise ValueError("the prototype moves every gate, into the soma")
    step = (built.pop("start"), built.pop("stop"))
    for name in ("amp", "k", "k2", "epsg"):
        del built[name]
    arrays = {**built, **searched, "step": step, "python_threshold": found}
    lines = [
        f"{name} {numbers(value)}"
        for name, value in arrays.items()
        if value is not None  # no two-gate h, no curve of the axon's own
    ]
    return lines + [f"gating {k} {v!r}" for k, v in gating.items()]


def channel_lines(gating: dict[str, float], na_vhalf: np.ndarray) -> list[str]:
    """Returns channels.txt's lines, from the channel files."""
    lines = []
    for name, (density, reversal) in CHANNELS.items():
        channel = _channel_file.load(FILES / f"{name}.json")
        version = channel.version()
        if channel.reversal_mv not in (None, gating[reversal]):
            raise ValueError(f"{name}: another reversal potential")
        lines.append(f"channel {name} {density} {gating[reversal]!r}")
        for weight, powers in version.terms:
            places = " ".join(f"{BLOCKS[g]}:{p}" for g, p in powers)
            lines.append(f"open {weight!r} {places}")
        for gate_name, gate in version.gates.items():
            scale, parts = gate.scale or {"kind": "none"}, gate.parts
            factor = scale.get("value", 0.0)
            if scale["kind"] == "q10":
                difference = scale["measured_c"] - scale["target_c"]
                factor = scale["q10"] ** (difference / 10.0)
            kind = "times" if scale["kind"] == "q10" else scale["kind"]
            lines.append(
                f"gate {BLOCKS[gate_name]} {gate.mode} {kind} {factor!r} "
                f"{parts.get('numerator_ms', 0.0)!r} "
                f"{parts.get('base_ms', 0.0)!r}"
            )
            for field in ORDER[gate.mode]:
                fs = parts[field]
                for f in fs if isinstance(fs, tuple) else (fs,):
                    values = [f[key] for key in FIELDS[f["function"]]]
                    lines.append(f"f {f['function']} {numbers(values)}")
    # the file's inactivation midpoint is the cell's, in every compartment
    mid = _channel_file.load(FILES / "na.json").version().gates["h"]
    if {-float(x) for x in na_vhalf} != {mid.parts["inf"]["mid_mv"]}:
        raise ValueError("na_vhalf is not the file's midpoint everywhere")
    return lines


def main() -> None:
    """Writes both files beside this script, in data/."""
    built, searched, found = capture()
    gating, na_vhalf = dict(built["gating"]), built["na_vhalf"]
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    cell = cell_lines(built, searched, found)
    (out / "cell.txt").write_text("\n".join(cell) + "\n", encoding="utf-8")
    channels = channel_lines(gating, na_vhalf)
    (out / "channels.txt").write_text(
        "\n".join(channels) + "\n", encoding="utf-8"
    )
    sizes = f"{len(cell)} and {len(channels)} lines"
    print(f"threshold {found} pA; {sizes}")  # noqa: T201


if __name__ == "__main__":
    main()
