"""Jing et al 2025's deprivation scenario in the two-compartment model (#85).

    uv run scripts/jing_deprivation.py --out-dir figures/jing_deprivation

Decision (JJ, 6 Dec 2026): the scenario is Jing, Xi, Fransazov & Goldwyn
2025's (J Comput Neurosci, doi:10.1007/s10827-025-00902-9, Table 1): in the
AIS (here the axon compartment), KLT is replaced by M-type K of 21.9 nS with
no temperature factor on gM, and the AIS's capacitance and leak grow by 50%.
Their KHT sits in the AIS, 150 nS in the control; for the deprived cell
their Table 1 has 225 nS (+50%) and their text a 50% reduction (75 nS), so
both readings are run. The tau_u factor is their 0.36 (constants.tauu).

The cell is two_cpt's at Goldwyn et al 2019's passive targets
(two.GOLDWYN_2019: -58 mV, 8.5 MOhm, 0.34 ms, no somatic KHT), node 3,
with the axon's KHT (gKHT2) in place of the soma's. Everything else is
TwoCpt.m's, not Jing's Table 1 (CELL_NOTE says what differs most).

Each cell gets Jing's Fig 8 protocol: 50 ms somatic current steps, a spike
being an upward crossing of -20 mV by the axon compartment's voltage V2.
Reported:

- the single-spike threshold: the smallest step that spikes at all,
  bisected to RESOLUTION_PA (Jing: about 1360 pA in the control, 500 pA
  deprived);
- the repetitive threshold: the smallest step that spikes twice or more,
  if any up to the search's top (Jing: none in the control, about 1250 pA
  deprived);
- the spike counts at Jing's steps, 400 to 2200 pA by 300 pA, and at
  ABOVE times the cell's own single-spike threshold (Jing's steps may all
  lie below it here), and the firing type over all of them: "phasic" (at
  most one spike at every step), "tonic" (two or more at some step) or
  "silent" (none).
"""

import argparse
import importlib.util
import json
import math
import pathlib
from typing import Any

import numpy as np

import msoaxon
from msoaxon import _fast, two

NODE = 3
START, WIDTH, TAIL = 10.0, 50.0, 10.0  # [ms]: the step and what follows it
SPIKE_MV = -20.0  # Jing et al: V2 crosses it upwards
LADDER_PA = tuple(range(400, 2201, 300))  # Jing's Fig 8 steps
TOP_PA = 10000.0  # the threshold searches' top [pA]
RESOLUTION_PA = 1.0
ABOVE = (1.25, 1.5, 2.0)  # steps at these multiples of the cell's threshold
TARGET = {
    "control": {"single_pA": 1360.0, "repetitive_pA": None, "type": "phasic"},
    "deprived": {"single_pA": 500.0, "repetitive_pA": 1250.0, "type": "tonic"},
}
GKHT2_CONTROL = 150.0  # [nS], Jing et al's Table 1
GM2 = 21.9  # [nS], Jing et al's Table 1, deprived
READINGS = {"Table 1, +50%": 225.0, "text, -50%": 75.0}  # deprived gKHT2
CELL = {k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"}
V0 = two.GOLDWYN_2019["v0"]
DEPRIVED = {
    "klt_to_m": True,
    "gM2": GM2,
    "axon_cap_scale": 1.5,
    "axon_leak_scale": 1.5,
}
CELL_NOTE = (
    "Jing et al's soma is 30.1 pF and their AIS 14.5 pF, coupled by 56.4 "
    "nS; this cell's soma is {cap1:.1f} pF and its axon compartment "
    "{cap2:.3f} pF, coupled by {gC:.1f} nS"
)


def _checked() -> Any:
    """Loads scripts/checked_run.py."""
    path = pathlib.Path(__file__).resolve().parent / "checked_run.py"
    spec = importlib.util.spec_from_file_location("checked_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checked = _checked()


def cells() -> dict[str, dict[str, Any]]:
    """Returns the cells' two_cpt keywords: the control, then each reading."""
    out = {"control": {**CELL, "gKHT2": GKHT2_CONTROL}}
    for name, g in READINGS.items():
        out[f"deprived ({name})"] = {**CELL, **DEPRIVED, "gKHT2": g}
    return out


def count_spikes(v2: np.ndarray, t: np.ndarray) -> int:
    """Counts V2's upward crossings of SPIKE_MV from the step's onset on."""
    v = v2[t >= START]
    above = v >= SPIKE_MV
    return int(np.count_nonzero(above[1:] & ~above[:-1]) + above[0])


def spikes(kw: dict[str, Any], amp: float, mode: str | None) -> int:
    """Runs one 50 ms step of amp [pA] and counts its spikes.

    Args:
        kw: two_cpt's keywords for the cell.
        amp: The step [pA].
        mode: The model mode, or None.

    Returns:
        The number of spikes (count_spikes).
    """
    t_end = START + WIDTH + TAIL
    trace = two.two_cpt(
        "step",
        START,
        START + WIDTH,
        amp,
        NODE,
        "active-full",
        t_end,
        V0,
        1,
        mode=mode,
        **kw,
    )
    cell = two.get_params(V0, NODE, 1, "active-full", **kw)
    t, x = checked.whole(*trace, t_end, two.initial_state(cell).size)
    return count_spikes(x[:, 1], t)


def smallest(
    kw: dict[str, Any], at_least: int, mode: str | None, top: float = TOP_PA
) -> float:
    """Bisects for the smallest step with at least `at_least` spikes.

    Args:
        kw: two_cpt's keywords for the cell.
        at_least: The spike count to reach.
        mode: The model mode, or None.
        top: The largest step tried [pA].

    Returns:
        The step [pA], to RESOLUTION_PA (the upper end of the last
        bracket), or nan if `top` does not reach the count.
    """
    if spikes(kw, top, mode) < at_least:
        return math.nan
    lo, hi = 0.0, top
    while hi - lo > RESOLUTION_PA:
        mid = 0.5 * (lo + hi)
        if spikes(kw, mid, mode) >= at_least:
            hi = mid
        else:
            lo = mid
    return hi


def firing_type(counts: list[int]) -> str:
    """Returns "silent", "phasic" (at most one spike) or "tonic"."""
    if max(counts) == 0:
        return "silent"
    return "phasic" if max(counts) == 1 else "tonic"


def measure(task: tuple[str, dict[str, Any], str | None]) -> dict[str, Any]:
    """Measures one cell: thresholds, ladder counts and firing type."""
    name, kw, mode = task
    counts = [spikes(kw, a, mode) for a in LADDER_PA]
    single = smallest(kw, 1, mode)
    above = (
        [spikes(kw, f * single, mode) for f in ABOVE]
        if math.isfinite(single)
        else []
    )
    return {
        "cell": name,
        "gKHT2_nS": kw["gKHT2"],
        "single_pA": single,
        "repetitive_pA": smallest(kw, 2, mode),
        "counts": counts,
        "counts_above": above,
        "type": firing_type(counts + above),
    }


def _nan(x: Any) -> bool:
    """Whether x is a float nan (written as null, so the JSON is strict)."""
    return isinstance(x, float) and math.isnan(x)


def _fmt(x: float | None) -> str:
    return "-" if x is None or not math.isfinite(x) else f"{x:.0f}"


def markdown(rows: list[dict[str, Any]]) -> str:
    """Returns the rows as a Markdown table, Jing's targets beside them."""
    head = " ".join(f"{a}" for a in LADDER_PA)
    out = [
        "| cell | gKHT2 (nS) | single spike (pA) | repetitive (pA) "
        f"| spikes at {head} pA "
        f"| at {' '.join(f'{f:g}' for f in ABOVE)} x single "
        "| type | Jing: single / repetitive / type |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        tgt = TARGET["control" if r["cell"] == "control" else "deprived"]
        out.append(
            f"| {r['cell']} | {r['gKHT2_nS']:g} | {_fmt(r['single_pA'])} "
            f"| {_fmt(r['repetitive_pA'])} "
            f"| {' '.join(map(str, r['counts']))} "
            f"| {' '.join(map(str, r['counts_above'])) or '-'} | {r['type']} "
            f"| {_fmt(tgt['single_pA'])} / {_fmt(tgt['repetitive_pA'])} "
            f"/ {tgt['type']} |"
        )
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    """Runs the three cells and prints the table; saves it as JSON.

    Args:
        argv: The arguments, or None for sys.argv.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/jing_deprivation")
    ap.add_argument(
        "--mode",
        choices=("exact", "fast", "native"),
        help="model mode (default: MSOAXON_MODE, else the library's)",
    )
    ap.add_argument("--workers", type=int, help="processes (default: all)")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tasks = [(name, kw, a.mode) for name, kw in cells().items()]
    with msoaxon.process_pool(a.workers) as pool:
        rows = msoaxon.map_tasks(measure, tasks, executor=pool)
    P = two.get_params(V0, NODE, 1, "active-full", **cells()["control"])
    print(
        f"two_cpt at Goldwyn's passive targets ({V0:g} mV, 8.5 MOhm, 0.34 "
        f"ms), node {NODE}, no somatic KHT; 50 ms steps; spike: V2 up "
        f"through {SPIKE_MV:g} mV; thresholds to {RESOLUTION_PA:g} pA, "
        f"searched up to {TOP_PA:g} pA; deprived: KLT2 -> M {GM2} nS, axon "
        "capacitance and leak x1.5"
    )
    note = CELL_NOTE.format(cap1=P.cap1, cap2=P.cap2, gC=P.gC)
    print(note)
    print()
    print(markdown(rows))
    record = {
        "mode_requested": _fast.requested(a.mode),
        "v0_mV": V0,
        "node": NODE,
        "step_ms": WIDTH,
        "spike_mV": SPIKE_MV,
        "resolution_pA": RESOLUTION_PA,
        "top_pA": TOP_PA,
        "ladder_pA": list(LADDER_PA),
        "above": list(ABOVE),
        "cells": cells(),
        "note": note,
        "target": TARGET,
        "rows": [
            {k: (None if _nan(v) else v) for k, v in r.items()} for r in rows
        ],
        "args": vars(a),
    }
    path = out / "jing_deprivation.json"
    path.write_text(json.dumps(record, indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
