"""Sweeps of the axon's geometry in the 45-compartment model (issue #81).

    uv run scripts/axon_geometry.py --out-dir figures/axon_geometry

Decision (JJ, 30 Nov 2026): run the sweeps as a script whose rows are
proposals, with the spike-site search's `lead` scaled with conduction time
and compartments chosen by Morphology.labels. The geometry is
multi.with_axon's; the rows (--rows):

- lehnert: initiation site, threshold, somatic spike and window over the
  ranges Lehnert et al 2014 (J Neurosci 34:5370) measured: AIS length
  14-24 um (mean 18.8), first internode 50-150 um and diameter 0.6-0.7 +-
  0.1 um, plus the 1.5 um of their Fig. 5. They measured the first
  internode only, so it is varied alone and with all 21;
- ld: the same readouts at internode L/d 60 and 120, reached by the length
  at the default diameter and by the diameter at the default length;
- goethals: the slope of the somatic voltage threshold per e-fold of AIS
  length and of AIS position (its middle, start + length / 2), with the
  hillock's KLT on and off, as Goethals & Brette 2020 (eLife 9:e53432)
  measure it: the soma's highest potential during the largest 100 ms step
  that does not spike. Rest is rebalanced to -68 mV throughout;
- myelin: thresholds and spikes reaching the last node against the myelin
  capacitance, and the capacitance at which a pair's spike stops reaching it.

Definitions. The readout compartment is the distal AIS, the last one
labelled "AIS": compartment 3, or 4 behind a hillock. "Threshold" is the
coincident EPSG pair at which it rises 10 mV above the soma, as everywhere
in the repo; "conducted" is the same with the last node as the readout,
which is all or none. A spike reaches the last node if that rises
initiation.RISE (60 mV) above rest. Conduction time is the steepest rise of
the last node minus that of the first, for a pair at PAIR_AT times
threshold; lead = initiation.LEAD * (it / the default geometry's). Sites
under sustained input are pooled over the noise seeds at a fixed gE, whereas
Lehnert et al fixed the spike probability (15%).

The share starting at a node depends on lead, above all on long axons: past
about 0.7 ms an EPSP's own peak in the AIS starts to pass for its upstroke
(PYTHON.md), and scaling puts the 150 um internodes at 0.9 ms. --lead moves
the default geometry's value, and so every other, to show it.

The chain always has 21 internode/node pairs, so a shorter internode is a
shorter axon: compare speeds, not conduction times. A sustained run the
native solver fails on is repeated at a tenth of the tolerance and counted.
"""

import argparse
import dataclasses
import importlib.util
import json
import math
import pathlib
import time
from typing import Any

import numpy as np

import msoaxon
from msoaxon import _fast, coincidence, initiation, multi, somatic, synaptic

_HERE = pathlib.Path(__file__).resolve().parent


def _plane() -> Any:
    """Loads scripts/coupling_plane.py for its mode switch and formatting."""
    spec = importlib.util.spec_from_file_location(
        "coupling_plane", _HERE / "coupling_plane.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plane = _plane()

V0 = -68.0
MARGIN = 0.03  # the window's, as in the published tables
PAIR_AT = 2.0  # the pair that conduction time is read from, x threshold
SITE_AT = 1.5  # the pair that the pair's site is read from, x threshold
STEPS = (1.5, 2.0, 3.0)  # somatic steps, x rheobase
FREQ = 350.0  # sustained input [Hz]
DRIVES = (0.65e7, 1.3e7)  # gE: weak, and SynParams' default
SEEDS = (1396, 1, 2)
T_END = 200.0  # sustained run [ms]
PAIR_END = 16.0  # pair run [ms]
DIAM = 0.66  # with_axon's default diameter [um]


def _first(length: float) -> tuple[float, ...]:
    """internode_scale that sets the first internode alone [um]."""
    return (length / 100.0, *(1.0,) * (multi.N_PAIRS - 1))


# label -> with_axon keywords
DEFAULT = "default"
LEHNERT: dict[str, dict[str, Any]] = {
    DEFAULT: {},
    "AIS 14 um": {"ais_length": 14.0},
    "AIS 18.8 um": {"ais_length": 18.8},
    "AIS 24 um": {"ais_length": 24.0},
    "first internode 50 um": {"internode_scale": _first(50.0)},
    "first internode 150 um": {"internode_scale": _first(150.0)},
    "all internodes 50 um": {"internode_length": 50.0},
    "all internodes 150 um": {"internode_length": 150.0},
    "diameter 0.5 um": {"diameter": 0.5},
    "diameter 0.6 um": {"diameter": 0.6},
    "diameter 0.8 um": {"diameter": 0.8},
    "diameter 1.5 um": {"diameter": 1.5},
    "AIS 14, internodes 50 um": {"ais_length": 14.0, "internode_length": 50.0},
    "AIS 14, internodes 150 um": {
        "ais_length": 14.0,
        "internode_length": 150.0,
    },
    "AIS 24, internodes 50 um": {"ais_length": 24.0, "internode_length": 50.0},
    "AIS 24, internodes 150 um": {
        "ais_length": 24.0,
        "internode_length": 150.0,
    },
}
LD: dict[str, dict[str, Any]] = {
    "L/d 60 by length": {"internode_length": 60 * DIAM},
    "L/d 120 by length": {"internode_length": 120 * DIAM},
    "L/d 60 by diameter": {"diameter": 100 / 60},
    "L/d 120 by diameter": {"diameter": 100 / 120},
}
# Goethals-Brette: (AIS length, AIS middle) [um]; each sweep holds the other
BY_LENGTH = tuple((L, 22.0) for L in (14.0, 20.0, 28.0, 40.0))
BY_POSITION = tuple((20.0, x) for x in (12.0, 15.0, 22.0, 30.0, 40.0))
# myelin capacitance [uF/cm^2]: the default 0.01, Lehnert's 0.0111 and 3x it
MYELIN = (0.01, 0.0111, 0.02, 0.0333, 0.05, 0.07, 0.1, 0.15, 0.2)
EDGE_AT = (1.05, 1.5, 2.0, 4.0)  # pair amplitudes of the edge, x threshold
EDGE_BRACKET = (0.01, 1.0)
ROWS = ("lehnert", "ld", "goethals", "myelin")


def site(morph: multi.Morphology, label: str, which: int) -> int:
    """The 1-indexed compartment of the which-th one labelled `label`."""
    return [i for i, x in enumerate(morph.labels, 1) if x == label][which]


def make_cell(
    geometry: dict[str, Any], rebalance: bool = False
) -> msoaxon.Multi:
    """The model on with_axon(**geometry), read at the distal AIS."""
    geometry = dict(geometry)
    if "internode_scale" in geometry:
        geometry["internode_scale"] = np.array(geometry["internode_scale"])
    morph = multi.with_axon(**geometry)
    return msoaxon.Multi(
        v0=V0,
        node=site(morph, "AIS", -1),
        morph=morph,
        membrane={"rebalance_rest": True} if rebalance else None,
    )


def conducted(cell: msoaxon.Multi) -> msoaxon.Multi:
    """The same cell read at the last node: a spike is one that gets there."""
    return dataclasses.replace(cell, node=site(cell.morph, "node", -1))


def pair_run(cell: msoaxon.Multi, amp: float) -> tuple[Any, Any]:
    """One coincident EPSG pair of `amp` nS at the soma."""
    start = coincidence.START
    return msoaxon.run(cell, "EPSGpair", start, start, amp, PAIR_END)


def conduction_ms(t: Any, x: Any, morph: multi.Morphology) -> float:
    """First to last node by steepest rise; nan if the last does not fire."""
    first, last = (site(morph, "node", k) - 1 for k in (0, -1))
    if not reaches_end(x, morph):
        return math.nan
    keep = np.concatenate([[True], np.diff(t) > 0])
    tm = (t[keep][1:] + t[keep][:-1]) / 2
    rise = np.diff(x[keep][:, [first, last]], axis=0)
    i, j = np.argmax(rise / np.diff(t[keep])[:, None], axis=0)
    return float(tm[j] - tm[i])


def reaches_end(x: Any, morph: multi.Morphology) -> bool:
    """Whether the last node rises initiation.RISE above its first sample."""
    v = x[:, site(morph, "node", -1) - 1]
    return bool(v.max() >= v[0] + initiation.RISE)


def node_span_mm(morph: multi.Morphology, geometry: dict[str, Any]) -> float:
    """Distance from the first node's centre to the last one's [mm]."""
    diameter = geometry.get("diameter", DIAM)
    first, last = (site(morph, "node", k) - 1 for k in (0, -1))
    length = morph.sa / (np.pi * diameter)  # cylinders, from the first node on
    ends = (length[first] + length[last]) / 2
    return float(length[first + 1 : last].sum() + ends) / 1000


def sustained_run(
    cell: msoaxon.Multi, g_e: float, seed: int, t_end: float
) -> tuple[Any, Any, int]:
    """initiation_fractions' input; returns (t, x, 1 if it was repeated)."""
    args = ("Synaptic", coincidence.START, t_end, 0.0, t_end)
    syn = synaptic.SynParams(t_end=t_end, freq=FREQ, gE=g_e, random_in=seed)
    try:
        return (*msoaxon.run(cell, *args, syn=syn), 0)
    except RuntimeError:  # diffsol gives up on a few of these runs
        finer = dataclasses.replace(cell, tol=cell.tol / 10)
        return (*msoaxon.run(finer, *args, syn=syn), 1)


def measure(task: tuple[Any, ...]) -> dict[str, Any]:
    """Every readout but the sites of one geometry (a pool worker).

    Args:
        task: (geometry, rel_tol).

    Returns:
        Thresholds [nS], rheobase [pA], somatic spikes [mV] (None without a
        distinct inflection), window [us], conduction time [ms] and speed
        [m/s], and threshold-scaled pair runs' results.
    """
    geometry, tol = task
    cell = make_cell(geometry)
    th = coincidence.coincident_threshold(cell, rel_tol=tol)
    window = coincidence.coincidence_window(
        cell, MARGIN, rel_tol=tol, delay_tol=tol, threshold0=th
    )
    rheobase = somatic.rheobase_current(cell, rel_tol=tol)
    spikes = [somatic.ap_amplitude(cell, k * rheobase) for k in STEPS]
    ms = conduction_ms(*pair_run(cell, PAIR_AT * th), cell.morph)
    return {
        "threshold": th,
        "conducted": coincidence.coincident_threshold(
            conducted(cell), rel_tol=tol
        ),
        "spike_height": coincidence.axon_spike_height(cell),
        "rheobase": rheobase,
        "somatic_spike": [None if s is None else s.amplitude for s in spikes],
        "window_us": 1000 * window.width,
        "conduction_ms": ms,
        "speed_m_s": node_span_mm(cell.morph, geometry) / ms,
    }


def sites(task: tuple[Any, ...]) -> dict[str, Any]:
    """Where spikes start, pair and sustained (a pool worker).

    Args:
        task: (geometry, threshold, lead, g_e, seeds, t_end).

    Returns:
        pair: the label of the pair's site at SITE_AT times threshold; the
        sustained spikes' number, the number starting at node 1 or 2 and
        elsewhere beyond the AIS, and the runs repeated.
    """
    geometry, th, lead, g_e, seeds, t_end = task
    cell = make_cell(geometry)
    morph = cell.morph
    pair = initiation.spike_sites(
        *pair_run(cell, SITE_AT * th), morph, lead=lead
    )
    spikes, repeats = [], 0
    for seed in seeds:
        t, x, again = sustained_run(cell, g_e, seed, t_end)
        spikes += initiation.spike_sites(t, x, morph, lead=lead)
        repeats += again
    f = initiation.site_fractions(spikes, morph)
    return {
        "g_e": g_e,
        "pair": morph.labels[pair[0].compartment - 1] if pair else "none",
        "n_spikes": f.n_spikes,
        "distal": f.distal,
        "other": f.other,
        "repeats": repeats,
    }


def geometry_rows(
    points: dict[str, dict[str, Any]],
    pool: Any,
    quick: bool,
    base: float = initiation.LEAD,
) -> list[dict[str, Any]]:
    """Measures points, then their sites with lead scaled to conduction.

    Args:
        points: Label -> with_axon keywords; the first must be the default
            geometry, whose conduction time initiation.LEAD is tuned to.
        pool: The process pool.
        quick: Coarse searches and one short seed.
        base: The default geometry's lead [ms].

    Returns:
        One dict per point: measure()'s, label, lead [ms] and sites (one
        per drive).
    """
    tol = 1e-3 if quick else 1e-4
    seeds, t_end = (SEEDS[:1], 50.0) if quick else (SEEDS, T_END)
    rows = msoaxon.map_tasks(
        measure, [(g, tol) for g in points.values()], executor=pool
    )
    tasks = []
    for geometry, row in zip(points.values(), rows, strict=True):
        ratio = row["conduction_ms"] / rows[0]["conduction_ms"]
        row["lead"] = base * ratio
        tasks += [
            (geometry, row["threshold"], row["lead"], g_e, seeds, t_end)
            for g_e in DRIVES
        ]
    found = msoaxon.map_tasks(sites, tasks, executor=pool)
    n = len(DRIVES)
    return [
        {"label": label, **row, "sites": found[n * i : n * (i + 1)]}
        for i, (label, row) in enumerate(zip(points, rows, strict=True))
    ]


def voltage_threshold(task: tuple[Any, ...]) -> dict[str, Any]:
    """Goethals & Brette's somatic threshold of one AIS (a pool worker).

    Args:
        task: (AIS length, AIS middle, hillock_klt, rel_tol) [um].

    Returns:
        The task's values, the axial resistance from the soma's centre to
        the AIS's middle [MOhm] and the AIS's Na conductance [nS], and
        under "AIS" and "conducted" the somatic threshold [mV]: the soma's
        peak in a step just below the rheobase of either readout.
    """
    length, middle, klt, tol = task
    start = middle - length / 2
    cell = make_cell(
        {"ais_length": length, "ais_start": start, "hillock_klt": klt},
        rebalance=True,
    )
    m = cell.morph
    ais = [site(m, "AIS", 0) - 1, site(m, "AIS", -1) - 1]
    to = [np.sum(1e-6 / m.g_ax[:k]) for k in ais]  # each compartment's centre
    out = {
        "length": length,
        "middle": middle,
        "hillock_klt": klt,
        "axial_MOhm": float(np.mean(to)),
        "g_na_nS": float(np.sum(m.g_na[ais] * m.sa[ais])),
    }
    for name, read in (("AIS", cell), ("conducted", conducted(cell))):
        amp = somatic.rheobase_current(read, rel_tol=tol) * (1 - 2 * tol)
        if somatic.step_fires(read, amp):
            raise RuntimeError(f"a step below rheobase fires: {task}")
        _, x = msoaxon.run(
            read, "step", somatic.START, somatic.STOP, amp, somatic.T_END
        )
        out[name] = float(x[:, 0].max())
    return out


def efold_slope(x: Any, v: Any) -> float:
    """The fall of v [mV] per e-fold of x: minus the slope on ln x."""
    return float(-np.polyfit(np.log(x), v, 1)[0])


def slopes(points: list[dict[str, Any]], klt: bool) -> list[dict[str, Any]]:
    """Fits the two sweeps of voltage_threshold() points with klt.

    Returns:
        One dict per readout: the fall per e-fold of AIS length (middle
        fixed), of AIS position (length fixed), and of the axial resistance
        to the AIS's middle in the position sweep.
    """
    at = {
        (p["length"], p["middle"]): p for p in points if p["hillock_klt"] == klt
    }
    by_length = [at[k] for k in BY_LENGTH if k in at]
    by_position = [at[k] for k in BY_POSITION if k in at]
    out = []
    for name in ("AIS", "conducted"):
        v = [p[name] for p in by_position]
        out.append(
            {
                "hillock_klt": klt,
                "readout": name,
                "length": efold_slope(
                    [p["length"] for p in by_length],
                    [p[name] for p in by_length],
                ),
                "position": efold_slope([p["middle"] for p in by_position], v),
                "axial": efold_slope([p["axial_MOhm"] for p in by_position], v),
            }
        )
    return out


def myelin_point(task: tuple[Any, ...]) -> dict[str, Any]:
    """Conduction at one myelin capacitance (a pool worker).

    Args:
        task: (myelin_cap, rel_tol, seeds, t_end).

    Returns:
        Both thresholds, the last node's peak and the conduction time for
        the pair at PAIR_AT, and the sustained spikes at the last node at
        the default drive.
    """
    cap, tol, seeds, t_end = task
    cell = make_cell({"myelin_cap": cap})
    last = site(cell.morph, "node", -1) - 1
    th = coincidence.coincident_threshold(cell, rel_tol=tol)
    t, x = pair_run(cell, PAIR_AT * th)
    count = repeats = 0
    for seed in seeds:
        ts, xs, again = sustained_run(cell, DRIVES[-1], seed, t_end)
        v = xs[:, last]
        count += len(initiation._crossings(ts, v, v[0] + initiation.RISE))
        repeats += again
    return {
        "myelin_cap": cap,
        "threshold": th,
        "conducted": coincidence.coincident_threshold(
            conducted(cell), rel_tol=tol
        ),
        "last_peak": float(x[:, last].max()),
        "conduction_ms": conduction_ms(t, x, cell.morph),
        "sustained": count,
        "repeats": repeats,
    }


def bisect_edge(conducts: Any, bracket: tuple[float, float], tol: float) -> Any:
    """The largest value at which conducts() holds, to relative tol.

    One edge is assumed: conducts() true below it and false above.

    Returns:
        The edge; nan if it fails at the bracket's low end, inf if it still
        holds at the high end.
    """
    lo, hi = bracket
    if not conducts(lo):
        return math.nan
    if conducts(hi):
        return math.inf
    while hi > lo * (1 + tol):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if conducts(mid) else (lo, mid)
    return lo


def myelin_edge(task: tuple[float, float]) -> dict[str, Any]:
    """The failure edge for one pair amplitude (a pool worker).

    Args:
        task: (multiple of each capacitance's own threshold, rel_tol).

    Returns:
        The multiple and the largest myelin_cap whose pair reaches the last
        node [uF/cm^2].
    """
    mult, tol = task

    def conducts(cap: float) -> bool:
        cell = make_cell({"myelin_cap": cap})
        th = coincidence.coincident_threshold(cell, rel_tol=1e-4)
        return reaches_end(pair_run(cell, mult * th)[1], cell.morph)

    return {"mult": mult, "edge": bisect_edge(conducts, EDGE_BRACKET, tol)}


def table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table."""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def geometry_table(rows: list[dict[str, Any]]) -> str:
    """The lehnert and ld rows as Markdown."""
    fmt = plane._fmt
    body = []
    for r in rows:
        spikes = " / ".join(fmt(v, ".1f") for v in r["somatic_spike"])
        cells = [
            r["label"],
            fmt(r["threshold"], ".2f"),
            fmt(r["conducted"], ".2f"),
            fmt(r["spike_height"], ".1f"),
            fmt(r["rheobase"], ".0f"),
            spikes,
            fmt(r["window_us"], ".1f"),
            fmt(r["conduction_ms"], ".3f"),
            fmt(r["speed_m_s"], ".2f"),
            fmt(r["lead"], ".2f"),
            r["sites"][0]["pair"],
        ]
        for s in r["sites"]:
            near, far = (fmt(100 * s[k], ".0f") for k in ("distal", "other"))
            cells.append(f"{near}% + {far}% ({s['n_spikes']})")
        body.append(cells)
    header = [
        "Geometry",
        "Threshold (nS)",
        "Conducted (nS)",
        "Spike height (mV)",
        "Rheobase (pA)",
        "Somatic spike " + " / ".join(f"{k:g}x" for k in STEPS) + " (mV)",
        "3% window (us)",
        "Conduction (ms)",
        "Speed (m/s)",
        "lead (ms)",
        f"Pair site, {SITE_AT:g}x",
        *(f"Node 1-2 + beyond, gE {g:.3g} (spikes)" for g in DRIVES),
    ]
    return table(header, body)


def goethals_tables(points: list[dict[str, Any]]) -> str:
    """The voltage thresholds and their slopes as Markdown."""
    body = [
        [
            f"{p['length']:g}",
            f"{p['middle']:g}",
            "on" if p["hillock_klt"] else "off",
            f"{p['axial_MOhm']:.2f}",
            f"{p['g_na_nS']:.0f}",
            f"{p['AIS']:.2f}",
            f"{p['conducted']:.2f}",
        ]
        for p in points
    ]
    fits = [f for klt in (True, False) for f in slopes(points, klt)]
    header = ["AIS length (um)", "AIS middle (um)", "Hillock KLT"]
    header += ["Axial R (MOhm)", "AIS Na (nS)"]
    header += ["V threshold, AIS (mV)", "V threshold, conducted (mV)"]
    per = "Fall per e-fold of "
    fit_header = ["Hillock KLT", "Readout", per + "length (mV)"]
    fit_header += [per + "position (mV)", per + "axial R (mV)"]
    fit_body = [
        [
            "on" if f["hillock_klt"] else "off",
            f["readout"],
            *(f"{f[k]:.2f}" for k in ("length", "position", "axial")),
        ]
        for f in fits
    ]
    return table(header, body) + "\n\n" + table(fit_header, fit_body)


def myelin_tables(
    points: list[dict[str, Any]], edges: list[dict[str, Any]]
) -> str:
    """The capacitance sweep and the failure edges as Markdown."""
    fmt = plane._fmt
    body = [
        [
            f"{p['myelin_cap']:g}",
            f"{p['myelin_cap'] / MYELIN[0]:.3g}x",
            fmt(p["threshold"], ".2f"),
            fmt(p["conducted"], ".2f"),
            fmt(p["last_peak"], ".1f"),
            fmt(p["conduction_ms"], ".3f"),
            str(p["sustained"]),
        ]
        for p in points
    ]
    header = ["Myelin (uF/cm^2)", "x default", "Threshold (nS)"]
    header += ["Conducted (nS)", f"Last node peak, {PAIR_AT:g}x (mV)"]
    header += ["Conduction (ms)", "Sustained spikes at the last node"]
    edge_header = ["Pair, x threshold", "Failure edge (uF/cm^2)", "x default"]
    edge_body = [
        [f"{e['mult']:g}", f"{e['edge']:.4g}", f"{e['edge'] / MYELIN[0]:.3g}x"]
        for e in edges
    ]
    return table(header, body) + "\n\n" + table(edge_header, edge_body)


def repeated(x: Any) -> int:
    """The total of every "repeats" in a record."""
    if isinstance(x, dict):
        return x.get("repeats", 0) + sum(map(repeated, x.values()))
    return sum(map(repeated, x)) if isinstance(x, list) else 0


def run_row(
    row: str, pool: Any, quick: bool, base: float = initiation.LEAD
) -> tuple[Any, str]:
    """Computes one of ROWS; returns (its data, its Markdown)."""
    tol = 1e-3 if quick else 1e-4
    if row in ("lehnert", "ld"):
        points = LEHNERT if row == "lehnert" else {DEFAULT: {}, **LD}
        if quick:
            points = dict(list(points.items())[:2])
        rows = geometry_rows(points, pool, quick, base)
        return rows, geometry_table(rows)
    if row == "goethals":
        both = list(dict.fromkeys(BY_LENGTH + BY_POSITION))
        if quick:
            both = [*BY_LENGTH[1:3], BY_POSITION[-1]]
        tasks = [(*p, klt, tol) for klt in (True, False) for p in both]
        points = msoaxon.map_tasks(voltage_threshold, tasks, executor=pool)
        fits = [f for klt in (True, False) for f in slopes(points, klt)]
        return {"points": points, "slopes": fits}, goethals_tables(points)
    seeds, t_end = (SEEDS[:1], 50.0) if quick else (SEEDS, T_END)
    caps = (MYELIN[0], MYELIN[-1]) if quick else MYELIN
    points = msoaxon.map_tasks(
        myelin_point, [(c, tol, seeds, t_end) for c in caps], executor=pool
    )
    mults, edge_tol = (EDGE_AT[:1], 0.1) if quick else (EDGE_AT, 1e-3)
    edges = msoaxon.map_tasks(
        myelin_edge, [(m, edge_tol) for m in mults], executor=pool
    )
    return {"points": points, "edges": edges}, myelin_tables(points, edges)


def main(argv: list[str] | None = None) -> None:
    """Runs the rows, prints their tables and saves them as JSON.

    Args:
        argv: The arguments, or None for sys.argv.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/axon_geometry")
    ap.add_argument("--rows", nargs="+", choices=ROWS, default=list(ROWS))
    ap.add_argument(
        "--lead",
        type=float,
        default=initiation.LEAD,
        help="the default geometry's lead [ms], scaled for the others "
        "(default %(default)s)",
    )
    ap.add_argument(
        "--mode",
        choices=("exact", "fast", "native"),
        help="model mode (default: MSOAXON_MODE, else the library's)",
    )
    ap.add_argument("--workers", type=int, help="processes (default: all)")
    ap.add_argument(
        "--quick",
        action="store_true",
        help="two or three points a row, tolerances of 1e-3 and one 50 ms "
        "noise run: a smoke test, not results",
    )
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    record: dict[str, Any] = {}
    # the workers take MSOAXON_MODE as it is when the pool is made
    with plane.solver_mode(a.mode), msoaxon.process_pool(a.workers) as pool:
        ran = _fast.effective(a.mode)
        print(f"mode {ran}; quick: {a.quick}")
        for row in a.rows:
            record[row], text = run_row(row, pool, a.quick, a.lead)
            print(f"\n{row}\n\n{text}", flush=True)
    record["meta"] = {
        "mode": ran,
        "quick": a.quick,
        "wall_s": time.perf_counter() - t0,
        "args": vars(a),
    }
    print(f"\nruns repeated at a tenth of the tolerance: {repeated(record)}")
    path = out / "axon_geometry.json"
    path.write_text(json.dumps(plane._clean(record), indent=1))
    print(f"{record['meta']['wall_s']:.1f} s wall; saved {path}")


if __name__ == "__main__":
    main()
