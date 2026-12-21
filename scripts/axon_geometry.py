"""Sweeps of the axon's geometry in the 45-compartment model (issue #81).

    uv run scripts/axon_geometry.py --out-dir figures/axon_geometry

The tables are in PYTHON.md, "Sweeps of the axon geometry"; publish_tables.py
reruns them. Decisions (JJ, 30 Nov, 16 and 17 Dec 2026): run the sweeps as a
script, with compartments chosen by Morphology.labels; publish them; give both
thresholds and both initiation detectors; search for a spike's site over the
conduction time plus a fixed margin. The geometry is multi.with_axon's; the
rows (--rows):

- lehnert: initiation site, threshold, somatic spike and window over the
  ranges Lehnert et al 2014 (J Neurosci 34:5370) measured: AIS length
  14-24 um (mean 18.8), first internode 50-150 um and diameter 0.6-0.7 +-
  0.1 um, plus the 1.5 um of their Fig. 5. They measured the first
  internode only, so it is varied alone and with all 21;
- ld: the same readouts at internode L/d 60 and 120, reached by the length
  at the default diameter and by the diameter at the default length. The
  diameter is the whole axon's: it also sets the nodes' and the distal AIS's
  and the end of the proximal AIS's taper;
- goethals: the slope of the somatic voltage threshold per e-fold of AIS
  length and of AIS position (its middle, start + length / 2), with the
  hillock's KLT on and off. Goethals & Brette 2020 (eLife 9:e53432) take the
  soma's highest potential in a trial that does not spike; here it is that of
  a 100 ms step two search tolerances below rheobase, an approximation to the
  largest step that does not spike. The step below the AIS's rheobase can
  still send a spike down the axon, so "conducted" is the comparable one.
  Rest is rebalanced to -68 mV throughout;
- myelin: thresholds and spikes reaching the last node against the myelin
  capacitance, and the capacitance at which a pair's spike stops reaching it.

Definitions. The readout compartment is the distal AIS, the last one
labelled "AIS": compartment 3, or 4 behind a hillock. There are two
thresholds, both of a coincident EPSG pair:
- the AIS threshold ("threshold") is where the distal AIS rises 10 mV above
  the soma, as everywhere in the repo. Every "x threshold" is a multiple of
  this one, and the window and the rheobase are read the same way;
- the conducted threshold ("conducted") is the smallest pair whose spike
  arrives: the last node rises initiation.RISE (60 mV) above rest. 10 mV
  above the soma will not do there on a short or wide axon, where the soma's
  undershoot and a few passive mV meet it.
Conduction time is the steepest rise of the last node minus that of the
first, for a pair at PAIR_AT times the AIS threshold.

Sites under sustained input are pooled over the noise seeds at a fixed gE,
whereas Lehnert et al fixed the spike probability (15%). Two detectors read
the same runs:
- initiation.spike_sites, the repo's: spikes at the last node, the site the
  earliest of the steepest rises. It looks back `lead` = conduction time + a
  margin, the same for every geometry: what makes the default geometry's
  lead initiation.LEAD (0.6 ms, so about 0.22 ms). Past about 0.7 ms an
  EPSP's own peak in the AIS starts to pass for its upstroke (PYTHON.md);
  --lead sets the default geometry's lead, and so the margin, to show it;
- peak_sites, Lehnert et al's: spikes at their R7, the site the earliest of
  the voltage peaks followed back from node to node into the AIS. It does not
  use lead. Its docstring lists what their text leaves open.
The shares at nodes 1 and 2 and beyond them are kept apart; the "distally
initiated" spikes of their Fig. 5 start in any node, so compare the sum.

The chain always has 21 internode/node pairs, so a shorter internode is a
shorter axon: compare speeds, not conduction times. A sustained run on
which diffsol gives up (SOLVER_GAVE_UP) is repeated at a tenth of the
tolerance and listed with the solver's message. Where native mode cannot run
the library warns and runs mode="exact"; the first line printed is the mode
that ran, and PYTHONWARNINGS='error:mode="native" asked for:UserWarning'
makes that an error (as scripts/publish_tables.py does).
"""

import argparse
import dataclasses
import importlib.util
import json
import math
import pathlib
import time
from collections.abc import Callable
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


def _checked() -> Any:
    """Loads scripts/checked_run.py."""
    spec = importlib.util.spec_from_file_location(
        "checked_run", _HERE / "checked_run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plane = _plane()
checked = _checked()

V0 = -68.0
MARGIN = 0.03  # the window's, as in the published tables
PAIR_AT = 2.0  # the pair that conduction time is read from, x threshold
SITE_AT = 1.5  # the pair that the pair's site is read from, x threshold
STEPS = (1.5, 2.0, 3.0)  # somatic steps, x rheobase
FREQ = 350.0  # sustained input [Hz]
DRIVES = (0.65e7, 1.3e7)  # gE: weak, and SynParams' default
SEEDS = (1396, 1, 2)
# Lehnert et al's detector (peak_sites)
DETECT_AT = 7  # spikes are detected at this node
PEAK_FLOOR = -50.0  # a voltage peak counts above this [mV]
WINDOW = 5.33  # the search window, x the node-to-node conduction time
BEFORE = 0.75  # the part of it before the downstream peak: 3 to 1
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
SOLVER_GAVE_UP = "Exceeded maximum number of nonlinear solver failures"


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


def pair_run(cell: msoaxon.Multi, amp: float) -> tuple[Any, Any]:
    """One coincident EPSG pair of `amp` nS at the soma."""
    start = coincidence.START
    return checked.run(cell, "EPSGpair", start, start, amp, PAIR_END)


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


def _peaks(t: Any, v: Any, sampled: bool = False) -> tuple[Any, Any]:
    """Times [ms] and heights [mV] of v's peaks above PEAK_FLOOR.

    Both are the vertex's of the parabola through the three samples around
    the highest: neighbouring nodes can peak closer together than the
    solver's steps. t must increase strictly. With `sampled`, PEAK_FLOOR
    applies to the highest sample instead of the vertex.
    """
    k = np.flatnonzero((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:])) + 1
    before, after = t[k] - t[k - 1], t[k + 1] - t[k]
    up, down = v[k] - v[k - 1], v[k] - v[k + 1]
    bend = up * after + down * before
    shift = (up * after**2 - down * before**2) / bend / 2
    rise = bend / (before * after * (before + after)) * shift**2
    times, heights = t[k] + shift, v[k] + rise
    keep = (v[k] if sampled else heights) > PEAK_FLOOR
    return times[keep], heights[keep]


def node_step_ms(cell: msoaxon.Multi, rheobase: float) -> float:
    """Lehnert et al's lambda: conduction time from node to node [ms].

    The mean over nodes 1 to DETECT_AT, peak to peak, for a somatic step of
    the strongest of STEPS times rheobase [pA], from rest.
    """
    amp = STEPS[-1] * rheobase
    step = ("step", somatic.START, somatic.STOP, amp, somatic.T_END)
    t, x = checked.run(cell, *step)
    keep = np.concatenate([[True], np.diff(t) > 0])
    peak = []
    for which in (0, DETECT_AT - 1):
        v = x[keep, site(cell.morph, "node", which) - 1]
        times, heights = _peaks(t[keep], v)
        peak.append(times[np.argmax(heights)])
    return float(peak[1] - peak[0]) / (DETECT_AT - 1)


def peak_sites(
    t: Any,
    x: Any,
    morph: multi.Morphology,
    step_ms: float,
    *,
    rise: float = initiation.RISE,
    pick: str = "highest",
    stop: bool = False,
    regrowth: bool = True,
    sampled: bool = False,
) -> list[initiation.Spike]:
    """Lehnert et al 2014's initiation detector.

    As they describe it: a spike is a threshold crossing at node 7 (R7).
    From its voltage peak there, go back through the nodes and the AIS; in
    each compartment take the peak above -50 mV within a window of 5.33
    step_ms around the downstream compartment's peak, three quarters of it
    before that peak. The earliest of the peaks is the site. A spike whose
    peak first falls and then grows again on its way out starts at a node
    even if that rule says the AIS.

    Their text leaves open, and this takes: the level at R7 (RISE above its
    first sample, the repo's own); the highest peak, if a window has several;
    a compartment without a peak is passed over, and the next one's window
    stays around the last peak found; the same window between the AIS's
    compartments as between nodes; in the last rule, "falls and grows again"
    is a node whose peak is lower than both the site's and R7's, and the
    lowest such node is the site. Ties go to the earliest peak in a window and
    to the compartment nearest the soma. Their other rule for the AIS, a
    shoulder in place of a peak, is for raised input resistances and is not
    used.

    Args:
        t: The run's times [ms].
        x: Its state, the compartment voltages first.
        morph: The morphology.
        step_ms: The conduction time from node to node, node_step_ms().
        rise: The level at R7 above its first sample [mV].
        pick: The peak taken in a window: "highest", "first" or "nearest"
            to the last peak found.
        stop: Whether the search ends at a compartment without a peak.
        regrowth: Whether the last rule applies.
        sampled: Whether PEAK_FLOOR applies to the sampled height.

    The options are the other readings that PYTHON.md's table of the choices
    compares; the defaults are the ones taken.

    Returns:
        One Spike per spike; `times` holds the peaks followed, nan elsewhere.
    """
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, v = t[keep], x[keep, : morph.n]
    nodes = initiation._sites(morph, ("node",))[:DETECT_AT]
    back = [*nodes[::-1], *initiation._sites(morph, ("AIS",))[::-1]]
    peaks = {c: _peaks(t, v[:, c], sampled) for c in back}
    r7 = back[0]
    onsets = initiation._crossings(t, v[:, r7], v[0, r7] + rise)
    spikes = []
    untils = np.append(onsets, math.inf)[1:]
    for onset, until in zip(onsets, untils, strict=True):
        times, heights = np.full(morph.n, math.nan), np.full(morph.n, math.nan)
        lo, hi, last = onset, until, onset
        for c in back:
            at, height = peaks[c]
            near = np.flatnonzero((at >= lo) & (at <= hi))
            if len(near) == 0:
                if c == r7 or stop:  # at r7 the run ends on the upstroke
                    break
                continue
            k = near[np.argmax(height[near])]
            if c != r7 and pick == "first":
                k = near[0]
            elif c != r7 and pick == "nearest":
                k = near[np.argmin(abs(at[near] - last))]
            last = at[k]
            times[c], heights[c] = at[k], height[k]
            lo = at[k] - BEFORE * WINDOW * step_ms
            hi = at[k] + (1 - BEFORE) * WINDOW * step_ms
        if np.isnan(times[r7]):
            continue
        first = int(np.nanargmin(times))
        low = int(nodes[np.nanargmin(heights[nodes])])
        if (
            regrowth
            and first not in nodes
            and heights[low] < min(heights[first], heights[r7])
        ):
            first = low
        spikes.append(initiation.Spike(first + 1, float(times[first]), times))
    return spikes


def bisect_edge(
    holds: Callable[[float], bool], bracket: tuple[float, float], tol: float
) -> tuple[float, float]:
    """The edge below which holds() is true and above which it is false.

    Returns:
        (the largest value tried that holds, the smallest that does not),
        within relative tol; both nan if it fails at the bracket's low end,
        both inf if it still holds at the high end. One edge is assumed.
    """
    lo, hi = bracket
    if not holds(lo):
        return math.nan, math.nan
    if holds(hi):
        return math.inf, math.inf
    while hi > lo * (1 + tol):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if holds(mid) else (lo, mid)
    return lo, hi


def conducted_threshold(
    cell: msoaxon.Multi, threshold: float, tol: float
) -> float:
    """The smallest pair [nS] whose spike arrives; a run at it does.

    Args:
        cell: The model.
        threshold: Its coincident threshold [nS]; 0.5 to 2 times it is
            searched.
        tol: The relative tolerance.
    """
    return bisect_edge(
        lambda amp: not reaches_end(pair_run(cell, amp)[1], cell.morph),
        (threshold / 2, 2 * threshold),
        tol,
    )[1]


def node_span_mm(morph: multi.Morphology, geometry: dict[str, Any]) -> float:
    """Distance from the first node's centre to the last one's [mm]."""
    diameter = geometry.get("diameter", DIAM)
    first, last = (site(morph, "node", k) - 1 for k in (0, -1))
    length = morph.sa / (np.pi * diameter)  # cylinders, from the first node on
    ends = (length[first] + length[last]) / 2
    return float(length[first + 1 : last].sum() + ends) / 1000


def sustained_run(
    geometry: dict[str, Any], g_e: float, seed: int, t_end: float
) -> tuple[Any, Any, list[str]]:
    """initiation_fractions' input on one geometry.

    Returns:
        (t, x, notes): notes says which run was repeated at a tenth of the
        tolerance, and why; empty if none was.

    Raises:
        RuntimeError: Any other failure, or the same one in the repeat.
    """
    cell = make_cell(geometry)
    args = ("Synaptic", coincidence.START, t_end, 0.0, t_end)
    syn = synaptic.SynParams(t_end=t_end, freq=FREQ, gE=g_e, random_in=seed)
    try:
        return (*checked.run(cell, *args, syn=syn), [])
    except RuntimeError as e:
        if SOLVER_GAVE_UP not in str(e):
            raise
        note = f"{geometry or DEFAULT}, gE {g_e:.3g}, seed {seed}: {e}"
    finer = dataclasses.replace(cell, tol=cell.tol / 10)
    return (*checked.run(finer, *args, syn=syn), [note])


def measure(task: tuple[Any, ...]) -> dict[str, Any]:
    """Every readout but the sites of one geometry (a pool worker).

    Args:
        task: (geometry, rel_tol).

    Returns:
        Both thresholds [nS], rheobase [pA], somatic spikes [mV] (None
        without a distinct inflection), window [us], conduction time [ms],
        speed [m/s] and the node-to-node time of peak_sites() [ms].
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
        "conducted": conducted_threshold(cell, th, tol),
        "spike_height": coincidence.axon_spike_height(cell),
        "rheobase": rheobase,
        "somatic_spike": [None if s is None else s.amplitude for s in spikes],
        "window_us": 1000 * window.width,
        "conduction_ms": ms,
        "speed_m_s": node_span_mm(cell.morph, geometry) / ms,
        "node_step_ms": node_step_ms(cell, rheobase),
    }


def sites(task: tuple[Any, ...]) -> dict[str, Any]:
    """Where one geometry's spikes start (a pool worker).

    Args:
        task: (geometry, threshold, lead, node_step_ms, seeds, t_end).

    Returns:
        pair_site: the label of the pair's site at SITE_AT times threshold,
        by the repo's detector; sites and peak_sites: per drive, the number
        of sustained spikes and the shares starting at node 1 or 2 (distal)
        and beyond them (other), by the repo's detector and by Lehnert et
        al's; repeats: sustained_run()'s notes.
    """
    geometry, th, lead, step_ms, seeds, t_end = task
    cell = make_cell(geometry)
    morph = cell.morph
    pair = initiation.spike_sites(
        *pair_run(cell, SITE_AT * th), morph, lead=lead
    )
    out: dict[str, Any] = {
        "pair_site": morph.labels[pair[0].compartment - 1] if pair else "none",
        "sites": [],
        "peak_sites": [],
        "repeats": [],
    }
    for g_e in DRIVES:
        spikes: dict[str, list[Any]] = {"sites": [], "peak_sites": []}
        for seed in seeds:
            t, x, notes = sustained_run(geometry, g_e, seed, t_end)
            spikes["sites"] += initiation.spike_sites(t, x, morph, lead=lead)
            spikes["peak_sites"] += peak_sites(t, x, morph, step_ms)
            out["repeats"] += notes
        for detector, found in spikes.items():
            f = initiation.site_fractions(found, morph)
            out[detector].append(
                {
                    "g_e": g_e,
                    "n": f.n_spikes,
                    "distal": f.distal,
                    "other": f.other,
                }
            )
    return out


def geometry_rows(
    points: dict[str, dict[str, Any]],
    pool: Any,
    quick: bool,
    base: float = initiation.LEAD,
) -> list[dict[str, Any]]:
    """Measures points, then their sites with lead = conduction + a margin.

    Args:
        points: Label -> with_axon keywords; the first must be the default
            geometry, whose conduction time initiation.LEAD is tuned to.
        pool: The process pool.
        quick: Coarse searches and one short seed.
        base: The default geometry's lead [ms]: the margin is this less its
            conduction time.

    Returns:
        One dict per point: measure()'s, label, lead [ms] and sites()'s.
    """
    tol = 1e-3 if quick else 1e-4
    seeds, t_end = (SEEDS[:1], 50.0) if quick else (SEEDS, T_END)
    rows = msoaxon.map_tasks(
        measure, [(g, tol) for g in points.values()], executor=pool
    )
    for row in rows:
        row["lead"] = base + (row["conduction_ms"] - rows[0]["conduction_ms"])
    tasks = [
        (
            geometry,
            *(row[k] for k in ("threshold", "lead", "node_step_ms")),
            seeds,
            t_end,
        )
        for geometry, row in zip(points.values(), rows, strict=True)
    ]
    found = msoaxon.map_tasks(sites, tasks, executor=pool)
    return [
        {"label": label, **row, **where}
        for label, row, where in zip(points, rows, found, strict=True)
    ]


def axial_mohm(morph: multi.Morphology, ais_length: float) -> float:
    """Axial resistance from the soma's centre to the AIS's middle [MOhm].

    The middle is the boundary between the AIS's two compartments of equal
    length, so this is the resistance to the first one's centre plus half of
    its own, as the model has it: a cylinder of its length and area, though
    it stands for a taper.
    """
    k = site(morph, "AIS", 0) - 1
    half = ais_length / 4  # [um], of a compartment half the AIS long
    area = np.pi * (morph.sa[k] / (2 * np.pi * 2 * half)) ** 2  # [um^2]
    own = multi.R_AXIAL * (half * 1e-4) / (area * 1e-8)
    return float(1e-6 * (np.sum(1 / morph.g_ax[:k]) + own))


def voltage_threshold(task: tuple[Any, ...]) -> dict[str, Any]:
    """Goethals & Brette's somatic threshold of one AIS (a pool worker).

    Args:
        task: (AIS length, AIS middle, hillock_klt, rel_tol) [um].

    Returns:
        The task's values, the axial resistance from the soma's centre to
        the AIS's middle [MOhm] and the AIS's Na conductance [nS], and
        under "AIS" and "conducted" the somatic threshold [mV]: the soma's
        peak in a step just below the rheobase of either readout.

    Raises:
        ValueError: If the spike arrives just below the conducted rheobase,
            or does not at it.
    """
    length, middle, klt, tol = task
    start = middle - length / 2
    cell = make_cell(
        {"ais_length": length, "ais_start": start, "hillock_klt": klt},
        rebalance=True,
    )
    m = cell.morph
    ais = [i for i, label in enumerate(m.labels) if label == "AIS"]
    out = {
        "length": length,
        "middle": middle,
        "hillock_klt": klt,
        "axial_MOhm": axial_mohm(m, length),
        "g_na_nS": float(np.sum(m.g_na[ais] * m.sa[ais])),
    }
    # 10 mV above the soma at the last node is searched for, as at the AIS,
    # and the runs on either side of the answer checked for a spike's arrival
    far = dataclasses.replace(cell, node=site(m, "node", -1))
    for name, read in (("AIS", cell), ("conducted", far)):
        rheobase = somatic.rheobase_current(read, rel_tol=tol)
        below, at = (
            checked.run(
                read, "step", somatic.START, somatic.STOP, amp, somatic.T_END
            )[1]
            for amp in (rheobase * (1 - 2 * tol), rheobase)
        )
        if read is far and (reaches_end(below, m) or not reaches_end(at, m)):
            raise ValueError(f"the rheobase is not where spikes arrive: {task}")
        out[name] = float(below[:, 0].max())
    return out


def efold_slope(x: Any, v: Any) -> float:
    """The fall of v [mV] per e-fold of x: minus the slope on ln x."""
    return float(-np.polyfit(np.log(x), v, 1)[0])


def slopes(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Fits the two sweeps of voltage_threshold() points.

    Returns:
        One dict per hillock KLT setting and readout: the fall per e-fold of
        AIS length (middle fixed), of AIS position (length fixed), and of
        the axial resistance to the AIS's middle in the position sweep.
    """
    at = {(p["length"], p["middle"], p["hillock_klt"]): p for p in points}
    out = []
    for klt in (True, False):
        sweeps = {
            "length": ("length", BY_LENGTH),
            "position": ("middle", BY_POSITION),
            "axial": ("axial_MOhm", BY_POSITION),
        }
        for name in ("AIS", "conducted"):
            fit = {"hillock_klt": klt, "readout": name}
            for key, (x, sweep) in sweeps.items():
                use = [at[(*k, klt)] for k in sweep if (*k, klt) in at]
                fit[key] = efold_slope(
                    [p[x] for p in use], [p[name] for p in use]
                )
            out.append(fit)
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
    geometry = {"myelin_cap": cap}
    cell = make_cell(geometry)
    last = site(cell.morph, "node", -1) - 1
    th = coincidence.coincident_threshold(cell, rel_tol=tol)
    t, x = pair_run(cell, PAIR_AT * th)
    count, repeats = 0, []
    for seed in seeds:
        ts, xs, notes = sustained_run(geometry, DRIVES[-1], seed, t_end)
        v = xs[:, last]
        count += len(initiation._crossings(ts, v, v[0] + initiation.RISE))
        repeats += notes
    return {
        "myelin_cap": cap,
        "threshold": th,
        "conducted": conducted_threshold(cell, th, tol),
        "last_peak": float(x[:, last].max()),
        "conduction_ms": conduction_ms(t, x, cell.morph),
        "sustained": count,
        "repeats": repeats,
    }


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

    return {"mult": mult, "edge": bisect_edge(conducts, EDGE_BRACKET, tol)[0]}


def table(columns: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    """A Markdown table.

    Args:
        columns: Header -> (key, format spec), or a function of the row that
            returns the cell's text.
        rows: The data.
    """

    def cell(how: Any, row: dict[str, Any]) -> str:
        return how(row) if callable(how) else plane._fmt(row[how[0]], how[1])

    lines = [list(columns), ["---"] * len(columns)]
    lines += [[cell(how, row) for how in columns.values()] for row in rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _site_columns(detector: str) -> dict[str, Any]:
    """The columns of sites()'s `detector`: each drive's count and shares."""
    columns: dict[str, Any] = {}
    for i, g in enumerate(DRIVES):

        def share(r: dict[str, Any], key: str, i: int = i) -> str:
            return plane._fmt(100 * r[detector][i][key], ".0f") + "%"

        columns |= {
            f"Spikes, gE {g:.3g}": lambda r, i=i: str(r[detector][i]["n"]),
            f"Node 1 or 2, {g:.3g}": lambda r, f=share: f(r, "distal"),
            f"Beyond node 2, {g:.3g}": lambda r, f=share: f(r, "other"),
        }
    return columns


def _on(row: dict[str, Any]) -> str:
    return "on" if row["hillock_klt"] else "off"


GEOMETRY_COLUMNS: dict[str, Any] = {
    "Geometry": lambda r: r["label"],
    "AIS threshold (nS)": ("threshold", ".2f"),
    "Conducted threshold (nS)": ("conducted", ".2f"),
    "Spike height (mV)": ("spike_height", ".1f"),
    "Rheobase (pA)": ("rheobase", ".0f"),
    "Somatic spike " + " / ".join(f"{k:g}x" for k in STEPS) + " (mV)": (
        lambda r: " / ".join(plane._fmt(v, ".1f") for v in r["somatic_spike"])
    ),
    "3% window (us)": ("window_us", ".1f"),
    "Conduction (ms)": ("conduction_ms", ".3f"),
    "Speed (m/s)": ("speed_m_s", ".2f"),
}
SITE_COLUMNS: dict[str, Any] = {
    "Geometry": lambda r: r["label"],
    "lead (ms)": ("lead", ".2f"),
    f"Pair site, {SITE_AT:g}x": lambda r: r["pair_site"],
    **_site_columns("sites"),
}
PEAK_COLUMNS: dict[str, Any] = {
    "Geometry": lambda r: r["label"],
    "Node to node (us)": lambda r: plane._fmt(1000 * r["node_step_ms"], ".1f"),
    **_site_columns("peak_sites"),
}
VOLTAGE_COLUMNS: dict[str, Any] = {
    "AIS length (um)": ("length", "g"),
    "AIS middle (um)": ("middle", "g"),
    "Hillock KLT": _on,
    "Axial R (MOhm)": ("axial_MOhm", ".2f"),
    "AIS Na (nS)": ("g_na_nS", ".0f"),
    "V threshold, AIS (mV)": ("AIS", ".2f"),
    "V threshold, conducted (mV)": ("conducted", ".2f"),
}
SLOPE_COLUMNS: dict[str, Any] = {
    "Hillock KLT": _on,
    "Readout": lambda r: r["readout"],
    "Fall per e-fold of length (mV)": ("length", ".2f"),
    "of position (mV)": ("position", ".2f"),
    "of axial R (mV)": ("axial", ".2f"),
}
MYELIN_COLUMNS: dict[str, Any] = {
    "Myelin (uF/cm^2)": ("myelin_cap", "g"),
    "x default": lambda r: f"{r['myelin_cap'] / MYELIN[0]:.3g}x",
    "AIS threshold (nS)": ("threshold", ".2f"),
    "Conducted threshold (nS)": ("conducted", ".2f"),
    f"Last node peak, {PAIR_AT:g}x (mV)": ("last_peak", ".1f"),
    "Conduction (ms)": ("conduction_ms", ".3f"),
    "Sustained spikes at the last node": lambda r: str(r["sustained"]),
}
EDGE_COLUMNS: dict[str, Any] = {
    "Pair, x AIS threshold": ("mult", "g"),
    "Failure edge (uF/cm^2)": ("edge", ".4g"),
    "x default": lambda r: f"{r['edge'] / MYELIN[0]:.3g}x",
}


def repeated(x: Any) -> list[str]:
    """Every note under a "repeats" in a record."""
    if isinstance(x, dict):
        found = [repeated(v) for k, v in x.items() if k != "repeats"]
        return sum(found, list(x.get("repeats", [])))
    return sum(map(repeated, x), []) if isinstance(x, list) else []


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
        return rows, (
            f"{table(GEOMETRY_COLUMNS, rows)}\n\n"
            f"Sites, initiation.spike_sites:\n\n{table(SITE_COLUMNS, rows)}"
            f"\n\nSites, Lehnert et al's detector:\n\n"
            f"{table(PEAK_COLUMNS, rows)}"
        )
    if row == "goethals":
        both = list(dict.fromkeys(BY_LENGTH + BY_POSITION))
        if quick:
            both = [*BY_LENGTH[1:3], BY_POSITION[-1]]
        tasks = [(*p, klt, tol) for klt in (True, False) for p in both]
        points = msoaxon.map_tasks(voltage_threshold, tasks, executor=pool)
        fits = slopes(points)
        text = table(VOLTAGE_COLUMNS, points) + "\n\n"
        text += table(SLOPE_COLUMNS, fits)
        return {"points": points, "slopes": fits}, text
    seeds, t_end = (SEEDS[:1], 50.0) if quick else (SEEDS, T_END)
    caps = (MYELIN[0], MYELIN[-1]) if quick else MYELIN
    points = msoaxon.map_tasks(
        myelin_point, [(c, tol, seeds, t_end) for c in caps], executor=pool
    )
    mults, edge_tol = (EDGE_AT[:1], 0.1) if quick else (EDGE_AT, 1e-3)
    edges = msoaxon.map_tasks(
        myelin_edge, [(m, edge_tol) for m in mults], executor=pool
    )
    text = table(MYELIN_COLUMNS, points) + "\n\n" + table(EDGE_COLUMNS, edges)
    return {"points": points, "edges": edges}, text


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
        help="the default geometry's lead [ms]; less its conduction time, "
        "the margin of every geometry (default %(default)s)",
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
    notes = repeated(record)
    print(f"\nruns repeated at a tenth of the tolerance: {len(notes)}")
    print("".join(f"- {note}\n" for note in notes), end="")
    path = out / "axon_geometry.json"
    path.write_text(json.dumps(plane._clean(record), indent=1))
    print(f"{record['meta']['wall_s']:.1f} s wall; saved {path}")


if __name__ == "__main__":
    main()
