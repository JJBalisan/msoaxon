"""g_Na^ref and the window over the coupling plane, Goldwyn's way (issue #84).

    uv run scripts/coupling_plane_ref.py --out-dir figures/coupling_plane_ref

Decision (JJ, 6 Dec 2026): the coupling-plane row re-references the axonal
Na conductance at each point as Goldwyn, Remme & Rinzel 2019 do, with their
literal reference input and TwoCpt.m's cell:

- the reference input is Goldwyn's unitary EPSG, 125.25 (e^{-t/0.18} -
  e^{-t/0.1}) nS, whose peak is GOLDWYN_EPSG_PEAK_NS (26.70 nS); the
  kinetics are ours (synaptic.EPSG_TAU), so only the peak is taken;
- the cell is scripts/coupling_plane.py's: TwoCpt.m at -68 mV, with node
  3's area ratio and channel fractions; only couple12, couple21 and gNa2
  change;
- at each (couple12, couple21), g_Na^ref is the gNa2 at which a coincident
  pair of those EPSGs (delay 0) just reaches threshold
  (coincidence.calibrated_gna2 with that target), and the row reports it
  and the 3% coincidence window there (coincidence.coincidence_window, as
  in scripts/coupling_plane.py), the threshold being the reference input by
  construction;
- the 45-compartment model is placed on the plane by its window alone
  (MULTI_WINDOW_US): the spiking grid point whose window is closest.

The grid, the landmarks (node 3's point and Goldwyn's three stars), the
30 mV spike-height check and the 3% margin are scripts/coupling_plane.py's.
A point is "fires" (a spike and a window), "graded" (the 10 mV criterion is
cleared at g_Na^ref only by a graded depolarisation, so no window), "wide"
(still spikes at the window search's largest delay), "unreferenced" (no gNa2
in the bracket brings the threshold to the reference) or "failed" (a run
raised, and the message is kept: in the calibration, any ValueError but its
own "no gNa2 in" refusal; in any run of the point, the solver's
RuntimeError, but not RecursionError or NotImplementedError, which
propagate; in the spike-height run or the window search, scipy's event
location failing, the ValueError "f(a) and f(b) must have different signs"
raised inside scipy, while any other ValueError propagates, including one
scipy raises while checking its inputs (decision, JJ, 7 Dec 2026)).

The bracket's upper end is 1e4 nS. The published row is native mode, where
no point fails. mode="exact" failed at 8 of the 46 points with that end
((0.2, 0.1), (0.3, 0.3), (0.4, 0.1), (0.4, 0.4), (0.5, 0.5), (0.6, 0.1),
(0.6, 0.3) and (0.6, 0.6)) and at 12 with 2e4 nS, each time a run raising
inside scipy's event location ("f(a) and f(b) must have different signs";
scipy 1.18.1, Linux, 7 Dec 2026), until #275: no point fails in exact mode
with 1e4 nS since then. Node 3's point itself calibrates with 2e4 nS.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m
(the other MATLAB files: the same address with their name)
"""

import argparse
import importlib.util
import json
import math
import pathlib
from typing import Any

import msoaxon
from msoaxon import _fast, coincidence, synaptic

_HERE = pathlib.Path(__file__).resolve().parent


def _plane() -> Any:
    """Loads scripts/coupling_plane.py, whose grid and checks this reuses."""
    spec = importlib.util.spec_from_file_location(
        "coupling_plane", _HERE / "coupling_plane.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plane = _plane()

# Goldwyn 2019 Eq 13's amplitude [nS]; times our EPSG's peak factor that is
# their EPSG's peak, 26.70 nS
GOLDWYN_EPSG_AMPLITUDE_NS = 125.25
GOLDWYN_EPSG_PEAK_NS = GOLDWYN_EPSG_AMPLITUDE_NS / synaptic.epsg_inv_peak()
MULTI_WINDOW_US = plane.MULTI_WINDOW_US
BRACKET = (1.0, 1e4)  # [nS], the gNa2 searched
STATUSES = ("fires", "graded", "wide", "unreferenced", "failed")
NO_CROSSING = "no gNa2 in"  # the start of calibrate_gna2's own refusal
# scipy's root finding when solve_ivp's event location fails
EVENT_LOCATION_FAILED = "f(a) and f(b) must have different signs"


def _run_failed(e: Exception) -> bool:
    """Whether e is a run of the point failing, not a bug to let through.

    That is the solver's RuntimeError (but not RecursionError or
    NotImplementedError, its subclasses), or scipy's event location failing:
    the ValueError "f(a) and f(b) must have different signs" that its root
    finding raises, inside scipy, in mode="exact". Any other ValueError,
    including one scipy raises while checking its inputs, is not.
    """
    if isinstance(e, (RecursionError, NotImplementedError)):
        return False
    if isinstance(e, RuntimeError):
        return True
    if not isinstance(e, ValueError) or str(e) != EVENT_LOCATION_FAILED:
        return False
    tb = e.__traceback__
    if tb is None:
        return False
    while tb.tb_next is not None:
        tb = tb.tb_next
    return tb.tb_frame.f_globals.get("__name__", "").startswith("scipy.")


def measure_point(task: tuple[Any, ...]) -> dict[str, Any]:
    """Finds g_Na^ref and the window at one coupling configuration.

    Args:
        task: (couple12, couple21, mode, target, bracket, rel_tol,
            delay_tol): the coupling, the model mode, the reference input
            [nS], the gNa2 bracket [nS] and the tolerances (rel_tol for
            g_Na^ref and the thresholds, delay_tol [ms] for the window's
            edge).

    Returns:
        dict(couple12, couple21, status, gna_ref, threshold, spike_height,
        window_us, note); values not found are nan (those found before a
        failing run are kept), and note is the error message of an
        "unreferenced" or "failed" point ("" otherwise).
    """
    c12, c21, mode, target, bracket, rel_tol, delay_tol = task
    with plane.solver_mode(mode):
        return _measure(c12, c21, target, bracket, rel_tol, delay_tol)


def _measure(
    c12: float,
    c21: float,
    target: float,
    bracket: tuple[float, float],
    rel_tol: float,
    delay_tol: float,
) -> dict[str, Any]:
    """measure_point's searches, in the mode already set."""
    out = {
        "couple12": c12,
        "couple21": c21,
        "gna_ref": math.nan,
        "threshold": math.nan,
        "spike_height": math.nan,
        "window_us": math.nan,
        "note": "",
    }
    try:
        cal = coincidence.calibrated_gna2(
            target,
            plane.make_cell(c12, c21),
            bracket=bracket,
            rel_tol=rel_tol,
        )
    except ValueError as e:
        status = "unreferenced" if str(e).startswith(NO_CROSSING) else "failed"
        return {**out, "status": status, "note": str(e)}
    except RuntimeError as e:  # the solver failed on a run
        if not _run_failed(e):
            raise
        return {**out, "status": "failed", "note": str(e)}
    cell = plane.make_cell(c12, c21, gNa2=cal.gNa2)
    out |= {"gna_ref": cal.gNa2, "threshold": cal.threshold}
    try:
        height = plane._spike_height(cell, cal.threshold)
        out["spike_height"] = height
        if height < plane.MIN_SPIKE_MV:
            return {**out, "status": "graded"}
        width, _ = coincidence.coincidence_window(
            cell,
            plane.MARGIN,
            rel_tol=rel_tol,
            delay_tol=delay_tol,
            threshold0=cal.threshold,
        )
    except (RuntimeError, ValueError) as e:
        if not _run_failed(e):
            raise
        return {**out, "status": "failed", "note": str(e)}
    return {
        **out,
        "status": "fires" if math.isfinite(width) else "wide",
        "window_us": 1000 * width,
    }


def window_distance(
    window_us: float, ref_window_us: float = MULTI_WINDOW_US
) -> float:
    """Returns (window - reference) / reference, or nan without a window."""
    if window_us is None or not math.isfinite(window_us):
        return math.nan
    return (window_us - ref_window_us) / ref_window_us


def locate(
    points: list[dict[str, Any]], ref_window_us: float = MULTI_WINDOW_US
) -> tuple[dict[str, Any], float]:
    """Finds the spiking point whose window is closest to a reference.

    Args:
        points: measure_point()'s dicts.
        ref_window_us: The reference window [us].

    Returns:
        (point, distance): the first of the closest points, and its
        window_distance() (signed: negative if its window is narrower).

    Raises:
        ValueError: If no point fires with a finite window.
    """
    best, best_d = None, math.inf
    for p in points:
        d = window_distance(p["window_us"], ref_window_us)
        if p["status"] == "fires" and math.isfinite(d) and abs(d) < best_d:
            best, best_d = p, abs(d)
    if best is None:
        raise ValueError("no point fires with a finite window")
    return best, window_distance(best["window_us"], ref_window_us)


def markdown(points: list[dict[str, Any]]) -> str:
    """Returns the points as a Markdown table, by forward then backward."""
    fmt = plane._fmt
    rows = [
        "| couple12 | couple21 | point | status | g_Na^ref (nS) "
        "| spike (mV) | 3% window (us) | window vs 45-cpt |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for p in sorted(points, key=lambda p: (p["couple12"], p["couple21"])):
        d = window_distance(p["window_us"])
        rows.append(
            f"| {p['couple12']:.4g} | {p['couple21']:.4g} "
            f"| {p.get('label', '')} | {p['status']} "
            f"| {fmt(p['gna_ref'], '.1f')} "
            f"| {fmt(p['spike_height'], '.1f')} "
            f"| {fmt(p['window_us'], '.1f')} | {fmt(d, '+.3f')} |"
        )
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> None:
    """Sweeps the plane and prints the row; saves it as JSON.

    Args:
        argv: The arguments, or None for sys.argv.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/coupling_plane_ref")
    ap.add_argument(
        "--step",
        type=float,
        help=f"grid spacing of both axes (default {plane.DEFAULT_STEP}; "
        f"--quick {plane.QUICK_STEP})",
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
        help=f"the {plane.QUICK_STEP} grid and tolerances of 1e-3: "
        "a smoke test, not results",
    )
    a = ap.parse_args(argv)
    step = a.step or (plane.QUICK_STEP if a.quick else plane.DEFAULT_STEP)
    rel_tol = delay_tol = 1e-3 if a.quick else 1e-4
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    names = plane.landmarks()
    points = plane.grid(step)
    points += [c for c in names.values() if c not in points]
    tasks = [
        (c12, c21, a.mode, GOLDWYN_EPSG_PEAK_NS, BRACKET, rel_tol, delay_tol)
        for c12, c21 in points
    ]
    with msoaxon.process_pool(a.workers) as pool:
        results = msoaxon.map_tasks(measure_point, tasks, executor=pool)
    by_coords = {v: k for k, v in names.items()}
    for p in results:
        p["label"] = by_coords.get((p["couple12"], p["couple21"]), "")
    try:
        best, best_d = locate(results)
    except ValueError:
        best, best_d = None, math.nan

    print(
        f"reference input: Goldwyn's unitary EPSG, peak "
        f"{GOLDWYN_EPSG_PEAK_NS:.4f} nS per EPSG, kinetics {synaptic.EPSG_TAU}"
        f" ms; TwoCpt.m cell (node {plane.NODE}) at -68 mV; grid step {step:g}"
        f"; gNa2 bracket {BRACKET[0]:g} to {BRACKET[1]:g} nS; tolerances "
        f"{rel_tol:g}"
    )
    print()
    print(markdown(results))
    print()
    counts = {s: sum(p["status"] == s for p in results) for s in STATUSES}
    print("points: " + ", ".join(f"{n} {s}" for s, n in counts.items() if n))
    for p in results:
        if p["note"]:
            print(f"({p['couple12']:.4g}, {p['couple21']:.4g}): {p['note']}")
    if best is None:
        print("45-compartment model: not placed, no point fires")
    else:
        print(
            f"45-compartment model ({MULTI_WINDOW_US} us) placed at "
            f"couple12={best['couple12']:.4g}, couple21={best['couple21']:.4g}"
            f": {best['window_us']:.1f} us, g_Na^ref {best['gna_ref']:.1f} nS"
            f", window {best_d:+.3f} off"
        )
    record = {
        "mode_requested": _fast.requested(a.mode),
        "quick": a.quick,
        "step": step,
        "reference_input_peak_nS": GOLDWYN_EPSG_PEAK_NS,
        "epsg_tau_ms": list(synaptic.EPSG_TAU),
        "bracket_nS": list(BRACKET),
        "rel_tol": rel_tol,
        "delay_tol_ms": delay_tol,
        "margin": plane.MARGIN,
        "reference_window_us": MULTI_WINDOW_US,
        "points": results,
        "located": None if best is None else {**best, "distance": best_d},
        "args": vars(a),
    }
    path = out / "coupling_plane_ref.json"
    path.write_text(json.dumps(plane._clean(record), indent=1))
    print(f"saved {path}")


if __name__ == "__main__":
    main()
