"""Resonance of the soma against Mikiel-Hunter et al 2016 (issue #83).

    uv run scripts/resonance.py --out-dir figures/resonance

Their gerbil MSO model at 35 C resonates at 242 Hz subthreshold (the peak of
the soma's impedance), 285 Hz for spikes (the sine frequency with the lowest
threshold) and 317 Hz for EPSC trains (the rate with the lowest threshold), all
KLT dependent. This measures the same three in the 45-compartment model, with
KLT replaced by a leak (multi.membrane's klt_to_leak) and in the two-compartment
model, with and without the same replacement (two_cpt's klt_to_leak). See
msoaxon/resonance.py for the protocols and how they differ from the paper's.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m
(the other MATLAB files: the same address with their name)
"""

import argparse
import json
import math
import os
import pathlib
from typing import Any

import msoaxon
from msoaxon import _fast, measure, resonance

TARGETS = {"subthreshold": 242.0, "spike": 285.0, "epsg": 317.0}  # [Hz]
REBALANCED = {"rebalance_rest": True}
ARMS = {
    "45-compartment (msoAxon.m)": ("multi", None),
    "45-compartment, rest rebalanced": ("multi", REBALANCED),
    "45-compartment, KLT frozen at its resting conductance": (
        "multi",
        {**REBALANCED, "klt_to_leak": "chord"},
    ),
    "45-compartment, KLT replaced by its slope conductance": (
        "multi",
        {**REBALANCED, "klt_to_leak": "slope"},
    ),
    "2-compartment (TwoCpt.m)": ("two", None),
    "2-compartment, KLT frozen at its resting conductance": (
        "two",
        {"klt_to_leak": "chord"},
    ),
    "2-compartment, KLT replaced by its slope conductance": (
        "two",
        {"klt_to_leak": "slope"},
    ),
}
# each arm's (model, variant) for plotting.model_style: one colour per model,
# its variants dashed, dotted or dash-dotted
ARM_STYLES = {
    "45-compartment (msoAxon.m)": ("multi", 0),
    "45-compartment, rest rebalanced": ("multi", 2),
    "45-compartment, KLT frozen at its resting conductance": ("multi", 3),
    "45-compartment, KLT replaced by its slope conductance": ("multi", 1),
    "2-compartment (TwoCpt.m)": ("two", 0),
    "2-compartment, KLT frozen at its resting conductance": ("two", 3),
    "2-compartment, KLT replaced by its slope conductance": ("two", 1),
}
# --quick: a smoke test with coarse grids, short trains and loose tolerances
QUICK_ARMS = (
    "45-compartment (msoAxon.m)",
    "45-compartment, KLT replaced by its slope conductance",
    "2-compartment (TwoCpt.m)",
)
QUICK: dict[str, dict[str, Any]] = {
    "zap": {"freqs": (20.0, 200.0, 350.0, 500.0), "n_fine": 3},
    "sine": {"freqs": (250.0, 450.0, 650.0), "n_fine": 1},
    "epsg": {"freqs": (300.0, 400.0, 500.0), "n_fine": 1},
    "thresholds": {"dur": 20.0, "rel_tol": 3e-2},
}


def _clean(x: Any) -> Any:
    """Returns x with nan and inf as None, so the JSON is strict."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _best(d: dict[str, Any], dip: bool = False) -> str:
    """Names a threshold curve's resonance: its frequency, or that it has none.

    A minimum at the end of the swept range, or one less than
    resonance.MIN_RATIO below the lowest frequency's threshold, is no
    resonance; the text then gives the dip and where the minimum sat.
    With dip, a resonance's own dip (the threshold at the lowest
    frequency over the minimum) follows its frequency, as PYTHON.md
    quotes it.
    """
    if d["resonant"]:
        return f"{d['f_best']:.0f} Hz" + (
            f" (dip {d['dip']:.2f})" if dip else ""
        )
    return f"none (dip {d['dip']:.2f}, minimum at {d['f_best']:.0f} Hz)"


def measure_arm(
    model: str,
    knobs: dict[str, Any] | None,
    quick: bool,
    pool: Any,
) -> dict[str, Any]:
    """Measures the three resonances, and the input resistance, of one arm.

    In the mode MSOAXON_MODE selects, as the pool's workers do.

    Args:
        model: "multi" or "two".
        knobs: multi.membrane keywords ("multi") or two_cpt keywords
            ("two"), or None for the default membrane.
        quick: Use QUICK's grids and tolerances.
        pool: A process pool.

    Returns:
        dict(rin, subthreshold, spike, epsg): passive_response's input
        resistance and time constant, and the three measurements of
        msoaxon.resonance.
    """
    cell = (
        msoaxon.Multi(membrane=knobs)
        if model == "multi"
        else msoaxon.Two(params=knobs)
    )
    q: dict[str, dict[str, Any]] = (
        QUICK
        if quick
        else {"zap": {}, "sine": {}, "epsg": {}, "thresholds": {}}
    )
    rin = measure.passive_response(cell)._asdict()
    return {
        "rin": {k: float(v) for k, v in rin.items()},
        "subthreshold": resonance.subthreshold_resonance_scan(
            cell, executor=pool, **q["zap"]
        )._asdict(),
        "spike": resonance.spike_resonance_scan(
            cell, executor=pool, **q["sine"], **q["thresholds"]
        )._asdict(),
        "epsg": resonance.epsg_resonance_scan(
            cell, executor=pool, **q["epsg"], **q["thresholds"]
        )._asdict(),
    }


def summary(name: str, r: dict[str, Any]) -> str:
    """Returns the arm's one-line summary."""
    z, s, e = r["subthreshold"], r["spike"], r["epsg"]
    return (
        f"{name}: Rin {r['rin']['rin_steady']:.1f} MOhm; "
        + (
            f"subthreshold {z['f_res']:.0f} Hz (Q {z['q']:.2f})"
            if z["resonant"]
            else f"no subthreshold resonance (Q {z['q']:.2f})"
        )
        + f"; spike {_best(s, dip=True)}; EPSG train {_best(e, dip=True)}"
    )


def markdown(results: dict[str, Any]) -> str:
    """Returns the results as a Markdown table."""
    rows = [
        "| Model | R_in (MOhm) | Subthreshold resonance, Q "
        "| Spike resonance | EPSG-train minimum |",
        "|---|---|---|---|---|",
        f"| Mikiel-Hunter 2016 | | {TARGETS['subthreshold']:.0f} Hz "
        f"| {TARGETS['spike']:.0f} Hz | {TARGETS['epsg']:.0f} Hz |",
    ]
    for name, r in results.items():
        z = r["subthreshold"]
        sub = (
            f"{z['f_res']:.0f} Hz, Q {z['q']:.2f}"
            if z["resonant"]
            else f"none (Q {z['q']:.2f})"
        )
        rows.append(
            f"| {name} | {r['rin']['rin_steady']:.1f} | {sub} "
            f"| {_best(r['spike'])} | {_best(r['epsg'])} |"
        )
    return "\n".join(rows)


def peak(key: str, d: dict[str, Any]) -> tuple[float, float] | None:
    """Returns the point a panel marks for one arm: its resonance.

    Args:
        key: "subthreshold", "spike" or "epsg".
        d: That protocol's result for the arm (or its JSON).

    Returns:
        (frequency [Hz], value): the impedance peak (f_res, z_peak) or the
        threshold minimum (f_best, threshold), or None when the arm has no
        resonance.
    """
    if not d.get("resonant"):
        return None
    if key == "subthreshold":
        return d["f_res"], d["z_peak"]
    return d["f_best"], d["threshold"]


def legend_label(name: str, r: dict[str, Any]) -> str:
    """Returns an arm's legend entry: its name and its three resonances.

    Args:
        name: The arm.
        r: Its results (or their JSON).

    Returns:
        "name: 373 (+131), 475 (+190), 434 (+117) Hz", each resonance with
        its offset from TARGETS, or "none" for a protocol without one.
    """
    parts = []
    for key, target in TARGETS.items():
        at = peak(key, r[key])
        parts.append(
            "none" if at is None else f"{at[0]:.0f} ({at[0] - target:+.0f})"
        )
    return f"{name}: {', '.join(parts)} Hz"


def plot(
    results: dict[str, Any],
    path: pathlib.Path,
    data: dict[str, Any] | None = None,
    args: dict[str, Any] | None = None,
) -> None:
    """Draws the three curves of every arm, as path.png and path.pdf.

    Args:
        results: Per arm, what measure_arm() returns (or its JSON).
        path: Where to save the figure.
        data: The JSON to write beside it (see plotting.save), or None.
        args: The script's arguments, for the JSON.
    """
    # imported here rather than at the top, like the pool scripts, so importing
    # this module stays cheap
    from msoaxon import plotting

    plotting.agg()
    fig = plotting.figure("double", height=3.4)
    axes = fig.subplots(1, 3)
    panels = (
        (
            "subthreshold",
            "z",
            plotting.units("Soma impedance |Z|", "MOhm"),
            "Frequency (Hz)",
        ),
        ("spike", "thresholds", "Sine-train threshold (pA)", "Frequency (Hz)"),
        (
            "epsg",
            "thresholds",
            "EPSG-train threshold (nS per event)",
            "Rate (Hz)",
        ),
    )
    for ax, (key, ykey, ylabel, xlabel) in zip(axes, panels, strict=True):
        for name, r in results.items():
            d = r[key]
            style = plotting.model_style(*ARM_STYLES[name])
            ax.plot(d["freqs"], d[ykey], marker=".", label=name, **style)
            # the arm's resonance (its value and offset are in the legend)
            at = peak(key, d)
            if at is not None:
                ax.plot(*at, marker="D", ms=5, mec="k", color=style["color"])
        ax.axvline(TARGETS[key], color=plotting.GREY, ls=":", lw=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if key != "subthreshold":
            ax.set_yscale("log")
            plotting.plain_log_ticks(ax)
    # one legend for the three panels, below them: at 7 in the arm names are
    # wider than a panel
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        [legend_label(name, results[name]) for name in names],
        loc="outside lower center",
    )
    fig.suptitle(
        "Dotted lines: Mikiel-Hunter et al 2016 (242, 285, 317 Hz)\n"
        "Diamonds: resonances; legend: subthreshold, spike, EPSG [Hz] "
        "(offset from the paper's)"
    )
    plotting.save(fig, path, data=data, args=args)


def main() -> None:
    """Runs the resonance protocols and saves the figure and JSON."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/resonance")
    ap.add_argument(
        "--mode",
        choices=("exact", "fast", "native"),
        help="model mode (default: native when the extension is installed, "
        "within solver tolerance of the reference; fast is about 8x slower "
        "and bit-identical to exact here)",
    )
    ap.add_argument("--workers", type=int, help="processes (default: all)")
    ap.add_argument(
        "--quick",
        action="store_true",
        help="coarse grids, 20 ms trains and 3%% tolerance, three models: "
        "a smoke test, not results",
    )
    ap.add_argument(
        "--replot",
        metavar="JSON",
        help="redraw the figure from a previous run's JSON, beside it, "
        "without simulating",
    )
    a = ap.parse_args()
    if a.replot:
        plot(
            json.loads(pathlib.Path(a.replot).read_text())["results"], a.replot
        )
        print(f"redrew {a.replot}")
        return
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if a.mode is not None:  # the new API takes no mode: MSOAXON_MODE does
        os.environ[_fast.MODE_ENV] = a.mode
    results = {}
    with msoaxon.process_pool(a.workers) as pool:
        for name, (model, knobs) in ARMS.items():
            if a.quick and name not in QUICK_ARMS:
                continue
            results[name] = measure_arm(model, knobs, a.quick, pool)
            print(summary(name, results[name]), flush=True)
    print()
    print(markdown(results))
    plot(
        results,
        out / "resonance.png",
        data=_clean(
            {
                "mode": a.mode or "default",
                "quick": a.quick,
                "targets_hz": TARGETS,
                "results": results,
            }
        ),
        args=vars(a),
    )
    print(f"saved {out}/resonance.png, .pdf and .json")


if __name__ == "__main__":
    main()
