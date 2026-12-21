"""Writes the comparison page (issue #329) from both sides' JSON files.

    uv run scripts/compare_matlab/report.py RESULTS_DIR OUT.md

RESULTS_DIR holds matlab_<part>.json and python_<part>.json for the parts
results and accuracy, and matlab_speed_r<k>.json / python_speed_r<k>.json for
each round. A part that is missing (it failed, or was not run) is named in the
page and the other sections are still written. Every difference in the results
gets a cause: the solver, a bug fixed on purpose (PYTHON.md, "Deliberate
differences"), or UNEXPLAINED, and the unexplained ones are listed first.
"""
# ruff: noqa: E501 (long lines are the page's sentences)

import json
import pathlib
import statistics
import sys
from typing import Any

import numpy as np

from msoaxon import coincidence

# What counts as solver-sized (ode15s against BDF, each within its tolerance)
PEAK_MV, PEAK_MS, REST_MV = 0.5, 0.02, 0.1
PAIR_NS, STEP_PA, WINDOW_MS = (
    2.0,
    20.0,
    0.02,
)  # BinarySearch.m stops at 1 nS (10 pA) and rounds
MARGINS = (0.05, 0.2)
GKHT = "bug fixed on purpose: `gKHT` of TwoCpt.m (PYTHON.md, 'Deliberate differences')"
SOLVER = "solver (ode15s against BDF)"
SEARCH = "search: BinarySearch.m stops at a step of 1 nS (10 pA for a step) and rounds"
LOCATION1 = "bug fixed on purpose: `location1` in BinarySearch.m's second loop"


def load(d: pathlib.Path, name: str) -> Any:
    """Returns a JSON file of the results directory, or None if it is missing."""
    p = d / name
    return json.loads(p.read_text()) if p.exists() else None


def arr(x: Any) -> np.ndarray:
    """Returns x as a float array (null, MATLAB's NaN, becomes nan)."""
    return np.atleast_1d(np.array(x, dtype=float))  # null (NaN) becomes nan


def med_range(v: Any, scale: float = 1.0, unit: str = "") -> str:
    """Returns "median (min–max)" of v, scaled, with a unit."""
    v = arr(v) * scale
    v = v[np.isfinite(v)]
    if not v.size:
        return "n/a"
    return f"{np.median(v):.4g} ({v.min():.3g}–{v.max():.3g}){unit}"


def peak(tr: dict) -> tuple[float, float, float, float]:
    """Returns a trace's soma peak, its time, the axon peak and its time."""
    t, s, a = arr(tr["t"]), arr(tr["soma"]), arr(tr["axon"])
    i, j = int(np.nanargmax(s)), int(np.nanargmax(a))
    return s[i], t[i], a[j], t[j]


def max_diff(a: dict, b: dict) -> float:
    """Largest voltage difference, soma or axon, on both runs' own time points."""
    worst = 0.0
    for x, y in ((a, b), (b, a)):
        for k in ("soma", "axon"):
            ty, vy = arr(y["t"]), arr(y[k])
            worst = max(
                worst,
                float(
                    np.nanmax(
                        np.abs(arr(x[k]) - np.interp(arr(x["t"]), ty, vy))
                    )
                ),
            )
    return worst


def explain(ok_shipped: bool, ok_compat: bool | None) -> str:
    """The cause of a 2-CPT difference, from the shipped and compat cells."""
    if ok_shipped:
        return (
            SOLVER
            + "; the gKHT and tolerance departures are inside the limits too"
        )
    return GKHT if ok_compat else "UNEXPLAINED"


def trace_ok(m: dict, p: dict) -> bool:
    """Returns whether two runs agree to solver size."""
    pm, pp = peak(m), peak(p)
    return (
        abs(pm[0] - pp[0]) <= PEAK_MV
        and abs(pm[2] - pp[2]) <= PEAK_MV
        and abs(pm[1] - pp[1]) <= PEAK_MS
        and abs(pm[3] - pp[3]) <= PEAK_MS
    )


def compare_traces(mt: dict, pt: dict, cases: list) -> tuple[list, list]:
    """Rows of (case, model, matlab peaks, python peaks, largest diff, cause)."""
    rows = []
    for k, (m, p) in enumerate(zip(mt, pt, strict=False), 1):
        c = cases[k - 1]
        for model in ("multi", "two"):
            variants = ("multi",) if model == "multi" else ("two", "two_compat")
            oks = {v: trace_ok(m[model], p[v]) for v in variants}
            cause = (
                SOLVER
                if model == "multi" and oks["multi"]
                else (
                    "UNEXPLAINED"
                    if model == "multi"
                    else explain(oks["two"], oks["two_compat"])
                )
            )
            for v in variants:
                pm, pp = peak(m[model]), peak(p[v])
                rows.append(
                    [
                        f"{k}: {c['stim']} {c['amp']}, node {c['node']}",
                        v,
                        f"{pm[0]:.2f} / {pm[2]:.2f} @ {pm[1]:.3f}",
                        f"{pp[0]:.2f} / {pp[2]:.2f} @ {pp[1]:.3f}",
                        f"{max_diff(m[model], p[v]):.3g}",
                        cause
                        if v == variants[0]
                        else "same, with TwoCpt.m's gKHT and 1e-6",
                    ]
                )
    bad = [
        ["voltage over time", f"{r[0]}, {r[1]}", f"{r[4]} mV", r[-1]]
        for r in rows
        if r[-1] == "UNEXPLAINED"
    ]
    return rows, bad


def table(head: list[str], rows: list[list[Any]]) -> str:
    """Returns a Markdown table."""
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def thresholds(mres: dict, pres: dict, speed1: dict | None) -> tuple[str, list]:
    """The threshold curve, rheobase and coincidence windows, with causes."""
    bad, rows = [], []
    s = speed1["sweep25"] if speed1 else None
    if s is None:
        return "MATLAB's 25-point sweep is missing.\n", bad
    mm, mt = arr(s["multi"]), arr(s["two"])
    delays = [(i) / 25 for i in range(len(mm))]
    for name, mv, hv, sv, svc in (
        (
            "45 compartments",
            mm,
            arr(pres["halving"]["multi"]),
            arr(pres["search"]["multi"]),
            None,
        ),
        (
            "2 compartments",
            mt,
            arr(pres["halving"]["two"]),
            arr(pres["search"]["two"]),
            arr(pres["search"]["two_compat"]),
        ),
    ):
        d_h = np.abs(mv - hv)
        d_s = np.abs(mv - sv)
        d_c = np.abs(mv - svc) if svc is not None else None
        ok = bool(d_h.max() <= PAIR_NS)
        if ok:
            cause = SOLVER + (
                ", with the search's own resolution" if d_s.max() > 0.5 else ""
            )
        elif d_c is not None and d_c.max() <= PAIR_NS:
            cause = GKHT
        elif d_c is not None and (mv == 0).any():
            cause = LOCATION1
        else:
            cause = "UNEXPLAINED"
        if cause == "UNEXPLAINED":
            bad.append(["threshold curve", name, f"{d_h.max():.3g} nS", cause])
        rows.append(
            [
                name,
                f"{mv.min():.0f}–{mv.max():.0f}",
                f"{d_h.max():.3g}",
                f"{d_s.max():.3g}",
                "" if d_c is None else f"{d_c.max():.3g}",
                cause,
            ]
        )
    text = (
        "Threshold of an EPSG pair against the delay between the two, 0 to "
        f"{delays[-1]:.2f} ms in steps of 0.04 (BinarySearch.m's grid); "
        "'same search' is `halving_threshold`, the port of BinarySearch.m's own "
        "bisection, and 'own search' the package's, to a relative 1e-4.\n\n"
    )
    text += table(
        [
            "model",
            "MATLAB range [nS]",
            "largest difference, same search [nS]",
            "…, package's own search [nS]",
            "…, own search with TwoCpt.m's gKHT [nS]",
            "cause",
        ],
        rows,
    )
    wrows = []
    for margin in MARGINS:
        wm = coincidence.threshold_curve_width(delays, mm, margin)
        wt = coincidence.threshold_curve_width(delays, mt, margin)
        for name, key, w in (("45", "multi", wm), ("2", "two", wt)):
            wp = coincidence.threshold_curve_width(
                delays, pres["search"][key], margin
            )
            ok = bool(np.isnan(w) and np.isnan(wp) or abs(w - wp) <= WINDOW_MS)
            wrows.append(
                [
                    f"{margin:.0%}",
                    name,
                    f"{w:.3f}",
                    f"{wp:.3f}",
                    SOLVER if ok else (GKHT if key == "two" else "UNEXPLAINED"),
                ]
            )
            if wrows[-1][-1] == "UNEXPLAINED":
                bad.append(
                    [
                        "coincidence window",
                        name,
                        f"{w:.3f} vs {wp:.3f} ms",
                        "UNEXPLAINED",
                    ]
                )
    text += "\nCoincidence window (full width, ms) read off each curve the same way:\n\n"
    text += table(
        ["margin", "compartments", "MATLAB", "msoaxon", "cause"], wrows
    )
    rh = [
        [k, f"{mres['rheobase'][v]:.0f}", f"{pres['rheobase'][v]:.0f}"]
        for k, v in (("45", "multi"), ("2", "two"))
    ]
    text += "\nRheobase (BinarySearch.m's 10 ms step, pA):\n\n"
    for r in rh:
        c = (
            SEARCH
            if abs(float(r[1]) - float(r[2])) <= STEP_PA
            else (GKHT if r[0] == "2" else "UNEXPLAINED")
        )
        if c == "UNEXPLAINED":
            bad.append(["rheobase", r[0], f"{r[1]} vs {r[2]}", c])
        r.append(c)
    return text + table(["compartments", "MATLAB", "msoaxon", "cause"], rh), bad


def results_section(d: pathlib.Path, cases: list) -> tuple[str, list]:
    """Returns the results section and its unexplained rows."""
    mres, pres = load(d, "matlab_results.json"), load(d, "python_results.json")
    if not (mres and pres):
        return "Missing: " + ", ".join(
            n
            for n, v in (
                ("matlab_results.json", mres),
                ("python_results.json", pres),
            )
            if not v
        ) + ".\n", []
    rows, bad = compare_traces(mres["traces"], pres["traces"], cases)
    text = (
        "Voltage over time, soma / axon peak [mV] @ time of the soma peak [ms]; "
        "the largest difference is over both runs' own time points, "
        "interpolated linearly, so it includes that interpolation.\n\n"
    )
    text += table(
        ["input", "model", "MATLAB", "msoaxon", "largest diff [mV]", "cause"],
        rows,
    )
    rest, dv = [], {}
    for v in ("multi", "two", "two_compat"):
        m, p = mres["rest"]["multi" if v == "multi" else "two"], pres["rest"][v]
        dv[v] = abs(arr(m["soma"])[-1] - arr(p["soma"])[-1]) <= REST_MV
        row = [v]
        for tr in (m, p):
            s, a = arr(tr["soma"]), arr(tr["axon"])
            row += [f"{s[0]:.3f} → {s[-1]:.3f}", f"{a[-1] - a[0]:+.4f}"]
        rest.append(row)
    rest[0].append(SOLVER if dv["multi"] else "UNEXPLAINED")
    rest[1].append(explain(dv["two"], dv["two_compat"]))
    rest[2].append("same, with TwoCpt.m's gKHT and 1e-6")
    bad += [
        ["resting potential", r[0], "", r[-1]]
        for r in rest
        if r[-1] == "UNEXPLAINED"
    ]
    text += "\nResting potential without input over 100 ms (soma start → end; axon drift, mV):\n\n"
    text += table(
        [
            "model",
            "MATLAB soma",
            "MATLAB axon drift",
            "msoaxon soma",
            "msoaxon axon drift",
            "cause",
        ],
        rest,
    )
    sp = load(d, "matlab_speed_r1.json")
    t, b = thresholds(mres, pres, sp)
    text += "\n" + t + "\n" + syn_section(mres, pres)
    return text, bad + b


def syn_section(mres: dict, pres: dict) -> str:
    """Returns the Synaptic tables."""
    g = arr(mres["synaptic"]["noise_g"])
    own = pres["own_noise"]
    text = (
        "Synaptic: `Synaptic.m`'s noise comes from MATLAB's generator, which "
        "numpy cannot repeat, so msoaxon was given the noise trace MATLAB "
        + (
            "saved"
            if not pres["own_noise_used"]
            else "would have saved (missing: numpy's own noise was used)"
        )
        + ".\n\n"
    )
    text += table(
        ["noise [conductance]", "mean", "std", "max"],
        [
            [
                "MATLAB (saved)",
                f"{g.mean():.4g}",
                f"{g.std():.4g}",
                f"{g.max():.4g}",
            ],
            [
                "numpy, same seed",
                f"{own['mean']:.4g}",
                f"{own['std']:.4g}",
                f"{own['max']:.4g}",
            ],
        ],
    )
    rows = []
    for v in ("multi", "two", "two_compat"):
        m, p = (
            mres["synaptic"]["multi" if v == "multi" else "two"],
            pres["synaptic"][v],
        )
        pm, pp = peak(m), peak(p)
        rows.append(
            [
                v,
                f"{pm[0]:.2f} / {pm[2]:.2f}",
                f"{pp[0]:.2f} / {pp[2]:.2f}",
                f"{max_diff(m, p):.3g}",
            ]
        )
    return (
        text
        + "\nSoma / axon peak [mV] on that noise:\n\n"
        + table(["model", "MATLAB", "msoaxon", "largest diff [mV]"], rows)
    )


def err(run: dict) -> float:
    """Largest difference of a run from the tight one, at the run's own steps."""
    t = arr(run["default"]["t"])
    return max(
        float(
            np.nanmax(
                np.abs(
                    arr(run["default"][k])
                    - np.interp(t, arr(run["tight"]["t"]), arr(run["tight"][k]))
                )
            )
        )
        for k in ("soma", "axon")
    )


def accuracy_section(d: pathlib.Path, cases: list) -> tuple[str, list]:
    """Returns the accuracy section and the rows where MATLAB is better."""
    m, p = load(d, "matlab_accuracy.json"), load(d, "python_accuracy.json")
    if not (m and p):
        return "Missing: the accuracy part of one side.\n", []
    rows, better = [], []
    for cm, cp in zip(m["cases"], p["cases"], strict=False):
        c = cases[cm["case"] - 1]
        for model in ("multi", "two"):
            if err(cm[model]) <= err(cp[model]):
                better.append(
                    f"accuracy, input {cm['case']} {model}: MATLAB's error "
                    f"{err(cm[model]):.2g} mV against msoaxon's {err(cp[model]):.2g}"
                )
            for side, run in (("MATLAB", cm[model]), ("msoaxon", cp[model])):
                rows.append(
                    [
                        f"{cm['case']}: {c['stim']}",
                        model,
                        side,
                        f"{err(run):.3g}",
                        med_range(run["default"]["seconds"], 1e3, " ms"),
                        med_range(run["tight"]["seconds"], 1e3, " ms"),
                    ]
                )
    return (
        f"Error against the same code at a tolerance of {m['tight_tol']:g} "
        f"(MATLAB: {m['tight_copy']}), at each run's own steps.\n\n"
        + table(
            ["input", "model", "side", "error [mV]", "time", "time, tight"],
            rows,
        )
    ), better


def speed_section(d: pathlib.Path) -> tuple[str, list]:
    """Returns the speed section and the rows where MATLAB keeps up."""
    ms = [
        json.loads(p.read_text())
        for p in sorted(d.glob("matlab_speed_r*.json"))
    ]
    ps = [
        json.loads(p.read_text())
        for p in sorted(d.glob("python_speed_r*.json"))
    ]
    if not (ms and ps):
        return "Missing: the speed part of one side.\n", []
    n = min(len(ms), len(ps))
    text, rows, better = (
        f"{n} round(s), MATLAB and msoaxon taking turns.\n\n",
        [],
        [],
    )
    for model, label in (
        ("multi", "45 compartments"),
        ("two", "2 compartments"),
    ):
        mt = [x for r in ms for k in r["runs"] for x in arr(k[model])]
        pt = [x for r in ps for k in r["runs"] for x in arr(k[model])]
        ratios = [
            statistics.median(
                np.median(arr(a[model])) / np.median(arr(b[model]))
                for a, b in zip(rm["runs"], rp["runs"], strict=False)
            )
            for rm, rp in zip(ms, ps, strict=False)
        ]
        rows.append(
            [
                f"one run, {label}",
                med_range(mt, 1e3, " ms"),
                med_range(pt, 1e3, " ms"),
                med_range(ratios, 1, "×"),
            ]
        )
        if min(ratios) <= 1.2:
            better.append(f"one run, {label}: ratio down to {min(ratios):.2f}×")
    for key, label in (
        ("sweep5", "sweep, 5 thresholds"),
        ("sweep25", "sweep, 25 thresholds"),
    ):
        pk = "halving" + key[5:]
        mt = [r[key]["seconds"] for r in ms]
        for suffix, what in (
            ("_1", "BinarySearch.m's search, one core"),
            ("_all", "BinarySearch.m's search, all cores"),
        ):
            pt = [r[pk + suffix] for r in ps]
            ratios = [a / b for a, b in zip(mt, pt, strict=False)]
            rows.append(
                [
                    f"{label}: {what}",
                    med_range(mt, 1, " s"),
                    med_range(pt, 1, " s"),
                    med_range(ratios, 1, "×"),
                ]
            )
            if min(ratios) <= 1.2:
                better.append(
                    f"{label}, {what}: ratio down to {min(ratios):.2f}×"
                )
    pt = [r["search25_1"] for r in ps]
    rows.append(
        [
            "sweep, 25 thresholds: msoaxon's own search, one core",
            "–",
            med_range(pt, 1, " s"),
            "–",
        ]
    )
    text += table(
        ["", "MATLAB", "msoaxon, native", "ratio, median over rounds"], rows
    )
    return text + "\n" + speed_extra(d, ms, ps), better


def speed_extra(d: pathlib.Path, ms: list, ps: list) -> str:
    """Returns the runs, cores, start-up and memory notes."""
    res = load(d, "matlab_results.json")
    lines = []
    if res and "runs" in res:
        per = (
            res["runs"]["multi"] / res["runs"]["points"],
            res["runs"]["two"] / res["runs"]["points"],
        )
        lines.append(
            f"- **Model runs per threshold** (BinarySearch.m, profiler): MATLAB "
            f"{per[0]:.1f} (45 compartments) and {per[1]:.1f} (2 compartments). "
            "`halving_threshold` is the same bisection, so it makes the same runs "
            "when the thresholds agree; native mode runs the whole search in "
            "Rust, which counts none of them. The package's own search is "
            "compared by time above."
        )
    lines.append(
        "- **One core against all cores:** the 2020 files are serial and were not "
        "changed (a `parfor` copy needs the Parallel Computing Toolbox); only "
        "msoaxon has an all-cores row. A pool's start-up is inside its time, "
        "so a small job can be slower on all cores."
    )
    lines.append(
        f"- **Start-up:** MATLAB first call (loading the files) "
        f"{med_range([r['first_call_s'] for r in ms], 1, ' s')}; msoaxon, fresh "
        f"process: import {med_range([r['startup']['import_s'] for r in ps], 1, ' s')}, "
        f"first run {med_range([r['startup']['first_run_s'] for r in ps], 1, ' s')}. "
        "MATLAB's own start-up is not in a script's reach."
    )
    rss = [
        med_range(
            [r["peak_rss_mb"] for r in rs if r.get("peak_rss_mb")], 1, " MB"
        )
        for rs in (ms, ps)
    ]
    lines.append(
        f"- **Peak memory** of the speed part's process: MATLAB {rss[0]}; "
        f"msoaxon {rss[1]} (the main process, not its pool's workers)."
    )
    return "\n".join(lines) + "\n"


def build(d: pathlib.Path, cases: list) -> str:
    """Returns the page. Each section is built alone, so one failure stays one."""
    out: list[str] = []
    errors: list[str] = []

    def section(title: str, fn: Any) -> Any:
        try:
            text, extra = fn()
        except Exception as e:  # noqa: BLE001 - one section must not take the others
            errors.append(f"{title}: {type(e).__name__}: {e}")
            text, extra = f"Not built: {type(e).__name__}: {e}\n", []
        out.append(f"## {title}\n\n{text}")
        return extra

    bad = section("Results", lambda: results_section(d, cases))
    better = section(
        "Accuracy for the time spent", lambda: accuracy_section(d, cases)
    )
    better += section("Speed and cost", lambda: speed_section(d))
    head = "# msoaxon against the original MATLAB code\n\n"
    m1, p1 = (
        load(d, "matlab_speed_r1.json") or {},
        load(d, "python_speed_r1.json") or {},
    )
    head += (
        f"Date {p1.get('date', m1.get('date', '?'))}. MATLAB {m1.get('matlab', '?')} "
        f"({m1.get('cpu', '?')}); msoaxon {p1.get('msoaxon', '?')} native, Python "
        f"{p1.get('python', '?')}, numpy {p1.get('numpy', '?')} ({p1.get('cpu', '?')}); "
        f"{p1.get('cores', '?')} cores. Repeat it with the `compare-matlab` workflow "
        "(Actions, Run workflow), or `gh workflow run compare-matlab.yml`.\n\n"
    )
    head += "## Unexplained differences\n\n"
    head += (
        "**None.**\n\n"
        if not bad and not errors
        else (
            table(["quantity", "what", "difference", "cause"], bad)
            if bad
            else ""
        )
        + (
            "\nSections that could not be built:\n\n"
            + "\n".join(f"- {e}" for e in errors)
            + "\n"
            if errors
            else ""
        )
        + "\n"
    )
    tail = (
        "## Where MATLAB does as well or better\n\nWhere its time is within 1.2× of msoaxon's, or its error is the smaller:\n\n"
        + (
            "\n".join(f"- {b}" for b in better) + "\n"
            if better
            else "In none of the speed measurements above did MATLAB come within 1.2× "
            "of msoaxon, and in none of the accuracy rows was its error the smaller.\n"
        )
    )
    return head + "\n".join(out) + "\n" + tail


def main() -> None:
    """Writes the page: report.py RESULTS_DIR OUT.md."""
    d = pathlib.Path(sys.argv[1])
    cases = json.loads(
        (pathlib.Path(__file__).parent / "cases.json").read_text()
    )["runs"]
    pathlib.Path(sys.argv[2]).write_text(build(d, cases))


if __name__ == "__main__":
    main()
