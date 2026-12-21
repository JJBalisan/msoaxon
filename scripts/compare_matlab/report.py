"""Writes the comparison page (issue #329) from both sides' JSON files.

    uv run scripts/compare_matlab/report.py RESULTS_DIR OUT.md

RESULTS_DIR holds matlab_<part>.json and python_<part>.json for the parts
results and accuracy, and matlab_speed_r<k>.json / python_speed_r<k>.json for
each round. A part that is missing is named in the page and the other sections
are still written.

A difference is called "solver" only with evidence. msoaxon's results come
twice, at the cells' own tolerances and at a much tighter one; the change of
the same quantity between the two is msoaxon's solver error, and the solver may
explain FACTOR times that, plus the step of a search where the two searches
do not share a grid. A larger difference is UNEXPLAINED, except the 2-CPT's
gKHT (PYTHON.md, "Deliberate differences"), whose cell with TwoCpt.m's own
gKHT and tolerance, on the same kind of search, must then be inside the
allowance. Without the evidence the cause is "not shown". Both are listed
first. MATLAB's own solver error is not in the allowance; the accuracy section
shows it. Whatever is missing, partial or fails to build is said so on the page
("Not assessed", "Not measured", "Failed to build"), and the script then exits
with an error; no sentence of "none" or "never" is printed over missing data.
"""
# ruff: noqa: E501 (long lines are the page's sentences)

import json
import pathlib
import sys
from typing import Any

import numpy as np

from msoaxon import coincidence

FACTOR = 3.0  # how many times msoaxon's own solver error the solver may explain
STEP_PAIR = 1.5  # BinarySearch.m's zoom of 1 nS and its rounding to 0.5
MARGIN = 0.1  # the coincidence window's margin
SOLVER, GKHT, NOT_SHOWN = (
    "solver",
    "bug fixed on purpose: `gKHT` of TwoCpt.m",
    "not shown",
)
LOCATION1 = "bug fixed on purpose: `location1` in BinarySearch.m's second loop"
UNEXPLAINED = "UNEXPLAINED"


def load(d: pathlib.Path, name: str) -> Any:
    """Returns a JSON file of the results directory, or None if it is missing."""
    p = d / name
    return json.loads(p.read_text()) if p.exists() else None


def arr(x: Any) -> np.ndarray:
    """Returns x as a float array (null, MATLAB's NaN, becomes nan)."""
    return np.atleast_1d(np.array(x, dtype=float))


def med_range(v: Any, scale: float = 1.0, unit: str = "") -> str:
    """Returns "median (min–max)" of v, scaled, with a unit."""
    v = arr(v) * scale
    v = v[np.isfinite(v)]
    if not v.size:
        return "not measured"
    return f"{np.median(v):.4g} ({v.min():.3g}–{v.max():.3g}){unit}"


def table(head: list[str], rows: list[list[Any]]) -> str:
    """Returns a Markdown table."""
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


# A check is (what, difference, allowance); allowance nan: no evidence.
Check = tuple[str, float, float]


def verdict(checks: list[Check]) -> str:
    """Returns solver, UNEXPLAINED or not shown for a list of checks."""
    if any(d > a for _, d, a in checks):  # False for nan: no verdict from it
        return UNEXPLAINED
    if any(np.isnan(d) or np.isnan(a) for _, d, a in checks):
        return NOT_SHOWN
    return SOLVER


def worst(checks: list[Check]) -> Check:
    """Returns the check with the largest difference compared with its allowance."""

    def ratio(c: Check) -> float:
        _, d, a = c
        if np.isnan(a):
            return np.inf
        return np.inf if a == 0 and d > 0 else (d / a if a else 0.0)

    return max(checks, key=ratio)


def cause(ship: list[Check], compat: list[Check] | None = None) -> str:
    """Returns the cause of a difference of a cell, and of its gKHT twin."""
    v = verdict(ship)
    if v == UNEXPLAINED and compat is not None and verdict(compat) == SOLVER:
        return GKHT
    return v


def row(name: str, m: Any, p: Any, checks: list[Check], why: str) -> list[Any]:
    """Returns a table row: the worst check's difference and allowance."""
    what, d, a = worst(checks)
    return [name, m, p, what, f"{d:.3g}", f"{a:.3g}", why]


HEAD = [
    "quantity",
    "MATLAB",
    "msoaxon",
    "worst of",
    "difference",
    "allowance",
    "cause",
]


def peak(tr: dict) -> list[tuple[str, float]]:
    """Returns a trace's soma and axon peaks and their times."""
    t, s, a = arr(tr["t"]), arr(tr["soma"]), arr(tr["axon"])
    i, j = int(np.nanargmax(s)), int(np.nanargmax(a))
    return [
        ("soma peak [mV]", s[i]),
        ("axon peak [mV]", a[j]),
        ("soma peak time [ms]", t[i]),
        ("axon peak time [ms]", t[j]),
    ]


def max_diff(a: dict, b: dict) -> float:
    """Returns the largest voltage difference, soma or axon, of two runs."""
    worst_d = 0.0
    for x, y in ((a, b), (b, a)):
        for k in ("soma", "axon"):
            ty, vy = arr(y["t"]), arr(y[k])
            d = np.abs(arr(x[k]) - np.interp(arr(x["t"]), ty, vy))
            worst_d = max(worst_d, float(np.nanmax(d)))
    return worst_d


def trace_checks(m: dict, own: dict, tight: dict | None) -> list[Check]:
    """Returns the peaks' and the largest difference's checks of one trace."""
    out = []
    for (what, vm), (_, vo), (_, vt) in zip(
        peak(m),
        peak(own),
        peak(tight) if tight else [("", np.nan)] * 4,
        strict=True,
    ):
        out.append((what, abs(vm - vo), FACTOR * abs(vo - vt)))
    out.append(
        (
            "largest difference [mV]",
            max_diff(m, own),
            FACTOR * max_diff(own, tight) if tight else np.nan,
        )
    )
    return out


def trace_rows(label: str, m: dict, own: dict, tight: dict) -> list[list]:
    """Returns the rows for one input: the model, and for 2-CPT its gKHT twin."""
    rows = []
    for model in ("multi", "two"):
        mm = m[model]
        ship = trace_checks(mm, own[model], tight[model])
        if model == "multi":
            rows.append(
                row(
                    f"{label}, multi",
                    *summary(mm, own[model]),
                    ship,
                    cause(ship),
                )
            )
            continue
        twin = trace_checks(mm, own["two_compat"], tight["two_compat"])
        rows.append(
            row(
                f"{label}, two",
                *summary(mm, own["two"]),
                ship,
                cause(ship, twin),
            )
        )
        rows.append(
            row(
                f"{label}, two with TwoCpt.m's gKHT",
                *summary(mm, own["two_compat"]),
                twin,
                cause(twin),
            )
        )
    return rows


def summary(m: dict, p: dict) -> tuple[str, str]:
    """Returns the soma / axon peaks of two traces as text."""
    f = lambda tr: " / ".join(f"{v:.2f}" for _, v in peak(tr)[:2])  # noqa: E731
    return f(m), f(p)


def curve_checks(mv: Any, own: Any, tight: Any, step: float) -> list[Check]:
    """Returns one check per delay of a threshold curve."""
    mv, own, tight = arr(mv), arr(own), arr(tight)
    return [
        (f"delay {i / 25:.2f} ms [nS]", abs(a - b), FACTOR * abs(b - c) + step)
        for i, (a, b, c) in enumerate(zip(mv, own, tight, strict=True))
    ]


def width(delays: Any, th: Any) -> float:
    """Returns the coincidence window read off a threshold curve."""
    return float(coincidence.threshold_curve_width(delays, arr(th), MARGIN))


def window_check(mm: Any, own: Any, tight: Any) -> list[Check]:
    """Returns the window's check: the grid of MATLAB's curve is its step."""
    delays = [i / 25 for i in range(len(arr(mm)))]
    wm = width(delays, mm)
    # each point of MATLAB's curve may be a step off; the worst case moves the
    # coincident threshold the other way from the rest of the curve
    sign = np.where(np.arange(len(delays)) == 0, -1.0, 1.0)
    shifts = [
        abs(width(delays, arr(mm) + s * sign) - wm)
        for s in (STEP_PAIR, -STEP_PAIR)
    ]
    wo, wt = width(delays, own), width(delays, tight)
    return [("window [ms]", abs(wm - wo), FACTOR * abs(wo - wt) + max(shifts))]


def rounds(d: pathlib.Path, side: str) -> dict[int, dict]:
    """Returns the speed rounds of a side, by their number (the file name's)."""
    out = {}
    for p in sorted(d.glob(f"{side}_speed_r*.json")):
        out[int(p.stem.rsplit("_r", 1)[1])] = json.loads(p.read_text())
    return out


# A section is (text, rows, missing): the rows are results with their cause,
# missing says what could not be assessed or measured.
Section = tuple[str, list, list]


def rest_checks(m: dict, p: dict, t: dict) -> list[Check]:
    """Returns the resting potential's and the drift's checks."""

    def two(tr: dict) -> list[float]:
        s, a = arr(tr["soma"]), arr(tr["axon"])
        return [s[-1], a[-1] - a[0]]

    names = ("soma at the end [mV]", "axon drift [mV]")
    return [
        (w, abs(x - y), FACTOR * abs(y - z))
        for w, x, y, z in zip(names, two(m), two(p), two(t), strict=True)
    ]


def voltage_section(d: pathlib.Path, cases: list) -> Section:
    """Returns the voltage, resting potential and Synaptic rows."""
    mres, pres = load(d, "matlab_results.json"), load(d, "python_results.json")
    if not (mres and pres):
        gone = [
            n
            for n, v in (
                ("matlab_results.json", mres),
                ("python_results.json", pres),
            )
            if not v
        ]
        return "Not assessed: " + ", ".join(gone) + " missing.\n", [], gone
    o, t = pres["own"], pres["tight"]
    missing, rows = [], []
    for k, c in enumerate(cases):
        label = f"{k + 1}: {c['stim']} {c['amp']}, node {c['node']}"
        rows += trace_rows(
            label, mres["traces"][k], o["traces"][k], t["traces"][k]
        )
    if pres.get("own_noise_used"):
        missing.append(
            "Synaptic (MATLAB's noise trace was not given to msoaxon)"
        )
    else:
        syn = {k: mres["synaptic"][k] for k in ("multi", "two")}
        rows += trace_rows(
            "Synaptic, saved noise", syn, o["synaptic"], t["synaptic"]
        )
    for v, mv in (("multi", "multi"), ("two", "two"), ("two_compat", "two")):
        ch = rest_checks(mres["rest"][mv], o["rest"][v], t["rest"][v])
        twin = rest_checks(
            mres["rest"]["two"],
            o["rest"]["two_compat"],
            t["rest"]["two_compat"],
        )
        end = lambda tr: f"{arr(tr['soma'])[-1]:.3f}"  # noqa: E731
        rows.append(
            row(
                f"rest, {v}",
                end(mres["rest"][mv]),
                end(o["rest"][v]),
                ch,
                cause(ch, twin if v == "two" else None),
            )
        )
    gk = f"TwoCpt.m's gKHT is {pres.get('gkht', float('nan')):.4g} nS, " + (
        "from MATLAB's Area.mat"
        if pres.get("gkht_from_matlab")
        else "from PYTHON.md (MATLAB's results were not given)"
    )
    text = (
        "One row per input and model; the quantity shown is the worst of the soma and axon peaks, their times and the largest difference over time "
        "(on both runs' own time points, interpolated linearly), each against its own allowance. Peaks as soma / axon [mV]; rest as the soma's end value [mV]. "
        f"{gk}.\n\n" + table(HEAD, rows)
    )
    return text, rows, missing


def threshold_section(d: pathlib.Path) -> Section:
    """Returns the threshold curve, window and rheobase rows."""
    mres, pres = load(d, "matlab_results.json"), load(d, "python_results.json")
    if not (mres and pres):
        return (
            "Not assessed: the results files are missing.\n",
            [],
            ["thresholds"],
        )
    o, t = pres["own"], pres["tight"]
    rows, missing = [], []
    sweeps = [
        r["sweep25"] for r in rounds(d, "matlab").values() if "sweep25" in r
    ]
    for model in ("multi", "two"):
        rh = [
            (
                "rheobase [pA]",
                abs(mres["rheobase"][model] - o["rheobase"][model]),
                FACTOR * abs(o["rheobase"][model] - t["rheobase"][model]),
            )
        ]
        rows.append(
            row(
                f"rheobase, {model}",
                f"{mres['rheobase'][model]:.0f}",
                f"{o['rheobase'][model]:.0f}",
                rh,
                cause(rh),
            )
        )
    if not sweeps:
        missing.append(
            "threshold curve and window (no MATLAB speed round has its 25-point sweep)"
        )
        text = "Not assessed: " + missing[0] + ".\n\n" + table(HEAD, rows)
        return text, rows, missing
    for model in ("multi", "two"):
        mv = arr(sweeps[0][model])
        delays = [i / 25 for i in range(len(mv))]
        same = curve_checks(mv, o["halving"][model], t["halving"][model], 0.0)
        own = curve_checks(
            mv, o["search"][model], t["search"][model], STEP_PAIR
        )
        twin = curve_checks(
            mv, o["search"]["two_compat"], t["search"]["two_compat"], STEP_PAIR
        )
        win = window_check(mv, o["search"][model], t["search"][model])
        wtw = window_check(
            mv, o["search"]["two_compat"], t["search"]["two_compat"]
        )
        # the gKHT is tested on the search it was made with: own search to own
        # search, never the same-search row against the own-search twin
        for name, ch, first in (
            ("same search", same, cause(same)),
            ("own search", own, cause(own, twin if model == "two" else None)),
        ):
            why = first
            if why == UNEXPLAINED and model == "two" and (mv == 0).any():
                why = LOCATION1
            rows.append(
                row(
                    f"threshold curve, {model}, {name}",
                    f"{np.nanmin(mv):.0f}–{np.nanmax(mv):.0f}",
                    "",
                    ch,
                    why,
                )
            )
        rows.append(
            row(
                f"coincidence window at {MARGIN:.0%}, {model}",
                f"{width(delays, mv):.3f}",
                f"{width(delays, o['search'][model]):.3f}",
                win,
                cause(win, wtw if model == "two" else None),
            )
        )
        spread = max(
            float(np.nanmax(np.abs(arr(s[model]) - mv))) for s in sweeps
        )
        rows.append(
            row(
                f"MATLAB's sweep repeats between rounds, {model}",
                "",
                "",
                [("largest difference [nS]", spread, 0.0)],
                cause([("", spread, 0.0)]),
            )
        )
    text = (
        f"Threshold of an EPSG pair against the delay between the two, 0 to {(len(mv) - 1) / 25:.2f} ms (BinarySearch.m's grid). "
        "'Same search' is `halving_threshold`, the port of BinarySearch.m's bisection on the same grid, with no step added and no gKHT twin (the twin has no such search); "
        f"'own search' is the package's, to a relative 1e-4, so MATLAB's step ({STEP_PAIR} nS) is added, and the gKHT is tested there. "
        "The window is read off both curves the same way; MATLAB's grid moves it by the step. The rheobase is `halving_threshold` as well.\n\n"
        + table(HEAD, rows)
    )
    return text, rows, missing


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


def accuracy_section(d: pathlib.Path, cases: list) -> tuple[str, list, list]:
    """Returns the accuracy section, the rows where MATLAB is better, what is missing."""
    m, p = load(d, "matlab_accuracy.json"), load(d, "python_accuracy.json")
    if not (m and p):
        return (
            "Not measured: the accuracy part of one side is missing.\n",
            [],
            ["accuracy"],
        )
    if m["tight_tol"] != p["tight_tol"]:
        raise ValueError(
            f"tight tolerances differ: {m['tight_tol']} and {p['tight_tol']}"
        )
    pc = {c["case"]: c for c in p["cases"]}
    rows, better = [], []
    for cm in m["cases"]:
        cp = pc.get(cm["case"])
        if cp is None:
            raise ValueError(
                f"input {cm['case']} is only in MATLAB's accuracy part"
            )
        c = cases[cm["case"] - 1]
        for model in ("multi", "two"):
            run = cm[model]
            if run["default"].get("file") and run["default"]["file"] == run[
                "tight"
            ].get("file"):
                raise ValueError(
                    "MATLAB's tight run called the same file as its default run"
                )
            if err(cm[model]) <= err(cp[model]):
                better.append(
                    f"accuracy, input {cm['case']} {model}: MATLAB's error {err(cm[model]):.2g} mV against msoaxon's {err(cp[model]):.2g}"
                )
            for side, r in (("MATLAB", cm[model]), ("msoaxon", cp[model])):
                rows.append(
                    [
                        f"{cm['case']}: {c['stim']}",
                        model,
                        side,
                        f"{err(r):.3g}",
                        med_range(r["default"]["seconds"], 1e3, " ms"),
                        med_range(r["tight"]["seconds"], 1e3, " ms"),
                    ]
                )
    return (
        (
            f"Error against the same code at a tolerance of {m['tight_tol']:g} "
            f"(MATLAB: {m['tight_copy']}), at each run's own steps.\n\n"
            + table(
                ["input", "model", "side", "error [mV]", "time", "time, tight"],
                rows,
            )
        ),
        better,
        [],
    )


def speed_section(d: pathlib.Path) -> tuple[str, list, list]:
    """Returns the speed section, the rows where MATLAB keeps up, what is missing."""
    mr, pr = rounds(d, "matlab"), rounds(d, "python")
    both = sorted(set(mr) & set(pr))
    if not both:
        return (
            "Not measured: no round has both sides' speed files.\n",
            [],
            ["speed"],
        )
    ms, ps = [mr[r] for r in both], [pr[r] for r in both]
    lone = sorted(set(mr) ^ set(pr))
    text = (
        f"Rounds used, with both sides: {', '.join(map(str, both))}."
        + (
            f" Rounds with one side only, not used: {', '.join(map(str, lone))}."
            if lone
            else ""
        )
        + "\n\n"
    )
    rows, better = [], []
    for model, label in (
        ("multi", "45 compartments"),
        ("two", "2 compartments"),
    ):
        per_input = np.array(  # rounds x inputs: MATLAB's median over msoaxon's
            [
                [
                    np.median(arr(a[model])) / np.median(arr(b[model]))
                    for a, b in zip(rm["runs"], rp["runs"], strict=True)
                ]
                for rm, rp in zip(ms, ps, strict=True)
            ]
        )
        rows.append(
            [
                f"one run, {label}",
                med_range(
                    [x for r in ms for k in r["runs"] for x in arr(k[model])],
                    1e3,
                    " ms",
                ),
                med_range(
                    [x for r in ps for k in r["runs"] for x in arr(k[model])],
                    1e3,
                    " ms",
                ),
                med_range(np.median(per_input, axis=1), 1, "×"),
            ]
        )
        for i, ratio in enumerate(np.median(per_input, axis=0), 1):  # per input
            if ratio <= 1.2:
                better.append(
                    f"one run, {label}, input {i}: MATLAB takes {ratio:.2f}× msoaxon's time (median over rounds)"
                )
    for key, label in (
        ("sweep5", "sweep, 5 thresholds"),
        ("sweep25", "sweep, 25 thresholds"),
    ):
        mt = [r[key]["seconds"] for r in ms]
        for suffix, what in (("_1", "one core"), ("_all", "all cores")):
            pt = [r[f"halving{key[5:]}{suffix}"] for r in ps]
            ratios = [a / b for a, b in zip(mt, pt, strict=True)]
            rows.append(
                [
                    f"{label}: BinarySearch.m's search, {what}",
                    med_range(mt, 1, " s"),
                    med_range(pt, 1, " s"),
                    med_range(ratios, 1, "×"),
                ]
            )
            if np.median(ratios) <= 1.2:
                better.append(
                    f"{label}, {what}: MATLAB takes {np.median(ratios):.2f}× msoaxon's time (median over rounds)"
                )
    rows.append(
        [
            "sweep, 25 thresholds: msoaxon's own search, one core",
            "not measured",
            med_range([r["search25_1"] for r in ps], 1, " s"),
            "–",
        ]
    )
    text += table(
        ["", "MATLAB", "msoaxon, native", "ratio, median over rounds (range)"],
        rows,
    )
    return text + "\n" + speed_extra(d, ms, ps), better, []


def speed_extra(d: pathlib.Path, ms: list, ps: list) -> str:
    """Returns the runs, cores, start-up and memory notes."""
    res = load(d, "matlab_results.json")
    runs = (res or {}).get("runs")
    lines = [
        "- **Model runs per threshold** (BinarySearch.m, from MATLAB's profiler): "
        + (
            f"{runs['multi'] / runs['points']:.1f} (45 compartments) and {runs['two'] / runs['points']:.1f} (2 compartments). "
            if runs
            else "not measured (MATLAB's results file is missing). "
        )
        + "msoaxon's count: not measured; native mode runs the search inside Rust. The searches are compared by time above.",
        "- **One core against all cores:** MATLAB's files are serial and unchanged; its all-cores time is not measured. A pool's start-up is inside msoaxon's all-cores time.",
        f"- **Start-up:** MATLAB's first call (loading the files) {med_range([r.get('first_call_s', np.nan) for r in ms], 1, ' s')}; msoaxon, fresh process: import "
        f"{med_range([r.get('startup', {}).get('import_s', np.nan) for r in ps], 1, ' s')}, first run "
        f"{med_range([r.get('startup', {}).get('first_run_s', np.nan) for r in ps], 1, ' s')}. MATLAB's own start-up is not measured.",
        "- **Peak memory** of the speed part's process: MATLAB "
        f"{med_range([r.get('peak_rss_mb') or np.nan for r in ms], 1, ' MB')}; msoaxon "
        f"{med_range([r.get('peak_rss_mb') or np.nan for r in ps], 1, ' MB')} (its main process, not its pool's workers).",
    ]
    return "\n".join(lines) + "\n"


def header(d: pathlib.Path) -> str:
    """Returns the title and the line naming the date, the versions and the machines."""
    mr, pr = rounds(d, "matlab"), rounds(d, "python")
    m = next(iter(mr.values()), {})
    p = next(iter(pr.values()), {})
    nr = "not recorded"
    return (
        "# msoaxon against the original MATLAB code\n\n"
        f"Date {p.get('date') or m.get('date') or nr}. MATLAB {m.get('matlab') or nr} ({m.get('cpu') or nr}); "
        f"msoaxon {p.get('msoaxon') or nr}, Python {p.get('python') or nr}, numpy {p.get('numpy') or nr} ({p.get('cpu') or nr}); "
        f"{p.get('cores') or nr} cores. Repeat it with the `compare-matlab` workflow (Actions, Run workflow), or `gh workflow run compare-matlab.yml`.\n\n"
    )


def build_page(d: pathlib.Path, cases: list) -> tuple[str, bool]:
    """Returns the page and whether it is complete: no part missing, no failure."""
    out: list[str] = []
    problems: list[str] = []
    missing: dict[str, list] = {}
    rows: list = []
    better: list = []

    def section(title: str, fn: Any) -> None:
        try:
            text, extra, gone = fn()
        except Exception as e:  # noqa: BLE001 - reported on the page, and the run fails
            problems.append(f"{title}: {type(e).__name__}: {e}")
            text, extra, gone = (
                f"Failed to build: {type(e).__name__}: {e}\n",
                [],
                [title],
            )
        out.append(f"## {title}\n\n{text}")
        missing[title] = gone
        if title.startswith("Results"):
            rows.extend(extra)
        else:
            better.extend(extra)

    section(
        "Results: voltage, rest, Synaptic", lambda: voltage_section(d, cases)
    )
    section(
        "Results: thresholds, window, rheobase", lambda: threshold_section(d)
    )
    section("Accuracy for the time spent", lambda: accuracy_section(d, cases))
    section("Speed and cost", lambda: speed_section(d))
    bad = [r for r in rows if r[-1] in (UNEXPLAINED, NOT_SHOWN)]
    gaps = [f"{t}: {', '.join(g)}" for t, g in missing.items() if g]
    head = header(d) + "## Unexplained differences\n\n"
    if bad:
        head += (
            "Every result that is UNEXPLAINED, or whose cause is not shown (no evidence), with its difference and allowance; see the method under Results.\n\n"
            + table(HEAD, bad)
            + "\n"
        )
    if problems:
        head += (
            "Failed to build:\n\n"
            + "\n".join(f"- {x}" for x in problems)
            + "\n\n"
        )
    if gaps:
        head += (
            "Not assessed or not measured:\n\n"
            + "\n".join(f"- {x}" for x in gaps)
            + "\n\n"
        )
    results_whole = (
        rows
        and not problems
        and not any(missing[t] for t in missing if t.startswith("Results"))
    )
    if not bad and results_whole:
        head += "**None** of the results compared above is unexplained.\n\n"
    complete = not problems and not gaps
    speed_ok = (
        not missing["Speed and cost"]
        and not missing["Accuracy for the time spent"]
    )
    tail = "## Where MATLAB does as well or better\n\n"
    if not speed_ok:
        tail += (
            "Not assessed: "
            + ", ".join(
                t
                for t in ("Speed and cost", "Accuracy for the time spent")
                if missing[t]
            )
            + " not measured.\n"
        )
    elif better:
        tail += (
            "Where its time is within 1.2× of msoaxon's, or its error is the smaller:\n\n"
            + "\n".join(f"- {b}" for b in better)
            + "\n"
        )
    else:
        tail += "In these measurements MATLAB's time was never within 1.2× of msoaxon's on any input, and its error was never the smaller.\n"
    return head + "\n".join(out) + "\n" + tail, complete


def build(d: pathlib.Path, cases: list) -> str:
    """Returns the page."""
    return build_page(d, cases)[0]


def main() -> None:
    """Writes the page, and exits with 1 if it is incomplete or a section failed."""
    d = pathlib.Path(sys.argv[1])
    cases = json.loads(
        (pathlib.Path(__file__).parent / "cases.json").read_text()
    )["runs"]
    page, complete = build_page(d, cases)
    pathlib.Path(sys.argv[2]).write_text(page)
    if not complete:
        sys.exit(
            "the page is incomplete: see 'Failed to build' and 'Not assessed'"
        )


if __name__ == "__main__":
    main()
