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
gKHT and tolerance must then be inside the allowance. Without the evidence
the cause is "not shown". Both are listed first. MATLAB's own solver error is
not in the allowance; the accuracy section shows it.
"""
# ruff: noqa: E501 (long lines are the page's sentences)

import json
import pathlib
import statistics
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
        return "n/a"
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
    if any(not (d <= a) and not np.isnan(a) for _, d, a in checks):
        return UNEXPLAINED
    if any(np.isnan(a) for _, _, a in checks):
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


def results_section(d: pathlib.Path, cases: list) -> tuple[str, list]:
    """Returns the results section and its rows that are not solver."""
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
    o, t = pres["own"], pres["tight"]
    rows = []
    for k, c in enumerate(cases):
        label = f"{k + 1}: {c['stim']} {c['amp']}, node {c['node']}"
        rows += trace_rows(
            label, mres["traces"][k], o["traces"][k], t["traces"][k]
        )
    syn = {"multi": mres["synaptic"]["multi"], "two": mres["synaptic"]["two"]}
    rows += trace_rows("Synaptic", syn, o["synaptic"], t["synaptic"])
    # resting potential and drift, no input
    for model in ("multi", "two"):
        for v in ("multi",) if model == "multi" else ("two", "two_compat"):

            def rest(tr: dict) -> list[tuple[str, float]]:
                s, a = arr(tr["soma"]), arr(tr["axon"])
                return [
                    ("soma at the end [mV]", s[-1]),
                    ("axon drift [mV]", a[-1] - a[0]),
                ]

            ch = [
                (w, abs(x - y), FACTOR * abs(y - z))
                for (w, x), (_, y), (_, z) in zip(
                    rest(mres["rest"][model]),
                    rest(o["rest"][v]),
                    rest(t["rest"][v]),
                    strict=True,
                )
            ]
            twin = [
                (w, abs(x - y), FACTOR * abs(y - z))
                for (w, x), (_, y), (_, z) in zip(
                    rest(mres["rest"]["two"]),
                    rest(o["rest"]["two_compat"]),
                    rest(t["rest"]["two_compat"]),
                    strict=True,
                )
            ]
            why = cause(ch, twin if v == "two" else None)
            rows.append(
                row(
                    f"rest, {v}",
                    f"{rest(mres['rest'][model])[0][1]:.3f}",
                    f"{rest(o['rest'][v])[0][1]:.3f}",
                    ch,
                    why,
                )
            )
    text = (
        "One row per input and model; the quantity shown is the worst of the soma and axon peaks, their times and the largest difference over time "
        "(on both runs' own time points, interpolated linearly), each against its own allowance. Peaks as soma / axon [mV]; rest as the soma's end value [mV].\n\n"
        + table(HEAD, rows)
    )
    sp = load(d, "matlab_speed_r1.json")
    th, trows = thresholds(mres, pres, sp)
    return text + "\n" + th, rows + trows


def thresholds(mres: dict, pres: dict, sp: dict | None) -> tuple[str, list]:
    """Returns the threshold curve, window and rheobase rows."""
    if not sp:
        return "MATLAB's 25-point sweep is missing.\n", []
    o, t = pres["own"], pres["tight"]
    sweep = {
        "multi": arr(sp["sweep25"]["multi"]),
        "two": arr(sp["sweep25"]["two"]),
    }
    rows = []
    for model in ("multi", "two"):
        mv = sweep[model]
        same = curve_checks(mv, o["halving"][model], t["halving"][model], 0.0)
        own = curve_checks(
            mv, o["search"][model], t["search"][model], STEP_PAIR
        )
        twin = curve_checks(
            mv, o["search"]["two_compat"], t["search"]["two_compat"], STEP_PAIR
        )
        for name, ch, verdict_ in (
            (
                "same search",
                same,
                cause(same, twin if model == "two" else None),
            ),
            ("own search", own, cause(own, twin if model == "two" else None)),
        ):
            why = verdict_
            if why == UNEXPLAINED and model == "two" and (mv == 0).any():
                why = LOCATION1
            rows.append(
                row(
                    f"threshold curve, {model}, {name}",
                    f"{mv.min():.0f}–{mv.max():.0f}",
                    "",
                    ch,
                    why,
                )
            )
        wch = window_check(mv, o["search"][model], t["search"][model])
        wtw = window_check(
            mv, o["search"]["two_compat"], t["search"]["two_compat"]
        )
        rows.append(
            row(
                f"coincidence window at {MARGIN:.0%}, {model}",
                f"{width([i / 25 for i in range(len(mv))], mv):.3f}",
                f"{width([i / 25 for i in range(len(mv))], o['search'][model]):.3f}",
                wch,
                cause(wch, wtw if model == "two" else None),
            )
        )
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
    return (
        "Threshold of an EPSG pair against the delay between the two, 0 to 0.96 ms (BinarySearch.m's grid). 'Same search' is `halving_threshold`, the port of BinarySearch.m's bisection on the same grid (no step is added); 'own search' is the package's, to a relative 1e-4, so MATLAB's step "
        f"({STEP_PAIR} nS) is added; the rheobase is the same search. The window is read off both curves the same way; MATLAB's grid moves it by the step.\n\n"
        + table(HEAD, rows)
    ), rows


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

    bad = [
        r
        for r in section("Results", lambda: results_section(d, cases))
        if r[-1] in (UNEXPLAINED, NOT_SHOWN)
    ]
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
    head += "## Unexplained differences\n\nEvery result that is UNEXPLAINED, or whose cause is not shown (no evidence), with its difference and allowance; see the method under Results.\n\n"
    head += (
        "**None.**\n\n"
        if not bad and not errors
        else (table(HEAD, bad) if bad else "")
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
