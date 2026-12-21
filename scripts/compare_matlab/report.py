"""Writes the comparison page (issue #329) from both sides' JSON files.

    uv run scripts/compare_matlab/report.py RESULTS_DIR OUT.md

The files are checked first, all of them, by one list of what a complete run
holds (`schemas`): which files, which rounds, how many inputs, delays and
repeats, which fields, and that every number is finite. `validate` never
raises; it returns the good data and the gaps. Every section uses only that
data. With any gap (or a section that fails to build) the page still appears,
opens with INCOMPLETE and the gaps, prints no sentence of "none" or "never",
and the script exits with 1.

A difference is called "solver" only with evidence. msoaxon's results come
twice, at the cells' own tolerances and at a much tighter one; the change of
the same quantity between the two is msoaxon's solver error, and the solver may
explain FACTOR times that, plus the step of a search where the two searches do
not share a grid. A larger difference is UNEXPLAINED. A known change explains a
difference only at the input and delay where its own prediction holds: the
gKHT where the cell with TwoCpt.m's gKHT and tolerance, on the same kind of
search, is inside the allowance; the `location1` bug of BinarySearch.m where
MATLAB's 2-CPT threshold is 0 because its 45-CPT search ended at the maximum.
A difference with no such evidence stays UNEXPLAINED. MATLAB's own solver error is
not in the allowance; the accuracy section shows it.
"""
# ruff: noqa: E501 (long lines are the page's sentences)

import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

from msoaxon import coincidence

FACTOR = 3.0  # how many times msoaxon's own solver error the solver may explain
STEP_PAIR = 1.5  # BinarySearch.m's zoom of 1 nS and its rounding to 0.5
MARGIN = 0.1  # the coincidence window's margin
SOLVER, UNEXPLAINED = "solver", "UNEXPLAINED"
GKHT = "bug fixed on purpose: `gKHT` of TwoCpt.m"
LOCATION1 = "bug fixed on purpose: `location1` in BinarySearch.m's second loop"
HEAD = [
    "quantity",
    "MATLAB",
    "msoaxon",
    "worst of",
    "difference",
    "allowance",
    "cause",
]


# ---- what a complete run holds, and the check of what was found -----------


def schemas(cj: dict) -> dict[str, Any]:
    """Returns the files of a complete run and the schema of each.

    "n": a finite number; "s": a non-empty string; "b": a bool; "t": a trace
    (t, soma, axon: equal lists of finite numbers); ("tt", n): a trace with n
    `seconds`; ("L", n, s): a list of n items of s; a dict: an object holding
    these keys. The key "__accuracy__" lists the inputs the accuracy part holds.
    """
    n, reps = len(cj["runs"]), cj["reps"]
    big = cj["sweep_big"]
    acc = [k for k, c in enumerate(cj["runs"], 1) if c["accuracy"]]
    pair = dict.fromkeys(("multi", "two"), "t")
    trio = {**pair, "two_compat": "t"}
    curve = dict.fromkeys(pair, ("L", big, "n"))
    best = {"multi": "n", "two": "n"}
    case = dict.fromkeys(("default", "tight"), ("tt", reps))
    acc_cases = ("L", len(acc), {"case": "n", "multi": case, "two": case})
    runs = ("L", n, dict.fromkeys(pair, ("L", reps, "n")))
    body = {
        "traces": ("L", n, trio),
        "rest": trio,
        "halving": curve,
        "search": {**curve, "two_compat": ("L", big, "n")},
        "rheobase": best,
        "synaptic": trio,
    }
    out: dict[str, Any] = {
        "matlab_results.json": {
            "traces": ("L", n, pair),
            "rest": pair,
            "rheobase": best,
            "runs": {"points": "n", "multi": "n", "two": "n"},
            "checked_runs": "n",
            "gkht_two": "n",
            "synaptic": pair,
        },
        "python_results.json": {
            "own": body,
            "tight": body,
            "gkht": "n",
            "gkht_from_matlab": "b",
            "own_noise_used": "b",
        },
        "matlab_accuracy.json": {
            "tight_tol": "n",
            "tight_copy": "s",
            "cases": acc_cases,
        },
        "python_accuracy.json": {"tight_tol": "n", "cases": acc_cases},
    }
    for r in range(1, cj["rounds"] + 1):
        out[f"matlab_speed_r{r}.json"] = {
            "matlab": "s",
            "cpu": "s",
            "date": "s",
            "first_call_s": "n",
            "peak_rss_mb": "n",
            "runs": runs,
            "sweep5": {"seconds": "n"},
            "sweep25": {"seconds": "n", **curve},
        }
        out[f"python_speed_r{r}.json"] = {
            "msoaxon": "s",
            "python": "s",
            "numpy": "s",
            "cpu": "s",
            "date": "s",
            "cores": "n",
            "peak_rss_mb": "n",
            "startup": {"import_s": "n", "first_run_s": "n"},
            "runs": runs,
            **dict.fromkeys(
                (
                    "halving5_1",
                    "halving5_all",
                    "halving25_1",
                    "halving25_all",
                    "search25_1",
                ),
                "n",
            ),
        }
    out["__accuracy__"] = acc
    return out


def as_list(x: Any) -> Any:
    """A single struct or number that MATLAB encodes alone is a one-item list."""
    single = isinstance(x, (dict, int, float)) and not isinstance(x, bool)
    return [x] if single else x


def finite(x: Any) -> bool:
    """Returns whether x is a finite number (not a bool)."""
    ok = isinstance(x, (int, float)) and not isinstance(x, bool)
    return ok and math.isfinite(x)


def trace_gap(x: Any, reps: int = 0) -> str | None:
    """Returns what is wrong with a trace, or None."""
    if not isinstance(x, dict):
        return "not an object"
    keys = ("t", "soma", "axon", *(("seconds",) if reps else ()))
    for k in keys:
        v = as_list(x.get(k))
        if not isinstance(v, list) or not v or not all(finite(i) for i in v):
            return f"{k} is not a non-empty list of finite numbers"
    if len({len(x[k]) for k in keys[:3]}) != 1:
        return "t, soma and axon differ in length"
    if reps and len(x["seconds"]) != reps:
        return f"{len(x['seconds'])} timings, not {reps}"
    return "fewer than two time points" if len(x["t"]) < 2 else None


def chk(x: Any, s: Any, path: str, gaps: list[str]) -> bool:
    """Checks x against a schema; appends every gap found; never raises."""
    if isinstance(s, tuple) and s[0] == "tt":
        bad = trace_gap(x, s[1])
        if bad:
            gaps.append(f"{path}: {bad}")
        return bad is None
    if isinstance(s, tuple):
        x = as_list(x)
        if not isinstance(x, list) or len(x) != s[1]:
            n = len(x) if isinstance(x, list) else "no"
            gaps.append(f"{path}: {n} items, not {s[1]}")
            return False
        ok = [chk(v, s[2], f"{path}[{i}]", gaps) for i, v in enumerate(x)]
        return all(ok)
    if isinstance(s, dict):
        if not isinstance(x, dict):
            gaps.append(f"{path}: not an object")
            return False
        ok = [chk(x.get(k), v, f"{path}.{k}", gaps) for k, v in s.items()]
        return all(ok)
    bad = {
        "n": None
        if finite(x)
        else f"not a finite number ({json.dumps(x)[:30]})",
        "s": None if isinstance(x, str) and x else "not a non-empty string",
        "b": None if isinstance(x, bool) else "not true or false",
        "t": trace_gap(x),
    }[s]
    if bad:
        gaps.append(f"{path}: {bad}")
    return bad is None


def validate(d: pathlib.Path, cj: dict) -> tuple[dict, list[str]]:
    """Returns (data, gaps): the good files by name (None where a file has a gap)."""
    sch = schemas(cj)
    acc = sch.pop("__accuracy__")
    data: dict[str, Any] = {}
    gaps: list[str] = []
    for name, s in sch.items():
        data[name] = None
        p = d / name
        try:
            x = json.loads(p.read_text())
        except FileNotFoundError:
            gaps.append(f"{name}: missing")
            continue
        except (ValueError, OSError):
            gaps.append(f"{name}: empty, truncated or not JSON")
            continue
        here: list[str] = []
        if chk(x, s, name, here):
            data[name] = x
        gaps += here[:5]
        if len(here) > 5:
            gaps.append(f"{name}: and {len(here) - 5} more")
    for side in ("matlab", "python"):
        x = data[f"{side}_accuracy.json"]
        if x and sorted(c["case"] for c in as_list(x["cases"])) != acc:
            gaps.append(f"{side}_accuracy.json: its inputs are not {acc}")
            data[f"{side}_accuracy.json"] = None
    ma, pa = data["matlab_accuracy.json"], data["python_accuracy.json"]
    if ma and pa and ma["tight_tol"] != pa["tight_tol"]:
        gaps.append("accuracy: the two sides' tight tolerances differ")
    if (
        data["python_results.json"]
        and data["python_results.json"]["own_noise_used"]
    ):
        gaps.append(
            "python_results.json: MATLAB's noise trace was not used for Synaptic"
        )
        data["python_results.json"] = None
    return data, gaps


# ---- numbers --------------------------------------------------------------


def arr(x: Any) -> np.ndarray:
    """Returns x as a float array."""
    return np.atleast_1d(np.array(x, dtype=float))


def med_range(v: Any, scale: float = 1.0, unit: str = "") -> str:
    """Returns "median (min–max)" of v, scaled, with a unit."""
    v = arr(v) * scale
    return f"{np.median(v):.4g} ({v.min():.3g}–{v.max():.3g}){unit}"


def table(head: list[str], rows: list[list[Any]]) -> str:
    """Returns a Markdown table."""
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


# A check is (what, difference, allowance).
Check = tuple[str, float, float]


def verdict(c: Check) -> str:
    """Returns solver or UNEXPLAINED for one check."""
    return SOLVER if c[1] <= c[2] else UNEXPLAINED


def cause(ship: list[Check], twin: list[Check] | None = None) -> str:
    """Returns the cause, point by point.

    A point that fails is the gKHT's only where the same point of the twin
    (the cell with TwoCpt.m's gKHT, aligned with it) is inside its allowance.
    """
    seen = set()
    for i, c in enumerate(ship):
        v = verdict(c)
        if v == UNEXPLAINED and twin is not None and verdict(twin[i]) == SOLVER:
            v = GKHT
        seen.add(v)
    return next((v for v in (UNEXPLAINED, GKHT) if v in seen), SOLVER)


def row(name: str, m: Any, p: Any, checks: list[Check], why: str) -> list[Any]:
    """Returns a table row: the worst check's difference and allowance."""

    def ratio(c: Check) -> float:
        _, d, a = c
        return np.inf if a == 0 and d > 0 else (d / a if a else 0.0)

    what, d, a = max(checks, key=ratio)
    return [name, m, p, what, f"{d:.3g}", f"{a:.3g}", why]


def peak(tr: dict) -> list[tuple[str, float]]:
    """Returns a trace's soma and axon peaks and their times."""
    t, s, a = arr(tr["t"]), arr(tr["soma"]), arr(tr["axon"])
    i, j = int(np.argmax(s)), int(np.argmax(a))
    return [
        ("soma peak [mV]", s[i]),
        ("axon peak [mV]", a[j]),
        ("soma peak time [ms]", t[i]),
        ("axon peak time [ms]", t[j]),
    ]


def max_diff(a: dict, b: dict) -> float:
    """Returns the largest voltage difference, soma or axon, of two runs."""
    return max(
        float(
            np.max(
                np.abs(
                    arr(x[k]) - np.interp(arr(x["t"]), arr(y["t"]), arr(y[k]))
                )
            )
        )
        for x, y in ((a, b), (b, a))
        for k in ("soma", "axon")
    )


def trace_checks(m: dict, own: dict, tight: dict) -> list[Check]:
    """Returns the peaks' and the largest difference's checks of one trace."""
    out = [
        (w, abs(vm - vo), FACTOR * abs(vo - vt))
        for (w, vm), (_, vo), (_, vt) in zip(
            peak(m), peak(own), peak(tight), strict=True
        )
    ]
    return [
        *out,
        (
            "largest difference [mV]",
            max_diff(m, own),
            FACTOR * max_diff(own, tight),
        ),
    ]


def peaks(tr: dict) -> str:
    """Returns the soma / axon peaks as text."""
    return " / ".join(f"{v:.2f}" for _, v in peak(tr)[:2])


def trace_rows(label: str, m: dict, own: dict, tight: dict) -> list[list]:
    """Returns the rows for one input: the model, and for 2-CPT its gKHT twin."""
    ch = {
        k: trace_checks(m["multi" if k == "multi" else "two"], own[k], tight[k])
        for k in own
    }
    mt = {"multi": m["multi"], "two": m["two"], "two_compat": m["two"]}
    return [
        row(
            f"{label}, {k}"
            if k != "two_compat"
            else f"{label}, two with TwoCpt.m's gKHT",
            peaks(mt[k]),
            peaks(own[k]),
            ch[k],
            cause(ch[k], ch["two_compat"] if k == "two" else None),
        )
        for k in ("multi", "two", "two_compat")
    ]


def curve_checks(
    mv: Any, own: Any, tight: Any, step: float, skip: set
) -> list[Check]:
    """Returns one check per delay of a threshold curve, except the skipped."""
    return [
        (f"delay {i / 25:.2f} ms [nS]", abs(a - b), FACTOR * abs(b - c) + step)
        for i, (a, b, c) in enumerate(
            zip(arr(mv), arr(own), arr(tight), strict=True)
        )
        if i not in skip
    ]


def width(th: Any) -> float:
    """Returns the coincidence window read off a threshold curve."""
    delays = [i / 25 for i in range(len(arr(th)))]
    return float(coincidence.threshold_curve_width(delays, arr(th), MARGIN))


def window_check(mm: Any, own: Any, tight: Any) -> list[Check]:
    """Returns the window's check: the grid of MATLAB's curve is its step."""
    wm = width(mm)
    # each point of MATLAB's curve may be a step off; the worst case moves the
    # coincident threshold the other way from the rest of the curve
    sign = np.where(np.arange(len(arr(mm))) == 0, -1.0, 1.0)
    shifts = [
        abs(width(arr(mm) + s * sign) - wm) for s in (STEP_PAIR, -STEP_PAIR)
    ]
    wo, wt = width(own), width(tight)
    return [("window [ms]", abs(wm - wo), FACTOR * abs(wo - wt) + max(shifts))]


# ---- sections: (text, rows, better) built from validated data only --------

Section = tuple[str, list, list]


def not_assessed(*names: str) -> Section:
    """Returns the section for data that has gaps."""
    return (
        "Not assessed: "
        + ", ".join(names)
        + " has gaps or is missing (see the top).\n",
        [],
        [],
    )


def voltage_section(D: dict, cj: dict) -> Section:
    """Returns the voltage, resting potential and Synaptic rows."""
    m, p = D["matlab_results.json"], D["python_results.json"]
    if not (m and p):
        return not_assessed("the results files")
    o, t = p["own"], p["tight"]
    rows = []
    for k, c in enumerate(cj["runs"]):
        label = f"{k + 1}: {c['stim']} {c['amp']}, node {c['node']}"
        rows += trace_rows(
            label,
            as_list(m["traces"])[k],
            as_list(o["traces"])[k],
            as_list(t["traces"])[k],
        )
    rows += trace_rows(
        "Synaptic, saved noise", m["synaptic"], o["synaptic"], t["synaptic"]
    )

    def rest(tr: dict) -> list[float]:
        return [arr(tr["soma"])[-1], arr(tr["axon"])[-1] - arr(tr["axon"])[0]]

    def rest_checks(mt: dict, v: str) -> list[Check]:
        names = ("soma at the end [mV]", "axon drift [mV]")
        return [
            (w, abs(x - y), FACTOR * abs(y - z))
            for w, x, y, z in zip(
                names,
                rest(mt),
                rest(o["rest"][v]),
                rest(t["rest"][v]),
                strict=True,
            )
        ]

    twin = rest_checks(m["rest"]["two"], "two_compat")
    for v in ("multi", "two", "two_compat"):
        mt = m["rest"]["multi" if v == "multi" else "two"]
        ch = rest_checks(mt, v)
        rows.append(
            row(
                f"rest, {v}",
                f"{arr(mt['soma'])[-1]:.3f}",
                f"{arr(o['rest'][v]['soma'])[-1]:.3f}",
                ch,
                cause(ch, twin if v == "two" else None),
            )
        )
    src = (
        "from MATLAB's Area.mat"
        if p["gkht_from_matlab"]
        else "from PYTHON.md (MATLAB's results were not given)"
    )
    text = (
        "One row per input and model; the quantity shown is the worst of the soma and axon peaks, their times and the largest difference over time "
        "(on both runs' own time points, interpolated linearly), each against its own allowance. Peaks as soma / axon [mV]; rest as the soma's end value [mV]. "
        f"TwoCpt.m's gKHT is {p['gkht']:.4g} nS, {src}.\n\n" + table(HEAD, rows)
    )
    return text, rows, []


def threshold_section(D: dict, cj: dict) -> Section:
    """Returns the threshold curve, window and rheobase rows."""
    m, p = D["matlab_results.json"], D["python_results.json"]
    if not (m and p):
        return not_assessed("the results files")
    o, t = p["own"], p["tight"]
    rows = []
    for k in ("multi", "two"):
        rh = [
            (
                "rheobase [pA]",
                abs(m["rheobase"][k] - o["rheobase"][k]),
                FACTOR * abs(o["rheobase"][k] - t["rheobase"][k]),
            )
        ]
        rows.append(
            row(
                f"rheobase, {k}",
                f"{m['rheobase'][k]:.0f}",
                f"{o['rheobase'][k]:.0f}",
                rh,
                cause(rh),
            )
        )
    rounds = [D[f"matlab_speed_r{r}.json"] for r in range(1, cj["rounds"] + 1)]
    sweeps = [r["sweep25"] for r in rounds if r]
    if not sweeps:
        return (
            "Not assessed: no MATLAB speed round with its sweep is complete.\n\n"
            + table(HEAD, rows),
            rows,
            [],
        )
    mm = {k: arr(sweeps[0][k]) for k in ("multi", "two")}
    # BinarySearch.m's `location1` bug: where its 45-CPT search ended at the
    # maximum, the 2-CPT loop did not run and its threshold is 0
    loc = {
        i
        for i in range(len(mm["two"]))
        if mm["two"][i] == 0 and mm["multi"][i] == cj["sweep_max"]
    }
    at = ", ".join(f"{i / 25:.2f}" for i in sorted(loc))
    twin = curve_checks(
        mm["two"],
        o["search"]["two_compat"],
        t["search"]["two_compat"],
        STEP_PAIR,
        loc,
    )
    for k in ("multi", "two"):
        sk, mv = (loc if k == "two" else set()), mm[k]
        same = curve_checks(mv, o["halving"][k], t["halving"][k], 0.0, sk)
        own = curve_checks(mv, o["search"][k], t["search"][k], STEP_PAIR, sk)
        for name, ch, tw in (
            ("same search", same, None),
            ("own search", own, twin if k == "two" else None),
        ):
            why = cause(ch, tw)
            if sk and why == SOLVER:
                why = f"{LOCATION1}, at delays {at} ms"
            rows.append(
                row(
                    f"threshold curve, {k}, {name}",
                    f"{mv.min():.0f}–{mv.max():.0f}",
                    "",
                    ch,
                    why,
                )
            )
        fixed = mv.copy()  # at the bug's delays use msoaxon's own values
        fixed[sorted(sk)] = arr(o["search"][k])[sorted(sk)]
        win = window_check(fixed, o["search"][k], t["search"][k])
        wtw = window_check(
            fixed, o["search"]["two_compat"], t["search"]["two_compat"]
        )
        why = cause(win, wtw if k == "two" else None)
        if sk and why == SOLVER:
            why = f"{LOCATION1}, at delays {at} ms"
        rows.append(
            row(
                f"coincidence window at {MARGIN:.0%}, {k}",
                f"{width(mv):.3f}",
                f"{width(o['search'][k]):.3f}",
                win,
                why,
            )
        )
        spread = [
            (
                "largest difference [nS]",
                max(float(np.max(np.abs(arr(s[k]) - mv))) for s in sweeps),
                0.0,
            )
        ]
        rows.append(
            row(
                f"MATLAB's sweep repeats between rounds, {k}",
                "",
                "",
                spread,
                cause(spread),
            )
        )
    text = (
        f"Threshold of an EPSG pair against the delay between the two, 0 to {(len(mm['multi']) - 1) / 25:.2f} ms (BinarySearch.m's grid), from MATLAB's sweep in {len(sweeps)} round(s). "
        "'Same search' is `halving_threshold`, the port of BinarySearch.m's bisection on the same grid, with no step added and no gKHT twin (the twin has no such search); "
        f"'own search' is the package's, to a relative 1e-4, so MATLAB's step ({STEP_PAIR} nS) is added, and the gKHT is tested there. "
        "The window is read off both curves the same way; MATLAB's grid moves it by the step. The rheobase is `halving_threshold` as well. "
        "Only delays where MATLAB's 2-CPT threshold is 0 and its 45-CPT threshold is the maximum are set aside as the `location1` bug, and they are named; "
        "the window there uses msoaxon's own values.\n\n" + table(HEAD, rows)
    )
    return text, rows, []


def err(run: dict) -> float:
    """Largest difference of a run from the tight one, at the run's own steps."""
    t = arr(run["default"]["t"])
    return max(
        float(
            np.max(
                np.abs(
                    arr(run["default"][k])
                    - np.interp(t, arr(run["tight"]["t"]), arr(run["tight"][k]))
                )
            )
        )
        for k in ("soma", "axon")
    )


def accuracy_section(D: dict, cj: dict) -> Section:
    """Returns the accuracy section and the rows where MATLAB is better."""
    m, p = D["matlab_accuracy.json"], D["python_accuracy.json"]
    if not (m and p):
        return not_assessed("the accuracy files")
    pc = {c["case"]: c for c in as_list(p["cases"])}
    rows, better = [], []
    for cm in as_list(m["cases"]):
        cp, c = pc[cm["case"]], cj["runs"][int(cm["case"]) - 1]
        for model in ("multi", "two"):
            f = [cm[model][k].get("file") for k in ("default", "tight")]
            if not all(f) or f[0] == f[1]:
                raise ValueError(
                    "MATLAB's tight run did not call a separate copy"
                )
            if err(cm[model]) <= err(cp[model]):
                better.append(
                    f"accuracy, input {cm['case']:.0f} {model}: MATLAB's error {err(cm[model]):.2g} mV against msoaxon's {err(cp[model]):.2g}"
                )
            for side, r in (("MATLAB", cm[model]), ("msoaxon", cp[model])):
                rows.append(
                    [
                        f"{cm['case']:.0f}: {c['stim']}",
                        model,
                        side,
                        f"{err(r):.3g}",
                        med_range(r["default"]["seconds"], 1e3, " ms"),
                        med_range(r["tight"]["seconds"], 1e3, " ms"),
                    ]
                )
    text = (
        f"Error against the same code at a tolerance of {m['tight_tol']:g} (MATLAB: {m['tight_copy']}), at each run's own steps.\n\n"
        + table(
            ["input", "model", "side", "error [mV]", "time", "time, tight"],
            rows,
        )
    )
    return text, [], better


def speed_section(D: dict, cj: dict) -> Section:
    """Returns the speed section and the rows where MATLAB keeps up."""
    both = [
        r
        for r in range(1, cj["rounds"] + 1)
        if D[f"matlab_speed_r{r}.json"] and D[f"python_speed_r{r}.json"]
    ]
    if not both:
        return not_assessed("every speed round"), [], []
    ms, ps = (
        [D[f"matlab_speed_r{r}.json"] for r in both],
        [D[f"python_speed_r{r}.json"] for r in both],
    )
    text = f"Rounds used, with both sides complete: {', '.join(map(str, both))}.\n\n"
    rows, better = [], []
    for model, label in (
        ("multi", "45 compartments"),
        ("two", "2 compartments"),
    ):
        per = np.array(
            [
                [
                    np.median(arr(a[model])) / np.median(arr(b[model]))
                    for a, b in zip(
                        as_list(rm["runs"]), as_list(rp["runs"]), strict=True
                    )
                ]
                for rm, rp in zip(ms, ps, strict=True)
            ]
        )
        rows.append(
            [
                f"one run, {label}",
                med_range(
                    [
                        x
                        for r in ms
                        for k in as_list(r["runs"])
                        for x in arr(k[model])
                    ],
                    1e3,
                    " ms",
                ),
                med_range(
                    [
                        x
                        for r in ps
                        for k in as_list(r["runs"])
                        for x in arr(k[model])
                    ],
                    1e3,
                    " ms",
                ),
                med_range(np.median(per, axis=1), 1, "×"),
            ]
        )
        better += [
            f"one run, {label}, input {i}: MATLAB takes {x:.2f}× msoaxon's time (median over rounds)"
            for i, x in enumerate(np.median(per, axis=0), 1)
            if x <= 1.2
        ]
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
            "-",
        ]
    )
    text += table(
        ["", "MATLAB", "msoaxon, native", "ratio, median over rounds (range)"],
        rows,
    )
    mr = D["matlab_results.json"]
    runs = (
        f"{mr['runs']['multi'] / mr['runs']['points']:.1f} (45 compartments) and {mr['runs']['two'] / mr['runs']['points']:.1f} (2 compartments)"
        if mr
        else "not assessed (MATLAB's results file has gaps)"
    )
    checked = (
        f" {mr['checked_runs']:.0f} runs at and beside the thresholds found (1 nS either side; 10 pA for the rheobase) were run directly and reached their end time."
        if mr
        else ""
    )
    text += (
        "\n"
        f"- **Model runs per threshold** (BinarySearch.m, from MATLAB's profiler): {runs}. msoaxon's count: not measured; native mode runs the search inside Rust. The searches are compared by time above.\n"
        f"- **End times:** BinarySearch.m's own inner runs cannot be checked for reaching their end time without changing the file.{checked} `MATLAB:ode15s:IntegrationTolNotMet` is an error.\n"
        "- **Warm-up:** both sides time only the model call, after one untimed call of each model and of a one-point sweep.\n"
        "- **One core against all cores:** MATLAB's files are serial and unchanged; its all-cores time is not measured. A pool's start-up is inside msoaxon's all-cores time.\n"
        f"- **Start-up:** MATLAB's first call (loading the files) {med_range([r['first_call_s'] for r in ms], 1, ' s')}; msoaxon, fresh process: import {med_range([r['startup']['import_s'] for r in ps], 1, ' s')}, first run {med_range([r['startup']['first_run_s'] for r in ps], 1, ' s')}. MATLAB's own start-up is not measured.\n"
        f"- **Peak memory** of the speed part's process: MATLAB {med_range([r['peak_rss_mb'] for r in ms], 1, ' MB')}; msoaxon {med_range([r['peak_rss_mb'] for r in ps], 1, ' MB')} (its main process, not its pool's workers).\n"
    )
    return text, [], better


def header(D: dict) -> str:
    """Returns the title and the line naming the date, the versions and the machines."""
    m = next(
        (v for k, v in D.items() if k.startswith("matlab_speed") and v), {}
    )
    p = next(
        (v for k, v in D.items() if k.startswith("python_speed") and v), {}
    )
    g = lambda x, k: x.get(k, "not recorded")  # noqa: E731
    return (
        "# msoaxon against the original MATLAB code\n\n"
        f"Date {g(p, 'date')}. MATLAB {g(m, 'matlab')} ({g(m, 'cpu')}); msoaxon {g(p, 'msoaxon')}, Python {g(p, 'python')}, numpy {g(p, 'numpy')} ({g(p, 'cpu')}); "
        f"{g(p, 'cores')} cores. Repeat it with the `compare-matlab` workflow (Actions, Run workflow), or `gh workflow run compare-matlab.yml`.\n\n"
    )


def build_page(d: pathlib.Path, cj: dict) -> tuple[str, bool]:
    """Returns the page and whether it is complete: no gap, no failed section."""
    D, gaps = validate(d, cj)
    out, rows, better = [], [], []
    for title, fn in (
        ("Results: voltage, rest, Synaptic", voltage_section),
        ("Results: thresholds, window, rheobase", threshold_section),
        ("Accuracy for the time spent", accuracy_section),
        ("Speed and cost", speed_section),
    ):
        try:
            text, r, b = fn(D, cj)
        except Exception as e:  # noqa: BLE001 - reported on the page, and the run fails
            gaps.append(f"{title}: failed to build ({type(e).__name__}: {e})")
            text, r, b = f"Failed to build: {type(e).__name__}: {e}\n", [], []
        out.append(f"## {title}\n\n{text}")
        rows += r
        better += b
    complete = not gaps
    bad = [r for r in rows if r[-1] == UNEXPLAINED]
    head = header(D)
    if gaps:
        head += (
            "**INCOMPLETE.** This run does not hold everything a complete run holds, so nothing below is a finding about the whole. Gaps:\n\n"
            + "\n".join(f"- {g}" for g in gaps)
            + "\n\n"
        )
    head += "## Unexplained differences\n\n"
    if bad:
        head += (
            "Every result that is UNEXPLAINED, with its difference and allowance; see the method under Results.\n\n"
            + table(HEAD, bad)
            + "\n"
        )
    elif complete:
        head += "**None** of the results compared above is unexplained.\n\n"
    else:
        head += "Not assessed: the run is incomplete.\n\n"
    tail = "## Where MATLAB does as well or better\n\n"
    if better:
        tail += (
            "Where its time is within 1.2× of msoaxon's, or its error is the smaller:\n\n"
            + "\n".join(f"- {b}" for b in better)
            + "\n"
        )
    elif complete:
        tail += "In these measurements MATLAB's time was never within 1.2× of msoaxon's on any input, and its error was never the smaller.\n"
    else:
        tail += "Not assessed: the run is incomplete.\n"
    return head + "\n".join(out) + "\n" + tail, complete


def main() -> None:
    """Writes the page, and exits with 1 if it is incomplete."""
    cj = json.loads((pathlib.Path(__file__).parent / "cases.json").read_text())
    page, complete = build_page(pathlib.Path(sys.argv[1]), cj)
    pathlib.Path(sys.argv[2]).write_text(page)
    if not complete:
        sys.exit("the page is INCOMPLETE: see its gaps")


if __name__ == "__main__":
    main()
