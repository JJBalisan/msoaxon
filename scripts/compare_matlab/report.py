"""Writes the comparison page (issue #329) from both sides' JSON files.

    uv run scripts/compare_matlab/report.py RESULTS_DIR OUT.md

The page is plain: the values of MATLAB and msoaxon side by side with their
difference, the accuracy and the speeds. It gives no cause and no verdict;
causes are examined by hand from the raw files.

Every file is checked first against one list of what a complete run holds
(`schemas`): the files, the round each says it is, the inputs, delays and
repeats, every field the runners write, and that every number is finite.
`validate` never raises; it returns the good data and the gaps. With any gap
(or a section that fails to build) the page still appears, opens with
INCOMPLETE and the gaps, and the script exits with 1.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m
(the other MATLAB files: the same address with their name)
"""

import datetime
import json
import math
import pathlib
import sys
from typing import Any

import numpy as np

from msoaxon import coincidence

MARGIN = 0.1  # the coincidence window's margin
MIN_POINTS = 10  # a trace with fewer samples is cut short
BOTH = ("multi", "two")
TRIO = (*BOTH, "two_compat")
CAUSES = (
    "No cause is given here: causes of differences are examined by hand "
    "from the raw files (the artifact). The candidates are the three known "
    "changes. (1) `gKHT`: TwoCpt.m's value against the one two.py computes "
    "(docs/validation.md, Deliberate differences); the columns "
    "'with TwoCpt.m's gKHT' are msoaxon's 2-CPT with TwoCpt.m's value and "
    "tolerance. "
    "(2) `location1` "
    "in BinarySearch.m's second loop, which leaves a 2-CPT threshold at 0 "
    "where the 45-CPT search ended at the maximum: a 0 in MATLAB's 2-CPT "
    "column. (3) The tolerance: the columns 'msoaxon and its tight run' and "
    "'change at tight tolerance' are msoaxon's own change between its "
    "tolerance and the tight one. MATLAB's own "
    "solver error is in the accuracy section.\n\n"
)
RUNS_NOTE = (
    " {} runs were run directly, in both models, at each threshold found at "
    "the first {} delays and 1 nS either side, and at the rheobase and 10 pA "
    "either side; they reached their end time. The other {} delays of the "
    "sweep were not checked."
)
NOTES = (
    "- **Model runs per threshold** (BinarySearch.m, from MATLAB's "
    "profiler, over a sweep of the first delays): {per0} (45 compartments) "
    "and {per1} (2 compartments). msoaxon's count: not measured; the "
    "search runs inside Rust.\n"
    "- **End times:** BinarySearch.m's own inner runs cannot be checked for "
    "reaching their end time without changing the file.{checked} "
    "`MATLAB:ode15s:IntegrationTolNotMet` is an error.\n"
    "- **Warm-up:** both sides time only the model call. Before the timed "
    "runs each side makes one call of each model and a one-point sweep "
    "(msoaxon: one with each of its two searches), which are not in the "
    "tables; MATLAB's first call is timed apart (below).\n"
    "- **One core against all cores:** MATLAB's files are serial and "
    "unchanged. In the 'all cores' rows MATLAB's column is its serial time. "
    "A pool's start-up is inside msoaxon's all-cores time.\n"
    "- **Start-up:** MATLAB's first call (loading the files) {first}; "
    "msoaxon, fresh process: import {imp}, first run {run}. MATLAB's own "
    "start-up is not measured.\n"
    "- **Peak memory** of the speed part's process: MATLAB {mm}; msoaxon "
    "{pm} (its main process, not its pool's workers).\n\n"
)


# ---- what a complete run holds, and the check of what was found -----------


def trace_of(end: float, reps: int = 0, file: bool = False) -> tuple:
    """A trace from 0 to `end`; with `reps` timings; with the file called."""
    return ("tr", end, reps, file)


def schemas(cj: dict) -> dict[str, Any]:
    """Returns the files of a complete run and the schema of each.

    "n": a finite number; "s": a non-empty string; "a": any string; "b": a
    bool; ("L", n, s): n items of s (n = 0: any number, at least one); a dict:
    an object holding these keys; `trace_of`: a trace. The files' metadata is
    required too: what the runners write is what is listed.
    """
    n, reps, big = len(cj["runs"]), cj["reps"], cj["sweep_big"]
    small, end, rest = cj["sweep_small"], cj["t_end"], cj["rest_t_end"]
    acc = [k for k, c in enumerate(cj["runs"], 1) if c["accuracy"]]
    nums = {"cpu": "s", "date": "s", "part": "s"}
    for k in ("round", "cores", "part_seconds", "peak_rss_mb"):
        nums[k] = "n"
    mmeta = nums | {"matlab": "s", "computer": "s", "last_warning": "a"}
    pmeta = nums | dict.fromkeys(
        ("msoaxon", "python", "numpy", "platform"), "s"
    )

    def traces(keys: tuple, e: float) -> dict:
        return {k: trace_of(e) for k in keys}

    def curves(k: int) -> dict:
        return {"seconds": "n"} | dict.fromkeys(BOTH, ("L", k, "n"))

    def cases(file: bool) -> tuple:
        run = dict.fromkeys(("default", "tight"), trace_of(end, reps, file))
        return ("L", len(acc), {"case": "n", "multi": run, "two": run})

    runs = ("L", n, dict.fromkeys(BOTH, ("L", reps, "n")))
    best = dict.fromkeys(BOTH, "n")
    noise = {"noise_t": ("L", 0, "n"), "noise_g": ("L", 0, "n")}
    body = {
        "traces": ("L", n, traces(TRIO, end)),
        "rest": traces(TRIO, rest),
        "halving": dict.fromkeys(BOTH, ("L", big, "n")),
        "search": dict.fromkeys(TRIO, ("L", big, "n")),
        "rheobase": best,
        "synaptic": traces(TRIO, end),
    }
    mres = {
        "traces": ("L", n, traces(BOTH, end)),
        "rest": traces(BOTH, rest),
        "rheobase": best,
        "runs": dict.fromkeys(("points", "multi", "two"), "n"),
        "checked_runs": "n",
        "gkht_two": "n",
        "synaptic": noise | traces(BOTH, end),
    }
    pres = {"own": body, "tight": body, "gkht": "n"}
    pres |= {"gkht_from_matlab": "b", "own_noise_used": "b"}
    out = {
        "matlab_results.json": mmeta | mres,
        "python_results.json": pmeta | pres,
        "matlab_accuracy.json": mmeta
        | {"tight_tol": "n", "tight_copy": "s", "cases": cases(True)},
        "python_accuracy.json": pmeta
        | {"tight_tol": "n", "cases": cases(False)},
    }
    startup = dict.fromkeys(("import_s", "first_run_s"), "n")
    tags = [
        f"{t}_{w}"
        for t in (f"halving{small}", f"halving{big}", f"search{big}")
        for w in ("1", "all")
    ]
    for r in range(1, cj["rounds"] + 1):
        out[f"matlab_speed_r{r}.json"] = mmeta | {
            "first_call_s": "n",
            "runs": runs,
            "sweep5": curves(small),
            "sweep25": curves(big),
        }
        out[f"python_speed_r{r}.json"] = (
            pmeta
            | {"startup": startup, "runs": runs}
            | dict.fromkeys(tags, "n")
        )
    return out


def as_list(x: Any) -> Any:
    """A number or struct that MATLAB encodes alone is a one-item list."""
    single = isinstance(x, (dict, int, float)) and not isinstance(x, bool)
    return [x] if single else x


def finite(x: Any) -> bool:
    """Returns whether x is a finite number (not a bool)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(x)
    except OverflowError:  # an integer too large for a float
        return False


def numbers(x: Any, n: int) -> str | None:
    """Returns what is wrong with a list of n (0: any) finite numbers."""
    if not isinstance(x, list) or not x or (n and len(x) != n):
        return f"not a list of {n or 'some'} numbers"
    return None if all(finite(i) for i in x) else "not all finite numbers"


def trace_gap(x: dict, end: float, reps: int, file: bool) -> str | None:
    """Returns what is wrong with a trace (lists already converted)."""
    for k in ("t", "soma", "axon", *(("seconds",) if reps else ())):
        bad = numbers(x.get(k), reps if k == "seconds" else 0)
        if bad:
            return f"{k}: {bad}"
    t = x["t"]
    steps = [b - a for a, b in zip(t, t[1:], strict=False)]
    lens = {len(x[k]) for k in ("t", "soma", "axon")}
    named = isinstance(x.get("file"), str) and x["file"]
    checks = (
        (len(lens) != 1, "t, soma and axon differ in length"),
        (len(t) < MIN_POINTS, f"cut short: {len(t)} samples"),
        (
            abs(t[0]) > 1e-9 or abs(t[-1] - end) > 1e-6 * end,
            f"runs from {t[0]:g} to {t[-1]:g} ms, not 0 to {end:g}",
        ),
        (bool(steps) and min(steps) <= 0, "time does not increase"),
        (file and not named, "no file named"),
    )
    return next((msg for bad, msg in checks if bad), None)


def chk(x: Any, s: Any, path: str, gaps: list[str]) -> Any:
    """Returns x converted once (single items to lists), appending its gaps."""
    bad = None
    if isinstance(s, tuple) and s[0] == "tr":
        if isinstance(x, dict):
            x = {k: as_list(v) for k, v in x.items()}
            bad = trace_gap(x, *s[1:])
        else:
            bad = "not an object"
    elif isinstance(s, tuple):
        x = as_list(x)
        if not isinstance(x, list) or not x or (s[1] and len(x) != s[1]):
            n = len(x) if isinstance(x, list) else "no"
            bad = f"{n} items, not {s[1] or 'some'}"
        else:
            x = [chk(v, s[2], f"{path}[{i}]", gaps) for i, v in enumerate(x)]
    elif isinstance(s, dict):
        if isinstance(x, dict):
            x = {k: chk(x.get(k), v, f"{path}.{k}", gaps) for k, v in s.items()}
        else:
            bad = "not an object"
    else:
        bad = {
            "n": None if finite(x) else "not a finite number",
            "s": None if isinstance(x, str) and x else "not a non-empty string",
            "a": None if isinstance(x, str) else "not a string",
            "b": None if isinstance(x, bool) else "not true or false",
        }[s]
    if bad:
        gaps.append(f"{path}: {bad}")
    return x


# What a file says about the machine and the code that made it. Every file of
# a side must say the same (they are one run); the MATLAB side and the Python
# side must name one CPU (one GitHub machine). Cores are the side's own.
IDENTITY = {
    "matlab": ("matlab", "computer", "cpu", "cores"),
    "python": ("msoaxon", "python", "numpy", "platform", "cpu", "cores"),
}
DAYS = 1  # the files of one run may be dated this many days apart


def provenance(data: dict) -> list[tuple[list[str], str]]:
    """Returns where the files are not of one run, CPU and version."""
    out = []
    for side, keys in IDENTITY.items():
        files = {n: x for n, x in data.items() if n.startswith(side) and x}
        for key in keys:
            seen: dict[Any, list[str]] = {}
            for n, x in files.items():
                seen.setdefault(x[key], []).append(n)
            if len(seen) > 1:
                what = ", ".join(
                    f"{v!r} in {', '.join(n)}" for v, n in seen.items()
                )
                out.append((sorted(files), f"{key} differs: {what}"))
        dates = sorted({x["date"] for x in files.values()})
        if len(dates) > 1 and _days(dates[0], dates[-1]) > DAYS:
            out.append((sorted(files), f"dated {dates[0]} to {dates[-1]}"))
    both = {
        side: {x["cpu"] for n, x in data.items() if n.startswith(side) and x}
        for side in IDENTITY
    }
    dates = sorted({x["date"] for x in data.values() if x})
    if len(dates) > 1 and _days(dates[0], dates[-1]) > DAYS and not out:
        out.append(
            (
                ["matlab_results.json", "python_results.json"],
                f"the two sides are not of one run: dated {dates[0]} to "
                f"{dates[-1]}",
            )
        )
    if len(both["matlab"] | both["python"]) > 1 and all(both.values()):
        out.append(
            (
                ["matlab_results.json", "python_results.json"],
                f"MATLAB ran on {sorted(both['matlab'])}, msoaxon on "
                f"{sorted(both['python'])}: not one machine",
            )
        )
    return out


def _days(first: str, last: str) -> int:
    """Returns the days from one ISO date to another (a large number if bad)."""
    try:
        return (
            datetime.date.fromisoformat(last)
            - datetime.date.fromisoformat(first)
        ).days
    except ValueError:
        return 10**6


def undefined_widths(data: dict, cj: dict) -> list[tuple[list[str], str]]:
    """Returns the threshold curves whose coincidence window is undefined."""
    out = []
    curves: list[tuple[str, str, Any]] = []
    for n in speed_names(cj, ("matlab",)):
        if x := data.get(n):
            curves += [(n, k, x["sweep25"][k]) for k in BOTH]
    if p := data.get("python_results.json"):
        for part in ("own", "tight"):
            curves += [
                ("python_results.json", f"{part} {k}", p[part]["search"][k])
                for k in TRIO
            ]
    for name, k, th in curves:
        t = arr(th)
        if (t < 0).any() or not (t > 0).any() or not np.isfinite(width(th)):
            out.append(
                (
                    [name],
                    f"the window of {k} is undefined: the curve is {_why(th)}",
                )
            )
    return out


def _why(th: Any) -> str:
    """Returns what is wrong with a curve whose window is undefined."""
    t = arr(th)
    if not np.all(np.isfinite(t)):
        return "not finite"
    if (t < 0).any():
        return "below zero"
    return "all zero" if not (t > 0).any() else "never crossing its level"


def mismatch(data: dict, cj: dict) -> list[tuple[list[str], str]]:
    """Returns what the two sides' files do not agree on: (files, what)."""
    ma, pa = data["matlab_accuracy.json"], data["python_accuracy.json"]
    mr, pr = data["matlab_results.json"], data["python_results.json"]
    out = provenance(data) + undefined_widths(data, cj)
    wanted = [k for k, c in enumerate(cj["runs"], 1) if c["accuracy"]]
    for name, a in (
        ("matlab_accuracy.json", ma),
        ("python_accuracy.json", pa),
    ):
        if a and sorted(c["case"] for c in a["cases"]) != wanted:
            out.append(([name], f"the cases are not {wanted}"))
        if a and a["tight_tol"] != cj["tight_tol"]:
            out.append(
                ([name], f"tight_tol is not cases.json's {cj['tight_tol']:g}")
            )
    if mr and pr and pr["gkht_from_matlab"] and pr["gkht"] != mr["gkht_two"]:
        out.append(
            (
                ["matlab_results.json", "python_results.json"],
                f"the page's gKHT {pr['gkht']:.6g} is not the one saved from "
                f"Area.mat, {mr['gkht_two']:.6g}",
            )
        )
    if ma and pa:
        acc = ["matlab_accuracy.json", "python_accuracy.json"]
        if ma["tight_tol"] != pa["tight_tol"]:
            out.append((acc, "the two sides' tight tolerances differ"))
        ids = [sorted(c["case"] for c in a["cases"]) for a in (ma, pa)]
        if ids[0] != ids[1]:
            out.append((acc, "the two sides' accuracy inputs differ"))
        elif len(set(ids[0])) < len(ids[0]):
            out.append((acc, "an accuracy input appears twice"))
    if ma and any(
        c[k]["default"]["file"] == c[k]["tight"]["file"]
        for c in ma["cases"]
        for k in BOTH
    ):
        out.append(
            (
                ["matlab_accuracy.json"],
                "MATLAB's tight run called its default run's file",
            )
        )
    if pr and pr["own_noise_used"]:
        out.append(
            (
                ["python_results.json"],
                "MATLAB's noise trace was not used for Synaptic",
            )
        )
    if mr and (bad := noise_gap(mr["synaptic"], cj["t_end"])):
        out.append((["matlab_results.json"], f"the noise trace: {bad}"))
    return out


def noise_gap(syn: dict, end: float) -> str | None:
    """Returns what is wrong with MATLAB's saved noise conductance."""
    t, g = syn["noise_t"], syn["noise_g"]
    as_trace = {"t": t, "soma": g, "axon": g}
    if bad := trace_gap(as_trace, end, 0, False):
        return bad.replace("t, soma and axon differ", "t and g differ")
    return None if any(g) else "g is 0 throughout"


def validate(d: pathlib.Path, cj: dict) -> tuple[dict, list[str]]:
    """Returns (data, gaps): each file's checked content (None where a gap)."""
    data: dict[str, Any] = {}
    gaps: list[str] = []
    for name, s in schemas(cj).items():
        data[name] = None
        try:
            x = json.loads((d / name).read_text())
        except FileNotFoundError:
            gaps.append(f"{name}: missing")
            continue
        except (ValueError, OSError):
            gaps.append(f"{name}: empty, truncated or not JSON")
            continue
        here: list[str] = []
        x = chk(x, s, name, here)
        stem = name.removesuffix(".json").split("_")
        if not here:  # the file is the one its name says it is
            if x["part"] != stem[1]:
                here.append(f"{name}: part is {x['part']}")
            if stem[1] == "speed" and x["round"] != int(stem[2][1:]):
                here.append(f"{name}: says round {x['round']}")
        if not here:
            data[name] = x
        gaps += here[:5]
        gaps += [f"{name}: and {len(here) - 5} more"] * (len(here) > 5)
    for files, what in mismatch(data, cj):
        gaps.append(f"{' and '.join(files)}: {what}")
        for n in files:
            data[n] = None
    return data, gaps


# ---- numbers --------------------------------------------------------------


def arr(x: Any) -> np.ndarray:
    """Returns x as a float array."""
    return np.atleast_1d(np.array(x, dtype=float))


def fmt(*xs: float) -> list[str]:
    """Returns numbers for a table; a number that is not one is "undefined"."""
    return [f"{x:.4g}" if np.isfinite(x) else "undefined" for x in xs]


def med(v: Any, scale: float = 1.0, unit: str = "") -> str:
    """Returns "median (min–max)" of v, scaled, with a unit."""
    v = arr(v) * scale
    return f"{np.median(v):.4g} ({v.min():.4g}–{v.max():.4g}){unit}"


def table(head: list[str], rows: list[list[Any]]) -> str:
    """Returns a Markdown table."""
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n\n"


def max_peak(tr: dict) -> list[float]:
    """Returns a trace's soma and axon peaks [mV]."""
    return [float(np.max(arr(tr[k]))) for k in ("soma", "axon")]


def max_diff(a: dict, b: dict) -> float:
    """Returns the largest voltage difference, soma or axon, of two runs."""
    out = 0.0
    for x, y in ((a, b), (b, a)):
        for k in ("soma", "axon"):
            yy = np.interp(arr(x["t"]), arr(y["t"]), arr(y[k]))
            out = max(out, float(np.max(np.abs(arr(x[k]) - yy))))
    return out


def width(th: Any) -> float:
    """Returns the coincidence window read off a threshold curve."""
    delays = [i / 25 for i in range(len(arr(th)))]
    return float(coincidence.threshold_curve_width(delays, arr(th), MARGIN))


# ---- sections: text built from checked data only ---------------------------

VOLT = [
    "input", "model", "soma peak, MATLAB", "soma peak, msoaxon",
    "axon peak, MATLAB", "axon peak, msoaxon",
    "largest difference, MATLAB and msoaxon [mV]",
    "largest difference, msoaxon and its tight run [mV]",
    "largest difference, MATLAB and msoaxon with TwoCpt.m's gKHT [mV]",
]  # fmt: skip
THRESH = [
    "delay [ms]", "multi, MATLAB", "multi, msoaxon same search",
    "multi, same search, change at tight tolerance",
    "multi, msoaxon own search",
    "two, MATLAB", "two, msoaxon same search",
    "two, same search, change at tight tolerance", "two, msoaxon own search",
    "two, own search, with TwoCpt.m's gKHT",
]  # fmt: skip


def shown(D: dict, names: list[str]) -> str | None:
    """Returns the text of a section whose files have a gap, else None."""
    if all(D[n] for n in names):
        return None
    gaps = [g for g in D["gaps"] if any(n in g for n in names)]
    return (
        "Not shown: " + "; ".join(gaps) + ".\n\nRaw files: "
        + ", ".join(names) + " (the artifact).\n\n"
    )  # fmt: skip


def label_of(k: int, c: dict) -> str:
    """Returns the name of input k+1."""
    return f"{k + 1}: {c['stim']} {c['amp']}, node {c['node']}"


def speed_names(cj: dict, sides: tuple = ("matlab", "python")) -> list[str]:
    """Returns the speed files of every round."""
    return [
        f"{s}_speed_r{r}.json"
        for s in sides
        for r in range(1, cj["rounds"] + 1)
    ]


def voltage_section(D: dict, cj: dict) -> str:
    """Returns the voltage, rest and Synaptic table."""
    names = ["matlab_results.json", "python_results.json"]
    if text := shown(D, names):
        return text
    m, p = D[names[0]], D[names[1]]
    o, t = p["own"], p["tight"]
    items = [
        (label_of(k, c), m["traces"][k], o["traces"][k], t["traces"][k])
        for k, c in enumerate(cj["runs"])
    ]
    for name in ("synaptic", "rest"):
        items.append((name, m[name], o[name], t[name]))
    rows = []
    for label, mt, ow, tg in items:
        for k in BOTH:
            sm, ax = max_peak(mt[k]), max_peak(ow[k])
            twin = (
                fmt(max_diff(mt[k], ow["two_compat"])) if k == "two" else ["-"]
            )
            diffs = fmt(max_diff(mt[k], ow[k]), max_diff(ow[k], tg[k]))
            rows.append(
                [label, k, *fmt(sm[0], ax[0], sm[1], ax[1]), *diffs, *twin]
            )
    where = (
        "MATLAB's Area.mat" if p["gkht_from_matlab"] else "docs/validation.md"
    )
    return (
        "Peaks of the soma and axon voltage [mV]. A largest difference is "
        "over time, soma and axon, on both runs' own time points, "
        "interpolated linearly. 'msoaxon with TwoCpt.m's gKHT' is `two` "
        f"only. TwoCpt.m's gKHT is {p['gkht']:.4g} nS, from {where}. After "
        "the inputs: Synaptic on MATLAB's saved noise trace, and the rest "
        "run (no input).\n\n" + table(VOLT, rows)
    )


def threshold_section(D: dict, cj: dict) -> str:
    """Returns the rheobase, threshold curve and window tables."""
    names = ["matlab_results.json", "python_results.json"]
    names += speed_names(cj, ("matlab",))
    if text := shown(D, names):
        return text
    m, p = D[names[0]], D[names[1]]
    o, t = p["own"], p["tight"]
    rh = [[k, *fmt(*(x["rheobase"][k] for x in (m, o, t)))] for k in BOTH]
    text = (
        "Rheobase [pA] (`halving_threshold`, BinarySearch.m's search, one "
        "10 ms step):\n\n"
        + table(["model", "MATLAB", "msoaxon", "msoaxon, tight tolerance"], rh)
    )
    sweeps = [D[n]["sweep25"] for n in names[2:]]
    mm = {k: arr(sweeps[0][k]) for k in BOTH}
    rows = []
    for i in range(len(mm["multi"])):
        row = [f"{i / 25:.2f}"]
        for k in BOTH:
            step = abs(o["halving"][k][i] - t["halving"][k][i])
            row += fmt(mm[k][i], o["halving"][k][i], step, o["search"][k][i])
        rows.append([*row, *fmt(o["search"]["two_compat"][i])])
    win = [
        [lab, *fmt(width(mm[kk]), width(o["search"][k]), width(t["search"][k]))]
        for lab, k, kk in (
            ("multi", "multi", "multi"),
            ("two", "two", "two"),
            ("two, msoaxon with TwoCpt.m's gKHT", "two_compat", "two"),
        )
    ]
    stop = float(cj["sweep_max"])
    while stop > 1:  # the bisection halves its step from the ceiling
        stop /= 2
    spread = max(
        float(np.ptp([arr(s[k]) for s in sweeps], axis=0).max()) for k in BOTH
    )
    return (
        text
        + "Threshold [nS] of an EPSG pair against the delay between the two. "
        f"MATLAB's column is its sweep in round 1 of {len(sweeps)}; the "
        "largest spread between MATLAB's rounds (maximum minus minimum, over "
        f"all delays and both models) is {spread:.3g} nS. 'Same search' is "
        "`halving_threshold`, the port of BinarySearch.m's bisection: it "
        f"stops once its step is at most 1 nS ({stop:.2g} nS here) and then "
        "rounds the result to a whole nS, so the values are whole nS and "
        "are not on a 1 nS grid of tested points; 'own search' is the "
        "package's, to a relative 1e-4. 'Change at tight tolerance' is the "
        "difference between msoaxon's same-search value and its "
        "tight-tolerance one.\n\n"
        + table(THRESH, rows)
        + f"Coincidence window at {MARGIN:.0%} [ms], read off MATLAB's "
        "curve and msoaxon's own-search curves the same way (MATLAB's "
        "thresholds are whole nS; the delays are 0.04 ms apart). A window "
        "that cannot be read is 'undefined' and a gap at the top:\n\n"
        + table(
            [
                "model",
                "MATLAB",
                "msoaxon, own search",
                "msoaxon, own search, tight tolerance",
            ],
            win,
        )
    )


def err(run: dict) -> float:
    """Largest difference between a run and its tight run, over time."""
    keys = ("t", "soma", "axon")
    return max_diff(
        {k: run["default"][k] for k in keys}, {k: run["tight"][k] for k in keys}
    )


def accuracy_section(D: dict, cj: dict) -> str:
    """Returns the accuracy table."""
    names = ["matlab_accuracy.json", "python_accuracy.json"]
    if text := shown(D, names):
        return text
    m, p = D[names[0]], D[names[1]]
    pc = {c["case"]: c for c in p["cases"]}  # paired by id, never by position
    rows = []
    for cm in m["cases"]:
        cp = pc[cm["case"]]
        label = f"{cm['case']:.0f}: {cj['runs'][int(cm['case']) - 1]['stim']}"
        for model in BOTH:
            for side, r in (("MATLAB", cm[model]), ("msoaxon", cp[model])):
                secs = [
                    med(r[k]["seconds"], 1e3, " ms")
                    for k in ("default", "tight")
                ]
                rows.append([label, model, side, *fmt(err(r)), *secs])
    head = [
        "input",
        "model",
        "side",
        "error [mV]",
        "time of the run",
        "time of the tight run",
    ]
    return (
        "Error: the largest difference over time [mV] between the run and "
        "the same code at a tolerance of "
        f"{m['tight_tol']:g} (MATLAB: {m['tight_copy']}), on both runs' own "
        "time points. Times: median (range) of the repeats.\n\n"
        + table(head, rows)
    )


def speed_section(D: dict, cj: dict) -> str:
    """Returns the speed tables and notes."""
    names = [*speed_names(cj), "matlab_results.json"]
    if text := shown(D, names):
        return text
    ms = [D[n] for n in speed_names(cj, ("matlab",))]
    ps = [D[n] for n in speed_names(cj, ("python",))]
    text = (
        f"{len(ms)} rounds. Each round's time is the median of its repeats "
        "(a sweep is timed once per round); the table gives the median over "
        "the rounds and, in brackets, their range. The ratio is MATLAB's "
        "time over msoaxon's, of each round.\n\n"
    )
    rows = []
    for k, c in enumerate(cj["runs"]):
        for model in BOTH:
            a = [np.median(r["runs"][k][model]) for r in ms]
            b = [np.median(r["runs"][k][model]) for r in ps]
            ratio = [x / y for x, y in zip(a, b, strict=True)]
            rows.append(
                [
                    label_of(k, c),
                    model,
                    med(a, 1e3, " ms"),
                    med(b, 1e3, " ms"),
                    med(ratio, 1, "×"),
                ]
            )
    head = ["one run", "model", "MATLAB", "msoaxon", "ratio"]
    text += table(head, rows)
    rows = []
    for key, n in (("sweep5", cj["sweep_small"]), ("sweep25", cj["sweep_big"])):
        a = [r[key]["seconds"] for r in ms]
        for w, what in (("1", "one core"), ("all", "all cores")):
            b = [r[f"halving{n}_{w}"] for r in ps]
            ratio = [x / y for x, y in zip(a, b, strict=True)]
            name = f"sweep of {n} delays, both models, bisection, {what}"
            rows.append(
                [name, med(a, 1, " s"), med(b, 1, " s"), med(ratio, 1, "×")]
            )
    for w, what in (("1", "one core"), ("all", "all cores")):
        b = [r[f"search{cj['sweep_big']}_{w}"] for r in ps]
        name = (
            f"sweep of {cj['sweep_big']} delays, msoaxon's own search, {what}"
        )
        rows.append([name, "not measured", med(b, 1, " s"), "-"])
    text += table(["sweep", "MATLAB", "msoaxon", "ratio"], rows)
    mr = D["matlab_results.json"]
    per = [mr["runs"][k] / mr["runs"]["points"] for k in BOTH]
    small, big = cj["sweep_small"], cj["sweep_big"]
    notes = NOTES.format(
        per0=f"{per[0]:.1f}",
        per1=f"{per[1]:.1f}",
        checked=RUNS_NOTE.format(
            f"{mr['checked_runs']:.0f}", small, big - small
        ),
        first=med([r["first_call_s"] for r in ms], 1, " s"),
        imp=med([r["startup"]["import_s"] for r in ps], 1, " s"),
        run=med([r["startup"]["first_run_s"] for r in ps], 1, " s"),
        mm=med([r["peak_rss_mb"] for r in ms], 1, " MB"),
        pm=med([r["peak_rss_mb"] for r in ps], 1, " MB"),
    )
    return text + notes


def header(D: dict) -> str:
    """Returns the title and the date, versions and machines."""
    m = next(
        (v for k, v in D.items() if k.startswith("matlab_speed") and v), {}
    )
    p = next(
        (v for k, v in D.items() if k.startswith("python_speed") and v), {}
    )

    def g(x: dict, k: str) -> Any:
        return x.get(k, "not recorded")

    return (
        "# msoaxon against the original MATLAB code\n\n"
        f"MATLAB {g(m, 'matlab')} on {g(m, 'cpu')}. msoaxon {g(p, 'msoaxon')}, "
        f"Python {g(p, 'python')}, numpy {g(p, 'numpy')}, on {g(p, 'cpu')} "
        f"({g(p, 'cores')} cores). Date of the msoaxon files: {g(p, 'date')}."
        "\n\n"
    )


def build_page(d: pathlib.Path, cj: dict) -> tuple[str, bool]:
    """Returns the page and whether it is complete (no gap, no failure)."""
    D, gaps = validate(d, cj)
    D["gaps"] = gaps  # the sections quote the gaps of the files they use
    out = []
    for title, fn in (
        ("Voltage, rest, Synaptic", voltage_section),
        ("Thresholds, window, rheobase", threshold_section),
        ("Accuracy for the time spent", accuracy_section),
        ("Speed and cost", speed_section),
    ):
        try:
            text = fn(D, cj)
        except Exception as e:  # noqa: BLE001 - reported on the page, and the run fails
            gaps.append(f"{title}: failed to build ({type(e).__name__}: {e})")
            text = f"Failed to build: {type(e).__name__}: {e}\n\n"
        out.append(f"## {title}\n\n{text}")
    head = header(D)
    if gaps:
        head += "**INCOMPLETE.** This run does not hold everything a complete "
        head += "run holds. Gaps:\n\n" + "\n".join(f"- {g}" for g in gaps)
        head += "\n\n"
    return head + CAUSES + "".join(out), not gaps


def main() -> None:
    """Writes the page, and exits with 1 if it is incomplete."""
    cj = json.loads((pathlib.Path(__file__).parent / "cases.json").read_text())
    page, complete = build_page(pathlib.Path(sys.argv[1]), cj)
    pathlib.Path(sys.argv[2]).write_text(page)
    if not complete:
        sys.exit("the page is INCOMPLETE: see its gaps")


if __name__ == "__main__":
    main()
