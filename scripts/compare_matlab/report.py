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
"""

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
    "(PYTHON.md, Deliberate differences); 'with TwoCpt.m's gKHT' is "
    "msoaxon's 2-CPT with TwoCpt.m's value and tolerance. (2) `location1` "
    "in BinarySearch.m's second loop, which leaves a 2-CPT threshold at 0 "
    "where the 45-CPT search ended at the maximum: a 0 in MATLAB's 2-CPT "
    "column. (3) The tolerance: 'change at tight tolerance' is msoaxon's "
    "own change between its tolerance and the tight one. MATLAB's own "
    "solver error is in the accuracy section.\n\n"
)
RUNS_NOTE = (
    " {} runs were run directly at the thresholds found at the first {} "
    "delays and 1 nS either side, and at the rheobase and 10 pA either "
    "side; they reached their end time. The other {} delays of the sweep "
    "were not checked."
)
NOTES = (
    "- **End times:** BinarySearch.m's own inner runs cannot be checked for "
    "reaching their end time without changing the file.{checked} "
    "`MATLAB:ode15s:IntegrationTolNotMet` is an error.\n"
    "- **Warm-up:** both sides time only the model call, after one untimed "
    "call of each model and of a one-point sweep.\n"
    "- **One core against all cores:** MATLAB's files are serial and "
    "unchanged; its all-cores time is not measured. A pool's start-up is "
    "inside msoaxon's all-cores time.\n"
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
    ok = isinstance(x, (int, float)) and not isinstance(x, bool)
    return ok and math.isfinite(x)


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


def mismatch(data: dict) -> list[str]:
    """Returns what the files of the two sides do not agree on."""
    ma, pa = data["matlab_accuracy.json"], data["python_accuracy.json"]
    mr, pr = data["matlab_results.json"], data["python_results.json"]
    out = []
    if ma and pa:
        if ma["tight_tol"] != pa["tight_tol"]:
            out.append("the two sides' tight tolerances differ")
        if [c["case"] for c in ma["cases"]] != [c["case"] for c in pa["cases"]]:
            out.append("the two sides' accuracy inputs differ")
        same = [
            c[k]["default"]["file"] == c[k]["tight"]["file"]
            for c in ma["cases"]
            for k in BOTH
        ]
        if any(same):
            out.append("MATLAB's tight run called its default run's file")
    if pr and pr["own_noise_used"]:
        out.append("MATLAB's noise trace was not used for Synaptic")
    if mr and len(mr["synaptic"]["noise_t"]) != len(mr["synaptic"]["noise_g"]):
        out.append("the noise trace's t and g differ in length")
    return out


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
    gaps += [f"files disagree: {w}" for w in mismatch(data)]
    return data, gaps


# ---- numbers --------------------------------------------------------------


def arr(x: Any) -> np.ndarray:
    """Returns x as a float array."""
    return np.atleast_1d(np.array(x, dtype=float))


def fmt(*xs: float) -> list[str]:
    """Returns numbers for a table."""
    return [f"{x:.4g}" for x in xs]


def med(v: Any, scale: float = 1.0, unit: str = "") -> str:
    """Returns "median (min–max)" of v, scaled, with a unit."""
    v = arr(v) * scale
    return f"{np.median(v):.4g} ({v.min():.3g}–{v.max():.3g}){unit}"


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
    "input", "model", "soma peak, MATLAB", "msoaxon", "axon peak, MATLAB",
    "msoaxon", "largest difference [mV]", "change at tight tolerance [mV]",
    "with TwoCpt.m's gKHT [mV]",
]  # fmt: skip
THRESH = [
    "delay [ms]", "multi, MATLAB", "msoaxon, same search",
    "change at tight tolerance", "msoaxon, own search", "two, MATLAB",
    "msoaxon, same search", "change at tight tolerance",
    "msoaxon, own search", "own search, with TwoCpt.m's gKHT",
]  # fmt: skip


def not_assessed(what: str) -> str:
    """Returns the section for data that has gaps."""
    return f"Not assessed: {what} has gaps or is missing (see the top).\n\n"


def label_of(k: int, c: dict) -> str:
    """Returns the name of input k+1."""
    return f"{k + 1}: {c['stim']} {c['amp']}, node {c['node']}"


def voltage_section(D: dict, cj: dict) -> str:
    """Returns the voltage, resting potential and Synaptic tables."""
    m, p = D["matlab_results.json"], D["python_results.json"]
    if not (m and p):
        return not_assessed("the results files")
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
    where = "MATLAB's Area.mat" if p["gkht_from_matlab"] else "PYTHON.md"
    return (
        "Peaks of the soma and axon voltage [mV]; the largest difference is "
        "over time, soma and axon, on both runs' own time points, "
        f"interpolated linearly. TwoCpt.m's gKHT is {p['gkht']:.4g} nS, "
        f"from {where}. The last rows are Synaptic on MATLAB's noise trace "
        "and the rest run (no input).\n\n" + table(VOLT, rows)
    )


def threshold_section(D: dict, cj: dict) -> str:
    """Returns the rheobase, threshold curve and window tables."""
    m, p = D["matlab_results.json"], D["python_results.json"]
    if not (m and p):
        return not_assessed("the results files")
    o, t = p["own"], p["tight"]
    rh = [[k, *fmt(*(x["rheobase"][k] for x in (m, o, t)))] for k in BOTH]
    text = (
        "Rheobase [pA] (`halving_threshold`, BinarySearch.m's search, one "
        "10 ms step):\n\n"
        + table(["model", "MATLAB", "msoaxon", "msoaxon, tight tolerance"], rh)
    )
    names = [f"matlab_speed_r{r}.json" for r in range(1, cj["rounds"] + 1)]
    sweeps = [D[n]["sweep25"] for n in names if D[n]]
    if not sweeps:
        return text + not_assessed("every MATLAB speed round (its sweep)")
    mm = {k: arr(sweeps[0][k]) for k in BOTH}
    rows = []
    for i in range(len(mm["multi"])):
        row = [f"{i / 25:.2f}"]
        for k in BOTH:
            step = abs(o["halving"][k][i] - t["halving"][k][i])
            row += fmt(mm[k][i], o["halving"][k][i], step, o["search"][k][i])
        rows.append([*row, *fmt(o["search"]["two_compat"][i])])
    win = [
        [k, *fmt(width(mm[kk]), width(o["search"][k]), width(t["search"][k]))]
        for k, kk in (("multi", "multi"), ("two", "two"), ("two_compat", "two"))
    ]
    again = max(
        float(np.max(np.abs(arr(s[k]) - mm[k]))) for s in sweeps for k in BOTH
    )
    return (
        text
        + "Threshold [nS] of an EPSG pair against the delay between the two, "
        f"from MATLAB's sweep in the first complete round of {len(sweeps)}; "
        f"the largest difference between MATLAB's rounds is {again:.3g} nS. "
        "'Same search' is `halving_threshold`, the port of BinarySearch.m's "
        "bisection on the same grid (1 nS); 'own search' is the package's, "
        "to a relative 1e-4.\n\n"
        + table(THRESH, rows)
        + f"Coincidence window at {MARGIN:.0%} [ms], read off each curve the "
        "same way (MATLAB's grid is 1 nS):\n\n"
        + table(
            ["model", "MATLAB", "msoaxon, own search", "msoaxon, tight"], win
        )
    )


def err(run: dict) -> float:
    """Largest difference of a run from its tight run, at its own steps."""
    keys = ("t", "soma", "axon")
    return max_diff(
        {k: run["default"][k] for k in keys}, {k: run["tight"][k] for k in keys}
    )


def accuracy_section(D: dict, cj: dict) -> str:
    """Returns the accuracy table."""
    m, p = D["matlab_accuracy.json"], D["python_accuracy.json"]
    if not (m and p):
        return not_assessed("the accuracy files")
    rows = []
    for cm, cp in zip(m["cases"], p["cases"], strict=True):
        label = f"{cm['case']:.0f}: {cj['runs'][int(cm['case']) - 1]['stim']}"
        for model in BOTH:
            for side, r in (("MATLAB", cm[model]), ("msoaxon", cp[model])):
                secs = [
                    med(r[k]["seconds"], 1e3, " ms")
                    for k in ("default", "tight")
                ]
                rows.append([label, model, side, *fmt(err(r)), *secs])
    head = ["input", "model", "side", "error [mV]", "time", "time, tight"]
    return (
        f"Error against the same code at a tolerance of {m['tight_tol']:g} "
        f"(MATLAB: {m['tight_copy']}), at each run's own steps.\n\n"
        + table(head, rows)
    )


def speed_section(D: dict, cj: dict) -> str:
    """Returns the speed tables and notes."""
    use = [
        r
        for r in range(1, cj["rounds"] + 1)
        if D[f"matlab_speed_r{r}.json"] and D[f"python_speed_r{r}.json"]
    ]
    if not use:
        return not_assessed("every speed round")
    ms = [D[f"matlab_speed_r{r}.json"] for r in use]
    ps = [D[f"python_speed_r{r}.json"] for r in use]
    text = (
        f"Rounds used, with both sides complete: {', '.join(map(str, use))}. "
        "Medians over the rounds, with the range.\n\n"
    )
    rows = []
    for k, c in enumerate(cj["runs"]):
        for model in BOTH:
            a = [r["runs"][k][model] for r in ms]
            b = [r["runs"][k][model] for r in ps]
            ratio = [
                np.median(x) / np.median(y) for x, y in zip(a, b, strict=True)
            ]
            rows.append(
                [
                    label_of(k, c),
                    model,
                    med(a, 1e3, " ms"),
                    med(b, 1e3, " ms"),
                    med(ratio, 1, "×"),
                ]
            )
    head = [
        "one run",
        "model",
        "MATLAB",
        "msoaxon, native",
        "MATLAB / msoaxon, per round",
    ]
    text += table(head, rows)
    rows = []
    for key, n in (("sweep5", cj["sweep_small"]), ("sweep25", cj["sweep_big"])):
        a = [r[key]["seconds"] for r in ms]
        for w, what in (("1", "one core"), ("all", "all cores")):
            b = [r[f"halving{n}_{w}"] for r in ps]
            ratio = [x / y for x, y in zip(a, b, strict=True)]
            name = f"{n} thresholds, BinarySearch.m's search, {what}"
            rows.append(
                [name, med(a, 1, " s"), med(b, 1, " s"), med(ratio, 1, "×")]
            )
    for w, what in (("1", "one core"), ("all", "all cores")):
        b = [r[f"search{cj['sweep_big']}_{w}"] for r in ps]
        name = f"{cj['sweep_big']} thresholds, msoaxon's own search, {what}"
        rows.append([name, "not measured", med(b, 1, " s"), "-"])
    text += table(
        ["sweep", "MATLAB", "msoaxon, native", "ratio, per round"], rows
    )
    mr = D["matlab_results.json"]
    runs, checked = "not assessed (MATLAB's results file has gaps)", ""
    if mr:
        per = [mr["runs"][k] / mr["runs"]["points"] for k in BOTH]
        runs = (
            f"{per[0]:.1f} (45 compartments) and {per[1]:.1f} (2 compartments)"
        )
        small, big = cj["sweep_small"], cj["sweep_big"]
        checked = RUNS_NOTE.format(
            f"{mr['checked_runs']:.0f}", small, big - small
        )
    notes = NOTES.format(
        checked=checked,
        first=med([r["first_call_s"] for r in ms], 1, " s"),
        imp=med([r["startup"]["import_s"] for r in ps], 1, " s"),
        run=med([r["startup"]["first_run_s"] for r in ps], 1, " s"),
        mm=med([r["peak_rss_mb"] for r in ms], 1, " MB"),
        pm=med([r["peak_rss_mb"] for r in ps], 1, " MB"),
    )
    runs_line = (
        "- **Model runs per threshold** (BinarySearch.m, from MATLAB's "
        f"profiler): {runs}. msoaxon's count: not measured; native mode runs "
        "the search inside Rust.\n"
    )
    return text + runs_line + notes


def header(D: dict) -> str:
    """Returns the title and the date, versions and machines."""
    m = next(
        (v for k, v in D.items() if k.startswith("matlab_speed") and v), {}
    )
    p = next(
        (v for k, v in D.items() if k.startswith("python_speed") and v), {}
    )
    line = ", ".join(
        f"{n} {x.get(k, 'not recorded')}"
        for n, x, k in (
            ("MATLAB", m, "matlab"), ("on", m, "cpu"),
            ("msoaxon", p, "msoaxon"),
            ("Python", p, "python"), ("numpy", p, "numpy"), ("on", p, "cpu"),
            ("cores", p, "cores"), ("date", p, "date"),
        )
    )  # fmt: skip
    return f"# msoaxon against the original MATLAB code\n\n{line}.\n\n"


def build_page(d: pathlib.Path, cj: dict) -> tuple[str, bool]:
    """Returns the page and whether it is complete (no gap, no failure)."""
    D, gaps = validate(d, cj)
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
