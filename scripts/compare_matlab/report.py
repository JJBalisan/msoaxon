"""Writes the comparison page (issue #329) from both sides' JSON files.

    uv run scripts/compare_matlab/report.py RESULTS_DIR OUT.md [RUN_ID]

The page is plain: the values of MATLAB and msoaxon side by side with their
difference, the accuracy, the speeds, the start-up and the size of both. It
gives no cause and no verdict; causes are examined by hand from the raw files
(docs/compare-matlab.md states them for the run it holds). RUN_ID, the
workflow run that made the files, is named at the top when given.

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
import os
import pathlib
import sys
from typing import Any

import numpy as np
from scipy import interpolate

from msoaxon import coincidence

MARGIN = 0.1  # the coincidence window's margin
MIN_POINTS = 10  # a trace with fewer samples is cut short
BOTH = ("multi", "two")
TRIO = (*BOTH, "two_compat")
WAYS = ("one", "all")  # the larger job: one core, all cores
STARTS = (
    "matlab_start",
    "matlab_first_run",
    "python_start",
    "python_import",
    "python_first_run",
)
ERRORS = ("synaptic_error", "extra_error")  # a part's failure, kept as text
REST_KNOTS = (5.0, 15.0)  # the rest and Synaptic runs' start and stop [ms]
SPLINE_MIN = 4  # samples that a cubic spline needs
CAUSES = (
    "No cause is given here: causes of differences are examined by hand "
    "from the raw files (the artifact). The candidates are the three known "
    "changes. (1) `gKHT`: TwoCpt.m's value against the one two.py computes "
    "(docs/validation.md, Deliberate differences); the columns "
    "'with TwoCpt.m's gKHT' are msoaxon's 2-CPT with TwoCpt.m's value and "
    "tolerance, and the same holds for the same search and the rheobase. "
    "(2) `location1` "
    "in BinarySearch.m's second loop, which leaves a 2-CPT threshold at 0 "
    "where the 45-CPT search ended at the maximum: a 0 in MATLAB's 2-CPT "
    "column. (3) The tolerance: the columns 'msoaxon and its tight run' and "
    "'change at tight tolerance' are msoaxon's own change between its "
    "tolerance and the tight one; the columns 'MATLAB and its tight run' "
    "and 'MATLAB, tight' are the 2020 files' own, from a scratch copy with "
    "only the tolerance edited; 'both tight runs' compares the two.\n\n"
)
RUNS_NOTE = (
    " {} runs were run directly, in both models, at each threshold found at "
    "the first {} delays and 1 nS either side, and at the rheobase and 10 pA "
    "either side; they reached their end time. The other {} delays of the "
    "sweep were not checked."
)
WORK = (
    "**Not the same work per call.** The times compare the two codes as "
    "they are shipped, and msoaxon does less integration for a result. "
    "(1) In a search MATLAB integrates every trial to its end time and then "
    "scans the saved trace for a spike (BinarySearch.m); msoaxon stops a "
    "trial at its first spike. Equal numbers of model runs per threshold "
    "(below) are therefore not equal amounts of integration. (2) msoaxon "
    "keeps the stretch before the input starts, which is the same for "
    "every run of one cell with the same settings, and does not integrate "
    "it again; MATLAB integrates it every time. That holds for the trials "
    "of a search with an EPSG pair, and for the timed repeats of a single "
    "run after the first of them (a round's time is the median of its "
    "repeats). It does not hold everywhere: the two-compartment model "
    "keeps nothing for a step or a Synaptic input, and so not for the "
    "rheobase search either. How much of each ratio comes from these two "
    "was not measured.\n\n"
)
NOTES = (
    "- **End times:** BinarySearch.m's own inner runs cannot be checked for "
    "reaching their end time without changing the file.{checked} "
    "`MATLAB:ode15s:IntegrationTolNotMet` is an error.\n"
    "- **Warm-up:** both sides time only the model call. Before the timed "
    "runs each side makes one call of each model and a one-point sweep "
    "(msoaxon: one with each of its two searches), which are not in the "
    "tables; MATLAB's first call is timed apart (below).\n"
    "- **One core against all cores:** MATLAB's files are serial and "
    "unchanged. In the 'msoaxon on all cores' rows MATLAB's column is the "
    "same serial time as in the row above: MATLAB is not asked for more "
    "threads there (only the larger job does that). "
    "A pool's start-up is inside msoaxon's all-cores time.\n"
    "- **First call inside a running process:** MATLAB's first call "
    "(loading the files) {first}; msoaxon, fresh process: import {imp}, "
    "first run {run}. Whole processes are timed in the start-up section.\n"
    "- **Peak memory** of the speed part's process: MATLAB {mm}; msoaxon "
    "{pm} (its main process, not its pool's workers; MiB, 2^20 bytes)."
    "\n\n"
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
    job = cj["sweep_job"]
    small, end, rest = cj["sweep_small"], cj["t_end"], cj["rest_t_end"]
    acc = [k for k, c in enumerate(cj["runs"], 1) if c["accuracy"]]
    nums = {"cpu": "s", "date": "s", "part": "s"}
    for k in ("round", "cores", "part_seconds", "peak_rss_mb"):
        nums[k] = "n"
    mmeta = nums | {"matlab": "s", "computer": "s", "last_warning": "a"}
    mmeta |= {"matlabroot": "s", "toolboxes": "a"}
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
    count = best | {"same_result": "b"}
    counts = dict.fromkeys(
        ("halving", "rheobase", "search", "search_all"), count
    )
    way = {"seconds": "n"} | dict.fromkeys(BOTH, ("L", job, "n"))
    ways = dict.fromkeys(WAYS, way)
    noise = {"noise_t": ("L", 0, "n"), "noise_g": ("L", 0, "n")}
    body = {
        "traces": ("L", n, traces(TRIO, end)),
        "rest": traces(TRIO, rest),
        "halving": dict.fromkeys(TRIO, ("L", big, "n")),
        "search": dict.fromkeys(TRIO, ("L", big, "n")),
        "rheobase": dict.fromkeys(TRIO, "n"),
        "by_hand_same": "b",
        "synaptic": traces(TRIO, end),
    }
    mres = {
        "traces": ("L", n, traces(BOTH, end)),
        "rest": traces(BOTH, rest),
        "rheobase": best,
        "rheobase_runs": best,
        "synaptic_error": "a",
        "runs": dict.fromkeys(("points", "multi", "two"), "n"),
        "checked_runs": "n",
        "gkht_two": "n",
        "synaptic": noise | traces(BOTH, end),
    }
    pres = {"own": body, "tight": body, "gkht": "n"}
    pres |= {"gkht_from_matlab": "b", "own_noise_used": "b"}
    pres["counts"] = {"points": "n"} | counts
    tight = {
        "tight_tol": "n",
        "tight_copy": "s",
        "cases": cases(True),
        "extra_error": "a",
        "tight_rest": traces(BOTH, rest),
        "tight_rheobase": best,
        "tight_synaptic": traces(BOTH, end),
        "tight_sweep": dict.fromkeys(BOTH, ("L", big, "n")) | {"file": "s"},
    }
    lines = dict.fromkeys(("files", "lines", "code"), "n")
    own = {"part": "s", "round": "n", "date": "s", "part_seconds": "n"}
    start = {"seconds": "n", "peak_rss_mb": "n"}
    out = {
        "matlab_results.json": mmeta | mres,
        "python_results.json": pmeta | pres,
        "matlab_accuracy.json": mmeta | tight,
        "python_accuracy.json": pmeta
        | {"tight_tol": "n", "cases": cases(False)},
        "startup.json": own
        | {
            "matlab_command": "s",
            "matlab_path": "a",
            "tried": ("L", 0, {"command": "s"}),
            "rounds": (
                "L",
                cj["startup_rounds"],
                {"order": "s"} | dict.fromkeys(STARTS, start),
            ),
        },
        "size.json": own
        | dict.fromkeys(
            ("matlab_code", "python_code", "rust_code", "test_code"), lines
        )
        | dict.fromkeys(
            (
                "matlab_data_files",
                "tests_collected",
                "environment_mb",
                "python_mb",
                "packages",
                "matlab_mb",
            ),
            "n",
        )
        | {"requires": ("L", 0, "s"), "matlab_root": "s"},
    }
    for r in range(1, cj["job_rounds"] + 1):
        out[f"matlab_job_r{r}.json"] = mmeta | {
            "points": "n",
            "order": "s",
            "default_threads": "n",
            "processors": "n",
            **{w: way | {"threads": "n"} for w in WAYS},
        }
        out[f"python_job_r{r}.json"] = pmeta | {
            "points": "n",
            "order": "s",
            "halving": ways,
            "search": ways,
            "two_compat": ("L", job, "n"),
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
    return out + own_mismatch(ma, pr) + job_mismatch(data, cj)


def own_mismatch(ma: Any, pr: Any) -> list[tuple[list[str], str]]:
    """Returns where a side's own checks of what it ran did not hold."""
    out = []
    if ma and os.path.dirname(ma["tight_sweep"]["file"]) != os.path.dirname(
        ma["cases"][0]["multi"]["tight"]["file"]
    ):
        out.append(
            (
                ["matlab_accuracy.json"],
                "MATLAB's tight sweep did not call its tight runs' file",
            )
        )
    if pr:
        c = pr["counts"]
        if not all(c[k]["same_result"] for k in c if k != "points"):
            out.append(
                (
                    ["python_results.json"],
                    "a search whose runs were counted gave another result "
                    "than the usual call",
                )
            )
        if not (pr["own"]["by_hand_same"] and pr["tight"]["by_hand_same"]):
            out.append(
                (
                    ["python_results.json"],
                    "the search written out by hand does not give "
                    "halving_threshold's 2-CPT values",
                )
            )
    return out


def job_names(cj: dict, sides: tuple = ("matlab", "python")) -> list[str]:
    """Returns the job files of every round."""
    return [
        f"{s}_job_r{r}.json"
        for s in sides
        for r in range(1, cj["job_rounds"] + 1)
    ]


def job_settings(name: str, x: dict) -> tuple[list, list]:
    """Returns a job file's (settings, results), to hold against round 1's."""
    if name.startswith("matlab"):
        keys = ("default_threads", "processors")
        threads = [x["one"]["threads"], x["all"]["threads"]]
        return [*(x[k] for k in keys), *threads], [x["one"][k] for k in BOTH]
    runs = [x[s]["one"][k] for s in ("halving", "search") for k in BOTH]
    # two_compat is not timed and is run once a round
    return [x["cores"]], [*runs, x["two_compat"]]


def job_mismatch(data: dict, cj: dict) -> list[tuple[list[str], str]]:
    """Returns the job files that are not one job run the same way.

    One core and all cores must give the same results, and so must every
    round. MATLAB's "one" must be on one thread and its "all" on as many
    threads as the machine has processors, the same in every round: the
    page names those numbers from round 1.
    """
    out = []
    first: dict[str, tuple[str, list, list]] = {}
    for name in job_names(cj):
        x = data.get(name)
        if not x:
            continue
        side = name.split("_")[0]
        pairs = [x] if side == "matlab" else [x["halving"], x["search"]]
        if side == "matlab":
            if x["one"]["threads"] != 1:
                out.append(([name], "its one-thread run was not on 1 thread"))
            if x["all"]["threads"] != x["processors"]:
                out.append(
                    ([name], "its all-threads run was not on every processor")
                )
        settings, results = job_settings(name, x)
        name1, settings1, results1 = first.setdefault(
            side, (name, settings, results)
        )
        if settings != settings1:
            out.append(
                ([name1, name], "the threads or processors differ by round")
            )
        if results != results1:
            out.append(([name1, name], "the results differ by round"))
        if x["points"] != cj["sweep_job"]:
            out.append(([name], f"not cases.json's {cj['sweep_job']} delays"))
        if any(p["one"][k] != p["all"][k] for p in pairs for k in BOTH):
            out.append(
                ([name], "the results on one core and on all cores differ")
            )
    return out


def noise_gap(syn: dict, end: float) -> str | None:
    """Returns what is wrong with MATLAB's saved noise conductance."""
    t, g = syn["noise_t"], syn["noise_g"]
    as_trace = {"t": t, "soma": g, "axon": g}
    if bad := trace_gap(as_trace, end, 0, False):
        return bad.replace("t, soma and axon differ", "t and g differ")
    return None if any(g) else "g is 0 throughout"


def file_gaps(name: str, x: Any, s: Any) -> tuple[Any, list[str]]:
    """Returns one file's content, converted, and its gaps against schema s."""
    here: list[str] = []
    if isinstance(x, dict):  # a part's own failure, in its words
        here += [f"{name}: {k}: {x[k]}" for k in ERRORS if x.get(k)]
    x = chk(x, s, name, here)
    stem = name.removesuffix(".json").split("_")
    if not here:  # the file is the one its name says it is
        if x["part"] != stem[-1 if len(stem) < 3 else 1]:
            here.append(f"{name}: part is {x['part']}")
        if len(stem) > 2 and x["round"] != int(stem[2][1:]):
            here.append(f"{name}: says round {x['round']}")
    return x, here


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
        x, here = file_gaps(name, x, s)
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


def at_times(ref: dict, k: str, t: np.ndarray, knots: Any) -> np.ndarray:
    """Returns a run's soma or axon voltage at other times.

    With `knots` (the times at which the input starts and stops, where the
    voltage has a corner): a cubic spline through the run's own samples on
    each stretch between them. Without: straight lines between the samples.
    """
    rt, rv = arr(ref["t"]), arr(ref[k])
    out = np.interp(t, rt, rv)
    if knots is None:
        return out
    edges = [-np.inf, *sorted(knots), np.inf]
    for a, b in zip(edges, edges[1:], strict=False):
        mine, asked = (rt >= a) & (rt <= b), (t >= a) & (t <= b)
        if mine.sum() >= SPLINE_MIN and asked.any():
            spline = interpolate.CubicSpline(rt[mine], rv[mine])
            out[asked] = spline(t[asked])
    return out


def gap(run: dict, ref: dict, knots: Any = None) -> float:
    """Largest voltage difference at `run`'s own time points, soma or axon."""
    t = arr(run["t"])
    return max(
        float(np.max(np.abs(arr(run[k]) - at_times(ref, k, t, knots))))
        for k in ("soma", "axon")
    )


def max_diff(a: dict, b: dict, knots: Any = None) -> float:
    """Returns the largest voltage difference of two runs, on both's points."""
    return max(gap(a, b, knots), gap(b, a, knots))


def width(th: Any) -> float:
    """Returns the coincidence window read off a threshold curve."""
    delays = [i / 25 for i in range(len(arr(th)))]
    return float(coincidence.threshold_curve_width(delays, arr(th), MARGIN))


# ---- sections: text built from checked data only ---------------------------

PEAKS = [
    "input", "model", "soma peak, MATLAB", "soma peak, msoaxon",
    "time of the soma peak, MATLAB", "time of the soma peak, msoaxon",
    "axon peak, MATLAB", "axon peak, msoaxon",
    "time of the axon peak, MATLAB", "time of the axon peak, msoaxon",
]  # fmt: skip
DIFFS = [
    "input", "model", "MATLAB and msoaxon, straight lines",
    "MATLAB and msoaxon", "MATLAB and its tight run",
    "msoaxon and its tight run", "both tight runs",
    "MATLAB and msoaxon with TwoCpt.m's gKHT",
    "msoaxon with TwoCpt.m's gKHT and its tight run",
    "both tight runs, msoaxon with TwoCpt.m's gKHT",
]  # fmt: skip
REST = [
    "model", "side", "soma at the start", "soma at the end",
    "axon at the end", "soma, end minus start", "axon, end minus start",
    "soma, change in the last 10 ms",
]  # fmt: skip
THRESH = {
    "multi": [
        "delay [ms]", "MATLAB", "MATLAB, tight", "msoaxon same search",
        "msoaxon same search, tight", "msoaxon own search",
    ],
    "two": [
        "delay [ms]", "MATLAB", "MATLAB, tight", "msoaxon same search",
        "msoaxon same search, tight",
        "msoaxon same search, with TwoCpt.m's gKHT",
        "msoaxon own search", "msoaxon own search, with TwoCpt.m's gKHT",
    ],
}  # fmt: skip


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


def peak(tr: dict, k: str) -> tuple[float, float]:
    """Returns the largest sample of a trace's soma or axon and its time."""
    v = arr(tr[k])
    i = int(np.argmax(v))
    return float(v[i]), float(arr(tr["t"])[i])


def knots_of(c: dict) -> tuple[float, float]:
    """Returns the times at which an input starts and stops [ms]."""
    return (float(c["start"]), float(c["stop"]))


def items(D: dict, cj: dict) -> list[tuple]:
    """Returns (label, MATLAB, MATLAB tight, msoaxon, msoaxon tight, knots).

    Each run is a dict of models. The inputs, then Synaptic and rest.
    MATLAB's tight run is None for an input that is not an accuracy case.
    """
    m, a = D["matlab_results.json"], D["matlab_accuracy.json"]
    p = D["python_results.json"]
    o, t = p["own"], p["tight"]
    by_id = {int(c["case"]): c for c in a["cases"]}
    out = []
    for k, c in enumerate(cj["runs"]):
        mt = None  # an input that is not an accuracy case has no tight run
        if k + 1 in by_id:
            mt = {b: by_id[k + 1][b]["tight"] for b in BOTH}
        runs = (m["traces"][k], mt, o["traces"][k], t["traces"][k])
        out.append((label_of(k, c), *runs, knots_of(c)))
    for name in ("synaptic", "rest"):
        runs = (m[name], a[f"tight_{name}"], o[name], t[name])
        out.append((name, *runs, REST_KNOTS))
    return out


def voltage_section(D: dict, cj: dict) -> str:
    """Returns the peak table and the table of largest differences."""
    names = ["matlab_results.json", "python_results.json"]
    names.append("matlab_accuracy.json")
    if text := shown(D, names):
        return text
    p = D[names[1]]
    peaks, diffs = [], []
    for label, mt, mtt, ow, tg, kn in items(D, cj):
        for k in BOTH:
            (sm, tsm), (am, tam) = peak(mt[k], "soma"), peak(mt[k], "axon")
            (sp, tsp), (ap, tap) = peak(ow[k], "soma"), peak(ow[k], "axon")
            peaks.append([label, k, *fmt(sm, sp, tsm, tsp, am, ap, tam, tap)])

            def d(a: Any, b: Any, fn: Any = max_diff, kn: Any = kn) -> str:
                return fmt(fn(a, b, kn))[0] if a and b else "-"

            tight = mtt[k] if mtt else None
            twin = ["-", "-", "-"]
            if k == "two":
                twin = [
                    d(mt[k], ow["two_compat"]),
                    d(ow["two_compat"], tg["two_compat"], gap),
                    d(tight, tg["two_compat"]),
                ]
            diffs.append(
                [
                    label,
                    k,
                    *fmt(max_diff(mt[k], ow[k])),
                    d(mt[k], ow[k]),
                    d(mt[k], tight, gap),
                    d(ow[k], tg[k], gap),
                    d(tight, tg[k]),
                    *twin,
                ]
            )
    where = (
        "MATLAB's Area.mat" if p["gkht_from_matlab"] else "docs/validation.md"
    )
    return (
        "Peaks of the soma and axon voltage [mV] and their times [ms]. A "
        "peak is the largest sample of the run, and its time is that "
        "sample's: each solver chooses its own time points, so a time is "
        "only as fine as the points are close. After the inputs: Synaptic on "
        "MATLAB's saved noise trace, and the rest run (no input, "
        f"{cj['rest_t_end']:g} ms).\n\n"
        + table(PEAKS, peaks)
        + "Largest difference [mV] between two runs, over time, soma and "
        "axon. The two solvers save different time points, so one run has "
        "to be read between its points: by a cubic spline through its "
        "samples, on each stretch between the times at which the input "
        "starts and stops. Two runs are compared on the time points of "
        "both, and the larger difference is given; a run and its own tight "
        "run on the run's time points only, so that column is the solver's "
        "error at the points it saved. The column 'straight lines' is the "
        "first comparison with straight lines between the samples in place "
        "of the spline: what joining a run's saved points adds. A tight "
        f"run is the same code at a tolerance of {cj['tight_tol']:g} "
        "(MATLAB: a scratch copy with only the tolerance edited). The last "
        "three columns are `two` only: msoaxon's 2-CPT cell with TwoCpt.m's "
        f"gKHT, {p['gkht']:.4g} nS, from {where}, and at its own tolerance "
        "TwoCpt.m's 1e-6.\n\n" + table(DIFFS, diffs)
    )


def rest_section(D: dict, cj: dict) -> str:
    """Returns the table of the resting potential and its drift."""
    names = ["matlab_results.json", "python_results.json"]
    if text := shown(D, names):
        return text
    end = cj["rest_t_end"]
    rows = []
    for k in BOTH:
        for side, tr in (
            ("MATLAB", D[names[0]]["rest"][k]),
            ("msoaxon", D[names[1]]["own"]["rest"][k]),
        ):
            t, so, ax = (arr(tr[x]) for x in ("t", "soma", "axon"))
            late = float(np.interp(end - 10, t, so))
            rows.append(
                [
                    k,
                    side,
                    *fmt(so[0], so[-1], ax[-1]),
                    *fmt(so[-1] - so[0], ax[-1] - ax[0], so[-1] - late),
                ]
            )
    return (
        f"No input, from {cj['v0']:g} mV for {end:g} ms [mV]. The drift is "
        "the voltage at the end minus the voltage at the start; the last "
        "column shows how far it still moves at the end. The axon is node 3 "
        "of the 45 compartments and the second of the two. The largest "
        "difference between the two sides over the whole run is in the "
        "table above (rest).\n\n" + table(REST, rows)
    )


def differing(a: Any, b: Any) -> str:
    """Returns how many values of two curves differ, and the largest gap."""
    d = np.abs(arr(a) - arr(b))
    return f"{int((d > 0).sum())} of {len(d)} (largest {d.max():.4g})"


def threshold_section(D: dict, cj: dict) -> str:
    """Returns the rheobase, threshold curve and window tables."""
    names = ["matlab_results.json", "python_results.json"]
    names.append("matlab_accuracy.json")
    names += speed_names(cj, ("matlab",))
    if text := shown(D, names):
        return text
    m, p, a = D[names[0]], D[names[1]], D[names[2]]
    o, t = p["own"], p["tight"]
    rh = [
        [
            k,
            *fmt(m["rheobase"][k], a["tight_rheobase"][k]),
            *fmt(o["rheobase"][k], t["rheobase"][k]),
            *(fmt(o["rheobase"]["two_compat"]) if k == "two" else ["-"]),
        ]
        for k in BOTH
    ]
    head = ["model", "MATLAB", "MATLAB, tight", "msoaxon", "msoaxon, tight"]
    head.append("msoaxon with TwoCpt.m's gKHT")
    text = (
        "Rheobase [pA] (`halving_threshold`, BinarySearch.m's search, one "
        "10 ms step, rounded to 10 pA):\n\n" + table(head, rh)
    )
    sweeps = [D[n]["sweep25"] for n in names[3:]]
    mm = {k: arr(sweeps[0][k]) for k in BOTH}
    mt = a["tight_sweep"]
    oh, th, os_ = o["halving"], t["halving"], o["search"]
    tables = ""
    for k in BOTH:
        rows = []
        for i in range(len(mm[k])):
            row = [f"{i / 25:.2f}"]
            row += fmt(mm[k][i], mt[k][i], oh[k][i], th[k][i])
            if k == "two":
                row += fmt(oh["two_compat"][i])
            row += fmt(os_[k][i])
            if k == "two":
                row += fmt(os_["two_compat"][i])
            rows.append(row)
        tables += f"`{k}`:\n\n" + table(THRESH[k], rows)
    count = [
        [
            k,
            differing(mm[k], oh[k]),
            differing(mm[k], mt[k]),
            differing(oh[k], th[k]),
            differing(mt[k], th[k]),
            differing(mm[k], oh["two_compat"]) if k == "two" else "-",
        ]
        for k in BOTH
    ]
    chead = ["model", "MATLAB and msoaxon same search"]
    chead += ["MATLAB and MATLAB, tight", "msoaxon same search and its tight"]
    chead += ["both tight", "MATLAB and msoaxon with TwoCpt.m's gKHT"]
    win = [
        [
            lab,
            *fmt(width(mm[kk]), width(mt[kk]), width(oh[k])),
            *fmt(width(os_[k]), width(t["search"][k])),
        ]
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
        "package's, to a relative 1e-4. 'Tight' is the same search with "
        f"every run at a tolerance of {cj['tight_tol']:g}. With TwoCpt.m's "
        "gKHT the same search is written out in compare_python.py, as "
        "`halving_threshold` takes no cell.\n\n"
        + tables
        + "Delays at which two same-search curves differ, of all delays, "
        "and the largest difference [nS]:\n\n"
        + table(chead, count)
        + f"Coincidence window at {MARGIN:.0%} [ms], read off each curve "
        "the same way (a same-search curve is in whole nS; the delays are "
        "0.04 ms apart). A window that cannot be read is 'undefined' and a "
        "gap at the top:\n\n"
        + table(
            [
                "model",
                "MATLAB",
                "MATLAB, tight",
                "msoaxon, same search",
                "msoaxon, own search",
                "msoaxon, own search, tight",
            ],
            win,
        )
    )


def err(run: dict, knots: Any = None) -> float:
    """Largest difference between a run and its tight run, over time.

    With knots: at the run's own time points, the tight run read by splines.
    Without: on both runs' time points, with straight lines between them.
    """
    keys = ("t", "soma", "axon")
    own = {k: run["default"][k] for k in keys}
    tight = {k: run["tight"][k] for k in keys}
    return max_diff(own, tight) if knots is None else gap(own, tight, knots)


def accuracy_rows(D: dict, cj: dict) -> list[tuple]:
    """Returns (input, model, MATLAB's, msoaxon's runs, knots), by id."""
    m, p = D["matlab_accuracy.json"], D["python_accuracy.json"]
    pc = {c["case"]: c for c in p["cases"]}  # never by position
    out = []
    for cm in m["cases"]:
        c = cj["runs"][int(cm["case"]) - 1]
        label = f"{cm['case']:.0f}: {c['stim']} {c['amp']}"
        kn = knots_of(c)
        out += [(label, k, cm[k], pc[cm["case"]][k], kn) for k in BOTH]
    return out


def accuracy_section(D: dict, cj: dict) -> str:
    """Returns the accuracy table."""
    names = ["matlab_accuracy.json", "python_accuracy.json"]
    if text := shown(D, names):
        return text
    m = D[names[0]]
    rows = []
    for label, model, rm, rp, kn in accuracy_rows(D, cj):
        for side, r in (("MATLAB", rm), ("msoaxon", rp)):
            secs = [
                med(r[k]["seconds"], 1e3, " ms") for k in ("default", "tight")
            ]
            points = len(r["default"]["t"])
            errors = fmt(err(r, kn), err(r))
            rows.append([label, model, side, *errors, points, *secs])
    head = [
        "input",
        "model",
        "side",
        "error [mV]",
        "error with straight lines [mV]",
        "time points saved",
        "time of the run",
        "time of the tight run",
    ]
    return (
        "Error: the largest difference [mV], soma or axon, between the run "
        "at the time points it saved and the same code at a tolerance of "
        f"{m['tight_tol']:g} (MATLAB: {m['tight_copy']}), the tight run read "
        "between its points by cubic splines as in the first section. "
        "'With straight lines' is the same on both runs' time points with "
        "straight lines between the samples: it adds what joining the saved "
        "points of the run itself costs, which is larger where fewer points "
        "are saved. Each side's own tolerance: msoAxon.m 1e-8, TwoCpt.m "
        "1e-6 (absolute and relative); msoaxon's are its cells' defaults, "
        "1e-8 for both. Times: median (range) of the repeats.\n\n"
        + table(head, rows)
    )


def run_ratios(D: dict, cj: dict) -> list[tuple[str, str, list, list, list]]:
    """Returns (input, model, MATLAB's, msoaxon's, the ratios) per round."""
    ms = [D[n] for n in speed_names(cj, ("matlab",))]
    ps = [D[n] for n in speed_names(cj, ("python",))]
    out = []
    for k, c in enumerate(cj["runs"]):
        for model in BOTH:
            a = [np.median(r["runs"][k][model]) for r in ms]
            b = [np.median(r["runs"][k][model]) for r in ps]
            ratio = [x / y for x, y in zip(a, b, strict=True)]
            out.append((label_of(k, c), model, a, b, ratio))
    return out


def sweep_ratios(D: dict, cj: dict) -> list[tuple[str, list, list, list]]:
    """Returns (sweep, MATLAB's, msoaxon's, the ratios) per round."""
    ms = [D[n] for n in speed_names(cj, ("matlab",))]
    ps = [D[n] for n in speed_names(cj, ("python",))]
    out = []
    for key, n in (("sweep5", cj["sweep_small"]), ("sweep25", cj["sweep_big"])):
        a = [r[key]["seconds"] for r in ms]
        for w, what in (("1", "one core"), ("all", "all cores")):
            b = [r[f"halving{n}_{w}"] for r in ps]
            ratio = [x / y for x, y in zip(a, b, strict=True)]
            name = f"sweep of {n} delays, both models, bisection: "
            name += f"MATLAB serial, msoaxon on {what}"
            out.append((name, a, b, ratio))
    return out


def speed_section(D: dict, cj: dict) -> str:
    """Returns the speed tables and notes."""
    names = [*speed_names(cj), "matlab_results.json", "python_results.json"]
    if text := shown(D, names):
        return text
    ms = [D[n] for n in speed_names(cj, ("matlab",))]
    ps = [D[n] for n in speed_names(cj, ("python",))]
    text = (
        f"{len(ms)} rounds. Each round's time is the median of its repeats "
        "(a sweep is timed once per round); the table gives the median over "
        "the rounds and, in brackets, their range. The ratio is MATLAB's "
        "time over msoaxon's, of each round.\n\n" + WORK
    )
    rows = [
        [lab, k, med(a, 1e3, " ms"), med(b, 1e3, " ms"), med(r, 1, "×")]
        for lab, k, a, b, r in run_ratios(D, cj)
    ]
    head = ["one run", "model", "MATLAB", "msoaxon", "ratio"]
    text += table(head, rows)
    rows = [
        [name, med(a, 1, " s"), med(b, 1, " s"), med(r, 1, "×")]
        for name, a, b, r in sweep_ratios(D, cj)
    ]
    for w, what in (("1", "one core"), ("all", "all cores")):
        b = [r[f"search{cj['sweep_big']}_{w}"] for r in ps]
        name = (
            f"sweep of {cj['sweep_big']} delays, msoaxon's own search, {what}"
        )
        rows.append([name, "not measured", med(b, 1, " s"), "-"])
    text += table(["sweep", "MATLAB", "msoaxon", "ratio"], rows)
    mr, c = D["matlab_results.json"], D["python_results.json"]["counts"]
    small, big = cj["sweep_small"], cj["sweep_big"]
    per = []
    for label, mruns, key, n in (
        (f"bisection, EPSG pair, {small} delays", mr["runs"], "halving", small),
        ("bisection, rheobase, one step", mr["rheobase_runs"], "rheobase", 1),
        (f"msoaxon's own search, {small} delays", None, "search", small),
        (f"msoaxon's own search, {big} delays", None, "search_all", big),
    ):
        for k in BOTH:
            mine = f"{mruns[k] / n:.1f}" if mruns else "-"
            per.append([label, k, mine, f"{c[key][k] / n:.1f}"])
    text += (
        "Model runs per threshold. MATLAB's are the calls of msoAxon and "
        "TwoCpt that its profiler counted (the files cannot be edited to "
        "count). msoaxon's searches run inside Rust, where a run cannot be "
        "counted from outside: for the count the same search is made to "
        "call its runs one at a time, and its result is checked to be the "
        "usual one. MATLAB has no search of its own kind to set beside "
        "msoaxon's own search.\n\n"
        + table(["search", "model", "MATLAB", "msoaxon"], per)
    )
    notes = NOTES.format(
        checked=RUNS_NOTE.format(
            f"{mr['checked_runs']:.0f}", small, big - small
        ),
        first=med([r["first_call_s"] for r in ms], 1, " s"),
        imp=med([r["startup"]["import_s"] for r in ps], 1, " s"),
        run=med([r["startup"]["first_run_s"] for r in ps], 1, " s"),
        mm=med([r["peak_rss_mb"] for r in ms], 1, " MiB"),
        pm=med([r["peak_rss_mb"] for r in ps], 1, " MiB"),
    )
    return text + notes


def job_section(D: dict, cj: dict) -> str:
    """Returns the table of the larger job on one core and on all."""
    names = job_names(cj)
    if text := shown(D, names):
        return text
    ms = [D[n] for n in job_names(cj, ("matlab",))]
    ps = [D[n] for n in job_names(cj, ("python",))]
    n = cj["sweep_job"]
    threads = f"{ms[0]['all']['threads']:.0f}"
    sec = {
        "MATLAB, one thread": [r["one"]["seconds"] for r in ms],
        f"MATLAB, {threads} threads": [r["all"]["seconds"] for r in ms],
        "msoaxon, one core": [r["halving"]["one"]["seconds"] for r in ps],
        "msoaxon, all cores": [r["halving"]["all"]["seconds"] for r in ps],
    }
    base = sec["MATLAB, one thread"]
    rows = [
        [
            k,
            med(v, 1, " s"),
            med([b / x for b, x in zip(base, v, strict=True)], 1, "×"),
        ]
        for k, v in sec.items()
    ]
    own = [
        [f"msoaxon's own search, {what}", med(v, 1, " s"), "-"]
        for what, v in (
            ("one core", [r["search"]["one"]["seconds"] for r in ps]),
            ("all cores", [r["search"]["all"]["seconds"] for r in ps]),
        )
    ]
    same = [
        differing(ms[0]["one"][k], ps[0]["halving"]["one"][k]) for k in BOTH
    ]
    same.append(differing(ms[0]["one"]["two"], ps[0]["two_compat"]))
    return (
        f"The sweep of {n} delays (0 to {(n - 1) / 25:g} ms), both models, "
        f"by the bisection; {len(ms)} rounds, taking turns, each side on one "
        "core and on all in an order that changes with the round. MATLAB's "
        "files are serial and unchanged: its two rows are the same files "
        "with MATLAB's computational threads set to one "
        f"(`maxNumCompThreads(1)`) and to {threads}, of the machine's "
        f"{ms[0]['processors']:.0f} processors. MATLAB's own choice on this "
        f"machine, as in every other part, is {ms[0]['default_threads']:.0f}. "
        f"msoaxon uses a pool of processes on {ps[0]['cores']:.0f} cores, "
        "whose start-up is inside its time. Median over the rounds (range). "
        "The last column is MATLAB's one-thread time of the same round over "
        "the row's.\n\n"
        + table(["", "time", "MATLAB on one thread over this"], rows + own)
        + "Every round of a side gave the same thresholds on one core and on "
        "all (a difference is a gap at the top). Delays at which MATLAB's "
        "and msoaxon's thresholds differ, and the largest difference [nS]: "
        f"`multi` {same[0]}; `two` {same[1]}; `two`, msoaxon with TwoCpt.m's "
        f"gKHT and tolerance, {same[2]}.\n\n"
    )


def startup_section(D: dict, cj: dict) -> str:
    """Returns the table of start-up times and peak memory."""
    names = ["startup.json"]
    if text := shown(D, names):
        return text
    s = D[names[0]]
    what = {
        "matlab_start": "MATLAB: start and stop",
        "matlab_first_run": "MATLAB: start, one 45-compartment run, stop",
        "python_start": "Python: start and stop",
        "python_import": "Python: start, `import msoaxon`, stop",
        "python_first_run": "msoaxon: start, import, the same one run, stop",
    }
    rows = [
        [
            what[k],
            med([r[k]["seconds"] for r in s["rounds"]], 1, " s"),
            med([r[k]["peak_rss_mb"] for r in s["rounds"]], 1, " MiB"),
        ]
        for k in STARTS
    ]
    return (
        f"Each command in a new process, {len(s['rounds'])} rounds, taking "
        f"turns. MATLAB is started with `{s['matlab_command']}`; the run is "
        f"input 1 ({label_of(0, cj['runs'][0])}) of the unchanged msoAxon.m. "
        "The memory is the largest resident size of the process or of a "
        "child it waited for, so a helper that MATLAB leaves running is not "
        "in it. Memory is in MiB (2^20 bytes); the sizes on disk further "
        "down are in MB (10^6 bytes). Median (range).\n\n"
        + table(["command", "wall time", "peak memory"], rows)
    )


def size_section(D: dict, _cj: dict) -> str:
    """Returns the table of the size of both projects."""
    names = ["size.json"]
    if text := shown(D, names):
        return text
    s = D[names[0]]

    def row(label: str, x: dict) -> list:
        return [label, *(f"{x[k]:.0f}" for k in ("files", "lines", "code"))]

    rows = [
        row("the 2020 MATLAB files (`.m`)", s["matlab_code"]),
        row("msoaxon, Python package", s["python_code"]),
        row("msoaxon, Rust", s["rust_code"]),
        row("msoaxon, tests", s["test_code"]),
    ]
    disk = [
        ["MATLAB as installed for this run", f"{s['matlab_mb']:.0f} MB"],
        [
            "msoaxon's environment (every package, with the test tools "
            "and without the documentation tools)",
            f"{s['environment_mb']:.0f} MB",
        ],
        ["the Python it runs on", f"{s['python_mb']:.0f} MB"],
    ]
    return (
        "A code line is a line that is not blank and does not begin with "
        "the language's line-comment sign (`%`, `#`, `//`). So a line "
        "inside a block comment (`%{ ... %}`) or inside a docstring counts "
        "as code, and so do the unit tests written inside the Rust files; "
        "'tests' is the Python files under `tests/` only. The 2020 code has "
        f"{s['matlab_data_files']:.0f} data files (`.mat`) and no tests; "
        f"pytest collects {s['tests_collected']:.0f} tests of msoaxon.\n\n"
        + table(["", "files", "lines", "code lines"], rows)
        + "On disk, on the machine of this run (10^6 bytes):\n\n"
        + table(["", "size"], disk)
        + f"msoaxon's environment holds {s['packages']:.0f} packages; "
        "msoaxon itself requires: " + ", ".join(s["requires"]) + ".\n\n"
    )


def better_section(D: dict, cj: dict) -> str:
    """Returns where MATLAB is as fast or as accurate as msoaxon, or more."""
    names = [*speed_names(cj), "matlab_accuracy.json", "python_accuracy.json"]
    names += [*job_names(cj), "startup.json"]
    if text := shown(D, names):
        return text
    ms = [D[n] for n in job_names(cj, ("matlab",))]
    ps = [D[n] for n in job_names(cj, ("python",))]
    job = [
        m[w]["seconds"] / p["halving"][w]["seconds"]
        for m, p in zip(ms, ps, strict=True)
        for w in WAYS
    ]
    st = D["startup.json"]["rounds"]
    new = [
        r["matlab_first_run"]["seconds"] / r["python_first_run"]["seconds"]
        for r in st
    ]
    timed = [(f"{a}, {k}", r) for a, k, _, _, r in run_ratios(D, cj)]
    timed += [(name, r) for name, _, _, r in sweep_ratios(D, cj)]
    slow = [f"{name} ({med(r, 1, '×')})" for name, r in timed if min(r) <= 1]
    low = min(timed, key=lambda x: min(x[1]))
    text = (
        "Speed: MATLAB was as fast as msoaxon or faster in "
        f"{len(slow)} of the {len(timed)} timed rows above (a row counts if "
        "any round's ratio is 1 or less)"
        + (": " + "; ".join(slow) if slow else "")
        + f". The smallest ratio of any round in those rows is "
        f"{min(low[1]):.4g}×, in '{low[0]}'. Those rows are the single runs "
        "and the sweeps of the speed section, in a process that is already "
        "running. The other timed comparisons: the larger job, smallest "
        f"ratio of any round {min(job):.4g}× (each side on one, and each on "
        "all); a new process to its first result, smallest ratio of any "
        f"round {min(new):.4g}×, the smallest on this page. MATLAB was the "
        f"faster in {sum(x <= 1 for x in job + new)} of these.\n\n"
    )
    rows = []
    for label, model, rm, rp, kn in accuracy_rows(D, cj):
        em, ep = err(rm, kn), err(rp, kn)
        if em <= ep:
            rows.append([label, model, *fmt(em, ep)])
    n = len(accuracy_rows(D, cj))
    text += (
        "Accuracy: at each side's own tolerance MATLAB's error is the "
        f"smaller or the same in {len(rows)} of the {n} rows of the accuracy "
        "table"
    )
    if rows:
        head = ["input", "model", "MATLAB's error [mV]", "msoaxon's [mV]"]
        return text + ":\n\n" + table(head, rows)
    return text + ".\n\n"


def cap(text: str) -> str:
    """Returns the text with its first letter large, the rest as it is."""
    return text[:1].upper() + text[1:]


def span(v: Any, scale: float = 1.0, unit: str = "") -> str:
    """Returns "smallest–largest" of v, scaled, with a unit."""
    v = arr(v) * scale
    return f"{v.min():.3g}–{v.max():.3g}{unit}"


def summary_section(D: dict, cj: dict) -> str:
    """Returns the headline table: every row is in a section below."""
    names = [*speed_names(cj), *job_names(cj), "startup.json"]
    names += ["matlab_accuracy.json", "python_accuracy.json"]
    if text := shown(D, names):
        return text
    rows = []
    for model, what in (
        ("multi", "45 compartments"),
        ("two", "two compartments"),
    ):
        rr = [x for x in run_ratios(D, cj) if x[1] == model]
        ratios = [np.median(x[4]) for x in rr]
        every = [v for x in rr for v in x[4]]
        rows.append(
            [
                f"One run, {what}: range over the {len(rr)} inputs",
                span([np.median(x[2]) for x in rr], 1e3, " ms"),
                span([np.median(x[3]) for x in rr], 1e3, " ms"),
                f"{np.median(ratios):.3g}× ({span(every)})",
            ]
        )
    rows += [
        [cap(name), med(a, 1, " s"), med(b, 1, " s"), med(r, 1, "×")]
        for name, a, b, r in sweep_ratios(D, cj)
    ]
    ms = [D[n] for n in job_names(cj, ("matlab",))]
    ps = [D[n] for n in job_names(cj, ("python",))]
    n, threads = cj["sweep_job"], f"{ms[0]['all']['threads']:.0f}"
    for w, mine, yours in (
        ("one", "one thread", "one core"),
        ("all", f"{threads} threads", "all cores"),
    ):
        a = [r[w]["seconds"] for r in ms]
        b = [r["halving"][w]["seconds"] for r in ps]
        ratio = [x / y for x, y in zip(a, b, strict=True)]
        what = f"Sweep of {n} delays, both models, bisection: MATLAB on "
        what += f"{mine}, msoaxon on {yours}"
        rows.append(
            [what, med(a, 1, " s"), med(b, 1, " s"), med(ratio, 1, "×")]
        )
    st = D["startup.json"]["rounds"]
    a = [r["matlab_first_run"]["seconds"] for r in st]
    b = [r["python_first_run"]["seconds"] for r in st]
    ratio = [x / y for x, y in zip(a, b, strict=True)]
    rows.append(
        [
            "A new process: start, one 45-compartment run, stop",
            med(a, 1, " s"),
            med(b, 1, " s"),
            med(ratio, 1, "×"),
        ]
    )
    a = [r["matlab_first_run"]["peak_rss_mb"] for r in st]
    b = [r["python_first_run"]["peak_rss_mb"] for r in st]
    ratio = [x / y for x, y in zip(a, b, strict=True)]
    rows.append(
        [
            "Peak memory of that process",
            med(a, 1, " MiB"),
            med(b, 1, " MiB"),
            med(ratio, 1, "×"),
        ]
    )
    for model, what in (
        ("multi", "45 compartments"),
        ("two", "two compartments"),
    ):
        rr = [x for x in accuracy_rows(D, cj) if x[1] == model]
        em = [err(x[2], x[4]) for x in rr]
        ep = [err(x[3], x[4]) for x in rr]
        ratio = "-"  # an error of 0 has no ratio
        if min(ep) > 0:
            each = [x / y for x, y in zip(em, ep, strict=True)]
            ratio = f"{np.median(each):.3g}× ({span(each)})"
        rows.append(
            [
                f"Solver's error at its own tolerance, {what}: range over "
                f"the {len(rr)} inputs",
                span(em, 1, " mV"),
                span(ep, 1, " mV"),
                ratio,
            ]
        )
    return (
        "Every row is from a section below, which says how it was measured. "
        "A time is the median over the rounds with their range in brackets, "
        "or, where it says so, the range over the inputs of each input's "
        "median. The ratio is MATLAB's value over msoaxon's: of each round, "
        "median and range; for the single runs the median over the inputs "
        "with the range over every input and round; for the error the "
        "median and range over the inputs (below 1: MATLAB's error is the "
        "smaller). The times are of the two codes as shipped, which do "
        "not do the same work per call: msoaxon stops a trial of a search at "
        "its first spike and keeps the stretch before the input from one "
        "run to the next, MATLAB does neither (the speed section says "
        "more). MATLAB's computational threads are its own choice on this "
        f"machine, {ms[0]['default_threads']:.0f}, except where a row says "
        "otherwise.\n\n"
        + table(["", "MATLAB", "msoaxon", "MATLAB over msoaxon"], rows)
    )


# The page's first paragraph. It is the same for every run, so it states no
# result. The link is absolute: the page is also a workflow's job summary.
INTRO = (
    "This page has the tables of one run of the comparison and says how each "
    "number was measured. It does not explain the differences. For the "
    "headline results and the cause of each difference, see [msoaxon against "
    "the original MATLAB code](https://github.com/JJBalisan/msoaxon/blob/main/"
    "docs/compare-matlab.md), which discusses the run that it names.\n\n"
)


def header(D: dict, run: str = "") -> str:
    """Returns the title, INTRO, and the date, versions and machines."""
    m = next(
        (v for k, v in D.items() if k.startswith("matlab_speed") and v), {}
    )
    p = next(
        (v for k, v in D.items() if k.startswith("python_speed") and v), {}
    )

    def g(x: dict, k: str) -> Any:
        return x.get(k, "not recorded")

    made = f"Run {run} of the `compare-matlab` workflow. " if run else ""
    title = f": run {run}" if run else ""
    return (
        f"# msoaxon against the original MATLAB code{title}\n\n{INTRO}"
        f"{made}MATLAB {g(m, 'matlab')} ({g(m, 'computer')}) on "
        f"{g(m, 'cpu')}. msoaxon {g(p, 'msoaxon')}, "
        f"Python {g(p, 'python')}, numpy {g(p, 'numpy')}, on {g(p, 'cpu')} "
        f"({g(p, 'cores')} cores), {g(p, 'platform')}. MATLAB's products: "
        f"{g(m, 'toolboxes')}. Date of the msoaxon files: {g(p, 'date')}."
        "\n\n"
    )


SECTIONS = (
    ("Summary", summary_section),
    ("Voltage, peaks and differences", voltage_section),
    ("Resting potential and drift", rest_section),
    ("Thresholds, window, rheobase", threshold_section),
    ("Accuracy for the time spent", accuracy_section),
    ("Speed and cost", speed_section),
    ("A larger job, one core and all cores", job_section),
    ("Start-up and peak memory", startup_section),
    ("Where MATLAB does as well or better", better_section),
    ("Size of the two projects", size_section),
)


def build_page(d: pathlib.Path, cj: dict, run: str = "") -> tuple[str, bool]:
    """Returns the page and whether it is complete (no gap, no failure)."""
    D, gaps = validate(d, cj)
    D["gaps"] = gaps  # the sections quote the gaps of the files they use
    out = []
    for title, fn in SECTIONS:
        try:
            text = fn(D, cj)
        except Exception as e:  # noqa: BLE001 - reported on the page, and the run fails
            gaps.append(f"{title}: failed to build ({type(e).__name__}: {e})")
            text = f"Failed to build: {type(e).__name__}: {e}\n\n"
        out.append(f"## {title}\n\n{text}")
    head = header(D, run)
    if gaps:
        head += "**INCOMPLETE.** This run does not hold everything a complete "
        head += "run holds. Gaps:\n\n" + "\n".join(f"- {g}" for g in gaps)
        head += "\n\n"
    return head + CAUSES + "".join(out), not gaps


def main() -> None:
    """Writes the page, and exits with 1 if it is incomplete."""
    cj = json.loads((pathlib.Path(__file__).parent / "cases.json").read_text())
    run = sys.argv[3] if len(sys.argv) > 3 else ""
    page, complete = build_page(pathlib.Path(sys.argv[1]), cj, run)
    # the same bytes on every system, so a page can be compared with one
    out = pathlib.Path(sys.argv[2])
    out.write_text(page, encoding="utf-8", newline="\n")
    if not complete:
        sys.exit("the page is INCOMPLETE: see its gaps")


if __name__ == "__main__":
    main()
