"""What remains between the tight runs of the comparison, and why (#329).

    uv run scripts/compare_matlab/residuals.py RESULTS_DIR OUT.md [RUN_ID]

Reads MATLAB's tight runs from a run's files (matlab_results.json and
matlab_accuracy.json; python_results.json for msoaxon's own runs on the
run's machine) and runs msoaxon again beside them. It needs no MATLAB.
Two questions that report.py's page leaves open are answered:

1. The two-compartment model with TwoCpt.m's gKHT still differs from MATLAB
   at a tight tolerance. TwoCptODE.m keeps KHT's current at rest; two.py
   subtracts it and takes KHT's resting conductance off the leak, so that
   rest stays at v0 (docs/validation.md). Here TwoCptODE.m's way is put back
   in memory, in the parameters the model is run with, and the runs are
   compared again.
2. The Synaptic runs differ at the tight tolerance by more than the other
   inputs. Here msoaxon runs at that tolerance and at two tighter ones.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCptODE.m
"""

import dataclasses
import datetime
import json
import pathlib
import platform
import sys
from collections.abc import Callable
from typing import Any

import compare_python as cp
import numpy as np
import report

import msoaxon
from msoaxon import synaptic, two

TIGHT = cp.CASES["tight_tol"]
FINER = (TIGHT, TIGHT / 10, TIGHT / 100)
REST = {"stim": "step", "start": 5, "stop": 15, "amp": 0}
SHIPPED = two.get_params
# The page's first paragraph. It is the same for every run, so it states no
# result.
INTRO = (
    "This page looks at what still differs when both codes run at a tight "
    "tolerance and the two-compartment model has the `gKHT` of `TwoCpt.m`. "
    "The first table puts MATLAB's treatment of resting KHT back into "
    "msoaxon's two-compartment model. The second runs the synaptic noise "
    "input at tighter solver tolerances. For what the results mean, see "
    "[msoaxon against the original MATLAB "
    "code](compare-matlab.md#every-difference-and-its-cause).\n\n"
)


def matlab_way(*args: Any, **kw: Any) -> Any:
    """two.get_params with KHT at rest as TwoCptODE.m has it.

    The resting KHT current is not subtracted, and the leak keeps the
    conductance that two.py takes off it for KHT.
    """
    p = SHIPPED(*args, **kw)
    open_g = p.IKHT0 / (p.Vrest - p.VK)  # gKHT times its open fraction at rest
    return dataclasses.replace(p, IKHT0=0.0, glk1=p.glk1 + open_g)


def with_params(fn: Callable, body: Callable[[], Any]) -> Any:
    """Runs `body` with two.get_params replaced by `fn`."""
    two.get_params = fn
    try:
        return body()
    finally:
        two.get_params = SHIPPED


def compat(node: int, gkht: float, tol: float) -> Any:
    """The two-compartment cell with TwoCpt.m's gKHT at a tolerance."""
    return msoaxon.Two(v0=cp.V0, node=node, params={"gKHT": gkht}, tol=tol)


def drift(tr: dict) -> float:
    """Returns the soma's voltage at the end minus at the start [mV]."""
    return tr["soma"][-1] - tr["soma"][0]


def rest_and_inputs(mr: dict, ma: dict) -> str:
    """Returns the table of the two-compartment runs, both ways."""
    g = mr["gkht_two"]
    by_id = {int(c["case"]): c for c in ma["cases"]}
    rows, drifts = [], {}
    work = [("rest", 3, REST, cp.CASES["rest_t_end"], report.REST_KNOTS)]
    work += [
        (report.label_of(k, c), c["node"], c, cp.T_END, report.knots_of(c))
        for k, c in enumerate(cp.CASES["runs"])
        if k + 1 in by_id
    ]
    for n, (label, node, case, end, knots) in enumerate(work):
        ref = ma["tight_rest"] if n == 0 else by_id[n]
        ref = ref["two"] if n == 0 else ref["two"]["tight"]
        row = [label]
        for name, fn in (("shipped", SHIPPED), ("matlab", matlab_way)):
            cell = compat(node, g, TIGHT)
            tr = with_params(
                fn, lambda c=cell, k=case, e=end: cp.trace(c, k, e)
            )
            row.append(f"{report.max_diff(ref, tr, knots):.4g}")
            if n == 0:
                drifts[name] = drift(tr)
                drifts["ref"] = drift(ref)
        rows.append(row)
    if drifts["matlab"] == drifts["shipped"]:
        raise SystemExit("TwoCptODE.m's resting KHT was not put in: no change")
    head = ["run", "msoaxon as shipped", "with TwoCptODE.m's resting KHT"]
    return (
        "Largest difference [mV] from MATLAB's tight run, soma or axon, of "
        f"msoaxon's two-compartment model with TwoCpt.m's gKHT ({g:.4g} nS) "
        f"at a tolerance of {TIGHT:g}. As shipped, two.py subtracts KHT's "
        "current at rest and takes its resting conductance off the leak; "
        "TwoCptODE.m does neither. In the last column TwoCptODE.m's way is "
        "put back, in memory.\n\n"
        + report.table(head, rows)
        + "The soma's voltage at the end of the rest run minus at its start: "
        f"MATLAB's tight run {drifts['ref']:.6g} mV; msoaxon as shipped "
        f"{drifts['shipped']:.6g} mV; msoaxon with TwoCptODE.m's resting KHT "
        f"{drifts['matlab']:.6g} mV.\n\n"
    )


def synaptic_runs(mr: dict, ma: dict, pr: dict) -> str:
    """Returns the table of the Synaptic runs at tighter tolerances.

    And how far this machine's runs at the tight tolerance are from the
    run's own (python_results.json), which were made on its machine.
    """
    saved = mr["synaptic"]
    tt = np.asarray(saved["noise_t"], float)
    gg = np.asarray(saved["noise_g"], float)
    synaptic.synaptic = lambda _syn: (tt, gg)  # as compare_python.py does
    node, g = cp.CASES["synaptic"]["node"], mr["gkht_two"]
    kinds = (
        ("45 compartments", "multi", SHIPPED, lambda tol: msoaxon.Multi(
            v0=cp.V0, node=node, tol=tol)),
        ("two compartments, TwoCpt.m's gKHT", "two", SHIPPED,
         lambda tol: compat(node, g, tol)),
        ("two compartments, TwoCpt.m's gKHT and TwoCptODE.m's resting KHT",
         "two", matlab_way, lambda tol: compat(node, g, tol)),
    )  # fmt: skip
    rows, there = [], []
    for label, model, fn, make in kinds:
        ref = ma["tight_synaptic"][model]
        runs = [
            with_params(fn, lambda t=tol, m=make: cp.synaptic_run(m(t)))
            for tol in FINER
        ]
        gaps = [report.max_diff(ref, r, report.REST_KNOTS) for r in runs]
        if fn is SHIPPED:  # the run has these two, at the same tolerance
            key = "multi" if model == "multi" else "two_compat"
            theirs = pr["tight"]["synaptic"][key]
            there.append(report.max_diff(theirs, runs[0], report.REST_KNOTS))
        own = [report.max_diff(runs[-1], r, report.REST_KNOTS) for r in runs]
        rows.append([label, "from MATLAB's tight run", *report.fmt(*gaps)])
        rows.append(
            [label, f"from msoaxon at {FINER[-1]:g}", *report.fmt(*own)]
        )
    head = ["model", "largest difference [mV]"]
    head += [f"msoaxon at {tol:g}" for tol in FINER]
    return (
        "The Synaptic run on MATLAB's saved noise trace. MATLAB's tight run "
        f"is at {TIGHT:g} throughout (the artifact has no tighter one); "
        "msoaxon runs at that tolerance and at two tighter ones. The second "
        "row of each model is msoaxon's own change from its tightest run: "
        "its solver's error at that tolerance.\n\n"
        + report.table(head, rows)
        + f"This machine against the run's: msoaxon's runs at {TIGHT:g} made "
        "here differ from msoaxon's own runs in the run's files, made on "
        f"its machine, by {there[0]:.4g} mV (45 compartments) and "
        f"{there[1]:.4g} mV (two compartments, TwoCpt.m's gKHT).\n\n"
    )


def main() -> None:
    """Writes the page."""
    src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    run = sys.argv[3] if len(sys.argv) > 3 else ""
    mr = json.loads((src / "matlab_results.json").read_text())
    ma = json.loads((src / "matlab_accuracy.json").read_text())
    pr = json.loads((src / "python_results.json").read_text())
    if ma["tight_tol"] != TIGHT:
        raise SystemExit("the run's tight tolerance is not cases.json's")
    title = f": run {run}" if run else ""
    of = f" of run {run} of the `compare-matlab` workflow" if run else ""
    page = (
        f"# What remains between the tight runs{title}\n\n{INTRO}"
        "Written by `scripts/compare_matlab/residuals.py` from MATLAB's "
        f"tight runs in the files{of}. msoaxon's runs on this page were "
        f"made again for it, on another machine than the run's: msoaxon "
        f"{msoaxon.__version__}, Python {platform.python_version()}, numpy "
        f"{np.__version__}, {platform.system()} {platform.machine()}, on "
        f"{datetime.date.today().isoformat()}. On another processor the "
        "last digits may change. A run is read between its points by "
        "splines, as on the run's page.\n\n"
        "## The two-compartment model with TwoCpt.m's gKHT\n\n"
        + rest_and_inputs(mr, ma)
        + "## Synaptic at tighter tolerances\n\n"
        + synaptic_runs(mr, ma, pr)
    )
    out.write_text(page, encoding="utf-8", newline="\n")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
