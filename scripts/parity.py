"""Writes the #28 port's parity reference fixtures, with provenance (PR 2).

    uv run scripts/parity.py --out tests/parity_fixtures.json

P1's reference is the model in tests/reference with scipy's solver (#321). P2
to P4 are searches of the package, so they come from its mode="exact"
(docs/design/rust-port.md, section 3). They stay as committed: once exact mode
is gone nothing can make them again. The P1 now committed came from exact mode
as well; tests/test_golden.py holds the reference to it. The fixtures are
generated only by the "parity fixtures"
workflow_dispatch job (.github/workflows/parity-fixtures.yml) on ubuntu-24.04
with Python 3.13 and the uv.lock set, then committed from its artifact (Q4).
Never commit a file this wrote on a laptop: the provenance says where it ran.

What it records, per check of the plan's section 3:

- P1: every golden case (tests/test_golden.py's sample, both models,
  dendrite trees included);
- P2: the 20 searches of scripts/benchmark_search.py at rel_tol 1e-4, the
  two-compartment model at a solver tolerance of 1e-11;
- P3a-f: the published numbers named in the plan (rheobase, at 10 mV and
  at 50% of the spike height; coincident thresholds; 3% windows; spike
  amplitudes; the passive step, at a solver tolerance of 1e-11). P3g's
  reference is publish_tables.py's own native run, so it is not here;
- P4: the 28 jpg-grid halving outputs (tests/test_coverage.py's JPG_GRID).

Each check has its own provenance (fixtures["provenance"][check]): the
commit, its tree and whether it was clean, the command, the runner image
(GitHub's ImageOS and ImageVersion), the GitHub run, event, ref and sha
(GITHUB_EVENT_NAME, GITHUB_REF, GITHUB_SHA; null off Actions), the
platform, the Python, numpy and scipy versions and the check's wall time.
--only runs a subset: it replaces those checks and their provenance and
keeps the other checks already in --out, each with the provenance of the
run that made it.

P2 here covers only the values of benchmark_search.py's 20 searches (rel
2e-4). Its other half, "0 flipped spike decisions", stays with
`uv run python scripts/benchmark_search.py --check`, which this harness
does not run.
"""

import argparse
import contextlib
import datetime
import importlib.metadata
import json
import os
import pathlib
import platform
import runpy
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from types import ModuleType
from typing import Any

import msoaxon

REPO = pathlib.Path(__file__).resolve().parents[1]
MODE = "exact"
# the cells of the published tables
CELLS = {
    "multi": msoaxon.Multi(),
    "two": msoaxon.Two(),
    "goldwyn": msoaxon.Two(
        -58.0, params={"r1": 8.5, "tau_est": 0.34, "gKHT": 0.0}
    ),
}
MYOGA_TAU = (0.1, 0.3)  # [ms]; the model EPSG is synaptic.EPSG_TAU
MARGIN = 0.03  # the 3% window
MULTIPLES = (1.5, 2.0, 3.0)  # spike amplitude at these x rheobase
# P3f's solver tolerance: at multi.RTOL's 1e-8, rin_peak's error is 2.6e-4
# (exact) and 1.4e-3 (native); at 1e-11 both give 4.7633 MOhm (#181)
P3F_TOL = 1e-11
# P2's two-compartment solver tolerance: at two.RTOL's 1e-8, native's steps
# miss BinarySearch.m sine's grazing 30 mV crossing that exact's catch, one
# halving step (11563.11 against 11559.45 pA); at 1e-11 both give 11559.45
P2_TWO_TOL = 1e-11


def git(*args: str) -> str:
    """Returns the output of a git command in the repo, stripped."""
    # git from PATH, with fixed arguments: not untrusted input
    return subprocess.run(  # noqa: S603
        ["git", *args],  # noqa: S607
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _tests_module(name: str) -> dict[str, Any]:
    """Runs a tests/ module as a script and returns its globals."""
    sys.path.insert(0, str(REPO / "tests"))
    return runpy.run_path(str(REPO / "tests" / f"{name}.py"))


def p1() -> dict[str, Any]:
    """P1: the golden cases, by the reference in tests/reference."""
    golden = _tests_module("test_golden")
    return {
        n: golden["sample"](n, "reference") for n in sorted(golden["CASES"])
    }


@contextlib.contextmanager
def solver_tol(model: ModuleType, tol: float) -> Iterator[None]:
    """Runs a model module at rtol = atol tol, restoring its own after."""
    saved = model.RTOL, model.ATOL
    model.RTOL = model.ATOL = tol
    try:
        yield
    finally:
        model.RTOL, model.ATOL = saved


def p2() -> dict[str, Any]:
    """P2: benchmark_search.py's searches, two at P2_TWO_TOL (#181)."""
    from msoaxon import two

    bench = runpy.run_path(str(REPO / "scripts" / "benchmark_search.py"))
    with solver_tol(two, P2_TWO_TOL):
        return {
            name: bench["as_list"](search(1e-4))
            for name, _, search in bench["cases"]()
        }


def p3() -> dict[str, Any]:
    """P3a-f: the published numbers."""
    from msoaxon import coincidence, somatic, synaptic

    half = coincidence.Relative(0.5)
    out: dict[str, Any] = {}
    for name, cell in CELLS.items():
        for crit, c in (("10mV", coincidence.FACTOR), ("50pc", half)):
            out[f"P3c/{name}/{crit}"] = coincidence.coincident_threshold(
                cell, 0.0, criterion=c
            )
            # P3a at 10 mV, P3b at 50% of the spike height
            key = "P3a" if crit == "10mV" else "P3b"
            out[f"{key}/{name}"] = somatic.rheobase_current(cell, criterion=c)
        for ep, tau in (("model", synaptic.EPSG_TAU), ("myoga", MYOGA_TAU)):
            window = coincidence.coincidence_window(cell, MARGIN, epsg_tau=tau)
            out[f"P3d/{name}/{ep}_us"] = 1000.0 * window.width
    for name in ("multi", "two"):
        rb = out[f"P3a/{name}"]
        for k in MULTIPLES:
            amp = somatic.ap_amplitude(CELLS[name], k * rb)
            out[f"P3e/{name}/{k}x"] = None if amp is None else amp.amplitude
    return out | p3f()


def p3f() -> dict[str, Any]:
    """P3f: the passive step, at rtol = atol P3F_TOL (JJ, 7 Dec, #181)."""
    from msoaxon import measure

    step = measure.passive_response(msoaxon.Multi(tol=P3F_TOL))
    return {"P3f/rin_peak": step.rin_peak, "P3f/tau": step.tau}


def p4() -> dict[str, Any]:
    """P4: the jpg-grid halving outputs, in units of the grid step Q."""
    from msoaxon import threshold

    cov = _tests_module("test_coverage")
    graphs = runpy.run_path(
        str(REPO / "scripts" / "making_threshold_graphs.py")
    )
    _, kw = graphs["epsgpair_grid"](jpg_grid=True)
    _, factor, max_I, *_ = graphs["SWEEPS"]["EPSGpair"]
    out = {}
    for node in (3, 5):
        n = sum(r[0] == node for r in cov["JPG_GRID"]) // 2
        multi, two = threshold.halving_threshold(
            "EPSGpair", n, node, factor, max_I, workers=4, **kw
        )
        for model, values in (("multi", multi), ("two", two)):
            for i, v in enumerate(values, start=1):
                d = round(
                    threshold.sweep_x("EPSGpair", i, kw["epsg_pair_dt"]), 1
                )
                out[f"{node}/{model}/{d}"] = v / cov["Q"]
    return out


CHECKS: dict[str, Callable[[], dict[str, Any]]] = {
    "P1": p1,
    "P2": p2,
    "P3": p3,
    "P4": p4,
}


def provenance(argv: list[str]) -> dict[str, Any]:
    """Where and how this run happened."""
    versions = {
        "msoaxon": msoaxon.__version__,
        **{p: importlib.metadata.version(p) for p in ("numpy", "scipy")},
    }
    return {
        "commit": git("rev-parse", "HEAD"),
        "tree": git("rev-parse", "HEAD^{tree}"),
        "tree_clean": git("status", "--porcelain") == "",
        "command": " ".join(["uv run scripts/parity.py", *argv]),
        "runner_image": {
            k: os.environ.get(k)
            for k in ("ImageOS", "ImageVersion", "RUNNER_OS", "RUNNER_ARCH")
        },
        "github_run": os.environ.get("GITHUB_RUN_ID"),
        # a pull_request run checks out a merge ref, not main
        "github": {
            k: os.environ.get(k)
            for k in ("GITHUB_EVENT_NAME", "GITHUB_REF", "GITHUB_SHA")
        },
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": versions,
        "started_utc": datetime.datetime.now(datetime.UTC).isoformat(
            timespec="seconds"
        ),
    }


def main(argv: list[str] | None = None) -> None:
    """Parses the command line, runs the checks and writes the fixtures.

    Args:
        argv: The arguments, or None for sys.argv[1:].
    """
    argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out", default="tests/parity_fixtures.json")
    ap.add_argument("--only", nargs="+", choices=tuple(CHECKS))
    a = ap.parse_args(argv)
    # read on every run, and inherited by pool workers
    os.environ["MSOAXON_MODE"] = MODE
    out = pathlib.Path(a.out).resolve()
    fixtures = json.loads(out.read_text()) if out.exists() else {}
    # per check: --only replaces only the provenance of what it reruns
    provs = fixtures.setdefault("provenance", {})
    if "commit" in provs:  # one provenance for every check, as PR 2 began
        walls = provs.get("wall_time_s") or {}
        provs = fixtures["provenance"] = {
            k: {**provs, "wall_time_s": walls.get(k)}
            for k in fixtures
            if k != "provenance"
        }
    prov = provenance(argv)
    for name in a.only or tuple(CHECKS):
        t0 = time.perf_counter()
        fixtures[name] = CHECKS[name]()
        wall = round(time.perf_counter() - t0, 1)
        mode = "reference" if name == "P1" else MODE
        provs[name] = {**prov, "mode": mode, "wall_time_s": wall}
        print(f"{name}: {wall} s", flush=True)
        out.write_text(json.dumps(fixtures, indent=1) + "\n")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
