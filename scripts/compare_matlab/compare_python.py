"""Python side of the msoaxon / MATLAB comparison (issue #329).

    uv run scripts/compare_matlab/compare_python.py results OUT.json \
        [--matlab-results matlab_results.json]

Parts: results (traces, rest, thresholds, rheobase, Synaptic), accuracy
(against a much tighter tolerance) and speed (one round; also one core against
all cores and a fresh process's start-up). Inputs are cases.json, shared with
compare_msoaxon.m. New API names and native mode only; one JSON file per
part, so a part that fails loses nothing else. Three cells are run: multi,
two (as shipped) and two_compat, the 2-CPT cell with TwoCpt.m's own gKHT and
solver tolerance,
which separates a deliberate departure from the solver (see report.py).

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m
(the other MATLAB files: the same address with their name)
"""

import argparse
import dataclasses
import datetime
import json
import os
import pathlib
import platform
import subprocess
import sys
import time
import warnings
from typing import Any

import numpy as np

import msoaxon
from msoaxon import coincidence, synaptic, threshold

warnings.filterwarnings("ignore", message=".*Rust.*")  # the drift note
# Only public names are used. The workflow sets MSOAXON_MODE=native (a version
# without modes ignores it); check_run_clean stops if that run warns of
# anything but the drift note of native mode.
CASES = json.loads((pathlib.Path(__file__).parent / "cases.json").read_text())
T_END, V0, FACTOR = CASES["t_end"], CASES["v0"], CASES["factor"]
DELAYS = [(i - 1) / 25 for i in range(1, CASES["sweep_big"] + 1)]


GKHT_PYTHON_MD = 0.0114  # TwoCpt.m's KHT [nS] as PYTHON.md states it


def cells(node: int, gkht: float, tol: float | None = None) -> dict[str, Any]:
    """The three cells; two_compat has TwoCpt.m's KHT and solver tolerance.

    A `tol` replaces every cell's own solver tolerance.
    """
    cs = {
        "multi": msoaxon.Multi(v0=V0, node=node),
        "two": msoaxon.Two(v0=V0, node=node),
        "two_compat": msoaxon.Two(
            v0=V0, node=node, params={"gKHT": gkht}, tol=1e-6
        ),
    }
    return {
        k: dataclasses.replace(v, tol=tol) if tol else v for k, v in cs.items()
    }


def gkht(matlab: dict | None) -> float:
    """Returns TwoCpt.m's KHT [nS]: MATLAB's own figure when it was saved."""
    return (matlab or {}).get("gkht_two", GKHT_PYTHON_MD)


def simulate(
    cell: Any, c: dict[str, Any], t_end: float = T_END, **kw: Any
) -> tuple[np.ndarray, np.ndarray]:
    """One model run, and nothing else: this is what the speed part times."""
    return msoaxon.run(
        cell, c["stim"], c["start"], c["stop"], c["amp"], t_end, **kw
    )


def as_trace(cell: Any, t: np.ndarray, x: np.ndarray) -> dict:
    """Returns a run's time, soma and axon voltages as lists."""
    col = cell.node - 1 if isinstance(cell, msoaxon.Multi) else 1
    return {
        "t": t.tolist(),
        "soma": x[:, 0].tolist(),
        "axon": x[:, col].tolist(),
    }


def trace(
    cell: Any, c: dict[str, Any], t_end: float = T_END, **kw: Any
) -> dict:
    """Returns one run as lists."""
    return as_trace(cell, *simulate(cell, c, t_end, **kw))


def check_run_clean() -> None:
    """Stops if a run warns of anything but native mode's drift note.

    In a process of its own, so that this process is not warmed up before the
    speed part, which warms both models alike.
    """
    code = (
        "import warnings, msoaxon\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    msoaxon.run(msoaxon.Multi(), 'EPSGpair', 5, 5.1, 60, 20)\n"
        "print('; '.join(str(x.message) for x in w"
        " if x.category.__name__ != 'DriftWarning'))"
    )
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    if out:
        sys.exit(f"the check run warned (is native mode available?): {out}")


def timed(fn: Any, reps: int) -> tuple[list[float], Any]:
    """Returns the wall times of reps calls of fn, and its last result."""
    out, secs = None, []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        secs.append(time.perf_counter() - t0)
    return secs, out


def peak_rss_mb() -> float | None:
    """Returns this process's peak memory [MB], None where unknown."""
    try:
        import resource
    except ImportError:  # Windows
        return None
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 * 1024 if sys.platform == "darwin" else 1024)


def synaptic_run(cell: Any) -> dict:
    """A Synaptic run, on MATLAB's saved noise trace when it is given."""
    syn = msoaxon.SynParams(
        t_end=T_END,
        **{k: CASES["synaptic"][k] for k in ("freq", "gE", "VsynE")},
        random_in=CASES["synaptic"]["randomIn"],
    )
    c = {"stim": "Synaptic", "start": 5, "stop": 15, "amp": 0}
    return trace(cell, c, syn=syn)


def results_body(gk: float, tol: float | None) -> dict:
    """Every result of the part, at the cells' own tolerances or at `tol`."""
    kw = {"tol": tol} if tol else None
    out: dict[str, Any] = {"traces": []}
    for c in CASES["runs"]:
        out["traces"].append(
            {k: trace(v, c) for k, v in cells(c["node"], gk, tol).items()}
        )
    cs = cells(3, gk, tol)
    rest = {"stim": "step", "start": 5, "stop": 15, "amp": 0}
    out["rest"] = {
        k: trace(v, rest, CASES["rest_t_end"]) for k, v in cs.items()
    }
    # BinarySearch.m's own search ported (halving_threshold), and the
    # package's own search (to rel_tol 1e-4)
    m, t = threshold.halving_threshold(
        "EPSGpair",
        CASES["sweep_big"],
        3,
        FACTOR,
        CASES["sweep_max"],
        workers=1,
        model_kw=kw,
    )
    out["halving"] = {"multi": m, "two": t}
    out["search"] = {
        k: coincidence.coincident_threshold_curve(v, DELAYS, workers=1).tolist()
        for k, v in cs.items()
    }
    m, t = threshold.halving_threshold(
        "step", 1, 3, FACTOR, 15000, workers=1, model_kw=kw
    )
    out["rheobase"] = {"multi": m[0], "two": t[0]}
    out["synaptic"] = {k: synaptic_run(v) for k, v in cs.items()}
    return out


def part_results(matlab: dict | None) -> dict:
    """Runs the results part twice: at own tolerances, and at a tight one.

    The change between the two is msoaxon's solver error, which is what
    report.py lets the solver explain. MATLAB's randn cannot be repeated by
    numpy, so the noise trace MATLAB saved is fed in.
    """
    out: dict[str, Any] = {
        "own_noise_used": True,
        "gkht": gkht(matlab),
        "gkht_from_matlab": bool(matlab and "gkht_two" in matlab),
    }
    if matlab and "synaptic" in matlab:
        saved = matlab["synaptic"]
        tt = np.asarray(saved["noise_t"], float)
        gg = np.asarray(saved["noise_g"], float)
        tt.flags.writeable = gg.flags.writeable = False
        # no public way hands in a trace, so the public noise function is
        # replaced: the models read their table through it
        synaptic.synaptic = lambda _syn: (tt, gg)
        out["own_noise_used"] = False
    out["own"] = results_body(gkht(matlab), None)
    out["tight"] = results_body(gkht(matlab), CASES["tight_tol"])
    return out


def part_accuracy(matlab: dict | None) -> dict:
    """Runs the accuracy part: each cell at its own and a tight tolerance."""
    out: dict[str, Any] = {"tight_tol": CASES["tight_tol"], "cases": []}
    for k, c in enumerate(CASES["runs"], 1):
        if not c.get("accuracy"):
            continue
        row: dict[str, Any] = {"case": k}
        for name in ("multi", "two"):
            cell = cells(c["node"], gkht(matlab))[name]
            tight = dataclasses.replace(cell, tol=CASES["tight_tol"])
            row[name] = {}
            for kind, cl in (("default", cell), ("tight", tight)):
                simulate(cl, c)  # untimed warm-up, as MATLAB's
                secs, (t, x) = timed(
                    lambda cl=cl, c=c: simulate(cl, c), CASES["reps"]
                )
                row[name][kind] = {**as_trace(cl, t, x), "seconds": secs}
        out["cases"].append(row)
    return out


def part_speed(matlab: dict | None) -> dict:
    """Runs one round of the speed part."""
    out: dict[str, Any] = {}
    probe = (
        "import time;t0=time.perf_counter();import msoaxon;"
        "t1=time.perf_counter();c=msoaxon.Multi();"
        "msoaxon.run(c,'EPSGpair',5,5.1,60,20);t2=time.perf_counter();"
        "print(t1-t0,t2-t1)"
    )
    res = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
    )
    out["startup"] = {
        "import_s": float(res.stdout.split()[0]),
        "first_run_s": float(res.stdout.split()[1]),
    }
    out["runs"] = []
    # everything untimed comes before the first timed run, as in MATLAB
    cs = cells(3, gkht(matlab))
    for k in ("multi", "two"):  # as MATLAB's first calls
        simulate(cs[k], CASES["runs"][0])
    # the first search of each kind, as MATLAB's BinarySearch call
    threshold.halving_threshold(
        "EPSGpair", 1, 3, FACTOR, CASES["sweep_max"], workers=1
    )
    coincidence.coincident_threshold_curve(cs["multi"], DELAYS[:1], workers=1)
    for c in CASES["runs"]:
        at = cells(c["node"], gkht(matlab))
        out["runs"].append(
            {
                k: timed(
                    lambda k=k, c=c, at=at: simulate(at[k], c), CASES["reps"]
                )[0]
                for k in ("multi", "two")
            }
        )
    for n in (CASES["sweep_small"], CASES["sweep_big"]):
        for workers, label in ((1, "1"), (None, "all")):
            sec, _ = timed(
                lambda n=n, w=workers: threshold.halving_threshold(
                    "EPSGpair", n, 3, FACTOR, CASES["sweep_max"], workers=w
                ),
                1,
            )
            out[f"halving{n}_{label}"] = sec[0]
    for workers, label in ((1, "1"), (None, "all")):

        def own(w: int | None = workers) -> None:
            for k in ("multi", "two"):
                coincidence.coincident_threshold_curve(cs[k], DELAYS, workers=w)

        out[f"search{len(DELAYS)}_{label}"] = timed(own, 1)[0][0]
    out["cores"] = os.cpu_count()
    return out


def main() -> None:
    """Runs one part and writes its JSON file."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("part", choices=("results", "accuracy", "speed"))
    ap.add_argument("out")
    ap.add_argument(
        "--matlab-results",
        help="MATLAB's results part: its "
        "noise trace and TwoCpt.m's gKHT (else PYTHON.md's)",
    )
    ap.add_argument("--round", type=int, default=1)
    a = ap.parse_args()
    t0 = time.perf_counter()
    mat = None
    if a.matlab_results and pathlib.Path(a.matlab_results).exists():
        mat = json.loads(pathlib.Path(a.matlab_results).read_text())
    check_run_clean()
    body = {
        "results": lambda: part_results(mat),
        "accuracy": lambda: part_accuracy(mat),
        "speed": lambda: part_speed(mat),
    }[a.part]()
    cpu = ""
    if pathlib.Path("/proc/cpuinfo").exists():
        lines = pathlib.Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next(
            (
                x.split(":", 1)[1].strip()
                for x in lines
                if x.startswith("model name")
            ),
            "",
        )
    body.update(
        part=a.part,
        round=a.round,
        msoaxon=msoaxon.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        platform=platform.platform(),
        cpu=cpu or platform.processor(),
        cores=os.cpu_count(),
        peak_rss_mb=peak_rss_mb(),
        date=datetime.date.today().isoformat(),
        part_seconds=time.perf_counter() - t0,
    )
    pathlib.Path(a.out).write_text(json.dumps(body))
    print(f"{a.part}: done in {body['part_seconds']:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
