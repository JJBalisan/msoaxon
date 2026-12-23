"""Benchmark the threshold searches: simulation runs, simulated time, wall time, error.

    uv run scripts/benchmark_search.py                    # with the settled stop
    uv run scripts/benchmark_search.py --no-settled-stop  # every non-spiking run to t_end
    uv run scripts/benchmark_search.py --check            # also run each yes/no without the stop

Runs a fixed set of searches serially in this process, each of them twice.
The first pass is the search as msoaxon makes it, whole in Rust
(_dispatch.search): its wall time is the one printed. No run of it comes back
to Python, so it cannot be counted. The second pass makes the same search from
Python, one simulation at a time through _dispatch._run, and gives the printed
runs and simulated time. They are that pass's: the script checks that it
returns the first pass's value, and says so where it does not.

Each value is compared with a reference computed at rel_tol 1e-7 without the
settled stop (cached in figures/benchmark/reference.json; --reference
recomputes it), so methods that change results can be compared with methods
that don't. --check makes every spikes() call of the second pass run with and
without the settled stop, and counts the decisions that differ (0 for these
searches); response() calls, which the EPSG-pair searches use, are compared on
the spiked flag only. This script runs with the settled stop unless
--no-settled-stop is given (msoaxon itself has it off by default, #363).
--check with --no-settled-stop is refused: both runs of a decision would be
without the stop, and nothing would be compared.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/BinarySearch.m
(the other MATLAB files: the same address with their name)
"""  # noqa: E501 (printed verbatim as --help)

import argparse
import collections
import json
import pathlib
import time
from collections.abc import Callable
from typing import Any

from msoaxon import (
    _dispatch,
    _solve,
    coincidence,
    models,
    multi,
    somatic,
    threshold as threshold_mod,
    two,
)

D = multi.with_dendrites()
MID_L, MID_M = int(D.lateral[2]), int(D.medial[2])


def cell(model: str, **kw: Any) -> models.Multi | models.Two:
    """A model object at its module's RTOL as it is now.

    Built per search, not once, so that a caller who tightens multi.RTOL or
    two.RTOL (scripts/parity.py's P2) reaches these searches as it does
    halving_threshold's.
    """
    if model == "two":
        return models.Two(tol=two.RTOL, **kw)
    return models.Multi(tol=multi.RTOL, **kw)


def cases() -> list[tuple[str, str, Callable[[float], Any]]]:
    """Returns the benchmark's searches.

    Returns:
        A list of (name, stimulus, search), where search(rel_tol) runs
        the search and returns its value(s). rel_tol is ignored by the
        BinarySearch.m port, which has its own fixed grid.
    """
    out = []
    for model in ("multi", "two"):
        for d in (0.0, 0.1, 0.3, 0.6, 1.0):
            out.append(
                (
                    f"EPSG pair {model}, delay {d}",
                    "EPSGpair",
                    lambda tol, m=model, d=d: coincidence.coincident_threshold(
                        cell(m), d, rel_tol=tol
                    ),
                )
            )
    for d in (0.0, 0.3):
        out.append(
            (
                f"EPSG bilateral dendrites, delay {d}",
                "EPSGbilateral",
                lambda tol, d=d: coincidence.coincident_threshold(
                    cell("multi", morph=D),
                    d,
                    rel_tol=tol,
                    input_node=MID_L,
                    input_node2=MID_M,
                ),
            )
        )
    dtx = {"soma_klt_scale": 0, "ais_klt_scale": 0, "rebalance_rest": True}
    for label, model, kw in (
        ("multi", "multi", {}),
        ("two", "two", {}),
        ("multi, KLT blocked", "multi", {"membrane": dtx}),
    ):
        out.append(
            (
                f"rheobase {label}",
                "step (100 ms)",
                lambda tol, m=model, kw=kw: somatic.rheobase_current(
                    cell(m, **kw), rel_tol=tol
                ),
            )
        )
    for stim, n, factor, max_I, kw in (
        ("EPSGpair", 3, 10, 150, {"epsg_pair_dt": 0.1}),
        ("step", 1, 30, 15000, {}),
        ("sine", 1, 30, 15000, {}),
        ("ramp", 2, 30, 15000, {}),
        ("EPSG", 1, 30, 15000, {}),
    ):
        out.append(
            (
                f"BinarySearch.m {stim}",
                stim,
                lambda _tol, s=stim, n=n, f=factor, M=max_I, kw=kw: (
                    threshold_mod.halving_threshold(
                        s, n, 3, f, M, workers=1, rounded=False, **kw
                    )
                ),
            )
        )
    return out


def instrument(stats: dict[str, float], check: bool) -> None:
    """Count runs and simulated time; with check, compare both stop settings.

    A search that runs whole in Rust makes no run that can be counted. While
    stats["from_python"] is set, the searches are made from Python instead,
    run by run, and counted. It starts set with check and clear without.
    """
    run = _dispatch._run
    spikes = _dispatch.spikes
    response = _dispatch.response
    whole = _dispatch.search
    stats.setdefault("from_python", float(check))

    def counted(*a: Any, **kw: Any) -> Any:
        out = run(*a, **kw)  # (t, x), a _solve.Decision or a Search
        # a whole search in Rust, whose runs are not seen, or None, where
        # only the cell was checked before a search from Python (#280)
        if out is None or callable(out):
            return out
        stats["runs"] += 1
        decided = isinstance(out, _solve.Decision)
        stats["sim_ms"] += out.t_last if decided else out[0][-1]
        return out

    def checked(*a: Any, **kw: Any) -> bool:
        answer = spikes(*a, **kw)
        if check:
            saved, _dispatch.STOP_WHEN_SETTLED = (
                _dispatch.STOP_WHEN_SETTLED,
                False,
            )
            n, ms = stats["runs"], stats["sim_ms"]
            stats["decisions"] += 1
            if spikes(*a, **kw) != answer:
                stats["mismatches"] += 1
            stats["runs"], stats["sim_ms"] = (
                n,
                ms,
            )  # the check's runs don't count
            _dispatch.STOP_WHEN_SETTLED = saved
        return answer

    def checked_response(*a: object, **kw: object) -> tuple[bool, float]:
        """response() for the EPSG-pair searches; checks the spiked flag.

        The peak is not compared: the searches bracket on the yes/no and use
        the peak only as an interpolation hint.
        """
        answer = response(*a, **kw)
        if check:
            saved = _dispatch.STOP_WHEN_SETTLED
            _dispatch.STOP_WHEN_SETTLED = False
            n, ms = stats["runs"], stats["sim_ms"]
            stats["decisions"] += 1
            try:
                if response(*a, **kw)[0] != answer[0]:
                    stats["mismatches"] += 1
            finally:
                stats["runs"], stats["sim_ms"] = n, ms
                _dispatch.STOP_WHEN_SETTLED = saved
        return answer

    def search(*a: Any, **kw: Any) -> Any:
        """No whole search on the counting pass: the caller makes the runs."""
        return None if stats["from_python"] else whole(*a, **kw)

    # the analysis modules call these through _dispatch, so replacing them
    # there covers every search; response() calls _run, not spikes()
    _dispatch.search = search
    _dispatch._run = counted
    _dispatch.spikes = checked
    _dispatch.response = checked_response


def as_list(v: float | tuple[list[float], list[float]]) -> list[float]:
    """Flattens a search result (one value or a (multi, two) pair)."""
    return [float(x) for x in (v[0] + v[1] if isinstance(v, tuple) else [v])]


def main() -> None:
    """Parses the command line and runs the benchmark and saves its JSON."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--no-settled-stop",
        action="store_true",
        help="run non-spiking runs to t_end",
    )
    ap.add_argument(
        "--check",
        action="store_true",
        help="run every yes/no with and without the settled stop "
        "(not with --no-settled-stop)",
    )
    ap.add_argument("--rel-tol", type=float, default=1e-4)
    ap.add_argument(
        "--reference",
        action="store_true",
        help="recompute the reference values",
    )
    ap.add_argument("--out", default="figures/benchmark")
    a = ap.parse_args()
    if a.check and a.no_settled_stop:
        ap.error(
            "--check compares each decision with and without the settled "
            "stop. With --no-settled-stop both runs would be without it "
            "and nothing would be compared: give one of the two."
        )
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ref_path = out / "reference.json"
    todo = cases()

    if a.reference or not ref_path.exists():
        _dispatch.STOP_WHEN_SETTLED = False
        ref = {}
        for name, _, search in todo:
            ref[name] = as_list(search(1e-7))
            print(f"reference {name}: {ref[name]}", flush=True)
        ref_path.write_text(json.dumps(ref, indent=1))
    ref = json.loads(ref_path.read_text())

    _dispatch.STOP_WHEN_SETTLED = not a.no_settled_stop
    stats = collections.defaultdict(float)
    instrument(stats, a.check)
    rows, by_stim = (
        [],
        collections.defaultdict(lambda: collections.defaultdict(float)),
    )
    differ = []
    for name, stim, search in todo:
        stats["from_python"] = 0.0  # as msoaxon makes it: timed, not counted
        t0 = time.perf_counter()
        value = as_list(search(a.rel_tol))
        wall = time.perf_counter() - t0
        stats["from_python"] = 1.0  # the same search run by run: counted
        before = dict(stats)
        if as_list(search(a.rel_tol)) != value:
            differ.append(name)
        err = max(
            abs(v - r) / abs(r)
            for v, r in zip(value, ref[name], strict=False)
            if r not in (0, float("inf"))
        )
        row = {
            "case": name,
            "stimulus": stim,
            "runs": int(stats["runs"] - before.get("runs", 0)),
            "sim_ms": stats["sim_ms"] - before.get("sim_ms", 0),
            "wall_s": wall,
            "counted_pass_same_value": name not in differ,
            "max_rel_err": err,
            "mismatches": int(
                stats["mismatches"] - before.get("mismatches", 0)
            ),
            "decisions": int(stats["decisions"] - before.get("decisions", 0)),
        }
        rows.append(row)
        for k in ("runs", "sim_ms", "wall_s", "mismatches", "decisions"):
            by_stim[stim][k] += row[k]
        print(
            f"{name:38s} runs {row['runs']:4d}  sim {row['sim_ms']:8.1f} ms  "
            f"wall {wall:6.2f} s  "
            f"err {err:.1e}"
            + (f"  mismatches {row['mismatches']}" if a.check else ""),
            flush=True,
        )

    print("\nby stimulus:")
    for stim, s in by_stim.items():
        print(
            f"  {stim:15s} runs {int(s['runs']):4d}  "
            f"sim {s['sim_ms']:9.1f} ms  wall {s['wall_s']:7.2f} s"
            + (f"  mismatches {int(s['mismatches'])}" if a.check else "")
        )
    total = {
        k: sum(r[k] for r in rows)
        for k in ("runs", "sim_ms", "wall_s", "mismatches", "decisions")
    }
    print(
        f"  {'total':15s} runs {total['runs']:4d}  "
        f"sim {total['sim_ms']:9.1f} ms  "
        f"wall {total['wall_s']:7.2f} s"
        + (
            f"  mismatches {total['mismatches']} of "
            f"{total['decisions']} decisions"
            if a.check
            else ""
        )
    )
    print(
        "wall: the search as msoaxon makes it, whole in Rust. runs and sim: "
        "the same search made from Python, which "
        + (
            f"returned another value for: {', '.join(differ)}"
            if differ
            else "returned the same value each time"
        )
    )
    method = "full runs" if a.no_settled_stop else "settled stop"
    tag = method.replace(" ", "-") + f"_tol{a.rel_tol:g}"
    (out / f"{tag}.json").write_text(
        json.dumps(
            {
                "method": method,
                "rel_tol": a.rel_tol,
                "counted": "runs and sim_ms are of a second pass from "
                "Python; wall_s is of the search whole in Rust",
                "rows": rows,
                "total": total,
            },
            indent=1,
        )
    )
    print(f"saved {out / (tag + '.json')}")


if __name__ == "__main__":
    main()
