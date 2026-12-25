"""msoaxon against the reference in tests/ on random runs (#28).

    uv run scripts/random_sweep.py --out-dir figures/random_sweep

The golden traces (tests/test_golden.py) hold msoaxon to one tolerance on
chosen runs. This draws runs at random from a fixed seed and holds them to the
same tolerance at the same eight times, against tests/reference and scipy's
solver, for the sentence in PYTHON.md on how far that tolerance carries. Each
run draws a model, stimulus, size (1/4 to 4 times a usual one), input node,
readout node, v0 and membrane or parameter setting, and is compared at the soma
and the readout. Runs that start from an unstable rest (UnstableRestWarning)
are counted apart: scipy's solver can stay on it and msoaxon's leaves it, so
they may differ by any amount.

A run from a stable rest that is past the tolerance is repeated at a solver
tolerance of FINE, where the two must agree: the difference is then the
solvers' steps and the interpolation between them, not the equations. The exit
status is 1 if one does not, or if a run failed.

The draws replace an earlier sweep (12 of 392 runs, at most 2.25 times the
tolerance) whose script was not kept: they are other runs, so the counts do
not compare. The numbers were first measured against exact mode, to which the
reference is identical.
"""

import argparse
import dataclasses
import importlib.util
import json
import pathlib
import sys
import warnings
from typing import Any

import numpy as np

import msoaxon
from msoaxon import Multi, Two, _common, models, synaptic

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))  # for the pool's workers too
import against_reference  # noqa: E402
import test_golden  # noqa: E402

RUNS, SEED = 400, 11
FINE = 1e-12
END = 20.0  # ms
MEMBRANES = (
    None,
    {"rebalance_rest": True},
    {"soma_klt_scale": 0, "ais_klt_scale": 0, "rebalance_rest": True},
    {"soma_klt_scale": 3, "soma_na_vhalf": -77, "rebalance_rest": True},
)
PARAMS = (None, {"gC": 20.0}, {"r1": 8.5, "tau_est": 0.34}, {"gNa2": 40.0})
# stimulus -> (stop [ms], usual size: pA, nS or SynParams.gE)
STIMULI = {
    "step": (10.0, 4000.0),
    "ramp": (5.5, 8500.0),
    "ramp2": (5.5, 8500.0),
    "sine": (7.5, 8500.0),
    "EPSG": (10.0, 100.0),
    "EPSGpair": (5.2, 50.0),
    "Synaptic": (15.0, 1.3e7),
    "SynapticPair": (15.0, 1.3e7),
}


def _checked() -> Any:
    """Loads scripts/checked_run.py."""
    spec = importlib.util.spec_from_file_location(
        "checked_run", REPO / "scripts" / "checked_run.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


checked = _checked()


@dataclasses.dataclass(frozen=True)
class Run:
    """One drawn run."""

    cell: Any
    stimulus: str
    size: float
    input_node: int
    noise: int

    def describe(self) -> str:
        """The settings, for the record."""
        return (
            f"{self.cell}, {self.stimulus} {self.size:.5g} into node "
            f"{self.input_node}, noise seed {self.noise}"
        )


def draw(rng: np.random.Generator) -> Run:
    """Draws one run."""
    multi = bool(rng.integers(2))
    node = int(rng.integers(3, 46) if rng.integers(2) else 3)
    stimulus = str(rng.choice(list(STIMULI)))
    factor = float(2 ** rng.uniform(-2, 2))
    v0 = float(rng.choice([-68.0, -68.0, -65.0, -62.0, -58.0]))
    knob = int(rng.integers(4))
    if multi:
        cell: Any = Multi(v0, node=node, membrane=MEMBRANES[knob])
    else:
        params = PARAMS[knob]
        if node not in (3, 5):  # a Two asks for its axonal Na there (#438)
            params = {"gNa2": 140.0, **(params or {})}
        cell = Two(v0, node=node, params=params)
    return Run(
        cell,
        stimulus,
        STIMULI[stimulus][1] * factor,
        int(rng.choice([1, 1, 3])),
        int(rng.integers(10000)),
    )


def reference_run(cell: Multi | Two, *args: Any, **kw: Any) -> Any:
    """Runs the reference, whose trace is checked as msoaxon's own is."""
    t, x = against_reference.run(cell, *args, **kw)
    return checked.whole(t, x, END, checked.states(cell))


def msoaxon_run(cell: Multi | Two, *args: Any, **kw: Any) -> Any:
    """Runs msoaxon, with its trace checked."""
    return checked.run(cell, *args, **kw)


def compare(run: Run, times: Any, rtol: float, atol: float) -> tuple[bool, Any]:
    """Runs the reference and msoaxon.

    Returns:
        (whether the rest is unstable, the largest difference as a multiple
        of the tolerance, or the error's text if either raised one).
    """
    noisy = run.stimulus.startswith("Synaptic")
    usual = synaptic.SynParams().gE
    syn = synaptic.SynParams(
        random_in=run.noise, gE=run.size if noisy else usual
    )
    amp = 0.0 if noisy else run.size
    readout = run.cell.node - 1 if isinstance(run.cell, Multi) else 1
    traces, unstable = [], False
    of = {"reference": reference_run, "msoaxon": msoaxon_run}
    for name, one in of.items():
        # a cached membrane does not warn of its unstable rest again
        models._membrane.cache_clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", _common.UnstableRestWarning)
            try:
                t, x = one(
                    run.cell,
                    run.stimulus,
                    _common.START,
                    STIMULI[run.stimulus][0],
                    amp,
                    END,
                    syn=syn,
                    input_node=run.input_node,
                )
            except RuntimeError as e:
                return unstable, f"{name}: {e}"
        unstable |= any(
            issubclass(w.category, _common.UnstableRestWarning) for w in caught
        )
        traces.append(
            np.array([np.interp(times, t, x[:, c]) for c in (0, readout)])
        )
    want, got = traces
    return unstable, float((abs(got - want) / (atol + rtol * abs(want))).max())


def _task(task: tuple[Any, ...]) -> tuple[bool, Any]:
    """compare(), for a pool worker."""
    return compare(*task)


def sweep(
    runs: int = RUNS, seed: int = SEED, workers: int | None = None
) -> dict[str, Any]:
    """Draws and compares the runs, over `workers` processes (None: all).

    Returns:
        The counts, the largest difference from a stable rest (a multiple of
        the tolerance), and every run past it with its difference at FINE.
    """
    limits = test_golden.TIMES, *test_golden.TOLERANCE.values()
    rng = np.random.default_rng(seed)
    drawn = [draw(rng) for _ in range(runs)]
    results = msoaxon.map_tasks(
        _task, [(run, *limits) for run in drawn], workers
    )
    found = [(run, *x) for run, x in zip(drawn, results, strict=True)]
    failed = [(r, x) for r, _, x in found if isinstance(x, str)]
    stable = [(r, x) for r, bad, x in found if not bad and isinstance(x, float)]
    past = sorted(
        ((r, x) for r, x in stable if x > 1), key=lambda p: p[1], reverse=True
    )
    return {
        "runs": runs,
        "seed": seed,
        "stable": len(stable),
        "unstable": sum(bad for _, bad, _ in found),
        "failed": [{"run": r.describe(), "error": x} for r, x in failed],
        "worst": max((x for _, x in stable), default=0.0),
        "past": [
            {
                "run": r.describe(),
                "model": type(r.cell).__name__,
                "times_tolerance": x,
                "at_fine": compare(
                    dataclasses.replace(
                        r, cell=dataclasses.replace(r.cell, tol=FINE)
                    ),
                    *limits,
                )[1],
            }
            for r, x in past
        ],
    }


def away_from_rest(call: Any) -> tuple[Any, list[str]]:
    """Returns call()'s result and the texts of its NotAtRestWarnings.

    The sweep draws cells that start away from their rest on purpose, and
    they warn with long texts, many of them different. They are taken out
    here, for one line in their place. A pool hands each text on once, so
    the texts are the distinct warnings, fewer than the cells that warned
    (#440: 18 for the 31 such draws of the default seed). Every other warning
    is issued again as it was, and a filter that makes any warning an
    error still does.
    """
    with warnings.catch_warnings(record=True) as caught:
        result = call()
    texts = []
    for w in caught:
        if issubclass(w.category, _common.NotAtRestWarning):
            texts.append(str(w.message))
        else:
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return result, texts


def main(argv: list[str] | None = None) -> None:
    """Runs the sweep, prints it and saves random_sweep.json.

    Raises:
        SystemExit: 1 if a run failed, or one past the tolerance still
            is at FINE.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/random_sweep")
    ap.add_argument("--runs", type=int, default=RUNS)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--workers", type=int, help="processes (default: all)")
    ap.add_argument("--quick", action="store_true", help="10 runs")
    a = ap.parse_args(argv)
    found, drifting = away_from_rest(
        lambda: sweep(10 if a.quick else a.runs, a.seed, a.workers)
    )
    if drifting:
        print(
            f"{len(drifting)} distinct NotAtRestWarning(s), from cells that "
            f"the sweep draws away from their rest on purpose; the first: "
            f"{drifting[0]}",
            file=sys.stderr,
        )
    print(
        f"{found['runs']} runs, seed {found['seed']}: {found['stable']} from a "
        f"stable rest, {len(found['past'])} of them past the golden tolerance, "
        f"at most {found['worst']:.3g} times; {found['unstable']} from an "
        f"unstable one; {len(found['failed'])} failed"
    )
    stays = False
    for x in found["past"]:
        fine = x["at_fine"]  # or an error's text
        agrees = isinstance(fine, float) and fine <= 1
        stays |= not agrees
        shown = f"{fine:.2g}" if isinstance(fine, float) else fine
        print(
            f"  {x['times_tolerance']:.2f} times, {shown} at {FINE:g}: "
            f"{x['run']}"
        )
    for x in found["failed"]:
        print(f"  failed: {x['run']}: {x['error']}")
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "random_sweep.json").write_text(json.dumps(found, indent=1))
    if stays or found["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
