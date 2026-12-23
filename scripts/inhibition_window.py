"""Inhibition and the coincidence window (#77): width, centre vs dt_inh.

    uv run scripts/inhibition_window.py --out-dir figures/inhibition

    uv run scripts/inhibition_window.py --g-inh 60    # Myoga et al's IPSG

An IPSG (rise 0.28 ms, decay 1.5 ms, reversal -80 mV, 40 nS by default) is
timed `dt_inh` ms after the first EPSG of a pair; the second EPSG is `delay`
after it, so the window is measured on a signed delay
(coincidence.coincidence_window_edges) with Myoga et al 2014's EPSG (decay
0.3 ms) at 3% above the lowest threshold over delay. For each dt_inh the table
gives the window's width and centre (standing in for the optimum Myoga et al
found shifting), for

- the 45-compartment model with KLT present (the default membrane);
- the same with the rest balanced (membrane(rebalance_rest=True)), the
  control for the next column;
- the same with KLT replaced by an equal leak at rest
  (membrane(klt_to_leak="chord"): the KLT conductance at the resting
  potential, with its gating at steady state, added to the leak), which
  removes the Kv1 history effect Roberts et al 2013 invoke while keeping
  the chord conductance at rest (the slope conductance, KLT's voltage
  dependence, is what goes);
- the two-compartment model of TwoCpt.m, KLT present;
- the same with KLT replaced by an equal leak (two_cpt(klt_to_leak=
  "chord"), the same substitution in both compartments).

The second block holds the excitation at 3% above the threshold *without*
inhibition, as a fixed-size input would be: where the IPSG stops that input
spiking altogether there is no window.

Targets: Myoga et al 2014 (slice recordings under conductance clamp; their
model has KLT, and a passive KLT barely changed its shift): AP-probability
half-width 208 us with inhibition at -0.2 ms against 221 us without; optimum
shifted -73 us with inhibition lagging by 0.1 ms and +41 us leading by 0.6 ms.
Roberts et al 2013, Franken et al 2015 and Casarez et al 2026: narrowing without
a shift of the centre. In vivo IPSG kinetics are not in the literature: the
kinetics here are slice values.

Myoga et al's own IPSG was 60 nS (--g-inh 60) with a reversal of -90 mV
(--inh-reversal -90), in cells held at -65 mV; they timed it against the
contralateral EPSG and gave the other EPSG's lead as a negative delay, as
here. --rel-tol and --delay-tol set the search tolerances, to see how far
the numbers are converged. The defaults give the published 40 nS table.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m
(the other MATLAB files: the same address with their name)
"""

import argparse
import inspect
import json
import pathlib
from concurrent import futures
from typing import Any

import numpy as np

import msoaxon
from msoaxon import coincidence, measure, multi, synaptic

EPSG = (0.1, 0.3)  # Myoga et al 2014
MARGIN = 0.03
DT_INH = (-0.6, -0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4, 0.6)
QUICK_CONFIGS = (
    "2-cpt, TwoCpt.m, KLT present",
    "2-cpt, KLT replaced by equal leak",
)
SIGNED = "the second EPSG's delay after the first"


# name -> (model, multi.membrane keywords or two.get_params keywords)
KNOBS: dict[str, tuple[str, dict[str, Any]]] = {
    "45-compartment, KLT present": ("multi", {}),
    "45-compartment, KLT present, rest balanced": (
        "multi",
        {"rebalance_rest": True},
    ),
    "45-compartment, KLT replaced by equal leak": (
        "multi",
        {"rebalance_rest": True, "klt_to_leak": "chord"},
    ),
    "2-cpt, TwoCpt.m, KLT present": ("two", {}),
    "2-cpt, KLT replaced by equal leak": ("two", {"klt_to_leak": "chord"}),
}


def cells(v0: float) -> dict[str, msoaxon.Multi | msoaxon.Two]:
    """Returns the five model configurations as model objects.

    Args:
        v0: The resting potential [mV].

    Returns:
        name -> msoaxon.Multi or msoaxon.Two, the run's cells.
    """
    return {
        name: msoaxon.Multi(v0, membrane=knobs or None)
        if model == "multi"
        else msoaxon.Two(v0, params=knobs or None)
        for name, (model, knobs) in KNOBS.items()
    }


def configs(v0: float) -> dict[str, tuple[str, float, dict[str, Any]]]:
    """Returns cells(v0) in the old functions' arguments.

    Args:
        v0: The resting potential [mV].

    Returns:
        name -> (model, v0, model_kw), a membrane built at v0 as "mem".
    """
    return {
        name: (
            model,
            v0,
            {"mem": multi.membrane(v0, **knobs)}
            if model == "multi" and knobs
            else dict(knobs),
        )
        for name, (model, knobs) in KNOBS.items()
    }


def edges(
    cell: msoaxon.Multi | msoaxon.Two,
    dt: float | None,
    g_inh: float,
    tol: float,
    delay_tol: float,
    reference: tuple[float, float] | None = None,
    e_rev: float = synaptic.IPSG_E_REV,
) -> tuple[float, float, float, float]:
    """Runs coincidence_window_edges for one configuration and dt_inh.

    A pool job.

    Args:
        cell: The configuration.
        dt: The IPSG onset relative to the first EPSG [ms], or None for
            no inhibition.
        g_inh: The IPSG's peak conductance [nS].
        tol: The relative tolerance of the thresholds.
        delay_tol: The tolerance of each edge [ms].
        reference: (best delay, threshold) to skip the search for the
            lowest threshold, or None.
        e_rev: The IPSG's reversal potential [mV].

    Returns:
        The WindowEdges as a tuple (lo, hi, best, th0), delays in ms.
    """
    inh = None if dt is None else synaptic.Inhibition(dt, g_inh, e_rev=e_rev)
    src = synaptic.PairSource(tau=EPSG, inh=inh)
    return tuple(
        coincidence.coincidence_window_edges(
            cell,
            MARGIN,
            epsg_tau=EPSG,
            rel_tol=tol,
            delay_tol=delay_tol,
            reference=reference,
            events=src,
        )
    )


def noisy_check(
    a: argparse.Namespace,
    pool: futures.Executor,
    cfgs: dict[str, msoaxon.Multi | msoaxon.Two],
    jobs: dict[tuple[str, float | None], futures.Future],
    dts: tuple[float, ...],
) -> dict[str, Any]:
    """Checks coincidence_window_edges against noisy trials.

    Two-compartment, one dt_inh.

    Trials jitter each EPSG's onset by 5 us and the amplitude by 1% (as in
    scripts/coincidence_window.py), at 3% above the lowest threshold; the
    width and centre of the resulting probability curve are compared with
    coincidence_window_edges'.

    Args:
        a: The parsed command-line arguments.
        pool: The process pool the trials run on.
        cfgs: The configurations of run().
        jobs: run()'s coincidence_window_edges jobs, keyed by (name, dt_inh).
        dts: The dt_inh values of run(); the check uses -0.2 ms if there.

    Returns:
        dict(dt_inh, peak, width, centre, centroid, lo, hi from
        measure.tuning_summary [ms], window_width, window_lo [ms], and
        the curve itself: delays [ms], probability and n_trials, which
        scripts/check_published.py takes the counts from).
    """
    name = "2-cpt, TwoCpt.m, KLT present"
    dt = -0.2 if -0.2 in dts else dts[0]
    lo, hi, best, th0 = jobs[name, dt].result()
    delays = np.round(np.arange(-0.4, 0.4001, 0.04 if not a.quick else 0.1), 3)
    n_trials = a.trials if not a.quick else 4
    prob = coincidence.spike_probability(
        cfgs[name],
        delays,
        (1 + MARGIN) * th0,
        n_trials=n_trials,
        amp_cv=0.01,
        jitter=0.005,
        inh_jitter=0.0,
        epsg_tau=EPSG,
        executor=pool,
        dt_inh=dt,
        inh=synaptic.Inhibition(dt, a.g_inh, e_rev=a.inh_reversal),
    )
    s = measure.tuning_summary(delays, prob)
    print(
        f"\nnoisy-trial check ({name}, dt_inh {dt:+g} ms): peak probability "
        f"{s.peak:.2f}, half-width {s.width * 1e3:.0f} us, centre "
        f"{s.centre * 1e3:+.0f} us; coincidence_window_edges: "
        f"{(hi - lo) * 1e3:.0f} us, {(hi + lo) / 2 * 1e3:+.0f} us"
    )
    return {
        "dt_inh": dt,
        **s._asdict(),
        "window_width": hi - lo,
        "window_lo": lo,
        "delays": [float(d) for d in delays],
        "probability": [float(p) for p in prob],
        "n_trials": n_trials,
    }


def positive(text: str) -> float:
    """An argument that must be > 0."""
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError(f"{text} is not > 0")
    return value


def arguments(argv: list[str] | None = None) -> argparse.Namespace:
    """Parses the command line.

    Args:
        argv: The arguments, or None for sys.argv.

    Returns:
        The settings; rel_tol and delay_tol are None where run() is to
        take its defaults.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/inhibition")
    ap.add_argument("--g-inh", type=float, default=synaptic.IPSG_G)
    ap.add_argument(
        "--inh-reversal",
        type=float,
        default=synaptic.IPSG_E_REV,
        help="the IPSG's reversal potential [mV] (default "
        f"{synaptic.IPSG_E_REV:g}; Myoga et al 2014 set -90)",
    )
    ap.add_argument(
        "--rel-tol",
        type=positive,
        default=None,
        help="relative tolerance of the thresholds (default 1e-4; 1e-2 "
        "with --quick)",
    )
    ap.add_argument(
        "--delay-tol",
        type=positive,
        default=None,
        help="tolerance of each window edge [ms] (default 1e-3; 2e-3 with "
        "--quick)",
    )
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument(
        "--quick",
        action="store_true",
        help="two-compartment model, one dt_inh, 1%% tolerances, no fixed-"
        "excitation block: a smoke test, not results",
    )
    ap.add_argument("--workers", type=int, help="processes (default: all)")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Parses the command line and runs the inhibition sweep.

    Args:
        argv: The arguments, or None for sys.argv.
    """
    a = arguments(argv)
    with msoaxon.process_pool(a.workers) as pool:
        run(a, pool)


def run(a: argparse.Namespace, pool: futures.Executor) -> None:
    """Runs the sweep, prints the tables and saves the JSON.

    Args:
        a: The parsed command-line arguments.
        pool: The process pool every parallel call shares.
    """
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tol = a.rel_tol or (1e-2 if a.quick else 1e-4)
    delay_tol = a.delay_tol or (2e-3 if a.quick else 1e-3)  # [ms]
    dts = (0.2,) if a.quick else DT_INH
    cfgs = cells(-68.0)
    if a.quick:  # the 45-compartment windows take longest
        cfgs = {k: v for k, v in cfgs.items() if k in QUICK_CONFIGS}
    print(
        f"IPSG {a.g_inh:g} nS, rise/decay {synaptic.IPSG_TAU}, reversal "
        f"{a.inh_reversal:g} mV; EPSG {EPSG}, margin {MARGIN:.0%}; "
        f"delay = {SIGNED}"
    )
    jobs = {
        (name, dt): pool.submit(
            edges, cell, dt, a.g_inh, tol, delay_tol, None, a.inh_reversal
        )
        for name, cell in cfgs.items()
        for dt in (None, *dts)
    }
    res: dict[str, Any] = {"g_inh": a.g_inh, "margin": MARGIN}
    if a.inh_reversal != synaptic.IPSG_E_REV:  # the default's JSON is as before
        res["inh_reversal"] = a.inh_reversal
    first = {name: jobs[name, None].result() for name in cfgs}
    # the same input held at 3% above the no-inhibition threshold
    fixed = (
        {}
        if a.quick
        else {
            (name, dt): pool.submit(
                edges,
                cell,
                dt,
                a.g_inh,
                tol,
                delay_tol,
                (jobs[name, dt].result()[2], first[name][3]),
                a.inh_reversal,
            )
            for name, cell in cfgs.items()
            for dt in dts
        }
    )
    print(
        "\nExcitation 3% above the lowest threshold with the IPSG present"
        "\nmodel | dt_inh [ms] | lowest threshold [nS] | width [us] | "
        "centre [us] (shift vs no inhibition)"
    )
    for name in cfgs:
        lo, hi, best, th0 = first[name]
        print(
            f"{name} | none | {th0:.2f} | {(hi - lo) * 1e3:.0f} | "
            f"{(hi + lo) / 2 * 1e3:+.0f}",
            flush=True,
        )
        res[name] = {
            "none": dict(
                zip(("lo", "hi", "best", "th0"), first[name], strict=True)
            )
        }
        for dt in dts:
            lo, hi, best, th0 = jobs[name, dt].result()
            print(
                f"{name} | {dt:+g} | {th0:.2f} | {(hi - lo) * 1e3:.0f} | "
                f"{(hi + lo) / 2 * 1e3:+.0f}",
                flush=True,
            )
            res[name][f"{dt:+g}"] = dict(
                zip(
                    ("lo", "hi", "best", "th0"),
                    (lo, hi, best, th0),
                    strict=True,
                )
            )
    if fixed:
        print(
            "\nExcitation held at 3% above the threshold without inhibition"
            "\nmodel | dt_inh [ms] | width [us] | centre [us]"
        )
    for name in cfgs if fixed else ():
        for dt in dts:
            lo, hi, _, _ = fixed[name, dt].result()
            print(
                f"{name} | {dt:+g} | "
                + (
                    f"{(hi - lo) * 1e3:.0f} | {(hi + lo) / 2 * 1e3:+.0f}"
                    if np.isfinite(hi - lo)
                    else "no window | -"
                ),
                flush=True,
            )
            res[name][f"{dt:+g}"]["fixed_excitation"] = {"lo": lo, "hi": hi}
    res["noisy_check"] = noisy_check(a, pool, cfgs, jobs, dts)
    # which run this file is from (448): a --quick file had no mark. The
    # noisy check draws its trials with spike_probability's default seed
    seed = inspect.signature(coincidence.spike_probability).parameters["seed"]
    # imported here, not at the top: pool workers re-import this script
    from msoaxon import plotting

    res["meta"] = {**plotting.meta(vars(a)), "seeds": [seed.default]}
    (out / "inhibition_window.json").write_text(json.dumps(res, indent=1))
    print(f"\nsaved {out}/inhibition_window.json")


if __name__ == "__main__":
    main()
