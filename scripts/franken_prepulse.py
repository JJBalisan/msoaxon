"""Franken et al 2015's pre-pulse experiment, in their protocol (#436).

    uv run scripts/franken_prepulse.py --out-dir figures/franken_prepulse
    uv run scripts/franken_prepulse.py --sensitivity --trials 0

Franken et al 2015 (Nat Neurosci 18:444, their Fig. 7d-f; gerbil slices at
37 degrees C, two electrodes at the soma, dynamic clamp): one small EPSG
that makes an EPSP of about 3 mV starts 1.00, 0.75 or 0.50 ms before one
main EPSG, both with rise 0.1 ms, decay 0.18 ms and reversal 0 mV. The main
EPSG's amplitude at 50% spike probability rises by 7.2 +- 1.0 nS (1.00 ms)
and 6.6 +- 1.3 nS (0.75 ms; mean +- s.e.m., 5 cells).

The paper fixes the EPSG's time course and reversal, the three leads, the
somatic site and the 50% criterion. It leaves open the pre-pulse's
conductance (it gives the EPSP, "~3 mV"), the main EPSG's threshold without
a pre-pulse, the number of trials and the source of the trial-to-trial
variability (it is the recorded cell's own).

Here, for the 45-compartment model and the two-compartment model of
TwoCpt.m:

1. the pre-pulse is sized so that its EPSP at the soma is --epsp mV (the
   peak of the soma's voltage with the pre-pulse less the same run without
   it);
2. the threshold of one main EPSG at the soma is searched without and with
   the pre-pulse (coincidence.coincident_threshold with an event source:
   deterministic, a spike being axon - soma above 10 mV);
3. the amplitude at 50% spike probability is searched over noisy trials
   (coincidence.spiking_trials). The noise is an ASSUMPTION, since the
   paper's is the cell's own: (a) the main EPSG's amplitude times
   N(1, --amp-cv), which stands for a threshold that varies from trial to
   trial, with exact timing as a dynamic clamp gives it; (b) the same and
   each onset moved by N(0, --jitter) ms, spike_probability's default
   noise. Every condition of a model uses the same draws (one seed), so
   the rise does not carry their sampling error twice;
4. what the pre-pulse leaves at the main EPSG's onset: the soma's
   depolarisation, the soma's KLT conductance and Na availability relative
   to the run without it.

--sensitivity adds deterministic rows that change one thing at a time (the
EPSP's size, the KLT density, KLT replaced by a leak, the spike criterion,
the EPSG's decay, the two-compartment cell at Goldwyn et al 2019's passive
targets). Nothing here is fitted to the paper.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m
(the other MATLAB files: the same address with their name)
"""

import argparse
import dataclasses
import json
import pathlib
from concurrent import futures
from typing import Any

import numpy as np
from scipy import optimize

import msoaxon
from msoaxon import coincidence, synaptic, two

LEADS = (1.0, 0.75, 0.5)  # [ms] before the main EPSG's onset
# Franken et al 2015, Fig. 7f: the rise [nS], mean and s.e.m., 5 cells; the
# text gives no number for 0.50 ms (not significant, P = 0.332)
FRANKEN_NS = {1.0: (7.2, 1.0), 0.75: (6.6, 1.3)}
TAU = synaptic.EPSG_TAU  # (0.1, 0.18) ms: Franken et al 2015's own
START = coincidence.START  # the main EPSG's onset [ms]
T_END = coincidence.T_END
BRACKET = 0.25  # the 50% point is searched within this share of the threshold
NOISE = ("amplitude", "amplitude and onsets")

Cell = msoaxon.Multi | msoaxon.Two


@dataclasses.dataclass(frozen=True)
class MainAfterPre:
    """One main EPSG at the soma, after a pre-pulse of a fixed peak.

    An event source (synaptic.Source): the search scales the main EPSG
    only.

    Attributes:
        lead: The pre-pulse's onset before the main EPSG's [ms], or None
            for no pre-pulse.
        g_pre: The pre-pulse's peak [nS].
        tau: Both EPSGs' (rise, decay) time constants [ms].
    """

    lead: float | None = None
    g_pre: float = 0.0
    tau: tuple[float, float] = TAU

    def __call__(self, _delay: float, amp: float) -> tuple[synaptic.Event, ...]:
        """Returns the events of one run with the main EPSG at amp."""
        main = synaptic.Event(START, 1, amp, tuple(self.tau))
        if self.lead is None:
            return (main,)
        pre = synaptic.Event(START - self.lead, 1, self.g_pre, tuple(self.tau))
        return (pre, main)


def trace(
    cell: Cell, events: tuple[synaptic.Event, ...], max_step: float | None
) -> tuple[np.ndarray, np.ndarray]:
    """Runs the events as given and returns (t, state)."""
    syn = synaptic.SynParams(t_end=T_END, events=events)
    kw = {} if max_step is None else {"max_step": max_step}
    return msoaxon.run(cell, "Events", 0, 0, 1.0, T_END, syn=syn, **kw)


def epsp(
    cell: Cell,
    g: float,
    tau: tuple[float, float] = TAU,
    max_step: float | None = None,
) -> float:
    """The somatic EPSP of one EPSG of peak g at the soma [mV].

    The peak of the soma's voltage less the same run with a peak of 0 (the
    default 45-compartment cell still drifts by 0.1 mV when the input
    starts), through the three samples around the largest.
    """
    t, x = trace(cell, (synaptic.Event(START, 1, g, tuple(tau)),), max_step)
    t0, x0 = trace(cell, (synaptic.Event(START, 1, 0.0, tuple(tau)),), max_step)
    v = x[:, 0] - np.interp(t, t0, x0[:, 0])
    k = int(np.argmax(v))
    if 0 < k < len(v) - 1:  # the vertex of the parabola through three samples
        a = np.polyfit(t[k - 1 : k + 2] - t[k], v[k - 1 : k + 2], 2)
        if a[0] < 0:
            return float(a[2] - a[1] ** 2 / (4 * a[0]))
    return float(v[k])


def prepulse_size(
    cell: Cell,
    target: float,
    tau: tuple[float, float] = TAU,
    max_step: float | None = None,
) -> float:
    """The EPSG peak whose somatic EPSP is target mV [nS], to 1e-4 nS.

    Raises:
        ValueError: If target is not > 0, or 500 nS does not reach it.
    """
    if not target > 0:
        raise ValueError(f"the EPSP must be > 0 mV, not {target!r}")
    return float(
        optimize.brentq(
            lambda g: epsp(cell, g, tau, max_step) - target,
            0.1,
            500.0,
            xtol=1e-4,
        )
    )


def thresholds(
    cell: Cell,
    g_pre: float,
    leads: tuple[float, ...] = LEADS,
    tau: tuple[float, float] = TAU,
    rel_tol: float = 1e-4,
    criterion: coincidence.Criterion = coincidence.FACTOR,
    max_step: float | None = None,
) -> tuple[float, list[float]]:
    """The main EPSG's deterministic threshold without and with a pre-pulse.

    Returns:
        (th0, thresholds): without a pre-pulse, and with it at each lead
        [nS]; the rise is thresholds - th0.
    """
    found = [
        coincidence.coincident_threshold(
            cell,
            0.0,
            epsg_tau=tuple(tau),
            rel_tol=rel_tol,
            guess=100.0,
            criterion=criterion,
            events=MainAfterPre(lead, g_pre, tuple(tau)),
            max_step=max_step,
        )
        for lead in (None, *leads)
    ]
    return found[0], found[1:]


def half_point(
    cell: Cell,
    lead: float | None,
    g_pre: float,
    near: float,
    *,
    n_trials: int,
    amp_cv: float,
    jitter: float,
    seed: int,
    rel_tol: float = 1e-4,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    max_step: float | None = None,
) -> float:
    """The main EPSG's amplitude at 50% spike probability [nS].

    Trial i has the main EPSG's amplitude times x_i, x ~ N(1, amp_cv), and
    the onsets of the pre-pulse and of the main EPSG moved by N(0, jitter)
    ms each. The draws depend on the seed only, so every amplitude, lead
    and model meets the same trials, and the share that spikes is halved
    in amplitude between near * (1 -+ BRACKET).

    Args:
        cell: The model.
        lead: The pre-pulse's lead [ms], or None for none.
        g_pre: The pre-pulse's peak [nS].
        near: Where to search: the deterministic threshold [nS].
        n_trials: Trials at each amplitude.
        amp_cv: The coefficient of variation of the main amplitude.
        jitter: The standard deviation of each onset [ms].
        seed: Seed of the draws.
        rel_tol: The search stops when the bracket is this narrow.
        workers: See coincidence.spiking_trials.
        executor: See coincidence.spiking_trials.
        max_step: The solver's largest step [ms], or None.

    Returns:
        The lowest amplitude found at which half the trials or more spike.

    Raises:
        ValueError: If the bracket does not hold the 50% point.
    """
    rng = np.random.default_rng(seed)
    scale = rng.normal(1.0, amp_cv, n_trials)
    shift = rng.normal(0.0, jitter, (n_trials, 2))

    def share(amp: float) -> float:
        lists = []
        for x, (s_pre, s_main) in zip(scale, shift, strict=True):
            events = [synaptic.Event(START + s_main, 1, amp * x, TAU)]
            if lead is not None:
                events.insert(
                    0, synaptic.Event(START - lead + s_pre, 1, g_pre, TAU)
                )
            lists.append(tuple(events))
        hits = coincidence.spiking_trials(
            cell, lists, workers=workers, executor=executor, max_step=max_step
        )
        return float(np.mean(hits))

    lo, hi = near * (1 - BRACKET), near * (1 + BRACKET)
    if not share(lo) < 0.5 <= share(hi):
        raise ValueError(
            f"the 50% point is not between {lo:g} and {hi:g} nS (lead {lead})"
        )
    while hi - lo > rel_tol * hi:
        mid = (lo + hi) / 2
        if share(mid) >= 0.5:
            hi = mid
        else:
            lo = mid
    return hi


def left_at_onset(
    cell: Cell, lead: float, g_pre: float, max_step: float | None = None
) -> dict[str, float]:
    """What the pre-pulse leaves at the main EPSG's onset, at the soma.

    Args:
        cell: A default msoaxon.Multi or msoaxon.Two (the gates are read
            by their place in the state).
        lead: The pre-pulse's lead [ms].
        g_pre: Its peak [nS].
        max_step: The solver's largest step [ms], or None.

    Returns:
        dict(depolarisation [mV], klt: the soma's KLT conductance and
        na: its Na availability, each as a ratio to the run without the
        pre-pulse).
    """

    def at_onset(g: float) -> np.ndarray:
        t, x = trace(cell, (synaptic.Event(START - lead, 1, g, TAU),), max_step)
        return np.array([np.interp(START, t, col) for col in x.T])

    def gates(x: np.ndarray) -> tuple[float, float]:
        if isinstance(cell, msoaxon.Two):  # V1, V2, w1, h1, ...: no gate z
            return x[2] ** 4, x[3]
        n = len(x) // 7  # blocks of V, m, h, p, w, z, a
        return x[4 * n] ** 4 * x[5 * n], x[2 * n]

    with_pre, without = at_onset(g_pre), at_onset(0.0)
    (klt, na), (klt0, na0) = gates(with_pre), gates(without)
    return {
        "depolarisation": float(with_pre[0] - without[0]),
        "klt": float(klt / klt0),
        "na": float(na / na0),
    }


def variants() -> dict[str, tuple[Cell, dict[str, Any]]]:
    """The rows of --sensitivity: name -> (cell, what else differs)."""
    reb = {"rebalance_rest": True}
    goldwyn = {k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"}

    def klt(scale: float) -> dict[str, Any]:
        return {"soma_klt_scale": scale, "ais_klt_scale": scale, **reb}

    return {
        "45-cpt, as above": (msoaxon.Multi(), {}),
        "45-cpt, EPSP 2 mV": (msoaxon.Multi(), {"epsp": 2.0}),
        "45-cpt, EPSP 4 mV": (msoaxon.Multi(), {"epsp": 4.0}),
        "45-cpt, criterion 50% of the spike": (
            msoaxon.Multi(),
            {"criterion": coincidence.Relative(0.5)},
        ),
        "45-cpt, EPSG decay 0.3 ms": (msoaxon.Multi(), {"tau": (0.1, 0.3)}),
        "45-cpt, rest balanced": (msoaxon.Multi(membrane=reb), {}),
        "45-cpt, soma and AIS KLT x 0.5, rest balanced": (
            msoaxon.Multi(membrane=klt(0.5)),
            {},
        ),
        "45-cpt, soma and AIS KLT x 2, rest balanced": (
            msoaxon.Multi(membrane=klt(2.0)),
            {},
        ),
        "45-cpt, KLT replaced by equal leak": (
            msoaxon.Multi(membrane={"klt_to_leak": "chord", **reb}),
            {},
        ),
        "2-cpt, as above": (msoaxon.Two(), {}),
        "2-cpt, KLT replaced by equal leak": (
            msoaxon.Two(params={"klt_to_leak": "chord"}),
            {},
        ),
        "2-cpt at Goldwyn 2019's passive targets": (
            msoaxon.Two(-58.0, params=goldwyn),
            {},
        ),
    }


def sensitivity(a: argparse.Namespace) -> dict[str, Any]:
    """The deterministic rise with one thing changed at a time."""
    leads = tuple(lead for lead in a.leads if lead in FRANKEN_NS) or a.leads
    rows = variants()
    if a.quick:
        rows = {k: v for k, v in rows.items() if k.startswith("2-cpt")}
    print(
        "\nSensitivity (deterministic threshold; the pre-pulse is sized "
        "again in each row)\nvariant | EPSP [mV] | pre-pulse [nS] | "
        "threshold, none [nS] | "
        + " | ".join(f"rise at {lead:g} ms [nS]" for lead in leads)
        + " | rise / threshold | rise / pre-pulse (both at the first lead)"
    )
    out: dict[str, Any] = {}
    for name, (cell, changed) in rows.items():
        size = changed.get("epsp", a.epsp)
        tau = changed.get("tau", TAU)
        g_pre = prepulse_size(cell, size, tau, a.max_step)
        th0, th = thresholds(
            cell,
            g_pre,
            leads,
            tau,
            a.rel_tol,
            changed.get("criterion", coincidence.FACTOR),
            a.max_step,
        )
        rise = [x - th0 for x in th]
        print(
            f"{name} | {size:g} | {g_pre:.2f} | {th0:.2f} | "
            + " | ".join(f"{x:+.1f}" for x in rise)
            + f" | {rise[0] / th0:.1%} | {rise[0] / g_pre:.2f}",
            flush=True,
        )
        out[name] = {
            "epsp_mV": size,
            "g_pre": g_pre,
            "th0": th0,
            "leads_ms": list(leads),
            "rise": rise,
        }
    return out


def main_table(a: argparse.Namespace, pool: futures.Executor) -> dict[str, Any]:
    """The comparison itself, for the two default cells."""
    cells = {"2-cpt, TwoCpt.m": msoaxon.Two()}
    if not a.quick:
        cells = {"45-compartment": msoaxon.Multi(), **cells}
    out: dict[str, Any] = {}
    for name, cell in cells.items():
        g_pre = prepulse_size(cell, a.epsp, TAU, a.max_step)
        th0, th = thresholds(
            cell, g_pre, a.leads, TAU, a.rel_tol, max_step=a.max_step
        )
        res: dict[str, Any] = {
            "g_pre": g_pre,
            "epsp_mV": epsp(cell, g_pre, TAU, a.max_step),
            "th0": th0,
            "rise": [x - th0 for x in th],
            "at_onset": [
                left_at_onset(cell, lead, g_pre, a.max_step) for lead in a.leads
            ],
        }
        print(
            f"\n{name}: a pre-pulse of {g_pre:.2f} nS gives an EPSP of "
            f"{res['epsp_mV']:.3f} mV; the main EPSG's threshold without it "
            f"is {th0:.2f} nS"
        )
        print(
            "lead [ms] | rise, deterministic [nS] | "
            + " | ".join(f"rise at 50%, noise: {x} [nS]" for x in NOISE)
            + " | Franken 2015 [nS] | at the main onset: soma [mV] | "
            "KLT conductance | Na availability"
        )
        for kind, jitter in zip(NOISE, (0.0, a.jitter), strict=True):
            if not a.trials:
                continue
            half = [
                half_point(
                    cell,
                    lead,
                    g_pre,
                    near,
                    n_trials=a.trials,
                    amp_cv=a.amp_cv,
                    jitter=jitter,
                    seed=a.seed,
                    rel_tol=a.rel_tol,
                    executor=pool,
                    max_step=a.max_step,
                )
                for lead, near in zip((None, *a.leads), (th0, *th), strict=True)
            ]
            res[f"half, {kind}"] = {
                "th0": half[0],
                "rise": [x - half[0] for x in half[1:]],
            }
        for k, lead in enumerate(a.leads):
            halves = [
                f"{res[f'half, {kind}']['rise'][k]:+.1f}" if a.trials else "-"
                for kind in NOISE
            ]
            paper = FRANKEN_NS.get(lead)
            left = res["at_onset"][k]
            print(
                f"{lead:g} | {res['rise'][k]:+.1f} | "
                + " | ".join(halves)
                + " | "
                + (f"+{paper[0]} +- {paper[1]}" if paper else "not given")
                + f" | {left['depolarisation']:+.2f} | "
                f"{left['klt'] - 1:+.0%} | {left['na'] - 1:+.1%}",
                flush=True,
            )
        if a.trials:
            print(
                "threshold at 50% without a pre-pulse [nS]: "
                + ", ".join(
                    f"{res[f'half, {kind}']['th0']:.2f} ({kind})"
                    for kind in NOISE
                )
            )
        out[name] = res
    return out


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
        The settings; --quick has set its tolerance and trials.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/franken_prepulse")
    ap.add_argument(
        "--epsp",
        type=positive,
        default=3.0,
        help="the pre-pulse's somatic EPSP [mV] (default 3, the paper's)",
    )
    ap.add_argument(
        "--leads",
        type=positive,
        nargs="+",
        default=list(LEADS),
        help="the pre-pulse's onsets before the main EPSG's [ms]",
    )
    ap.add_argument(
        "--trials",
        type=int,
        default=200,
        help="noisy trials at each amplitude of the 50%% searches; 0 skips "
        "them (default 200)",
    )
    ap.add_argument(
        "--amp-cv",
        type=float,
        default=0.03,
        help="coefficient of variation of the main EPSG's amplitude over "
        "trials (default 0.03, spike_probability's)",
    )
    ap.add_argument(
        "--jitter",
        type=float,
        default=0.015,
        help="standard deviation of each onset in the second noise [ms] "
        "(default 0.015, spike_probability's)",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--rel-tol",
        type=positive,
        default=1e-4,
        help="relative tolerance of every threshold search (default 1e-4)",
    )
    ap.add_argument(
        "--max-step",
        type=positive,
        default=None,
        help="the solver's largest step [ms] (default: each model's own)",
    )
    ap.add_argument(
        "--sensitivity",
        action="store_true",
        help="add the rows that change one thing at a time",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="two-compartment model only, 8 trials, 1%% tolerance: a smoke "
        "test, not results",
    )
    a = ap.parse_args(argv)
    a.leads = tuple(a.leads)
    if a.trials < 0:
        ap.error("--trials must be >= 0")
    if a.quick:
        a.rel_tol, a.trials = 1e-2, min(a.trials, 8)
    return a


def main(argv: list[str] | None = None) -> None:
    """Parses the command line and runs the comparison.

    Args:
        argv: The arguments, or None for sys.argv.
    """
    a = arguments(argv)
    with msoaxon.process_pool() as pool:
        run(a, pool)


def run(a: argparse.Namespace, pool: futures.Executor) -> None:
    """Runs the comparison, prints the tables and saves the JSON.

    Args:
        a: The parsed command-line arguments.
        pool: The process pool the noisy trials share.
    """
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(
        f"Pre-pulse EPSP {a.epsp:g} mV, EPSG rise/decay {TAU} ms at the soma, "
        f"search tolerance {a.rel_tol:g}, largest step "
        f"{'default' if a.max_step is None else a.max_step}; noisy trials: "
        f"{a.trials} per amplitude, amplitude CV {a.amp_cv:g}, onset jitter "
        f"{a.jitter:g} ms in the second noise, seed {a.seed}"
    )
    res: dict[str, Any] = {
        "settings": {
            k: getattr(a, k)
            for k in (
                *("epsp", "leads", "trials", "amp_cv", "jitter", "seed"),
                *("rel_tol", "max_step", "quick"),
            )
        },
        "franken_nS": {f"{k:g}": v for k, v in FRANKEN_NS.items()},
        "models": main_table(a, pool),
    }
    if a.sensitivity:
        res["sensitivity"] = sensitivity(a)
    path = out / "franken_prepulse.json"
    path.write_text(json.dumps(res, indent=1))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
