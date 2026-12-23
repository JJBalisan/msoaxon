"""The dendritic 45-compartment variant vs the lumped model and the literature.

    uv run scripts/dendrites.py --out-dir figures/dendrites
    uv run scripts/dendrites.py --klt-from-soma --out-dir figures/dendrites-klt-from-soma
    uv run scripts/dendrites.py --dendrite-ra 200 --out-dir figures/dendrites-ra200

Uses with_dendrites() (Lehnert et al 2014, Fig. 8 variant: two 200 x 5 um dendrites,
5 compartments each, soma reduced to 2467 um^2). Checks, in order:
  A. soma input resistance and time constant (lumped vs dendritic)
  B. somatic EPSP from a unitary EPSG at the soma, mid-dendrite and distal dendrite,
     with dendritic KLT on and off (Mathews et al 2010: dendritic Kv1 sharpens EPSPs)
  C. zero-delay threshold: one EPSG on each dendrite vs both on one dendrite
     (Scott et al 2010 predicts bilateral < unilateral)
  D. subthreshold summation: bilateral EPSP vs the sum of the two unilateral ones
     (linear in vivo: van der Heijden et al 2013; Mackenbach & Borst 2023)
  E. Myoga et al 2014-matched coincidence window with bilateral dendritic inputs
  F. EPSG-pair threshold vs delay, lumped vs dendritic (Lehnert: "almost identical")
  G. somatic spike, Scott et al 2005 protocol
A, B and D use rest-rebalanced membranes so sub-mV signals aren't mixed with the
slow resting drift; C, E and F use the default (unbalanced) membranes, like the
lumped results they are compared with.
"""  # noqa: E501 (printed verbatim as --help)

import argparse
import pathlib
from collections.abc import Iterable
from concurrent import futures
from typing import Any

import numpy as np

import msoaxon
from msoaxon import coincidence, measure, models, multi, somatic, synaptic

V0 = -68.0
LUMPED = models.Multi(V0)
UNITARY = 26.7  # "unitary EPSG" of the MATLAB code
MYOGA_US = 221


def epsp(
    morph: multi.Morphology,
    site: int,
    mem: multi.Membrane | None,
    amp: float = UNITARY,
    site2: int | None = None,
    t_end: float = 12.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Somatic voltage change for an EPSG (or a bilateral pair at 0 delay)."""
    if site2 is None:
        t, y = msoaxon.mso_axon(
            "EPSG",
            5,
            10,
            amp,
            3,
            "active-full",
            t_end,
            V0,
            site,
            morph=morph,
            mem=mem,
            max_step=0.01,
        )
    else:
        t, y = msoaxon.mso_axon(
            "EPSGbilateral",
            5,
            5,
            amp,
            3,
            "active-full",
            t_end,
            V0,
            site,
            morph=morph,
            mem=mem,
            input_node2=site2,
            max_step=0.01,
        )
    return measure.soma_voltage(t, y, V0, 4.9, t_end)


def shape(g: np.ndarray, v: np.ndarray) -> dict[str, float]:
    """Measures an EPSP: peak, 10-90% rise time and half width.

    Args:
        g: The time grid [ms].
        v: The somatic EPSP on it [mV].

    Returns:
        dict(amp [mV], rise_us, half_width_us).
    """
    pk = v.max()
    r10, r90 = g[np.argmax(v >= 0.1 * pk)], g[np.argmax(v >= 0.9 * pk)]
    above = g[v >= pk / 2]
    return {
        "amp": float(pk),
        "rise_us": float((r90 - r10) * 1e3),
        "half_width_us": float((above[-1] - above[0]) * 1e3),
    }


def rin_tau(cell: models.Multi) -> dict[str, float]:
    """Measures input resistance and time constant (see passive_response).

    Args:
        cell: The model, its morphology and membrane.

    Returns:
        dict(rin_steady, rin_peak [MOhm], t63_us).
    """
    r = measure.passive_response(cell)
    return {
        "rin_steady": float(r.rin_steady),
        "rin_peak": float(r.rin_peak),
        "t63_us": float(r.tau * 1e3),
    }


def _compact(values: np.ndarray) -> list[float]:
    """Rounds a drawn array to 6 significant digits (plotting.compact)."""
    from msoaxon import plotting

    return plotting.compact(values)


def window_marks(E: dict[str, Any]) -> list[tuple[float, str]]:
    """Returns where panel E marks each curve's 3% window.

    A curve crosses 1.03 at half its window: the delay at which an input
    3% above the coincident threshold just fires, on either side.

    Args:
        E: E_window_bilateral_dendritic_us (kinetics -> margin -> us).

    Returns:
        (delay [us], colour) per kinetics, in the order E lists them.
    """
    from msoaxon import plotting

    return [
        (widths["margin_0.03"] / 2, plotting.COLOURS["multi"])
        for widths in E.values()
    ]


def variant(args: dict[str, Any]) -> str:
    """Names the dendritic variant a run used, for the figure's title.

    Args:
        args: The run's arguments (klt_from_soma, dendrite_ra).

    Returns:
        A one-line description.
    """
    klt = (
        "KLT/h gradient from the soma's density"
        if args.get("klt_from_soma")
        else "KLT/h totals conserved"
    )
    return (
        f"Dendritic 45-compartment variant: {klt}, "
        f"dendrite Ra {args.get('dendrite_ra', 100.0):g} "
        "\N{GREEK CAPITAL LETTER OMEGA} cm"
    )


def draw(res: dict[str, Any], args: dict[str, Any]) -> Any:
    """Draws panels B, E and F from the results (or their JSON).

    Args:
        res: What run() writes to dendrites.json.
        args: The run's arguments, for the variant in the title.

    Returns:
        The figure.
    """
    from msoaxon import plotting

    B = res["B_epsp"]
    E = res["E_window_bilateral_dendritic_us"]
    delays = np.array(res["E_curves"]["delays_ms"])
    curves = {
        k: np.array(v) for k, v in res["E_curves"].items() if k != "delays_ms"
    }
    fd = np.array(res["F_soma_pair_curve"]["delays_ms"])
    F = {
        k: np.array(res["F_soma_pair_curve"][k])
        for k in ("lumped", "dendritic")
    }
    fig = plotting.figure("double", height=4.0)
    # the panels above; below them a strip for the legends of B and E, half
    # the page each: under its own panel a legend is wider than the panel,
    # and ran off the page with the label of F beside it
    gs = fig.add_gridspec(2, 6, height_ratios=(3.2, 1))
    ax = [fig.add_subplot(gs[0, 2 * i : 2 * i + 2]) for i in range(3)]
    keys = [fig.add_subplot(gs[1, :3]), fig.add_subplot(gs[1, 3:])]
    for key in keys:
        key.set_axis_off()
    # lumped in the 45-compartment colour; the dendritic sites (a variant,
    # dashed) in one sequential map by distance from the soma; dendritic KLT
    # removed in grey
    sites = dict(
        zip(
            (
                "dendritic, EPSG at soma",
                "dendritic, EPSG mid-dendrite (100 um)",
                "dendritic, EPSG distal (180 um)",
            ),
            plotting.sequential([0, 100, 180], vmax=200),
            strict=True,
        )
    )
    for label, trace in res["B_traces"].items():
        if label in sites:
            style = {"color": sites[label], "ls": "--"}
        elif label.startswith("lumped"):
            style = plotting.model_style("multi")
        else:
            style = {"color": plotting.GREY, "ls": ":"}
        ax[0].plot(
            trace["t_ms"],
            trace["v_norm"],
            label=plotting.glyphs(f"{label} ({B[label]['amp']:.1f} mV)"),
            **style,
        )
    ax[0].set(
        xlim=(-0.1, 2.5),
        xlabel="Time from EPSG onset (ms)",
        ylabel="Somatic EPSP (normalised)",
        title="Unitary EPSP\nat the soma",
    )
    # in the strip below: the entries do not fit beside the curves at 7 in
    keys[0].legend(
        *ax[0].get_legend_handles_labels(), loc="upper left", title="B"
    )
    plotting.threshold_ratio_panel(
        ax[1],
        delays,
        [
            (
                th,
                {
                    "label": plotting.glyphs(
                        f"bilateral dendritic, {kname}: "
                        f"{E[kname]['margin_0.03']:.0f} us"
                    ),
                    # the kinetics as line style, as in coincidence_window
                    "color": plotting.COLOURS["multi"],
                    "ls": ls,
                },
            )
            for (kname, th), ls in zip(curves.items(), ("-", "--"), strict=True)
        ],
    )
    # the window's half-width is where a curve crosses 1.03: mark it, and
    # half of Myoga's 221 us, the delay their window reaches on each side
    for x_cross, colour in window_marks(E):
        ax[1].plot(x_cross, 1.03, marker="|", ms=10, mew=1.5, color=colour)
    ax[1].axvline(MYOGA_US / 2, color=plotting.GREY, ls="--", lw=0.8)
    ax[1].set_title(
        plotting.glyphs(
            f"Window at 3% margin (ticks: half-width)\n"
            f"dashed: Myoga 2014's {MYOGA_US} us / 2"
        )
    )
    # the whole of each curve: the shared panel stops at 2.05, and these
    # go on to the search's ceiling, near 2.8
    with np.errstate(divide="ignore", invalid="ignore"):  # a first of 0
        ratios = np.concatenate([th / th[0] for th in curves.values()])
    ratios = ratios[np.isfinite(ratios)]
    top = ax[1].get_ylim()[1]
    if ratios.size and ratios.max() > top:
        ax[1].set_ylim(top=1.03 * ratios.max())
    keys[1].legend(
        *ax[1].get_legend_handles_labels(), loc="upper left", title="E"
    )
    for k, th in F.items():
        ax[2].plot(
            fd * 1e3,
            th,
            label=k,
            **plotting.model_style("multi", 0 if k == "lumped" else 1),
        )
    ax[2].set(
        xlabel=plotting.units("Delay between EPSGs", "us"),
        ylabel=plotting.units("Threshold", "nS per EPSG"),
        title="EPSG pair at the soma:\nlumped vs dendritic",
    )
    ax[2].legend()
    for a_, letter in zip(ax, "BEF", strict=True):
        plotting.panel_label(a_, letter)
    fig.suptitle(variant(args))
    return fig


def main() -> None:
    """Parses the command line and runs the dendritic checks."""
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/dendrites")
    ap.add_argument(
        "--klt-from-soma",
        action="store_true",
        help="start the KLT/h gradient at the soma's density instead of "
        "conserving the lumped totals (halves total KLT)",
    )
    ap.add_argument(
        "--quick",
        action="store_true",
        help="coarse grids and 1%% threshold tolerance: a smoke test, "
        "not results",
    )
    ap.add_argument(
        "--dendrite-ra",
        type=float,
        default=100.0,
        help="axial resistivity of the dendrites [Ohm cm] "
        "(Mathews et al 2010: 200)",
    )
    ap.add_argument(
        "--replot",
        metavar="JSON",
        help="redraw the figure from a previous run's JSON, beside it, "
        "without simulating",
    )
    ap.add_argument("--workers", type=int, help="processes (default: all)")
    a = ap.parse_args()
    if a.replot:
        from msoaxon import plotting

        plotting.agg()
        d = plotting.load(a.replot)
        for path in plotting.save(draw(d, d["meta"]["args"]), a.replot):
            print(f"saved {path}")
        return
    # one pool for every parallel call below
    with msoaxon.process_pool(a.workers) as pool:
        run(a, pool)


def run(a: argparse.Namespace, pool: futures.ProcessPoolExecutor) -> None:
    """Runs the dendritic checks A-G and saves the figure and JSON.

    Args:
        a: The parsed command-line arguments.
        pool: The process pool every parallel call shares.
    """
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    D = multi.with_dendrites(
        conserve_totals=not a.klt_from_soma, dendrite_ra=a.dendrite_ra
    )
    mid_l, mid_m, dist_l = (
        int(D.lateral[2]),
        int(D.medial[2]),
        int(D.lateral[-1]),
    )
    tol = 1e-2 if a.quick else 1e-4  # threshold / rheobase tolerance
    res = {}

    # Every threshold search (C, E, F) and the rheobase (G) is independent of
    # the rest, so all of them go to the pool now, in one batch, and run while
    # A, B and D are computed here. Each search is deterministic, so the results
    # don't depend on this. The delay-0 threshold of each configuration is
    # searched once and shared: C's bilateral and soma entries, the first point
    # of the E and F curves, and (as threshold0=) E's windows all use it. The
    # windows wait for it, so it is submitted first and the windows go in
    # before the curve points.
    def th_job(
        delay: float,
        tau: tuple[float, float] = synaptic.EPSG_TAU,
        cell: models.Multi = LUMPED,
        **kw: Any,
    ) -> futures.Future:
        return pool.submit(
            coincidence.coincident_threshold,
            cell,
            float(delay),
            epsg_tau=tuple(tau),
            rel_tol=tol,
            **kw,
        )

    def collect(jobs: Iterable[futures.Future]) -> np.ndarray:
        return np.array([j.result() for j in jobs])

    dend = {"cell": models.Multi(V0, morph=D)}
    bil = dict(input_node=mid_l, input_node2=mid_m, **dend)
    cell_d = models.Multi(V0, morph=D, membrane={})  # the membrane at V0
    rb_job = pool.submit(
        somatic.rheobase_current, cell_d, rel_tol=tol
    )  # the longest single job
    kinetics = (
        ("model EPSG (0.18 ms)", synaptic.EPSG_TAU),
        ("Myoga EPSG (0.3 ms)", (0.1, 0.3)),
    )
    th0_E = {kname: th_job(0.0, tau, **bil) for kname, tau in kinetics}
    C_jobs = {
        # C and E use the default kinetics for the bilateral threshold at zero
        # delay, so the one job serves both
        "bilateral (one EPSG per dendrite)": th0_E[kinetics[0][0]],
        "unilateral (both on the lateral dendrite)": th_job(
            0.0,
            input_node=mid_l,
            input_node2=mid_l,
            **dend,
        ),
        "both at the soma, dendritic model": th_job(0.0, **dend),
        "both at the soma, lumped model": th_job(0.0),
    }
    # E's widths come from coincidence_window() (fixed input, bisection over
    # delay); its curves are only drawn, so they use a 50 us grid
    th0_vals = {kname: j.result() for kname, j in th0_E.items()}
    W_jobs = {
        (kname, m): pool.submit(
            coincidence.coincidence_window,
            bil["cell"],
            m,
            epsg_tau=tau,
            rel_tol=tol,
            delay_tol=1e-3 if a.quick else 1e-4,
            threshold0=th0_vals[kname],
            **{k: v for k, v in bil.items() if k != "cell"},
        )
        for kname, tau in kinetics
        for m in (0.005, 0.03)
    }
    delays = np.round(np.arange(0, 0.6001, 0.1 if a.quick else 0.05), 4)
    E_jobs = {
        kname: [th0_E[kname]] + [th_job(d, tau, **bil) for d in delays[1:]]
        for kname, tau in kinetics
    }
    fd = np.round(np.arange(0, 1.0001, 0.2 if a.quick else 0.04), 4)
    F_jobs = {
        "lumped": [C_jobs["both at the soma, lumped model"]]
        + [th_job(d) for d in fd[1:]],
        "dendritic": [C_jobs["both at the soma, dendritic model"]]
        + [th_job(d, **dend) for d in fd[1:]],
    }

    # A. passive
    knobs = {
        "lumped": {"rebalance_rest": True},
        "dendritic": {"rebalance_rest": True},
        "dendritic, no dendritic KLT": {
            "rebalance_rest": True,
            "dendrite_klt_scale": 0,
        },
    }
    morphs = {
        "lumped": multi.LUMPED,
        "dendritic": D,
        "dendritic, no dendritic KLT": D,
    }
    reb = {k: multi.membrane(V0, morph=morphs[k], **knobs[k]) for k in knobs}
    res["A_rin_tau"] = {
        k: rin_tau(models.Multi(V0, morph=morphs[k], membrane=knobs[k]))
        for k in ("lumped", "dendritic")
    }
    print("A", res["A_rin_tau"], flush=True)

    # B. EPSP shapes
    B, traces = {}, {}
    for label, morph, site, mem in [
        ("lumped, EPSG at soma", multi.LUMPED, 1, reb["lumped"]),
        ("dendritic, EPSG at soma", D, 1, reb["dendritic"]),
        ("dendritic, EPSG mid-dendrite (100 um)", D, mid_l, reb["dendritic"]),
        ("dendritic, EPSG distal (180 um)", D, dist_l, reb["dendritic"]),
        (
            "mid-dendrite, dendritic KLT removed",
            D,
            mid_l,
            reb["dendritic, no dendritic KLT"],
        ),
    ]:
        g, v = epsp(morph, site, mem)
        B[label] = shape(g, v)
        traces[label] = (g, v)
        print("B", label, B[label], flush=True)
    res["B_epsp"] = B

    # C. bilateral vs unilateral threshold at zero delay (default membranes)
    C = {k: j.result() for k, j in C_jobs.items()}
    res["C_threshold"] = C
    print("C", C, flush=True)

    # D. linear summation, 60% of the bilateral threshold per input
    amp = 0.6 * C["bilateral (one EPSG per dendrite)"]
    g, vl = epsp(D, mid_l, reb["dendritic"], amp=amp)
    _, vm = epsp(D, mid_m, reb["dendritic"], amp=amp)
    _, vb = epsp(D, mid_l, reb["dendritic"], amp=amp, site2=mid_m)
    res["D_summation"] = {
        "amplitude": float(amp),
        "unilateral_peaks": [float(vl.max()), float(vm.max())],
        "bilateral_peak": float(vb.max()),
        "sum_of_waveforms_peak": float((vl + vm).max()),
        "ratio": float(vb.max() / (vl + vm).max()),
    }
    print("D", res["D_summation"], flush=True)

    # E. coincidence window with bilateral dendritic inputs
    E, curves = {}, {}
    for kname, _ in kinetics:
        curves[kname] = collect(E_jobs[kname])
        E[kname] = {
            f"margin_{m}": float(W_jobs[kname, m].result()[0] * 1e3)
            for m in (0.005, 0.03)
        }
        print("E", kname, E[kname], flush=True)
    res["E_window_bilateral_dendritic_us"] = E

    # F. EPSG-pair threshold vs delay at the soma, lumped vs dendritic
    F = {k: collect(jobs) for k, jobs in F_jobs.items()}
    res["F_soma_pair_curve"] = {
        "delays_ms": fd.tolist(),
        **{k: v.tolist() for k, v in F.items()},
        "max_rel_diff": float(np.max(np.abs(F["dendritic"] / F["lumped"] - 1))),
    }
    print(
        "F max relative difference",
        res["F_soma_pair_curve"]["max_rel_diff"],
        flush=True,
    )

    # G. somatic spike (Scott protocol), dendritic model
    rb = rb_job.result()
    mults = (1.5, 3.0) if a.quick else (1.5, 2.0, 3.0)
    amp_jobs = {
        k: pool.submit(somatic.ap_amplitude, cell_d, rb * k) for k in mults
    }

    def amp_or_none(r: somatic.SpikeAmplitude) -> float | None:
        # None when the soma has no distinct inflection at that step
        return None if r.amplitude is None else float(r.amplitude)

    res["G_somatic_spike"] = {
        "rheobase_pA": float(rb),
        "amplitudes_mV": {
            str(k): amp_or_none(j.result()) for k, j in amp_jobs.items()
        },
    }
    print("G", res["G_somatic_spike"], flush=True)

    # what the figure draws: B's waveforms (normalised, within its window)
    # and E's curves; F's are in F_soma_pair_curve
    res["B_traces"] = {}
    for label, (g, v) in traces.items():
        keep = (g - 5 >= -0.1) & (g - 5 <= 2.5)
        res["B_traces"][label] = {
            "t_ms": _compact(g[keep] - 5),
            "v_norm": _compact(v[keep] / v.max()),
        }
    res["E_curves"] = {
        "delays_ms": delays.tolist(),
        **{k: v.tolist() for k, v in curves.items()},
    }
    # imported here rather than at the top: pool workers re-import this script,
    # and only the main process draws
    from msoaxon import plotting

    plotting.agg()
    plotting.save(draw(res, vars(a)), out / "dendrites", data=res, args=vars(a))
    print(f"saved {out}/dendrites.png, .pdf and .json")


if __name__ == "__main__":
    main()
