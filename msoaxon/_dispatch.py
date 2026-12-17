"""One entry point for both models, used by the analysis code.

The analysis functions pick the model with model="multi" / "two".
"""

import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from msoaxon import (
    _checks,
    _deprecate,
    _fast,
    _solve,
    models,
    multi,
    synaptic,
    two,
)


def _warn_if_proximal_ais(
    model: str,
    node: int,
    mem: multi.Membrane | None,
    morph: multi.Morphology | None,
) -> None:
    """Warns when the analyses' default site is not the distal AIS.

    The analyses default to node 3, the distal AIS of the 45-compartment chain.
    A hillock moves everything after the soma up by one, so 3 is then the
    proximal AIS, which has a much smaller spike and a higher threshold.
    """
    if model != "multi" or node != 3:
        return
    shape = morph or (mem.morph if mem is not None else None)
    if shape and "hillock" in shape.labels:
        warnings.warn(
            "node 3 is the proximal AIS on a morphology with a hillock; the "
            "distal AIS, the analyses' default site, is node 4 there",
            stacklevel=4,  # run_model's caller, past its deprecation wrapper
        )


def warn_again(
    model: str, node: int, v0: float, input_node: int, model_kw: dict[str, Any]
) -> None:
    """Issues the warnings of a run whose result comes from a cache (#317).

    A Multi's unstable rest is not among them: its membrane's builder, or
    models._args, has warned.
    """
    _warn_if_proximal_ais(
        model, node, model_kw.get("mem"), model_kw.get("morph")
    )
    if model == "two":
        two.warn_rest(v0, node, input_node, model_kw)


@_deprecate.renamed("msoaxon.run")
def run_model(
    model: str,
    stim: str,
    start: float,
    stop: float,
    I: float,
    node: int,
    t_end: float,
    v0: float,
    input_node: int,
    syn: synaptic.SynParams | None = None,
    model_type: str = "active-full",
    mem: multi.Membrane | None = None,
    morph: multi.Morphology | None = None,
    input_node2: int | None = None,
    mode: str | None = None,
    **kw: Any,
) -> tuple[np.ndarray, np.ndarray] | _solve.Decision:
    """Runs mso_axon (model="multi") or two_cpt (model="two").

    Args:
        model: "multi" or "two".
        stim: The stimulus name (see mso_axon).
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        I: Stimulus amplitude.
        node: The compared compartment, 1-indexed.
        t_end: End of the run [ms].
        v0: Initial (and default leak reversal) potential [mV].
        input_node: Where the stimulus enters, 1-indexed.
        syn: Synaptic waveform settings (SynParams), or None.
        model_type: Which channels are active.
        mem: Channel overrides from multi.membrane(); multi only.
        morph: A multi-compartment morphology; multi only.
        input_node2: Second input site for "EPSGbilateral"; multi only.
        mode: "native", "fast", "exact" or None, as in mso_axon; both
            models take it, so a search over both can pass it in model_kw.
        **kw: Further model keywords (max_step, stop_on_spike, r1,
            tau_est, ...), passed on unchanged.

    Returns:
        The model's (t, x), or with the private _decide=True in kw its
        _solve.Decision (see mso_axon).

    Raises:
        ValueError: If model is neither "multi" nor "two", or if mem,
            morph or input_node2 is given with model="two" (they exist
            only in the multi-compartment model, so they are not
            silently dropped).
    """
    node = _checks.whole("node", node)
    _warn_if_proximal_ais(model, node, mem, morph)
    if model == "multi":
        return multi.mso_axon(
            stim,
            start,
            stop,
            I,
            node,
            model_type,
            t_end,
            v0,
            input_node,
            syn,
            mem=mem,
            morph=morph,
            input_node2=input_node2,
            mode=mode,
            **kw,
        )
    if model != "two":
        raise ValueError(f'model must be "multi" or "two", got {model!r}')
    given = [
        k
        for k, v in (
            ("mem", mem),
            ("morph", morph),
            ("input_node2", input_node2),
        )
        if v is not None
    ]
    if given:
        raise ValueError(
            f"{', '.join(given)} only apply to the multi-compartment model"
        )
    return two.two_cpt(
        stim,
        start,
        stop,
        I,
        node,
        model_type,
        t_end,
        v0,
        input_node,
        syn,
        mode=mode,
        **kw,
    )


def run(
    cell: models.Cell,
    stim: str,
    start: float,
    stop: float,
    amp: float,
    t_end: float,
    *,
    input_node: int = 1,
    syn: synaptic.SynParams | None = None,
    input_node2: int | None = None,
    **kw: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """One run of cell: run_model() with the cell's v0, node and options.

    The new API's msoaxon.run. No mode: MSOAXON_MODE selects it.

    Args:
        cell: The model (models.Multi or models.Two).
        stim: The stimulus name (see mso_axon).
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        amp: Stimulus amplitude (pA for a step).
        t_end: End of the run [ms].
        input_node: Where the stimulus enters, 1-indexed.
        syn: Synaptic waveform settings (SynParams), or None. Give its
            t_end: left out, a synaptic input ends at 20 ms.
        input_node2: Second input site for "EPSGbilateral"; Multi only.
            An error with any other stimulus.
        **kw: Further model keywords (max_step, stop_on_spike, ...).

    Returns:
        The model's (t, x): times [ms] and the state, compartment
        voltages [mV] in the first columns.

    Raises:
        TypeError: If kw holds mode.
        ValueError: As mso_axon and two_cpt.

    Warns:
        msoaxon.ShortInputWarning: If a synaptic input ends early because
            SynParams' t_end was left out.
    """
    if "mode" in kw:
        raise TypeError("run takes no mode; MSOAXON_MODE selects it")
    model, v0, node, model_kw = models._args(cell)
    return run_model(
        model,
        stim,
        start,
        stop,
        amp,
        node,
        t_end,
        v0,
        input_node,
        syn,
        input_node2=input_node2,
        **model_kw,
        **kw,
    )


# spikes() stops runs once the input is over and the run has settled (A1 in the
# search-speed plan), a heuristic (_solve.settled_event); False restores
# running every non-spiking run to t_end
STOP_WHEN_SETTLED = True


def settled_stop() -> bool:
    """Returns STOP_WHEN_SETTLED as this process sees it now.

    For pool workers, which _parallel.process_pool hands the parent's
    value at start (a forkserver worker would otherwise keep the import
    default), and for tests of that hand-over.
    """
    return STOP_WHEN_SETTLED


def axon_column(model: str, node: int) -> int:
    """Returns the state column of the compared compartment.

    Args:
        model: "multi" or "two".
        node: The compartment compared with the soma, 1-indexed (the
            two-compartment model has only the soma and one axon
            compartment, so `node` only sets its parameters).

    Returns:
        node - 1 in the multi-compartment model, 1 in the two-compartment
        model.
    """
    return _checks.whole("node", node) - 1 if model == "multi" else 1


def _margin_run(
    model: str,
    stim: str,
    start: float,
    stop: float,
    I: float,
    node: int,
    t_end: float,
    v0: float,
    input_node: int,
    syn: synaptic.SynParams | None,
    factor: float,
    kw: dict[str, Any],
    decide: bool | str = True,
) -> tuple[bool, float]:
    """Runs spikes()'s and response()'s model run and reads it out.

    Returns:
        (spiked, peak): whether the run ended before t_end with
        axon - soma above SPIKE_TEST_FRACTION * factor, and the largest
        axon - soma of the run [mV] (_solve.spike_decision; in native
        mode one Rust call, with no trajectory back).
    """
    out = run_model(
        model,
        stim,
        start,
        stop,
        I,
        node,
        t_end,
        v0,
        input_node,
        syn,
        stop_on_spike=factor,
        stop_when_settled=STOP_WHEN_SETTLED,
        _decide=decide,
        **kw,
    )
    if not isinstance(out, _solve.Decision):  # a stand-in's (t, x)
        out = _solve.spike_decision(
            *out, axon_column(model, node), factor, t_end
        )
    return out.spiked, out.peak


def response(
    model: str,
    stim: str,
    start: float,
    stop: float,
    I: float,
    node: int,
    t_end: float,
    v0: float,
    input_node: int,
    syn: synaptic.SynParams | None = None,
    *,
    factor: float,
    check_quiet: bool = False,
    **kw: Any,
) -> tuple[bool, float]:
    """Runs one stimulus and reports whether it spiked and how close it came.

    For a run that didn't spike the peak says how close it came, which
    lets a search interpolate towards the threshold instead of halving
    (_bisect.crossing); for one that did, the run stopped at the
    crossing, so the peak is ~factor. The settled stop nearly always
    keeps the peak: it ends runs whose axon - soma no longer grows.

    Args:
        model: "multi" or "two".
        stim: The stimulus name.
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        I: Stimulus amplitude.
        node: The compartment compared with the soma, 1-indexed.
        t_end: End of the run [ms].
        v0: Initial potential [mV].
        input_node: Where the stimulus enters, 1-indexed.
        syn: Synaptic waveform settings (SynParams), or None.
        factor: The spike criterion: axon - soma [mV].
        check_quiet: For a search's probe: raise if the cell fires before
            this run's first onset (#280). The run has the peak of that
            stretch at hand, so the check costs nothing.
        **kw: Further run_model keywords.

    Returns:
        (spiked, peak): whether compartment `node` rose `factor` mV
        above the soma before t_end (as in spikes()), and the largest
        axon - soma of the run [mV].

    Raises:
        _bisect.FiresWithoutInputError: With check_quiet, if axon - soma
            reaches `factor` before the first onset.
    """
    return _margin_run(
        model,
        stim,
        start,
        stop,
        I,
        node,
        t_end,
        v0,
        input_node,
        syn,
        factor,
        kw,
        "checked" if check_quiet else True,
    )


def search(
    model: str,
    stim: str,
    start: float,
    stop: float,
    I: float,
    node: int,
    t_end: float,
    v0: float,
    input_node: int,
    syn: synaptic.SynParams | None = None,
    *,
    factor: float,
    decide: str = "search",
    **kw: Any,
) -> _solve.Search | None:
    """response()'s runs as one search over the amplitude, all in Rust.

    Takes response()'s arguments (I is any amplitude: each probe sets its
    own) and, in native mode, returns a _solve.Search, (guess, ceiling,
    rel_tol) -> _bisect.smallest_crossing over response() at `factor`,
    with no run leaving Rust. In the other modes, or under a run_model
    stand-in, returns None: search with response() then.

    Every search whose first onset stays put calls this first, in every
    mode, because it also checks the cell once: in the stretch before the
    input starts, which the probes share and no probe's spike test sees,
    axon - soma must stay below `factor` (#280). Only that stretch is run
    here, and it is cached for the probes. A search whose first onset may
    move asks response() to check each probe instead. `decide` is
    "search", or "pairs" for the Search without the check, for trials.

    Raises:
        _bisect.FiresWithoutInputError: If the cell fires before the
            input starts.
    """
    if decide == "pairs" and _fast.effective(kw.get("mode")) != "native":
        return None
    out = run_model(
        model,
        stim,
        start,
        stop,
        I,
        node,
        t_end,
        v0,
        input_node,
        syn,
        stop_on_spike=factor,
        stop_when_settled=STOP_WHEN_SETTLED,
        _decide=decide,
        **kw,
    )
    return out if callable(out) else None


def spikes(
    model: str,
    stim: str,
    start: float,
    stop: float,
    I: float,
    node: int,
    t_end: float,
    v0: float,
    input_node: int,
    syn: synaptic.SynParams | None = None,
    *,
    factor: float,
    **kw: Any,
) -> bool:
    """Returns whether compartment `node` rises `factor` mV above the soma.

    The run stops at that first spike (stop_on_spike) or, once the input
    is over, once it has settled (stop_when_settled). Both
    end before t_end, so the final state tells them apart: a spike stop
    ends with axon - soma at `factor`, a settled stop at or below
    factor / 2 (see _solve.settled_event). The test sits at
    0.75 * factor (_solve.SPIKE_TEST_FRACTION), away from both: the
    settled event can fire exactly as axon - soma falls through
    factor / 2 (_solve.SETTLED_FRACTION), so testing at factor / 2
    itself misread three near-threshold ramp runs as spikes.

    Args:
        model: "multi" or "two".
        stim: The stimulus name.
        start: Stimulus start [ms].
        stop: Stimulus stop [ms].
        I: Stimulus amplitude.
        node: The compartment compared with the soma, 1-indexed.
        t_end: End of the run [ms].
        v0: Initial potential [mV].
        input_node: Where the stimulus enters, 1-indexed.
        syn: Synaptic waveform settings (SynParams), or None.
        factor: The spike criterion: axon - soma [mV].
        **kw: Further run_model keywords.

    Returns:
        True if the run spiked before t_end.
    """
    return _margin_run(
        model,
        stim,
        start,
        stop,
        I,
        node,
        t_end,
        v0,
        input_node,
        syn,
        factor,
        kw,
    )[0]


def event_trials(
    model: str,
    first: Sequence[synaptic.Event],
    node: int,
    t_end: float,
    v0: float,
    *,
    factor: float,
    **kw: Any,
) -> Callable[[Sequence[Sequence[synaptic.Event]]], list[tuple]] | None:
    """spikes() of "Events" runs at I = 1, one per event list, in one call.

    In native mode, f(event_lists): each list's (spiked, t_last) in Rust
    (_fast.Native.event_trials), every list checked first. Else (before
    running anything), or under a run_model stand-in, None.
    """
    if _fast.effective(kw.get("mode")) != "native":
        return None
    syn = synaptic.SynParams(t_end=t_end, events=tuple(first))
    run = run_model(
        *(model, "Events", 0.0, 0.0, 1.0, node, t_end, v0, 1, syn),
        stop_on_spike=factor,
        stop_when_settled=STOP_WHEN_SETTLED,
        _decide="trials",
        **kw,
    )
    if not callable(run):
        return None
    morph = kw.get("morph") or getattr(kw.get("mem"), "morph", multi.LUMPED)
    n_max = morph.n if model == "multi" else two.C.N_CPT  # as each checks

    def trials(event_lists: Sequence[Sequence[synaptic.Event]]) -> list[tuple]:
        for ev in event_lists:
            synaptic.check_events(tuple(ev), n_max, t_end)
        arrays = [synaptic.event_arrays(tuple(ev)) for ev in event_lists]
        return run(STOP_WHEN_SETTLED, [tuple(a.values()) for a in arrays])

    return trials


# the fields of multi.membrane()'s cache key, in order
_MEMBRANE_KEY = (
    "v0",
    "soma_klt_scale",
    "ais_klt_scale",
    "soma_na_vhalf",
    "rebalance_rest",
    "dendrite_klt_scale",
    "axon_rest",
    "ih_density_scale",
    "ih_vhalf",
    "ih_tau_scale",
    "na_act_vhalf",
    "na_act_slope",
    "dendrite_kht_scale",
    "temperature",
    "q10",
    "q10_conductance",
)


def _holding(applied: tuple[tuple[str, Any], ...] | None) -> str:
    """Names a morphology by the membrane() settings it already holds."""
    if applied is None:  # multi.Morphology.applied
        return "<settings not recorded>"
    return f"<holds {', '.join(f'{k}={v!r}' for k, v in applied)}>"


def describe(
    model: str,
    node: int,
    v0: float,
    mem: object = None,
    morph: object = None,
    **settings: object,
) -> str:
    """Names a model configuration, for error messages.

    Args:
        model: "multi" or "two".
        node: The compartment compared with the soma, 1-indexed.
        v0: Initial potential [mV].
        mem: Channel overrides from multi.membrane(), or None.
        morph: The morphology, or None; named only without mem, and only
            if it holds settings of an earlier membrane().
        **settings: Further settings to name, in order.

    Returns:
        E.g. "'multi', node=3, v0=-68.0, mem=membrane(v0=-68.0, ...)".
    """
    parts = [repr(model), f"node={node}", f"v0={v0}"]
    parts += [f"{k}={v!r}" for k, v in settings.items()]
    if mem is not None:
        knobs = ", ".join(
            f"{k}={v}" for k, v in zip(_MEMBRANE_KEY, mem.key, strict=False)
        )
        # the entries a key has only when set, as the M densities (#85)
        given = ()  # what the morphology came with (#302)
        for name, *values in mem.key[len(_MEMBRANE_KEY) :]:
            if name == "morph":
                given = tuple(values)
            else:
                knobs += f", {name}={tuple(values)}"
        # the settings of this membrane that only its morphology holds
        held = mem.morph.applied
        own = dict(held.changed()) if held is not None else {}
        for name in ("ais_cap_scale", "ais_leak_scale", "klt_to_leak"):
            value = None if name in dict(given) else own.get(name)
            if value is not None or name == "klt_to_leak":
                knobs += f", {name}={value!r}"
        if given or held is None:
            knobs += f", morph={_holding(given if held else None)}"
        parts.append(f"mem=membrane({knobs})")
    elif morph is not None:
        given = morph.applied.changed() if morph.applied else None
        if given or given is None:
            parts.append(f"morph={_holding(given)}")
    return ", ".join(parts)
