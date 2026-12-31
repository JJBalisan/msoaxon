"""Spiking-threshold search (port of BinarySearch.m).

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/BinarySearch.m
(the other MATLAB files: the same address with their name)
"""

from collections.abc import Callable
from concurrent import futures
from typing import Any

from msoaxon import (
    _bisect,
    _checks,
    _common,
    _dispatch,
    _keywords,
    _parallel,
    _removed,
    models,
    multi,
    spiking,
    synaptic,
    two,
)

START = _common.START
T_END = _common.T_END
V0 = -68.0
MODEL_TYPE = "active-full"
INPUT_NODE = 1


@_checks.numbers_first
def sweep_setting(
    stim: str, i: int, epsg_pair_dt: float = 1 / 25
) -> tuple[float, synaptic.SynParams, float | None]:
    """Returns the settings of sweep point i, as BinarySearch.m sets them.

    Args:
        stim: The stimulus being swept.
        i: The sweep point, 1-indexed as in the MATLAB loop.
        epsg_pair_dt: Spacing of the second-EPSG delay [ms].

    Returns:
        (stop, syn, None). The third item was a fixed I ("Synaptic"
        pinned it to 0, which made the search report the ceiling). No
        stimulus fixes one now, so it is always None; it stays for
        callers that unpack three items.

    Raises:
        ValueError: If the threshold search doesn't support stim,
            "Synaptic" and "SynapticPair" included, or if i or
            epsg_pair_dt is not finite.
    """
    _checks.finite(i=i, epsg_pair_dt=epsg_pair_dt)
    syn = synaptic.SynParams(t_end=T_END)
    if stim == "step":
        return 15.0, syn, None
    if stim in ("ramp", "ramp2"):
        return 5 + i / 10, syn, None
    if stim == "sine":
        syn.sine_freq = i * 100
        return START + 1000 / (2 * syn.sine_freq), syn, None
    if stim == "EPSG":
        return 10.0, syn, None
    if stim == "EPSGpair":
        return (
            START + (i - 1) * epsg_pair_dt,
            syn,
            None,
        )  # stop = second EPSG onset
    raise ValueError(
        f"stim {_checks.quoted(stim)} is not supported by the threshold search"
    )


@_checks.numbers_first
def sweep_x(stim: str, i: int, epsg_pair_dt: float = 1 / 25) -> float:
    """Returns what sweep point i varies, for plotting.

    Args:
        stim: "ramp", "ramp2", "sine" or "EPSGpair".
        i: The sweep point, 1-indexed.
        epsg_pair_dt: Spacing of the second-EPSG delay [ms].

    Returns:
        The ramp top, the sine frequency, or the delay between the two
        EPSGs.

    Raises:
        ValueError: For a stimulus with no x-axis.
    """
    stop, syn, _ = sweep_setting(stim, i, epsg_pair_dt)
    if stim in ("ramp", "ramp2"):
        return stop
    if stim == "sine":
        return syn.sine_freq
    if stim == "EPSGpair":
        return (
            (i - 1) * epsg_pair_dt
        )  # stop - START, without the rounding of the subtraction
    raise ValueError(f"no x-axis for stim {_checks.quoted(stim)}")


def _search(
    spiked_at: Callable[..., bool],
    stim_type: str,
    i: int,
    factor: float,
    max_I: float,
    zoom: float,
    epsg_pair_dt: float,
) -> float:
    """Runs the halving search exactly as BinarySearch.m does it.

    But for one more run, with no input, after the first: no value it tests
    or returns depends on it (_bisect, #477). Returns the last tested value.

    Raises:
        ValueError: If zoom is not > 0.
        FiresWithoutInputError: If the run with no input spikes.
    """
    _bisect.check_positive("zoom", zoom)
    location, previous, distance, first = max_I, 0.0, max_I, 0.0
    while distance > zoom and location <= max_I:
        stop, syn, _ = sweep_setting(stim_type, i, epsg_pair_dt)
        I = location
        # BinarySearch.m counts spikes in the full trace (count_spikes). The run
        # now stops at the first spike, so an early end is that count being
        # nonzero: any sampled crossing is a sign change the terminal event
        # catches
        spiked = spiked_at(stim_type, START, stop, I, syn, factor)
        if previous == 0:  # the first run
            _bisect._check_quiet(
                spiked_at(stim_type, START, stop, 0.0, syn, factor)
            )
        tested = location
        first = location
        distance = abs((location - previous) / 2)
        location = location - distance if spiked else location + distance
        previous = tested
    return first


def _point(
    task: tuple[str, str, int, int, float, float, float, float, dict[str, Any]],
) -> float:
    """Searches one sweep point for one model.

    Module-level so worker processes can import it.
    """
    model, stim_type, i, node, factor, max_I, zoom, epsg_pair_dt, kw = task
    cell = models._Resolved(model, V0, node, {"model_type": MODEL_TYPE, **kw})
    stop, syn, _ = sweep_setting(stim_type, i, epsg_pair_dt)
    own = _bisect.Own()  # the search ends at its own solver failure

    def spiked_at(
        stim: str,
        start: float,
        stop: float,
        I: float,
        syn: synaptic.SynParams,
        factor: float,
    ) -> bool:  # the search only needs yes/no
        try:
            return _dispatch.spikes(
                cell,
                stim,
                start,
                stop,
                I,
                T_END,
                input_node=INPUT_NODE,
                syn=syn,
                factor=factor,
                _own=own,
            )
        except RuntimeError as e:
            own.failed_at(e, I)
            raise

    try:
        # every run in Rust (and none when the loop would run none)
        if max_I > zoom > 0:
            search = _dispatch.search(
                cell,
                stim_type,
                START,
                stop,
                max_I,
                T_END,
                input_node=INPUT_NODE,
                syn=syn,
                factor=factor,
                _own=own,
            )
            if search is not None:
                return search.halving(max_I, zoom)
        return _search(
            spiked_at, stim_type, i, factor, max_I, zoom, epsg_pair_dt
        )
    except RuntimeError as e:
        if not own.failed(e):
            raise
        unit = "nS" if stim_type in ("EPSG", "EPSGpair") else "pA"
        raise _dispatch.untested(e, max_I, unit, "max_amp") from e


@_keywords.checked
def halving_threshold(
    stim: str,
    n_points: int,
    node: int,
    criterion: float,
    max_amp: float,
    zoom: float = 1.0,
    epsg_pair_dt: float = 1 / 25,
    rounded: bool = True,
    workers: int | None = None,
    executor: futures.Executor | None = None,
    *,
    model_kw: dict[str, Any] | None = None,
) -> tuple[list[float], list[float]]:
    """Both models' thresholds by BinarySearch.m's halving search.

    A sweep runs both models at BinarySearch.m's own settings, so it
    takes no cell. Searches (seconds to minutes, not one run).
    BinarySearch.m tests location1 (the multi-compartment variable) in
    the second loop's while condition; here each search tests its own
    location.

    Args:
        stim: The stimulus being swept.
        n_points: The number of sweep points.
        node: The compartment compared with the soma, 1-indexed.
        criterion: The spike criterion: axon - soma [mV].
        max_amp: The search's starting value and ceiling.
        zoom: The search stops once its step is at most this.
        epsg_pair_dt: Spacing of the second-EPSG delay. BinarySearch.m
            uses 1/25; the EPSGpair_Thresholds*.jpg plots in the repo
            were made with 0.1 and 11 points. For "EPSGpair" the
            second EPSG of point i starts at 5 + (i - 1) *
            epsg_pair_dt ms and has to start within the run (0 to
            20 ms) at every point: refused before any run (#459).
        rounded: Apply BinarySearch.m's rounding (to 1 for EPSGpair, to
            10 otherwise).
        workers: Processes for the independent sweep points (default:
            all CPUs, or 1 in a process that multiprocessing started;
            1 runs in-process). Results are identical either way.
            Scripts that call this with workers != 1 need an
            `if __name__ == "__main__":` guard, since macOS starts worker
            processes by re-importing the main module.
        executor: An existing process pool to use instead (see
            _parallel.map_tasks).
        model_kw: Model keywords for every run, passed on to
            _dispatch.spikes: max_step, model_type (default
            "active-full"), ... The same dict reaches both models, so
            a keyword only one of them has (mem, morph for "multi";
            r1, tau_est for "two") fails in the other.

    Returns:
        (thresholds_multi, thresholds_two), one value per sweep point;
        max_amp where nothing fires below it, rounded like the other values
        unless rounded is False.

    Raises:
        ValueError: If zoom, criterion or max_amp is not > 0 and finite,
            zoom is not below max_amp (the search would run nothing and
            give 0), epsg_pair_dt is not finite, or n_points is not a whole
            number >= 0 (checked before any run), or if MSOAXON_MODE asks
            for a mode 2.0.0 removed.
        ValueError: If a cell fires with no input.
        RuntimeError: If the solver fails on a run; the message names the
            amplitude. Give a lower max_amp.
        TypeError: If model_kw has 1.x's mode.
    """
    _checks.check_environment()  # before the arguments, as since #321
    # The keywords as one dict, made once: it is what is checked here and
    # what reaches every run (a mapping that can be read once is read
    # once, and pairs in a list are keywords too)
    kw = dict(model_kw or {})
    _checks.refuse_mode(kw)
    _dispatch.refuse_handed_on(kw)
    # what both models are handed, before any run and with no point too
    _checks.handed_on(
        "model_kw", kw, "halving_threshold", multi.mso_axon, two.two_cpt
    )
    _checks.check_finite(
        criterion=criterion, max_amp=max_amp, epsg_pair_dt=epsg_pair_dt
    )
    for name, value in (
        ("zoom", zoom),
        ("criterion", criterion),
        ("max_amp", max_amp),
    ):
        _bisect.check_positive(name, value)
    if not zoom < max_amp:  # deep review B4
        raise ValueError(
            f"zoom must be below max_amp, got zoom={_checks.quoted(zoom)} and "
            f"max_amp={_checks.quoted(max_amp)}: the search's first step "
            "would be its "
            "last, with no run"
        )
    n_points = _checks.count("n_points", n_points, 0)
    if stim == "EPSGpair" and n_points > 1:
        # the last point's second EPSG is the furthest from the first (#459)
        onset = START + (n_points - 1) * epsg_pair_dt
        if not _checks.starts_in_run(onset, T_END):
            raise ValueError(
                f"epsg_pair_dt={_checks.quoted(epsg_pair_dt)} with "
                f"n_points={n_points} "
                f"puts the second EPSG of point {n_points} at {onset:g} ms, "
                f"outside the run (0 to {T_END:g} ms): the first EPSG "
                f"starts at {START:g} ms and the second of point i at "
                f"{START:g} + (i - 1) * epsg_pair_dt. Give a spacing or a "
                "number of points that keeps it inside"
            )
    # multi-compartment points first: they take ~10x longer, so starting them
    # early keeps the pool busy while the cheap two-compartment points fill the
    # gaps
    tasks = [
        (model, stim, i, node, criterion, max_amp, zoom, epsg_pair_dt, kw)
        for model in ("multi", "two")
        for i in range(1, n_points + 1)
    ]
    results = _parallel.map_tasks(_point, tasks, workers, executor)

    digits = 0 if stim == "EPSGpair" else -1
    finish = (
        (lambda v: spiking.matlab_round(v, digits))
        if rounded
        else (lambda v: v)
    )
    results = [finish(v) for v in results]
    return results[:n_points], results[n_points:]


__getattr__ = _removed.hook(__name__)
