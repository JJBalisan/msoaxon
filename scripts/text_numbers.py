"""Recomputes the numbers in the pages' running text that no table has (#28).

    uv run scripts/text_numbers.py --out-dir figures/text_numbers
    uv run scripts/text_numbers.py --only unstable_rests coupling

    uv run scripts/text_numbers.py --store tests/text_numbers_computed.json

The last writes the computed values that tests/test_text_numbers.py checks
(run it after any change to a section's code or quotes). It needs a checkout
of the repository: the source package has no docs/.

Each section below quotes the page with a kind in braces where a number
stands, and computes those numbers in the same order. The numbers compared
are read from the pages that held PYTHON.md's text (scripts/manual.py,
docs/); only KNOWN, and the fixed numbers inside the quotes,
repeat any. It prints every number that the models now print differently. A
number may differ from the computed one by its kind's tolerance (KINDS) plus
half a unit of its last digit; a bound is taken literally. The exit status is
1 if one is further off, if nothing was computed for one, or if a section
compares more or fewer than its count; the script stops if a quote is not on
the page, or if a value that a smallest or a largest is taken of is missing.
KNOWN holds the numbers that are further off and wait for a decision, each for
one printed and one computed value only.

What it does not notice: an edit within the tolerance (it is listed, but the
exit status stays 0), a bound made looser, and a number outside the quotes.

Not here, because another script writes them or a table repeats them: what
scripts/publish_tables.py, resonance.py, dendrites.py, coincidence_window.py,
initiation_site.py, somatic_spike.py and benchmark_search.py print. Not
covered at all: what exact mode gave, timings, other simulators' errors and
the history of earlier versions.

MATLAB original: https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m
(the other MATLAB files: the same address with their name)
"""

import argparse
import contextlib
import dataclasses
import importlib.util
import json
import math
import pathlib
import re
import sys
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, NamedTuple

import numpy as np

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _common,
    _fast,
    _solve,
    coincidence as co,
    constants,
    initiation,
    measure,
    multi,
    resonance,
    somatic,
    synaptic,
    two,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
# (relative, absolute) tolerance by kind; the kinds without a row in P3 must
# print the same. P3 is in
# https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/design/rust-port.md
KINDS = {
    "nS": (2e-4, 0.0),  # P3c
    "pA": (2e-4, 0.0),  # P3a
    # a threshold less another (check_published.py's "rise"): each term is
    # near 100 nS, so 2e-4 of the rise itself would be 30 times tighter than
    # P3c is for the terms
    "rise nS": (0.0, 0.01),
    "us": (0.0, 0.5),  # P3d
    "mV": (0.0, 0.06),  # P3e: a spike amplitude only; a rest is "="
    "MOhm": (1e-3, 0.0),  # P3f
    "Hz": (0.0, 2.0),  # P9, as the next
    "train Hz": (0.0, 6.0),
    # the change of one window against another: no P3 row, so as printed
    "% us": (0.0, 0.0),
    "=": (0.0, 0.0),
    "unstable": (0.0, 0.0),  # as "=", or still on the rest: see UNSTABLE_REST
    "<": (0.0, 0.0),  # "under": the value is below the number
    "<=": (0.0, 0.0),  # "at most", "within"
}


# A run that starts exactly on an unstable rest without input (the
# 2-compartment cell at -58 mV, node 13) stays on it or falls off it by what
# the platform's rounding does: Windows falls to -71.7 mV by 15 ms, x86 and
# ARM Linux stay at -58. Both are true of the model; no tolerance fits, so a
# number of kind "unstable" passes if the run is still on the rest (and the
# page prints what it prints, UNSTABLE_PRINTED: a changed page value fails
# whatever the run does), or if it prints as the page does.
UNSTABLE_REST = -58.0
UNSTABLE_PRINTED = "-71.7"
ON_THE_REST = 0.01  # mV

# The stored value of a number given in % or points may differ from the one
# computed now by this much [points] (tests/test_text_numbers.py): such a
# number is a difference of two computed quantities, each of which carries the
# noise of its searches (rel_tol 1e-4) and of the solver (rtol 1e-8) and
# differs between platforms in its fourth digit (4e-4 of the quantity on ARM
# Linux), so the difference moves by 100 * 2 * 5e-4. A 1% error in one of the
# quantities moves it by about 1 point and is caught. The comparison with the
# page does not use this.
DIFFERENCE_ALLOWANCE = 0.1

# The numbers (from 1, as the quotes give them) that are the difference of
# two computed quantities, section by section: each is percent(a, b) of two
# runs or searches in that section's function, which carry the noise above.
# A count's share (initiation_sites, detector_choices: 30 of 80), a ratio
# (two_parameters), a rest, a bound on a search for a target (axonal_na 10:
# 0.002 against the allowance's 0.1) and the like are NOT here. The numbers
# that Between and Implied(difference=True) extras give are, by their flags.
DIFFERENCES = {
    "spike_criterion": (12, 13, 14, 15),  # percent(threshold/peak/window, ...)
    "relative_criteria": (*range(7, 9), *range(16, 29)),  # percent(window, ...)
    "rest_at_58": (4, 7),  # -percent(b, a) of two rheobases
    "resonance_text": (3, 4, 12),  # percent(steady, low), percent(largest, ...)
    "impedance_settings": (1, 2, 3),  # abs(percent(z, base))
    "hillock": (4, 5, 6, 7),  # abs(percent(fn(third), fn(fourth)))
    "train_length": (1, 2, 3, 4, 5, 6),  # -percent(after, x), by falls()
}


class Known(NamedTuple):
    """A number outside its tolerance: what it must print and compute."""

    printed: str
    computed: float
    tolerance: float  # of computed, absolute
    why: str


# (section, number from 1), and the point where one number stands for several
KNOWN: dict[tuple[str | int, ...], Known] = {}

REB = {"rebalance_rest": True}
GOLDWYN = {k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"}
CELLS = (Multi(), Two(), Two(-58.0, params=GOLDWYN))
HALF = co.Relative(0.5)
# the searches of the windows that the page gives at several rtol: the
# default 1e-4 moves a window by up to 0.2 us (solver jitter: "The BDF
# integrator in Rust")
FINE_SEARCH = {"rel_tol": 1e-6, "delay_tol": 1e-6}
MYOGA = (0.1, 0.3)  # ms
# run only if --only names them
SLOW = ("train_length", "random_sweep")


class Between(NamedTuple):
    """Values that must all lie in a printed range, each by itself."""

    first: int  # the number, from 1, of the range's lower end
    values: dict[str, float]  # by point


class Implied(NamedTuple):
    """What the text says without printing a number, or a note if no values."""

    text: str  # for the record
    printed: str = ""  # the number the words stand for; must print the same
    values: dict[str, float] | None = None  # by point
    difference: bool = False  # a percent change of two computed quantities


# a tuple, or a dict by point, where one printed number stands for several;
# then what is implied
Extra = Implied | Between
Numbers = Sequence[float | tuple[float, ...] | dict[str, float] | Extra]
SECTIONS: dict[str, tuple[Callable[[], Numbers], tuple[str, ...]]] = {}
COUNTS: dict[str, int] = {}  # how many values each section compares


def quotes(*texts: str, count: int) -> Callable[..., Any]:
    """Registers a section: its quotes, and the function that computes them.

    Args:
        *texts: The quotes.
        count: How many values it compares, all points of a number counted.
    """

    def register(fn: Callable[[], Numbers]) -> Callable[[], Numbers]:
        SECTIONS[fn.__name__] = fn, texts
        COUNTS[fn.__name__] = count
        return fn

    return register


def finite(values: Iterable[float]) -> list[float]:
    """The values, if there are any and none is missing.

    min(), max() and a comparison pass over a nan without a word, so every
    value that one of them decides on comes through here.

    Raises:
        ValueError: If there are none, or one is not finite.
    """
    found = list(values)
    if not found or not all(math.isfinite(x) for x in found):
        raise ValueError(f"a value is missing: {found}")
    return found


def smallest(values: Iterable[float]) -> float:
    """The smallest of finite()."""
    return min(finite(values))


def largest(values: Iterable[float]) -> float:
    """The largest of finite()."""
    return max(finite(values))


def crossing(
    at: float, x: Sequence[float], *curves: Sequence[float]
) -> list[float]:
    """Each curve where x is `at`.

    Raises:
        ValueError: If a value is missing, or x does not rise through `at`;
            np.interp would give an end or any number then.
    """
    x, *curves = (finite(values) for values in (x, *curves))
    if not (x[0] <= at <= x[-1] and (np.diff(x) > 0).all()):
        raise ValueError(f"no single crossing of {at} in {x}")
    return [float(np.interp(at, x, y)) for y in curves]


def pages() -> str:
    """The pages that hold PYTHON.md's old text, as one (scripts/manual.py)."""
    path = REPO / "scripts" / "manual.py"
    spec = importlib.util.spec_from_file_location("manual", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.text(REPO)


def script(name: str) -> Any:
    """Loads another of the scripts."""
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


checked = script("checked_run")  # every trace that is read here comes from it


def threshold(cell: Any, criterion: Any = co.FACTOR) -> float:
    """The coincident threshold [nS]."""
    return co.coincident_threshold(cell, 0.0, criterion=criterion)


def window(cell: Any, margin: float = 0.03, **kw: Any) -> float:
    """The coincidence window [us]."""
    return 1e3 * co.coincidence_window(cell, margin, **kw).width


def percent(new: float, old: float) -> float:
    """The change from old to new [%]."""
    return 100 * (new / old - 1)


def pair(cell: Any, amp: float) -> Any:
    """A run (t, x) of one coincident pair at the soma."""
    return checked.run(cell, "EPSGpair", 5.0, 5.0, amp, 20.0)


def params(v0: float = -68.0, node: int = 3, **kw: Any) -> two.TwoCptParams:
    """The two-compartment model's parameters."""
    return two.get_params(v0, node, 1, "active-full", **kw)


@quotes(
    "somatic.rheobase_current(Two()) # {pA} pA",
    "Multi(tol=1e-11)).rin_peak # {MOhm} MΩ",
    "active, at rest | {MOhm} MΩ at the end of a 40 ms step (\"steady\"; held "
    "for 3 s the h current lowers it to 2.1 MΩ), ~{MOhm} MΩ peak with the "
    "leak rebalanced at −68 mV",
    "as in the dendrites table); {MOhm} / {MOhm} MΩ for the default membrane, "
    "whose soma is at {=} mV when the step starts, where the",
    "(compartment 45) settles about {=} mV away from it, the soma under {<} mV",
    count=9,
)
def cell_values() -> Numbers:
    """The code examples' values, and the default cell's drift from v0."""
    cell = CELLS[0]
    tight = measure.passive_response(Multi(tol=1e-11))
    balanced = measure.passive_response(Multi(membrane=REB))
    default = measure.passive_response(cell)
    # the default membrane drifts for seconds: -68.13 mV where the step starts
    # (5 ms), -68.08 at 200 ms, -68.04 settled
    t, x = checked.run(cell, "step", 5.0, 199.0, 0.0, 200.0)
    soma = x[:, 0]
    return [
        somatic.rheobase_current(CELLS[1]),
        *(tight.rin_peak, balanced.rin_steady, balanced.rin_peak),
        *(default.rin_steady, default.rin_peak, np.interp(5.0, t, soma)),
        *(abs(x[-1, 44] + 68), np.abs(soma + 68).max()),
    ]


@quotes(
    "as in `scripts/kv7_deprivation.py` | +{=} mV | {pA} pA |",
    "Jing et al. 2025, Table 1 | {=} mV | {pA} pA |",
    "The rebalanced control has {=} mV and {pA} pA (45 compartments",
    count=6,
)
def deprived_ais() -> Numbers:
    """The exporter's Kv7 variants: the AIS's leak reversal, the rheobase."""
    neuroml = script("export_neuroml").VARIANTS
    name = "multi_kv7_deprivation_{}".format
    out = []
    for knobs in (
        neuroml[name("klt_density")].knobs,
        neuroml[name("jing_21.9nS")].knobs,
        REB,
    ):
        leak = multi.membrane(-68.0, **knobs).vlk[1]
        out += [leak, somatic.rheobase_current(Multi(membrane=knobs))]
    return out


@quotes(
    "scipy and Rust give 199.05 and {us} µs for the 3% window, 167.38 and "
    "{us} for `GOLDWYN_2019`'s ({us} at rtol 1e-10 with both searches at "
    "1e-6) and 215.26 and {us} for the Myoga EPSG at the 50% criterion. "
    "`GOLDWYN_2019`'s rheobase is 2069.6 "
    "and {pA} pA",
    "(`passive_response`'s default −2 pA step) is {MOhm} MΩ and at rtol "
    "1e-10 {MOhm}, so its first four digits are settled",
    "on a grid of 20001 points it is {=} ms at 1e-6 and {=} at 1e-8 and "
    "1e-10, and on `passive_response`'s default grid {=}, {=} and {=}. The "
    "golden tolerance",
    count=13,
)
def native_digits() -> Numbers:
    """The Rust side of the comparison with 1.x's exact mode."""
    _, cell, goldwyn = CELLS

    def passive(tol: float, n: int = 200001) -> measure.Passive:
        return measure.passive_response(Two(tol=tol), n_grid=n)

    fine = [passive(tol) for tol in (1e-6, 1e-8, 1e-10)]
    return [
        window(cell),
        window(goldwyn),
        window(dataclasses.replace(goldwyn, tol=1e-10), **FINE_SEARCH),
        window(cell, epsg_tau=MYOGA, criterion=HALF),
        somatic.rheobase_current(goldwyn),
        *(x.rin_peak for x in fine[1:]),
        passive(1e-6, 20001).tau,
        tuple(passive(tol, 20001).tau for tol in (1e-8, 1e-10)),
        *(x.tau for x in fine),
    ]


@quotes(
    "only node 45 has a positive leading eigenvalue at −68 mV ({=} /ms)",
    "from node {=}, with gaps, at −65 mV, from node {=} at −62 mV and from "
    "node {=} at −60 and −58 mV ({=} /ms at node 6, {=} at node 13, {=} at "
    "node 45)",
    "node 4 does not, at −55 mV ({=} /ms) and −50 mV ({=} /ms)",
    "a slow mode at {=} to {=} /ms, and the least unstable rest found, node "
    "{=} at −65 mV, at +{=} /ms",
    "on Windows it is at {unstable} mV by 15 ms",
    count=15,
)
def unstable_rests() -> Numbers:
    """The two-compartment rests: leading eigenvalues by v0 and node."""
    lead = {
        (v, node): two._leading_eigenvalue(params(v, node))
        for v in (-68.0, -65.0, -62.0, -60.0, -58.0, -55.0, -50.0)
        for node in range(2, 46)
    }
    finite(lead.values())
    grows = {k: x for k, x in lead.items() if x > 0}
    steady = [x for x in lead.values() if x <= 0]
    least = min(grows, key=grows.__getitem__)
    # TwoCpt.m's uncalibrated value, given by hand: what the text is about
    cell = Two(-58.0, node=13, params={"gNa2": 140.0})
    t, x = checked.run(cell, "step", 5.0, 10.0, 0.0, 20.0)
    return [
        lead[-68.0, 45],
        *(smallest(n for v, n in grows if v == at) for at in (-65, -62)),
        tuple(smallest(n for v, n in grows if v == at) for at in (-60, -58)),
        *(lead[-58.0, n] for n in (6, 13, 45)),
        *(lead[v, 4] for v in (-55.0, -50.0)),
        *(largest(steady), smallest(steady), least[1], grows[least]),
        np.interp(15.0, t, x[:, 1]),
    ]


@quotes(
    "soma's resting conductance ({=}%): at node 3 and 10 MΩ, {=} nS at −68 mV, "
    "close to that soma's {=} "
    "nS, and {=} nS at −58 mV",
    "at the {=} nS default, −58 mV, 8.5 MΩ",
    "`gNa1` {=} against {=} nS, {=}×; `gKLT1` {=}×; `gh1` {=}×), so its",
    "this one is {=} pF against {=} pF, coupled by {=} nS",
    "about {=}× the available somatic Na that was measured",
    count=14,
)
def two_parameters() -> Numbers:
    """Conductances and capacitances that two.get_params derives."""
    a, b = params(), params(-58.0)
    targets = {k: v for k, v in GOLDWYN.items() if k != "gKHT"}
    goldwyn = params(-58.0, **GOLDWYN)
    soma = multi.LUMPED.g_kht[0] * multi.LUMPED.sa[0]
    available = [constants.hinf(-68.0), constants.hinf(-58.0, 77.0)]
    return [
        *(100 * constants.KHT_FRAC[0], a.gKHT, soma, b.gKHT),
        params(-58.0, **targets).gKHT,
        *(b.gNa1, a.gNa1, b.gNa1 / a.gNa1),
        *(b.gKLT1 / a.gKLT1, b.gh1 / a.gh1),
        *(goldwyn.cap2, goldwyn.cap1, goldwyn.gC),
        available[0] / available[1],
    ]


@quotes(
    "| 3 | −68 mV | {nS} nS (default membrane) | {nS} nS |",
    "| 3 | −58 mV | {nS} nS (`rebalance_rest=True`) | {nS} nS |",
    "| 4 | −68 mV | {nS} nS (node 3's) | {nS} nS |",
    "| 5 | −68 mV | {nS} nS (node 3's) | {nS} nS |",
    "the digits shown except at node 4, {nS} nS against scipy's 78.91",
    "within {<=}% of the target here",
    "where {nS} nS reproduces the 45-compartment threshold at node 3",
    "its threshold is {nS} nS against the rebalanced 45-compartment model's "
    "{nS} nS, which about {nS} nS would match",
    "coincidence.calibrated_gna2(Two(v0=-58.0), target).gNa2 # {nS} ``` The "
    "table",
    "−58 mV ({nS} nS) gives about {nS} nS for `TwoCpt.m` at −58 mV ({nS} nS, "
    '"Quirks kept on purpose"), and {nS} nS with',
    "where 119 nS gives a pair threshold of {nS} nS",
    "barely matters ({nS} nS and {pA} pA at `gKHT=0` against {nS} nS and {pA} "
    "pA at the",
    count=24,
)
def axonal_na() -> Numbers:
    """The calibrated axonal Na, and the thresholds around it."""
    multi_cell, cell, goldwyn = CELLS
    low = threshold(multi_cell)
    high = threshold(Multi(-58.0, membrane=REB))
    at58 = Two(-58.0)
    out, miss = [], []
    for target, c in (
        (low, cell),
        (high, at58),
        (low, Two(node=4)),
        (low, Two(node=5)),
    ):
        found = co.calibrated_gna2(c, target)
        out += [target, found.gNa2]
        miss.append(abs(percent(found.threshold, target)))
    own = co.calibrated_gna2(goldwyn, high).gNa2
    targets = {k: v for k, v in GOLDWYN.items() if k != "gKHT"}
    with_kht = Two(-58.0, params=targets)
    pair0 = threshold(goldwyn)
    return [
        *(
            *out,
            out[5],
            largest(miss),
            out[1],
            threshold(at58),
            high,
            out[3],
            out[3],
        ),
        *(high, out[3], out[3], own, pair0),
        *(pair0, somatic.rheobase_current(goldwyn)),
        *(threshold(with_kht), somatic.rheobase_current(with_kht)),
    ]


@quotes(
    "(at 1e4 nS it is {nS} and {nS} nS)",
    "the threshold at (0.1, 0.1) does fall ({nS} nS at 2e4 nS)",
    "runs from `couple12` {=} at `couple21` 0.1 to {=} at 0.775, with "
    "g_Na^ref from {=} to {=} nS along it",
    count=7,
)
def coupling() -> Numbers:
    """The coupling plane's ends, and the contour of the 45-cpt window."""
    reference = script("coupling_plane_ref")

    def weak(c: float, g_na: float) -> float:
        knobs = {"couple12": c, "couple21": c, "gNa2": g_na}
        return threshold(Two(params=knobs))

    contour = []
    for back in (0.1, 0.775):
        grid = [x for x in np.arange(0.775, 0.88, 0.025) if x >= back]
        points = []
        for forward in grid:
            knobs = {"couple12": float(forward), "couple21": back}
            g_na = co.calibrated_gna2(
                Two(params=knobs),
                reference.GOLDWYN_EPSG_PEAK_NS,
                bracket=reference.BRACKET,
            ).gNa2
            width = window(Two(params={**knobs, "gNa2": g_na}))
            points.append((width, forward, np.log(g_na)))
        width, forward, log_g = zip(*points, strict=True)
        c12, log_g = crossing(reference.MULTI_WINDOW_US, width, forward, log_g)
        contour.append((c12, math.exp(log_g)))
    (c_low, g_low), (c_high, g_high) = contour
    ends = [weak(0.1, 1e4), weak(0.2, 1e4), weak(0.1, 2e4)]
    return [*ends, c_low, c_high, g_low, g_high]


@quotes(
    "rises smoothly through 10 mV ({mV}, {mV}, {mV}, {mV}, {mV} mV at −1%, "
    "−0.1%, 0, +0.1%, +1% of "
    "threshold)",
    "10 mV is about {=}% of their spike ({=} mV of axon − soma)",
    "10 mV is about {=}% of its spike ({=} mV)",
    "grows smoothly from {mV} to {mV} mV between 0.9× and 1.5× threshold",
    "moves its coincident threshold by −{=}% or +{=}%. Its windows are "
    "robust, though: they move by at most {<=}%. - A fixed",
    "The height is flat (within {<=}%) from 1.5× to 3× threshold",
    count=17,
)
def spike_criterion() -> Numbers:
    """What 10 mV means in each model."""
    thresholds = [threshold(cell) for cell in CELLS]
    heights = [co.axon_spike_height(cell) for cell in CELLS]

    def peak(which: int, factor: float) -> float:
        _, x = pair(CELLS[which], factor * thresholds[which])
        return (x[:, 1 if which else 2] - x[:, 0]).max()

    goldwyn = CELLS[2]
    spread = [
        abs(percent(peak(i, k), heights[i]))
        for i in (0, 1, 2)
        for k in (1.5, 2.0, 2.5, 3.0)
    ]
    width = window(goldwyn)
    moved = [
        abs(percent(window(goldwyn, criterion=c), width)) for c in (5.0, 15.0)
    ]
    return [
        *(peak(1, 1 + x) for x in (-0.01, -0.001, 0.0, 0.001, 0.01)),
        tuple(1000 / x for x in heights[:2]),  # "their": both default models
        tuple(heights[:2]),
        *(1000 / heights[2], heights[2]),
        *(peak(2, 0.9), peak(2, 1.5)),
        -percent(threshold(goldwyn, 5.0), thresholds[2]),
        percent(threshold(goldwyn, 15.0), thresholds[2]),
        *(largest(moved), largest(spread)),
    ]


@quotes(
    "the 3% windows go {us} → {us}, {us} → {us} and {us} → {us} µs",
    "The 0.5% windows narrow by {% us}–{% us}% for the 45-compartment and",
    "`GOLDWYN_2019`'s 3% window is {us} µs at 1e-8, {us} at 1e-9 and {us} at "
    "1e-10 (`TwoCpt.m`'s: {us}, {us}, {us}). Those",
    "0.0114 nS or 0 gives {us} µs either way at rtol 1e-9",
    "raises their coincident thresholds {=}–{=}% and rheobases {=}–{=}%, and "
    "narrows their 3% windows by at most {<=}%: about",
    "narrows the window by {=}–{=}% (−{% us}% at 10 mV, −{% us}% at 50%)",
    "the 3% windows change by at most {<=}% ({<=}% for `GOLDWYN_2019`)",
    "up to {<=}%, and `GOLDWYN_2019`'s by −{=}% at 25%",
    count=34,
)
def relative_criteria() -> Numbers:
    """The criteria relative to the spike's height, and the solver's jitter."""
    criteria = (co.FACTOR, HALF)
    goldwyn = CELLS[2]
    out = [
        window(c, epsg_tau=MYOGA, criterion=k) for c in CELLS for k in criteria
    ]
    narrow = [
        -percent(window(c, 0.005, criterion=HALF), window(c, 0.005))
        for c in CELLS[:2]
    ]
    at = {
        (i, k): (threshold(c, k), window(c, criterion=k))
        for i, c in enumerate(CELLS)
        for k in (co.FACTOR, co.Relative(0.25), HALF, co.Relative(0.75))
    }

    def moves(i: int, k: Any, which: int) -> float:
        return percent(at[i, k][which], at[i, co.FACTOR][which])

    sides = (co.Relative(0.25), co.Relative(0.75))
    vs = [-percent(at[2, k][1], at[0, k][1]) for k in criteria]
    half = [moves(i, HALF, 0) for i in (0, 1)]
    narrowing = {
        model: -moves(i, HALF, 1) for i, model in enumerate(("multi", "two"))
    }
    finite(narrowing.values())
    rheobase = [
        percent(
            *(
                somatic.rheobase_current(c, criterion=k)
                for k in (HALF, co.FACTOR)
            )
        )
        for c in CELLS[:2]
    ]
    without = dataclasses.replace(goldwyn, tol=1e-9)  # its gKHT is 0
    tiny = Two(-58.0, params={**GOLDWYN, "gKHT": 0.0114}, tol=1e-9)
    return [
        *(*out, smallest(narrow), largest(narrow)),
        *(
            window(dataclasses.replace(c, tol=tol), **kw)
            for c, kw in (
                (goldwyn, {"rel_tol": 1e-6, "delay_tol": 1e-6}),
                (CELLS[1], {}),
            )
            for tol in (1e-8, 1e-9, 1e-10)
        ),
        (window(tiny), window(without)),
        *(smallest(half), largest(half)),
        *(smallest(rheobase), largest(rheobase)),
        narrowing,
        *(smallest(vs), largest(vs)),
        *vs,
        largest(abs(moves(i, k, 1)) for i in (0, 1) for k in sides),
        largest(abs(moves(2, k, 1)) for k in sides),
        largest(abs(moves(i, k, 0)) for i in (0, 1) for k in sides),
        -moves(2, sides[0], 0),
        Between(21, {"10 mV": vs[0], "50%": vs[1]}),
        Implied(
            "each 3% window narrows, and none widens",
            "0",
            {model: x <= 0 for model, x in narrowing.items()},
        ),
    ]


@quotes(
    "node 3 rests {=} mV below the soma, {=}% of the 10 mV, and node 45 rests "
    "{=} mV below it",
    "by about {=}% ({pA} → {pA} pA at V½ −62.5) and {=}% ({pA} → {pA} pA at "
    "−77)",
    "(node 5 rests at {=} mV, node 45 at {=} mV)",
    "fire at {Hz} Hz with no input (node 45 swings from {=} to +{=} mV), "
    "which the soma sees as a {=} mV ripple",
    "once the cable rests above {=} mV",
    count=16,
)
def rest_at_58() -> Numbers:
    """The 45-compartment cell at -58 mV, with its axon at -68 and at -58."""
    rest = multi.membrane(-58.0, **REB).v_rest
    offset = -58.0 - rest[2]
    moved = []
    for vhalf in (-62.5, -77.0):
        cell = Multi(-58.0, membrane={"soma_na_vhalf": vhalf, **REB})
        a, b = (
            somatic.rheobase_current(cell, criterion=c)
            for c in (co.FACTOR, round(co.FACTOR - offset, 2))
        )
        moved += [-percent(b, a), a, b]

    def cable(v: float) -> Multi:
        return Multi(v, membrane={**REB, "axon_rest": v})

    def unstable(v: float) -> bool:
        mem = multi.membrane(v, **REB, axon_rest=v)
        jacobian, _ = multi.rest_jacobian(mem)
        return largest(np.linalg.eigvals(jacobian).real) > 0

    low, high = -62.0, -59.0
    while high - low > 1e-3:
        middle = (low + high) / 2
        low, high = (low, middle) if unstable(middle) else (middle, high)
    # 2 pA to leave the unstable rest
    t, x = checked.run(
        cable(-58.0), "step", 5.0, 10.0, 2.0, 300.0, max_step=0.05
    )
    t, x = t[t >= 100], x[t >= 100]
    last = x[:, 44]
    up = initiation._crossings(t, last, -20.0)
    return [
        *(offset, 10 * offset, -58.0 - rest[44], *moved, rest[4], rest[44]),
        *(1e3 * (len(up) - 1) / (up[-1] - up[0]), last.min(), last.max()),
        *(np.abs(x[:, 0] + 58).max(), high),
    ]


def ais_rises(t: Any, x: Any, spikes: Sequence[Any]) -> list[float]:
    """When the AIS rises steepest in each spike [ms]; nan if it has none.

    The page's rule for a site holds here too: a compartment that rises no
    faster than the soma did is following the EPSP and does not count.
    """
    own = {
        s.times[44]: s.time
        for s in initiation.spike_sites(t, x, reference=45, labels=("AIS",))
    }
    return [own.get(*finite([s.times[44]]), math.nan) for s in spikes]


@quotes(
    "(60 nS pair: soma {=} ms, AIS {=} ms)",
    "The AIS leads node 1 by about {=} µs when it initiates",
    "Of {=} spikes that started beyond the AIS",
    "runs, {=} had no AIS upstroke at all",
    "and {=} of the other {=} led the AIS by under 10 µs",
    "at 1.03–1.05× node 1 leads the AIS by {=}–{=} µs",
    "the others are searched: {=}% for 0.4 ms, {=}% for 0.6 ms (used), {=}% "
    "for 0.8 ms and {=}% for "
    "1.0 ms",
    "The AIS leads the last node by {=}–{=} ms for a pair at 1.25× to 3× "
    "threshold",
    count=15,
)
def initiation_sites() -> Numbers:
    """The AIS against node 1, and how far ahead of the last node to look."""
    cell = CELLS[0]
    t, x = pair(cell, 60.0)
    half = [
        initiation._crossings(t, v, (v[0] + v.max()) / 2)[0]
        for v in (x[:, 0], x[:, 2])
    ]
    amp = threshold(cell)

    def times(factor: float) -> tuple[float, float, float]:
        """The steepest rise of the AIS, node 1 and the last node [ms]."""
        run = pair(cell, factor * amp)
        spikes = initiation.spike_sites(*run)
        ((ais,), (spike,)) = ais_rises(*run, spikes), spikes
        return tuple(finite([ais, spike.times[4], spike.times[44]]))

    ais, node, _ = times(1.25)
    ties = [1e3 * (x[0] - x[1]) for x in map(times, (1.03, 1.04, 1.05))]
    ahead = [x[2] - x[0] for x in map(times, np.arange(5, 13) / 4)]

    def sustained(freq: float, g_e: float, seed: int) -> Any:
        syn = synaptic.SynParams(
            t_end=200.0, syn_freq=freq, gE=g_e, random_in=seed
        )
        return checked.run(cell, "Synaptic", 5.0, 200.0, 0.0, 200.0, syn=syn)

    seeds = (1396, 1, 2)
    weak = [sustained(350.0, 0.65e7, seed) for seed in seeds]
    others = [sustained(500.0, 1.3e7, seed) for seed in seeds]
    others.append(sustained(200.0, 0.65e7, seeds[0]))
    leads = []  # of a site beyond the AIS
    for run in weak + others:
        beyond = [s for s in initiation.spike_sites(*run) if s.compartment > 3]
        rises = ais_rises(*run, beyond)
        leads += zip(rises, [s.time for s in beyond], strict=True)
    # a nan here is an AIS without an upstroke, which the text counts
    own = finite(x - at for x, at in leads if not math.isnan(x))
    shares = []
    for lead in (0.4, 0.6, 0.8, 1.0):
        found = [s for r in weak for s in initiation.spike_sites(*r, lead=lead)]
        shares.append(100 * initiation.site_fractions(found).distal)
    return [
        *(*half, 1e3 * (node - ais), len(leads), len(leads) - len(own)),
        *(sum(x < 0.01 for x in own), len(own)),
        *(smallest(ties), largest(ties)),
        *(*shares, smallest(ahead), largest(ahead)),
    ]


@quotes(
    "half the coincident threshold | {us} µs (2-compartment: {us} µs) |",
    count=2,
)
def epsp_half_width() -> Numbers:
    """The somatic EPSP's full width at half its height above the rest."""
    out = []
    for cell in CELLS[:2]:
        t, x = pair(cell, 0.5 * threshold(cell))
        v = x[:, 0]
        half = (np.interp(5.0, t, v) + v.max()) / 2
        (up,) = initiation._crossings(t, v, half)
        (down,) = initiation._crossings(t, -v, -half)
        out.append(1e3 * (down - up))
    return out


@quotes(
    "**Valid range: about {=}× to {=}× rheobase** (multi and two models",
    count=4,
)
def somatic_range() -> Numbers:
    """The steps, x rheobase, where both models' spike has an inflection."""
    steps = np.arange(20, 121) / 20
    ranges, gaps = [], {}
    for model, cell in zip(("multi", "two"), CELLS[:2], strict=True):
        rheobase = somatic.rheobase_current(cell)
        good = []
        for k in steps:
            spike = somatic.ap_amplitude(cell, k * rheobase)
            if spike.distinct:
                good.append(k)
        ranges.append((smallest(good), largest(good)))
        between = (steps >= good[0]) & (steps <= good[-1])
        gaps[model] = between.sum() - len(good)
    return [
        largest(a for a, _ in ranges),
        smallest(b for _, b in ranges),
        Implied("no step between without an inflection", "0", gaps),
    ]


@contextlib.contextmanager
def doubled_tauw(factor: float = 2.0) -> Iterator[None]:
    """KLT's activation time constant times `factor` in every mode.

    No knob of the models does this alone (`rate` scales every gate), so
    the time constant's own function and the constants that the extension
    takes are scaled for the duration; both are put back on leaving, and the
    caches of runs made with them are emptied (they are keyed by the cell).
    """
    real_tauw, real_gating = constants.tauw, _fast._gating

    def tauw(V: Any, q: float = 1.0) -> Any:
        return factor * real_tauw(V, q)

    def gating(mem: Any = None) -> dict[str, float]:
        found = real_gating(mem)
        for name in ("tauw_num", "tauw_c"):
            found[name] *= factor
        return found

    # the quiet-prefix caches are keyed by the cell, not by these constants
    _solve.clear_quiet_cache()
    constants.tauw, _fast._gating = tauw, gating
    try:
        yield
    finally:
        constants.tauw, _fast._gating = real_tauw, real_gating
        _solve.clear_quiet_cache()


@quotes(
    "for the 45-compartment model ({MOhm} against {MOhm} MΩ, which raises Q by "
    "{=}%) and {=}% above it for "
    "the 2-compartment one",
    "about {=} nS of KLT slope conductance at −68 mV on {=} pF, with τ_w {=} "
    "ms, and KLT is {=}% of its resting conductance",
    "brings the resonance to {Hz}–{Hz} Hz",
    "resonates at about {Hz} Hz, so the KLT fractions",
    "within {<=}% of its minimum over 415–450 Hz (sine) and 420–450 Hz (EPSG)",
    count=12,
)
def resonance_text() -> Numbers:
    """The impedance at 20 Hz, why the model resonates so high, the minima."""
    low, steady = (
        [f(cell) for cell in CELLS[:2]]
        for f in (
            lambda c: abs(resonance.soma_impedance(c, 20.0)),
            lambda c: measure.passive_response(c).rin_steady,
        )
    )
    soma = multi.LUMPED
    # klt_to_leak="slope" adds the steady-state current's slope to the leak
    leak = multi.membrane(-68.0, klt_to_leak="slope").g_lk[0]
    heavy = soma.cap.copy()
    heavy[0] *= 2
    heavy = dataclasses.replace(soma, cap=heavy, key=("soma capacitance x2",))

    def peak(cell: Any, **kw: Any) -> float:
        found = resonance.subthreshold_resonance_scan(cell, workers=1, **kw)
        finite(np.abs(found.z))  # the scan passes over a missing one
        return found.f_res

    def slow_klt_peak() -> float:
        with doubled_tauw():
            return peak(CELLS[0])

    flat = []
    for fn, freqs in (
        (resonance.sine_threshold_current, (415.0, 420.0, 430.0, 440.0, 450.0)),
        (
            resonance.epsg_train_threshold_conductance,
            (420.0, 430.0, 440.0, 450.0),
        ),
    ):
        at = [fn(CELLS[0], f) for f in freqs]
        flat.append(percent(largest(at), smallest(at)))
    return [
        *(low[0], steady[0], percent(steady[0], low[0])),
        percent(low[1], steady[1]),
        *((leak - soma.g_lk[0]) * soma.sa[0], soma.cap[0] * soma.sa[0]),
        *(constants.tauw(-68.0), 100 * constants.KLT_FRAC[0]),
        peak(Multi(morph=heavy)),
        # |Z| of the third cell falls only 1.7% within 50 Hz of its peak, so
        # the number of cycles shows: 528.8 Hz with the usual 10, 529.4 Hz
        # with 40
        *(slow_klt_peak(), peak(CELLS[2], cycles=40), largest(flat)),
    ]


@quotes(
    "It changes by at most {<=}% when one setting is changed at a time (5 to "
    "80 pA, 30 to 100 ms of settling, 4 to 20 cycles; 20 to 800 Hz, both "
    "models) and by at most {<=}% at 350 Hz; with several changed together, "
    "by up to {=}% at 20 Hz",
    count=3,
)
def impedance_settings() -> Numbers:
    """How far the stimulus and the analysis move the soma's impedance."""
    settings = [
        {"amp": a, "settle": s, "cycles": c}
        for a in (5.0, 20.0, 80.0)
        for s in (30.0, 100.0)
        for c in (4, 10, 20)
    ]
    usual = {
        "amp": resonance.AMP,
        "settle": resonance.SETTLE,
        "cycles": resonance.CYCLES,
    }
    single: dict[str, float] = {}
    together: dict[str, float] = {}
    for model, cell in zip(("multi", "two"), CELLS[:2], strict=True):
        for f in (20.0, 50.0, 100.0, 200.0, 350.0, 500.0, 800.0):
            base = abs(resonance.soma_impedance(cell, f, **usual))
            for kw in settings:
                changed = sum(kw[k] != x for k, x in usual.items())
                if not changed or (changed > 1 and f not in (20.0, 350.0)):
                    continue
                z = abs(resonance.soma_impedance(cell, f, **kw))
                point = f"{model} {f:g} Hz {kw}"
                group = single if changed == 1 else together
                group[point] = abs(percent(z, base))

    def at(group: dict[str, float], f: str) -> float:
        return largest(x for k, x in group.items() if f" {f} Hz" in k)

    return [
        *(largest(single.values()), at(single, "350"), at(together, "20")),
        Implied(f"several at 350 Hz: {at(together, '350'):.3g}%"),
    ]


@quotes(
    "raises the threshold from {pA} pA (no AIS KHT) to {pA} pA",
    count=2,
)
def jing() -> Numbers:
    """What the axon compartment's KHT does to Jing et al.'s control."""
    deprivation = script("jing_deprivation")
    return [
        deprivation.smallest({**deprivation.CELL, "gKHT2": g}, 1)
        for g in (0.0, deprivation.GKHT2_CONTROL)
    ]


@quotes(
    "a 4 µm hillock adds about {=}% to the AIS's KLT",
    "at node 4 falls from {nS} to {nS} nS",
    "changes the threshold by {=}% and the spike height by {=}% at "
    "`ais_start=4` ({=}% and {=}% as `ais_start` goes to 0)",
    count=7,
)
def hillock() -> Numbers:
    """A 4 um hillock and its KLT, and what node 3 reads behind one."""
    morphs = [
        multi.with_axon(ais_start=4.0, hillock_klt=klt) for klt in (True, False)
    ]
    klt = morphs[0].g_klt * morphs[0].sa
    with_klt, without = (
        threshold(Multi(node=4, morph=m, membrane=REB)) for m in morphs
    )

    def misread(start: float) -> list[float]:
        morph = multi.with_axon(ais_start=start)
        third, fourth = (
            Multi(node=n, morph=morph, membrane=REB) for n in (3, 4)
        )
        return [
            abs(percent(fn(third), fn(fourth)))
            for fn in (threshold, co.axon_spike_height)
        ]

    share = 100 * klt[1] / klt[2:4].sum()
    return [share, with_klt, without, *misread(4.0), *misread(0.1)]


@quotes(
    "only {=} of {=} spikes get the same place",
    "In {=} of them the AIS has the earlier steepest rise (by {=} µs, median) "
    "and node 1 the earlier peak (by {=} µs)",
    "agree on {=} of {=} spikes at the weak drive and {=} of {=} at the "
    "default one",
    # the page: exact mode has one spike of the 164 elsewhere
    count=9,
)
def detectors() -> Numbers:
    """axon_geometry.py's two detectors, spike by spike."""
    geometry = script("axon_geometry")
    place = {2: "AIS", 3: "AIS", 5: "node 1", 7: "node 2"}
    base = geometry.make_cell({})
    both = geometry.PAIR_AT * threshold(base)
    margin = initiation.LEAD - geometry.conduction_ms(
        *geometry.pair_run(base, both), base.morph
    )

    def spikes(knobs: dict[str, float], g_e: float) -> list[tuple[Any, Any]]:
        cell = geometry.make_cell(knobs)
        run = geometry.pair_run(cell, geometry.PAIR_AT * threshold(cell))
        lead = margin + geometry.conduction_ms(*run, cell.morph)
        step = geometry.node_step_ms(cell, somatic.rheobase_current(cell))
        out: list[tuple[Any, Any]] = []
        for seed in geometry.SEEDS:
            t, x, _ = geometry.sustained_run(knobs, g_e, seed, geometry.T_END)
            ours = initiation.spike_sites(t, x, cell.morph, lead=lead)
            theirs = geometry.peak_sites(t, x, cell.morph, step)
            out += zip(ours, theirs, strict=True)
        return out

    def places(found: list[tuple[Any, Any]]) -> list[tuple[str, str]]:
        return [
            tuple(place.get(s.compartment, "beyond") for s in two_sites)
            for two_sites in found
        ]

    weak, default = geometry.DRIVES
    short = spikes({"ais_length": 14.0, "internode_length": 50.0}, default)
    labels = places(short)
    split = [
        (
            a.times[4] - np.nanmin(a.times[1:3]),
            np.nanmin(b.times[1:3]) - b.times[4],
        )
        for (a, b), at in zip(short, labels, strict=True)
        if at == ("AIS", "node 1")
    ]
    out = [sum(a == b for a, b in labels), len(labels), len(split)]
    out += list(1e3 * np.median(split, axis=0))
    for g_e in (weak, default):
        labels = places(spikes({}, g_e))
        out += [sum(a == b for a, b in labels), len(labels)]
    return out


@quotes(
    "**Spikes driven by EPSG pairs** measure {=}–{=} mV at 2× threshold",
    count=2,
)
def pair_spikes() -> Numbers:
    """somatic.ap_amplitude's inflection, on a pair at 2x threshold (#4)."""
    out = []
    for i, cell in enumerate(CELLS[:2]):
        amp = 2 * threshold(cell)
        t, x = pair(cell, amp)
        above = x[:, 1 if i else 2] - x[:, 0] >= co.FACTOR
        fires = smallest(t[above])
        end = fires + 2.0
        t, x = checked.run(cell, "EPSGpair", 5.0, 5.0, amp, end, max_step=0.005)
        grid = np.arange(5.001, end, 0.001)
        keep = (t > 5) & np.r_[True, np.diff(t) > 0]
        tk, vk = t[keep], x[keep, 0]
        v, bend = somatic._spline(tk, vk, np.r_[grid, tk])
        at_samples = bend[len(grid) :]
        v, bend = v[: len(grid)], bend[: len(grid)]
        peak = np.argmax(np.where(grid > fires - 0.3, v, -np.inf))
        first = max(5.0 + somatic.CHARGING, fires - somatic.LOOKBACK)
        search = np.flatnonzero((grid >= first) & (np.arange(len(v)) < peak))
        pick = search[np.argmax(finite(bend[search]))]
        ends = grid[search[0]], grid[search[-1]]
        # between the samples; None leaves it on the grid, as for a step
        _, start = somatic._sharpest(tk, vk, at_samples, grid[pick], ends) or (
            grid[pick],
            v[pick],
        )
        out.append(v[peak] - start)
    return [smallest(out), largest(out)]


def moved(old: tuple[int, int, int], new: tuple[int, int, int]) -> bool:
    """Whether a share differs, exactly: (spikes, at node 1 or 2, beyond).

    Raises:
        ValueError: If one has no spikes, so no share either.
    """
    (n, *at), (m, *to) = old, new
    if not (n and m):
        raise ValueError(f"no spikes: {old}, {new}")
    return any(a * m != b * n for a, b in zip(at, to, strict=True))


@quotes(
    "goes from {=} of {=} to {=} of {=} spikes at the weak drive (+{=} "
    "points, standard error about {=}) and from {=} of {=} to {=} of {=} at "
    "the default drive (+{=}, about {=}). So the rise",
    "The current step that gives the node-to-node time | 3× rheobase at the "
    "soma; mean over nodes 1 to 7, "
    "peak to peak | {=} points with the conduction time of the pair at 2× "
    "threshold; {=} "
    "with a time 25% longer and {=} with one 20% shorter |",
    "| A compartment without a peak in its window | passed over; the window "
    "stays at the last peak found | {=} points if the search stops there |",
    # the statements without a number that Implied has the values of, each
    # with its whole row: the same words in another row say something else
    "| The voltage at the seventh node that counts as a spike | 60 mV above "
    "rest | none at 40 or 80 mV |",
    "| Several peaks in a window | the highest | none with the first or the "
    "nearest |",
    "| Spikes whose peak first falls and then grows, which they count as "
    "distal | a node whose peak is lower than both the AIS's and the seventh "
    "node's | none: no spike here meets it |",
    "| Time of a peak between solver steps | vertex of a parabola through "
    "three samples; the −50 mV floor applies to that vertex | none with the "
    "floor on the sampled height |",
    "| Ties | the earliest peak in a window; the compartment nearest the "
    "soma | no tie in time occurred |",
    "at the default one. The rise from 150 to 50 µm is there in every noise "
    "seed",
    count=302,
)
def detector_choices() -> Numbers:
    """peak_sites on every geometry: other readings, diameters, seeds (#81)."""
    geometry = script("axon_geometry")
    # (geometry, drive, reading) -> per seed (spikes, at node 1 or 2, beyond)
    counts: dict[tuple[str, float, str], list[tuple[int, int, int]]] = {}
    tied: dict[str, int] = {}  # spikes of the taken reading with a tie in time
    points = {**geometry.LEHNERT, **geometry.LD}
    # what the table says changes nothing
    nothing: dict[str, dict[str, Any]] = {
        "rise 40 mV": {"rise": 40.0},
        "rise 80 mV": {"rise": 80.0},
        "first peak": {"pick": "first"},
        "nearest peak": {"pick": "nearest"},
        "without regrowth": {"regrowth": False},
        "floor on the sample": {"sampled": True},
    }
    for label, knobs in points.items():
        cell = geometry.make_cell(knobs)
        morph = cell.morph
        step = geometry.node_step_ms(cell, somatic.rheobase_current(cell))
        run = geometry.pair_run(cell, geometry.PAIR_AT * threshold(cell))
        steps = morph.labels.count("node") - 1
        readings = {
            "taken": {},
            "pair": {"step_ms": geometry.conduction_ms(*run, morph) / steps},
            "longer": {"step_ms": 1.25 * step},
            "shorter": {"step_ms": 0.8 * step},
            "stop": {"stop": True},
            **nothing,
        }
        for g_e in geometry.DRIVES:
            for seed in geometry.SEEDS:
                t, x, _ = geometry.sustained_run(
                    knobs, g_e, seed, geometry.T_END
                )
                for name, kw in readings.items():
                    found = geometry.peak_sites(
                        t, x, morph, **{"step_ms": step, **kw}
                    )
                    if name == "taken":
                        key = f"{label}, gE {g_e:g}"
                        tied[key] = tied.get(key, 0) + sum(
                            len(set(times)) < len(times)
                            for times in (
                                x.times[np.isfinite(x.times)] for x in found
                            )
                        )
                    at = initiation.site_fractions(found, morph)
                    n = at.n_spikes
                    counts.setdefault((label, g_e, name), []).append(
                        (n, round(n * at.distal), round(n * at.other))
                    )

    def shares(label: str, g_e: float, name: str) -> Any:
        n, near, beyond = np.sum(counts[label, g_e, name], axis=0)
        return 100 * np.array([near, beyond, near + beyond]) / n

    def change(name: str) -> float:
        return largest(
            abs(shares(a, g, name) - shares(a, g, "taken")).max()
            for a in points
            for g in geometry.DRIVES
        )

    out: list[Any] = []
    for g_e in geometry.DRIVES:
        pooled = [
            np.sum(counts[label, g_e, "taken"], axis=0)
            for label in (geometry.DEFAULT, "diameter 1.5 um")
        ]
        (n0, k0), (n1, k1) = ((n, a + b) for n, a, b in pooled)
        p0, p1 = k0 / n0, k1 / n1
        error = np.sqrt(p0 * (1 - p0) / n0 + p1 * (1 - p1) / n1)
        out += [k0, n0, k1, n1, 100 * (p1 - p0), 100 * error]
    out += [change(name) for name in ("pair", "longer", "shorter", "stop")]
    for name in nothing:
        pooled = {
            (a, g): [
                tuple(map(int, np.sum(counts[a, g, k], axis=0)))
                for k in ("taken", name)
            ]
            for a in points
            for g in geometry.DRIVES
        }
        share = {f"{a}, gE {g:g}": moved(*x) for (a, g), x in pooled.items()}
        out.append(Implied(f"{name}: no share moves", "0", share))
    flat = {}  # "there in every noise seed"
    for g_e in geometry.DRIVES:
        for seed, (n, a, b), (m, c, d) in zip(
            geometry.SEEDS,
            counts["all internodes 50 um", g_e, "taken"],
            counts["all internodes 150 um", g_e, "taken"],
            strict=True,
        ):
            if not (n and m):
                raise ValueError(f"no spikes: gE {g_e:g}, seed {seed}")
            flat[f"gE {g_e:g}, seed {seed}"] = (a + b) * m <= (c + d) * n
    return [
        *out,
        Implied("no tie in time of the followed peaks", "0", tied),
        Implied("no rise from 150 to 50 um", "0", flat),
    ]


def falls(short: Any, long: Any, coarse: Sequence[float]) -> dict[float, float]:
    """How far the threshold falls from one scan to another, by rate [%].

    At every coarse rate, and at those of the fine pass that both scans have.

    Raises:
        ValueError: If a scan lacks a coarse rate or a threshold, or has a
            rate twice.
    """
    for scan in (short, long):
        rates = finite(scan.freqs)
        if len(set(rates)) < len(rates) or not set(coarse) <= set(rates):
            raise ValueError(f"not every coarse rate once: {rates}")
        finite(scan.thresholds)
    after = dict(zip(long.freqs, long.thresholds, strict=True))
    before = dict(zip(short.freqs, short.thresholds, strict=True))
    return {f: -percent(after[f], x) for f, x in before.items() if f in after}


@quotes(
    "the 45-compartment thresholds fall {=}–{=}% (sine, most at 100 Hz) and "
    "{=}–{=}% (EPSG); the 2-compartment ones do not move, except the sines at "
    "100 Hz (down {=}%) and 150 Hz (down {=}%). The 45-compartment minima "
    "move from {Hz} to {Hz} Hz (sine) and {train Hz} to {train Hz} Hz (EPSG).",
    count=129,
)
def train_length() -> Numbers:
    """Trains of 50 and of 500 ms. Minutes: only with --only."""
    by_model: dict[str, dict[str, float]] = {"multi": {}, "two": {}}
    best = []
    scans = {
        "sine": (resonance.spike_resonance_scan, resonance.SINE_FREQS),
        "EPSG": (resonance.epsg_resonance_scan, resonance.EPSG_RATES),
    }
    for model, cell in zip(by_model, CELLS[:2], strict=True):
        for name, (fn, coarse) in scans.items():
            short, long = (fn(cell, workers=1, dur=d) for d in (50.0, 500.0))
            for f, x in falls(short, long, coarse).items():
                by_model[model][f"{model} {name} {f:g} Hz"] = x
            if model == "multi":
                best += [short.f_best, long.f_best]
    first, second = by_model.values()
    finite(first.values())
    ends: list[dict[str, float]] = []
    ranges = []
    for name in scans:
        moved = {
            p: x for p, x in first.items() if p.startswith(f"multi {name}")
        }
        # the first of those that do not move, whatever the last digits
        least = min(moved, key=lambda p: round(moved[p], 1))
        most = max(moved, key=moved.__getitem__)
        ends += [{least: moved[least]}, {most: moved[most]}]
        # the ends alone would hide a third one
        ranges.append(Between(len(ends) - 1, moved))
    return [
        *ends,
        *(second.pop(f"two sine {f} Hz") for f in (100, 150)),
        *best,
        Implied(
            "most at 100 Hz",
            "0",
            {"other sines above it": "multi sine 100 Hz" not in ends[1]},
        ),
        # where the page gives whole percents
        Implied(
            "the other 2-compartment trains do not move",
            "0",
            second,
            difference=True,
        ),
        *ranges,
    ]


@quotes(
    "sweep of {=} runs over stimuli, nodes and knobs",
    "(`scripts/random_sweep.py`), {=} of the {=} from a stable rest went past "
    "it at a sample point, by at "
    "most {<=} times, and none failed in either integrator. These {=} are "
    "of the 2-compartment model, and at a solver tolerance of 1e-12 the two "
    "integrators "
    "agree on them to under {<} times it",
    count=7,
)
def random_sweep() -> Numbers:
    """random_sweep.py: against tests/reference. Minutes: only with --only."""
    found = script("random_sweep").sweep(workers=1)
    past = found["past"]
    return [
        *(found["runs"], len(past), found["stable"], found["worst"]),
        sum(x["model"] == "Two" for x in past),
        largest(x["at_fine"] for x in past),
        Implied("none failed", "0", {"runs": len(found["failed"])}),
    ]


# --- comparing -------------------------------------------------------------


@quotes(
    "the 45-compartment model gives +{rise nS} nS at 1.0 ms and +{rise nS} nS "
    "at 0.75 ms, the two-compartment model +{rise nS} and +{rise nS} nS: "
    "{=} and {=} times Franken's",
    "the soma's KLT conductance is {=} to {=}% above its resting value",
    "the pre-pulse lowers the threshold instead, by {rise nS} nS at 1.0 ms "
    "and {rise nS} nS at 0.75 ms",
    "A 3 mV EPSP needs a pre-pulse of {nS} nS in the 45-compartment model and "
    "{nS} nS in the two-compartment one; without a pre-pulse the main EPSG "
    "fires the cell at {nS} and {nS} nS",
    "A pre-pulse of 7 nS makes an EPSP of {=} mV in the 45-compartment "
    "model and raises the threshold by {rise nS} nS at 1.0 ms and {rise nS} "
    "nS at 0.75 ms",
    count=17,
)
def franken_protocol() -> Numbers:
    """Franken et al 2015's pre-pulse in their protocol (#436).

    The searches are 100 times finer than the table's (rel_tol 1e-6), so
    that a rise, the difference of two thresholds near 100 nS, is known to
    about 1e-4 nS here and the page's tolerance is left for the platform.
    """
    franken = script("franken_prepulse")
    leads = (1.0, 0.75)
    rises, sizes, alone, klt = [], [], [], []
    for cell in CELLS[:2]:
        g_pre = franken.prepulse_size(cell, 3.0)
        th0, th = franken.thresholds(cell, g_pre, leads, rel_tol=1e-6)
        rises.append([x - th0 for x in th])
        sizes.append(g_pre)
        alone.append(th0)
        klt += [
            100 * (franken.left_at_onset(cell, lead, g_pre)["klt"] - 1)
            for lead in franken.LEADS
        ]
    leak = Multi(membrane={"klt_to_leak": "chord", **REB})
    g_leak = franken.prepulse_size(leak, 3.0)
    th0, th = franken.thresholds(leak, g_leak, leads, rel_tol=1e-6)
    paper = [franken.FRANKEN_NS[lead][0] for lead in leads]
    # a pre-pulse near the paper's rise in nS: its EPSP is not the paper's
    alone7, with7 = franken.thresholds(CELLS[0], 7.0, leads, rel_tol=1e-6)
    small = [franken.epsp(CELLS[0], 7.0), *(x - alone7 for x in with7)]
    return [
        *rises[0],
        *rises[1],
        *(x / y for x, y in zip(rises[0], paper, strict=True)),
        *(smallest(klt), largest(klt)),
        *(th0 - x for x in th),  # how far the pre-pulse lowers it
        *sizes,
        *alone,
        *small,
    ]


@quotes(
    "the 45-compartment model's centre moves by {us} µs with inhibition "
    "lagging by 0.1 ms and by +{us} µs with it leading by 0.6 ms, against "
    "Myoga's",
    "At −0.2 ms it moves by {us} µs; their best delay",
    "With Myoga's own reversal the same model gives {us} and +{us} µs",
    "each EPSG then needs {nS} nS with inhibition lagging by 0.1 ms and {nS} "
    "nS with it leading by 0.6 ms",
    count=7,
)
def myoga_60() -> Numbers:
    """The window's shift with Myoga et al 2014's 60 nS IPSG (#436).

    The 45-compartment model, at this package's reversal and at Myoga's.
    The searches are finer than the table's (FINE_SEARCH: 1e-6, and 1e-6 ms
    for the edges, where the table has 1e-4 and 1e-3 ms): the table's own
    searches leave a shift 0.3 us of play, most of the page's tolerance.
    """
    inhibition = script("inhibition_window")
    cell = inhibition.cells(-68.0)["45-compartment, KLT present"]
    tol, delay_tol = FINE_SEARCH["rel_tol"], FINE_SEARCH["delay_tol"]

    def run(dt: float | None, e_rev: float) -> tuple[float, float]:
        lo, hi, _, th0 = inhibition.edges(
            cell, dt, 60.0, tol, delay_tol, None, e_rev
        )
        return 1e3 * (lo + hi) / 2, th0

    centre0, _ = run(None, synaptic.IPSG_E_REV)
    ours = {dt: run(dt, synaptic.IPSG_E_REV) for dt in (0.1, -0.2, -0.6)}
    theirs = {dt: run(dt, -90.0) for dt in (0.1, -0.6)}
    return [
        ours[0.1][0] - centre0,
        ours[-0.6][0] - centre0,
        ours[-0.2][0] - centre0,
        theirs[0.1][0] - centre0,
        theirs[-0.6][0] - centre0,
        ours[0.1][1],
        ours[-0.6][1],
    ]


@quotes(
    "| 0 ms | {nS} nS | {nS} nS | {nS} nS |",
    "| 1 ms | {nS} nS | {nS} nS | {nS} nS |",
    "| 5 ms (the usual start) | {nS} nS | {nS} nS | {nS} nS |",
    count=9,
)
def event_start() -> Numbers:
    """The coincident threshold of two events by their time (#560)."""
    cells = (CELLS[0], Multi(membrane=REB), CELLS[1])
    return [
        co.coincident_threshold(cell, 0.0, events=(synaptic.Event(t),) * 2)
        for t in (0.0, 1.0, 5.0)
        for cell in cells
    ]


SLOT = re.compile(r"\{(.+?)\}")
NUMBER = r"([-\N{MINUS SIGN}]?[0-9]+(?:\.[0-9]+)?)"


def pattern(quote: str) -> str:
    """The regular expression of a quote, whose numbers are its groups.

    What stands beside a number is not guessed: it is the quote's own text,
    on both sides, so 1e38, 62.76*10**3 or 1,234 match no quote.

    Raises:
        ValueError: If the quote has no words before its first number or
            after its last one, or a number's own characters beside one.
    """
    texts = SLOT.split(quote)[::2]
    if len(texts) == 1:  # a statement in words alone
        return re.escape(quote)
    ends = all(re.search(r"[^\W\d_]", x) for x in (texts[0], texts[-1]))
    before = any(re.search(r"[0-9.,eE]$", x) for x in texts[:-1])
    after = any(re.match(r"[.,]?[0-9]", x) for x in texts[1:])
    if not ends or before or after or not all(texts):
        raise ValueError(f"a number needs the page's words beside it: {quote}")
    return NUMBER.join(re.escape(x) for x in texts)


def printed(page: str, quote: str) -> list[tuple[str, str]]:
    """The (kind, number) pairs of a quote, as the pages print them.

    A quote without a slot has none; it only has to be on the page.

    Raises:
        ValueError: If the quote is not on the page exactly once, or as
            pattern().
    """
    found = re.findall(pattern(quote), " ".join(page.split()))
    if len(found) != 1:
        raise ValueError(f"{len(found)} times on the page: {quote}")
    kinds = SLOT.findall(quote)
    if not kinds:
        return []
    numbers = (found[0],) if isinstance(found[0], str) else found[0]
    shown = [x.replace("\N{MINUS SIGN}", "-") for x in numbers]
    return list(zip(kinds, shown, strict=True))


def compare(kind: str, old: str, new: float) -> tuple[bool, bool]:
    """Whether new prints as old does, and whether it is within tolerance.

    A bound is compared as it stands, without the half digit.
    """
    if not math.isfinite(new):
        return False, False
    if kind == "range":
        ends = old.split("\N{EN DASH}")
        digits = max(len(x.partition(".")[2]) for x in ends)
        low, high = map(float, ends)
        return (low <= round(new, digits) <= high,) * 2
    if kind == "unstable" and abs(new - UNSTABLE_REST) <= ON_THE_REST:
        return False, old == UNSTABLE_PRINTED
    if kind == "unstable" and old != UNSTABLE_PRINTED:
        return False, False  # the page's value is the one there is
    value = float(old)
    if kind in ("<", "<="):
        return (new < value if kind == "<" else new <= value,) * 2
    digits = len(old.partition(".")[2])
    relative, absolute = KINDS[kind]
    same = float(f"{new:.{digits}f}") == value
    limit = max(relative * abs(value), absolute)
    margin = (limit + 0.5 * 10**-digits) * (1 + 1e-9) if limit else 0.0
    return same, same or abs(new - value) <= margin


def verdict(
    where: tuple[str | int, ...], kind: str, old: str, new: float
) -> tuple[bool, bool, str]:
    """compare(), and the note to print; KNOWN excuses only its own values."""
    same, within = compare(kind, old, new)
    known = KNOWN.get(where)
    if within or known is None:
        return same, within, "within tolerance" if within else "OUTSIDE"
    if old == known.printed and abs(new - known.computed) <= known.tolerance:
        return same, True, known.why
    return same, False, f"OUTSIDE, and not KNOWN's {known.computed:g}"


def by_point(value: Any) -> dict[str, float]:
    """The computed values of one printed number; "" names a single one."""
    if isinstance(value, tuple):
        value = {f"value {k}": x for k, x in enumerate(value, 1)}
    elif not isinstance(value, dict):
        value = {"": value}
    return {point: float(x) for point, x in value.items()}


def compute(name: str) -> tuple[list[dict[str, float]], list[Extra]]:
    """One section's numbers, and what follows them (a pool worker)."""
    with warnings.catch_warnings():
        # two rests are unstable on purpose
        warnings.simplefilter("ignore", _common.UnstableRestWarning)
        found = SECTIONS[name][0]()
    extra = [x for x in found if isinstance(x, Extra)]
    return [by_point(x) for x in found[: len(found) - len(extra)]], extra


def incomplete(
    name: str, extra: list[Extra], compared: list[dict[str, Any]]
) -> int:
    """Prints and counts what a section should have compared and did not."""
    slots = sum(len(SLOT.findall(q)) for q in SECTIONS[name][1])
    due = set(range(1, 1 + slots))
    due |= {i for i, x in enumerate(extra, 1 + slots) if x.values is not None}
    gaps = sorted(due - {x.get("number") for x in compared})
    for i in gaps:
        print(f"{name} {i}: nothing computed: OUTSIDE")
    values = sum("computed" in x for x in compared)
    if not values:  # notes are not comparisons: a section of notes failed
        print(f"{name}: no number was compared: OUTSIDE")
        return len(gaps) + 1
    if values == COUNTS.get(name, values):
        return len(gaps)
    print(f"{name}: {values} values compared, not {COUNTS[name]}: OUTSIDE")
    return len(gaps) + 1


def shown_numbers(page: str, name: str) -> list[tuple[str, str]]:
    """The (kind, number) pairs a section's quotes have on the page."""
    return [x for q in SECTIONS[name][1] for x in printed(page, q)]


def record_total(record: dict[str, list[dict[str, Any]]]) -> int:
    """How many values were compared; the notes are not (see record_notes)."""
    return sum("computed" in r for rows in record.values() for r in rows)


def record_notes(record: dict[str, list[dict[str, Any]]]) -> int:
    """How many notes the sections have: text, not a comparison."""
    return sum("note" in r for rows in record.values() for r in rows)


def judge(
    shown: dict[str, list[tuple[str, str]]],
    results: dict[str, tuple[list[dict[str, float]], list[Extra]]],
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Compares the computed values with the printed ones, and prints.

    This is main() without the model runs, so that a test can change the
    page and keep the values.

    Args:
        shown: Each section's (kind, number) pairs from shown_numbers().
        results: Each section's computed values and extras, as compute()
            returns them.

    Returns:
        The record of every value compared, and how many are outside.
    """
    record: dict[str, list[dict[str, Any]]] = {}
    bad = 0
    for name, (new, extra) in results.items():
        record[name] = [
            {"note": x.text} for x in extra if isinstance(x, Implied)
        ]
        old_new = [*zip(shown[name], new, strict=True)]
        first: dict[int, int] = {}  # of a range, by its number
        differences = set(DIFFERENCES.get(name, ()))
        for x in extra:
            if isinstance(x, Between) or x.difference:
                differences.add(1 + len(old_new))
            if isinstance(x, Between):
                ends = [old for _, old in shown[name][x.first - 1 :][:2]]
                old = "range", "\N{EN DASH}".join(ends)
                first[1 + len(old_new)] = x.first
            else:
                old = "=", x.printed
            old_new.append((old, by_point(x.values or {})))
        for i, ((kind, old), values) in enumerate(old_new, 1):
            for point, value in values.items():
                where = (name, i, point) if point else (name, i)
                same, passes, note = verdict(where, kind, old, value)
                bad += not passes
                record[name].append(
                    {
                        "number": i,
                        "point": point,
                        "kind": kind,
                        "printed": old,
                        "computed": value,
                        "same": same,
                        "outside": not passes,
                        **({"first": first[i]} if i in first else {}),
                        **({"difference": True} if i in differences else {}),
                    }
                )
                if not same:
                    at = " ".join(map(str, where))
                    print(f"{at} [{kind}]: {old} -> {value:.6g}: {note}")
        bad += incomplete(name, extra, record[name])
    if not record_total(record):
        print("nothing was compared")
        bad += 1
    return record, bad


STORED = ("number", "point", "computed", "kind", "printed", "difference")


def store(record: dict[str, list[dict[str, Any]]], path: pathlib.Path) -> None:
    """Writes the computed values of the sections in `record` to `path`.

    tests/test_text_numbers.py changes the page, not the model, and checks
    each number against these; it also computes them again and compares.
    The sections not in `record` stay as the file has them, so the slow ones
    are stored by a run of their own.
    """
    found = json.loads(path.read_text()) if path.exists() else {}
    for name, rows in record.items():
        found[name] = [
            {k: r[k] for k in (*STORED, "first") if k in r}
            for r in rows
            if "number" in r
        ]
    lines = [
        f' "{n}": [' + ",\n  ".join(json.dumps(r) for r in found[n]) + "]"
        for n in SECTIONS
        if n in found
    ]
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Computes the sections, compares them with the page and saves both.

    Raises:
        SystemExit: 1 if a number is outside its tolerance and is not what
            KNOWN has for it, or if a section did not compare its COUNTS.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/text_numbers")
    ap.add_argument("--only", nargs="+", choices=tuple(SECTIONS))
    ap.add_argument("--workers", type=int, help="processes (default: all)")
    ap.add_argument(
        "--quick", action="store_true", help="one section: a smoke test"
    )
    ap.add_argument(
        "--store",
        type=pathlib.Path,
        help="also write the computed values here (tests/text_numbers_"
        "computed.json); the other sections of the file stay",
    )
    a = ap.parse_args(argv)
    default = [name for name in SECTIONS if name not in SLOW]
    names = a.only or (["two_parameters"] if a.quick else default)
    text = pages()
    shown = {n: shown_numbers(text, n) for n in names}
    results = msoaxon.map_tasks(compute, names, a.workers)
    record, bad = judge(shown, dict(zip(names, results, strict=True)))
    print(
        f"{record_total(record)} numbers, {record_notes(record)} notes, "
        f"{bad} outside"
    )
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "text_numbers.json").write_text(json.dumps(record, indent=1))
    if a.store:
        store(record, a.store)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
