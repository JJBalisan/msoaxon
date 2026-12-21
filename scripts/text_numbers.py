"""Recomputes the numbers in PYTHON.md's running text that no table has (#28).

    uv run scripts/text_numbers.py --out-dir figures/text_numbers
    uv run scripts/text_numbers.py --only unstable_rests coupling

    uv run scripts/text_numbers.py --store tests/text_numbers_computed.json

The last writes the computed values that tests/test_text_numbers.py checks
(run it after any change to a section's code or quotes).

Each section below quotes the page with a kind in braces where a number
stands, and computes those numbers in the same order. The numbers compared
are read from PYTHON.md; only KNOWN, and the fixed numbers inside the quotes,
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
covered at all: exact mode's own values, timings, other simulators' errors and
the history of earlier versions.
"""

import argparse
import dataclasses
import importlib.util
import json
import math
import os
import pathlib
import re
import sys
import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Any, NamedTuple

import numpy as np

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _common,
    _fast,
    coincidence as co,
    constants,
    measure,
    multi,
    somatic,
    two,
)

REPO = pathlib.Path(__file__).resolve().parents[1]
# (relative, absolute) tolerance by kind: P3 in docs/design/rust-port.md; the
# kinds without a row there must print the same
KINDS = {
    "nS": (2e-4, 0.0),  # P3c
    "pA": (2e-4, 0.0),  # P3a
    "us": (0.0, 0.5),  # P3d
    "mV": (0.0, 0.06),  # P3e: a spike amplitude only; a rest is "="
    "MOhm": (1e-3, 0.0),  # P3f
    "=": (0.0, 0.0),
    "<": (0.0, 0.0),  # "under": the value is below the number
    "<=": (0.0, 0.0),  # "at most", "within"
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
# default 1e-4 moves a window by up to 0.2 us ("Native mode", solver jitter)
FINE_SEARCH = {"rel_tol": 1e-6, "delay_tol": 1e-6}
MYOGA = (0.1, 0.3)  # ms
# a tuple, or a dict by point, where one printed number stands for several
Numbers = Sequence[float | tuple[float, ...] | dict[str, float]]
SECTIONS: dict[str, tuple[Callable[[], Numbers], tuple[str, ...]]] = {}
COUNTS: dict[str, int] = {}  # how many values each section compares
NATIVE_ONLY = set()  # sections whose text is about native mode alone


def quotes(*texts: str, count: int, native: bool = False) -> Callable[..., Any]:
    """Registers a section: its quotes, and the function that computes them.

    Args:
        *texts: The quotes.
        count: How many values it compares, all points of a number counted.
        native: Whether its text is about native mode alone.
    """

    def register(fn: Callable[[], Numbers]) -> Callable[[], Numbers]:
        SECTIONS[fn.__name__] = fn, texts
        COUNTS[fn.__name__] = count
        if native:
            NATIVE_ONLY.add(fn.__name__)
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


def script(name: str) -> Any:
    """Loads another of the scripts."""
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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
    return msoaxon.run(cell, "EPSGpair", 5.0, 5.0, amp, 20.0)


def params(v0: float = -68.0, node: int = 3, **kw: Any) -> two.TwoCptParams:
    """The two-compartment model's parameters."""
    return two.get_params(v0, node, 1, "active-full", **kw)


@quotes(
    "somatic.rheobase_current(Two()) # {pA} pA",
    "Multi(tol=1e-11)).rin_peak # {MOhm} MΩ",
    "active, at rest | {MOhm} MΩ steady, ~{MOhm} MΩ peak with the leak "
    "rebalanced at −68 mV",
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
    t, x = msoaxon.run(cell, "step", 5.0, 199.0, 0.0, 200.0)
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
    "The rebalanced control has {=} mV and {pA} pA (native mode",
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
    "exact and native give 199.05 and {us} µs for the 3% window, 167.38 and "
    "{us} for `GOLDWYN_2019`'s ({us} at rtol 1e-10 with both searches at "
    "1e-6) and 215.26 and {us} for the Myoga EPSG at the 50% criterion. "
    "`GOLDWYN_2019`'s rheobase is 2069.6 "
    "and {pA} pA",
    "(`passive_step`'s default −2 pA step) is 4.8690 and {MOhm} MΩ; both give "
    "{MOhm} at rtol 1e-10",
    "on a grid of 20001 points it is {=} ms at 1e-6 and {=} at 1e-8 and "
    "1e-10, and on `passive_step`'s default grid {=}, {=} and {=}. The golden "
    "tolerance",
    native=True,
    count=13,
)
def native_digits() -> Numbers:
    """Native mode's side of the comparison with exact mode."""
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
    "native is at {=} mV by 15 ms",
    native=True,
    count=15,
)
def unstable_rests() -> Numbers:
    """The two-compartment rests: leading eigenvalues by v0 and node."""
    lead = {
        (v, node): two._leading_eigenvalue(params(v, node), None)
        for v in (-68.0, -65.0, -62.0, -60.0, -58.0, -55.0, -50.0)
        for node in range(2, 46)
    }
    finite(lead.values())
    grows = {k: x for k, x in lead.items() if x > 0}
    steady = [x for x in lead.values() if x <= 0]
    least = min(grows, key=grows.__getitem__)
    cell = Two(-58.0, node=13)
    t, x = msoaxon.run(cell, "step", 5.0, 10.0, 0.0, 20.0)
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
    "the digits shown except at node 4, {nS} nS against exact's 78.91",
    "within {<=}% of the target here",
    "where {nS} nS reproduces the 45-compartment threshold at node 3",
    "its threshold is {nS} nS against the rebalanced 45-compartment model's "
    "{nS} nS, which about {nS} nS would match",
    "coincidence.calibrated_gna2(target, Two(v0=-58.0)).gNa2 # {nS} ``` The "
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
        found = co.calibrated_gna2(target, c)
        out += [target, found.gNa2]
        miss.append(abs(percent(found.threshold, target)))
    own = co.calibrated_gna2(high, goldwyn).gNa2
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
                reference.GOLDWYN_EPSG_PEAK_NS,
                Two(params=knobs),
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


# --- comparing -------------------------------------------------------------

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
    ends = all(re.search(r"[^\W\d_]", x) for x in (texts[0], texts[-1]))
    before = any(re.search(r"[0-9.,eE]$", x) for x in texts[:-1])
    after = any(re.match(r"[.,]?[0-9]", x) for x in texts[1:])
    if not ends or before or after or not all(texts):
        raise ValueError(f"a number needs the page's words beside it: {quote}")
    return NUMBER.join(re.escape(x) for x in texts)


def printed(page: str, quote: str) -> list[tuple[str, str]]:
    """The (kind, number) pairs of a quote, as PYTHON.md prints them.

    Raises:
        ValueError: If the quote is not on the page exactly once, or as
            pattern().
    """
    found = re.findall(pattern(quote), " ".join(page.split()))
    if len(found) != 1:
        raise ValueError(f"{len(found)} times on the page: {quote}")
    numbers = (found[0],) if isinstance(found[0], str) else found[0]
    shown = [x.replace("\N{MINUS SIGN}", "-") for x in numbers]
    return list(zip(SLOT.findall(quote), shown, strict=True))


def compare(kind: str, old: str, new: float) -> tuple[bool, bool]:
    """Whether new prints as old does, and whether it is within tolerance.

    A bound is compared as it stands, without the half digit.
    """
    value = float(old)
    if not math.isfinite(new):
        return False, False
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


def compute(name: str) -> list[dict[str, float]]:
    """One section's numbers (a pool worker)."""
    with warnings.catch_warnings():
        # two rests are unstable on purpose
        warnings.simplefilter("ignore", _common.UnstableRestWarning)
        return [by_point(x) for x in SECTIONS[name][0]()]


def incomplete(name: str, compared: list[dict[str, Any]]) -> int:
    """Prints and counts what a section should have compared and did not."""
    _, texts = SECTIONS[name]
    slots = range(1, 1 + sum(len(SLOT.findall(q)) for q in texts))
    gaps = sorted(set(slots) - {x.get("number") for x in compared})
    for i in gaps:
        print(f"{name} {i}: nothing computed: OUTSIDE")
    values = sum("computed" in x for x in compared)
    if values == COUNTS.get(name, values):
        return len(gaps)
    print(f"{name}: {values} values compared, not {COUNTS[name]}: OUTSIDE")
    return len(gaps) + 1


def shown_numbers(page: str, name: str) -> list[tuple[str, str]]:
    """The (kind, number) pairs a section's quotes have on the page."""
    return [x for q in SECTIONS[name][1] for x in printed(page, q)]


def record_total(record: dict[str, list[dict[str, Any]]]) -> int:
    """How many values were compared."""
    return sum(len(x) for x in record.values())


def judge(
    shown: dict[str, list[tuple[str, str]]],
    results: dict[str, list[dict[str, float]]],
) -> tuple[dict[str, list[dict[str, Any]]], int]:
    """Compares the computed values with the printed ones, and prints.

    This is main() without the model runs, so that a test can change the
    page and keep the values.

    Args:
        shown: Each section's (kind, number) pairs from shown_numbers().
        results: Each section's computed values, as compute() returns them.

    Returns:
        The record of every value compared, and how many are outside.
    """
    record: dict[str, list[dict[str, Any]]] = {}
    bad = 0
    for name, new in results.items():
        record[name] = []
        for i, ((kind, old), values) in enumerate(
            zip(shown[name], new, strict=True), 1
        ):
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
                    }
                )
                if not same:
                    at = " ".join(map(str, where))
                    print(f"{at} [{kind}]: {old} -> {value:.6g}: {note}")
        bad += incomplete(name, record[name])
    if not record_total(record):
        print("nothing was compared")
        bad += 1
    return record, bad


STORED = ("number", "point", "computed", "kind", "printed")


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
            KNOWN has for it, or if a section did not compare its COUNTS;
            2 if --only names a section that the mode cannot run.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/text_numbers")
    ap.add_argument("--mode", choices=("exact", "fast", "native"))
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
    if a.mode is not None:  # the models read it; pool workers inherit it
        os.environ[_fast.MODE_ENV] = a.mode
    names = a.only or (["two_parameters"] if a.quick else list(SECTIONS))
    mode = _fast.effective(a.mode)
    asked = _fast.requested(a.mode)
    if asked in ("fast", "native") and mode != asked:
        ap.error(
            f"mode={asked} was asked for, but msoaxon-fast is not installed"
        )
    if mode != "native" and (left := [n for n in names if n in NATIVE_ONLY]):
        if a.only:
            ap.error(f"mode={mode} cannot run {left}: native mode only")
        print(f"skipped, about native mode only: {', '.join(left)}")
        names = [n for n in names if n not in NATIVE_ONLY]
    page = (REPO / "PYTHON.md").read_text(encoding="utf-8")
    shown = {n: shown_numbers(page, n) for n in names}
    results = msoaxon.map_tasks(compute, names, a.workers)
    record, bad = judge(shown, dict(zip(names, results, strict=True)))
    print(f"{record_total(record)} numbers, {bad} outside (mode={mode})")
    out = pathlib.Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "text_numbers.json").write_text(json.dumps(record, indent=1))
    if a.store:
        store(record, a.store)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
