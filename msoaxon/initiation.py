"""Where each spike starts in the multi-compartment model (issue #80).

Lehnert et al 2014 (J Neurosci 34:5370) found that under sustained,
high-rate input 5-60% of spikes start at node 1 or 2 rather than in the
axon initial segment (AIS). Nothing here changes the model: this reads a
finished run (t, x) and says which compartment fired first.

The criterion. A spike is located by the time of steepest rise (peak dV/dt)
of each spike-generating compartment, and its site is the earliest of them.
Two simpler readouts fail:
- A fixed fraction of each compartment's own peak (or a dV/dt threshold)
  reports the soma. The input enters at the soma, so the EPSP half-rises
  before the AIS has fired (pair at 60 nS: soma 5.15 ms, AIS 5.33 ms), and a
  non-regenerative AIS compartment (peak 35 mV above rest) half-rises on the
  EPSP too.
- A fixed voltage level is meaningless across compartments: nodal spikes are
  ~100 mV, somatic ones ~10-40 mV, and under sustained input the baseline
  moves from spike to spike.
The steepest rise of a compartment that fires is its Na upstroke, which the
EPSP does not match, so the criterion is read on the compartments whose
membrane regenerates (labels in SITE_LABELS: "AIS" and "node") and never on
the soma, internodes or dendrites. Their times are still returned, as the
propagation profile. One more guard: a compartment next to the soma, shunted
by it, can rise faster on the EPSP than on a barely-threshold spike, so a
compartment whose steepest rise is no steeper than the soma's is following
the soma and is not eligible for that spike.

Spikes are found on a reference node, by default the most distal one: every
spike propagates there, so a spike is the reference rising `rise` mV above
its resting value (the first sample). Each spike's window runs from the
midpoint to the previous spike to the midpoint to the next, at most REACH
either side of the reference's rise. The reference's steepest rise in it is
the spike's; each compartment's steepest rise is then sought from LEAD before
that to 0.1 ms after it, so neither the EPSP ahead of the spike nor the next
input is mistaken for the upstroke. Slopes are those of a cubic spline through
the solver's samples, including samples outside the window. This makes the site
less sensitive to where the steps fall (issue #314). A peak of the slope counts
only if it stands out by more than 1e-7 of the reference's steepest rise:
a straight rise has no peak, but rounding in the spline makes tiny ones.
The splines leave out samples closer than 1e-5 ms to the last one they read; a
spike itself is found on all samples.

For the 45-compartment chain the site is the 1-indexed compartment: 2 or 3 is
the AIS, 5 node 1, 7 node 2 (Morphology.labels names them).

The order along the axon (#666). "Most distal", "node 1" and "the next
compartment down the axon" go by the cell's connections, counted from the
soma outwards, and not by the compartments' numbers: a chain numbered from
its far end is read as the same chain numbered from the soma. A morphology
of a class of your own is read in the order of its numbers, as before.

An axon with side branches (#640). A spike is read along one path. Where
the sites are on more than one branch, spike_sites reads those in line
with its `reference`: the sites on the way from the soma to the reference
(its chain of parents), and those beyond it. The sites of the other
branches are left out of the reading: none of them is named as the start,
though each Spike still holds their times. So give the `reference`, the
last node of the branch to read; with none, such a cell is refused, as
there is no one most distal node. A reference before the fork is refused
too, and so is a label of `labels` whose compartments are all off that
line. site_fractions numbers a node along its own way from the soma, the
nodes before the fork included: so two branches may each have a "node 2".
initiation_fractions has no reference to give and refuses such a cell:
give the compartments of the other branches labels of their own (labels
not in SITE_LABELS), and the main path is read alone.

`lead` must cover the conduction time from the start site to the reference
node. LEAD was tuned to the default axon, where the AIS leads the last node
by 0.35-0.4 ms. On an axon that conducts more slowly the default lead may be
too short: the true start then falls before the window, and a later
compartment is named (issue #444): give a longer `lead` there. A lead helps
only so far: the window never starts earlier than
REACH (1.5 ms) before the reference's rise through `rise`, nor than the
midpoint to the previous spike. Where the conduction time is longer than
that, or the spikes follow each other too closely, read the run with a
nearer reference node. initiation_fractions warns (ShortLeadWarning) when
its spikes show either, by a heuristic: a read without the warning is not
proven right (compare with a longer lead, and with a nearer reference where
the sites matter); spike_sites does not warn. A
wider window is not always the better one: with weak input it can take an
EPSP's peak in the AIS for the start of a spike.
"""

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from msoaxon import (
    _checks,
    _common,
    _fast,
    _keywords,
    _namespaces,
    _warn,
    models,
    multi,
    synaptic,
)

# The detector is in Rust, with numbers of its own (consts.rs): how long
# after the reference's rise it looks (0.1 ms), which slope peak is the rise,
# and the splines' padding, least peak and least spacing. The copies this
# module had of them (LAG, PEAK_FRAC, PAD, STAND_OUT, SPACING) set nothing
# and are gone (#438). REACH is a copy too for the detector, but this
# module reads it (_window_starts and a message), so setting it moves
# those and not the detector; tests/test_fast.py holds it equal to Rust's.
SITE_LABELS = ("AIS", "node")  # compartments that can be the initiation site
RISE = 60.0  # a reference spike: this far [mV] above its resting level
# A spike's wide window reaches this far [ms] either side of the reference's
# rise (and no further than the midpoints to the neighbouring spikes). Inside
# it the compartments' steepest rises are sought from LEAD before the
# reference's steepest rise to 0.1 ms after it. The AIS leads the last node by
# 0.35-0.4 ms in the 45-compartment chain; much beyond that an EPSP's own peak
# in the AIS starts to pass for the upstroke (the share of spikes that start
# at node 1 or 2 is flat for LEAD 0.4-0.6, then falls; docs/geometry.md,
# "Where a spike starts", says how to choose it for another axon).
REACH = 1.5
LEAD = 0.6
# The detector's own numbers (consts.rs), for the reader:
# - a slope peak must stand out by 1e-7 of the reference's steepest rise
#   (2000-2900 mV/ms in the published runs). Rounding in the spline gives
#   even a straight rise tiny peaks: up to 2e-8 of that, at the steps of
#   those runs. This does not bound the solver's own error. 1e-7 moves no
#   spike of the published runs; 1e-6 moves some.
# - a spline leaves out samples less than 1e-5 ms after its last one:
#   rounding of the voltage, 1.4e-14 mV, over a tiny step is a steep slope.
#   It is worst at an end of the spline, where a short step next to a long
#   one h sets the curve over both: about 1.4e-14 h / 1e-5^2, so 1e-5 mV/ms
#   for h = 0.1 ms, against the 2e-4 that the least peak asks for.
# initiation_fractions doubts a spike whose site rises this close [ms] to the
# start of its look-back window (_at_start, _doubts). Measured at gE 5e6 to
# 1.04e8, 200 to 600 Hz, seeds 1396 and 7, leads 0.6, 0.9, 1.5 and inf: on
# the default axon, with_dendrites(), with_axon(ais_length=24) and
# with_axon(ais_start=4) this test by itself gave no warning (the whole
# check gives one in these 380 reads: the default axon at 600 Hz, gE 3e7,
# LEAD, by _ais_led); with_axon(internode_length=200) warned at LEAD in
# each run and internode_length=400 at each of these leads.
EDGE = 0.05
# ShortLeadWarning: a compartment's rise belongs to the same travelling
# spike as its neighbour's if it leads by no more than HOPS times the delay
# from that neighbour to the next one down the axon. The delay into a
# compartment is 0.6 to 1.9 times the delay out of it across internodes of
# 60 to 400 um and AIS lengths of 20 to 40 um with strong input; an EPSP's
# peak in the AIS leads a node's start by 20 times that delay or more on
# the cells that were looked at. Neither is a bound: weak input, a short
# AIS, a later AIS and unequal internodes gave larger ratios for true
# starts (docs/geometry.md has observed misses).
HOPS = 3.0
# The same for the step from the AIS to node 1 alone (_ais_led): there the
# delay was 3 to 9 times the next one in most of the misses that HOPS left.
# With 9 no read warned at a count on which nearer references agreed (408
# traces, 36 leads each). Of 380 reads of the default cells one warns: the
# default axon at 600 Hz, gE 3e7, LEAD reads 1 of 4 starts in the AIS, and
# nearer references 3 of 4.
AIS_HOPS = 9.0
# two reads of one rise agree to this [ms]
_SAME = 1e-6
# the groups site_fractions() reports, in its order
GROUPS = ("AIS", "node 1", "node 2", "other")


@dataclasses.dataclass(frozen=True)
class Spike:
    """One spike and where it started.

    Spike.of(obj) makes one from an object of a class of your own.

    Attributes:
        compartment: The 1-indexed initiation site: the eligible
            compartment with the earliest steepest rise.
        time: That compartment's time of steepest rise [ms].
        times: The time of steepest rise of every compartment [ms]
            (n entries, 0-indexed); only the eligible ones compete.
    """

    compartment: int
    time: float
    times: np.ndarray

    of = _checks.of


@_checks.own
class Fractions(NamedTuple):
    """The share of spikes starting in each group of compartments.

    A named tuple, as msoaxon's other results are: it unpacks in the
    order below. With no spikes the count is 0 and the four fractions are
    nan.

    Attributes:
        n_spikes: The number of spikes counted.
        ais: Fraction starting in the AIS (labels "AIS").
        node1: Fraction starting at the first node.
        node2: Fraction starting at the second node.
        other: Fraction starting anywhere else.
    """

    n_spikes: int
    ais: float
    node1: float
    node2: float
    other: float

    @property
    def distal(self) -> float:
        """The fraction starting at node 1 or 2 (Lehnert 2014's 5-60%)."""
        return self.node1 + self.node2


def _sites(morph: multi.Morphology, labels: Sequence[str]) -> np.ndarray:
    """Returns the 0-indexed compartments whose label is in `labels`."""
    return np.array(
        [i for i, name in enumerate(morph.labels) if name in labels], dtype=int
    )


def _towards_soma(morph: multi.Morphology) -> tuple[list[int], list[int]]:
    """Returns each compartment's neighbour towards the soma and its depth.

    Both 0-indexed lists of n: the soma, compartment 0, has depth 0 and no
    such neighbour (-1). A compartment that no edge joins to the soma has
    depth -1. An edge is read in both directions, so one that is given
    from the far end towards the soma counts as well.
    """
    n = int(morph.n)
    joined: list[list[int]] = [[] for _ in range(n)]
    edges = zip(
        np.ravel(morph.parent).tolist(),
        np.ravel(morph.child).tolist(),
        strict=True,
    )
    for a, b in edges:
        if 0 <= a < n and 0 <= b < n:
            joined[a].append(b)
            joined[b].append(a)
    up, depth = [-1] * n, [-1] * n
    depth[0] = 0
    reached = [0]
    for c in reached:  # grows while it is read: breadth first
        for d in joined[c]:
            if depth[d] < 0:
                up[d], depth[d] = c, depth[c] + 1
                reached.append(d)
    return up, depth


def _by_numbers(morph: multi.Morphology, sites: np.ndarray) -> bool:
    """Returns whether `sites` are read in the order of their numbers.

    True for a morphology of a class of the caller's, which is not asked
    for its connections (as in 1.x), for a chain numbered from the soma
    (its edges are 0-1-2-...) and for fewer than two sites.
    """
    if type(morph) is not multi.Morphology or len(sites) < 2:
        return True
    return morph.chain is True


def _way(c: int, up: list[int], depth: list[int]) -> set[int]:
    """Returns the chain of parents from compartment c to the soma."""
    way = set()
    while c >= 0 and depth[c] >= 0:
        way.add(c)
        c = up[c]
    return way


def _stray(
    sites: np.ndarray, up: list[int], depth: list[int]
) -> tuple[int, int] | None:
    """Returns a site off the way to the last one, with that one, or None.

    `sites` sorted by depth. None says that they are on one path from the
    soma.
    """
    last = int(sites[-1])
    way = _way(last, up, depth)
    for c in sites:
        if int(c) not in way:
            return int(c), last
    return None


def _along(
    morph: multi.Morphology,
    labels: Sequence[str],
    reference: int | None = None,
) -> np.ndarray:
    """Returns the sites that are read, in their order along the axon.

    This is the one rule of the order (#666, #640); _rank numbers the
    nodes by the same connections. The order is that of the cell's
    connections (parent, child), soma end first: how many compartments
    lie between a site and the soma. For a chain numbered from the soma,
    and for with_axon() and with_dendrites(), that is the order of the
    numbers (_by_numbers).

    Sites on one path from the soma are all read, whatever the reference:
    so every cell without a side branch is read as before. Where the
    sites are on more than one branch, those in line with the reference
    are read: the ones on the chain of parents from the reference to the
    soma, and the ones beyond the reference. The sites of the other
    branches are left out.

    Args:
        morph: The morphology.
        labels: The labels of the sites (_sites).
        reference: The 0-indexed compartment that spikes are found on;
            None if the caller has none to give. Read only where the
            sites are on more than one branch.

    Raises:
        ValueError: Where the sites are on more than one branch, or not
            all joined to the soma: if there is no reference, or it is
            no compartment of the cell, or it is before a fork (the
            sites beyond it are on more than one branch), or none of the
            compartments of one of the labels is in line with it. Where
            the connections are asked, also if the cell has not one
            label for each compartment (_check_labels).
    """
    sites = _sites(morph, labels)
    if _by_numbers(morph, sites):
        return sites
    # a label too many would be no compartment of the cell
    _check_labels(len(morph.labels), morph.n)
    up, depth = _towards_soma(morph)
    sites = sites[np.argsort([depth[c] for c in sites], kind="stable")]
    stray = _stray(sites, up, depth)
    if stray is None:
        return sites
    names = " or ".join(f'"{name}"' for name in labels)
    branches = (
        f"the compartments labelled {names} are on more than one branch "
        "(compartment {} is not on the way from the soma to compartment {})"
    )
    if reference is None:
        raise ValueError(
            "the order along the axon is not defined: "
            f"{branches.format(stray[0] + 1, stray[1] + 1)}. A spike is "
            "read along one path: give spike_sites a `reference`, the end "
            "of the branch to read, or give the compartments of the other "
            'branches labels of their own, such as "branch node"'
        )
    n = len(up)
    if not 0 <= reference < n:
        raise ValueError(f"reference must be 1..{n}, got {reference + 1}")
    in_line = _way(reference, up, depth)  # up to the soma, and beyond
    beyond = {reference} & in_line
    for c in np.argsort(depth, kind="stable").tolist():
        if up[c] in beyond:
            beyond.add(c)
    read = [int(c) for c in sites if int(c) in in_line | beyond]
    for name in labels:
        own = _sites(morph, (name,))
        if len(own) and not set(own.tolist()) & set(read):
            raise ValueError(
                f'no compartment labelled "{name}" is on the way from the '
                f"soma to reference {reference + 1}, or beyond it "
                f"(compartment {int(own[0]) + 1} is on another branch). To "
                "read it, give a `reference` at it or beyond it"
            )
    read = np.array(read, dtype=sites.dtype)
    stray = _stray(read, up, depth)
    if stray is not None:
        raise ValueError(
            f"reference {reference + 1} is before a fork of the axon: "
            f"beyond it, {branches.format(stray[0] + 1, stray[1] + 1)}. "
            "Give a `reference` beyond the fork, at the end of the branch "
            "to read"
        )
    return read


def _rank(morph: multi.Morphology, labels: Sequence[str]) -> dict[int, int]:
    """Returns the number of each compartment with one of `labels`.

    The number counts such compartments along the compartment's own way
    from the soma, itself included: 1 for the first one. On an axon with
    side branches, two compartments on two branches may so have the same
    number. Keys 0-indexed. The order is _along's: that of the numbers
    where _by_numbers says so, else that of the connections.

    Raises:
        ValueError: Where the connections are asked: if the cell has not
            one label for each compartment (_check_labels), or one of
            the compartments is not joined to the soma.
    """
    own = _sites(morph, labels).tolist()
    if _by_numbers(morph, _sites(morph, SITE_LABELS)):
        return {c: number for number, c in enumerate(own, start=1)}
    _check_labels(len(morph.labels), morph.n)
    up, depth = _towards_soma(morph)
    counted, rank = set(own), {}
    for c in np.argsort(depth, kind="stable").tolist():
        if depth[c] >= 0:
            rank[c] = rank.get(up[c], 0) + (c in counted)
    for c in own:
        if c not in rank:
            raise ValueError(
                f"compartment {c + 1} is not joined to the soma: its place "
                "along the axon is not defined"
            )
    return {c: rank[c] for c in own}


def _around(sites: np.ndarray, at: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns the sites up the axon of the site `at` and those down it.

    `sites` as _along returns them, `at` one of them (0-indexed).
    """
    k = int(np.flatnonzero(sites == at)[0])
    return sites[:k], sites[k + 1 :]


def _crossings(t: np.ndarray, v: np.ndarray, level: float) -> np.ndarray:
    """Returns the times v rises through `level`, interpolated linearly."""
    i = np.flatnonzero((v[:-1] < level) & (v[1:] >= level))
    frac = (level - v[i]) / (v[i + 1] - v[i])
    return t[i] + frac * (t[i + 1] - t[i])


# A run's state has the voltages and then six gates for each compartment, and
# one more for each of the M gate and the slow h gate (Membrane.blocks)
_BLOCKS = (7, 8, 9)


def _check_labels(labels: int, n: int) -> None:
    """Raises ValueError unless a cell of n has `labels` labels: n."""
    if labels != n:
        raise ValueError(
            f"morph has {labels} labels for its {n} "
            "compartments: each compartment has one"
        )


def _check_columns(
    x: object, shape: tuple[int, ...], morph: multi.Morphology
) -> None:
    """Raises ValueError unless x's width is that of a run on morph.

    `shape` is x's, as check_run read it.

    At least morph.n columns passed before, so the state of a run on
    another morphology was read as this one's: its gates as the voltages of
    compartments it does not have, or a larger cell's first compartments
    as the whole of a smaller one (#431). The width is morph.n for the
    voltages alone, or _BLOCKS times it for a whole state. A state of the
    two-compartment model (11 to 16 columns) is narrower than any
    morphology, and was refused already.

    The width is all that the array says. Two morphologies of the same
    size, and widths that agree by chance (9 * 49 = 7 * 63), cannot be
    told apart: the caller has to pass the morph that the run used.

    One array is taken whatever its width: one made by np.broadcast_to
    along its columns, where every column is the same memory. That is one
    column standing for all, not a run's state, and it is read as given
    (tests/test_array_layouts.py has one of 2**55 columns).

    Labels are one for each compartment, which a morphology changed by hand
    may not keep.
    """
    n = morph.n
    _check_labels(len(morph.labels), n)
    columns = shape[1]
    if columns in (n, *(blocks * n for blocks in _BLOCKS)):
        return
    if isinstance(x, np.ndarray) and columns > 1 and x.strides[1] == 0:
        return  # broadcast along the columns
    widths = ", ".join(str(blocks * n) for blocks in _BLOCKS[:-1])
    raise ValueError(
        f"x has {columns} columns, which is no run on a morphology of {n} "
        f"compartments: that has {widths} or {_BLOCKS[-1] * n} columns, or "
        f"{n} for the voltages alone. Pass the morph that the run used"
    )


def _lead(lead: float) -> float:
    """Returns a valid lead as a float.

    Raises:
        ValueError: If lead is not a number, is nan or negative (a window
            could then be backwards), or does not fit a float.
    """
    try:
        _checks.check_finite_or_inf(lead=lead)
        _checks.check_not_negative(lead=lead)
    except ArithmeticError:  # comparing Decimal("NaN")
        _checks.let_handlers_pass()
        raise ValueError(f"lead must be a number, got {lead!r}") from None
    try:
        out = float(lead)
        fits = not math.isinf(out) or bool(lead == out)  # Decimal("1e999")
    except (OverflowError, TypeError, ValueError):
        _checks.let_handlers_pass()
        fits = False
    if not fits:
        raise ValueError(
            f"lead must be a number that fits a float, got {lead!r}"
        )
    return out


@_checks.numbers_first
def spike_sites(
    t: np.ndarray,
    x: np.ndarray,
    morph: multi.Morphology | None = None,
    *,
    reference: int | None = None,
    rise: float = RISE,
    labels: Sequence[str] = SITE_LABELS,
    lead: float = LEAD,
) -> list[Spike]:
    """Finds the spikes of a run and the compartment each starts in.

    See the module docstring for the criterion.

    Args:
        t: The run's times [ms].
        x: The run's state, compartment voltages in the first columns.
        morph: The morphology the run used; None is multi.LUMPED.
        reference: The 1-indexed node spikes are detected on; None is the
            most distal compartment whose label is in `labels`: the last
            one along the axon by the cell's connections, whatever its
            number. On an axon with side branches it also says which
            path is read: the sites on the way from the soma to it, and
            those beyond it. Sites on other branches are left out.
        rise: A spike is the reference rising this far above its resting
            level, its first sample [mV].
        labels: The labels of the compartments eligible as the site. The
            soma never is: a site must rise faster than it. Of two that
            rise at the same time, the one nearer the soma is the site.
            Where they are on more than one branch, see `reference`.
        lead: How long before the reference's steepest rise [ms] a
            compartment's steepest rise is sought. It must cover the
            conduction time from the start site to the reference: a rise
            before the window is not seen, and a later compartment is
            named. The default suits the default axon (0.35-0.4 ms);
            raise it for an axon that conducts more slowly. The window
            still starts no earlier than 1.5 ms (REACH) before the
            reference's rise through `rise`, and no earlier than the
            midpoint to the previous spike: where that is too short, give
            a nearer `reference`. This function does not warn about
            either; initiation_fractions does.

    Returns:
        One Spike per spike, in time order; empty if there is none.

    Raises:
        ValueError: If no compartment has a label in `labels`. Where
            those that have one are on more than one branch of the axon:
            if `reference` is None, or is before the fork, or the
            compartments of one of the `labels` are all off its line (module
            docstring). If
            `reference` is out of range or not a whole number, rise is
            nan, lead is nan, negative or too large for a float, t is
            empty or falls anywhere, or
            x is not one row per time with a column for each compartment
            of morph: the voltages alone, or a whole state of a run on
            morph (7, 8 or 9 columns for each compartment). The width is
            all that is checked: a run on another morphology of a width
            that fits passes, so give the morph that the run used. If
            morph has a label for a compartment it does not have. Also
            if a voltage that a slope is read from is not finite. The rest
            of the run is not checked: a run whose reference never rises
            gives no spikes, NaN or not.
    """
    _checks.check_environment()
    morph = multi._read_once(multi._given("morph", morph) or multi.LUMPED)
    n = morph.n
    _check_columns(x, _checks.check_run(t, x, n), morph)
    _checks.check_finite_or_inf(rise=rise)
    lead = _lead(lead)
    if reference is not None:
        reference = _checks.whole("reference", reference)
    eligible = _along(
        morph, labels, None if reference is None else reference - 1
    )
    if len(eligible) == 0:
        raise ValueError(f"no compartment is labelled any of {tuple(labels)}")
    ref = int(eligible[-1]) if reference is None else reference - 1
    if not 0 <= ref < n:
        raise ValueError(f"reference must be 1..{n}, got {reference}")
    soma = [i for i, name in enumerate(morph.labels) if name == "soma"]
    sites, times, every = _fast._ext.find_spikes(
        # Rust copies the columns it reads, and a packed array whole
        np.asarray(t, np.float64),
        np.asarray(x, np.float64),
        n,
        [int(c) for c in eligible],
        ref,
        soma[0] if soma else None,
        float(rise),
        lead,
    )
    return [
        Spike(c + 1, time, row)
        for c, time, row in zip(sites, times, every, strict=True)
    ]


def _groups(morph: multi.Morphology) -> Callable[[int], str]:
    """Returns the function from a 1-indexed compartment to its group."""
    ais = set(_sites(morph, ("AIS",)) + 1)
    # node 1 is the first node on a compartment's way from the soma. A
    # morphology may have one compartment of that label, or none
    where = {
        c + 1: f"node {number}"
        for c, number in _rank(morph, ("node",)).items()
        if number <= 2
    }
    where.update(dict.fromkeys((int(c) for c in ais), "AIS"))
    return lambda compartment: where.get(compartment, "other")


def site_fractions(
    spikes: Sequence[Spike], morph: multi.Morphology | None = None
) -> Fractions:
    """Sorts spikes into AIS / node 1 / node 2 / other, by label.

    Node 1 is the first compartment labelled "node" along the axon, node 2
    the second; the share of one that morph does not have is 0. "Along
    the axon" is from the soma outwards by the cell's connections, not by
    the numbers (#666). On an axon with side branches a node is numbered
    along its own way from the soma, so each branch may have a node 2,
    or a node 1 (#640).

    A Spike holds one time for each compartment of its run. So spikes of
    a run of a cell with another number of compartments are refused
    (#648): their sites would be named by the wrong labels. Two cells
    with the same number of compartments cannot be told apart: pass the
    morph that the run used.

    Args:
        spikes: spike_sites' result.
        morph: The morphology the run used; None is multi.LUMPED.

    Returns:
        The fractions; all nan if there are no spikes.

    Raises:
        ValueError: If a Spike's `times` are not one for each compartment
            of morph, or a morph whose connections are asked has not
            one label for each compartment, or has a node that is not
            joined to the soma.
    """
    _checks.check_environment()
    morph = multi._read_once(multi._given("morph", morph) or multi.LUMPED)
    n = morph.n
    group = _groups(morph)
    counts = dict.fromkeys(GROUPS, 0)
    for i, s in enumerate(spikes):
        # read once, checked, and counted as checked: a Spike holds what
        # it was given
        compartment = s.compartment
        if type(s) is Spike:
            # a Spike itself, whole, as it is now (one of a class of the
            # caller's is used as in 1.x)
            if type(compartment) is not int:
                _checks.only_plain(
                    f"spikes[{i}].compartment",
                    compartment,
                    "site_fractions",
                    whole=True,
                    single=True,
                )
            time, times = s.time, s.times
            if type(time) is not float:
                _checks.only_plain(
                    f"spikes[{i}].time", time, "site_fractions", single=True
                )
            if type(times) is not np.ndarray or times.dtype.kind != "f":
                _checks.only_plain(
                    f"spikes[{i}].times", times, "site_fractions"
                )
            if np.ndim(times) != 1:
                raise _checks.fault(
                    ValueError,
                    f"spikes[{i}].times must have one time for each "
                    f"compartment of morph, shape ({n},), got shape "
                    f"{np.shape(times)}",
                    "spikes",
                    "site_fractions",
                )
            if np.shape(times) != (n,):
                raise _checks.fault(
                    ValueError,
                    f"spikes[{i}] is of a run of a cell of {np.size(times)} "
                    f"compartments, and morph has {n}: pass the morph that "
                    "the run used",
                    "spikes",
                    "site_fractions",
                )
        counts[group(compartment)] += 1
    total = len(spikes)
    share = {g: c / total if total else float("nan") for g, c in counts.items()}
    return Fractions(
        n_spikes=total,
        ais=share["AIS"],
        node1=share["node 1"],
        node2=share["node 2"],
        other=share["other"],
    )


def _window_starts(
    t: np.ndarray,
    x: np.ndarray,
    morph: multi.Morphology,
    spikes: Sequence[Spike],
    lead: float,
) -> list[tuple[int, float, bool]]:
    """Finds where each spike's look-back window starts, as spike_sites did.

    The window starts `lead` before the last node's steepest rise, but no
    earlier than REACH before that node's rise through RISE, and no earlier
    than the midpoint to the previous spike. The detector does not return
    this, so it is worked out again here, with the last node's time in the
    spike's own row as its steepest rise.

    Args:
        t: The run's times [ms].
        x: The run's state.
        morph: The morphology the run used.
        spikes: spike_sites' result on the default labels and reference.
        lead: The lead spike_sites was given [ms].

    Returns:
        Per spike (the number of its rise at the last node, counted along
        the run; the start of its window [ms]; whether `lead` sets that
        start, and not REACH or the previous spike). A spike without a
        time at the last node (the run ends inside it) is found by its
        site's time, and its window is counted from the last node's rise
        through RISE.
    """
    ref = _along(morph, SITE_LABELS)[-1]
    t, v = np.asarray(t, np.float64), np.asarray(x, np.float64)[:, ref]
    new = np.r_[True, np.diff(t) > 0]  # the solver repeats some times
    t, v = t[new], v[new]
    at = _crossings(t, v, v[0] + RISE)
    edges = np.r_[t[0], (at[:-1] + at[1:]) / 2, t[-1]]
    out = []
    for s in spikes:
        rise = s.times[ref]
        if len(at) == 0:
            out.append((-1, math.nan, False))
            continue
        if np.isnan(rise):
            # the run ends before the last node's slope has its peak: the
            # spike is the one whose window holds its site, and the last
            # node's rise through RISE stands for its steepest rise
            rise = s.time
        k = int(np.clip(np.searchsorted(edges, rise) - 1, 0, len(at) - 1))
        if np.isnan(s.times[ref]):
            rise = at[k]
        widest = max(edges[k], at[k] - REACH)
        out.append((k, max(widest, rise - lead), rise - lead > widest))
    return out


def _at_start(
    s: Spike, start: float, morph: multi.Morphology, hops: float = 1.0
) -> bool:
    """Returns whether a spike's site rises at the very start of its window.

    That is within EDGE of the start. For a site at a node also within
    `hops` times the time the rise takes from there to the next node: at
    that pace the compartment before the site would have risen before the
    window.
    """
    margin = s.time - start
    if morph.labels[s.compartment - 1] == "node":
        _, after = _around(_along(morph, SITE_LABELS), s.compartment - 1)
        if len(after):
            hop = s.times[after[0]] - s.time
            if hop > 0:  # not for nan
                return bool(margin <= max(EDGE, hops * hop))
    return bool(margin <= EDGE)


def _travelled_from(s: Spike, wide: Spike, morph: multi.Morphology) -> int:
    """Returns where the spike that reached a site came from, 1-indexed.

    Read in the widest window: from the site named with the given lead,
    step up the axon for as long as the next compartment with a rise

    - has that rise in the widest window only, not with the given lead:
      a rise that the given window held was judged there (a compartment
      that follows the soma is not a site), and is not a matter of lead;
    - leads by no more than HOPS times the delay of the step before (at
      first: the delay from the site to the next compartment down the
      axon). Such a rise is the same spike on its way.

    The given window's start is not asked, only what was read in it:
    the compartment up the axon is either read, and then named, or not
    read, and then looked for here. Whether it is found depends on
    HOPS, so a spike whose delays are less even than that is not
    followed here. Spikes that this check misses may still give a
    warning through _ais_led or the checks at the window's edges.

    Args:
        s: The spike as read with the given lead.
        wide: The same spike as read with the widest window.
        morph: The morphology the run used.
    """
    times = wide.times
    at = s.compartment - 1
    if not np.isfinite(times[at]):
        return s.compartment
    above, down = _around(_along(morph, SITE_LABELS), at)
    below = [j for j in down if times[j] > times[at]]
    if not below:
        return s.compartment
    hop = times[below[0]] - times[at]
    for j in above[::-1]:
        if not np.isfinite(times[j]):
            continue
        delay = times[at] - times[j]
        seen = abs(s.times[j] - times[j]) < _SAME  # False for nan
        if seen or not 0 < delay <= HOPS * hop:
            break
        at, hop = j, delay
    return int(at) + 1


def _ais_led(s: Spike, wide: Spike, morph: multi.Morphology) -> bool:
    """Returns whether the AIS led a spike that is named at node 1.

    The delay from the AIS to node 1 can be several times the delay from
    node 1 to node 2 (weak input, a longer first internode), more than
    HOPS allows. So one more case counts as a too short lead: the given
    lead names node 1, the widest window names the AIS, and the last
    AIS compartment's rise, which the given read did not have, leads
    node 1 by no more than AIS_HOPS times the delay from node 1 to
    node 2.

    Args:
        s: The spike as read with the given lead.
        wide: The same spike as read with the widest window.
        morph: The morphology the run used.
    """
    nodes = _along(morph, ("node",))
    ais = _along(morph, ("AIS",))
    if len(nodes) < 2 or len(ais) == 0:
        return False
    if s.compartment != nodes[0] + 1 or wide.compartment - 1 not in ais:
        return False
    last = ais[-1]
    hop = wide.times[nodes[1]] - wide.times[nodes[0]]
    gap = wide.times[nodes[0]] - wide.times[last]
    seen = abs(s.times[last] - wide.times[last]) < _SAME  # False for nan
    return bool(0 < gap <= AIS_HOPS * hop and not seen)


def _doubts(
    t: np.ndarray,
    x: np.ndarray,
    morph: multi.Morphology,
    spikes: Sequence[Spike],
    lead: float,
) -> tuple[int, int]:
    """Counts the spikes whose start the look-back window may have cut off.

    A spike is looked at if its site is not in the AIS, or rises at the
    very start of its window (_at_start). It is read again with the
    widest window there is (lead = inf: back to REACH, the previous spike
    or the start of the run). It is doubted if in that read the spike
    travelled to its site from further up the axon (_travelled_from), or
    if its site is at the very start of its own window. A doubted spike:

    - If the widest window's site is at a node at the very start of that
      window too (within HOPS delays), the window cannot show where the
      spike starts. It counts as cut. So does a spike at the start of the
      run for which the widest window names another group.
    - Else, if it travelled from another group (GROUPS), or its site is at
      the start of its window and the widest window names another group,
      it counts as short: a longer lead changes the result. This holds
      also where the widest window finds the AIS at its very start.
    - Else it is not counted: no warning condition was met.

    A site in the AIS that is well inside its window is not read again:
    up the axon from the AIS there is only the AIS.

    Spikes that this lead does not find at all, and the widest window
    does, count as short too: with a lead near 0 every spike can be lost.

    Args:
        t: The run's times [ms].
        x: The run's state.
        morph: The morphology the run used.
        spikes: spike_sites' result on the default labels and reference.
        lead: The lead spike_sites was given [ms].

    Returns:
        (short, cut): the numbers of such spikes.
    """
    group = _groups(morph)
    starts = _window_starts(t, x, morph, spikes, lead)
    looked = [
        (s, k, _at_start(s, start, morph))
        for s, (k, start, _) in zip(spikes, starts, strict=True)
        if k >= 0
    ]
    looked = [
        (s, k, tight)
        for s, k, tight in looked
        if tight or group(s.compartment) != "AIS"
    ]
    if not looked and len(spikes) >= _risen(t, x, morph):
        return 0, 0
    wide = spike_sites(t, x, morph, lead=math.inf)
    widest = {
        k: (w, start)
        for w, (k, start, _) in zip(
            wide, _window_starts(t, x, morph, wide, math.inf), strict=True
        )
    }
    first = float(np.asarray(t, np.float64)[0])
    short = max(len(wide) - len(spikes), 0)
    cut = 0
    for s, k, tight in looked:
        if k not in widest:
            continue
        w, start = widest[k]
        here = group(s.compartment)
        came = _travelled_from(s, w, morph)
        moved = (
            group(came) != here
            or (tight and group(w.compartment) != here)
            or _ais_led(s, w, morph)
        )
        # the widest window's own site is asked first, for every spike
        # that is looked at: a node at its very start is cut, moved or not
        edge = _at_start(w, start, morph, HOPS)
        if edge and (group(w.compartment) != "AIS" or moved and start == first):
            cut += 1
        elif moved:
            short += 1
    return short, cut


def _risen(t: np.ndarray, x: np.ndarray, morph: multi.Morphology) -> int:
    """Returns how often the last node rises RISE above its first value."""
    ref = _along(morph, SITE_LABELS)[-1]
    t, v = np.asarray(t, np.float64), np.asarray(x, np.float64)[:, ref]
    new = np.r_[True, np.diff(t) > 0]  # the solver repeats some times
    return len(_crossings(t[new], v[new], v[0] + RISE))


def _doubt_text(lead: float, short: int, cut: int) -> str:
    """Returns ShortLeadWarning's text: one text for a call.

    Args:
        lead: The lead of the call [ms]. It is printed in full (repr):
            a rounded lead can be one that reads the run otherwise.
        short: How many spikes a longer lead reads otherwise (_doubts).
        cut: How many spikes the widest window cannot hold (_doubts).
    """
    parts = [
        f"initiation_fractions: with the look-back of lead={lead!r} ms "
        "some start sites may be wrong."
    ]
    if short:
        parts.append(
            "A longer look-back names another site for some spikes, or "
            "finds spikes that this one loses. lead must cover the "
            "conduction time from the start site to the last node: pass a "
            "longer lead. Fractions that no longer change with the lead do "
            "not establish that the sites are right: where they matter, "
            "also read the run with initiation.spike_sites and a nearer "
            "reference node."
        )
    if cut:
        parts.append(
            "The widest window does not seem to hold the start of some "
            "spikes: their earliest rise is at its very start. It starts no "
            f"earlier than {REACH:g} ms before the last node's spike, nor "
            "than halfway to the previous spike, nor than the run, so a "
            "longer lead will probably not help there. Read the run with "
            "initiation.spike_sites and a nearer reference node, or lower "
            "the input rate."
        )
    parts.append(
        'To silence this: warnings.simplefilter("ignore", '
        "category=msoaxon.ShortLeadWarning)."
    )
    return " ".join(parts)


@_keywords.checked
def initiation_fractions(
    cell: models.Multi,
    *,
    freq: float = 350.0,
    g_e: float = 1.3e7,
    t_end: float = 100.0,
    random_in: int = 1396,
    max_step: float | None = None,
    lead: float = LEAD,
) -> Fractions:
    """Runs the model on sustained Synaptic input and reads where it fires.

    The input is the gammatone-filtered noise of synaptic.synaptic at
    `freq`, on from 5 ms (_common.START) to the end of the run, into the
    soma. One run of the 45-compartment model.

    A spike's start is sought from `lead` before its steepest rise at the
    last node. `lead` must cover the conduction time from the start site
    to that node. On an axon that conducts more slowly than the default
    one, the default may be too short and a later compartment may be
    named: with multi.with_axon(internode_length=150) it is (8 of 25 at
    the AIS as observed, 0.0006 ms of lead from a change of that count;
    25 of 25 with lead=1.5), with internode_length=140 it is not. Give
    a longer `lead` there, such as 1.5. Much beyond the conduction time,
    an EPSP's own peak in the AIS can pass for the upstroke, so do not
    raise it further than needed.

    A longer `lead` helps only so far. The window never starts earlier
    than 1.5 ms (REACH) before the last node's spike, nor than halfway to
    the previous spike. If the conduction time is longer than that
    (internodes of 400 um), or the spikes come too closely (600 Hz input
    on internodes of 200 um), a longer `lead` does not show the start:
    make the run with msoaxon.run and read it with spike_sites and a
    nearer `reference`.

    The function issues ShortLeadWarning, once a call, when its spikes
    show one or the other; the text says which. That is a heuristic (see
    the class): a call without the warning is not proven right. Compare
    with a longer lead (math.inf, or twice the lead). Unchanged fractions
    do not establish that the sites are right: internodes of 165 um at
    freq=450, g_e=1.04e8, random_in=1, t_end=40 give 14 of 15 starts to
    the AIS at leads 0.8, 1.0, 1.5, 1.6, 2.0 and inf without a warning,
    and nearer references 15 of 15. Where the sites matter, compare
    with a nearer reference (msoaxon.run, then spike_sites with
    `reference`, then site_fractions) even if the fractions agree.

    Args:
        cell: The model. cell.node is only range-checked: mso_axon reads
            node to stop on a spike, which this run never does, so no
            valid node changes the result.
        freq: The input's centre frequency [Hz].
        g_e: The EPSG conductance (SynParams.gE).
        t_end: The run's length [ms]; 100 ms gives ~20 spikes at the
            defaults.
        random_in: The noise seed (SynParams.random_in).
        max_step: The solver's largest step [ms]; None: the function's default.
        lead: How long before the last node's steepest rise [ms] each
            compartment's steepest rise is sought (spike_sites' lead).

    Returns:
        The fractions of spikes by site.

    Raises:
        TypeError: If cell is not a Multi.
        ValueError: If cell.node is out of range, or lead is nan,
            negative or too large for a float, or the cell's compartments
            labelled "AIS" or "node" are on more than one branch of the
            axon: there is no reference here to say which to read
            (module docstring).
    """
    model, v0, node, kw = models._enter(
        cell,
        fn="initiation_fractions",
        run={"max_step": max_step},
    )
    kind = models._by_name(model).of(kw)  # a Cell's own, for its words
    reason = kind.lack(models._AXON, "initiation_fractions", cell)
    if reason is not None:
        raise TypeError(reason)
    lead = _lead(lead)  # before the run
    kw = dict(kw)
    morph = kw.pop("morph", None)
    model_type = kw.pop("model_type")
    mem = kw.get("mem")
    morph = multi._read_once(
        morph or (mem.morph if mem is not None else multi.LUMPED)
    )
    _along(morph, SITE_LABELS)  # a branched axon is refused before the run
    syn = synaptic.SynParams(
        t_end=t_end, syn_freq=freq, gE=g_e, random_in=random_in
    )
    # Every kind but a Multi lacks an axon today. One that has one
    # needs its own run here, not mso_axon (#622)
    t, x = multi.mso_axon(
        "Synaptic",
        _common.START,
        t_end,
        0.0,
        node,
        model_type,
        t_end,
        v0,
        1,
        syn=syn,
        morph=morph,
        **kw,
    )
    spikes = spike_sites(t, x, morph, lead=lead)
    short, cut = _doubts(t, x, morph, spikes, lead)
    if short or cut:
        _common.warn_deferred(
            _doubt_text(lead, short, cut), _warn.ShortLeadWarning
        )
    return site_fractions(spikes, morph)


_namespaces.register(__name__)
