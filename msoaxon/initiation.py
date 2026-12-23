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
that to LAG after it, so neither the EPSP ahead of the spike nor the next
input is mistaken for the upstroke. Slopes are those of a cubic spline through
the solver's samples, including samples outside the window. This makes the site
less sensitive to where the steps fall (issue #314). A peak of the slope counts
only if it stands out by more than STAND_OUT of the reference's steepest rise:
a straight rise has no peak, but rounding in the spline makes tiny ones.
The splines leave out samples closer than SPACING to the last one they read; a
spike itself is found on all samples.

For the 45-compartment chain the site is the 1-indexed compartment: 2 or 3 is
the AIS, 5 node 1, 7 node 2 (Morphology.labels names them).

`lead` must cover the conduction time from the start site to the reference
node. LEAD suits the default axon, where the AIS leads the last node by
0.35-0.4 ms. On an axon that conducts more slowly the true start falls before
the window, and a later compartment is named (issue #444): give a longer
`lead` there. initiation_fractions warns (ShortLeadWarning) when its spikes
show this.
"""

import dataclasses
from collections.abc import Sequence

import numpy as np

from msoaxon import (
    _checks,
    _common,
    _fast,
    _keywords,
    _removed,
    models,
    multi,
    synaptic,
)

# REACH, LAG, PEAK_FRAC, PAD, STAND_OUT and SPACING are copies, to read here:
# the detector is in Rust and uses the same numbers of its own (consts.rs), so
# setting one of these changes nothing.
SITE_LABELS = ("AIS", "node")  # compartments that can be the initiation site
RISE = 60.0  # a reference spike: this far [mV] above its resting level
# A spike's wide window reaches this far [ms] either side of the reference's
# rise (and no further than the midpoints to the neighbouring spikes). Inside
# it the compartments' steepest rises are sought from LEAD before the
# reference's steepest rise to LAG after it. The AIS leads the last node by
# 0.35-0.4 ms in the 45-compartment chain; much beyond that an EPSP's own peak
# in the AIS starts to pass for the upstroke (the share of spikes that start
# at node 1 or 2 is flat for LEAD 0.4-0.6, then falls: see PYTHON.md).
REACH = 1.5
LEAD = 0.6
LAG = 0.1
PEAK_FRAC = 0.5  # the last slope peak this high, of the highest, is the rise
PAD = 8  # samples on each side of a window that its spline goes through
# A slope peak must stand out by this share of the reference's steepest rise
# (2000-2900 mV/ms in the published runs). Rounding in the spline gives even a
# straight rise tiny peaks: up to 2e-8 of that, at the steps of those runs. This
# does not bound the solver's own error. 1e-7 moves no spike of the published
# runs; 1e-6 moves some.
STAND_OUT = 1e-7
# A spline leaves out samples less than this [ms] after its last one: rounding
# of the voltage, 1.4e-14 mV, over a tiny step is a steep slope. It is worst at
# an end of the spline, where a short step next to a long one h sets the curve
# over both: about 1.4e-14 h / SPACING^2, so 1e-5 mV/ms for h = 0.1 ms, against
# the 2e-4 that STAND_OUT asks for.
SPACING = 1e-5
# initiation_fractions takes a spike's earliest rise as cut off by the
# look-back window if it is this close [ms] to the window's start, and warns
# if that holds for half the spikes or more. Measured with LEAD at gE 5e6 to
# 1.04e8, 200 to 600 Hz and three seeds: with_axon(internode_length=150) has
# 50-100% of its spikes this close and internode_length=200 all of them; the
# default axon, with_dendrites(), with_axon(ais_length=24) and
# with_axon(ais_start=4) have 0-33%, and none with a lead of 1.5.
EDGE = 0.05
# the groups site_fractions() reports, in its order
GROUPS = ("AIS", "node 1", "node 2", "other")


class ShortLeadWarning(UserWarning):
    """The look-back window may be too short to hold a spike's true start.

    initiation_fractions issues this, once a call, when the earliest
    steepest rise of half its spikes or more is within EDGE (0.05 ms) of
    the start of the window that `lead` sets. The axon then conducts too
    slowly for `lead`, and the site named can be a later compartment than
    the true start. Give a `lead` that covers the conduction time from the
    start site to the last node.

    A spike whose AIS has no rise in the window does not count by itself:
    that is also what a spike that starts at a node looks like.
    """


@dataclasses.dataclass(frozen=True)
class Spike:
    """One spike and where it started.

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


@dataclasses.dataclass(frozen=True)
class Fractions:
    """The share of spikes starting in each group of compartments.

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


def _crossings(t: np.ndarray, v: np.ndarray, level: float) -> np.ndarray:
    """Returns the times v rises through `level`, interpolated linearly."""
    i = np.flatnonzero((v[:-1] < level) & (v[1:] >= level))
    frac = (level - v[i]) / (v[i + 1] - v[i])
    return t[i] + frac * (t[i + 1] - t[i])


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
            most distal compartment whose label is in `labels`.
        rise: A spike is the reference rising this far above its resting
            level, its first sample [mV].
        labels: The labels of the compartments eligible as the site. The
            soma never is: a site must rise faster than it.
        lead: How long before the reference's steepest rise [ms] a
            compartment's steepest rise is sought. It must cover the
            conduction time from the start site to the reference: a rise
            before the window is not seen, and a later compartment is
            named. The default suits the default axon (0.35-0.4 ms);
            raise it for an axon that conducts more slowly. This function
            does not warn about it; initiation_fractions does.

    Returns:
        One Spike per spike, in time order; empty if there is none.

    Raises:
        ValueError: If no compartment has a label in `labels`, or
            `reference` is out of range or not a whole number, rise is
            nan, lead is nan or negative, t is empty or falls anywhere, or
            x is not one row per time with a column for each compartment
            of morph. Also
            if a voltage that a slope is read from is not finite. The rest
            of the run is not checked: a run whose reference never rises
            gives no spikes, NaN or not.
    """
    _checks.check_environment()
    morph = morph or multi.LUMPED
    n = morph.n
    _checks.check_run(t, x, n)
    _checks.check_finite_or_inf(rise=rise, lead=lead)
    _checks.check_not_negative(lead=lead)  # else a window may be backwards
    if reference is not None:
        reference = _checks.whole("reference", reference)
    eligible = _sites(morph, labels)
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
        float(lead),
    )
    return [
        Spike(c + 1, time, row)
        for c, time, row in zip(sites, times, every, strict=True)
    ]


def site_fractions(
    spikes: Sequence[Spike], morph: multi.Morphology | None = None
) -> Fractions:
    """Sorts spikes into AIS / node 1 / node 2 / other, by label.

    Node 1 is the first compartment labelled "node" along the axon, node 2
    the second; the share of one that morph does not have is 0.

    Args:
        spikes: spike_sites' result.
        morph: The morphology the run used; None is multi.LUMPED.

    Returns:
        The fractions; all nan if there are no spikes.
    """
    _checks.check_environment()
    morph = morph or multi.LUMPED
    ais = set(_sites(morph, ("AIS",)) + 1)
    nodes = _sites(morph, ("node",)) + 1
    # a morphology may have one compartment of that label, or none
    where = dict(zip(nodes.tolist(), ("node 1", "node 2"), strict=False))
    where.update(dict.fromkeys((int(c) for c in ais), "AIS"))
    counts = dict.fromkeys(GROUPS, 0)
    for s in spikes:
        counts[where.get(s.compartment, "other")] += 1
    total = len(spikes)
    share = {g: c / total if total else float("nan") for g, c in counts.items()}
    return Fractions(
        n_spikes=total,
        ais=share["AIS"],
        node1=share["node 1"],
        node2=share["node 2"],
        other=share["other"],
    )


def _cut_off(
    spikes: Sequence[Spike], morph: multi.Morphology, lead: float
) -> int:
    """Counts the spikes whose start the look-back window may have cut off.

    A spike counts if its site's rise is within EDGE of the window's
    start. The start is taken as `lead` before the last node's rise. A
    window that the neighbouring spike or REACH cuts shorter starts later,
    which this does not see.

    Args:
        spikes: spike_sites' result, on the default labels and reference.
        morph: The morphology the run used.
        lead: The lead spike_sites was given [ms].

    Returns:
        The number of such spikes.
    """
    ref = _sites(morph, SITE_LABELS)[-1]
    return sum(bool(s.time - (s.times[ref] - lead) <= EDGE) for s in spikes)


def _short_lead(lead: float) -> str:
    """Returns ShortLeadWarning's text for a look-back of `lead` [ms]."""
    return (
        f"initiation_fractions: the look-back of lead={lead:g} ms may be "
        "too short for this axon, so the start sites may be wrong. In "
        "half the spikes or more the earliest rise is at the very start "
        "of the window. lead must cover the conduction time from the "
        "start site to the last node: pass a longer lead (to "
        'silence this: warnings.simplefilter("ignore", '
        "category=msoaxon.ShortLeadWarning))."
    )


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
    one, for example multi.with_axon(internode_length=150), the default is
    too short and a later compartment is named. The function then issues
    ShortLeadWarning: give a longer `lead`, such as 1.5. Much beyond the
    conduction time, an EPSP's own peak in the AIS can pass for the
    upstroke, so do not raise it further than needed.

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
        ValueError: If cell.node is out of range, or lead is nan or
            negative.
    """
    model, v0, node, kw = models._enter(
        cell,
        fn="initiation_fractions",
        run={"max_step": max_step},
    )
    _checks.refuse_mode(kw)
    if model != "multi":
        raise TypeError(f"initiation_fractions needs a Multi, got {cell!r}")
    _checks.check_finite_or_inf(lead=lead)  # before the run, as spike_sites
    _checks.check_not_negative(lead=lead)
    kw = dict(kw)
    morph = kw.pop("morph", None)
    model_type = kw.pop("model_type")
    mem = kw.get("mem")
    morph = morph or (mem.morph if mem is not None else multi.LUMPED)
    syn = synaptic.SynParams(
        t_end=t_end, freq=freq, gE=g_e, random_in=random_in
    )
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
    if spikes and 2 * _cut_off(spikes, morph, lead) >= len(spikes):
        _common.warn_deferred(_short_lead(lead), ShortLeadWarning)
    return site_fractions(spikes, morph)


__getattr__ = _removed.hook(__name__)
