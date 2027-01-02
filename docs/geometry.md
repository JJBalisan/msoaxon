# Axon geometry and dendrites

Of the axon dimensions swept, the length of the axon initial segment (AIS)
had the largest effect on the AIS threshold and the coincidence window. From 14
to 24 µm, with the rest of the axon at its defaults, the threshold fell from
59.1 to 42.8 nS and the window widened from 189 to 207 µs. Conduction speed
depends more on the axon's diameter and the myelin capacitance.
The [dendritic model](#dendrites) moves part of the lumped soma's area to two
dendrites and keeps the total.

## Axon geometry

`mso_axon(..., mem=membrane(..., morph=with_axon(...)))` makes the axon's
geometry a knob. `with_axon()` takes `internode_length` (100 µm), `diameter`
(0.66 µm), `node_length` (1 µm), `ais_length` (20 µm, two equal compartments),
`ais_start` (0), `myelin_cap` (0.01 µF/cm²), `internode_scale` and `node_scale`
(a scalar or one multiplier per internode/node pair, for distal shortening) and
`hold_ld` (True multiplies the internode length by `diameter / 0.66`, so L/d
stays at `internode_length / 0.66`, 100 / 0.66 at the default length; False
leaves it free). At the defaults it
returns arrays bit-identical to `LUMPED`'s, so nothing published moves.

### Choices built into the axon

Choices to know: channel densities are per µm², so a longer node holds more
channels; the first AIS compartment keeps Constants.m's `1.66/3` slant term
(scaled with `diameter / 0.66`), so its frustum area is not exact for any
diameter; `ais_start > 0` inserts a hillock between the soma and the AIS (the
AIS's leak, KLT and h densities, no Na or KHT), a modelling choice rather than a
measured one; `hillock_klt=False` takes its KLT out (at those densities a
4 µm hillock adds about 36% to the AIS's KLT, so the Goethals-Brette slope below
is given with and without it); at `ais_start=0` there is no hillock and it changes
nothing. KLT conducts at rest, so pair it with `membrane(...,
rebalance_rest=True)`; at `ais_start=4` the coincident threshold at node 4 falls
from 46.32 to 46.24 nS.

### Compartment numbers with a hillock

The numbering stays physical: the hillock is compartment 2, the
AIS 3-4 and the last node 46, so a site keeps its label but its number moves up
by one against `ais_start=0`. The analyses' default `node=3` is the distal AIS at
`ais_start=0` and the proximal AIS beyond it. Reading there instead of at node 4
changes the threshold by 2.8% and the spike height by 49% at `ais_start=4` (11%
and 58% as `ais_start` goes to 0), so they warn: compare `node=4` there, and go by
`Morphology.labels` across a sweep. `spiking()` and the plots still read the
45-compartment layout, so they are not valid on a hillock chain.

### Where a spike starts: choose `lead` for the axon

Longer axons
also take the spike-site search past `initiation.py`'s `LEAD`, tuned to the
default 0.35-0.4 ms conduction. `lead` must cover the conduction time from the
start site to the reference node: raise it with the conduction time, as the
sweeps below do. `initiation.spike_sites` and `initiation.initiation_fractions`
both take `lead`. With too short a `lead` a later compartment is named:
`with_axon(internode_length=150)` gave 8 of 25 spikes (32%) to the AIS at
the default 0.6 ms and all of them at 1.5 ms. (The 8 of 25 is an observed
result, 0.0006 ms from a change on either side: the count is steep in `lead`,
about 4 of 25 at 0.59 and more than 20 at 0.61.) A longer `lead` helps only
so far:
the window never starts earlier than 1.5 ms before the reference's spike, nor
than halfway to the previous spike. With 400 µm internodes the tested values
of `lead` (0.02, 0.6, 0.9, 1.5, 2 and `inf`) name nodes outside the AIS for
all 25 spikes. (At `lead=0` the search starts at the reference's rise and
can extend 0.1 ms after it; the five machines tried found 2 to 9 of the 25
spikes.) With 200 µm
internodes, `freq=600` and `g_e=1.04e8` a `lead` of 1.5 ms finds 7 of 41
starts in the AIS. There, read the run with a nearer reference node (below):
reference 15 with `lead=1.0` gives 25 of 25 starts to the AIS in the first
case, reference 17 with `lead=1.5` gives 41 of 41 in the second.

### The warning for a short `lead`

`initiation_fractions` issues `msoaxon.ShortLeadWarning`, once a call, when it
finds a look-back that is too short or cut off. Its text says which. The
warning is a heuristic. It caught these two faults in many of the reads that
were tested and missed them in others (listed below), so **a read without
the warning is not proof that the sites are right**. Compare with a longer look-back (`lead=math.inf`, or twice the lead).
Unchanged fractions do not establish that the sites are right. Where the
sites matter, compare with a nearer reference even if the fractions agree.

### Reading a run with a nearer reference

A nearer reference is read with the public functions in three steps.
`initiation_fractions` has no `reference` argument. Make its run yourself:
`t, x = msoaxon.run(cell, "Synaptic", 5.0, t_end, 0.0, t_end,
syn=msoaxon.SynParams(t_end=t_end, syn_freq=freq, gE=g_e, random_in=seed))`.
Read it with `spikes = initiation.spike_sites(t, x, morph, reference=13,
lead=0.6)`, where `reference` is the number of a compartment labelled `"node"`
in `morph.labels`, counted from 1 (the last node is the default), and `lead`
covers the conduction time to that node and not much more. Then
`initiation.site_fractions(spikes, morph)` gives the fractions. The examples
below used references 9, 13 and 17 on a 45-compartment axon without a hillock
(7, 11 and 15 where given), each with `lead` 0.6 and 1.0. A nearer reference is
another reading, not the truth either, and its `lead` matters as much: with
400 µm internodes reference 21 gives 0 of 25 starts to the AIS at `lead=0.6`
and 25 of 25 at 1.0, and reference 9 gives 25 of 25 at 0.6 and 3 of 25 at
1.5. Several references that agree are the strongest check these functions
give; they are still not proof.

### What the warning missed

How the warning works: each spike that is not named in the AIS is read again
with the widest window, and the warning is given if the spike then turns out
to have travelled to its site from further up the axon, judged by the delays
between neighbouring compartments.

Reads that gave no warning although nearer references, or a longer `lead`,
give another count, as observed (`t_end` in ms; default `g_e` and seed unless
given; "references" are those above, which agree with each other in each
case). The lead at which a count changes is not the same on every machine:
between Windows, Linux and macOS, on x86-64 and ARM, it moved by up to about
0.001 ms, because the solver's steps differ. So each lead below is 0.01 ms or
more from a change of its count or of its warning on all five, except the
default 0.6 where it says so, and "near" gives the place of a change to
0.01 ms:

- Unchanged with a longer `lead`, and still not what the references give:
  `internode_length=165`, `freq=450`, `g_e=1.04e8`, `random_in=1`,
  `t_end=40`: 14 of 15 starts in the AIS at `lead` 0.8, 1.0, 1.5, 1.6, 2.0
  and `inf`; the references give 15 of 15. The last AIS compartment rises
  0.116 ms before node 1 in that spike. On the default cell, `freq=550`,
  `g_e=4e7`, `t_end=100`: 27 of 32 at `lead=0.55` and at the default 0.6
  with the warning (the warning stops 0.007 ms above 0.6, with 28 of 32);
  31 of 32 at 0.9, 1.0, 1.2 and `inf` without it; references 7, 11 and 15
  give 32 of 32.
- Weak input, slow axon: `internode_length=135`, `freq=450`, `t_end=40`:
  3 of 5 at `lead=0.7` and 0.75, 4 of 5 at 0.822, 5 of 5 at 0.87 and `inf`
  (it warns at 0.62 and 0.65, with 2 of 5; the last change is near 0.83).
  `internode_length=135`, `freq=300`, `random_in=1`, `t_end=40`: 8 of 9 at
  `lead` 0.55, 0.6, 0.8 and 0.85; 9 of 9 at 0.9, 1.0 and `inf`.
- Unequal internodes: `internode_length=80` with a first internode of 400 µm
  (`internode_scale=np.r_[5.0, np.ones(20)]`), `freq=200`, `g_e=1.04e8`,
  `t_end=20`: 0 of 3 at `lead=0.38`, 3 of 3 at 0.45 and `inf` (the changes
  are near 0.41); the references give 3 of 3.
- A later, shorter AIS: `ais_length=16`, `ais_start=2`, `freq=475`,
  `g_e=1.04e8`, `random_in=31`, `t_end=16.75`: 5 of 6 at `lead=0.58` and at
  the default 0.6, 6 of 6 at 0.65 and `inf` (the change is near 0.62);
  references 10, 14 and 18 give 6 of 6.
- A high rate: `internode_length=151`, `ais_length=24`, `freq=650`,
  `g_e=1.04e8`, `random_in=73`, `t_end=9.4`: 1 of 2 at `lead=0.96`, 2 of 2
  at 1.03 and `inf` (the change is near 0.99); the references give 2 of 2.
- A short AIS: `ais_length=10`, default input, `t_end=40`: 0 of 7 with the
  warning at `lead=0.2`; without it 4 of 7 at 0.45, 5 of 7 at 0.55 and at
  the default 0.6, and 7 of 7 at 0.75 and 1.0 (the warning stops near 0.42,
  with 3 of 7 just below); references 7, 11 and 15 give 7 of 7.
- An EPSP's peak taken for a start, where no read is known to be right:
  `internode_length=150`, `freq=200`, `g_e=5e6`: 11 of 14 at `lead=0.6`,
  14 of 14 at 1.5. On the default cell, `freq=450`, `g_e=1.04e8`,
  `t_end=30`: 9 of 10 at `lead=0.6` and 0.69, 10 of 10 at 0.76 (the change
  is near 0.72).

These are what was seen in the runs that were tried, not bounds on what can
go wrong.

`spike_sites` does not warn. Axial resistivity stays 100 Ω·cm.

<a id="sweeps-of-the-axon-geometry-81"></a>

### Sweeps of the axon geometry

`uv run scripts/axon_geometry.py` (also run by `publish_tables.py`, as
`axon_geometry`) varies the 45-compartment model's axon with `with_axon` and
measures where spikes start, the thresholds, the somatic spike, the coincidence
window and conduction. `--rows` picks a part and `--quick` is a smoke test. The
tables took 56 s wall with 3 workers
([provenance](provenance.md#provenance-of-the-geometry-tables)).

In short:

- **AIS length is the geometry that matters most.** From 14 to 24 µm the AIS
  threshold falls from 59.1 to 42.8 nS and the window widens from 189 to 207 µs.
  Internode length, 50 to 150 µm, moves them by 2.7 nS and 3 µs.
- **A spike can reach the last node below the published threshold.** At the
  default geometry one arrives from 45.4 nS, while the distal AIS is 10 mV above
  the soma only from 48.0 nS. Between the two, the 10 mV criterion reports no
  spike although one is conducted. So both thresholds are given.
- **Distal initiation follows Lehnert et al. 2014's trends** when it is read with
  their own detector: clearly more with shorter internodes, and more with a
  thicker axon if a spike starting at any node counts.
- **The Goethals-Brette slope holds for AIS length, not for AIS position.**
- **At 3× the myelin capacitance every pair tested still conducts.** Conduction
  fails at 15 to 22× the default.

What the tables hold:

- **AIS threshold**: the coincident EPSG pair at which the distal AIS rises 10 mV
  above the soma. It is the threshold used on the rest of this page, and every
  "× threshold" is a multiple of it. The window and the rheobase use the same
  criterion.
- **Conducted threshold**: the smallest pair whose spike arrives, meaning that the
  last node rises 60 mV above rest (`initiation.RISE`). The values are rounded to
  0.01 nS, so a pair at the printed value can fall just short: seven of the 29
  printed here do. The JSON holds the full value.
- **Spike height**: the distal AIS above the soma, for a pair at 2× threshold.
- **3% window**: as under "Coincidence window".
- **Conduction** and **speed**: from the first node to the last, by steepest rise,
  for a pair at 2× threshold. The chain always has 21 internode-node pairs, so a
  shorter internode makes a shorter axon: compare speeds, not times.
- **Where sustained spikes start**: under 350 Hz noise, three seeds of 200 ms
  pooled, at `gE` 0.65e7 (weak) and 1.3e7 (default). "Any node" is what Lehnert et
  al. call distally initiated; "node 1 or 2" and "beyond" split it. The columns are
  rounded separately.

The distal AIS is the last compartment labelled "AIS". `diameter` sets the whole
axon: the nodes, the distal AIS and the end of the AIS's taper widen with the
internodes, so the Na conductance of the AIS and the nodes rises with it.

#### Lehnert et al.'s ranges

AIS length, internode length and diameter over the ranges that Lehnert et al. 2014
([doi](https://doi.org/10.1523/JNEUROSCI.4038-13.2014)) measured, plus the 1.5 µm
diameter of their Fig. 5. They measured the first internode only, so it is varied
alone and together with the other 20.

| Geometry | AIS threshold (nS) | Conducted threshold (nS) | Spike height (mV) | Rheobase (pA) | Somatic spike at 1.5 / 2 / 3× rheobase (mV) | 3% window (µs) | Conduction (ms) | Speed (m/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 48.01 | 45.38 | 38.4 | 3784 | 7.4 / 13.3 / 18.0 | 201.2 | 0.378 | 5.35 |
| AIS 14 µm | 59.11 | 50.37 | 20.6 | 4614 | 9.8 / 14.3 / 19.7 | 189.1 | 0.374 | 5.40 |
| AIS 18.8 µm | 49.81 | 46.44 | 34.7 | 3918 | 7.7 / 13.3 / 18.2 | 199.2 | 0.377 | 5.36 |
| AIS 24 µm | 42.78 | 41.75 | 50.4 | 3400 | 6.9 / 13.6 / 18.0 | 206.7 | 0.381 | 5.31 |
| first internode 50 µm | 47.14 | 44.66 | 39.3 | 3712 | 7.0 / 13.1 / 17.9 | 201.9 | 0.378 | 5.35 |
| first internode 150 µm | 48.60 | 46.44 | 37.7 | 3850 | 7.9 / 13.6 / 18.3 | 200.6 | 0.377 | 5.36 |
| all internodes 50 µm | 45.88 | 43.05 | 39.9 | 3589 | 6.0 / 12.5 / 17.4 | 203.4 | 0.194 | 5.25 |
| all internodes 150 µm | 48.54 | 46.88 | 37.8 | 3854 | 7.9 / 13.6 / 18.3 | 200.7 | 0.566 | 5.33 |
| diameter 0.5 µm | 46.59 | 44.47 | 41.9 | 3689 | 6.4 / 12.7 / 17.5 | 202.6 | 0.442 | 4.57 |
| diameter 0.6 µm | 47.57 | 45.10 | 39.5 | 3756 | 7.1 / 13.1 / 17.9 | 201.7 | 0.399 | 5.06 |
| diameter 0.8 µm | 48.75 | 45.86 | 36.3 | 3831 | 8.1 / 13.7 / 18.4 | 200.4 | 0.339 | 5.96 |
| diameter 1.5 µm | 50.31 | 46.97 | 30.4 | 3917 | 10.4 / 15.1 / 19.7 | 199.0 | 0.233 | 8.66 |
| AIS 14, internodes 50 µm | 55.76 | 46.77 | 22.0 | 4345 | 8.4 / 13.5 / 18.9 | 193.0 | 0.189 | 5.39 |
| AIS 14, internodes 150 µm | 60.58 | 53.06 | 19.9 | 4735 | 10.3 / 14.7 / 20.0 | 187.3 | 0.564 | 5.36 |
| AIS 24, internodes 50 µm | 41.50 | 40.25 | 51.6 | 3268 | 5.9 / 12.9 / 17.6 | 207.8 | 0.198 | 5.15 |
| AIS 24, internodes 150 µm | 42.93 | 42.58 | 49.8 | 3432 | 7.1 / 13.7 / 18.1 | 206.4 | 0.568 | 5.31 |

The somatic spike stays small throughout: 5.9 to 10.4 mV at 1.5× rheobase and 17.4
to 20.0 mV at 3×.

Two detectors read where the sustained spikes start, from the same runs. Both find
the same number of spikes in every row.

- **This repository's** (`initiation.spike_sites`, "Other benchmarks") takes spikes
  at the last node, and as the site the earliest steepest rise. It looks back by
  `lead`, here the conduction time plus 0.222 ms for every geometry, which gives
  the default geometry its usual 0.6 ms.
- **Lehnert et al.'s** (in the script) takes spikes at their seventh node and
  follows the voltage peaks back from node to node into the AIS, each inside a
  window of 5.33 times the node-to-node conduction time, three quarters of it
  before the peak downstream. The earliest peak is the site. It cannot report a
  site past the seventh node.

By this repository's detector, under which a pair at 1.5× threshold starts in the
AIS in every geometry on this page:

| Geometry | `lead` (ms) | Weak: spikes | Weak: any node | Weak: node 1 or 2 | Weak: beyond | Default: spikes | Default: any node | Default: node 1 or 2 | Default: beyond |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.60 | 80 | 38% | 36% | 1% | 165 | 8% | 8% | 1% |
| AIS 14 µm | 0.60 | 56 | 39% | 36% | 4% | 157 | 11% | 10% | 1% |
| AIS 18.8 µm | 0.60 | 76 | 37% | 26% | 11% | 164 | 10% | 9% | 1% |
| AIS 24 µm | 0.60 | 96 | 14% | 10% | 3% | 174 | 5% | 5% | 0% |
| first internode 50 µm | 0.60 | 84 | 40% | 35% | 6% | 166 | 11% | 10% | 1% |
| first internode 150 µm | 0.60 | 76 | 24% | 16% | 8% | 164 | 4% | 3% | 1% |
| all internodes 50 µm | 0.42 | 90 | 52% | 30% | 22% | 172 | 17% | 12% | 5% |
| all internodes 150 µm | 0.79 | 70 | 17% | 16% | 1% | 163 | 4% | 3% | 1% |
| diameter 0.5 µm | 0.66 | 84 | 31% | 29% | 2% | 166 | 5% | 5% | 0% |
| diameter 0.6 µm | 0.62 | 80 | 38% | 36% | 1% | 166 | 7% | 7% | 1% |
| diameter 0.8 µm | 0.56 | 79 | 35% | 24% | 11% | 164 | 10% | 9% | 1% |
| diameter 1.5 µm | 0.46 | 77 | 43% | 21% | 22% | 164 | 13% | 9% | 4% |
| AIS 14, internodes 50 µm | 0.41 | 76 | 71% | 36% | 36% | 164 | 34% | 25% | 9% |
| AIS 14, internodes 150 µm | 0.79 | 49 | 37% | 35% | 2% | 152 | 12% | 12% | 0% |
| AIS 24, internodes 50 µm | 0.42 | 107 | 36% | 23% | 13% | 175 | 9% | 6% | 2% |
| AIS 24, internodes 150 µm | 0.79 | 89 | 7% | 7% | 0% | 169 | 1% | 1% | 0% |

In the 0.8 µm row, one spike starts almost at the same time in the AIS and at a node. On some computers the node is first, and the row then reads 37% and 25% in place of 35% and 24%.

By Lehnert et al.'s detector:

| Geometry | Node to node (µs) | Weak: spikes | Weak: any node | Weak: node 1 or 2 | Weak: beyond | Default: spikes | Default: any node | Default: node 1 or 2 | Default: beyond |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 21.1 | 80 | 25% | 24% | 1% | 165 | 4% | 4% | 0% |
| AIS 14 µm | 21.1 | 56 | 34% | 30% | 4% | 157 | 12% | 11% | 1% |
| AIS 18.8 µm | 21.1 | 76 | 29% | 22% | 7% | 164 | 7% | 7% | 0% |
| AIS 24 µm | 21.2 | 96 | 11% | 10% | 1% | 174 | 4% | 4% | 0% |
| first internode 50 µm | 21.4 | 84 | 29% | 24% | 5% | 166 | 5% | 4% | 1% |
| first internode 150 µm | 20.8 | 76 | 24% | 17% | 7% | 164 | 4% | 4% | 0% |
| all internodes 50 µm | 11.3 | 90 | 53% | 46% | 8% | 172 | 21% | 17% | 3% |
| all internodes 150 µm | 31.0 | 70 | 16% | 14% | 1% | 163 | 3% | 3% | 0% |
| diameter 0.5 µm | 24.2 | 84 | 24% | 23% | 1% | 166 | 2% | 2% | 0% |
| diameter 0.6 µm | 22.1 | 80 | 22% | 22% | 0% | 166 | 4% | 4% | 1% |
| diameter 0.8 µm | 19.1 | 79 | 29% | 28% | 1% | 164 | 7% | 7% | 0% |
| diameter 1.5 µm | 13.8 | 77 | 32% | 18% | 14% | 164 | 10% | 9% | 2% |
| AIS 14, internodes 50 µm | 11.0 | 76 | 58% | 36% | 22% | 164 | 78% | 74% | 4% |
| AIS 14, internodes 150 µm | 31.3 | 49 | 33% | 33% | 0% | 152 | 9% | 9% | 0% |
| AIS 24, internodes 50 µm | 11.7 | 107 | 34% | 29% | 5% | 175 | 8% | 7% | 1% |
| AIS 24, internodes 150 µm | 31.0 | 89 | 4% | 4% | 0% | 169 | 1% | 1% | 0% |

Against Lehnert et al., who report that 5–60% of spikes start at node 1 or 2 under
sustained input:

- **The share at node 1 or 2** is 4 to 46% at the weak drive and 1 to 74% at the
  default one by their detector, and 7 to 36% and 1 to 25% by this repository's. At
  the default drive many geometries are below 5%: 8 of the 16 by theirs, 4 by this
  repository's.
- **Internode length: reproduced.** They find more distal spikes with shorter
  internodes. With their detector the share at any node at 150, 100 and 50 µm is
  16%, 25% and 53% at the weak drive and 3%, 4% and 21% at the default one. The rise
  from 150 to 50 µm is there in every noise seed.
- **Diameter: the same direction, less surely.** They find more distal spikes in
  thicker axons. From 0.66 to 1.5 µm the share at any node, with their detector,
  goes from 20 of 80 to 25 of 77 spikes at the weak drive (+7.5 points, standard
  error about 7) and from 6 of 165 to 17 of 164 at the default drive (+6.7, about
  3). So the rise at the weak drive is within the sampling uncertainty. It also
  comes entirely from nodes beyond node 2; at nodes 1 and 2 the share falls there.
  The errors take the spikes as independent, and the rows share their noise seeds,
  so they are only a guide.

| Diameter (µm) | Lehnert's: weak, any node | node 1 or 2 | beyond | Lehnert's: default, any node | node 1 or 2 | beyond | This repository's: weak, any node | default, any node |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.5 | 24% | 23% | 1% | 2% | 2% | 0% | 31% | 5% |
| 0.6 | 22% | 22% | 0% | 4% | 4% | 1% | 38% | 7% |
| 0.66 (default) | 25% | 24% | 1% | 4% | 4% | 0% | 38% | 8% |
| 0.8 | 29% | 28% | 1% | 7% | 7% | 0% | 35% | 10% |
| 0.83 (L/d 120) | 27% | 24% | 3% | 7% | 7% | 0% | 37% | 10% |
| 1.5 | 32% | 18% | 14% | 10% | 9% | 2% | 43% | 13% |
| 1.67 (L/d 60) | 40% | 26% | 14% | 12% | 10% | 2% | 45% | 13% |

In the 0.8 row, one spike starts almost at the same time in the AIS and at a node. On some computers the node is first, and this repository's weak share then reads 37% in place of 35%.

How far to trust the shares:

- **The input is held fixed here, not the firing.** Lehnert et al. compare
  geometries at a spike probability of 15%. Here the spike counts differ between
  rows.
- **"Distally initiated" is read as any node**, from the captions of their Figs. 5
  and 7. Their text names only the first two nodes as sites. Their values were read
  from the text and captions, not off the plots.
- **The shares of the short AIS and the long internodes are not settled.** They
  depend on how far back this repository's detector looks. The table gives its
  share at node 1 or 2 at the weak drive for three margins added to the conduction
  time. With a 14 µm AIS and 150 µm internodes it goes from 47% to 14%. The share
  beyond node 2 is the same at all three margins. With a long margin, an EPSP's
  own peak in the AIS starts to pass for its upstroke. Lehnert et al.'s detector
  does not use `lead`.

| Geometry | margin 0.122 ms (`--lead 0.5`) | 0.222 ms (0.6, used) | 0.322 ms (0.7) |
| --- | --- | --- | --- |
| default | 36% | 36% | 28% |
| AIS 14 µm | 45% | 36% | 20% |
| AIS 18.8 µm | 26% | 26% | 20% |
| AIS 24 µm | 10% | 10% | 9% |
| first internode 50 µm | 35% | 35% | 29% |
| first internode 150 µm | 21% | 16% | 11% |
| all internodes 50 µm | 30% | 30% | 30% |
| all internodes 150 µm | 21% | 16% | 11% |
| diameter 0.5 µm | 31% | 29% | 25% |
| diameter 0.6 µm | 36% | 36% | 30% |
| diameter 0.8 µm | 25% | 24% | 18% |
| diameter 1.5 µm | 21% | 21% | 17% |
| AIS 14, internodes 50 µm | 39% | 36% | 24% |
| AIS 14, internodes 150 µm | 47% | 35% | 14% |
| AIS 24, internodes 50 µm | 23% | 23% | 23% |
| AIS 24, internodes 150 µm | 7% | 7% | 4% |
| L/d 60 by length | 32% | 32% | 32% |
| L/d 120 by length | 34% | 34% | 27% |
| L/d 60 by diameter | 21% | 21% | 18% |
| L/d 120 by diameter | 24% | 24% | 16% |

In the 0.8 µm row, one spike starts almost at the same time in the AIS and at a node. On some computers the node is first, and the 0.222 ms column then reads 25% in place of 24%.

- **With a 14 µm AIS and 50 µm internodes the detectors disagree**: at the default
  drive theirs puts 74% at node 1 or 2 and this repository's 25%, and only 39 of 164
  spikes get the same place (AIS, node 1, node 2 or beyond). In 96 of them the AIS
  has the earlier steepest rise (by 6.5 µs, median) and node 1 the earlier peak (by
  5.6 µs). Differences that small do not settle which of the two is the site. At the
  default geometry the detectors agree on 60 of 80 spikes at the weak drive and 153
  of 165 at the default one.
- **Lehnert et al.'s text leaves parts of their detector open.** The script takes
  the simplest choice. The last column is the largest change in any share when the
  choice is varied, over all 20 geometries and both drives.

| Left open | Taken | Largest change if varied |
|---|---|---|
| The voltage at the seventh node that counts as a spike | 60 mV above rest | none at 40 or 80 mV |
| The current step that gives the node-to-node time | 3× rheobase at the soma; mean over nodes 1 to 7, peak to peak | 2.6 points with the conduction time of the pair at 2× threshold; 8.2 with a time 25% longer and 4.1 with one 20% shorter |
| Several peaks in a window | the highest | none with the first or the nearest |
| A compartment without a peak in its window | passed over; the window stays at the last peak found | 3.7 points if the search stops there |
| The window inside the AIS | the same as between nodes | not varied |
| Spikes whose peak first falls and then grows, which they count as distal | a node whose peak is lower than both the AIS's and the seventh node's | none: no spike here meets it |
| Time of a peak between solver steps | vertex of a parabola through three samples; the −50 mV floor applies to that vertex | none with the floor on the sampled height |
| Ties | the earliest peak in a window; the compartment nearest the soma | no tie in time occurred |

Their second rule for the AIS, a shoulder in place of a peak, is meant for raised
input resistances and is not used.

#### L/d 60 against 120

L/d is internode length over the axon's inner diameter; the default is 152.
The project's literature notes
([issue 81](https://github.com/JJBalisan/msoaxon/issues/81)) give about 60 for
gerbil and 123 to 130 for mouse. They cite Stange-Marten et al. 2017
([doi](https://doi.org/10.1073/pnas.1702290114)), of which only the abstract was
read here. Each value is reached in two ways: by the length at the default diameter,
and by the diameter at the default length.

| Geometry | AIS threshold (nS) | Conducted threshold (nS) | Spike height (mV) | Rheobase (pA) | Somatic spike at 1.5 / 2 / 3× rheobase (mV) | 3% window (µs) | Conduction (ms) | Speed (m/s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 48.01 | 45.38 | 38.4 | 3784 | 7.4 / 13.3 / 18.0 | 201.2 | 0.378 | 5.35 |
| L/d 60 by length | 44.86 | 42.29 | 40.4 | 3499 | 5.3 / 12.1 / 17.1 | 204.6 | 0.156 | 5.21 |
| L/d 120 by length | 47.43 | 44.54 | 38.9 | 3729 | 7.0 / 13.1 / 17.9 | 201.8 | 0.301 | 5.33 |
| L/d 60 by diameter | 50.50 | 47.10 | 29.4 | 3926 | 10.9 / 15.4 / 20.0 | 198.9 | 0.219 | 9.22 |
| L/d 120 by diameter | 48.88 | 45.95 | 35.9 | 3840 | 8.2 / 13.8 / 18.5 | 200.2 | 0.331 | 6.11 |

By this repository's detector:

| Geometry | `lead` (ms) | Weak: spikes | Weak: any node | Weak: node 1 or 2 | Weak: beyond | Default: spikes | Default: any node | Default: node 1 or 2 | Default: beyond |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 0.60 | 80 | 38% | 36% | 1% | 165 | 8% | 8% | 1% |
| L/d 60 by length | 0.38 | 97 | 64% | 32% | 32% | 174 | 22% | 14% | 8% |
| L/d 120 by length | 0.52 | 85 | 41% | 34% | 7% | 166 | 11% | 10% | 1% |
| L/d 60 by diameter | 0.44 | 77 | 45% | 21% | 25% | 164 | 13% | 9% | 4% |
| L/d 120 by diameter | 0.55 | 79 | 37% | 24% | 13% | 164 | 10% | 9% | 1% |

By Lehnert et al.'s detector:

| Geometry | Node to node (µs) | Weak: spikes | Weak: any node | Weak: node 1 or 2 | Weak: beyond | Default: spikes | Default: any node | Default: node 1 or 2 | Default: beyond |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| default | 21.1 | 80 | 25% | 24% | 1% | 165 | 4% | 4% | 0% |
| L/d 60 by length | 9.2 | 97 | 76% | 58% | 19% | 174 | 36% | 31% | 5% |
| L/d 120 by length | 17.0 | 85 | 32% | 26% | 6% | 166 | 6% | 6% | 0% |
| L/d 60 by diameter | 13.1 | 77 | 40% | 26% | 14% | 164 | 12% | 10% | 2% |
| L/d 120 by diameter | 18.7 | 79 | 27% | 24% | 3% | 164 | 7% | 7% | 0% |

- **A shorter internode alone changes speed little**: 5.21 m/s at L/d 60 against
  5.33 at 120, about 2% slower.
- **A wider axon is faster**: 9.22 against 6.11 m/s, +51%. That also widens the
  nodes and the distal AIS.
- Stange-Marten et al. report that the gerbil's fast axons have myelination adapted
  for speed. Those axons are inputs to the sound localization circuit, not the MSO
  neuron's own axon, so this compares the geometry only.

#### The Goethals-Brette slope

Goethals & Brette 2020 ([doi](https://doi.org/10.7554/eLife.53432)) predict that the
somatic voltage threshold falls by about 5 mV for every e-fold of AIS length or of
the position of its middle; their biophysical model gives 6–7 mV for both. They take
the soma's highest potential in a trial that does not spike. Here it is that of a
100 ms step 0.02% below rheobase. The rest is rebalanced to −68 mV. "Conducted"
counts a spike at the last node and is the one to compare with theirs. "AIS" uses
the 10 mV criterion, and the step just below it can still send a spike down the
axon. The axial resistance runs from the soma's centre to the AIS's middle.

| AIS length (µm) | AIS middle (µm) | Hillock KLT | Axial resistance (MΩ) | AIS Na (nS) | V threshold, AIS (mV) | V threshold, conducted (mV) |
| --- | --- | --- | --- | --- | --- | --- |
| 14 | 22 | on | 13.84 | 159 | −51.51 | −53.06 |
| 20 | 22 | on | 15.31 | 228 | −53.84 | −54.39 |
| 28 | 22 | on | 17.27 | 318 | −55.95 | −56.07 |
| 40 | 22 | on | 20.21 | 455 | −58.11 | −58.11 |
| 20 | 12 | on | 10.58 | 228 | −52.56 | −53.63 |
| 20 | 15 | on | 12.00 | 228 | −53.00 | −53.88 |
| 20 | 30 | on | 19.10 | 228 | −54.52 | −54.86 |
| 20 | 40 | on | 23.83 | 228 | −55.08 | −55.26 |
| 14 | 22 | off | 13.84 | 159 | −51.74 | −53.23 |
| 20 | 22 | off | 15.31 | 228 | −53.94 | −54.48 |
| 28 | 22 | off | 17.27 | 318 | −55.99 | −56.10 |
| 40 | 22 | off | 20.21 | 455 | −58.11 | −58.11 |
| 20 | 12 | off | 10.58 | 228 | −52.56 | −53.63 |
| 20 | 15 | off | 12.00 | 228 | −53.02 | −53.89 |
| 20 | 30 | off | 19.10 | 228 | −54.77 | −55.09 |
| 20 | 40 | off | 23.83 | 228 | −55.57 | −55.73 |

The length sweep holds the middle at 22 µm, the position sweep the length at 20 µm:

| Hillock KLT | Readout | Fall per e-fold of length (mV) | of position (mV) | of axial resistance (mV) |
| --- | --- | --- | --- | --- |
| on | AIS | 6.29 | 2.12 | 3.13 |
| on | conducted | 4.82 | 1.37 | 2.03 |
| off | AIS | 6.08 | 2.51 | 3.72 |
| off | conducted | 4.66 | 1.74 | 2.59 |

- **Length agrees**: 4.7 to 6.3 mV.
- **Position does not**: 1.4 to 2.5 mV, about half of their 5 mV at most. Taking
  the hillock's KLT out raises it by only about 0.4 mV.
- **The wide hillock explains only part of the gap.** Their law comes from the axial
  resistance to the AIS, and the builder's hillock (1.64 µm wide, against 0.66 µm
  for the axon) adds little of it per µm. Per e-fold of axial resistance the fall is
  2.0 to 2.6 mV for the conducted spike and 3.1 to 3.7 mV for the AIS, still below
  5 mV. The rest is unexplained.
- Na density, the third term of their law, is not swept: `with_axon` has no such
  knob. The AIS has only two compartments and the hillock one, at every length.

#### Myelin capacitance

Lehnert et al. write that a myelin capacitance "three times or higher" would cause
propagation failures in their model. The sustained spikes are three seeds of 200 ms
at the default drive.

| Myelin (µF/cm²) | × default | AIS threshold (nS) | Conducted threshold (nS) | Last node's peak, pair at 2× (mV) | Conduction (ms) | Sustained spikes at the last node |
| --- | --- | --- | --- | --- | --- | --- |
| 0.01 | 1× | 48.01 | 45.38 | 56.2 | 0.378 | 165 |
| 0.0111 | 1.11× | 48.15 | 45.63 | 55.9 | 0.394 | 165 |
| 0.02 | 2× | 48.73 | 47.27 | 53.1 | 0.519 | 162 |
| 0.0333 | 3.33× | 49.15 | 48.80 | 48.5 | 0.692 | 159 |
| 0.05 | 5× | 49.51 | 49.89 | 42.6 | 0.899 | 156 |
| 0.07 | 7× | 49.83 | 50.67 | 36.0 | 1.141 | 153 |
| 0.1 | 10× | 50.22 | 51.46 | 27.0 | 1.516 | 150 |
| 0.15 | 15× | 50.72 | 53.29 | 15.2 | 2.208 | 93 |
| 0.2 | 20× | 51.13 | 61.76 | 6.4 | 3.050 | 45 |

The largest capacitance at which a pair's spike still reaches the last node, taking
conduction to fail once and for good as the capacitance rises:

| Pair, × AIS threshold | Failure edge (µF/cm²) | × default |
| --- | --- | --- |
| 1.05 | 0.1496 | 15× |
| 1.5 | 0.2172 | 21.7× |
| 2 | 0.2177 | 21.8× |
| 4 | 0.2213 | 22.1× |

- **At 3× their 0.0111 µF/cm² every pair tested still conducts.** The last node
  peaks at 48.5 mV with the pair at 2× threshold, and no pair fails before 15×.
- **That does not rule out some failures.** Theirs need not mean that every spike
  is lost. Under sustained input 159 spikes arrive at 3×, against 165, but that
  counts arrivals only, not whether every spike that started arrived. They give no
  criterion or input for their failures, so their exact case is not tested.
- **What 3× costs is speed**: conduction takes 0.69 ms, against 0.39 ms at
  their 0.0111 µF/cm².
- From about 5× the conducted threshold lies above the AIS threshold, so the AIS can
  meet the 10 mV criterion without a conducted spike.

### Longer axons and a side branch

`multi.with_axon(n_nodes=...)` gives the axon another number of nodes than
the 21 of `msoAxon.m`: 1 to 999 internode and node pairs, each like those of
the default chain. The first node stays compartment 5. With 21 nodes the cell
is the default one, to the bit. New in 2.1.0.

**What is not known.** The far part of the MSO axon is poorly measured, and
no conduction time from the MSO to the inferior colliculus was found. More
nodes here are more of the same modelled axon. They are not a measured
shape, and the speeds below are the model's, not the animal's.

The first nodes give what they give today. With 26 to 201 nodes, the spike
passes each of the first six nodes within 0.003 µs of its time in the
default cell. With 26 and with 41 nodes, the thresholds for a pair of
EPSGs at nodes 3, 5 and 15 agree with the default cell's to 5 parts in a
million.

The conduction speed is not the same all along the axon. It is high as the
spike leaves the AIS (6.7 m/s from node 1 to node 2), settles by about node
17, and rises again over the last six nodes before the closed end (17 m/s
into the last node). In between it is steady at 4.89 to 4.90 m/s. The table
has the speed over three stretches, for one spike started by a step of
6000 pA into the soma, read where each node rises through -20 mV:

| Nodes | Nodes 1 to 6 (m/s) | Nodes 6 to 11 (m/s) | Nodes 11 to 16 (m/s) | Last five steps (m/s) |
|---|---|---|---|---|
| 8 | 6.060 | | | 7.234 |
| 12 | 5.606 | 5.578 | | 6.610 |
| 16 | 5.589 | 4.970 | 6.505 | 6.505 |
| 21 (default) | 5.587 | 4.959 | 4.908 | 6.477 |
| 26 | 5.587 | 4.959 | 4.901 | 6.472 |
| 31 | 5.588 | 4.959 | 4.901 | 6.473 |
| 41 | 5.588 | 4.959 | 4.901 | 6.476 |
| 61 | 5.588 | 4.959 | 4.901 | 6.481 |
| 101 | 5.588 | 4.959 | 4.901 | 6.485 |
| 201 | 5.587 | 4.959 | 4.901 | 6.488 |

So the speed no longer changes with the number of nodes from **26 nodes**
on, if it is read six nodes or more before the end. The default cell, with
21 nodes, has no steady stretch: its slowest step, from node 13 to node 14,
is 4.903 m/s, 0.2% above the steady speed. Read a speed from the run:

```python
import numpy as np

import msoaxon
from msoaxon import Multi, multi

morph = multi.with_axon(n_nodes=41)
t, x = msoaxon.run(Multi(node=3, morph=morph), "step", 1.0, 2.0, 6000.0, 8.0)


def passes(node, level=-20.0):  # ms; node k is compartment 3 + 2 * k
    v = x[:, 2 + 2 * node]
    i = int(np.argmax(v >= level))
    return t[i - 1] + (level - v[i - 1]) * (t[i] - t[i - 1]) / (v[i] - v[i - 1])


pitch = 101.0  # um: an internode of 100 and a node of 1
speed = (16 - 11) * pitch / (passes(16) - passes(11)) * 1e-3  # 4.901 m/s
```

On a long axon the spike takes longer to reach the last node than
`initiation`'s look-back allows (about 0.02 ms a node). Read where a spike
starts with a near reference, such as `reference=45`, node 21 (see "Reading
a run with a nearer reference" above).

**A side branch** is built with `multi.tree`, of the same compartments. The
axon stays numbered as it is and the branch follows. Here 20 pairs hang on
node 20 of an axon of 40 nodes:

```python
axon = multi.with_axon(n_nodes=40)
at = 3 + 2 * 20  # the number of node 20
copy = np.arange(at, at + 2 * 20)  # 0-based: the 20 pairs after it
fields = ("sa", "cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk")
n = axon.n
cell = multi.tree(
    roles=["soma"] + ["axon"] * (n - 1 + copy.size),
    parents=[*range(1, n), at, *range(n + 1, n + copy.size)],
    g_ax=np.r_[axon.g_ax, axon.g_ax[copy - 1]],
    labels=[*axon.labels, *("branch internode", "branch node") * 20],
    **{f: np.r_[getattr(axon, f), getattr(axon, f)[copy]] for f in fields},
)
```

The spike goes down both branches, at the same times if they are alike. The
branch point delays it by 23 µs behind the point and by less than 0.1 µs
at the first ten nodes. Each branch ends at its last node, a closed end, as
the axon does.

Where a spike starts is read along one path. The branch's compartments have
labels of their own here, so `initiation` reads the main axon as it does
without the branch. To read the branch, name its label and give its last
node as the `reference`:

```python
from msoaxon import initiation

t, x = msoaxon.run(Multi(node=3, morph=cell), "step", 1.0, 2.0, 6000.0, 8.0)
side = initiation.spike_sites(
    t,
    x,
    cell,
    labels=("AIS", "node", "branch node"),
    reference=cell.n,  # the last node of the branch
    lead=1.0,  # ms: the spike takes 0.8 ms to get there
)
```

With these labels the sites are on two branches. `spike_sites` then reads
the sites on the way from the soma to the `reference`, and those beyond it:
here the AIS, nodes 1 to 20 and the branch's nodes. Nodes 21 to 40 of the
main axon are off that way. They are left out of the reading: none of them
is named as the start of a spike, though each `Spike` still holds their
times. The same holds if both branches have the label `"node"`: the
`reference` says which branch is read. New in 2.1.0.

Three cases are refused, with an error that says what to give:

- No `reference`: a branched axon has no one last node.
- A `reference` before the fork: the sites beyond it are on two branches.
- A label of `labels` whose compartments are all on other branches: give a
  `reference` at one of them or beyond it.

`site_fractions` numbers a node along its own way from the soma, and the
nodes before the fork count: here the branch's first node is a node 21. Two
branches may each have a node 2. `initiation_fractions` takes no
`reference`: it refuses a cell whose `"AIS"` and `"node"` compartments are
on two branches. Give the other branches labels of their own, as above, and
it reads the main axon.

## Dendrites

`mso_axon(..., morph=with_dendrites())` adds two dendrites, following the
dendritic variant in Lehnert et al. 2014 (their Fig. 8). The lumped model's 8750
µm² "soma" stands for soma plus dendrites: in the paper's words it "combines the
somatic and dendritic membrane surface", sized for 70 pF. So the dendrites take
their membrane from it rather than being added on top:

- two unbranched dendrites, each 200 µm × 5 µm, five compartments each;
- the soma reduced to 2467 µm², so total membrane stays 8750 µm²;
- somatic Na density scaled up so total Na is unchanged;
- no Na or KHT in the dendrites;
- KLT and h decaying along the dendrites with a 74 µm length constant (Mathews
  et al. 2010, [doi](https://doi.org/10.1038/nn.2530)).

How to use it:

- Dendrite compartments are appended after the axon, so compartments 1–45 keep
  their meaning. Numbers 46–50 are the lateral (ipsilateral) dendrite, 51–55 the
  medial (contralateral), proximal to distal.
- New stimulus `EPSGbilateral`: one EPSG at `input_node` at `start`, the other
  at `input_node2` at `stop`. `input_node2` with any other stimulus raises.
- `membrane(..., morph=D, dendrite_klt_scale=...)` scales dendritic KLT.
- `uv run scripts/dendrites.py` runs every check below.

One thing the paper doesn't state, and one it states that neither variant
does:

- **Axial resistivity.** The model's 100 Ω·cm is kept by default; Mathews
  used 200. `with_dendrites(dendrite_ra=200)` (script: `--dendrite-ra 200`)
  changes it for the dendrites only, and the results are in the section after
  this one.
- **KLT and h.** Lehnert et al. kept the soma's KLT ("The peak conductance at
  the somatic compartment was thereby identical to that of the simpler
  model"), gave h the same gradient, and then matched the input resistance and
  rest to the simpler model "by adjusting the peak conductances of the h
  current and the passive leak current". `conserve_totals=True` (default)
  keeps soma + dendrite totals equal to the lumped model's instead, which
  raises the soma's KLT. `False` starts the gradient at the soma's Table 2
  density, as the paper does, but halves total KLT and fits nothing to the
  input resistance (twice the lumped one, below).

| | Lumped | Dendrites, totals conserved (default) | Dendrites, KLT from soma density | Literature |
|---|---|---|---|---|
| Soma input resistance, end of a 40 ms step / peak | 2.4 / 4.7 MΩ | 2.6 / 4.8 MΩ | 4.9 / 7.7 MΩ | 5 MΩ (Lehnert's model). Measured: about 7 MΩ from the peak of the response at about three weeks of age (Scott et al. 2005, [doi](https://doi.org/10.1523/JNEUROSCI.1016-05.2005)), and about 4 to 5 MΩ at steady state in adult gerbils (Kladisios et al. 2020, [doi](https://doi.org/10.3389/fncel.2020.592213); Siveke et al. 2021, [doi](https://doi.org/10.1038/s41598-021-84230-9)) |
| Somatic EPSP half-width, unitary EPSG at soma | 547 µs | 527 µs | 691 µs | 0.52–0.6 ms |
| Same EPSG at mid-dendrite (100 µm): size, rise, half-width | — | 4.1 mV, 221 µs, 536 µs | 5.3 mV, 265 µs, 697 µs | |
| Mid-dendrite half-width with dendritic KLT removed | — | 689 µs | 910 µs | wider without it (Mathews 2010) |
| Threshold at 0 delay: bilateral vs unilateral | — | 58.5 vs 82.2 | 37.1 vs 44.0 | bilateral lower (Scott 2010) |
| Bilateral / summed unilateral EPSP | — | 0.98 | 1.00 | linear in vivo |
| Coincidence window at 3%, model EPSG / Myoga EPSG | 201 / 219 µs (soma input) | 165 / 181 µs | 223 / 248 µs | 221 µs (Myoga 2014) |
| EPSG-pair threshold curve at the soma vs lumped (max difference) | — | 12% | 50% | "almost identical" (Lehnert) |
| Somatic spike at 1.5 / 2 / 3× rheobase | 7.4 / 13.3 / 18.0 mV | 16.7 / 20.8 / 25.9 mV | 21.0 / 25.9 / 30.9 mV | 17 ± 2 mV mature |

The input resistance is `measure.passive_response`'s `rin_steady`: the value
at the end of a 40 ms step of −2 pA, which is not yet steady. The h current
takes about a second to settle: with the step held for 3 s the three cells
read 2.13, 2.33 and 4.28 MΩ, 12% lower. Experiments also read the end of a
short step.

Conserving the totals is this package's default, not the paper's
construction. With it the somatic EPSG-pair threshold curve stays within 12% of
the lumped model's, a comparison within this package: Lehnert et al. found
their variant's tuning curves and distal AP fractions "almost identical" to the
simpler model's, which this table does not measure. It also fixes the EPSP width
and keeps the somatic spike near mature size.

Neither variant matches everything:

- **Conserving totals** narrows the coincidence window below Myoga's value.
- **The soma-density gradient** matches the input resistance and the window, but
  leaves the spike too large.

Both reproduce the qualitative dendritic results: attenuation along the cable,
EPSP sharpening by dendritic KLT, and the bilateral advantage.

Not yet compared: Winters et al. 2017
([doi](https://doi.org/10.1523/JNEUROSCI.3110-16.2017)) found dendritic
spontaneous EPSPs growing with distance from the soma (length constant 53.6
µm) yet arriving there at a uniform ~0.2 mV, and Callan et al. 2020
([doi](https://doi.org/10.1523/JNEUROSCI.1055-20.2020)) found single fibres
contacting a dendrite at a median of four sites. Both are calibration targets
for synaptic strength against distance once inputs can be placed as fibres.

### Dendritic axial resistivity 200 Ω·cm

`with_dendrites(dendrite_ra=200)` uses Mathews et al.'s 200 Ω·cm in the
dendrites. The soma and axon keep 100, so their conductances stay bit-identical.
Values below are for Ra = 100 → 200.

| | Totals conserved, 100 → 200 | KLT from soma density, 100 → 200 |
|---|---|---|
| Soma input resistance, end of a 40 ms step / peak | 2.6 / 4.8 → 2.8 / 5.0 MΩ | 4.9 / 7.7 → 5.0 / 7.8 MΩ |
| Unitary EPSG at soma: size, half-width | 5.1 mV, 527 µs → 5.8 mV, 476 µs | 6.2 mV, 691 µs → 7.0 mV, 624 µs |
| Same EPSG at mid-dendrite: size, half-width | 4.1 mV, 536 µs → 3.5 mV, 529 µs | 5.3 mV, 697 µs → 4.7 mV, 687 µs |
| Mid / soma EPSP size | 0.79 → 0.60 | 0.84 → 0.67 |
| Threshold at 0 delay: bilateral vs unilateral | 58.5 vs 82.2 → 76.6 vs 206.7 | 37.1 vs 44.0 → 41.5 vs 63.5 |
| Bilateral / summed unilateral EPSP | 0.98 → 1.00 | 1.00 → 1.01 |
| Coincidence window at 3%, model / Myoga EPSG | 165 / 181 → 139 / 149 µs | 223 / 248 → 209 / 230 µs |
| Pair threshold curve at the soma vs lumped (max difference) | 12% → 24% | 50% → 54% |
| Somatic spike at 1.5 / 2 / 3× rheobase | 16.7 / 20.8 / 25.9 → 19.8 / 24.5 / 29.6 mV | 21.0 / 25.9 / 30.9 → 25.9 / 30.7 / 35.4 mV |

What the higher resistivity does:

- **It isolates the soma from the dendrites.** Somatic EPSPs get larger and
  narrower, dendritic EPSPs are attenuated more, and the soma sees less of the
  dendritic membrane.
- **It makes the bilateral advantage much stronger.** With conserved totals, two
  EPSGs on one dendrite need 2.7× the bilateral threshold, up from 1.4×. The
  local depolarisation saturates the synaptic driving force, and dendritic KLT
  shunts it (Scott et al. 2010's argument).
- **Summation stays linear**, within 2%.
- **It moves each variant away from what it already matched.** With conserved
  totals the window narrows further from Myoga's 221 µs, and the curve drifts
  from Lehnert's "almost identical". With the soma-density gradient the window
  is still close (230 µs with the Myoga EPSG), but the spike grows further past
  17 mV.

So 200 Ω·cm doesn't reconcile the two variants. 100 stays the default.

## Parts of a cell and a tree of your own

A cell's compartments have numbers, counted from 1, and roles. The roles
say what a compartment is, whatever its number:

- `"soma"`: compartment 1.
- `"dendrite"`: the compartments that the morphology's `lateral` and
  `medial` name.
- `"axon"`: every other compartment. A hillock is part of the axon.
- `"readout"`: where the cell can be read, the range of `Multi(node=...)`.
  These are the soma and the compartments up to the first dendrite.

Each compartment is the soma, axon or a dendrite. `"readout"` is not a
fourth kind: it overlaps `"soma"` and `"axon"`. It ends before the first
dendrite, also when the axon has compartments numbered after it.

`multi.compartments(morph, role)` returns the numbers:

```python
from msoaxon import multi

morph = multi.with_dendrites(n_seg=3)
print(multi.compartments(morph, "dendrite"))  # [46 47 48 49 50 51]
print(multi.compartments(morph, "readout")[-1])  # 45
```

`multi.tree(...)` builds a `Morphology` from parts. A part is one
compartment. The parts are numbered in the order given. Part 1 is the soma,
and every other part names the part it hangs on:

```python
cell = multi.tree(
    roles=["soma", "axon", "axon", "dendrite"],
    parents=[1, 2, 1],  # of parts 2, 3 and 4
    g_ax=[2.4e-7, 1.1e-7, 3.0e-7],  # each part to its parent [S]
    sa=[8750.0, 34.0, 20.7, 800.0],  # [um^2]
    cap=[0.008, 0.008, 0.008, 0.008],  # [ms nS/um^2]
    g_na=[0.2, 4.0, 4.0, 0.0],  # [nS/um^2], as the other densities
    g_kht=[0.1, 0.0, 0.0, 0.0],
    g_klt=[1.55, 1.55, 1.55, 1.55],
    g_h=[0.02, 0.02, 0.02, 0.02],
    g_lk=[0.0005, 0.0005, 0.0005, 0.0005],
    labels=["soma", "AIS", "AIS", "lateral dendrite"],
)
```

The values are those of a `Morphology`, in its units. `tree` computes
nothing from lengths or diameters: `multi.cylinders` does that (below).
It checks that the parts form a tree.
It refuses values that no run can work with: an area, a capacitance, an
axial or a leak conductance that is not above 0, and another density below
0. A `Morphology` made without `tree` is not checked for these.
A part without a parent in the cell (an orphan) is refused. Parts that hang
on each other (a loop) are refused too. Built from the values of a
`Morphology` that was made by hand, the result equals that one to the last
bit.

### A tree from lengths and diameters

`multi.cylinders(...)` turns a geometry into the values that `tree` takes.
Each part is a cylinder. The names and units are NEURON's: `L` and `diam` in
µm, `Ra` in Ω·cm, `cm` in µF/cm² and each `gbar` in S/cm².

```python
morph = multi.tree(
    roles=["soma", "axon", "dendrite", "dendrite"],
    labels=["soma", "AIS", "lateral dendrite", "lateral dendrite"],
    **multi.cylinders(
        parents=[1, 1, 3],  # of parts 2, 3 and 4
        L=[20.0, 20.0, 40.0, 40.0],  # [um]
        diam=[20.0, 1.0, 3.0, 3.0],  # [um]
        Ra=150.0,  # [Ohm cm], one number for all parts
        cm=1.0,  # [uF/cm^2]
        gbar_na=[0.02, 0.4, 0.0, 0.0],  # [S/cm^2], as the other densities
        gbar_klt=0.0155,
        gbar_h=0.0002,
        gbar_lk=0.0002,
    ),
)
```

What `cylinders` computes:

| Value | From | Unit |
|---|---|---|
| Area `sa` | π · `diam` · `L`, the side of the cylinder without its ends | µm² |
| Axial conductance `g_ax` | 1 / (r of the part + r of its parent), r = `Ra` · (`L`/2) / (π · `diam`²/4) with the lengths in cm | S |
| Capacitance `cap` | `cm` · 0.01 | ms·nS/µm² |
| Densities `g_na` to `g_lk` | `gbar` · 10 | nS/µm² |

- **The soma is a cylinder too.** A sphere has the same area as a cylinder
  with `L` equal to `diam`, so give a round soma of 20 µm as `L=20, diam=20`.
- **The axial conductance goes from centre to centre.** Half of the part and
  half of its parent are in series, each with its own `Ra`. This is what
  NEURON computes when the end of a section is connected to the end of its
  parent, each with one segment.
- **A side branch is named in `side`.** By default every part leaves the
  far end of its parent. That is right for a cable that goes on, and for a
  dendrite that forks at its end. It is not right for a branch that leaves
  a dendrite which itself goes on, such as an axon on the middle of a
  dendrite: half of the parent part is then in series with the branch, and
  the real shape has no such resistance. Give the numbers of these parts
  as `side=[...]` (1-indexed, as in `parents`). Each then leaves the
  middle of its parent, with only its own half in series, which is what
  NEURON computes for a section connected to the middle of a segment.
  With `side`, a cable cut into shorter parts nears the true cable with
  the square of their length; without it, only with their length. Leave
  `side` out to keep the numbers of a cell that you built before.
- **One part is one compartment.** There is no `nseg`, and a long part is not
  split. Give a long cylinder as several parts in a row. As a rule of thumb,
  keep each part shorter than a tenth of its length constant at 100 Hz,
  which is 10⁵ · √(`diam` / (4π · 100 · `Ra` · `cm`)) µm (NEURON's `d_lambda`
  rule). For the dendrite above that is 399 µm, so its parts are 40 µm.
- **A channel density that is left out is 0.** The channels are the five
  that a `Morphology` has: Na, KHT, KLT, h and leak. The leak must be given
  and above 0: it holds the rest of the cell.
- **A wrong unit is the main danger.** `cylinders` refuses what `tree`
  refuses, in the same words: a value that is not finite, a size or a leak
  of 0 or below, and another density below 0. A value far from any
  neuron's gets a `UserWarning` that asks for its unit: for example `L`
  below 0.02 µm (100 µm given in cm), or a density above 10 S/cm² (120
  mS/cm² taken as S/cm²). The values are still made.
- **The warning misses many mistakes.** Its ranges hold real neurons, from
  the neck of a spine to a squid axon, so they are wide. It says nothing
  for values in msoaxon's own units (nS/µm² is 10 times too large as
  S/cm², and ms·nS/µm² 100 times too small as µF/cm²), for a length in
  mm, and for a small density in mS/cm² (a leak of 0.2 mS/cm² given as
  0.2). Check the areas and conductances that `cylinders` returns.

The tests compare a passive cable with cable theory. NEURON itself was not
run for them.

### How a cell built by hand is used

A cell built by hand is used by its own roles, wherever its dendrites
are numbered:

- `dendrite_klt_scale` and `dendrite_kht_scale` of `multi.membrane` change
  the cell's dendrites and nothing else.
- `ih_axon_curve` is the curve of the cell's axon. It needs an axon in one
  run of numbers: compartments 2 to k, with every dendrite after them. A
  cell with a dendrite numbered before the end of its axon is refused with
  this setting.
- `lateral` and `medial` hold compartments of the cell after the soma. A
  `Morphology` refuses any other number.

Three functions read a run without its cell, and refuse what they can see
is not theirs:

- `spiking.spiking` with `"multi"`, `plotting.graphing` and
  `plotting.graph_window` read the first 45 columns as the default chain's
  voltages. They take 45 columns, or a whole run of 45 compartments and
  more. A whole run has 7 columns for each compartment, 8 with the M
  current or the slow h gate, and 9 with both. They refuse every other
  width: it may be a whole run of a shorter cell. A width that both kinds
  of cell have cannot be told apart and is taken: 315 columns are 45
  compartments, or 35 with the M current and the slow h gate.
- `initiation.site_fractions` refuses spikes of a run with another number
  of compartments than the `morph` it is given. Two cells with the same
  number of compartments cannot be told apart: pass the `morph` that the
  run used.

The `initiation` functions read the order of an axon from the cell's
connections, from the soma outwards, and not from the numbers. A chain
numbered from its far end gives the same sites and fractions as the same
chain numbered from the soma. The compartments labelled `"AIS"` and
`"node"` are read along one path from the soma. If they are on more than
one branch, `spike_sites` reads the path to its `reference` and leaves the
other branches out. With no `reference`, and in `initiation_fractions`,
such a cell is refused: give the compartments of a side branch labels of
their own, such as `"branch node"`, and the main path is read alone (see
"Longer axons and a side branch").

The numbers above are examples, not a published cell. `multi.tree`,
`multi.compartments` and `multi.ROLES` are new in 2.1.0. They are among the
names that stay until the next major version. `multi.cylinders` is new
too, and is not yet among them.
