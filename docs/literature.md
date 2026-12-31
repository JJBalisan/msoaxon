# Comparison with the literature: lineage and benchmarks

With Myoga's EPSG waveform and inputs 3% above threshold, both models come
close to the measured coincidence window. In Franken's protocol they
overestimate the effect of a preceding EPSG. Each comparison depends on what
you measure and how you drive the cell, so read the conditions in the table.

| Paper | What agrees | What differs or limits the comparison |
|---|---|---|
| [Lehnert et al. 2014](#other-benchmarks) | A pair of EPSGs at 1.25 to 3 times threshold starts the spike in the axon initial segment. Under sustained input some spikes start farther along the axon. | At 1.03–1.05 times threshold the first node leads by 3–15 µs, too little to tell the two apart. Under sustained input, 0–36% of spikes start at the first two nodes, against 5–60% in the paper. That range is for the default geometry and for conditions with at least 50 spikes. At 500 Hz and the default drive only ten spikes fired, and 50% of them started there. |
| [Goldwyn et al. 2019](#lineage) | The two-compartment model uses their coupling framework. | Matching their passive targets leaves other differences. The coupling sweep compares trends because the paper gives no window or threshold in nS over that plane. |
| [Myoga et al. 2014](#coincidence-window) | With their EPSG decay and inputs 3% above threshold, the windows are 219 and 217 µs. The measured full width at half maximum is 221 µs. | The model widths are deterministic and the measured one is from spike probability. At 0.5% above threshold, the same two models with Myoga's EPSG give windows of 91 and 90 µs. The margin used in the paper is ambiguous. With [inhibition](#inhibition-at-myoga-et-al-2014s-60-ns), the centre of the model's window is compared with the paper's fitted best delay, which is a different quantity. It is close at −80 mV but moves too far at their −90 mV reversal. |
| [Franken et al. 2015](#pre-pulse-franken-et-al-2015-in-their-protocol) | A small preceding EPSG raises the threshold. | When it comes 1.00 or 0.75 ms before the main EPSG, both models give about twice the measured rise. At 0.50 ms the paper's rise is not significant and has no value to compare. |
| [Scott et al. 2005](spike-and-resonance.md#somatic-spike) | The somatic spike grows with current. | Compare at the same drive. Near threshold the recorded spikes are smaller than the mature-cell mean. |
| [Mikiel-Hunter et al. 2016](spike-and-resonance.md#resonance) | Resonance depends on low-threshold potassium current. | Both models give higher frequencies. The train comparison uses conductance here and current in the paper. |
| [Jing et al. 2025](events.md#jing-et-al-2025s-deprivation-scenario) | The control fires phasically. | This cell disagrees with the paper. The paper's deprived cell becomes tonic, but this cell stays phasic with either reading of the KHT change. The control here also needs almost four times the current. Only the paper's deprivation changes were applied, not its whole model. |

## Comparison with the literature

More than one script makes the numbers on this page.
`uv run scripts/coincidence_window.py` is the first; `figures/coincidence/`
gets its plot and a JSON of every curve. The other scripts are named further
down.

### Lineage

The 45-compartment model follows Lehnert et al. 2014
([doi](https://doi.org/10.1523/JNEUROSCI.4038-13.2014)). The two-compartment
model is the coupling-constant framework of Goldwyn, Remme & Rinzel 2019
([doi](https://doi.org/10.1371/journal.pcbi.1006476)).

`TwoCpt.m` changes Goldwyn's passive targets and adds KHT:

| | Goldwyn 2019 | `TwoCpt.m` |
|---|---|---|
| Input resistance | 8.5 MΩ | 10 MΩ |
| Soma time constant | 0.34 ms | 0.71 ms |
| Resting potential | −58 mV | −68 mV (from Lehnert) |

The old values survive as comments beside the new ones (`%8.5`, `%-58`).
`GOLDWYN_2019` in `msoaxon/two.py` restores them:
`two_cpt(..., v0=-58, r1=8.5, tau_est=0.34, gKHT=0)`. Goldwyn's model has no
KHT; `TwoCpt.m`'s comes from Lehnert et al. 2014. The preset is those targets and
no KHT, not Goldwyn's whole model: everything else stays `TwoCpt.m`'s, so its
results, labelled "`TwoCpt.m` at Goldwyn's passive targets" or `GOLDWYN_2019`
on this page, are that model at those targets, not Goldwyn's model. What
differs, from the Materials and methods of the PLOS text (the Na kinetics have
not been compared):

| | Goldwyn 2019 | `GOLDWYN_2019` |
|---|---|---|
| Somatic Na | none: the axon compartment is the site of I_Na | kept, from the soma's resting fraction |
| Axonal Na | yes | `gNa2` 119 nS, `TwoCpt.m`'s value for node 3, kept at −58 mV (below) |
| h current | not in the model as described | kept, 37% of the soma's resting conductance |
| KLT | frozen as a leak in the first simulations, dynamic in others | dynamic |
| KHT | none | 0 |
| E_K | −106 mV | −90 mV |
| E_Na | 55 mV | 69 mV |

Removing KHT alone barely matters (26.352 nS and 2069.4 pA at `gKHT=0` against
26.372 nS and 2071.8 pA at the 183 nS default, −58 mV, 8.5 MΩ, 0.34 ms); the
other differences have not been measured, and E_K and the h conductance both
set the resting state. No number here moved for this: the rows were relabelled.

`GOLDWYN_2019` keeps `gNa2` at 119 nS at −58 mV, so that it reproduces
`TwoCpt.m` as published (6 Dec 2026). It is not calibrated there:
`coincidence.calibrated_gna2` to the rebalanced 45-compartment threshold at
−58 mV (66.59 nS) gives about 62.8 nS for `TwoCpt.m` at −58 mV (62.76 nS,
"Quirks kept on purpose"), and 66.5 nS with `GOLDWYN_2019`'s own passive
targets (`Two.params`: 8.5 MΩ, 0.34 ms, no KHT), where 119 nS gives a pair
threshold of 26.35 nS.

The coupling `node` looks up (forward and backward constants, the area ratio,
the KLT and h fractions and the axonal Na conductance) is a default, not a
limit: keyword-only arguments of `two_cpt` and `two.get_params` replace any of
it, each `None` keeping the lookup's value, so every call without them gives the
same bits as before.

| Argument | Meaning | Range |
|---|---|---|
| `gC` | coupling conductance [nS]; replaces what `r1` and the constants give, so `r1` stays at its default | > 0 |
| `couple12`, `couple21` | forward (soma → axon) and backward coupling constants | (0, 1) |
| `area_ratio` | axon to soma area ratio (sets the axon's time constant and capacitance) | > 0 |
| `klt1`, `klt2`, `h1`, `h2`, `na1` | fraction of the compartment's resting conductance that is KLT, h and (soma) Na; a compartment's fractions sum to at most 1, less the soma's KHT share (0.46% at the default `gKHT`) | [0, 1] |
| `gNa2` | axonal Na conductance [nS] | ≥ 0 |
| `gKHT` | somatic KHT conductance [nS], for model types with KHT; default from its resting fraction; the leak gives up its resting conductance | ≥ 0 |
| `gKHT2` | axonal KHT conductance [nS], for model types with KHT; default 0 (none, as `TwoCpt.m`); its resting current is subtracted, the leak keeps its value | ≥ 0 |
| `gh` | fixed maximal h conductance [nS] of both compartments together, in place of the one `h1` and `h2` give (passing both is an error), split between them as that is; default `None`. Its resting current is subtracted and the leak keeps its value, so rest stays at v0 and the resting conductance does not stay at the calibrated total | ≥ 0 |
| `soma_na_vhalf`, `axon_na_vhalf` | Na inactivation midpoint [mV] (default −62.5); see "Somatic spike" | finite |
| `klt_to_leak` | replace the soma's and the axon's KLT by a leak that keeps rest: `"chord"` adds the KLT conductance at rest, `"slope"` the slope of the model's own steady-state KLT current (z frozen at rest); `None` keeps KLT. Scaled by `klt1`, `klt2`. See "Resonance" and "Inhibition" | `None`, `"chord"`, `"slope"` |

They are validated before any run. The coupling plane of Goldwyn et al. 2019 is
a sweep of `couple12` and `couple21`; searches take them in the cell's
`params` (`coincident_threshold(Two(params={"couple12": 0.5}), 0.1)`). Jing et al.
2025 ([doi](https://doi.org/10.1007/s10827-025-00902-9)) connect their soma and
AIS by an axial conductance g_ax of 56.4 nS, which multiplies the voltage
difference as `gC` does here. On node 3's constants that is
`two_cpt(..., 3, "active-full", ..., gC=56.4)`.

`uv run scripts/coupling_plane.py` runs that sweep;
`figures/coupling_plane/` gets the figure and a JSON, and `--quick` is a smoke
test with a coarse grid. This sweep holds g_Na at node 3's value, and its results
are not published here: the published row, further down, sets g_Na anew at every
point. The sweep's protocol:

- the plane is Goldwyn et al.'s: forward coupling not weaker than backward
  (their Fig 3 leaves the upper left half empty) and the ratio of the two at
  most ten (their Methods, so that the axon's time constant stays an order of
  magnitude below the soma's), on a regular grid of both axes;
- everything else is node 3's: the area ratio, the channel fractions and the
  axonal Na conductance. Goldwyn et al. instead re-reference g_Na for every
  configuration (the smallest at which two coincident inputs spike), so a
  weakly or strongly coupled cell here may not fire at all. Each point says
  which of five things happened: a spike and both numbers found; the 10 mV
  criterion cleared only by a graded depolarisation (the spike height,
  `coincidence.axon_spike_height`, is under three times the criterion, so there is
  a threshold but no window); nothing up to the amplitude ceiling reached the
  criterion (silent); the cell fired with no input; or the input still spiked
  at the largest delay searched, so there is no window;
- at each point the pair threshold at delay 0 is found, then the 3% window
  (`coincidence.coincidence_window`, as in "Coincidence window") reusing that threshold;
- the 45-compartment model is located as the point whose window and threshold
  lie closest to its own, as a fraction of each (a relative distance, since
  the two have different units). The lookup's own point (node 3) and Goldwyn
  et al.'s three example configurations are always run, whether or not the
  grid reaches them, and the 44 axon nodes' own constants are drawn on the
  figure; Goldwyn et al. do not report a window or a threshold in nS over this
  plane (their Fig 5 is a firing-rate difference at re-referenced g_Na, their
  Fig 10F a refractory period), so the row compares trends, not numbers.

**Published row (6 Dec 2026): g_Na re-referenced.** Re-reference the axonal Na at each point the way Goldwyn et al. do,
with their literal reference input and `TwoCpt.m`'s cell.
`uv run scripts/coupling_plane_ref.py` (also run by `publish_tables.py`, as
`coupling_plane_ref`) does it:

- the reference input is Goldwyn et al.'s unitary EPSG, 125.25 (e^{−t/0.18} −
  e^{−t/0.1}) nS, whose peak is 26.70 nS; only the peak is taken, the
  kinetics are ours (`synaptic.EPSG_TAU`, the same 0.1 and 0.18 ms);
- the cell is the one above: `TwoCpt.m` at −68 mV, node 3's area ratio and
  channel fractions; only `couple12`, `couple21` and `gNa2` change;
- g_Na^ref is the `gNa2` at which a coincident pair of those EPSGs (delay 0)
  just reaches the 10 mV criterion (`coincidence.calibrated_gna2(
  Two(params=...), 26.70)`, searched from 1 to 1e4 nS to 1e-4), so every point's
  pair threshold is the reference input; the row reports g_Na^ref and the 3%
  window at it, with the 30 mV spike-height check above;
- the 45-compartment model is placed by its window alone: 201.1 µs, searched
  to 1e-6 (the tables elsewhere print 201.2 µs, searched to 1e-4; the last
  digit of a window depends on the search tolerance).

Grid step 0.1, tolerances 1e-4, 2.1 s wall on 4 vCPUs
(provenance at "Provenance of the coupling sweep"). Each cell is g_Na^ref [nS] /
the 3% window [µs]:

| couple12 \ couple21 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|---|---|---|---|
| 0.1 | none | | | | | | | | |
| 0.2 | 5828 / 150 | none | | | | | | | |
| 0.3 | 2982 / 158 | 6070 / 158 | 9325 / 159 | | | | | | |
| 0.4 | 1736 / 164 | 3559 / 164 | 5521 / 165 | 7638 / 166 | | | | | |
| 0.5 | 1077 / 171 | 2224 / 171 | 3485 / 172 | 4879 / 173 | 6427 / 174 | | | | |
| 0.6 | 689 / 178 | 1432 / 178 | 2269 / 178 | 3218 / 180 | 4302 / 181 | 5554 / 182 | | | |
| 0.7 | 445 / 186 | 930 / 186 | 1490 / 186 | 2142 / 187 | 2912 / 188 | 3834 / 190 | 4957 / 192 | | |
| 0.8 | 284 / 196 | 596 / 196 | 965 / 196 | 1409 / 197 | 1950 / 198 | 2626 / 199 | 3494 / 201 | 4648 / 203 | |
| 0.9 | 174 / 210 | 367 / 210 | 600 / 210 | 888 / 210 | 1253 / 211 | 1730 / 212 | 2378 / 213 | 3313 / 215 | 4780 / 217 |

Node 3's own point (0.976, 0.293): g_Na^ref 380.8 nS (the lookup has 119
nS), window 224.9 µs. Every spike is 65 mV tall or more.

- **The window is set by the forward coupling.** Down a column (`couple12`
  0.2 to 0.9) it goes from 150 µs to 210 µs; along a row it changes by at
  most 7.9 µs (row 0.9, 209.6 to 217.5 µs unrounded).
- **g_Na^ref is set by both, and spans 174 nS to 9.3 µS.** It rises with the
  backward coupling and falls with the forward one; of Goldwyn et al.'s three
  configurations, forward (0.8, 0.2) needs the least, 596 nS, then strong
  (0.8, 0.7) 3494 nS and weak (0.3, 0.2) 6070 nS, Goldwyn et al.'s order
  ("few sodium channels needed" for forward coupling).
- **None**: at (0.1, 0.1) and (0.2, 0.2) no `gNa2` up to 1e4 nS brings the
  pair threshold down to 26.70 nS (at 1e4 nS it is 82.4 and 37.6 nS). The
  search stops at 1e4 nS. In the row above no point
  fails. `mode="exact"` failed at 8 of the 46 points with the bracket's
  upper end at 1e4 nS ((0.2, 0.1), (0.3, 0.3), (0.4, 0.1), (0.4, 0.4),
  (0.5, 0.5), (0.6, 0.1), (0.6, 0.3) and (0.6, 0.6)) and at 12 with it at
  2e4 nS: each time a run raised inside scipy's event location
  (`solve_ivp`'s root finding on its stop event: "f(a) and f(b) must have
  different signs"; scipy 1.18.1, Linux x86-64, 7 Dec 2026). In later runs
  no point failed in 1.x's exact mode with the upper end at 1e4 nS. Node 3's
  point itself calibrates with 2e4 nS (380.8 nS). Above 1e4 nS the
  threshold at (0.1, 0.1) does fall (9.15 nS at 2e4 nS), so "none" means
  none in the bracket.
- **The 45-compartment model sits at `couple12` ≈ 0.83.** The closest grid
  point is (0.8, 0.7), 200.6 µs, 0.2% narrower than 201.1 µs. The window
  alone does not fix `couple21`: on a 0.025 grid (not published) the
  201.1 µs contour runs from `couple12` 0.84 at `couple21` 0.1 to 0.79 at
  0.775, with g_Na^ref from 238 to 4528 nS along it.

### Coincidence window

Measured the way Myoga et al. 2014 did in adult gerbil MSO at 35 °C
([doi](https://doi.org/10.1038/ncomms4790)):

- two identical EPSGs, their relative timing stepped in 20 µs;
- inputs slightly above the coincident threshold, so spike probability peaks
  near 100%;
- result: the full width of the spike-probability curve at half maximum. They
  measured **221 µs**.

| Model | Model EPSG (decay 0.18 ms) | Myoga EPSG (decay 0.3 ms) |
|---|---|---|
| 45-compartment | 201 µs | 219 µs |
| 2-compartment, `TwoCpt.m` | 199 µs | 217 µs |
| 2-compartment, `TwoCpt.m` at Goldwyn's passive targets | 167 µs | 182 µs |

These widths use inputs 3% above threshold. At 0.5% they shrink to 69–91 µs. The
margin matters a lot, and the paper's "200 pS (~3%)" is ambiguous: 200 pS is
closer to 0.5% of their 43 nS EPSGs.

How the widths are computed:

- `coincidence.coincidence_window()` does what the experiment does: it fixes the input at
  (1 + margin) × the coincident threshold (resolved to 1e-4) and searches over
  delay, to 0.1 µs, for where that input stops spiking. It runs no trials and
  measures no probability: the deterministic edge is the 50% point only if
  trial-to-trial noise moves the threshold symmetrically, and the width is the
  width at half maximum only if the probability peaks near 100% (with the
  default trial noise below it peaks at 80%). So it estimates Myoga's
  quantity. About 20 simulations per window, within 0.5 µs of the same search at
  1e-7.
- Both searches predict rather than halve. At the 10 mV criterion the peak of
  axon − soma rises smoothly through 10 mV (7.8, 9.7, 10.0, 10.4, 17.7 mV at
  −1%, −0.1%, 0, +0.1%, +1% of threshold), so each run that doesn't spike says
  how close it came. That takes about 10 simulations per threshold on average
  (126 for the twelve benchmark thresholds, at most 13) instead of 15.
- Earlier versions read the crossing off a threshold curve on a 20 µs grid.
  Linear interpolation across a curve that bends upward read 0.1–4 µs low, most
  at the 0.5% margin.
- Noisy trials check this (`scripts/coincidence_window.py`'s noisy checks:
  `TwoCpt.m`, model EPSG, 3% margin, 200 trials per delay): 1%
  amplitude jitter plus 5 µs onset jitter per EPSG keep the peak probability
  at 99.5% and give 200 µs against `coincidence_window()`'s 199 µs. With
  `spike_probability`'s default noise (3% amplitude CV, 15 µs onset jitter)
  the peak probability is 80% and the half-maximum width comes out 221 µs,
  11% wider: the jitter spreads the edges of the window more than it moves
  them.

Findings:

- With matched methods, the original calibration reproduces the measured window
  closely.
- `TwoCpt.m` at Goldwyn's passive targets (`GOLDWYN_2019`), a faster membrane,
  narrows it by about 17%.
- An earlier estimate here (half-way point of the threshold curve, ~340 µs)
  measured a different quantity.
- Inhibition is modelled as an event (see "Inhibition: the IPSG and `dt_inh`"
  in [Events, inhibition and deprivation](events.md)); the published `dt_inh` table is there. The targets:
  Myoga et al. 2014 found an AP-probability half-width (the width of the
  spike-probability curve over the delay) of 208 µs, against 221 µs without
  inhibition, with inhibition 0.2 ms before the pair, and the optimum moved by −73 µs with inhibition lagging by
  0.1 ms and by +41 µs with it leading by 0.6 ms (their Fig. 1e: negative
  `dt_inh` is inhibition leading, as here). Roberts et al. 2013
  ([doi](https://doi.org/10.1016/j.neuron.2013.04.022), dynamic clamp),
  Franken et al. 2015 ([doi](https://doi.org/10.1038/nn.3948), in vivo
  strychnine) and Casarez et al. 2026
  ([doi](https://doi.org/10.7554/eLife.111364), reviewed preprint) instead
  find that inhibition narrows the ITD function without shifting it. Myoga's
  shifts are measurements in slices under conductance clamp; their model has
  the low-threshold K current, and making it passive barely reduced the shift
  there. Both models here have KLT, so they can test which outcome follows.

#### Spike criterion

A run counts as a spike once axon − soma exceeds 10 mV, as in the MATLAB
EPSG-pair sweeps (`coincidence.FACTOR`, `somatic.FACTOR`). That fixed value
means different things in different models:

- **45-compartment and `TwoCpt.m`:** 10 mV is about 26% of their spike (38 mV of
  axon − soma). It sits on the foot of the takeoff, which comes 1–3% above that
  threshold.
- **`TwoCpt.m` at Goldwyn's passive targets (`GOLDWYN_2019`):** 10 mV is about
  50% of its spike (20 mV). Its response is graded rather than all-or-none: the
  peak grows smoothly from 5.8 to 19.6 mV between 0.9× and 1.5× threshold. So
  for that preset the criterion *defines* the threshold rather than locating
  it. A 5 or 15 mV criterion moves its coincident threshold by −13% or +8%. Its
  windows are robust, though: they move by at most 4%.
- A fixed 30 mV criterion is out of reach for `GOLDWYN_2019` altogether: the
  search finds no threshold. 20 mV is only just reached, since its spike tops
  out a little above 20 mV (the table below); there the criterion sits at the
  top of the spike, not on its rise.

The margin is the node's potential minus the soma's at the same instant
(`_dispatch._run`, `_solve`'s spike event), not each compartment's rise
above its own rest; the relative criteria below inherit it through
`axon_spike_height()`. The two readings agree while the compartments share a rest.
At a rebalanced rest other than −68 mV (`membrane(rebalance_rest=True)` with
another `v0`) the axon keeps `axon_rest`, so the margin includes the resting
offset between the two compartments. On the −58 mV cell (measured
rests) node 3 rests 0.170 mV below the soma, 1.7% of the 10 mV, and
node 45 rests 9.87 mV below it, so a spike recorded at node 45 has to rise
about 20 mV above that node's own rest to count. Removing node 3's offset from
the criterion (9.83 mV instead of 10) would lower the −58 mV rheobase by about
0.25% (5602 → 5588 pA at V½ −62.5) and 0.28% (6835 → 6816 pA at −77),
`rel_tol` 1e-4; the windows were not re-measured. The 45-compartment
−58 mV rows of the Na availability table ("Somatic spike" in
[Somatic spike and resonance](spike-and-resonance.md)) were measured
this way, with the offset in the margin, and every published number keeps it.
The default −68 mV cell, which starts flat and drifts about 0.9 mV, carries an
offset of the same kind; the soma-only rebalance did not change it.

A cell that does not start at rest can spike before its input
starts. Searches (thresholds, rheobase, curves, windows, resonance, the halving
search, and `axon_spike_height()`) look at that stretch, once for each first
onset they meet, and raise `msoaxon.FiresWithoutInputError` if it holds a spike.
Previously they would return a threshold for the cell as the spike left it.
In the 45-compartment model they look at every compartment there, not only at
the cell's `node`: with the other membrane settings at their defaults, a cell
started above about −62 mV without `rebalance_rest` fires in its far axon,
5 mV high at the default node. A spike before the input is one
compartment, the soma and the `node` included, that rises by at least 30 mV
above its own starting voltage and has an upstroke of at least 100 mV/ms, the
largest between two steps of the solver. The two need not come at the
same time, and the search's criterion does not matter. The maintainer
tried this rule on 821 cells, 228 of them with a spike before the input (told by
a run without sodium): it refused no cell without a spike and missed no spike.
These figures are the maintainer's own [measurement](https://github.com/JJBalisan/msoaxon/issues/476), not from a
paper. A `Two` is checked by
the same rule in both its compartments. A slow drift is no spike
and is searched, with a `NotAtRestWarning`: the far axon of
`Multi(v0=-62.64)` drifts up by 7 mV, and that of `Multi(v0=-62.63)` spikes.
A cell that rests with its far axon above its soma (one rebalanced at −80 mV,
11.8 mV) is searched too, also with that axon as its `node`, and so is one
whose soma only falls (`klt_to_leak="chord"` from −60 mV). The stretch that is
read ends at the first event with a conductance, as the events are given: events
of zero conductance do not shorten it, and a list with no conductance at all
is read to the end of the run. The `node` is watched from the end of the
stretch on: a drift that meets the criterion there before it is no answer to
the input, also after an event of zero conductance. (Not so in the trials of
`spike_probability`, and not in a list with no conductance at all: they are
watched from the first event listed.) Each run of a search at an amplitude that is
not zero is checked up to its own first event with a conductance; the run at
zero, which every search makes, has no such event of its own
and is checked up to that of the guess, and from there on it is watched at
the cell's `node` like any run. That run has every event of the guess's
list besides its own, at no conductance: an event shapes how a run is solved
by its onset, where the run is cut, and by its decay (the slowest sets where
a run may end as settled), so the run at zero is the same run whether the
source keeps or drops there the protocol's own events of no conductance.
That is all it promises: an event of no conductance at a time of its own,
where the protocol has none, is one more cut, and the solver's steps after
it are others, as in any run. Where a voltage comes within a few 10⁻⁴ mV
of the criterion that can decide (a cell with `ais_length=45.73` at
−62.5 mV, onsets at 0.04 and 0.24 ms: a marker at 0.31 ms moves the node's
peak with no input from 10.00047 to 9.99999 mV, and the search from refused
to 23.057696 nS; with `max_step=0.001` both are refused). So for events at
fixed times the stretch is
the same for every amplitude, and a source, a list and a `PairSource` of the
same events are treated alike; a source that moves its onsets with the
amplitude is checked up to the first input of each amplitude tried. A cell
that crosses the criterion at its `node` with no input, later than the input
starts, is refused whatever the guess is. The
stretch is read whenever there is one, and it may end before the spike: the
far axon of the default cell started at −60 mV has risen 33.4 mV by 0.32 ms
(refused) and 25.0 mV by 0.31 ms (that input is searched); a cell started
higher spikes sooner (from −55 mV an input at 0.15 ms is refused, from −50 mV
one at 0.1 ms).
Single runs and trials (`step_response`, `step_fires`, `spiking_trials`,
`spike_probability`) with a criterion in mV do not raise: `spiked` counts spikes
from the onset on, and `step_response`'s `peak` covers the whole run. A peak
above the criterion with `spiked` False is a peak above the criterion without a
later crossing: an early spike gives one, and so does a node that rests above
the criterion and never spikes:
`Multi(v0=-80, node=45, membrane={"rebalance_rest": True})` with 0 pA has a peak
of 11.82 mV. With a `Relative` criterion they first measure the spike height, a
search, and that may raise.

The criterion is an option. `coincidence.coincident_threshold`,
`coincident_threshold_curve`, `coincidence_window` and `spike_probability`, and
`somatic.step_fires`, `rheobase_current` and `ap_amplitude` take `criterion=`:

- a float is absolute, in mV; the default is 10.0, so nothing changes unless you
  ask;
- `coincidence.Relative(0.5)` is 50% of that configuration's own spike height.

`coincidence.axon_spike_height()` measures the height as the largest axon − soma of a
coincident EPSG pair at 2× the 10 mV threshold, run with no spike stop. That
costs one threshold search plus one run. The height is flat (within 5%) from
1.5× to 3× threshold, so the 10 mV seed doesn't bias it. It is cached per
configuration: model, node, `v0`, EPSG kinetics, stimulus sites and every model
keyword. Membranes and morphologies are keyed by their settings, so the
dendritic and dendrotoxin variants, whose spikes differ, each get their own
height. `somatic` measures the height with an EPSG pair on the same membrane.

The reference spike of a `Relative` criterion follows the call: it is the
spike of the call's own EPSG pair, coincident, at twice its 10 mV threshold.

| The call | Its reference pair |
|---|---|
| the pair (no `events=`) | the pair with the call's `epsg_tau`, at `input_node` and `input_node2` |
| `events=PairSource(...)` | the source's pair: its `tau`, `node` and `node2` |
| `dt_inh=` or `inh=`, or a `PairSource` with `inh=` | that pair with the IPSG at its own peak and timing: the spike the cell fires under the inhibition |
| `prepulse_coincident_thresholds`, or a `PairSource` with `pre=` | the pair with the pre-pulse, for the threshold after that pre-pulse; the threshold with no pre-pulse keeps the plain pair's |
| `spiking_trials`' event lists, or a tuple of events | the pair read from all the excitatory events (reversal at or above 0 mV) together: the time constants that carry the most peak conductance, at the one or two compartments that receive the most (each chosen by itself). A tie goes to the shorter time constants and the lower compartment. Inhibitory events are left out |
| `bilateral_spike_probability`, `fibre_window`, `itd_tuning` | one EPSG a side with the drive's `tau`, at its `nodes` |
| `events=` a function of your own | it cannot be read: the pair with the call's `epsg_tau`, at `input_node` and `input_node2` |

Where a call with `events=` also names the pair, with an `epsg_tau` other than
the default or an `input_node` other than 1 or an `input_node2`, that setting
of the reference is the call's. Each setting is taken by itself: a
call that names only `epsg_tau` still has the source's sites (with
`PairSource(tau=(0.2, 0.6), node=3)` and the same `epsg_tau` the threshold is
5.706 nS; with the plain pair at compartment 1 as the reference it would be
5.784). Only `coincident_threshold` and its curve take
sites with `events=`: `coincidence_window` and `spike_probability` refuse an
`input_node` other than 1 and an `input_node2` there, as before. Only a
`PairSource` brings its IPSG and pre-pulses into the reference. Events of no
conductance leave the reference unchanged. An `Event` of 0 nS uses no random
draw for its onset, so the noise of the other events is the same with and
without it (`Two()`, an axonal `PairSource` at 6.3 nS, `criterion=Relative(0.5)`,
20 trials, seed 1, default noise: 0.45 with and without a coincident IPSG of
0 nS). It keeps its onset. The solver restarts once more there if the onset is
after 0 ms, no other event starts then and the run reaches that onset. With the
default time constants and sites and no inhibition or pre-pulse the reference
is the plain pair's, and every result is what it was.

In `two_cpt` both plain pairs and events use the axon's voltage at the
axon. Previously the plain pair used the soma voltage there, giving
56.66 mV for the plain pair and 37.28 mV for events. For reproducibility,
the reference of a call with events is still measured through
events wherever a site is the axon, at both sites if there are two (43.17 mV)
and in either order; with both at the soma it is the plain pair's. An
`input_node2` is refused for a `two_cpt`. `spiking_trials` has one criterion
for all its lists, so a list can spike in one batch and not in another: to
compare batches, give the criterion in mV. The reference is cached, and
measured with the values given as doubles. In the 45-compartment model the spike
is 38.43 mV for the plain pair, 38.00 mV with `tau=(0.2, 0.6)`, 38.48 mV under
a 40 nS IPSG 0.2 ms before the pair, 35.51 mV after a 37 nS pre-pulse 0.75 ms
before it, and 19.61 mV for a pair at compartment 3, so only the last changes a
criterion much. For another reference, give the criterion in mV:
`coincidence.spike_criterion()` turns a `Relative` one into mV for the pair you
name.
The MATLAB ports (`threshold.halving_threshold`, `spiking`,
`combine_all.py --factor`) keep their absolute 10 and 30 mV: those values are
part of what they reproduce.

At 50% of each model's height (model EPSG; `Relative(0.5)` against the 10 mV
default):

| Model | Spike height | 50% | Coincident threshold | 3% window | Rheobase (100 ms step) |
|---|---|---|---|---|---|
| 45-compartment | 38.4 mV | 19.2 mV | 48.01 → 48.81 nS (+1.7%) | 201.2 → 199.7 µs (−0.7%) | 3784 → 3850 pA (+1.7%) |
| 2-compartment, `TwoCpt.m` | 38.0 mV | 19.0 mV | 47.76 → 48.26 nS (+1.1%) | 199.1 → 197.9 µs (−0.6%) | 3851 → 3881 pA (+0.8%) |
| 2-compartment, `TwoCpt.m` at Goldwyn's passive targets | 20.2 mV | 10.1 mV | 26.35 → 26.39 nS (+0.1%) | 167.2 → 167.2 µs (−0.0%) | 2069 → 2072 pA (+0.1%) |

- With the Myoga EPSG the shifts are the same size: the 3% windows go 219 →
  217.5, 216.7 → 215.5 and 182.2 → 182.2 µs.
- The 0.5% windows narrow by 0.7–0.8% for the 45-compartment and `TwoCpt.m`
  models.
- The windows carry about 0.2 µs of solver jitter at production tolerance
  (1e-8), so the last digit is not a model effect. `GOLDWYN_2019`'s 3% window is
  167.14 µs at 1e-8, 167.19 at 1e-9 and 167.22 at 1e-10 (`TwoCpt.m`'s: 199.07,
  199.04, 199.05). Those three of `GOLDWYN_2019` are searched with
  `coincidence_window(..., rel_tol=1e-6, delay_tol=1e-6)`: the default 1e-4 of
  both, which the other windows here have, moves them by up to 0.2 µs. Its own
  KHT is negligible before the `TwoCpt.m` KHT correction and 0 after: 0.0114 nS
  or 0 gives 167.27 µs either way at rtol 1e-9.
- At 50% `GOLDWYN_2019`'s criterion is today's, so its results don't move. The
  other two models' criterion moves onto the steep upstroke, which raises their
  coincident thresholds 1.1–1.7% and rheobases 0.8–1.7%, and narrows their 3%
  windows by at most 0.75%: about 2 µs on 200, inside the 0.5% vs 3% margin
  ambiguity above. `GOLDWYN_2019` still narrows the
  window by 16–17% (−16.9% at 10 mV, −16.3% at 50%).
- At 25% or 75% of the height, the 3% windows change by at most 1.8% (4% for
  `GOLDWYN_2019`). The coincident thresholds move more: up to 3%, and
  `GOLDWYN_2019`'s by −13% at 25%, where the criterion is below its takeoff.
- `GOLDWYN_2019`'s rheobase is the same 100 ms step run with the preset
  (`v0=-58, r1=8.5, tau_est=0.34, gKHT=0`). The
  `somatic` functions take the same cell as `coincidence`'s, so the 2069 pA is
  `somatic.rheobase_current(Two(v0=-58, params={"r1": 8.5, "tau_est": 0.34, "gKHT": 0}))`.
- The searches take more simulations at 50%: the interpolation still converges
  on the upstroke, a little less efficiently. Counted run by run in 1.x's
  exact mode (`scripts/benchmark_search.py --check` counts today's searches),
  the table's coincident threshold, 3% window and rheobase searches take 10 +
  14 + 10 = 34 → 12 + 11 + 12 = 35 simulations (45-compartment), 9 + 11 + 10 =
  30 → 14 + 12 + 13 = 39 (`TwoCpt.m`) and 12 + 11 + 8 = 31 → 12 + 12 + 8 = 32
  (`GOLDWYN_2019`) at 10 mV → 50%: 95 → 106 over the three models, 12% more.
  The spike height costs 9, 8 and 12 runs more, once per configuration.
  Since 2.0 a search whose guess does not fire takes one run more, the one
  with no input. `tests/test_criterion.py` pins today's
  two-compartment counts.

### Pre-pulse: Franken et al. 2015 in their protocol

**Published table (23 Dec 2026). The models disagree with the
paper: they give about twice its rise.** The reason is not known.

Franken et al. 2015 ([doi](https://doi.org/10.1038/nn.3948), their
Fig. 7d–f) recorded gerbil MSO neurons in slices at 37 °C, with two
electrodes at the soma and a dynamic clamp. A small EPSG that makes an EPSP
of about 3 mV starts 1.00, 0.75 or 0.50 ms before one main EPSG. Both have a
rise of 0.1 ms, a decay of 0.18 ms and a reversal of 0 mV, which is this
package's default EPSG. They give how much more conductance the main EPSG
then needs to fire the cell in half the trials: 7.2 ± 1.0 nS at 1.00 ms and
6.6 ± 1.3 nS at 0.75 ms (mean ± s.e.m., 5 cells).

`uv run scripts/franken_prepulse.py --sensitivity` does the same in both
models (1 min 45 s on two workers):

- The pre-pulse is sized so that its EPSP at the soma is 3 mV: the peak of
  the soma's voltage with the pre-pulse, less the same run without it.
- The main EPSG is one EPSG at the soma. A spike is axon − soma above
  10 mV, the default criterion.
- "Rise" is the main EPSG's deterministic threshold with the pre-pulse, less
  the one without.
- "Rise at 50%" is the same for the amplitude that fires half of 200 noisy
  trials (seed 0). Two kinds of noise: the main amplitude varies by 3% from
  trial to trial; and the same with each onset moved by 15 µs as well. The
  noise is an assumption. The paper's is the recorded cell's own.

| Pre-pulse before the main EPSG | 45-cpt: rise [nS] | 45-cpt: rise at 50% [nS] | 2-cpt: rise [nS] | 2-cpt: rise at 50% [nS] | Franken 2015 [nS] |
|---|---|---|---|---|---|
| 1.0 ms | +15.8 | +15.7 / +15.7 | +16.1 | +16.1 / +16.1 | +7.2 ± 1.0 |
| 0.75 ms | +15.3 | +15.3 / +15.4 | +15.5 | +15.5 / +15.6 | +6.6 ± 1.3 |
| 0.5 ms | +6.5 | +6.5 / +6.5 | +6.6 | +6.6 / +6.7 | not given (not significant) |

| Model, Franken's protocol | pre-pulse for a 3 mV EPSP [nS] | threshold, no pre-pulse [nS] | the same at 50% [nS] | soma at the main onset [mV], 1.0 / 0.75 / 0.5 ms | KLT conductance there [%] | Na availability there [%] |
|---|---|---|---|---|---|---|
| 45-compartment | 16.13 | 96.02 | 95.88 | −0.12 / +1.27 / +2.72 | +26 / +30 / +22 | −3.7 / −4.0 / −3.0 |
| 2-compartment | 16.05 | 95.51 | 95.37 | −0.04 / +1.34 / +2.75 | +27 / +30 / +22 | −3.8 / −4.1 / −3.0 |

What the tables say:

- **The size disagrees.** After a pre-pulse
  the 45-compartment model gives +15.8 nS at 1.0 ms and +15.3 nS at 0.75 ms,
  the two-compartment model +16.1 and +15.5 nS: 2.2 and 2.3 times Franken's
  7.2 and 6.6 nS for the 45-compartment model. The difference is 8 to 9 nS,
  many times their standard error.
- **The sign and the time course agree.** The rise is positive, and it falls
  at 0.5 ms, where the paper's is not significant.
- **The 50% criterion does not close the gap.** The rise at 50% spike
  probability is within 0.1 nS of the deterministic one, with either noise.
- **The mechanism that the paper proposes is at work in the models.**
  Franken attribute the effect, at least in part, to Kv1 (KLT) channels that
  the pre-pulse opens. The models support this, but they do not show that
  the cause is the same in the cells. At the main EPSG's onset
  the soma's KLT conductance is 22 to 30% above its resting value. Franken
  found about 30 to 37% for the Kv1 conductance that they simulated in five
  cells. With KLT replaced by a leak
  the pre-pulse lowers the threshold instead, by 3.7 nS at 1.0 ms and 6.0 nS
  at 0.75 ms.

The numbers behind the tables: A 3 mV EPSP needs a pre-pulse of 16.13 nS in
the 45-compartment model and 16.05 nS in the two-compartment one; without a
pre-pulse the main EPSG fires the cell at 96.02 and 95.51 nS.

What was tried, one thing at a time except in the last row, whose preset
changes four things at once (deterministic; the pre-pulse is sized
again in each row, to 3 mV unless the row says otherwise). Nothing was tuned
to the paper.

| Changed, Franken's protocol | pre-pulse [nS] | threshold, no pre-pulse [nS] | rise at 1.0 ms [nS] | rise at 0.75 ms [nS] |
|---|---|---|---|---|
| 45-cpt, as above | 16.13 | 96.02 | +15.8 | +15.3 |
| 45-cpt, EPSP 2 mV | 10.61 | 96.02 | +10.4 | +9.8 |
| 45-cpt, EPSP 4 mV | 21.78 | 96.02 | +21.2 | +21.3 |
| 45-cpt, spike criterion 50% of the spike's height | 16.13 | 97.61 | +16.1 | +15.7 |
| 45-cpt, EPSG decay 0.3 ms | 14.13 | 85.31 | +16.3 | +14.4 |
| 45-cpt, rest balanced | 16.28 | 96.13 | +15.9 | +15.6 |
| 45-cpt, soma and AIS KLT × 0.5, rest balanced | 13.86 | 71.12 | +9.4 | +5.8 |
| 45-cpt, soma and AIS KLT × 2, rest balanced | 20.54 | 142.88 | +16.6 | +26.5 |
| 45-cpt, KLT replaced by equal leak | 13.98 | 55.94 | −3.7 | −6.0 |
| 2-cpt, as above | 16.05 | 95.51 | +16.1 | +15.5 |
| 2-cpt, KLT replaced by equal leak | 13.82 | 57.87 | −4.0 | −6.2 |
| 2-cpt at Goldwyn 2019's passive targets | 14.47 | 52.70 | +8.9 | +13.9 |

- The spike criterion, the EPSG's decay and a balanced rest change little.
- The rise is close to the pre-pulse's own conductance, whatever its size
  (2, 3 or 4 mV): each nS of pre-pulse costs the main EPSG about 1 nS.
- Less KLT gives a smaller rise, and no KLT turns its sign.
- The last row is the two-compartment model with the `GOLDWYN_2019` preset.
  It changes four things at once: the soma's input resistance (8.5 instead
  of 10 MΩ), the time constant (0.34 instead of 0.71 ms), the rest (−58
  instead of −68 mV) and the KHT conductance (none). Its rise is nearer
  the paper's at 1.0 ms, but not at 0.75 ms. The row names no single cause.

What is not known:

- **The paper's pre-pulse conductance.** It gives the EPSP ("~3 mV"), not
  the conductance. These models need about 16 nS for 3 mV. A smaller
  pre-pulse gives a rise near the paper's, but only by leaving its 3 mV.
  A pre-pulse of 7 nS makes an EPSP of 1.3 mV in the 45-compartment model
  and raises the threshold by 6.8 nS at 1.0 ms and 6.3 nS at 0.75 ms. So the
  models match the paper's rise or its EPSP, not both. Whether Franken's
  cells reached 3 mV with less conductance was not tested and cannot be:
  the paper does not say.
- **The paper's threshold without a pre-pulse.** So only nS can be compared,
  not the rise as a share of the threshold.
- **Why the model's EPSP is over sooner.** The model's soma is back at rest
  1.0 ms after the pre-pulse starts. Franken's cells (those with the
  simulated Kv1) were still about 0.7 to 3 mV above rest at the main EPSG's
  onset (their Fig. 7i).
- The number of trials and the noise of the experiment.
- Franken's other test, with 2 ms current steps before the EPSG (6.61 ±
  0.69 nS per mV), is not run here: the package has no step with an EPSG.

The deterministic numbers (those without noisy trials) are converged: a
search tolerance 10 times tighter moves none of them by more than 0.008 nS,
and a largest step of 0.01 ms by more than 0.005 nS. The 50% values depend
on the draws as well: another seed (`--seed 1`) moves them by up to 0.18 nS.

### Inhibition at Myoga et al. 2014's 60 nS

**Published tables (23 Dec 2026). The two tables belong
together: read neither alone.** The first has Myoga's 60 nS IPSG with this
package's reversal (−80 mV), and it is close to the paper. The second has
their reversal (−90 mV), and there the models overshoot: by about 29% and
24% model centre against experimental best delay, and by about 18% and 50% as changes from
the run without inhibition. Both readings are given below, apart.

Myoga et al. 2014 ([doi](https://doi.org/10.1038/ncomms4790), their
Fig. 4c,e,g,i) timed one IPSG of 60 nS (decay 1.5 ms) against the
contralateral EPSG of a pair, in cells held at −65 mV, and gave the delay
of the other EPSG at which the action potential probability peaks ("best
delay", the peak of a fitted curve). Without inhibition that peak was at
7 ± 3 µs, not at 0. They also give the conductance of each EPSG at 50%
action potential probability.

The convention is the same here. Myoga timed the IPSG against the
contralateral EPSG; negative `dt_inh` is inhibition leading, and a negative
delay means that the other EPSG leads. Here the IPSG is timed against the
first EPSG, and the delay is the second EPSG's.

The first table is the script and method of the 40 nS table in
[Events](events.md), with `--g-inh 60`:
`uv run scripts/inhibition_window.py --g-inh 60` (35 s on two workers). The
two models with KLT. Width and shift of the window's centre from the run
without inhibition, in µs; the lowest threshold is each EPSG's.

| 60 nS IPSG: dt_inh [ms] | 45-cpt KLT: lowest threshold [nS] | 45-cpt KLT: width / shift [µs] | 2-cpt KLT: lowest threshold [nS] | 2-cpt KLT: width / shift [µs] | Myoga 2014: threshold [nS] | Myoga 2014: best delay [µs] |
|---|---|---|---|---|---|---|
| none | 42.66 | 219 / 0 | 42.68 | 217 / 0 | 43 ± 2 | 7 ± 3 |
| −0.6 | 53.74 | 224 / +32 | 53.49 | 222 / +31 | 48 ± 1 | 41 ± 2 |
| −0.4 | 56.53 | 221 / +19 | 56.29 | 219 / +19 | | |
| −0.2 | 57.32 | 220 / −7 | 57.07 | 217 / −7 | 61 ± 2 | 6 ± 3 |
| −0.1 | 56.28 | 221 / −28 | 56.02 | 218 / −27 | | |
| 0 | 53.96 | 225 / −53 | 53.68 | 221 / −51 | | |
| +0.1 | 50.49 | 216 / −70 | 50.18 | 213 / −69 | 50 ± 1 | −73 ± 2 |
| +0.2 | 46.96 | 205 / −64 | 46.62 | 202 / −63 | | |
| +0.4 | 43.13 | 207 / −19 | 42.95 | 205 / −15 | | |
| +0.6 | 42.66 | 218 / 0 | 42.68 | 217 / 0 | | |

The second table has Myoga's reversal as well
(`uv run scripts/inhibition_window.py --g-inh 60 --inh-reversal -90`), at
their three timings:

| 60 nS IPSG reversing at −90 mV: dt_inh [ms] | 45-cpt KLT: lowest threshold [nS] | 45-cpt KLT: width / shift [µs] | 2-cpt KLT: lowest threshold [nS] | 2-cpt KLT: width / shift [µs] |
|---|---|---|---|---|
| none | 42.66 | 219 / 0 | 42.68 | 217 / 0 |
| −0.6 | 57.54 | 238 / +51 | 57.21 | 237 / +50 |
| −0.2 | 63.41 | 224 / −9 | 63.05 | 221 / −9 |
| +0.1 | 52.83 | 211 / −94 | 52.40 | 207 / −92 |

Myoga give best delays, and their best delay without inhibition was 7 µs,
not 0. The model's number is another quantity: the centre (midpoint) of
its 3% window, which stands in here for Myoga's fitted peak. It is not the
delay of the model's lowest threshold, and the two need not be equal. The
model's centre without inhibition is 0, so its centre is also its shift;
that does not make it the best delay. So there are two ways to compare, and
they are kept apart here.

- **Model centre against experimental best delay.** In the first table
  the 45-compartment model's centre moves by −70 µs with inhibition lagging
  by 0.1 ms and by +32 µs with it leading by 0.6 ms, against Myoga's −73
  ± 2 and 41 ± 2 µs: 4% and 22% short.
  With Myoga's own reversal the same model gives −94 and +51 µs: about 29%
  and 24% beyond their best delays.
- **Change against change.** Less their 7 µs without inhibition, Myoga's
  best delays are changes of −80, −1 and +34 µs at +0.1, −0.2 and
  −0.6 ms. The subtraction is this page's, from their means. Against these the first
  table's shifts of −70 and +32 µs are about
  13% and 6% short, and the second table's −94 and +51 µs are about 18%
  and 50% beyond.
  At −0.2 ms it moves by −7 µs; their best delay there was 6 ± 3 µs, a
  change of −1 µs: small in both.
- **Why both tables.** The IPSG's driving force was 25 mV in the experiment
  (−65 to −90 mV). It is 12 mV in the first table (−68 to −80 mV) and
  22 mV in the second. So the second table is the closer to the experiment,
  and the agreement of the first is in part a matter of the reversal. The
  first table alone would look like a match that the model does not have.
- **The thresholds agree where inhibition lags or is absent, not where it
  leads by 0.6 ms.** In the first table
  each EPSG then needs 50.49 nS with inhibition lagging by 0.1 ms and 53.74
  nS with it leading by 0.6 ms, against Myoga's 50 ± 1 and 48 ± 1 nS; without
  inhibition 42.66 against 43 ± 2 nS. The model's IPSG still acts 0.6 ms
  after its onset more than theirs did.
- **The narrowing is not reproduced.** At −0.2 ms the width is 217 to
  224 µs against 217 to 219 µs without inhibition, in both tables, where
  Myoga report 208 against 221 µs.
- Not as in the paper: the cell is at its rest of −68 mV, not held at
  −65 mV; the EPSGs reverse at 0 mV, theirs at +5 mV; the IPSG is a double
  exponential, theirs a recorded waveform;
  the centre is the midpoint of a deterministic window, theirs the peak of
  a Gaussian fitted to the probability.
- The shifts are converged to about 0.3 µs and the widths to about 0.6 µs:
  that is how far searches 10 times finer move them.

### Other benchmarks

Values are for the Python port.

| | Model | Literature |
|---|---|---|
| EPSP half-width at soma, an EPSG pair at half the coincident threshold | 521 µs (2-compartment: 528 µs) | 0.52–0.6 ms (source not traced; Scott et al. 2005 report 0.55 ms at 3 weeks, Mathews et al. 2010 0.62 ms at P28–34) |
| Spike initiation site | AIS (compartment 3) for an EPSG pair at 1.25–3× threshold; under sustained input 0–36% of spikes start at node 1 or 2 where 50 or more spikes fired, 8% at 350 Hz and the default `gE` (`initiation.py`); default geometry, others under "Sweeps of the axon geometry" | AIS; 5–60% of spikes start at node 1 or 2 under sustained input (Lehnert 2014) |
| Input resistance, active, at rest | 2.4 MΩ at the end of a 40 ms step ("steady"; held for 3 s the h current lowers it to 2.1 MΩ), ~4.7 MΩ peak with the leak rebalanced at −68 mV (`rebalance_rest=True`, as in the dendrites table); 2.5 / 4.8 MΩ for the default membrane, whose soma is at −68.13 mV when the step starts, where the conductances differ a little (`measure.passive_response`) | 5 MΩ (Lehnert's model); ~7 MΩ measured |
| Somatic spike, from inflection (100 ms step) | 7.4 / 13.3 / 18.0 mV at 1.5× / 2× / 3× rheobase | 17 ± 2 mV mature, 5–15 mV near threshold, graded |
| Subthreshold resonance: peak of the soma impedance, small rectified sine (`resonance.py`) | 363 Hz, Q 2.79 (2-compartment: 355 Hz, Q 2.76) | 242 Hz, Q 1.88 (Mikiel-Hunter et al. 2016, [doi](https://doi.org/10.1371/journal.pcbi.1005166); their model at 35 °C, Q over the input resistance) |
| Spike resonance: sine frequency with the lowest firing threshold | 428 Hz (2-compartment: 429 Hz) | 285 Hz (same model) |
| EPSG-train threshold minimum: rate with the lowest threshold | 427 Hz (2-compartment: 419 Hz) | 317 Hz (same model, EPSC train) |

The initiation site is read from a finished run by `msoaxon.initiation`. It
cannot use a fraction of each compartment's own peak: the input enters at the
soma, so the EPSP half-rises before the AIS has fired (60 nS pair: soma 5.15 ms,
AIS 5.33 ms). Instead each spike gets the time of the steepest rise (peak dV/dt)
of every AIS and node compartment, taken just before the steepest rise of the
last node, and the site is the earliest. The slopes are those of a cubic spline
through the solver's samples, including samples outside the window. This makes
the site less sensitive to where the steps fall. A compartment that rises
no faster than the soma did is following the EPSP and does not count. The AIS
leads node 1 by about 20 µs when it initiates.

Fraction of spikes starting at node 1 or 2 (spikes pooled over 3 noise seeds of
200 ms; `uv run scripts/initiation_site.py`):

| `gE` | 200 Hz | 350 Hz | 500 Hz | 800 Hz |
|---|---|---|---|---|
| 0.65e7 | 10% (103) | 36% (80) | no spikes | no spikes |
| 1.3e7 (default) | 1% (111) | 8% (165) | 50% (10) | no spikes |
| 2.6e7 | 1% (114) | 3% (191) | 11% (111) | no spikes |
| 5.2e7 | 0% (116) | 1% (197) | 4% (223) | no spikes |
| 1.04e8 | 0% (117) | 0% (201) | 1% (267) | 1 spike |

Spike counts are in brackets. Distal initiation grows as the drive weakens: only
the weakly driven cells (350 Hz at 0.65e7, 500 Hz at 1.3e7) are well inside
Lehnert's 5–60%, and three more reach 8 to 11%; 800 Hz hardly fires at all. "Sweeps
of the axon geometry" has the shares for other axons, and by Lehnert et al.'s own
detector. Of 39 spikes that started beyond the AIS in the 350 Hz / 0.65e7 (3
seeds), 500 Hz / 1.3e7 (3 seeds) and 200 Hz / 0.65e7 (1 seed) runs, 26 had no AIS
upstroke at all (by the rule above: the AIS was only dragged along), and 6 of the
other 13 led the AIS by under 10 µs. Node 1 and node 2 are not told apart that
finely. The pair protocol is AIS from 1.25× threshold up; at 1.03–1.05× node 1
leads the AIS by 3–15 µs, a tie at the criterion's resolution.

The 36% (350 Hz, 0.65e7) depends on how far ahead of the last node's upstroke
the others are searched: 38% for 0.4 ms, 36% for 0.6 ms (used), 15% for 0.8 ms
and 5% for 1.0 ms. The AIS leads the last node by 0.39–0.4 ms for a pair at
1.25× to 3× threshold, and past that an EPSP's own peak in the AIS starts to pass
for its upstroke. The share does not move with the other settings tried (the 60 mV rise that marks a spike, 40–80 mV;
how high a dV/dt peak must be to count, 30–90% of the highest).

An earlier version of this table listed a ~40 mV somatic spike as the clearest
mismatch. That figure was measured from rest during an EPSG pair at 2×
threshold, so it counted the synaptic depolarisation as spike. Measured like the
experiments ([Somatic spike and resonance](spike-and-resonance.md#somatic-spike)), the spike matches mature cells.

### Missing relative to current models

One thing is still missing (issue label `literature-2026-10`): in vivo
IPSG kinetics, which are not in the literature.

Two items that stood here are built and published: glycinergic inhibition as
a protocol ([Inhibition: the IPSG and
`dt_inh`](events.md#inhibition-the-ipsg-and-dt_inh)), and the protocols on
the event-list input ([Events from the searches and the
protocols](events.md#events-from-the-searches-and-the-protocols)).

Dendrites, listed here until October 2026, are in ([Axon geometry and
dendrites](geometry.md)), and so are
the M-type K current, off by default ("Model descriptions"), the axon
geometry as parameters and its sweeps (`with_axon`, "Axon geometry"),
the gate knobs for the frequency map and temperature as a parameter
(`membrane`'s `ih_*`, `na_act_*`, `temperature`, `q10`, `q10_conductance`),
the initiation-site readout (`msoaxon.initiation`, table above) and the
free two-compartment coupling (see "Lineage").
