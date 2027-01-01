# What counts as a spike

A run counts as a spike once the axon's voltage is more than 10 mV above the
soma's at the same moment. Every search on these pages uses that rule unless
it says otherwise.

- **What 10 mV means.** In the 45-compartment model and in `TwoCpt.m` it is
  about 26% of the spike. With Goldwyn's passive targets it is about 50%.
- **You can choose another criterion.** Give `criterion=` a number in mV, or
  `Relative(0.5)` for half of the cell's own spike height.
- **The results move little.** At 50% of the spike height the coincident
  thresholds of the 45-compartment model and `TwoCpt.m` rise by 1.1–1.7%,
  and their 3% windows narrow by at most 0.75%.
- **A cell that spikes before its input starts is refused.**
  The search raises `msoaxon.FiresWithoutInputError`.

The comparisons that use this criterion are in
[Comparison with the literature](literature.md).

## Spike criterion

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

### Which voltages are compared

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

### A cell that fires before its input

A cell that does not start at rest can spike before its input
starts. Searches (thresholds, rheobase, curves, windows, resonance, the halving
search, and `axon_spike_height()`) look at that stretch, once for each first
onset they meet, and raise `msoaxon.FiresWithoutInputError` if it holds a spike.
In the 45-compartment model they look at every compartment there, not only at
the cell's `node`: with the other membrane settings at their defaults, a cell
started above about −62 mV without `rebalance_rest` fires in its far axon,
5 mV high at the default node. A spike before the input is one
compartment, the soma and the `node` included, that rises by at least 30 mV
above its own starting voltage, has an upstroke of at least 100 mV/ms, the
largest between two steps of the solver, and reaches −30 mV or more. The three
need not come at the same time, and the search's criterion does not matter.
The third condition leaves out a cell that starts far below its rest: it
returns fast and far (from −140 mV a passive cell rises 69 mV at 112 mV/ms)
but not above −35 mV, where the h current reverses. In 1103 starts from −150
to −40 mV, the 97 that only return stay at −46.9 mV or below, and the 210 that
spike reach 4.8 mV or more. The maintainer
tried the first two conditions on 821 cells, 228 of them with a spike before the input (told by
a run without sodium): it refused no cell without a spike and missed no spike.
These figures are the maintainer's own
[measurement](https://github.com/JJBalisan/msoaxon/issues/476), not from a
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
the input, also after an event of zero conductance. The trials
(`spiking_trials`, `spike_probability`, `bilateral_spike_probability`,
`fibre_window`, `itd_tuning`) go by the same rule: a trial is run without its
events of zero conductance, so they change no trial's result. (Not so in a list
with no conductance at all: it is watched from the first event listed.) Each run of a search at an amplitude that is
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

### Choosing another criterion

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

### The reference spike of a relative criterion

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
`input_node` other than 1 and an `input_node2` there. Only a
`PairSource` brings its IPSG and pre-pulses into the reference. Events of no
conductance leave the reference unchanged. An `Event` of 0 nS uses no random
draw for its onset, so the noise of the other events is the same with and
without it (`Two()`, an axonal `PairSource` at 6.3 nS, `criterion=Relative(0.5)`,
20 trials, seed 1, default noise: 0.45 with and without a coincident IPSG of
0 nS). It keeps its onset. The solver restarts once more there if the onset is
after 0 ms, no other event starts then and the run reaches that onset. With the
default time constants and sites and no inhibition or pre-pulse the reference
is the plain pair's.

In `two_cpt` both plain pairs and events use the axon's voltage at the
axon. The reference of a call with events is measured through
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

### Results at 50% of the spike height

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
- At 50% `GOLDWYN_2019`'s criterion is the default 10 mV, so its results don't move. The
  other two models' criterion moves onto the steep upstroke, which raises their
  coincident thresholds 1.1–1.7% and rheobases 0.8–1.7%, and narrows their 3%
  windows by at most 0.75%: about 2 µs on 200, inside the 0.5% vs 3% margin
  ambiguity of the
  [coincidence window](literature.md#coincidence-window). `GOLDWYN_2019` still narrows the
  window by 16–17% (−16.9% at 10 mV, −16.3% at 50%).
- At 25% or 75% of the height, the 3% windows change by at most 1.8% (4% for
  `GOLDWYN_2019`). The coincident thresholds move more: up to 3%, and
  `GOLDWYN_2019`'s by −13% at 25%, where the criterion is below its takeoff.
- `GOLDWYN_2019`'s rheobase is the same 100 ms step run with the preset
  (`v0=-58, r1=8.5, tau_est=0.34, gKHT=0`). The
  `somatic` functions take the same cell as `coincidence`'s, so the 2069 pA is
  `somatic.rheobase_current(Two(v0=-58, params={"r1": 8.5, "tau_est": 0.34, "gKHT": 0}))`.
- The searches take more simulations at 50%: the interpolation still converges
  on the upstroke, a little less efficiently. Counted run by run with scipy's
  solver, which the package does not have any more
  (`scripts/benchmark_search.py --check` counts the searches as they run),
  the table's coincident threshold, 3% window and rheobase searches take 10 +
  14 + 10 = 34 → 12 + 11 + 12 = 35 simulations (45-compartment), 9 + 11 + 10 =
  30 → 14 + 12 + 13 = 39 (`TwoCpt.m`) and 12 + 11 + 8 = 31 → 12 + 12 + 8 = 32
  (`GOLDWYN_2019`) at 10 mV → 50%: 95 → 106 over the three models, 12% more.
  The spike height costs 9, 8 and 12 runs more, once per configuration.
  A search whose guess does not fire takes one run more than these counts,
  the one with no input. `tests/test_criterion.py` pins the
  two-compartment counts.
