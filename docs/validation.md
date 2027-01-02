# Validation and differences from MATLAB

The default two-compartment model stays at a stable resting voltage. Some
other nodes and resting voltages are [unstable](rust.md#the-bdf-integrator-in-rust).
The far axon of the default 45-compartment model drifts by about 0.9 mV, as in
MATLAB. For differences in thresholds, check the [search and solver
settings](#deliberate-differences) and the [original model choices](#quirks-kept-on-purpose).

## Validation

A run-for-run comparison with the unchanged 2020 MATLAB files exists.
`scripts/compare_matlab/` and the hand-started `compare-matlab`
workflow run those files, taken from tag v1.14.0, and msoaxon on one GitHub
machine, in turns. The cases are in `scripts/compare_matlab/cases.json`: traces
of `EPSGpair`, `EPSG`, `step` and `ramp` runs, the rest, thresholds over the
delay of an EPSG pair, the rheobase and one `Synaptic` input. The workflow
writes a page with both sides' values and their differences, the accuracy of
each side against a much tighter tolerance, the speeds, the start-up and the
size of both. The page is the job summary of the workflow's run, and the raw
results are its artifact. It gives no cause and no verdict: the causes of
differences are examined by hand from the raw files.
[msoaxon against the MATLAB code](compare-matlab.md) holds the page of one
named run for 2.0.0, with the cause of each difference.

The tests run no MATLAB. What they and the earlier work checked:

- **Constants:** `Area.mat`, `Fractions.mat` and `Coupling.mat` match the Python
  values to 1e-12 (`tests/`).
- **Rest:** with no input the 2-CPT model stays at `v0` to 1e-6 mV, at a stable
  rest (for an unstable one see "The two-compartment model" under
  [The BDF integrator in Rust](rust.md#the-bdf-integrator-in-rust)). The 45-CPT
  model's far axon (compartment 45) settles about 0.9 mV away from it, the soma under 0.3 mV. The same happens in MATLAB, since
  `msoAxon.m` starts from rounded gating values and doesn't subtract resting
  currents.
- **EPSGpair thresholds vs [`EPSGpair_Thresholds*.jpg`](https://github.com/JJBalisan/msoaxon/tree/v1.14.0):** every plotted value is
  a multiple of q = 150/128, i.e. raw output of the halving search. Re-running
  that grid (`--jpg-grid`, delays 0–0.6 ms, nodes 3 and 5, both models) matches
  20 of 28 values exactly. The other 8 are one possible output away (2q ≈ 2.3
  units, 2.5–5%). The curve shapes, the steep rise between 0.2 and 0.5 ms, and
  the plateau positions all agree. The misses aren't random: node-5
  two-compartment sits one step low at four consecutive delays, and the node-3
  multi-compartment plateau is 94.9 vs 97.3. `tests/test_coverage.py` pins all
  28 Python values, with the jpg values alongside.
  - Tightening the 2-CPT tolerances 10× (1e-9, `max_step` 0.02) doesn't move any
    Python value, so the Python side is converged. The gap is either ode15s
    error in the original runs or a code change after the jpgs were made (they
    came from an older 11-point `BinarySearch.m`). Telling those apart needs
    MATLAB.
- **Not compared with MATLAB by the tests:** `step`, `ramp`, `ramp2`, `sine`,
  `EPSG`, and the synaptic inputs. The tests compare their traces with the
  independent Python reference model (`tests/reference`), not with output of
  the original MATLAB code. The MATLAB comparison above runs `step`, `ramp`,
  `EPSG` and `Synaptic` cases; `ramp2` and `sine` are not among its cases.

## Deliberate differences

Where the port departs from the MATLAB, and why. Now that the Python is the
reference these are history; they are not reverted.

- **Solver:** `ode15s` → diffsol's BDF with the same tolerances, except that
  the 2-CPT model's 1e-6 became 1e-8 (2-CPT
  1e-8, `max_step` 0.1; 45-CPT 1e-8, `max_step` 0.1·tEnd,
  ode15s's default). Integration restarts at stimulus on/off times so the solver
  can't step over a narrow EPSG. The 45-CPT model gets a sparse Jacobian
  pattern.
- **Threshold search stops each run at its first spike** (`stop_on_spike`),
  since it only needs yes or no. The stop is found on the continuous solution,
  not the saved solver steps, so in principle it could count a crossing that
  falls between two steps. Across every production sweep (184 thresholds) the
  results are identical to running each simulation to `tEnd`. The search used to
  also count spikes in the saved steps, as `BinarySearch.m` does; that never
  decided a result, since a sampled crossing is one the stop already caught, so
  it was dropped. Sweep points also run in parallel (`workers`, default all
  CPUs).
- **Synaptic noise:** numpy's RNG can't reproduce MATLAB's `rng(seed); randn`,
  so `Synaptic`/`SynapticPair` runs are statistically equivalent, not identical.
- **`interp1q` out of range** returns 0, not NaN. `TwoCptODE.m` already guarded
  this for `SynapticPair`. `msoAxon.m` didn't, which is likely the "Problem
  including Synaptic pair" comment in `Combine_all.m`.
- **`BinarySearch.m`:** the two-compartment loop tested `location1` in its
  `while` condition. It now tests its own `location2`.
- **`Combine_all.m`:** the 2-CPT spike count read column 1 (soma minus soma,
  always 0); it now reads the axon column. The second `TwoCpt` run used
  identical arguments; it now uses node 5 so the "Node 5" panels mean what they
  say. The default `ramp` stop was equal to start, a zero-length ramp; it's now
  5.5.
- **`Graphing.m`:** the `Input` panel reuses the model's own stimulus function
  instead of a hand-copied version that indexed 2-CPT voltages with
  multi-compartment time steps. The `z1`/`a` line fits (broken:
  `graph.graph.tEnd`, length mismatch) were not ported.
- **A negative `ramp2`** falls to its target `I` and holds there. Both
  `msoAxon.m` and `TwoCptODE.m` take `min(ramp, I)`, which for a negative `I`
  is the whole of `I` before the ramp starts and, after it, a ramp that never
  stops falling: from 5 to 6 ms to −100 pA, −500 pA at 10 ms and −1000 pA at
  15 ms. The port takes `max(ramp, I)` for a negative `I`, so the current is 0
  before the ramp, −50 pA half way and −100 pA from then on. A positive ramp
  is computed as before, to the bit, and each model keeps its own onset (see
  the quirks below).
- **EPSGpair threshold x-axis** shows the delay between the two EPSGs, like the
  jpgs do, rather than the second EPSG's absolute time (`5 + (i-1)/25`) that
  `Making_Threshold_graphs.m` plots.
- **Thresholds and coincidence windows** come from the predictive search in
  `msoaxon/_bisect.py`, not a MATLAB-style bisection. Full reruns against plain
  bisection move windows by under 0.4 µs and thresholds by under 1e-4
  (relative); one rounded value changed (`GOLDWYN_2019`, Myoga EPSG: 183 → 182
  µs).
  These values are the reference. Single runs never depended on the search.
  Rheobase also uses it: the multi and two step responses rise
  smoothly through 10 mV like the EPSG pairs, so it takes 10–11 runs instead of
  15 and moves by under 5e-5 (relative); with KLT blocked the response is all or
  none and the search makes bisection's runs, to the same value.
- **Settled stop, off:** previously, searches ended a non-spiking run once the
  input was over, every voltage fell and was below −50 mV, and axon − soma was
  small and did not grow. That is a heuristic, and near an unstable rest it is
  wrong: a cell can hesitate for milliseconds and then fire. In 2,128 cases
  built to have a spike after the input, it stopped 785 before the spike. One
  threshold came out 4% too high, another six times too high. A case that this
  repository can repeat: the pair threshold of a `Two` at node 45 (`gNa2` 140) is 8.86 nS with
  the stop and 2.77 nS without it. Other rules on
  the voltages and the gates still failed in 675 or more; rules that wait
  longer failed in 22 to 643, the best of them at almost the cost of no stop.
  These counts are a one-off study ([study and associated pull request](https://github.com/JJBalisan/msoaxon/issues/363)). The generator of the 2,128 cases and the code of the other
  rules were scratch scripts and are not in this repository, so the counts
  cannot be reproduced from it. What it keeps is the behaviour:
  `scripts/benchmark_search.py` (20 searches, with and without the stop; see
  below), `tests/test_late_spike.py` and the late spike case of
  `tests/test_random_searches.py`.
  Now every run that does not spike goes on to its end. For
  `Multi(membrane={"rebalance_rest": True})` (45 compartments) and `Two()` (two)
  that takes 0 to 2% more solver steps for a train or sine threshold, 3 to 4%
  (45 compartments) and 22 to 24% (two) for a pair threshold or a window, and
  14% and 4% for a rheobase, without the 5 ms before the input (25 ms at most
  for a pair, a window or a rheobase).
  The stop is still there (`STOP_WHEN_SETTLED` in `msoaxon/_dispatch.py`), for
  `scripts/benchmark_search.py` to compare.
- **[`fitExp.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/fitExp.m)** was not ported and won't be. It contains an unresolved merge
  conflict and fits 301 samples against a 49-point x-axis, and with MATLAB
  compatibility no longer a goal nothing here needs the fit. The `.m` file stays
  as part of the historical record.

- **`gKHT` in the 2-CPT model:** `TwoCpt.m` has `0.1 / SA(1) * 1000`, which is
  0.0114 nS against about 1e4 nS of KLT beside it, a probable slip that left the
  model's KHT with no effect. `two.py` calculates it as it does every other
  conductance, from its share of the 45-compartment soma's resting conductance
  (0.46%): at node 3 and 10 MΩ, 823 nS at −68 mV, close to that soma's 875 nS, and
  156 nS at −58 mV.
  The leak gives up that share and KHT's current at rest is subtracted, as Na's,
  KLT's and h's are, so the resting conductances still sum to the total and rest
  stays at `v0`. `gKHT=` replaces it, and `GOLDWYN_2019` sets 0, since Goldwyn's
  model has none. Results labelled `TwoCpt.m` in this document and in the scripts
  mean its calibration (10 MΩ, 0.71 ms, −68 mV) with this KHT and the solver
  tolerance below.

- **The 2-CPT solver tolerance:** `TwoCpt.m`'s ode15s has `RTOL = ATOL = 1e-6`;
  `two.py` uses the 45-compartment model's 1e-8. At 1e-6 Rust's runs and
  runs under scipy's BDF differ
  by about the golden tolerance, which of them crosses it depends on the
  platform, and the passive-step `tau` is 5% off (see "The two-compartment model"
  under [The BDF integrator in Rust](rust.md#the-bdf-integrator-in-rust)).

## Axonal conductance in the two-compartment model

`TwoCptODE.m` uses the soma voltage even for axonal conductance. The
simulator now uses the axon voltage there. The archived trace
`two/EPSGpair-input-node-3` in the golden traces and parity fixtures
therefore describes a different equation. We exclude just that comparison
and check the run against the independent Python equations instead.

## Quirks kept on purpose

These are in the MATLAB and are reproduced unchanged. They were kept so that the
port matched the MATLAB; they are now kept for continuity with the results on
this page. Any of them could be changed by a deliberate decision, which would
move the golden traces (`tests/golden_traces.json`) and the numbers here:

- `TwoCpt.m` enables sodium for `'Active-sodium'` (capital A), so
  `active-sodium` means *no* Na in the 2-CPT model but Na-only in the 45-CPT
  model.
- The 2-CPT model holds KLT inactivation `z` fixed at its resting value.
- In `msoAxon.m`, `step` always injects into the soma whatever `inputNode` is;
  `ramp` only applies for `t > 5` (hardcoded); `EPSG`/`EPSGpair` scale by the
  input compartment's area while the other stimuli use the soma's.
- `TwoCptODE.m` starts `ramp2` at t = 5 whatever `start` is; `msoAxon.m` starts
  it at `start`.
- `msoAxon.m` cuts an `EPSG` off at `stop` (`TwoCpt.m` ignores `stop`), so
  `stop <= start` gives no input in the 45-compartment model, and a stop soon
  after the onset only part of the EPSG.
- A `sine` of frequency 0 is 0 throughout, in both models.
- A `sine` is half-wave rectified in both models, as in the MATLAB files:
  `I` max(0, sin(2π`f`(t − `start`)/1000)), so the half where the sine is
  negative is zero and the mean over a whole cycle is `I`/π.

The runs that meet one of these stimulus quirks issue `msoaxon.StimulusWarning`
(a 45-compartment ramp that starts before 5 ms, a 2-CPT `ramp2` whose start is
not 5, an EPSG cut off by a stop that removes more than 1% of its conductance,
which with the default kinetics is any stop less than 0.97 ms after the onset,
a sine of `f = 0`, and in the 45-compartment model a `step`, `ramp`, `ramp2`,
`sine`, `Synaptic` or `SynapticPair` at an `input_node` other than 1, with the
factor: the area of that compartment over the soma's, 1/422 at compartment 3
of the default morphology; `input_scaling="none"` gives the
whole input there).
Its text depends on the arguments only, so a search or
a sweep shows it once. The results stay as above.
- `TwoCpt.m` has calibrated axonal Na (`gNa2`) only for nodes 3 (119) and 5
  (25.5). Every other node gets the placeholder 140, so 2-CPT runs at those
  nodes use an uncalibrated value. `two_cpt(..., gNa2=...)`
  replaces it, and a `Two` with axonal Na is refused at such a node without
  one. The calibration also looks to be for −68 mV, where 118 nS
  reproduces the 45-compartment threshold at node 3 (`TwoCpt.m` doesn't say how it
  got 119). At −58 mV the model recalibrates its other conductances but keeps 119
  nS, as `GOLDWYN_2019` does: its threshold is 28.5 nS against the rebalanced
  45-compartment model's 66.6 nS, which about 63 nS would match. That is threshold
  only, and the two −58 mV cells differ for other reasons too (see "Somatic
  spike"), so it stays at 119 nS.

  **Decision (30 Nov 2026).** Of the three options, the one
  chosen is a helper that calibrates `gNa2` to a target threshold for any `v0`
  and node, which also covers the nodes on the placeholder 140 nS. Keeping
  119 nS as the answer and adding a calibrated value for −58 mV only were not
  chosen. No default moves: `gNa2` stays 119 nS at node 3, 25.5 at node 5 and
  140 elsewhere, at every `v0`. `GOLDWYN_2019`, which also runs at −58 mV,
  keeps 119 nS too (6 Dec 2026): it reproduces `TwoCpt.m` as published.
  See the note beside `GOLDWYN_2019` under "Lineage".

  The helper is `coincidence.calibrated_gna2(Two(v0, node), target)`. It
  finds the `gNa2` at which the two-compartment pair threshold at delay 0
  (`coincidence.coincident_threshold(cell, 0.0)`) equals `target`. The
  threshold need not fall monotonically as `gNa2` grows (at weak coupling it
  first rises, then falls). Only a falling crossing, where more `gNa2`
  brings the threshold down to the target, is g_Na^ref, so the threshold at
  the bracket's low end must be above the target: if it is already at or
  below, the first crossing would be a rising one (the `gNa2` above which
  the pair stops spiking) and it raises `ValueError` instead. It then samples
  `bracket` (default 1 to 1000 nS) at `samples` (default 9) log-spaced
  points from the low end up, takes the first pair of neighbouring samples
  on either side of the target (a falling crossing, since the low end is
  above it), and finds that crossing by Brent's method on log threshold
  against log `gNa2`, each threshold to `rel_tol / 100`. So it returns the
  smallest `gNa2` at which the sampled threshold falls through the target,
  and the threshold there (`GNa2Calibration(gNa2, threshold)`). That
  threshold is checked: if it misses the target by more than `rel_tol`,
  relative, it raises `ValueError` ("no gNa2 in ..."), since Brent's method
  converges onto a jump across the target (from no spike up to the ceiling
  to firing with no input, say) as onto a root. `rel_tol` is the
  calibration's one tolerance, and a continuous crossing meets it unless
  the threshold falls more than about twice as steeply as `gNa2` rises, in
  log-log (the coupling sweep misses by 1.6e-5 at most, at 1e-4). `delay=` passes
  through. The cell's `v0`, `node` and `model_type` are fields of `Two`; its
  `params` may hold any other option of `two.get_params` (`r1`, `tau_est`,
  `gC`, ...) but `gNa2`. It sets nothing: pass the result as
  `Two(params={"gNa2": ...})` or `two_cpt(..., gNa2=)`. The target is usually
  the 45-compartment model's threshold in the same configuration:

  ```python
  from msoaxon import Multi, Two, coincidence

  cell = Multi(v0=-58.0, membrane={"rebalance_rest": True})
  target = coincidence.coincident_threshold(cell, 0.0)
  coincidence.calibrated_gna2(Two(v0=-58.0), target).gNa2  # 62.76
  ```

  The table is the Rust integrator's (targets and
  calibration both). The numpy equations under scipy's BDF, which the
  package held during the port, gave the same values to the digits shown
  except at node 4, 78.93 nS against scipy's 78.91: a gap of 2.5e-4
  relative, larger than the default `rel_tol` of 1e-4, which bounds the
  search within one integrator, not the agreement between them.

  | Node | `v0` | Target (45-compartment) | Calibrated `gNa2` | Lookup's `gNa2` |
  |---|---|---|---|---|
  | 3 | −68 mV | 48.008 nS (default membrane) | 117.64 nS | 119 |
  | 3 | −58 mV | 66.592 nS (`rebalance_rest=True`) | 62.76 nS | 119 |
  | 4 | −68 mV | 48.008 nS (node 3's) | 78.93 nS | 140 (placeholder) |
  | 5 | −68 mV | 48.008 nS (node 3's) | 20.93 nS | 25.5 |

  At the default `rel_tol` (1e-4) the threshold at the value returned is
  within 0.002% of the target here; `tests/test_gna2_calibration.py` checks
  the first two rows to 0.1 nS of the reported 117.6 and 62.8 nS and the threshold
  to 0.1% (the −58 mV row is slow-marked). Rows 4 and 5 use node 3's target
  only to show the spread: the 45-compartment threshold is read at node 3
  (the AIS), so matching it at another node is a choice of what to match, not
  a calibration of that node. Each call is up to `samples` threshold searches
  and then about ten more, a few seconds. `UnstableRestWarning`
  is silenced while the bracket is searched (at −58 mV its 1000 nS end has an
  unstable rest) and comes, if
  it applies, from the last run, at the value returned.
- `Spiking.m` doesn't clear `reset` between columns.
- `SA(2)` uses `1.66/3` where `0.66/2` was probably meant. The stored `Area.mat`
  was built with it.
- `BinarySearch.m` reports the ceiling (`max`) when nothing fires, so a returned
  15000 means "no threshold found", not "threshold ≈ 15000". It also assumes
  spiking gets easier as input grows. That fails for `EPSG` with factor 30: a
  very large conductance holds the soma near 0 mV, so the axon never gets 30 mV
  above it. The `ramp` sweep's first point (stop = 5.1) returns the ceiling in
  both models for another reason: that ramp is a current, 0.1 ms long, and too
  brief to reach the criterion within the range. At 15000 pA the soma stays
  near −58 mV and the axon rises less than 1 mV above it; twice the current
  fires both models.
