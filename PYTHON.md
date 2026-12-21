# Python port

A numpy/scipy port of the MATLAB model comparison. The Python package is the
reference: its results, pinned by `tests/test_golden.py` to the tolerance in
"Agreement contract" below, are the ones the analyses below use. The `.m` files
are the historical original it was ported from. They stay in the repo,
untouched, but the Python no longer has to match them: where this page says
the port reproduces the MATLAB, that describes how it was built, not a promise
for future changes.

```bash
uv sync                                                    # or: uv sync --extra fast (Rust, below)
uv run pytest                                              # the tests, in parallel (-n 0: serially)
uv run pytest --cov                                        # plus line + branch coverage (CI gates 95% on this + the Rust run)
uv run scripts/combine_all.py --stim EPSGpair --node 3     # Combine_all.m
uv run scripts/making_threshold_graphs.py --node 3         # Making_Threshold_graphs.m
uv run scripts/making_threshold_graphs.py --only EPSGpair --jpg-grid   # the repo's jpgs
```

`dendrites.py`, `coincidence_window.py`, `somatic_spike.py` and `resonance.py` take `--quick`
(coarse delay grids, 1% threshold tolerance, fewer multiples), and
`making_threshold_graphs.py` takes `--points N`. The same code runs in seconds
instead of minutes; the numbers are for smoke tests, not results.
`tests/test_scripts.py` runs every script this way; those tests are marked
`slow` (`uv run pytest -m "not slow"` skips them), and CI runs them on one
Python version only. Most scripts start one worker per CPU. To keep memory
down, set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and, on Python 3.13 or
later, `PYTHON_CPU_COUNT=2`: the tests pass these on to the scripts.

The tests that compare the new API's names with the old ones run every model
twice. Their exact-mode half, marked `exact_equivalence`, takes minutes, so on
a pull request or a push CI leaves it out (`--skip-exact-equivalence`) and
`nightly.yml` runs it (#228). `uv run pytest` still runs it. On a pull request
`tests/test_forwarding.py` checks, without running a model, that each new name
hands every argument and default on to its old function and the result back; a
new public function in those modules needs a row in its table.

| MATLAB | Python |
|---|---|
| `Constants.m` → `Area.mat`, `Fractions.mat` | `msoaxon/constants.py` (computed on import) |
| `Coupling.mat` | `msoaxon/data/coupling.json` |
| `TwoCpt.m`, `TwoCptODE.m` | `msoaxon/two.py` → `two_cpt(...)` |
| `msoAxon.m` | `msoaxon/multi.py` → `mso_axon(...)` |
| `Synaptic.m` | `msoaxon/synaptic.py` (`SynParams` replaces the `Syn` struct) |
| `Spiking.m` | `msoaxon/spiking.py` |
| `BinarySearch.m` | `msoaxon/threshold.py` → `halving_threshold(...)` |
| `Graphing.m` | `msoaxon/plotting.py` → `graphing(graph, ...)` |
| `Combine_all.m`, `Making_Threshold_graphs.m` | `scripts/` |

`two_cpt` and `mso_axon` take the MATLAB argument order
`(stimType, start, stop, I, node, type, tEnd, v0, inputNode, syn)`. `node` and
`inputNode` stay **1-indexed** like the MATLAB code. Output arrays are
0-indexed: `y[:, node-1]` is compartment `node` of the 45-CPT model, and its 315
state columns keep MATLAB's column-major layout `[V(45), m, h, p, w, z, a]`, so
`z1` is `y[:, 225]`.

Code that isn't a port of a MATLAB file:

| Module | What it holds |
|---|---|
| `msoaxon/_common.py` | stimulus bundle and argument checks shared by both models |
| `msoaxon/_solve.py` | the ode15s stand-in: segmented BDF, pre-stimulus cache, spike stop |
| `msoaxon/_dispatch.py` | `run_model` / `spikes`: one entry point for `model="multi"` or `"two"` |
| `msoaxon/_parallel.py` | `map_tasks`; pass one `executor=` to reuse a process pool across calls |
| `msoaxon/_bisect.py` | the predictive search behind `coincidence.coincident_threshold`, `coincidence.coincidence_window` and `somatic.rheobase_current` |
| `msoaxon/coincidence.py` | Myoga-style coincidence windows; `stim=`, `input_node=`, `input_node2=` pick the input sites; the cell carries the model's options, such as `Multi(morph=...)` |
| `msoaxon/somatic.py` | rheobase and the Scott et al. 2005 somatic spike amplitude |
| `msoaxon/measure.py` | input resistance and time constant from a current step; soma trace on a grid |
| `msoaxon/resonance.py` | soma impedance, sine-train and EPSG-train thresholds over frequency (#83) |
| `msoaxon/_fast.py` | the optional Rust extension: mode selection, self-check, `DriftWarning` |
| `rust/` | the `msoaxon-core` extension (PyO3, built by maturin): both right-hand sides, the BDF integrator of native mode and the searches in Rust |

## The new API

Plan row 15 replaces the `model="multi"` string, `v0`, `node`, `mem=` and
`model_kw` with one model object, `msoaxon.Multi(v0, node, model_type,
morph, membrane, tol)` or `msoaxon.Two(v0, node, model_type, params, tol)`.
Both are frozen and hashable, and equal when their settings are (#282); their
defaults are today's (-68 mV, node 3, `"active-full"`, tolerance 1e-8). `Multi.membrane` holds the keywords of
`multi.membrane`, which is built at the object's `v0`; `Two.params` holds
`two.get_params` keywords (`r1`, `gC`, `couple12`, ...). `tol` is the
solver's rtol = atol for that call, in place of patching `multi.RTOL`.

```python
from msoaxon import Multi, Two, measure, somatic

somatic.rheobase_current(Two())  # 3851 pA
somatic.rheobase_current(
    Multi(v0=-58.0, membrane={"soma_na_vhalf": -77.0, "rebalance_rest": True})
)
measure.passive_response(Multi(tol=1e-11)).rin_peak  # 4.7633 MΩ
```

The new names sit beside the old ones in their modules: `somatic.rheobase`
→ `rheobase_current`, `somatic.spike_amplitude` → `ap_amplitude` (a
`SpikeAmplitude` NamedTuple; the trace only with `with_trace=True`),
`measure.passive_step` → `passive_response` (`Passive(rin_steady,
rin_peak, tau)`). In `coincidence`: `coincident_threshold`,
`coincident_threshold_curve`, `threshold_curve_width` (from `half_width`),
`coincidence_window` (`Window(width, th0)`), `lowest_threshold`
(`best_delay`; `LowestThreshold(delay, threshold)`),
`coincidence_window_edges`, `axon_spike_height`, `spike_criterion`
(`resolve_criterion`) and `calibrated_gna2(target, Two(...))`; for
trials, `spike_probability`, `spiking_trials`, `bilateral_spike_probability`,
`fibre_window` (`FibreWindow`), `itd_tuning` (`ItdTuning`) and
`prepulse_coincident_thresholds` (`PrepulseThresholds(th0, thresholds)`).
`msoaxon.run(cell, stim, start, stop, amp, t_end)` is one run, returning
the model's `(t, x)`. `somatic.fires` → `step_fires`, `somatic.response` →
`step_response` (`Response(spiked, peak)`), `measure.train_rin` →
`train_resistance` (`TrainResistance`), `measure.soma_on_grid` →
`soma_voltage` (`SomaGrid(t, v)`), `measure.curve_summary` →
`tuning_summary` (`Tuning`), `initiation.sustained_input` →
`initiation_fractions` (a `Multi` only), `find_spikes` → `spike_sites`,
`group_fractions` → `site_fractions` (`Spike` lists and `Fractions`, as
before).
In `resonance`: `impedance` → `soma_impedance`, `sine_threshold` →
`sine_threshold_current`, `epsg_train_threshold` →
`epsg_train_threshold_conductance`, `scan` → `best_frequency` (`Scan`),
`subthreshold` → `subthreshold_resonance_scan` (`SubthresholdResonance`),
`spike_resonance` → `spike_resonance_scan` and `epsg_resonance` →
`epsg_resonance_scan` (both `ThresholdResonance`),
`sample_times` → `impedance_times`, `epsg_train` → `epsg_train_events`.
They take no `mode`: the default applies, and `MSOAXON_MODE=exact` selects
the reference. `threshold.binary_search` (`BinarySearch.m`) →
`halving_threshold` keeps its old arguments, `model_kw` included: it runs
both models, so it takes no cell.
Each returns exactly what its old function returns. The old
names still work until 2.0.0, and a call from outside msoaxon warns
`DeprecationWarning` naming the new one; so does `_dispatch.run_model`,
`msoaxon.run`'s old name.

`msoaxon.batch(quantity, cells, seed=0, workers=None, executor=None, **kw)`
computes one of these over many cells (#88), a dict row per cell: `model`,
the cell's fields, `seed`, the result's fields (or `value` for a float) and
`error`, None unless that cell's run raised. Row i's seed is
`np.random.SeedSequence(seed).spawn(len(cells))[i]` as an int, passed as
the quantity's `seed=` when it takes one (None in the row otherwise), so
the rows do not depend on `workers` and `quantity(cells[i],
seed=rows[i]["seed"], **kw)` reruns row i. Inside a worker process a
quantity that has `workers` of its own (`spike_probability`) runs
in-process by default, so `batch` starts one pool, not one more per worker;
with `workers=1` the rows run in-process, and so do the quantity's own trials
unless the quantity itself asks for more than one worker.

```python
import msoaxon
from msoaxon import Two, somatic

if __name__ == "__main__":
    cells = [Two(), Two(node=5)]
    rows = msoaxon.batch(somatic.rheobase_current, cells, workers=2)
```

In a script, the `if __name__ == "__main__":` line is needed: the worker
processes load the script again, and without it each would start `batch` too.

**Invalid input** raises a `ValueError` that names the argument, before that run
starts and in the same way in every mode. Times, amplitudes, potentials and time
constants must be finite, and compartments (and `n_seg`) whole numbers, of any
type: `3.0` and `np.int64(3)` are `3`. `inf` (not `-inf`) stays allowed where it
has a meaning: `stop` (the input stays on; not for the ramps), `stop_on_spike`
(never), `max_step` (no limit) and `klt_lambda` (a uniform density). What a
stimulus ignores is not checked, such as `start` and `stop` with `Events`. The
searches, scans and measures check their delays, frequencies, tolerances and
drive before their first run; there `ceiling` may be `inf` too. A value without
a meaning is refused as well: a `stop` before `start`, a count below 1, a
negative scale or spread, delays, frequencies or times that fall where a curve
is read from them, or a `stim` a coincidence search has no delay for. A scale of
0 stays allowed (it switches a channel off), and so do signed delays.

## Agreement contract

Two runs of these models agree when they match the golden traces
(`tests/golden_traces.json`) to `rtol=1e-4, atol=5e-3` mV, with the final time
`t_last` equal to `t_end` exactly (`tests/test_golden.py`). That tolerance is
the same on every platform, and it is the only cross-platform promise: a
different libm, SIMD `exp`/`pow`, BLAS or compiler rounds in the last bits, the
adaptive solver then takes slightly different steps, and the difference grows
through a spike upstroke. Lopes et al. 2022
([doi](https://doi.org/10.3389/fninf.2022.874234)) found the same in a
Hodgkin-Huxley network at double precision: no two implementations matched
across operating systems and languages, and only builds with the same compiler
reproduced each other. Bit-identity is therefore a single-platform test, not a
contract: `"fast"` equals `"exact"` bit for bit on darwin-arm64 only
(`tests/test_fast.py`), `"native"` is never bit-identical to either, and it is
judged by the golden traces and by `scripts/benchmark_search.py --check` (0
flipped spike decisions). The first `"fast"` run in a process issues a
`DriftWarning` saying whether the port was bit-identical on that machine.
Moving a published number beyond the golden tolerance is a new minor version
at least (CHANGELOG).

## Model descriptions

One table set per model, in the spirit of Nordlie, Gewaltig & Plesser 2009
([doi](https://doi.org/10.1371/journal.pcbi.1000456)): what the model is, then
every parameter with its value and where the value comes from. Everything below
was read from the code (`msoaxon/constants.py`, `multi.py`, `two.py`,
`synaptic.py`, `_common.py`), not from the papers, so where a paper and the code
differ the code is described. Source "code" means the value is in the code with
no citation; "derived" means the code computes it from the rows above it.
Units are mV, ms, nS, pF, µm, µF/cm² and Ω·cm unless a row says otherwise.
Compartments are 1-indexed, as in the MATLAB.

### Shared channels and gates

Both models use the same gating functions (`msoaxon/constants.py`). V is in
mV. Each gate relaxes as dx/dt = (x∞(V) - x) / τx(V).

| Channel, gate | Steady state x∞(V) | Time constant τ(V) | Source |
|---|---|---|---|
| Na, m | 1 / (1 + exp((V + 46) / -11)) | (0.141 - 0.0826 / (1 + exp((-20.5 - V) / 10.8))) / 3 | Scott et al. 2010 (x∞, τ as in `msoAxon.m`; `TwoCpt.m` credits Rothman & Manis 2003 for τ) |
| Na, h | 1 / (1 + exp((V + 62.5) / 7.77)) | (4 - 3.74 / (1 + exp((-40.6 - V) / 5.05))) / 3 | Scott et al. 2010 |
| KHT, p | 1 / (1 + exp(-(V + 23) / 6)) | 3^(-1.3) (100 / (4 exp((V + 60) / 32) + 5 exp(-(V + 60) / 22)) + 5) | Rothman & Manis 2003, without their slow gate; 22 to 35 °C with Q10 = 3 |
| KLT, w | 1 / (1 + exp((V + 57.34) / -11.7)) | 21.5 / (6 exp((V + 60) / 7) + 24 exp(-(V + 60) / 50.6)) + 0.35 | Mathews et al. 2010 |
| KLT, z | 0.73 / (1 + exp((V + 67) / 6.16)) + 0.27 | 170 / (5 exp((V + 60) / 10) + exp(-(V + 70) / 8)) + 10.7 | Mathews et al. 2010 |
| h current, a | 1 / (1 + exp(0.1 (V + 80.4))) | 3^(-0.3) (79 + 417 exp(-(V + 61.5)² / 800)) | Baumann et al. 2013; 32 to 35 °C with Q10 = 3 |
| M-type K, u (off by default) | 1 / (1 + exp(-(V + 30) / 9)) | 0.36 / (a + b), a = 0.001 (V + 30) / (1 - exp(-(V + 30) / 9)), b = -0.001 (V + 30) / (1 - exp((V + 30) / 9)); 11.76 at -58 mV | Jing et al. 2025's Appendix, after Kuba et al. 2015 (`constants.uinf`, `tauu`; #85). The rates are `km.mod`'s (Mainen & Sejnowski 1996), whose Q10 of 2.3 from 23 to 35 °C would give 2.3^(-1.2) = 0.368 for 0.36 (12.02 ms at -58 mV); 0.36 decided by JJ, 6 Dec 2026 |

Currents, as `multi._rhs` writes them (`two._rhs` is the same with the Na,
KHT, KLT and h currents' value at rest subtracted; the leak is not, below):

| Current | Expression | Reversal |
|---|---|---|
| Na | g_Na m⁴ (0.993 h + 0.007) (V - E_Na) | E_Na = 69 mV (code) |
| KHT | g_KHT p (V - E_K) | E_K = -90 mV (code) |
| KLT | g_KLT w⁴ z (V - E_K) | E_K = -90 mV (code) |
| h | g_h a (V - E_h) | E_h = -35 mV (code) |
| M-type K (off by default) | g_M u (V - E_K), without `km.mod`'s temperature factor on g_M | E_K = -90 mV (code) |
| Leak | g_lk (V - E_lk) | E_lk = v0 (the resting potential; code) |

The 0.007 is the non-inactivating Na fraction (code). The h current is linear
in the activation gate, as in Rothman & Manis 2003, since neither Lehnert et
al. 2014 nor Baumann et al. 2013 give a power (code comment). `model_type`
acts differently in the two models. In `mso_axon`, it only freezes gates
(`multi.ACTIVE_GATES`): a gate that is off holds `_GATE0` and its channel still
conducts at that fixed open fraction, so `"passive"` is not leak-only. In
`two_cpt`, every gate evolves (z alone is frozen, always) and a switched-off
channel has conductance 0 (`two.get_params`).

### 45-compartment model (`multi.mso_axon`, `msoAxon.m`)

| Item | Value | Source |
|---|---|---|
| Type | Conductance-based, unbranched cable, Hodgkin-Huxley-style channels | Lehnert et al. 2014 (equations, unless the code notes otherwise) |
| Compartments | 45: 1 soma, 2 AIS, then 21 internode-node pairs (4 = internode, 5 = node, ...) | `Constants.m` |
| State | 315 = 45 × [V, m, h, p, w, z, a], column-major | code |
| Initial state | V = v0 everywhere; (m, h, p, w, z, a) = (0.12, 0.67, 0.0, 0.28, 0.67, 0.22), the steady state at -68 mV rounded to two decimals, so the far axon drifts about 0.9 mV (compartment 45; the soma moves under 0.3 mV) | `msoAxon.m` (`_GATE0`) |
| Rest | `membrane(rebalance_rest=True)` instead sets each leak reversal so the soma rests at v0 from steady-state gates, and the axon at `axon_rest` (default -68 mV) | code |
| Default analysis v0 | -68 mV | code |
| Integration | scipy BDF, RTOL = ATOL = 1e-8, max step 0.1 t_end, restarted at stimulus on and off times | `msoAxon.m` (`ode15s` options) |
| Input | Current density [pA/µm²] into `input_node`; see "Stimuli" below | `msoAxon.m` |

Per-compartment geometry and densities (`constants.py`, `multi.py`). Channel
densities are in nS/µm²:

| Parameter | Soma (1) | AIS (2, 3) | Internode (4, 6, ...) | Node (5, 7, ...) | Source |
|---|---|---|---|---|---|
| Membrane area SA [µm²] | 8750 | 36.14 (2), 20.73 (3) | 207.3 (π 100 · 0.66) | 2.073 (π · 1 · 0.66) | `Constants.m`; SA(2) uses 1.66/3 where 0.66/2 was probably meant (see "Quirks kept on purpose") |
| Length L [µm] | 52.78 (√(SA/π), a cylinder as long as the sphere's diameter) | 10, 10 | 100 | 1 | `Constants.m` |
| Cross-section XA [µm²] | derived: π (SA / 2πL)² | derived | derived | derived | `Constants.m` |
| Capacitance [µF/cm²] | 0.8 | 0.8 | 0.01 | 0.8 | code |
| g_Na | 0.2 | 4 | 0 | 4 | Lehnert et al. 2014 Table 2 |
| g_KHT | 0.1 | 0 | 0 | 0 | Lehnert et al. 2014 Table 2 |
| g_KLT | 1.55 | 1.55 | 0 | 1.55 | Lehnert et al. 2014 Table 2 |
| g_h | 0.02 | 0.02 | 0 | 0 | Lehnert et al. 2014 Table 2 |
| g_lk | 0.0005 | 0.0005 | 0.0002 | 0.05 | Lehnert et al. 2014 Table 2 |

Between neighbours i and i + 1 the axial conductance is
(2 / R_a) / (L_i / XA_i + L_{i+1} / XA_{i+1}) with R_a = 100 Ω·cm (code). The
fractions of the resting conductance that are KLT, h and Na
(`constants.KLT_FRAC`, `H_FRAC`, `NA_FRAC`, computed at -68 mV) are not inputs
to this model; the two-compartment model reads them (below).

`membrane()` changes the channel set without changing the rows above:

| Argument | Default | Effect |
|---|---|---|
| `soma_klt_scale`, `ais_klt_scale`, `dendrite_klt_scale` | 1.0 | Multiply g_KLT in that region (Scott et al. 2005; Mathews et al. 2010) |
| `soma_na_vhalf` | -62.5 mV | Somatic Na inactivation midpoint; -77 measured by Scott et al. 2010 (`multi.SCOTT_2010_NA`) |
| `rebalance_rest`, `axon_rest` | False, -68 mV | See "Rest" above |
| `klt_to_leak` | None | `"chord"` or `"slope"`: KLT replaced by a leak (Mikiel-Hunter et al. 2016) |
| `ih_density_scale`, `ih_vhalf`, `ih_tau_scale` | 1.0, -80.4 mV, 1.0 | g_h, the h activation midpoint and τ_a, for the tonotopic gradient (Baumann et al. 2013; #82; see "Somatic spike") |
| `ih_slope`, `ih_tau_fit` | 10 mV, (79, 417, -61.5, 800) | The h activation slope factor, and the (c, a, v, w) of τ_a at 32 °C, c + a exp(-(V - v)² / w) (#246; the presets in "Whole-cell h and KHT presets" set the slope factor, and Baumann et al.'s also sets τ_a) |
| `kht_vhalf`, `kht_slope`, `kht_power`, `kht_tau` | -23 mV, 6 mV, 1, None | The KHT gate's midpoint and slope factor, its power in the current (1 or 2), and a constant time constant [ms] at 35 °C in place of τ_p (#246; the same section) |
| `soma_kht_density` | None (0.1 nS/µm²) | The soma's g_KHT; `constants.G_KHT_NABEL_2019` is Nabel et al. 2019's 0.005449 (#246) |
| `ih_two_gate` | None | A `constants.TwoGateH`: a fast and a slow h gate with one steady state, each with its own time constant at 35 °C, in place of `ih_tau_fit`; adds the slow gate b as the last state block (#248; `KHURANA_2012_H`, `KHURANA_2011_H`) |
| `ih_reversal` | -35 mV | The h reversal potential, between E_K and E_Na (#248; `KHURANA_2012_H` sets -38, `KHURANA_2011_H` -37) |
| `ih_axon_curve` | None | The h activation midpoint and slope factor [mV] in the axon, in place of `ih_vhalf` and `ih_slope` (#246; `KO_2016_H` sets -64.4, 10.0). Compartments 2 to 45, of which only the AIS's two have h; the soma and the dendrites keep theirs |
| `na_act_vhalf`, `na_act_slope` | -46 mV, 11 mV | Na activation midpoint and slope (#82) |
| `dendrite_kht_scale` | 0.0 | Dendritic g_KHT as a multiple of 0.1 nS/µm², the default soma's, whatever `soma_kht_density` is (`with_dendrites` only); Nabel et al. 2019 suggests about 0.054 |
| `temperature`, `q10`, `q10_conductance` | 35 °C, 3, 2 | Every τ divided by q10^((T - 35)/10), every voltage-gated density multiplied by q10_conductance^((T - 35)/10); both Q10s are assumptions (Rothman & Manis 2003), no MSO Q10 has been measured |
| `soma_m_density`, `ais_m_density`, `node_m_density` | 0 nS/µm² | M-type K density; any > 0 adds the gate u as an eighth state block (#85) |
| `ais_cap_scale`, `ais_leak_scale` | 1.0 | Multiply the AIS's capacitance and leak (1.5 in Jing et al. 2025's deprivation scenario) |
| `morph` | `LUMPED` | The geometry: `with_dendrites`, or the axon builder under "Axon geometry" |

### Two-compartment model (`two.two_cpt`, `TwoCpt.m`)

Soma (1) coupled to one axon compartment (`node`, 2 to 45), after Goldwyn,
Remme & Rinzel 2019. State: 11 = [V1, V2, w1, h1, w2, m1, m2, h2, p, a1, a2].
Currents are in pA. Every Na, KHT, KLT and h current has its value at rest
subtracted, so the model has no rest drift; z is held at z∞(v0) and τz is
unused; every gate starts at its exact steady state at v0. Integration: scipy
BDF, RTOL = ATOL = 1e-8, max step 0.1 ms. Input: the soma if `input_node` is 1,
else the axon compartment.

The values below are `two.get_params(-68.0, node, 1, "active-full")`, which
is what the golden traces and the analyses use for nodes 3 and 5.

| Parameter | Node 3 | Node 5 | Source |
|---|---|---|---|
| r1, soma input resistance (passive) [MΩ] | 10 | 10 | `TwoCpt.m`; Goldwyn et al. 2019 give 8.5 (`two.GOLDWYN_2019`) |
| τ_est, passive soma decay [ms] | 0.71 | 0.71 | `TwoCpt.m`; Goldwyn et al. 2019 give 0.34 |
| couple12 (soma to axon) | 0.9762 | 0.779 | `Coupling.mat` (`data/coupling.json`, by node) |
| couple21 (axon to soma) | 0.2931 | 0.029 | `Coupling.mat` |
| area ratio, axon / soma | 0.002370 | 0.0002370 | derived: SA(node) / SA(1) |
| g_C, coupling [nS] | 41.06 | 2.967 | derived: (1 / r1) couple21 / (1 - couple12 couple21) |
| g_tot1, g_tot2 [nS] | 99.02, 1.001 | 99.34, 0.8417 | derived: g_C (1 / couple21 - 1), g_C (1 / couple12 - 1) |
| τ1, τ2 [ms] | 0.5069, 0.004000 | 0.6940, 0.004417 | derived: τ_est (1 - couple12 couple21); τ1 · area ratio · couple12 / couple21 |
| C1, C2 [pF] | 71.0, 0.1682 | 71.0, 0.01682 | derived: τ (g_tot + g_C) |
| KLT fraction of rest conductance, soma, axon | 0.5787, 0.5574 | 0.5787, 0.1211 | derived: `constants.KLT_FRAC` at -68 mV; override with `klt1`, `klt2` |
| h fraction, soma, axon | 0.3729, 0.3592 | 0.3729, 0 | derived: `H_FRAC`; `h1`, `h2` |
| Na fraction, soma | 0.002255 | 0.002255 | derived: `NA_FRAC`; `na1` |
| KHT fraction, soma | 0.004592 | 0.004592 | derived: `KHT_FRAC` |
| g_KLT1, g_KLT2 [nS] | 12750, 124.1 | 12792, 22.69 | derived: fraction · g_tot / (w∞⁴ z∞) at v0 |
| g_h1, g_h2 [nS] | 164.5, 1.602 | 165.1, 0 | derived: fraction · g_tot / a∞ at v0 |
| g_lk1, g_lk2 [nS] | 4.113, 0.08353 | 4.126, 0.7398 | derived: (1 - sum of fractions) g_tot, the soma's also less KHT's share |
| g_Na1 [nS] | 1645 | 1651 | derived: Na fraction · g_tot1 / (m∞⁴ (0.993 h∞ + 0.007)) at v0 |
| g_Na2 [nS] | 119 | 25.5 | `TwoCpt.m`, calibrated for nodes 3 and 5 only, apparently at -68 mV; 140 for every other node |
| g_KHT1 (soma only) [nS] | 822.6 | 825.3 | derived: KHT fraction · g_tot1 / p∞ at v0; not `TwoCpt.m`'s, see "Deliberate differences" |
| E_Na, E_K (KLT and KHT), E_h, E_lk [mV] | 69, -90, -35, v0 | same | code |

`ih_vhalf`, `ih_slope` and `ih_tau_fit` set the h curve of both compartments,
and `kht_vhalf`, `kht_slope`, `kht_power` and `kht_tau` the KHT gate, as
`membrane()`'s do (#246). `gh` (nS) fixes the h conductance in place of the h
fractions (below, and "Whole-cell h and KHT presets"). `ih_two_gate` gives both
compartments a fast and a slow h gate, with the slow gates b1, b2 last in the
state (2 more states), `ih_reversal` is E_h (-35 mV; #248), and
`ih_axon_curve` gives the axon compartment its own midpoint and slope factor
(#246).
The Na inactivation midpoint, soma and axon, is -62.5 mV (`soma_na_vhalf`,
`axon_na_vhalf`). The M-type K current is off: `gM1`, `gM2` (nS, default 0)
add it to the soma or the axon, with the gates u1, u2 (13 states);
`soma_klt_to_m`, `klt_to_m` swap a compartment's KLT for M of the same
maximal conductance, and `axon_cap_scale`, `axon_leak_scale` (1.0) scale the
axon compartment (#85). The axon compartment has no KHT unless `gKHT2` (nS,
default 0) adds it (#85, for Jing et al. 2025's model, which has KHT in the
AIS): its gate p2 has the soma's KHT kinetics at V2 and comes after u1, u2,
which are then there whatever `gM1`, `gM2` are (14 states); its resting
current is subtracted and the leak keeps its value, so rest stays at v0.
`coincidence.calibrated_gna2` finds the g_Na2 that
gives a target threshold at any node and v0 (see "Quirks kept on purpose").
The channel sets for each `model_type` are in `two._channels`
and `two.get_params`. `'active-sodium'` gives no Na in this model (see "Quirks
kept on purpose").

### Whole-cell h and KHT presets

Off by default (#246). The default h curve is Baumann et al. 2013's fit for
dorsal MSO cells. Each preset is a dict of keywords in both `multi` and `two`,
for `membrane(v0, **multi.KHURANA_2012_H)` and `two_cpt(...,
**two.KHURANA_2012_H)`; `multi`'s also set `rebalance_rest=True`, so
combine two as `{**multi.KHURANA_2012_H, **multi.NABEL_2019_KHT}`. Every h
midpoint is corrected for the liquid junction potential by its authors (10 mV;
Baumann 10.5 mV, Khurana et al. 2011 9 mV), and every curve has power 1. The
numbers were checked in the papers' full text (PubMed Central).

| Preset | V½, slope [mV] | τ_a at 32 °C [ms] | Cells | Where in the paper |
|---|---|---|---|---|
| default | -80.4, 10 | 79 + 417 exp(-(V + 61.5)² / 800) | Gerbil P22, dorsal, 32 °C | Baumann et al. 2013 ([doi](https://doi.org/10.3389/fncir.2013.00117)), Methods, "Modeling" |
| `BAUMANN_2013_VENTRAL_H` | -75.5, 1 / 0.095 = 10.53 | 65 + 292 exp(-(V + 62.5)² / 722) | The same, ventral | The same |
| `KHURANA_2012_H` | -60, 7.5 | two gates, the 2011 paper's, below | Gerbil, older than P18, 35 °C, whole cell | Khurana et al. 2012 ([doi](https://doi.org/10.1523/JNEUROSCI.3882-11.2012)), Fig. 5B; the Results text gives -61 mV too |
| `KO_2016_H` | soma -65.7, 8.7; axon -64.4, 10.0 | the default's | Gerbil P18-23, soma and axon initial segment, room temperature | Ko et al. 2016 ([doi](https://doi.org/10.1038/nn.4293)), Results on Fig. 2d-e |
| `KHURANA_2011_H` | -60.3, 7.3 | two gates, below | Gerbil P18-22, 35 °C, whole cell | Khurana et al. 2011 ([doi](https://doi.org/10.1523/JNEUROSCI.1079-11.2011)), Methods, "Computational modeling" |

What each preset sets in `mso_axon`, and the leak reversal the soma needs to
rest at -68 or -58 mV (`Membrane.vlk[0]`; the axon's nodes and internodes rest
at -68 mV in both):

| Preset | Sets | Soma's g_h, g_KHT | Leak reversal, rest at -68 | Rest at -58 |
|---|---|---|---|---|
| default, `rebalance_rest=True` | nothing | 175, 875 nS | -63 mV | +2053 mV |
| `BAUMANN_2013_VENTRAL_H` | gating only | 175, 875 nS | -201 mV | +1995 mV |
| `KHURANA_2012_H` | gating, two gates, conductance (`ih_density_scale=0.4`) and reversal (`ih_reversal=-38`) | 70, 875 nS | -124 mV | +2003 mV |
| `KO_2016_H` | gating, with the axon's own curve (`ih_axon_curve=(-64.4, 10.0)`), and conductance (`ih_density_scale=0.4`) | 70, 875 nS | -65 mV | +2034 mV |
| `KHURANA_2011_H` | gating, two gates, conductance (`ih_density_scale=0.4`) and reversal (`ih_reversal=-37`) | 70, 875 nS | -134 mV | +2000 mV |
| `NABEL_2019_KHT` | gating and conductance (`soma_kht_density=0.005449`) | 175, 48 nS | -41 mV | +2088 mV |

- **The 70 nS** is the maximal h conductance Khurana et al. 2012 measured at
  P30-32 (70.17 nS, Results on Fig. 1D, F). It is a whole-cell value, and they
  give no separate dendritic part. The shipped density gives 175 nS over the
  soma, and the same over the soma and dendrites of `with_dendrites()`, so one
  scale serves both. The presets' 70 nS is over those; the AIS has h too, and
  the model's total is 70.455 nS. Ko et al. 2016's preset borrows it: it is not
  their number.
- **The leak reversals are an artificial balancing current, not a measured
  leak.** They are what holds the soma at v0 with the leak conductance as it
  is. Below E_K (-90 mV) or above 0 mV no real leak has them: at -68 mV that is
  both Khurana presets and Baumann's curve, and at -58 mV every row, the
  default's too.
- **`KO_2016_H` has two curves**, with `ih_axon_curve` for the axon: in
  `mso_axon` that is every compartment beyond the soma but the dendrites, of
  which only the two of the AIS have h; in `two_cpt` it is the axon compartment
  (at node 5 it has no h). The soma and the dendrites of `with_dendrites()` take
  the soma's. Ko et al. measured the axon initial segment, not the rest of the
  axon, and its curve does not differ significantly from the soma's (p = 0.74
  for the midpoint and 0.16 for the slope).
- **Neither Khurana et al. 2012 nor Ko et al. 2016 gives a τ(V).**
  `KHURANA_2012_H` takes the two gates of the 2011 paper, share and time
  constants, on the 2012 curve. `KO_2016_H` keeps the default single gate,
  104 ms at -100 mV and 35 °C, in the axon too.
- No paper gives a Q10: the factor 3^(-0.3) from 32 to 35 °C is this repo's,
  and no midpoint is corrected for temperature.
- **The Khurana presets have two h gates** (#248), 65% fast and 35% slow, with
  one steady state and, at 35 °C, the time constants of Khurana et al. 2011,
  τ_fast = 10⁴ / (7.4 (V + 60) / (1 - exp(-(V + 60) / 0.8)) + 65 exp(-(V + 56) / 23)) ms,
  τ_slow = 10⁶ / (56 (V + 59) / (1 - exp(-(V + 59) / 0.8)) + 0.24 exp(-(V - 68) / 16)) ms.
  At -100 mV they are 22.7 and 115 ms, and at rest (-68 mV) 91 and 848 ms. The
  authors fitted them to their own voltage clamp, and do not show the fitted
  time constants or their errors. At -100 mV the mature cells of 2012 had
  26 ms, with 74% of the current, and 190 ms (their Figs. 1E and 5C), so the
  slow time constant here is 40% shorter. The two time courses stay within
  about 3% of full activation; the default's single gate is up to 31% off.
- **What `KHURANA_2011_H` takes from the paper is the h current only**, with
  its 70 nS (`gh=70` in `two_cpt`) and its E_h of -37 mV; the other currents
  and the capacitance stay this model's.
- **`KHURANA_2012_H` sets E_h to -38 mV**, the value Khurana et al. 2012 used to
  turn their h current into conductance (Methods), so the one their 70 nS goes
  with. The other presets keep -35 mV, `KO_2016_H` included, which borrows the
  70 nS.
- **In `two_cpt`, both Khurana presets and `KO_2016_H` set the same 70 nS**
  (`gh=70`), at every v0. It is a whole-cell value, so it is the soma's and the
  axon's together, split as the shared h is: at node 3, 69.3 and 0.7 nS; at
  node 5, whose axon has no h, 70 and 0.
- **That moves the two-compartment model off its calibration.** It otherwise
  shares a fixed resting conductance out between the currents; `gh` stands
  outside it. At node 3 the soma's resting conductance is 99 nS by default; it
  becomes 114 nS with `KHURANA_2012_H` at -68 mV and 92 at -58, 114 and 91 with
  `KHURANA_2011_H`, and 101 and 82 with Ko's. Input resistance, time constant,
  threshold and spike height move with it; rest stays at v0, because the
  resting current is subtracted. `r1` and `tau_est` are then no longer the
  passive model's input resistance and time constant.
- **`BAUMANN_2013_VENTRAL_H` is gating only in `two_cpt`:** the h fractions
  stay, so g_h1 and g_h2 fall by the ratio of the open fractions at v0, and the
  resting conductance stays 99 nS. The same holds for `ih_vhalf` and `ih_slope`
  given without `gh`.

`NABEL_2019_KHT` (both modules) is the KHT gate of Nabel et al. 2019
([doi](https://doi.org/10.3389/fncel.2019.00038)), Methods, "Compartmental
Modeling": I = g X² (V - E_K), X∞ = 1 / (1 + exp(-(V + 44.9) / 30)),
τ_x = 0.8 ms. They fitted X² to whole-cell peak activation in gerbil MSO
cells (P45-65, 34-36 °C, 100 nM dendrotoxin, corrected for a junction potential
of about 14 mV). The time constant is a constant they assumed, not a fit: they
ran 0.8 and 1.5 ms (`kht_tau=1.5`) and report 0.8's results. It is used as it
stands at 35 °C. The gate is part open near rest (X∞² is 0.10 at -68 mV, 0.15 at
-58), where the default's is closed (0.0006, 0.003).

- **In `mso_axon` the preset also sets the soma's density** to that of their
  model with KLT, 0.5449 mS/cm² (0.005449 nS/µm²), 1/18 of the default. At the
  default density this gate alone would add 88 nS at rest. Theirs is the same
  in every compartment; here the dendrites of `with_dendrites()` take it with
  `dendrite_kht_scale=0.05449`, and the AIS and nodes have none.
- **In `two_cpt` it is gating only:** g_KHT stays 0.46% of the resting
  conductance. Their density over the soma, 48 nS, is rejected at the default
  shares: it conducts 4.8 nS at -68 mV (7.3 at -58), and the other channels
  leave 4.6 of the soma's 99 nS. To use `gKHT=47.7` at node 3, lower
  `klt1` (0.5787) to 0.5766 at -68 mV or 0.5506 at -58, or `h1` (0.3729) to
  0.3707 or 0.3447, or `r1` (10 MΩ) to 9.5 or 6.2.

### Dendritic variant (`multi.with_dendrites`)

The 45-compartment model with two unbranched dendrites appended as
compartments 46 to 55 (lateral 46 to 50, medial 51 to 55, proximal to distal),
after Lehnert et al. 2014 (Fig. 8). The rows of the 45-compartment tables hold
for compartments 1 to 45 except as listed here. Arguments and defaults:

| Parameter | Default | Source |
|---|---|---|
| Dendrite length, diameter, segments per dendrite | 200 µm, 5 µm, 5 (40 µm each) | Lehnert et al. 2014 Fig. 8 |
| Soma area | 2466.8 µm² = 8750 - 10 × π · 5 · 40 | "the somatic surface was reduced to 2467 µm²" (Lehnert et al. 2014); the dendrites take their membrane from the lumped soma |
| Soma length | √(SA / π) of the new area | `Constants.m`'s rule |
| Dendrite segment area | 628.3 µm² (π · 5 · 40), length 40 µm | derived |
| Soma g_Na | 0.7094 nS/µm² (0.2 × 8750 / 2466.8), dendrites 0 | derived: total Na conserved; "no Na" in the dendrites by the paper |
| g_KHT | soma 0.1, dendrites 0 | as the lumped model |
| g_KLT and g_h in dendrite segment k | soma density × exp(-x_k / 74 µm), x_k = 20, 60, 100, 140, 180 µm | length constant from Mathews et al. 2010 (`klt_lambda`) |
| `conserve_totals` | True | The paper does not say. True scales soma and dendrite KLT and h by one factor so their totals equal the lumped soma's: soma g_KLT 1.55 → 2.942, g_h 0.02 → 0.03796; dendrite g_KLT 2.245, 1.308, 0.7617, 0.4436, 0.2584; g_h 0.02897, 0.01688, 0.009829, 0.005724, 0.003334. False keeps the soma's Table 2 densities (dendrite g_KLT 1.183, 0.6890, 0.4013, 0.2337, 0.1361) and halves total KLT |
| Dendrite g_lk, capacitance | 0.0005 nS/µm², 0.8 µF/cm² (the soma's) | code |
| Dendrite R_a (`dendrite_ra`) | 100 Ω·cm (Mathews et al. 2010 used 200); the soma and axon keep 100 | code; see "Dendritic axial resistivity" |
| Attachment | Compartment 46 and 51 connect to the soma (1); segments chain outward | code |
| `dendrite_klt_scale` | 1.0 | Multiplies dendritic g_KLT (`membrane`) |
| New stimulus `EPSGbilateral` | EPSG at `input_node` at `start`, at `input_node2` at `stop`; also runs on the lumped 45-compartment model, but `two_cpt` rejects it | code |

### NeuroML export (`scripts/export_neuroml.py`)

`uv run scripts/export_neuroml.py --out-dir neuroml` writes the models as
NeuroML 2.3.1 (#86), one folder per variant (`--variant` picks some): the cell,
its channels, and LEMS files for rest, a 1000 pA step and pairs of EPSGs below
and above threshold. The dendritic variant also has one EPSG in each dendrite.

| Model | Variants |
|---|---|
| Two compartments, axon node 3 or 5 | default; `GOLDWYN_2019`; `SCOTT_2010_NA`; axonal KLT-to-M substitution (`klt_to_m`) |
| 45 compartments | default; `SCOTT_2010_NA`; Kv7 deprivation, with two strengths of M |
| 45 compartments with `with_dendrites()` | the same four |

`GOLDWYN_2019` is a setting of the two-compartment model only. In the Kv7
variants the AIS has M in place of KLT, its capacitance and leak × 1.5, and the
rest rebalanced. They are Jing et al. 2025's deprivation changes applied to this
repository's cell, not a reproduction: their AIS is a much larger compartment
(14.5 pF). The two differ in M:

| Ending | M in the AIS, total | Density | Source | AIS leak reversal | Rheobase, node 3 |
|---|---|---|---|---|---|
| `klt_density` | 88.2 nS | 1.55 nS/µm² | The removed KLT's density, as in `scripts/kv7_deprivation.py` | +292.5 mV | 3763 pA |
| `jing_21.9nS` | 21.9 nS | 0.385 nS/µm² | Jing et al. 2025, Table 1 | -201.4 mV | 3686 pA |

The rebalanced control has -206.5 mV and 3793 pA (native mode, 45 compartments,
without dendrites). The leak reversals follow from rebalancing and are not
measured values. The two-compartment `klt_to_m` variants only swap the channel.
Channel shifts, temperatures, a rest that is not uniform and the whole-cell h
and KHT presets (above) are refused.

The exporter raises `ValueError` for any field of `TwoCptParams`, `Membrane`,
`Morphology` or `constants.GateFits` that it does not export and that is not at
its default, including one it does not know. The exception is a list of fields
that it ignores, with the reason for each in the script: `couple12`, `couple21`,
`gTot1`, `gTot2`, `tau1` and `tau2`, which the model's equations do not use,
`Membrane.morph_key`, and `Morphology`'s `g_na`, `g_klt`, `jac`, `lateral`,
`medial` and its record of the settings that its arrays hold. It also raises
where a compartment's leak cannot carry its resting currents, as when it has
none. A test fails when the models gain a field or a setting until the exporter
is told about it.

Each compartment is one segment, and every number and every time constant's
formula is read from the package. The rewrites, all exact in real arithmetic,
fit the model to NeuroML's own types, so that only time constants need
ComponentTypes:

- Na is two channels (m⁴h and m⁴), and so is KLT where its z moves (w⁴ and
  w⁴s, with z = 0.27 + 0.73 s). The two-compartment model's frozen z is a
  factor of the density.
- M is the pair of rates behind `uinf` and `tauu`, with 1/0.36 as a fixed Q10.
- The two-compartment model's resting currents move into the leak's reversal
  (-62.73 and -89.57 mV at node 3), and its g_C is a resistivity (166.5 Ω·cm at
  node 3; 22,900 at node 5, where it is no real cytoplasm's).
- The dendritic cell's axial resistivities carry the model's coupling and are
  not measured. The model gives each pair of neighbours a conductance of its
  own, half of each cylinder at 100 Ω·cm. NEURON makes branches that leave one
  end of the soma share the soma's half, and EDEN 0.2.3 never does, whatever
  `fractionAlong` says. So the soma gets a millionth of its resistivity, and
  along each branch the compartments alternately hold the soma's half more
  (102.2 Ω·cm in the dendrites) and less (97.8). By either simulator's
  rule every pair then has the model's conductance, to about 2e-8 relative;
  NEURON's own rounding of the geometry adds about 1e-6.

`tests/test_export_neuroml.py` reads the files back and finds each model's
`_rhs` at random states (dV/dt to a relative 1e-10 plus 1e-6 mV/ms, the gates'
rates to 1e-9 plus 1e-9 /ms), and the axial conductances under both simulators'
rules. With the `neuroml` dependency
group (`uv run --group neuroml pytest tests/test_export_neuroml.py`) it also
checks the schema and runs every file in EDEN 0.2.3, an independent simulator
with a fixed time step, a first-order method and single precision. Largest
difference from `mode="exact"` over all variants and recorded compartments
[mV]:

| Protocol | 1 µs | 0.5 µs |
|---|---|---|
| Rest | 0.002 | 0.004 |
| 1000 pA step | 0.06 | 0.03 |
| EPSG pairs, no spike | 0.26 | 0.13 |
| EPSG pairs, spike: soma and dendrites | 0.27 | 0.14 |
| EPSG pairs, spike: axon, two compartments | 17.9 | 9.4 |
| EPSG pairs, spike: axon, 45 compartments | 34.7 | 18.3 |

With EPSGs the differences halve with the time step, as a first-order method's
do; the large ones sit on the spike's steep rise, which comes late by more at
each node down the axon. At rest and in the step they need not shrink. From 0.5
to 0.25 µs the rest error grows by more than 0.001 mV at node 3 (default, Scott
Na and `klt_to_m`), at node 5 with Goldwyn's settings only, and in the
45-compartment default and Kv7 variants and the dendritic default; the step
error at node 3 and node 5 (default and `klt_to_m`), node 3 with Scott Na, and
in the 45-compartment default and `jing_21.9nS`. That is consistent with
single-precision rounding. In single precision forward Euler on the model's own
right-hand side shows the same in the step (two and 45 compartments) and at
rest with 45 compartments, but not at rest at node 3, where EDEN is 0.005 mV
off at 0.25 µs.

NEURON 9.0.2 (through jNeuroML 0.14.0, with CVODE at a tolerance of 1e-9), run
by hand for every variant, is within 0.02 mV of `mode="exact"`, except for the
45-compartment Kv7 variants' spikes: 0.10 (`klt_density`) and 0.09 mV
(`jing_21.9nS`) at node 45. That is NEURON's integration error: at a tolerance
of 1e-10 they are 0.011 and 0.009 mV.

On Linux, EDEN 0.2.3 (the version in `uv.lock`) crashes with a segmentation
fault where glibc is newer than 2.28, its own version, as on Ubuntu 24.04. The
EDEN tests then fail. The nightly CI job therefore runs them in an AlmaLinux 8
container.

The 45-compartment defaults start from `msoAxon.m`'s rounded gates, NeuroML
from the steady state; the comparisons start both at the steady state. The
package's own start differs from it by up to 0.3 mV while it settles.

### Stimuli

| Stimulus | Parameters | Source |
|---|---|---|
| `EPSG`, `EPSGpair`, `EPSGbilateral`, `Events` | Unitary conductance g (e^(-t/τdecay) - e^(-t/τrise)) / peak, peak normalised to 1; `epsg_tau` = (0.1, 0.18) ms; reversal 0 mV; amplitude `I` in nS | Franken et al. 2015 waveform, as used in the MATLAB; Myoga et al. 2014 used a decay of 0.3 ms |
| `Events` inhibition (`synaptic.ipsg`) | τ = (0.28, 1.5) ms, reversal -80 mV, 40 nS (papers span 30 to 60) | Roberts et al. 2013; Myoga et al. 2014; slice values |
| `Synaptic`, `SynapticPair` | Gammatone-filtered, rectified noise convolved with an EPSG: `freq` 350 Hz, `gE` 1.3e7 (arbitrary units), `VsynE` 0 mV, seed 1396, `diff` 1.0 ms | `Synaptic.m` (numpy's RNG, so statistically equal to MATLAB's, not identical) |
| `step`, `ramp`, `ramp2`, `sine` | Current `I` [pA]; sine at `f` = 200 Hz | `msoAxon.m`, `TwoCptODE.m`; windows differ between the models (table above `multi.external_current`) |

The conductance table of `Synaptic` and `SynapticPair` ends at
`SynParams.t_end`, with no input after it. Left out, that is 20 ms, whatever the
run's length: if it then ends before both the stimulus and the run, the run
issues `msoaxon.ShortInputWarning`, once per call site (in the parent process,
for `batch` and `map_tasks`). Give `t_end`, the run's length or the shorter one
you mean, to silence it. A run with no `syn` at all gets a table of its own
length.

A stimulus site a call would not use is an error (#281). `input_node2` needs
`EPSGbilateral`, or `dt_inh` / `inh` in `coincidence_window` and
`spike_probability`, whose pair it splits over two sites. With `events=`, which
bring their own compartments, it raises too, unless the criterion of
`coincident_threshold` or its curve is a `Relative` one, whose reference spike
is measured with the pair. `dt_inh` and `inh` run
that pair in place of `stim`, so any `stim` but `"EPSGpair"`, the default,
raises with them.

## Fast mode: the 45-compartment right-hand side in Rust

`multi._rhs` spends nearly all of its time in numpy's per-call overhead on
45-element arrays, and the 45-compartment runs are where the scripts spend
their time. `rust/` ports that one function to Rust. scipy's BDF solver, the
breakpoints, the events and the pre-stimulus cache are unchanged; the solver
just calls a compiled right-hand side.

```bash
uv sync --extra fast        # builds rust/ with maturin; needs cargo (rustup.rs)
uv sync                     # numpy only: no Rust toolchain needed
```

**Without cargo.** Each release carries prebuilt `msoaxon-core` wheels (Linux
x86_64 and aarch64, macOS arm64 and x86_64, Windows x86_64; one wheel per
platform covers Python 3.11 and later). A wheel works only with the msoaxon of
the same version, so check out the release's tag too. Up to 1.14.0 the package
was called `msoaxon-fast` and its files `msoaxon_fast-*`; later releases need
`msoaxon-core` and `msoaxon_core-*` here. In an empty folder:

```bash
git clone --branch v1.14.0 https://github.com/JJBalisan/msoaxon
cd msoaxon
gh release download v1.14.0 -p 'msoaxon_fast-*' -D wheels   # or save them from the release page
uv sync
uv pip install --no-index --find-links wheels msoaxon-fast
```

`uv run` leaves the wheel in place; a later plain `uv sync` removes it again
(use `uv sync --inexact`). `main` is ahead of the last release and its version
ends in `.dev0`: no wheel fits it, so it needs cargo for the fast mode. With a
wheel of another version, or only the old `msoaxon-fast`, msoaxon warns on
import and runs in exact mode, as without the wheel (#325, #321). The path source stays for development: it is what
`uv sync --extra fast` builds when you change `rust/`.

**From source packages (prepared for 2.0.0).** `uv build --sdist` and `uv build
--sdist rust` make `msoaxon-X.Y.Z.tar.gz` and `msoaxon_core-X.Y.Z.tar.gz`.
Installing both compiles the crate, for a platform without a wheel; it needs
cargo, and rustup fetches the compiler pinned in `rust-toolchain.toml`. The
`sdist` job of `wheels.yml` builds and installs them on Python 3.11 and 3.14,
and runs msoaxon's tests from its unpacked package on 3.14.
msoaxon's holds the package, `tests/` and `scripts/`, not the MATLAB files, the
prototypes or the workflows. Tests marked `repository` need such files, or the
git history, and skip there. The same job builds msoaxon's own wheel from its
source package. A `v*` tag attaches all eight files (the five wheels, the two
source packages and that wheel) to the draft release of the tag
(`.github/release_files.py` first checks that they are whole, are the tag's and
are what their metadata says).

**On PyPI (prepared, not yet enabled).** Two jobs of `wheels.yml` upload after a
`v*` tag has built and released the files, by trusted publishing (no token is
stored): `pypi-core` the crate (five wheels and its source package), then
`pypi` msoaxon (its wheel and source package). A job `preflight` first checks
both packages whole (the five platforms, the version inside each file, msoaxon
requiring `msoaxon-core==` this very version, `twine check --strict`) and hashes the
files; both uploads use exactly those files. Each upload uses a GitHub environment of
its own and waits there for the maintainer's approval; PyPI allows one pending
publisher for each combination of repository, workflow and environment, so two
projects need two environments. Both are skipped until the repository variable
`PUBLISH_PYPI` is `true`, so nothing reaches PyPI before that. Once the crate
is there, `uv sync --extra fast` resolves the wheel from the index and needs
neither cargo nor a download; `[tool.uv.sources]` stays for development only
(it makes uv build `rust/` instead of using the index).

The crate was called `msoaxon-fast` up to 1.14.0. `preflight` uploads nothing
under that name (`CRATE_PACKAGE` in `wheels.yml` is the name). It also fails,
before any approval is asked for, unless msoaxon's `fast` extra demands
`msoaxon-core==X.Y.Z` with the version of the release.

Before the first upload, once (no job of the repository can do this):

1. Settings > Environments > New environment, twice: `pypi-core` and `pypi`.
   In each: Required reviewers: the repository's owner, alone (the
   first step fails for any other or any second reviewer; leave "Prevent
   self-review" off if the owner pushes the tag); untick "Allow
   administrators to bypass configured protection rules"; Deployment branches
   and tags: Selected, with the tag rule `v*`. The first step of each job reads
   these and fails unless that one reviewer is required and administrators
   cannot bypass it, but only after GitHub has created a missing environment
   *without* protection, so create them first.
2. On pypi.org (Your account > Publishing > Add a new pending publisher), one
   for each project, GitHub tab: owner `JJBalisan`, repository `msoaxon`,
   workflow `wheels.yml`; project `msoaxon-core` with environment `pypi-core`,
   project `msoaxon` with environment `pypi`.
3. Only then set the variable: `gh variable set PUBLISH_PYPI --body true` (or
   Settings > Secrets and variables > Actions > Variables). Delete it to stop
   uploads again.
4. The next `v*` tag builds, attaches to the draft release, and asks for the
   approval of `pypi-core`, then of `pypi`.

A file on PyPI is final: PyPI never accepts the same file name twice. If an
upload stops half way (say after the crate's wheels, before its source package),
use "Re-run failed jobs" on the run of the tag, and approve again. Each upload
job first asks PyPI which of its files exist: it leaves out a file whose
SHA-256 is the same, uploads the rest, and fails if a file on PyPI differs
(that is a different build under the same name; it cannot be replaced: yank the
version on PyPI and release the next one). If `pypi-core` is done and `pypi`
failed, re-running the failed jobs runs only `pypi`. PyPI's list of files can
lag behind an upload for some minutes. A retry in that time may offer a file
that is there already; PyPI refuses it, the job fails and nothing is harmed:
wait 15 minutes and re-run the failed jobs again.

`MSOAXON_MODE` picks the right-hand side for the new API, which takes no `mode`
(API7 (a)): `MSOAXON_MODE=exact` runs
`coincidence.coincident_threshold(msoaxon.Multi(), 0.1)` on the reference.
`mso_axon(..., mode=...)` and `two_cpt(..., mode=...)` keep the argument, and
so do the deprecated old names until 2.0.0 (`coincidence.threshold("multi",
0.1, model_kw={"mode": "exact"})`). Both models take the same modes
(#108): `two._rhs` is ported too (`rust/msoaxon-engine/src/two.rs`), and
the table below holds for it with `two._rhs` in place of `multi._rhs`.

| `mode` | Right-hand side |
|---|---|
| `"exact"` | `multi._rhs`, the numpy reference |
| `"fast"` | the Rust port under scipy's BDF; warns and runs `"exact"` if the extension is missing or of another version |
| `"native"` | the Rust port under a Rust BDF integrator (see below); warns and runs `"exact"` if the extension is missing or of another version |
| `None` (default) | `MSOAXON_MODE` if set (`exact`, `fast` or `native`), else `"native"` when the extension is installed and of msoaxon's own version, else `"exact"` (silently; importing msoaxon warned if the versions differ) |

`MSOAXON_MODE=exact uv run scripts/...` runs a whole script on the reference,
worker processes included (pools hand their workers the parent's setting).

**Drift.** The port keeps numpy's floating-point evaluation order expression for
expression (`m**4` is `powf(4.0)`, not `powi`; `np.interp`'s fused multiply-add
on arm64 is reproduced). On darwin-arm64, where numpy and Rust call the same
libm, it is bit-identical to `multi._rhs`, and so are whole runs, thresholds and
windows. Elsewhere it agrees to the golden tolerance ("Agreement contract").
The first fast run in each process checks both ports, `multi._rhs` against
`MultiRhs` and `two._rhs` against `TwoCptRhs`, on 24 fixed states each (about
10 ms; `_fast.self_check`) and issues a `msoaxon.DriftWarning` saying, per
port, whether it was bit-identical on this machine.
Silence it with

```python
import warnings

import msoaxon

warnings.filterwarnings("ignore", category=msoaxon.DriftWarning)
```

or pass `mode="exact"` to use the reference. Everything `multi._rhs` handles is
ported: every stimulus (Synaptic, SynapticPair and Events included), the
lumped chain and `with_dendrites()` trees, `membrane()` overrides and every model type, so
`mode="fast"` never falls back to `"exact"` for a configuration.

`two._rhs` is ported the same way, every stimulus and every `get_params` knob.
The quirks `TwoCpt.m` settles in its parameters (`'Active-sodium'`, the frozen
KLT inactivation `z`) reach Rust as the resolved values, and `TwoCptODE.m`'s
soma driving force for input into the axon is kept in the equations. Since
`two._rhs` runs on numpy scalars, two of numpy's scalar paths are reproduced:
`x ** 2` is libm `pow` (numpy's arrays use `x * x`; they differ in the last bit
now and then), and `i[soma].sum()` is numpy's pairwise sum. Whole fast runs are
bit-identical to `"exact"` on darwin-arm64 here too. The self-check behind the
first DriftWarning samples this port as well as the 45-compartment one (three
configurations each), and the warning names the port that drifted (#168).

**Speed** (Apple M1 Max, Python 3.12, best of 3; the machine was busy, so read
the ratios rather than the seconds):

| | `"exact"` | `"fast"` | Speed-up |
|---|---|---|---|
| one right-hand side call (315 states) | 63.5 µs | 3.5 µs | 18× |
| one run (EPSG pair, 20 ms) | 0.42 s | 0.15 s | 2.8× |
| `coincidence.threshold("multi", 0.1)` | 3.16 s | 1.19 s | 2.7× |
| `coincidence.window("multi", 0.03, delay_tol=1e-3)` | 3.78 s | 1.41 s | 2.7× |
| `scripts/benchmark_search.py --check` (all 20 searches, both models) | 274 s | 124 s | 2.2× |

Every value above came out identical in both modes, and `benchmark_search.py
--check` reported the same values, run counts and 0 mismatches in each. The rest
of a run is scipy's own Python (step control, the sparse finite-difference
Jacobian, LU), which caps the gain near 3×; these numbers predate the
two-compartment port (#108, timings under "Native mode").

`tests/test_fast.py` compares the two right-hand sides on sampled states across
every covered configuration (to 1e-12 relative, and bit for bit on
darwin-arm64), and `tests/test_golden.py` runs every multi-compartment trace in
every mode. CI runs the suite without the extension (the fallback) on Linux,
Windows and macOS, and with it, where the default is `"native"`, on the same
three and linux-aarch64 (`pytest-fast`), which also prints the self-check. A
pull request runs on the Macs only if it changes the crate, the locked
dependencies or one of the few other files that `changes` in
`.github/workflows/test.yml` lists; main's own runs always include them.

### Native mode: the BDF integrator in Rust

`mode="native"` (or `MSOAXON_MODE=native`) takes the rest of the time loop out
of Python: the same Rust right-hand side, integrated by a Rust BDF solver
([diffsol](https://github.com/martinjrobins/diffsol) 0.18.0, pure Rust, no
SUNDIALS or SuiteSparse) instead of scipy's. It is the default whenever the
extension is installed (#106); `mode="fast"` keeps scipy's BDF over the same
right-hand side and `mode="exact"` the numpy reference, by argument or
`MSOAXON_MODE`. A diffsol failure raises `RuntimeError("integration failed on
[a, b]: diffsol: ...")`, as scipy's does. diffsol gives up on the 51st Newton
failure of a whole solve, which a long run can reach although every step
recovers (#245), so native applies that limit to each step instead.

What runs where: `mso_axon` still splits the run at the stimulus breakpoints
and builds the two event closures; `_solve.integrate` hands every segment after
the cached prefix to `_fast.Native.run_segments`, one call to
`msoaxon_core.Integrator.run_segments` (`rust/msoaxon-engine/src/integrate.rs`).
Rust then runs the segment loop: each segment from the last state of the one
before, every step, Newton iteration, Jacobian, LU and event test, until
`t_end` (exactly) or an event, and returns the whole trajectory at once: the
start, every accepted step, and the end or the event. The pre-stimulus prefix
comes from Rust's own cache (`msoaxon_core.Integrator.quiet_prefix`,
`rust/msoaxon-engine/src/quiet.rs`): 64 prefixes, oldest dropped first, keyed as
`_solve._QUIET_CACHE` is, mode included, with the key pickled and the floats
compared by their bits. The dict keeps its own 64 for fast and exact mode, so a
process that mixes modes holds up to 128. `_solve.quiet_cache_len()` and
`_solve.clear_quiet_cache()` cover both caches. The searches' yes/no runs
(`_dispatch.spikes`, `response`) go one step further: Rust reads the run as
`_solve.spike_decision` does (`Integrator.decide_segments`) and returns only
(spiked, peak, t_last), so no trajectory crosses the binding. The EPSG-pair
searches of `coincidence.coincident_threshold` (and
`coincident_threshold_curve`) go further still: their runs differ only in the
amplitude, so Python sets up one run (`_dispatch.search`) and Rust runs the
whole search (`Integrator.smallest_crossing`), setting each probe's amplitude
on the same right-hand side, with the values of `_bisect.smallest_crossing`
over `response` to the bit; `threshold.halving_threshold`'s halving searches
(`Integrator.halving`) and `somatic.rheobase_current`'s step search likewise.
`resonance`'s sine and EPSG-train thresholds run there too, but with another
search, `_bisect.lowest_crossing` (the same method with `scan=True`), because a
train can fire in several ranges of the amplitude (see "Resonance").
`coincidence.coincidence_window`'s delay search is run the same way
(`Integrator.delay_crossing`): each probe moves the pair's second EPSG and
rebuilds the run's edges and settled stop as Python would, and
`spike_probability`'s pair trials run 16 to a call (`Integrator.pair_trials`),
each moving both onsets and solving its own quiet prefix. An event-driven
search (`events=`, `coincidence_window_edges`, `lowest_threshold`) still probes
from Python, except a `coincident_threshold` over a `synaptic.PairSource` (as
`prepulse_coincident_thresholds` runs): Rust holds its pre-pulses and IPSG at
their peaks while each probe sets the pair's (`Integrator.hold_events`).
`coincidence.spiking_trials`' trials run in Rust a task at a time
(`Integrator.event_trials`): each sets its event list on one run and rebuilds
the edges, quiet prefix and settled stop as Python would.
`initiation.spike_sites`, which reads where each spike started from a run's
traces, runs in Rust too (`find_spikes`), with Python's spikes to the bit where
scipy's spline is the crate's (Windows and Linux on x86_64), and so does
`coincidence.threshold_curve_width` (`half_width`, numpy's width or
error) for a float margin and one-dimensional curves; any other input stays in
numpy. The integrator is built once per right-hand side and reused for every
segment of the run.

**Agreement.** Native's steps are diffsol's, not scipy's, so it is not bit for
bit any other mode. It is judged as the contract says: `tests/test_golden.py`
runs every multi case in native too, dendrite trees included, and
`uv run scripts/benchmark_search.py --check` flips 0 spike decisions. The first
native run in a process issues its own `msoaxon.DriftWarning` saying so.

**Jacobian.** diffsol is given the pattern explicitly, not left to detect it:
`core::tree_jac_sparsity` of the run's own morphology (the Rust twin of
`multi._tree_jac_sparsity`; every stimulus couples a compartment only to
itself). The Jacobian is filled analytically (`MultiRhs::jacobian`, the exact
partial derivatives of the right-hand side on that pattern, cross-checked in
cargo against central and forward differences); diffsol's matrix-free `J v`
products stay forward differences on two right-hand-side calls (step
`1e-7 (1 + max |x|)`).

**Newton solve.** The Newton matrix I - cJ has a fixed shape (each gate
couples only to itself and its own compartment's voltage; the voltage block is
a tree), so it is solved directly on that structure: every gate is eliminated
into its compartment's diagonal, then the tree is solved leaves to root, in
O(n) with no ordering or symbolic step. A linearisation whose pattern is not
exactly that, or whose tree pivot falls under 1e-3 of its diagonal, goes to
faer's sparse LU instead (`MSOAXON_NATIVE_LOG_FALLBACK=1` logs each one; none
occurs on the golden cases or the benchmark).

**max_step.** diffsol has no step cap, so `max_step` is emulated: before every
step the controller's growth bounds are narrowed so that no step is proposed
past the cap, and should one still be longer the integrator's stop time is
moved to one `max_step` ahead. That includes a segment's first step, whose
length diffsol's initial-step heuristic picks, so a small cap can be shorter
than it (the heuristic picks about 1e-4 ms from `two_cpt`'s exact rest). Only
the step length is bounded; the tolerances are never changed.

**Events.** `spike_event` and `settled_event` carry a `spec` the native segment
reads; Rust evaluates the same functions as root functions, stops on a rising
crossing only (solve_ivp's `direction = 1`) and returns the state interpolated
at the root, which lies inside the last accepted step (that step's end is not
output, as in solve_ivp). The settled stop keeps the strict "every dV < 0",
and asks that axon − soma does not grow (#279) and that every voltage is below
−50 mV (#293).
With no input it can therefore fire right at `t_off` in a run that scipy
integrated to `t_end`: the same answer, an earlier stop.

`"Events"` runs under native like every other stimulus: its event table goes
to Rust whole and each event is evaluated at its own compartment, so the
Jacobian pattern above is unchanged.

**The two-compartment model** (#108) runs under the same integrator
(`integrate::Model`, implemented by `MultiRhs` and `TwoCptRhs`): its 11 states
have an analytic Jacobian on a fixed pattern (`two::jac_sparsity`; both
voltages couple, since an input into the axon is driven by the soma voltage)
and the Newton matrix goes to faer's sparse LU, the tree solver's shape being
the 45-compartment model's. `two_cpt` used to integrate at `TwoCpt.m`'s
`RTOL = ATOL = 1e-6`, where native and exact differed by about the golden
tolerance (rtol 1e-4 / atol 5e-3 mV) at one point on an upstroke, and which runs
crossed it depended on the platform: a synaptic input was at 0.99 of it on
darwin-arm64 and 1.09 on Linux x86-64. At 1e-8, as for the 45-compartment model,
every run in `tests/test_fast.py` is at 0.59 of it or under on darwin-arm64, and
native is the default, also as for that model.

The numbers published here are native mode's. Native is held to the golden
traces, and at the printed precision exact mode can differ from these numbers
in the last digit. Windows move by up to 0.3 µs, which is enough to change how
they round: exact and native give 199.05 and 199.07 µs for the 3% window, 167.38 and
167.24 for `GOLDWYN_2019`'s (167.2 at rtol 1e-10 with both searches at 1e-6) and 215.26 and 215.53 for the
Myoga EPSG at the 50% criterion. `GOLDWYN_2019`'s rheobase is 2069.6 and 2069.4
pA, a sine `BinarySearch.m` point two search steps apart is 11559.4 and 11563.1
pA, and the passive-step peak (`passive_step`'s default −2 pA step) is 4.8690
and 4.8711 MΩ; both give 4.8697 at rtol 1e-10, so only its first three digits
are settled. The tighter tolerance also corrected the passive-step `tau`, in
both modes: on a grid of 20001 points it is 0.1137 ms at 1e-6 and 0.1197 at
1e-8 and 1e-10, and on `passive_step`'s default grid 0.1135, 0.1187 and
0.1189.

The golden tolerance holds for the golden runs, not for every input. In a random
sweep of 400 runs over stimuli, nodes and knobs (`scripts/random_sweep.py`), 4 of
the 364 from a stable rest went past it at a sample point, by at most 2.9 times,
and none failed in either mode. All 4 are of the 2-compartment model, and at a
solver tolerance of 1e-12 the two modes agree on them to under 0.1 times it.

An unstable rest is where the two modes part. With `active-full`, only node 45
has a positive leading eigenvalue at −68 mV (0.08 /ms). More nodes join as the
rest rises: from node 17, with gaps, at −65 mV, from node 7 at −62 mV and from
node 6 at −60 and −58 mV (1.7 /ms at node 6, 38 at node 13, 57 at node 45). Nodes
3 and 5 stay stable at all of these and at −50 mV; node 4 does not, at −55 mV
(1.4 /ms) and −50 mV (3.9 /ms). Stable rests lead with a slow mode at −0.0028 to
−0.0033 /ms, and the least unstable rest found, node 32 at −65 mV, at +0.0088 /ms.
Exact mode starts exactly on that fixed
point and can hold it, and native falls off it, sometimes before any input
arrives: with no input at node 13 at −58 mV, exact stays at −58 mV, while
native can fall off it: on Windows it is at −71.7 mV by 15 ms, on Linux it
stays, and a 100 nS EPSG at node 9 at −50 mV peaks at 45.1 mV in exact mode
and never rises in native. Neither is a resting cell's response, so
`two_cpt` issues `UnstableRestWarning` in every mode, as `multi.membrane` does
for a rest it rebalances. A function that takes a `Two` warns for each of its
runs, and one that takes a `Multi` once a call, at the line that calls it. The
check is a Jacobian by central differences, cached by the parameters' values.
Searches that run in a worker pool warn in the
workers; `process_pool` hands them the filters for msoaxon's warnings that are
set when the pool is made, so `warnings.simplefilter("ignore",
msoaxon.UnstableRestWarning)` before it silences them too.

Speed of the 20 searches of `scripts/benchmark_search.py` (one pass at rel_tol
1e-4, the reference not recomputed; Apple M1 Max, Python 3.13, with other work
running at a load average of 20 to 46, so compare within the table):

| | 2-CPT runs (128) | 45-CPT runs (173) | all searches |
|---|---|---|---|
| default, or `MSOAXON_MODE=native` | 0.09 s | 1.38 s | 1.47 s |
| `MSOAXON_MODE=fast` | 3.57 s | 15.67 s | 19.24 s |
| `MSOAXON_MODE=exact` | 5.80 s | 40.29 s | 46.09 s |

Native takes the two-compartment runs from 5.80 s to 0.09 s. `--check` finds no
search decision that the settled stop changes.

## Port contract

[Issue #28](https://github.com/JJBalisan/msoaxon/issues/28) ports msoaxon to
a Rust crate (plan: `docs/design/rust-port.md`; decisions:
`docs/design/rust-port-decisions.md`). The crate is the primary interface
and Python is a front end over it (A2); `mode="exact"`, the numpy and scipy
code, stays the reference until 2.0.0 removes it with the old API names
(A3, D3a, N1a).

**Layout.** `rust/msoaxon-engine` holds the models and everything that runs
them, with no pyo3 (`cargo tree -p msoaxon-engine` shows none): both
right-hand sides and their analytic Jacobians (`core.rs`, `two.rs`), the
BDF integrator and the whole-run driver (`integrate.rs`), the segment rules
(`segments.rs`: breakpoints, input end, the quiet-prefix test), the
quiet-prefix cache (`quiet.rs`), the searches (`searches.rs`: the
predictive and halving searches behind `coincident_threshold`,
`rheobase_current`, `halving_threshold` and the resonance thresholds), the
not-a-knot spline of `ap_amplitude` (`spline.rs`), `find_spikes`
(`initiation.rs`), `half_width` (`half_width.rs`) and the constants Python
and Rust share (`consts.rs`). `rust/src/lib.rs` is the PyO3 binding,
`msoaxon_core`, built by maturin as the `fast` extra. What stays in Python
by decision: plotting, the builders (`multi.membrane`, `two.get_params`,
`synaptic`), the scripts (A7, D5); the Synaptic tables and every seed,
drawn in Python and passed to the crate as inputs (A6); `measure`, which
only reads finished runs (row 13, dropped); and the event-source searches
`lowest_threshold` and `coincidence_window_edges`, whose probes call a
Python callable (row 10b, skipped).

**Parity.** Native mode, the crate, is held to the reference by the checks
P1-P9 (`docs/design/rust-port.md`, section 3), with the tolerances JJ
approved (D8). `scripts/parity.py` writes the reference fixtures with their
provenance; only the `parity fixtures` workflow on `ubuntu-24.04` generates
the committed `tests/parity_fixtures.json` (Q4), and `tests/test_parity.py`
checks native against them (`uv sync --extra fast`, then `uv run pytest
tests/test_parity.py -n 0 -rxXs`). Two checks tighten
the solver to rtol = atol 1e-11, where both modes agree (JJ, 7 Dec 2026): P2
for the two-compartment model only (the 45-compartment one stays at 1e-8),
and P3f for the 45-compartment passive step (`Multi(tol=1e-11)`). P3g's
reference is `scripts/publish_tables.py`'s native run.

**Survive any integrator** (Python against Python): `tests/test_settled.py`
(`_dv` against `_rhs`, bit for bit), the step-time prefix checks in
`tests/test_analysis.py` and `tests/test_coverage.py` (events must never
alter the steps), the default-membrane check in `tests/test_somatic.py`,
and `tests/test_solve.py`.

**Can flip with another step sequence** (JJ decides, nobody loosens; A9):
the 28 jpg-grid halvings in `tests/test_coverage.py`, the sine search's
one-flip budget in `tests/test_analysis.py` (rel 2e-4) and
`tests/test_scripts.py` (rel 1e-3, one step of its rounding to 10), and
the somatic table in `tests/test_somatic.py`. The four-digit
`passive_step` pins in `tests/test_measure.py` and `tests/test_analysis.py`
run `mode="exact"`: their response is a microvolt difference of two runs,
and native's steps move `rin_peak` by about 1e-3, past those digits but not
the published ones.

**Retire or move** with the exact paths (D3a): the bitwise tests in
`tests/test_fast.py` compare the Rust right-hand sides with the numpy ones
through scipy, so they become a right-hand-side-only comparison;
`tests/test_golden.py`'s exact `t_last ==` holds because native lands on
`t_end`.

**The small reference** (`tests/reference/`, JJ, 17 Dec 2026) stays when the
exact paths go: both models' equations in numpy and a short scipy loop, for the
tests alone. `tests/test_reference.py` compares native mode with it: rates,
rests, leaks and eigenvalues to the last bit, runs and thresholds within the
tolerances above. A new model setting is written in both; a test names any
setting that the reference lacks. On Linux x86_64 the bitwise tests need
numpy's AVX-512 functions off (the test file says how).

**Reproduced from Python, to the bit where it is tested:** the not-a-knot
`CubicSpline` of `spike_amplitude` (scipy's `dgtsv` slopes and libm `pow`
copied; bit-equal on linux x86_64 from four points up); `breakpoints()`,
`input_end()` and `pre_stimulus_is_quiet()` per stimulus
(`tests/test_segments.py`, P5); `interp_g` as `np.interp` with left = right = 0
and `epsg_unitary`'s `-0.0` before onset; `matlab_round`; the probe sequences
of `_bisect`'s searches (P7). Events stop on a rising root inside the last
accepted step, as solve_ivp's do; `settled_event` jumps from -1 to +1, and the
spike decision tells the stops apart by the final state, at `0.75 * factor`.

**Scope:** the Synaptic tables come from numpy's PCG64 and `np.convolve`,
whose streams are not stable across releases, so the crate takes the table
as an input. `uv.lock` pins two dependency sets (numpy 2.4.6 / scipy 1.17.1
below Python 3.12, 2.5.3 / 1.18.1 above), so "the Python reference" is
itself two.

## Validation

There is no MATLAB here, so nothing was compared run-for-run. What was checked:

- **Constants:** `Area.mat`, `Fractions.mat` and `Coupling.mat` match the Python
  values to 1e-12 (`tests/`).
- **Rest:** with no input the 2-CPT model stays at `v0` to 1e-6 mV, at a stable
  rest (see "The two-compartment model" under "Native mode" for an unstable
  one). The 45-CPT
  model's far axon (compartment 45) settles about 0.9 mV away from it, the soma under 0.3 mV. The same happens in MATLAB, since
  `msoAxon.m` starts from rounded gating values and doesn't subtract resting
  currents.
- **EPSGpair thresholds vs `EPSGpair_Thresholds*.jpg`:** every plotted value is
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
- **Not validated numerically:** `step`, `ramp`, `ramp2`, `sine`, `EPSG`, and
  the synaptic inputs. Every stimulus, graph type and threshold sweep runs, and
  the traces look physiologically sensible, but there's no reference output to
  compare against.

## Deliberate differences

Where the port departs from the MATLAB, and why. Now that the Python is the
reference these are history; they are not reverted.

- **Solver:** `ode15s` → scipy `solve_ivp(method="BDF")` with the same
  tolerances, except that the 2-CPT model's 1e-6 became 1e-8 in #108 (2-CPT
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
- **EPSGpair threshold x-axis** shows the delay between the two EPSGs, like the
  jpgs do, rather than the second EPSG's absolute time (`5 + (i-1)/25`) that
  `Making_Threshold_graphs.m` plots.
- **Thresholds and coincidence windows** come from the predictive search in
  `msoaxon/_bisect.py`, not a MATLAB-style bisection. Full reruns against plain
  bisection move windows by under 0.4 µs and thresholds by under 1e-4
  (relative); one rounded value changed (`GOLDWYN_2019`, Myoga EPSG: 183 → 182
  µs).
  These values are the reference. Single runs never depended on the search.
  Rheobase has used it since issue #19: the multi and two step responses rise
  smoothly through 10 mV like the EPSG pairs, so it takes 10–11 runs instead of
  15 and moves by under 5e-5 (relative); with KLT blocked the response is all or
  none and the search makes bisection's runs, to the same value.
- **Settled stop, off:** until #363, searches ended a non-spiking run once the
  input was over, every voltage fell and was below −50 mV, and axon − soma was
  small and did not grow. That is a heuristic, and near an unstable rest it is
  wrong: a cell can hesitate for milliseconds and then fire. In 2,128 cases
  built to have a spike after the input, it stopped 785 before the spike. One
  threshold came out 4% too high, another six times too high. Other rules on
  the voltages and the gates still failed in 675 or more; rules that wait
  longer failed in 22 to 643, the best of them at almost the cost of no stop.
  Now every run that does not spike goes on to its end. For
  `Multi(membrane={"rebalance_rest": True})` (45 compartments) and `Two()` (two)
  that takes 0 to 2% more solver steps for a train or sine threshold, 3 to 4%
  (45 compartments) and 22 to 24% (two) for a pair threshold or a window, and
  14% and 4% for a rheobase, without the 5 ms before the input (25 ms at most
  for a pair, a window or a rheobase).
  The stop is still there (`STOP_WHEN_SETTLED` in `msoaxon/_dispatch.py`), for
  `scripts/benchmark_search.py` to compare.
- **`fitExp.m`** was not ported and won't be. It contains an unresolved merge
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
  `two.py` uses the 45-compartment model's 1e-8. At 1e-6 native and exact differ
  by about the golden tolerance, which of them crosses it depends on the
  platform, and the passive-step `tau` is 5% off (see "The two-compartment model"
  under "Native mode").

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
- `TwoCpt.m` has calibrated axonal Na (`gNa2`) only for nodes 3 (119) and 5
  (25.5). Every other node gets the placeholder 140, so 2-CPT runs at those
  nodes use an uncalibrated value. `two_cpt(..., gNa2=...)`
  replaces it. The calibration also looks to be for −68 mV, where 118 nS
  reproduces the 45-compartment threshold at node 3 (`TwoCpt.m` doesn't say how it
  got 119). At −58 mV the model recalibrates its other conductances but keeps 119
  nS, as `GOLDWYN_2019` does: its threshold is 28.5 nS against the rebalanced
  45-compartment model's 66.6 nS, which about 63 nS would match. That is threshold
  only, and the two −58 mV cells differ for other reasons too (see "Somatic
  spike"), so it stays at 119 nS.

  **Decision (#163, decided 30 Nov 2026).** Of #163's three options, the one
  chosen is a helper that calibrates `gNa2` to a target threshold for any `v0`
  and node, which also covers the nodes on the placeholder 140 nS. Keeping
  119 nS as the answer and adding a calibrated value for −58 mV only were not
  chosen. No default moves: `gNa2` stays 119 nS at node 3, 25.5 at node 5 and
  140 elsewhere, at every `v0`. `GOLDWYN_2019`, which also runs at −58 mV,
  keeps 119 nS too (JJ, 6 Dec 2026): it reproduces `TwoCpt.m` as published.
  See the note beside `GOLDWYN_2019` under "Lineage".

  The helper is `coincidence.calibrated_gna2(target, Two(v0, node))`. It
  finds the `gNa2` at which the two-compartment pair threshold at delay 0
  (`coincidence.coincident_threshold(Two(v0, node), 0.0)`) equals `target`. The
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
  log-log (#84's row misses by 1.6e-5 at most, at 1e-4). `delay=` passes
  through. The cell's `v0`, `node` and `model_type` are fields of `Two`; its
  `params` may hold any other option of `two.get_params` (`r1`, `tau_est`,
  `gC`, ...) but `gNa2`. It sets nothing: pass the result as
  `Two(params={"gNa2": ...})` or `two_cpt(..., gNa2=)`. The target is usually
  the 45-compartment model's threshold in the same configuration:

  ```python
  from msoaxon import Multi, Two, coincidence

  cell = Multi(v0=-58.0, membrane={"rebalance_rest": True})
  target = coincidence.coincident_threshold(cell, 0.0)
  coincidence.calibrated_gna2(target, Two(v0=-58.0)).gNa2  # 62.76
  ```

  The table is native mode, the default with the extension (targets and
  calibration both). `mode="exact"` gives the same values to the digits shown
  except at node 4, 78.93 nS against exact's 78.91: a gap of 2.5e-4
  relative, larger than the default `rel_tol` of 1e-4, which bounds the
  search within one mode, not the agreement between modes.

  | Node | `v0` | Target (45-compartment) | Calibrated `gNa2` | Lookup's `gNa2` |
  |---|---|---|---|---|
  | 3 | −68 mV | 48.008 nS (default membrane) | 117.64 nS | 119 |
  | 3 | −58 mV | 66.592 nS (`rebalance_rest=True`) | 62.76 nS | 119 |
  | 4 | −68 mV | 48.008 nS (node 3's) | 78.93 nS | 140 (placeholder) |
  | 5 | −68 mV | 48.008 nS (node 3's) | 20.93 nS | 25.5 |

  At the default `rel_tol` (1e-4) the threshold at the value returned is
  within 0.002% of the target here; `tests/test_gna2_calibration.py` checks
  the first two rows to 0.1 nS of #163's 117.6 and 62.8 nS and the threshold
  to 0.1% (the −58 mV row is slow-marked). Rows 4 and 5 use node 3's target
  only to show the spread: the 45-compartment threshold is read at node 3
  (the AIS), so matching it at another node is a choice of what to match, not
  a calibration of that node. Each call is up to `samples` threshold searches
  and then about ten more, a few seconds in native mode. `UnstableRestWarning`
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
  both models for the same reason.

## Comparison with the literature

`uv run scripts/coincidence_window.py` reproduces the numbers below;
`figures/coincidence/` gets the plot and a JSON of every curve.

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
on this page, are that model at those targets, not Goldwyn's model (#162). What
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
`TwoCpt.m` as published (JJ, 6 Dec 2026, #163). It is not calibrated there:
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
| `gh` | fixed maximal h conductance [nS] of both compartments together, in place of the one `h1` and `h2` give (passing both is an error), split between them as that is; default `None`. Its resting current is subtracted and the leak keeps its value, so rest stays at v0 and the resting conductance does not stay at the calibrated total (#246) | ≥ 0 |
| `soma_na_vhalf`, `axon_na_vhalf` | Na inactivation midpoint [mV] (default −62.5); see "Somatic spike" | finite |
| `klt_to_leak` | replace the soma's and the axon's KLT by a leak that keeps rest: `"chord"` adds the KLT conductance at rest, `"slope"` the slope of the model's own steady-state KLT current (z frozen at rest); `None` keeps KLT. Scaled by `klt1`, `klt2`. See "Resonance" and "Inhibition" | `None`, `"chord"`, `"slope"` |

They are validated before any run. The coupling plane of Goldwyn et al. 2019 is
a sweep of `couple12` and `couple21`; searches take them in the cell's
`params` (`coincident_threshold(Two(params={"couple12": 0.5}), 0.1)`). Jing et al.
2025 ([doi](https://doi.org/10.1007/s10827-025-00902-9)) connect their soma and
AIS by an axial conductance g_ax of 56.4 nS, which multiplies the voltage
difference as `gC` does here. On node 3's constants that is
`two_cpt(..., 3, "active-full", ..., gC=56.4)`.

`uv run scripts/coupling_plane.py` runs that sweep (#84);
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

**Published row (#84, decided 6 Dec 2026): g_Na re-referenced.** JJ's
decision: re-reference the axonal Na at each point the way Goldwyn et al. do,
with their literal reference input and `TwoCpt.m`'s cell.
`uv run scripts/coupling_plane_ref.py` (also run by `publish_tables.py`, as
`coupling_plane_ref`) does it:

- the reference input is Goldwyn et al.'s unitary EPSG, 125.25 (e^{−t/0.18} −
  e^{−t/0.1}) nS, whose peak is 26.70 nS; only the peak is taken, the
  kinetics are ours (`synaptic.EPSG_TAU`, the same 0.1 and 0.18 ms);
- the cell is the one above: `TwoCpt.m` at −68 mV, node 3's area ratio and
  channel fractions; only `couple12`, `couple21` and `gNa2` change;
- g_Na^ref is the `gNa2` at which a coincident pair of those EPSGs (delay 0)
  just reaches the 10 mV criterion (`coincidence.calibrated_gna2(26.70,
  Two(params=...))`, searched from 1 to 1e4 nS to 1e-4), so every point's
  pair threshold is the reference input; the row reports g_Na^ref and the 3%
  window at it, with the 30 mV spike-height check above;
- the 45-compartment model is placed by its window alone (201.1 µs).

Native mode, grid step 0.1, tolerances 1e-4, 2.1 s wall on 4 vCPUs
(provenance at "Provenance of the #84 row"). Each cell is g_Na^ref [nS] /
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
  search stops at 1e4 nS. The row above is native mode, where no point
  fails. `mode="exact"` failed at 8 of the 46 points with the bracket's
  upper end at 1e4 nS ((0.2, 0.1), (0.3, 0.3), (0.4, 0.1), (0.4, 0.4),
  (0.5, 0.5), (0.6, 0.1), (0.6, 0.3) and (0.6, 0.6)) and at 12 with it at
  2e4 nS: each time a run raised inside scipy's event location
  (`solve_ivp`'s root finding on its stop event: "f(a) and f(b) must have
  different signs"; scipy 1.18.1, Linux x86-64, 7 Dec 2026). Since #275
  no point fails in exact mode with the upper end at 1e4 nS. Node 3's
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
  delay, to 0.1 µs, for where that input stops spiking. Probability is 50%
  there. About 20 simulations per window, within 0.5 µs of the same search at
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
  `TwoCpt.m`, model EPSG, 3% margin, 200 trials per delay, native mode): 1%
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
  below); the published `dt_inh` table is there (#77). The targets:
  Myoga et al. 2014 found an AP half-width of 208 µs with inhibition 0.2 ms
  before the pair, and the optimum moved by −73 µs with inhibition leading by
  0.1 ms and by +41 µs with it lagging by 0.6 ms. Roberts et al. 2013
  ([doi](https://doi.org/10.1016/j.neuron.2013.04.022), dynamic clamp),
  Franken et al. 2015 ([doi](https://doi.org/10.1038/nn.3948), in vivo
  strychnine) and Casarez et al. 2026
  ([doi](https://doi.org/10.7554/eLife.111364), reviewed preprint) instead
  find that inhibition narrows the ITD function without shifting it. Myoga's
  model had no Kv1 history effect; both models here have KLT, so they can test
  which outcome follows.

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
- A fixed 20 or 30 mV criterion is out of reach for `GOLDWYN_2019` altogether.

The margin is the node's potential minus the soma's at the same instant
(`_dispatch.run_model`, `_solve`'s spike event), not each compartment's rise
above its own rest; the relative criteria below inherit it through
`axon_spike_height()`. The two readings agree while the compartments share a rest.
At a rebalanced rest other than −68 mV (`membrane(rebalance_rest=True)` with
another `v0`) the axon keeps `axon_rest`, so the margin includes the resting
offset between the two compartments (#135). On the −58 mV cell (#134's
measured rests) node 3 rests 0.170 mV below the soma, 1.7% of the 10 mV, and
node 45 rests 9.87 mV below it, so a spike recorded at node 45 has to rise
about 20 mV above that node's own rest to count. Removing node 3's offset from
the criterion (9.83 mV instead of 10) would lower the −58 mV rheobase by about
0.25% (5602 → 5588 pA at V½ −62.5) and 0.28% (6835 → 6816 pA at −77), native
mode, `rel_tol` 1e-4; the windows were not re-measured. The 45-compartment
−58 mV rows of the Na availability table ("Somatic spike" below) were measured
this way, with the offset in the margin, and every published number keeps it.
The default −68 mV cell, which starts flat and drifts about 0.9 mV, carries an
offset of the same kind; the soma-only rebalance did not change it.

A cell that does not start at rest can pass the criterion before its input
starts. Searches (thresholds, rheobase, curves, windows, resonance, the halving
search, and `axon_spike_height()`) look at that stretch, once for each first
onset they meet, and raise `_bisect.FiresWithoutInputError` if it holds a spike
(#280); they used to return a threshold for the cell as the spike left it.
Single runs and trials (`step_response`, `step_fires`, `spiking_trials`,
`spike_probability`) with a criterion in mV do not raise: `spiked` counts spikes
from the onset on, and `step_response`'s `peak` covers the whole run, so a peak
above the criterion with `spiked` False shows an early spike. With a `Relative`
criterion they first measure the spike height, a search, and that may raise.

The criterion is an option (issue #21). `coincidence.coincident_threshold`,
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
  on the upstroke, a little less efficiently. Counted through
  `_dispatch.run_model`, as `scripts/benchmark_search.py` counts (exact mode),
  the table's coincident threshold, 3% window and rheobase searches take 10 +
  14 + 10 = 34 → 12 + 11 + 12 = 35 simulations (45-compartment), 9 + 11 + 10 =
  30 → 14 + 12 + 13 = 39 (`TwoCpt.m`) and 12 + 11 + 8 = 31 → 12 + 12 + 8 = 32
  (`GOLDWYN_2019`) at 10 mV → 50%: 95 → 106 over the three models, 12% more.
  The spike height costs 9, 8 and 12 runs more, once per configuration.
  `tests/test_criterion.py` pins the two-compartment counts.

### Other benchmarks

Values are for the Python port.

| | Model | Literature |
|---|---|---|
| EPSP half-width at soma, an EPSG pair at half the coincident threshold | 521 µs (2-compartment: 528 µs) | 0.52–0.6 ms; PSP half-width 467 µs with the 0.3 ms EPSG (Myoga et al. 2014) |
| Spike initiation site | AIS (compartment 3) for an EPSG pair at 1.25–3× threshold; under sustained input 0–36% of spikes start at node 1 or 2 where 50 or more spikes fired, 8% at 350 Hz and the default `gE` (`initiation.py`, #80); default geometry, others under "Sweeps of the axon geometry" | AIS; 5–60% of spikes start at node 1 or 2 under sustained input (Lehnert 2014) |
| Input resistance, active, at rest | 2.4 MΩ steady, ~4.7 MΩ peak with the leak rebalanced at −68 mV (`rebalance_rest=True`, as in the dendrites table); 2.5 / 4.8 MΩ for the default membrane, whose soma is at −68.13 mV when the step starts, where the conductances differ a little (`measure.passive_step`, #68) | 5 MΩ (Lehnert's model); ~7 MΩ measured |
| Somatic spike, from inflection (100 ms step) | 7.4 / 13.3 / 18.0 mV at 1.5× / 2× / 3× rheobase | 17 ± 2 mV mature, 5–15 mV near threshold, graded |
| Subthreshold resonance: peak of the soma impedance, small rectified sine (`resonance.py`, #83) | 363 Hz, Q 2.79 (2-compartment: 355 Hz, Q 2.76) | 242 Hz, Q 1.88 (Mikiel-Hunter et al. 2016, [doi](https://doi.org/10.1371/journal.pcbi.1005166); their model at 35 °C, Q over the input resistance) |
| Spike resonance: sine frequency with the lowest firing threshold | 428 Hz (2-compartment: 429 Hz) | 285 Hz (same model) |
| EPSG-train threshold minimum: rate with the lowest threshold | 427 Hz (2-compartment: 419 Hz) | 317 Hz (same model, EPSC train) |

The initiation site is read from a finished run by `msoaxon.initiation`. It
cannot use a fraction of each compartment's own peak: the input enters at the
soma, so the EPSP half-rises before the AIS has fired (60 nS pair: soma 5.15 ms,
AIS 5.33 ms). Instead each spike gets the time of the steepest rise (peak dV/dt)
of every AIS and node compartment, taken just before the steepest rise of the
last node, and the site is the earliest. The slopes are those of a cubic spline
through the solver's samples, including samples outside the window. This makes
the site less sensitive to where the steps fall (#314). A compartment that rises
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
experiments (next section), the spike matches mature cells.

### Missing relative to current models

Each item has an issue (label `literature-2026-10`):

- glycinergic inhibition as a protocol: an IPSG event and a `dt_inh` axis on
  the window and the noisy trials exist, and the `dt_inh` table is published
  under "Inhibition: the IPSG and `dt_inh`" (#77); in vivo IPSG kinetics are
  still missing from the literature
- protocols on the event-list input (below): fibre counts, Poisson arrivals,
  pre-pulses, EPSC trains and a trial-based ITD sweep are built and reachable
  from the searches, and their four tables are published under "Events from
  the searches and the protocols" (#78)

Dendrites, listed here until October 2026, are in (see below), and so are
the M-type K current, off by default (#85, "Model descriptions"), the axon
geometry as parameters and its sweeps (`with_axon`, #81, "Axon geometry"),
the gate knobs for the frequency map and temperature as a parameter (#82:
`membrane`'s `ih_*`, `na_act_*`, `temperature`, `q10`, `q10_conductance`),
the initiation-site readout (#80, `msoaxon.initiation`, table above) and the
free two-compartment coupling (#84, see "Lineage").

### Somatic spike

`uv run scripts/somatic_spike.py` reproduces this; `figures/somatic/` gets the
traces and a JSON.

Scott et al. 2005 ([doi](https://doi.org/10.1523/JNEUROSCI.1016-05.2005)) evoked
spikes with 100 ms somatic current steps and measured amplitude from the
inflection point. Mature cells (≥P21) give **17 ± 2 mV**: 5–15 mV near
threshold, growing with the stimulus. Blocking Kv1 (KLT) with dendrotoxin in
P20–21 cells raised it **from 15 to 37 mV**.

`msoaxon/somatic.py` measures the model the same way. The inflection is the peak
of d²V/dt², placed between the solver's samples, after the first 0.15 ms of
charging: MSO neurons fire at step onset, while the membrane is still
charging at 50–80 mV/ms, so fixed dV/dt criteria pick up the charging rather
than the spike.

| Somatic spike amplitude | 1.5× rheobase | 2× | 3× |
|---|---|---|---|
| 45-compartment (`msoAxon.m`) | 7.4 mV | 13.3 mV | 18.0 mV |
| 45-compartment, KLT removed at soma + AIS, rest rebalanced (dendrotoxin) | 25.4 mV | 28.2 mV | 31.7 mV |
| 2-compartment (`TwoCpt.m`) | 6.3 mV | 12.9 mV | 17.4 mV |

- **The unmodified model already matches mature cells.** Lehnert et al. 2014
  report "∼10 mV" for their model too.
- **The KLT block reproduces the developmental mechanism:** the spike roughly
  doubles, and rheobase falls from 3784 to 200 pA. No tuning was needed.
- **Valid range: about 1.4× to 4.6× rheobase** (multi and two models, 10 mV
  criterion). `ap_amplitude` returns `distinct=True` there. Outside it the
  step still fires but `distinct` is `False`, and `amplitude`, `t_inflection`
  and `v_inflection` are `None` (`peak_above_rest` and `t_spike` stay valid, and
  so does `trace`, which is kept only with `with_trace=True`). The inflection is distinct when the d²V/dt² peak in the search window
  is the largest before the spike peak (so the takeoff was not left in the
  skipped charging window), is not at either end of the window, and is at least
  `somatic.D2_MIN` = 100 mV/ms². Below the range the soma is a smooth hump with
  no upstroke curvature (1.05× and 1.2× used to return 9–12 mV from a flat
  d²V/dt² ≈ 0 plateau). Above it the takeoff falls in the skipped window, and
  the old picker returned ≈0 mV from the upstroke next to the peak at 10×
  rheobase. The limits move with the membrane: with KLT removed every step from
  1.05× to 10× is distinct.
- **How stable the numbers are:** the start is placed between the solver's
  samples, so it still moves a little with them. Rerunning this table with
  `max_step` 3, 4, 6 and 7 µs instead of 5 moves its values by up to 0.0004 mV in
  native mode and 0.0001 mV in exact mode. Over every amplitude on this page,
  native, fast and exact mode at tolerances of 1e-8, 1e-9 and 1e-10 differ by up
  to 0.0017 mV. At much looser tolerances the start can come out before the
  search window; it is then the sharpest point of a 1 µs grid, as it was for
  every spike until #28's change. The soma rises by up to 0.5 mV per µs there:
  those values were up to 0.2 mV off, and one cell gave 25.8 or 26.1 mV
  depending on mode and tolerance (25.9 now). Before issue #56 the start was the
  argmax of d²V/dt² of the linearly interpolated trace, a comb with a tooth at
  every solver step, and moved by 0.6–1.9 mV. `tests/test_somatic.py` gives the
  points of the two control rows a tolerance of 0.06 mV, and the dendrotoxin
  row's 1.5× and 3× one of 0.1 mV.
- **Spikes driven by EPSG pairs** measure 9–11 mV at 2× threshold, against 8.5 ±
  1.3 mV in vivo (van der Heijden et al. 2013). Near threshold the EPSP and
  spike merge and the inflection is ambiguous.

`mso_axon(..., mem=membrane(v0, ...))` exposes the knobs used for the block:

- `soma_klt_scale` and `ais_klt_scale`
- `soma_na_vhalf`: Scott et al. 2010
  ([doi](https://doi.org/10.1523/JNEUROSCI.2385-09.2010)) measured −77 mV
  for somatic Na inactivation, with about 92% of channels inactivated at
  rest (−58 mV); the model uses −62.5. With the model's own slope (7.77 mV),
  `constants.hinf` gives:

  | Rest | V½ −62.5 (default) | V½ −77 (Scott 2010) |
  |---|---|---|
  | −68 mV (this model) | 33% inactivated | 76% |
  | −58 mV (Goldwyn 2019, Scott 2010) | 64% | 92% |

  So the two numbers reproduce the measurement only together, and the default
  rests with about 8× the available somatic Na that was measured. Whether that
  is a deliberate choice in Lehnert et al. 2014 is open. `two_cpt` has the same
  knob as `soma_na_vhalf` (and `axon_na_vhalf`), without a rebalance: it
  subtracts the resting currents, so rest holds at `v0`. Its somatic Na
  conductance stays calibrated at −62.5 mV, so a shift changes how many
  channels are available at rest, not how many there are.

  **The Scott 2010 setting (#79, decided 30 Nov 2026).**
  `constants.NA_VHALF_SCOTT_2010` (−77 mV, with the model's slope
  `constants.NA_H_SLOPE`, 7.77 mV) selects it through `soma_na_vhalf`; the
  presets `multi.SCOTT_2010_NA` (`soma_na_vhalf=-77, rebalance_rest=True`,
  for `membrane(v0, **multi.SCOTT_2010_NA)`) and `two.SCOTT_2010_NA`
  (`soma_na_vhalf=-77`, for `two_cpt(..., **two.SCOTT_2010_NA)`) are the
  same choice by name. The default stays `constants.NA_VHALF_DEFAULT`
  (−62.5 mV), so no published result moves; `tests/test_scott_na.py` checks
  that the default membrane and parameters are unchanged (a default
  `two_cpt` trace is bit-identical to an explicit −62.5) and that the setting
  rests about 92% inactivated at −58 mV in both models.

  **Published table (#79).** Rest {−68, −58} mV × somatic V½ {−62.5, −77} mV,
  both models, V½ at the soma only, native mode: `uv run
  scripts/na_availability.py --mode native`, 3.5 s wall on 4 vCPUs (commit,
  tree and every run's command under "Provenance of the #77, #78 and #79
  tables" below). It matches the earlier exact-mode run on 1.12.1 to the
  printed digit in every cell except the 2-compartment −58 mV, −77 mV
  rheobase (2034 against 2035 pA, within the 1e-4 search tolerance). The
  45-compartment cells use `membrane(rest, soma_na_vhalf=..., rebalance_rest=
  True)` throughout, so its default cell differs a little from the published
  `msoAxon.m` row (rheobase 3793 against 3784 pA, spike 7.2 / 13.1 / 17.9
  against 7.4 / 13.3 / 18.0 mV). The EPSP is one somatic EPSG of a quarter of
  that cell's coincident threshold; the window is at 3% above that threshold.
  The 45-compartment −58 mV rows are the soma-only rebalance of #128 (the
  script's `rebalance_rest=True` today; before it the whole cable moved to
  −58 mV, today's `axon_rest=-58`, and fired on its own, so those rows had no
  Rin).
  The −58 mV rows' spike margin is node 3 minus the soma, which includes node
  3's 0.17 mV resting offset below it (see "Spike criterion"; #135).

  | 45-compartment: rest, V½ | inactivated | rheobase | Rin | EPSP half-width | 3% window | somatic spike 1.5× / 2× / 3× |
  |---|---|---|---|---|---|---|
  | −68, −62.5 | 33% | 3793 pA | 2.43 MΩ | 572 µs | 200 µs | 7.2 / 13.1 / 17.9 mV |
  | −68, −77 | 76% | 4405 pA | 2.39 MΩ | 561 µs | 193 µs | no inflection (peak 23.8 / 30.1 / 38.9) |
  | −58, −62.5 | 64% | 5602 pA | 0.57 MΩ | 328 µs | 132 µs | no inflection (peak 15.8 / 21.0 / 29.2) |
  | −58, −77 | 92% | 6835 pA | 0.56 MΩ | 317 µs | 127 µs | no inflection (peak 15.0 / 19.1 / 26.2) |

  | 2-compartment: rest, V½ | inactivated | rheobase | Rin | EPSP half-width | 3% window | somatic spike 1.5× / 2× / 3× |
  |---|---|---|---|---|---|---|
  | −68, −62.5 | 33% | 3851 pA | 2.42 MΩ | 587 µs | 199 µs | 6.3 / 12.9 / 17.4 mV |
  | −68, −77 | 76% | 4431 pA | 2.38 MΩ | 577 µs | 191 µs | no inflection (peak 23.5 / 29.0 / 37.7) |
  | −58, −62.5 | 64% | 1963 pA | 2.34 MΩ | 595 µs | 217 µs | no inflection (peak 13.2 / 16.2 / 21.5) |
  | −58, −77 | 92% | 2034 pA | 2.32 MΩ | 588 µs | 215 µs | no inflection (peak 13.0 / 15.9 / 21.0) |

  - **Scott's V½ moves the rheobase and little else:** at −68 mV, −77 raises
    rheobase by 16% (45-compartment) and 15% (2-compartment), and moves Rin,
    the EPSP half-width and the 3% window by 2–4%.
  - **The somatic spike has no distinct inflection** (`ap_amplitude`'s
    `distinct` is False) in any cell but the default one, at every multiple
    scanned (1.1× to 10×, 2-compartment): with less somatic Na, or a depolarized
    rest, the soma is a smooth hump that carries the axonal spike. The amplitude
    protocol of Scott 2005 does not apply there; the peak above rest is listed
    instead.
  - **A whole 45-compartment cable rebalanced to −58 mV fires on its own
    (#128):** its nodes of Ranvier fire at 461 Hz with no input (node 45
    swings from −77 to +36 mV), which the soma sees as a 0.18 mV ripple. The
    node membrane (Na activation against KLT activation) passes a Hopf
    bifurcation once the cable rests above −60.54 mV. Scott 2010's −58 mV is
    a somatic measurement, so `rebalance_rest` now moves only the soma and AIS
    to `v0` and keeps the axon at −68 mV. That cell is steady at −58 mV
    (node 5 rests at −60.3 mV, node 45 at −67.9 mV), with or without
    `soma_na_vhalf=-77`. The two-compartment model is steady there too. Rin
    is only reported where the rest is steady, and the steadiness check now
    watches every compartment, not only the soma.
  - **The models disagree at −58 mV, because they change different things:**
    rheobase rises 48% in the 45-compartment model and falls 49% in the
    2-compartment one; the window narrows from 200 to 132 µs in the first and
    widens from 199 to 217 µs in the second, and the 45-compartment steady Rin
    falls from 2.43 to 0.57 MΩ while the 2-compartment one keeps 2.3 MΩ.
    `two.get_params` recalibrates every
    conductance to the lookup's resting fractions at `v0` (node 3,
    `active-full`, −58 against −68 mV: `gNa1` 154 against 1645 nS, 0.09×;
    `gKLT1` 0.20×; `gh1` 2.33×), so its −58 mV cell is a different cell, with
    far less Na and KLT and more h. `membrane(rebalance_rest=True)` keeps the
    maximal conductances and moves only the leak reversals, so the
    45-compartment cell is the same cell at another operating point. The rest axis is not the
    same experiment in the two columns. (That calibration is the model's, from
    TwoCpt.m, and is unchanged here.)
  - **The V½ setting is added, a rest preset is not:** `SCOTT_2010_NA` sets
    the V½ only (JJ's decision on #79); a Scott-consistent membrane at rest
    −58 mV (like `GOLDWYN_2019`) is `membrane(-58, **multi.SCOTT_2010_NA)`
    or `two_cpt(..., v0=-58, **two.SCOTT_2010_NA)`, not a named preset.
    The 45-compartment instability at −58 is resolved by the soma-only
    rebalance (#128); the full texts of Scott 2010 and Lehnert 2014's
    methods still have to say which V½ goes where.
- `rebalance_rest`: sets the leak reversals so the soma rests at `v0`, with
  every gate at steady state. Without it, removing KLT makes the cell fire
  with no input. The soma, AIS and any dendrites are rebalanced to `v0` and the
  axon's internodes and nodes to `axon_rest` (default −68 mV, `msoAxon.m`'s
  rest; at `v0 = −68` the whole cable is rebalanced to `v0`, as before). When
  the two differ, current flows along the axon at rest, so `membrane` finds
  the steady state with a root solver (the soma's leak reversal holds it at
  `v0` exactly) and the run starts there. It also linearises the model at that
  rest and issues `multi.UnstableRestWarning` when the leading eigenvalue has
  a positive real part, naming the compartments the growing mode lives in. A
  `Multi` with such a membrane warns each time a function uses it.
  `axon_rest=v0` rebalances the whole cable, which warns above about −60.5 mV.
- `klt_to_leak`: replaces KLT by a leak, keeping rest (see Resonance below).
- Gate knobs (#82), for the cell-to-cell diversity along the frequency map
  that the papers name (Baumann et al. 2013; Bondy et al. 2021; Nabel et al.
  2019), all defaulting to `msoAxon.m`'s literals so nothing moves:
  - `ih_density_scale` (× gh everywhere), `ih_vhalf` (mV, default −80.4) and
    `ih_tau_scale` (× the h activation time constant). `ih_slope` and
    `ih_tau_fit` (#246) reach the measured whole-cell curves ("Whole-cell h
    and KHT presets").
  - `na_act_vhalf` (mV, default −46) and `na_act_slope` (mV, default 11): the
    Na activation curve, the same in every compartment; the inactivation
    midpoint stays `soma_na_vhalf`.
  - `dendrite_kht_scale`: gKHT in the dendrites, the same along them, as a
    multiple of the soma's 0.1 nS/µm² (default 0: KHT at the soma only, as in
    Lehnert et al. 2014, so a multiple of their own density could not switch
    it on). `with_dendrites()` morphologies only. Nabel et al. 2019 found
    high-voltage-activated K channels more evenly spread than KLT, with clear
    expression at distal dendrites, and modelled KHT with equal conductance in
    every compartment: 0.5449 mS/cm² alongside KLT, a scale of about 0.054. The
    gate stays Rothman & Manis's `pinf`, closed near rest; `NABEL_2019_KHT`
    selects Nabel's own gate, part open near rest (#246).
  - `temperature` (°C, default 35), `q10` (default 3) and `q10_conductance`
    (default 2): every gate's time constant is divided by
    `q10 ** ((temperature − 35) / 10)`, on top of the Q10 factors `constants.py`
    already holds for `taup` and `taua`, and every voltage-gated density is
    multiplied by `q10_conductance ** ((temperature − 35) / 10)`. These are the
    two values Rothman & Manis 2003 suggested for scaling to 38 °C, as summarised
    by Manis & Campagnola 2018, who add that no data directly support them;
    applying the second to every voltage-gated density is this repo's reading.
    35 °C is `msoAxon.m`'s, so it changes no bit whatever the Q10s. The leak and
    the synaptic kinetics take no Q10. No MSO Q10 has been measured, so both are
    assumptions, not data. Slower conduction also takes spike-site search past
    `initiation.py`'s `LEAD`, tuned to the default 0.35-0.4 ms: below about 30 °C
    the reported sites are wrong unless `lead` is raised to match.

  The densities live in the morphology (as `klt_to_leak`'s leak does), so a
  `mem` built with `ih_density_scale`, `dendrite_kht_scale` or a temperature
  other than 35 °C carries its own morphology copy: pass `mem` alone, or `mem`
  with `morph=mem.morph`. `membrane()` refuses a copy that already holds a
  temperature's densities, and a second `ih_density_scale`, `klt_to_leak`,
  `ais_cap_scale` or `ais_leak_scale`, also for one copied with
  `dataclasses.replace`, `copy` or `pickle` under a key of its own. All three
  modes honour every knob: the numbers the Rust right-hand side already takes from
  Python (`_fast._gating(mem)`) carry them, so `rust/` is unchanged, and
  `tests/test_fast.py` checks the Rust right-hand side against `_rhs` with
  every knob off its default, each config using its own `mem.morph`.
  `describe()` names them.

  The curve and density knobs (`na_act_*`, `ih_*`, `dendrite_kht_scale`)
  move the model's rest. Without `rebalance_rest=True` the gates start at
  `msoAxon.m`'s literals, so a model type that freezes a gate ignores the
  matching knob (`na_act_*` in a frozen-m model) and the cell can drift from
  `v0` or fire at zero input. Pair them with `rebalance_rest=True`, which
  re-balances the leak at the new gates and keeps rest at `v0`.

The defaults are `msoAxon.m`'s membrane, unchanged.

### Resonance

`uv run scripts/resonance.py` reproduces this; `figures/resonance/` gets the
curves and a JSON. `--quick` is a smoke test, `--mode native` is about 8× faster
and agrees to the cross-platform contract (`rtol=1e-4`, `atol=5e-3` mV).

Mikiel-Hunter, Kotak & Rinzel 2016
([doi](https://doi.org/10.1371/journal.pcbi.1005166)) give three frequencies for
their gerbil MSO model at 35 °C, all KLT dependent: **242 Hz** subthreshold
resonance, **285 Hz** spike resonance and **317 Hz** for the EPSC-train
threshold minimum. The old row of the table above gave the model's 400–500 Hz
from `BinarySearch.m`'s `sine` sweep, which stops after one half-cycle
(`start + 1/(2f)`; thresholds 4.2–4.3 nA at 400–600 Hz, lowest at 500 Hz in
both models), and set it against the subthreshold number: a single pulse's
width against a resonance, a mismatch of measure.
`msoaxon/resonance.py` measures all three the way the paper does:

- **Subthreshold:** the soma's impedance from a 20 pA rectified `sine` at one
  frequency per run (no chirp: a new `stim_type` would need the Rust side). The
  half-wave sine is I/π + (I/2) sin ωt plus even harmonics, so over whole cycles
  the response at the fundamental, divided by the stimulus's own, is the
  impedance. It changes by at most 2% when one setting is changed at a time (5 to
  80 pA, 30 to 100 ms of settling, 4 to 20 cycles; 20 to 800 Hz, both models) and
  by at most 0.5% at 350 Hz; with several changed together, by up to 3.5% at 20
  Hz. Q is the peak over |Z| at 20 Hz, not over the input
  resistance the paper uses; |Z| at 20 Hz is 3% below the step resistance
  in the table for the 45-compartment model (2.41 against 2.48 MΩ, which raises
  Q by 3%) and 3% above it for the 2-compartment one, so the choice does not
  explain 2.79 against the paper's 1.88.
- **Spike:** the smallest sine train (50 ms, peak current) that makes node 3 rise
  10 mV above the soma, over frequency.
- **EPSG train:** the smallest peak conductance of a train of EPSGs at the soma
  (an `Events` list: every event that starts within 50 ms, so the train lasts up
  to 50 ms) at each rate.
- **Resonance** means an interior peak (|Z|) or dip (threshold) more than 5%
  from the value at the lowest frequency (`resonance.MIN_RATIO`); the minimum is
  a parabola through the five points around the best, after a second, finer
  pass.
- **Firing ranges (#305):** near resonance a train has no single threshold. The
  45-compartment cell fires in several ranges of the amplitude, with gaps
  between them, and the ranges get narrower without end: one measured is
  0.0005% wide. Which of the narrowest fire differs between the solvers. The
  threshold reported is therefore the lower edge of the lowest range at least
  **0.1%** wide (`_bisect.MIN_WIDTH`, over that edge). **Narrower ranges exist
  below it and are left out on purpose.** A range almost exactly 0.1% wide can
  tip either way, and where a range crosses that width the curve steps from one
  frequency to the next, by up to 1.4% in the 45-compartment cells. The result
  is inf where only narrower ranges fire up to the search's ceiling.
  `_bisect.lowest_crossing` defines the width and says what the search can miss.
  The thresholds below follow this rule. They are native mode's; checked in exact
  mode, the printed values are the same.

| | R_in (steady) | Subthreshold resonance, Q | Spike resonance | EPSG-train minimum |
|---|---|---|---|---|
| Mikiel-Hunter 2016 (model, 35 °C) | | 242 Hz, 1.88 | 285 Hz | 317 Hz |
| 45-compartment (`msoAxon.m`) | 2.5 MΩ | 363 Hz, 2.79 | 428 Hz | 427 Hz |
| 45-compartment, rest rebalanced | 2.4 MΩ | 367 Hz, 2.82 | 438 Hz | 430 Hz |
| 45-compartment, KLT frozen at its resting conductance (`klt_to_leak="chord"`) | 9.1 MΩ | none (low-pass) | none (rises with frequency) | none (falls to 800 Hz) |
| 45-compartment, KLT replaced by its slope conductance (`klt_to_leak="slope"`) | 2.6 MΩ | none (Q 1.00) | none (2% dip at 154 Hz) | none (flat) |
| 2-compartment (`TwoCpt.m`) | 2.4 MΩ | 355 Hz, 2.76 | 429 Hz | 419 Hz |

What it shows:

- **The mechanism is the paper's.** All three resonances need KLT: with KLT
  replaced by a leak the impedance is low-pass, the sine threshold rises with
  frequency and the EPSG-train threshold no longer has a minimum. Both
  substitutions were measured, because "a leak of equal conductance at rest" and
  "an unchanged input resistance" are different leaks for a conductance that
  grows with depolarisation. The frozen one (the paper's dynamic clamp, gates
  held at rest) has KLT's conductance at `v0` but loses its slope, so the steady
  input resistance rises from 2.4 to 9.1 MΩ. The slope one has KLT's slope
  conductance, which keeps the steady resistance (2.6 MΩ) but is not a
  conductance the channel ever has at rest. The result is the same for both.
- **The frequencies are not.** The model resonates 1.3–1.5× higher than the
  paper's: 363 against 242 Hz, 428 against 285 Hz, 427 against 317 Hz. The
  spacing differs too: the paper's three rise from 242 to 317 Hz, here the spike
  and EPSG minima coincide near 428 Hz. The old row's 400–500 Hz was closer to
  the sine-train number only by coincidence of measures.
  Why: a linearised soma impedance and single-parameter sweeps on the full model
  put the resonance frequency at about the square root of the KLT slope
  conductance over the capacitance times KLT's activation time constant. This
  soma (Lehnert et al. 2014) has about 329 nS of KLT slope conductance at −68 mV
  on 70 pF, with τ_w 1.07 ms, and KLT is 58% of its resting conductance;
  Mikiel-Hunter's single compartment has about 36–49 nS on 25 pF with τ_w
  1.51 ms at −58 mV. Doubling the soma capacitance or τ_w in this model each
  brings the resonance to 250–260 Hz, and the 2-compartment model with Goldwyn
  et al. 2019's passive targets (8.5 MΩ, 0.34 ms, −58 mV, the same as
  Mikiel-Hunter's) resonates at about 529 Hz, so the KLT fractions, not the passive
  properties, set it. The paper's own regression across its recorded cells
  (sine frequency = 390 − 9.3 × R_in, its Fig. 2B) gives about 368 Hz at this
  model's 2.4 MΩ, well outside their 14 MΩ cells but in the same direction.
- **The two models agree within 3%** on all three, so the resonance is the
  somatic KLT, not the axon's structure.
- **The minima are broad:** the threshold stays within 1% of its minimum over
  415–450 Hz (sine) and 420–450 Hz (EPSG), so the arms' differences of 10 Hz
  (sine) and 3 Hz (EPSG; default against rebalanced) are inside the flat bottom.
  The place of a minimum is uncertain by about 10–15 Hz.
- **The EPSG-train minimum is shallow:** 14% (45-compartment, default or
  rebalanced rest) and 12.3% (`TwoCpt.m`) below the threshold at 100 Hz
  (which is the single-event one), against the paper's 41.5%; the sine
  threshold at 100 Hz is 2.8× its minimum in the 45-compartment model and
  3.0× in `TwoCpt.m`. These are the `dip` of `resonance.epsg_resonance_scan` and
  `spike_resonance_scan` (the threshold at the lowest frequency over the minimum,
  1.16, 1.14, 2.79 and 3.01), which `scripts/resonance.py` saves in its JSON
  and prints in each arm's summary line; measured in native mode. Away from
  the dip a train needs the single-event threshold, so the membrane does not
  sum EPSGs at rates that do not match its ring.
- **Train length:** from 50 to 500 ms (the paper's) the 45-compartment thresholds
  fall 0–12% (sine, most at 100 Hz) and 0–4% (EPSG); the 2-compartment ones do
  not move, except the sines at 100 Hz (down 5%) and 150 Hz (down 3%). The
  45-compartment minima move from 428 to 424 Hz (sine) and 427 to 424 Hz (EPSG),
  measured in native mode.
- **Not done:** the paper's dV/dt criterion, hyperpolarising half-cycle scaling
  (0.5) and 0.3 ms EPSC are not reproduced; the repo's criterion, a rectified
  sine and the repo's EPSG are used. The two-compartment model has the same
  substitution (`two_cpt(klt_to_leak=...)`: the soma's and the axon's KLT
  become leak, rest kept because the model subtracts each current's resting
  value). `scripts/resonance.py` has an arm for each, outside `--quick` (they
  take minutes there), but their results are not in the table above.

With `klt_to_leak` the leak lives in the morphology, so the `Membrane` carries
its own copy of it: pass `mem` alone to `mso_axon`, or `morph=mem.morph` with
it. That morphology without its `mem` has the leak and KLT both.

## Event-list input

`stim_type="Events"` drives either model with any number of synaptic
conductance events, each an `msoaxon.Event(t, node, g, tau, e_rev)`: an
EPSG-shaped conductance (`epsg_unitary`, peak `g` nS) from onset `t`,
entering compartment `node` with reversal `e_rev` and its own `(rise, decay)`.
Events add, never end, and may share a compartment or an onset. The run's `I`
scales every peak, so `I=1.0` uses them as given; `start`, `stop` and
`input_node` are ignored. Pass them in `SynParams(events=(...))`:

```python
syn = msoaxon.SynParams(
    t_end=20.0,
    events=(
        msoaxon.Event(4.7, 1, 30.0, (0.28, 1.5), -80.0),  # a leading IPSG
        msoaxon.Event(5.0, 1, 50.0),  # the EPSG pair
        msoaxon.Event(5.2, 1, 50.0),
    ),
)
t, x = msoaxon.two_cpt("Events", 0, 0, 1.0, 3, "active-full", 20, -68, 1, syn)
```

What it shares with the other stimuli: every onset is a breakpoint, the
stimulus-free prefix before the first onset is cached, the settled stop (off by
default) uses the slowest event's decay, and `two_cpt` maps node 1 to the soma
and any other node to the axon. Two things it does differently, on purpose:

- **It is not bit-identical to `EPSGpair`.** The pair multiplies amplitude and
  driving force after summing its two waveforms; a list sums per event. The
  right-hand sides agree to 1e-12, and a single event is bit-identical to the
  matching `EPSG` (`tests/test_events.py`). The old names keep their own code
  paths, which the golden traces pin.
- **Each event drives its own compartment**, in `two_cpt` too, where `EPSG`
  keeps `TwoCptODE.m`'s soma driving force even for axonal input.

**Rust.** `mode="fast"` and `mode="native"` run it in the Rust right-hand side
(`Stim::Events`, #107): the event arrays of `synaptic.event_arrays` are handed
over once, and each call adds the events' currents per compartment in list
order, as `np.bincount` does, so fast stays bit-identical to `"exact"` on
darwin-arm64 (`tests/test_fast.py`). Native agrees with the reference to the
golden tolerance (`tests/test_events.py`); there is no Events golden trace.

Breakpoint policy (#78, decided 30 Nov 2026): one solver restart per onset,
dense lists included. A Casarez-style hundred-synapse drive is a hundred or
more restarts per run; there is no coarser restart grid.

### Events from the searches and the protocols (#78)

`coincidence.coincident_threshold`, `coincident_threshold_curve`,
`coincidence_window`, `spike_probability` and `somatic.step_fires`,
`step_response` and `rheobase_current` take `events=`, and then drive the
cell with the `"Events"` stimulus instead of a pair or a step. `events` is
either

- a tuple of `Event`s, whose peaks the search scales (the searched amplitude
  plays the role of `I`: `I=1` uses the peaks as given); it has no delay, so
  `coincident_threshold`, `coincident_threshold_curve` and `spike_probability`
  reject a delay other than 0 for it; or
- an *event source*, a callable `(delay, amp) -> tuple[Event, ...]`, which can
  hold some events fixed (a pre-pulse, an IPSG) and scale only the rest.
  `synaptic.PairSource(start, tau, node, node2, pre)` is the EPSG pair with
  its delay, a second compartment and fixed-peak pre-pulses.

The search runs a source with `I = 1` and the amplitude it is looking for, so
calls without `events` are untouched (the golden traces, the benchmark and
`scripts/benchmark_search.py --check` do not move), and `coincident_threshold` of an
event pair agrees with the `EPSGpair` threshold within the search tolerance.
`coincidence_window(events=...)` measures a window on a *signed* delay,
`coincidence_window_edges` returns both edges and the centre: the reference is
the lowest threshold over delay (`lowest_threshold`), and with a plain identical
pair it reproduces `coincidence_window`'s width to a few µs.

Builders in `msoaxon.synaptic` (each returns events; the seeded generator is
a `numpy` `Generator` or a seed):

| Builder | What it draws |
|---|---|
| `fibre_events(n, rng, g=37, g_sd, jitter, release_p, rate, duration)` | n fibres of 37 nS (Couchman 2010), one spike each with Gaussian jitter, or a Poisson process, thinned by release probability |
| `bilateral_events(delay, rng, n, nodes, ...)` | two sides of `fibre_events`, the second `delay` after the first |
| `current_event`, `epsc_train` | EPSC-shaped currents: a conductance driven from a reversal of 10^5 mV, so the current does not depend on the voltage |

Protocols on top, in `msoaxon.coincidence` and `msoaxon.measure`:

- `bilateral_spike_probability`, `fibre_window`: spike probability per delay
  for random fibres, and the half-width of that curve over repeated
  experiments (`measure.tuning_summary`: peak, full width at half maximum,
  centre and centroid).
- `prepulse_coincident_thresholds`: the pair threshold after an EPSG at chosen onsets
  before it (Franken 2015).
- `measure.train_resistance`: the soma input resistance during an EPSC train. The
  probe is a slow hyperpolarising current event; its response at its peak is
  averaged over one train period so that the train's own transients cancel, and
  the train is run with and without it. The response is not quite steady, so
  the value depends on the rate even at rest (`Two()`: 2.50 MΩ at 20 Hz, 2.95
  at 300 Hz, 2.42 steady); the change by the train compares like with like.
- `itd_tuning`: a Casarez-style trial-based ITD sweep, 125 synapses per side
  at release probability 0.45 by default. Their unitary conductance is not in
  the notes this was built from: `CASAREZ_G` (1.1 nS) is calibrated to this
  model so that the sweep is tuned, not measured. The defaults are a small
  sweep (11 ITDs, 20 trials); the paper's 400 trials in 10 µs steps is the
  same call with `itds` and `n_trials` set.

`scripts/event_protocols.py` runs all four and prints the tables.

**Published tables (#78, decided 30 Nov 2026).** Both models, one solver
restart per onset, native mode: `uv run scripts/event_protocols.py --mode
native` at its defaults, 37.9 s wall for all four on 4 vCPUs (provenance
below, after #77's table). **The grids are the script's defaults, smaller
than the papers':** 30 trials per delay and 8 repeats for the fibre drive,
and 11 ITDs (0.1 ms steps) × 30 trials for the ITD sweep, against Casarez's
101 ITDs (10 µs steps) × 400 trials. Two inputs are **assumptions**, not
measurements: the pre-pulse size (Franken 2015's pre-pulse EPSG is not in the
notes this was built from, so four sizes are swept) and the ITD sweep's
unitary conductance, `CASAREZ_G` = 1.1 nS (calibrated to this model so that
the sweep is tuned; Casarez's own value is not in those notes).

1. Fibre drive: n fibres × 37 nS per side, Gaussian onset jitter 0.32 ms,
   delays −0.8 to +0.8 ms in 0.1 ms steps, 30 trials per delay, 8 repeats.

   | model | fibres/side | P(ITD 0) | P(\|ITD\| 0.8 ms) | half-width [µs], mean ± sd (range) |
   |---|---|---|---|---|
   | 45-compartment | 2 | 0.37 | 0.07 | 752 ± 153 (464–976) |
   | 45-compartment | 3 | 0.70 | 0.24 | 1053 ± 97 (910–1225) |
   | 2-compartment | 2 | 0.37 | 0.07 | 728 ± 136 (464–943) |
   | 2-compartment | 3 | 0.68 | 0.24 | 1008 ± 73 (904–1139) |

   Every repeat falls below half maximum. Two fibres per side (74 nS)
   fire the cell about a third of the time at ITD 0, three (111 nS) 70%,
   in line with Couchman 2010's 2–4 fibres (about 90 nS) firing it from
   rest. The half-widths are 2–5 times the 3% window of a deterministic pair,
   because the 0.32 ms jitter (Myoga 2014's figure) dominates.

2. Pre-pulse: the EPSG-pair threshold rise [nS] after one EPSG of the given
   peak at −1.0 / −0.75 / −0.5 ms (Franken 2015: +7.2 / +6.6 nS at 1.0 /
   0.75 ms). Tolerance 1e-4.

   | model | pre-pulse [nS] (assumed) | threshold, none [nS] | −1.0 ms | −0.75 ms | −0.5 ms |
   |---|---|---|---|---|---|
   | 45-compartment | 10 | 48.01 | +4.9 | +4.6 | +1.9 |
   | 45-compartment | 15 | 48.01 | +7.3 | +7.1 | +3.0 |
   | 45-compartment | 20 | 48.01 | +9.8 | +9.7 | +4.2 |
   | 45-compartment | 37 | 48.01 | +17.7 | +19.5 | +8.8 |
   | 2-compartment | 10 | 47.76 | +5.0 | +4.6 | +1.9 |
   | 2-compartment | 15 | 47.76 | +7.5 | +7.2 | +3.1 |
   | 2-compartment | 20 | 47.76 | +10.1 | +9.9 | +4.3 |
   | 2-compartment | 37 | 47.76 | +18.5 | +20.3 | +9.3 |

   The rise scales with the assumed pre-pulse; a 15 nS pre-pulse gives
   Franken's +7.2 / +6.6 nS within 0.1–0.6 nS. That match is a choice of
   pre-pulse, not a prediction. At every size the rise at −0.5 ms is less
   than half that at −0.75 ms.

3. EPSC trains: 20 current pulses of 3 nA, the soma input resistance during
   the train (Khurana 2011: a rise of up to 60%).

   | model | rate [Hz] | Rin rest [MΩ] | Rin train [MΩ] | change | depolarisation [mV] |
   |---|---|---|---|---|---|
   | 45-compartment | 100 | 2.62 | 2.62 | +0% | +0.21 |
   | 45-compartment | 200 | 2.81 | 2.73 | −3% | +0.41 |
   | 45-compartment | 300 | 2.86 | 2.70 | −6% | +0.59 |
   | 45-compartment | 400 | 2.79 | 2.37 | −15% | +0.77 |
   | 2-compartment | 100 | 2.70 | 2.69 | −0% | +0.18 |
   | 2-compartment | 200 | 2.90 | 2.80 | −3% | +0.36 |
   | 2-compartment | 300 | 2.95 | 2.78 | −6% | +0.53 |
   | 2-compartment | 400 | 2.89 | 2.41 | −17% | +0.71 |

   **Neither model reproduces Khurana's rise:** the input resistance falls by
   up to 17% during a train, where the slices rose by up to 60%, while the
   trains depolarise the soma by under 1 mV. Which current causes the fall is
   not measured here. "Rin rest" is the same probe without the train, timed
   to the middle of that rate's train and averaged over one of its periods, so
   it differs by rate.

4. Casarez-style ITD sweep: 125 synapses per side of 1.1 nS (**assumed**,
   above), release probability 0.45, onset jitter 0.1 ms, ITDs −0.5 to +0.5 ms
   in 0.1 ms steps, 30 trials per ITD (Casarez: 400 trials in 10 µs steps).

   | model | peak | half-width [µs] | centre [µs] | centroid [µs] |
   |---|---|---|---|---|
   | 45-compartment | 1.00 | 460 | +8 | +2 |
   | 2-compartment | 1.00 | 458 | +9 | +5 |

   The sweep is tuned by construction (the conductance was chosen for it);
   the centre sits within 10 µs of 0, as a symmetric input should, and the
   residue is trial noise at 30 trials.

### Inhibition: the IPSG and `dt_inh` (#77)

`synaptic.ipsg(t, g=40, node=1, tau=(0.28, 1.5), e_rev=-80)` is one glycinergic
event: rise 0.28 ms (Roberts 2013), decay 1.5 ms (Myoga 2014 report 1.5 to
1.85), 30 to 60 nS, reversal -80 mV. **These are slice kinetics: in vivo IPSG
kinetics are not in the literature**, so every `dt_inh` result inherits that
assumption (inhibition in vivo may be faster or slower).
`synaptic.Inhibition(dt, g, tau, e_rev, node)` times one against the first
EPSG of a `PairSource(inh=...)`, with its own fixed peak: the search varies
the excitation only.

`dt_inh=` (the IPSG's onset relative to the pair's first EPSG, negative
leading) and `inh=` (its other settings) are arguments of
`coincidence.coincidence_window` and `spike_probability`; they build the
`PairSource` (to time an IPSG in `coincident_threshold` or `somatic`, pass a
`PairSource` or your own source as `events=`). Because the IPSG is timed
against one EPSG the window is no longer symmetric in the delay, so
`coincidence_window(dt_inh=...)` measures it by `coincidence_window_edges`
(width `hi - lo`, centre `(hi + lo) / 2`, which is the optimum Myoga et al.
report shifting), with the excitation 3% above the lowest threshold over delay.
Inhibition can give that threshold a second minimum, so `lowest_threshold` then
also checks 21 delays over the ±0.5 ms, with one run each (#300).
`spike_probability` jitters every event by `jitter`, the inhibitory ones by
`inh_jitter` instead when that is given (0.0 holds them fixed).

`scripts/inhibition_window.py` prints width and centre against `dt_inh` for the
45-compartment model with KLT present, with the rest balanced, and with KLT
replaced by an equal leak at rest (`membrane(klt_to_leak="chord")`: each
compartment's KLT conductance at rest added to its leak), and for the
two-compartment model with KLT present and with the same substitution
(`two_cpt(klt_to_leak="chord")`).

**Published table (#77, decided 30 Nov 2026).** 40 nS IPSG (rise 0.28 ms,
decay 1.5 ms, reversal −80 mV, at the soma), Myoga's EPSG (0.1, 0.3) ms,
excitation 3% above the lowest threshold over delay with the IPSG present,
search tolerances 1e-4. Width and centre of the window on the signed delay
(the second EPSG's onset after the first) in µs; the centre is given as its
shift from the same configuration without inhibition (`none`, whose centre is
0). Native mode: `uv run scripts/inhibition_window.py --mode native`, 18.8 s
wall on 4 vCPUs, with the fixed-excitation block and the noisy-trial check
below (provenance after this section).

| dt_inh [ms] | 45-cpt KLT: width / shift | 45-cpt KLT, rest balanced | 45-cpt KLT → leak | 2-cpt KLT | 2-cpt KLT → leak |
|---|---|---|---|---|---|
| none | 219 / 0 | 217 / 0 | 473 / 0 | 217 / 0 | 482 / 0 |
| −0.6 | 223 / +24 | 221 / +24 | 418 / +37 | 221 / +24 | 420 / +34 |
| −0.4 | 220 / +14 | 219 / +14 | 416 / +6 | 218 / +14 | 416 / +3 |
| −0.2 | 220 / −5 | 219 / −5 | 435 / −57 | 217 / −5 | 433 / −59 |
| −0.1 | 221 / −19 | 220 / −19 | 471 / −116 | 218 / −19 | 468 / −117 |
| 0 | 223 / −35 | 222 / −36 | 476 / −177 | 219 / −35 | 473 / −177 |
| +0.1 | 219 / −49 | 218 / −48 | 439 / −210 | 215 / −48 | 438 / −212 |
| +0.2 | 210 / −47 | 209 / −46 | 413 / −210 | 207 / −46 | 414 / −213 |
| +0.4 | 210 / −14 | 209 / −13 | 400 / −166 | 208 / −11 | 401 / −167 |
| +0.6 | 218 / 0 | 218 / 0 | 411 / −110 | 217 / 0 | 414 / −106 |

Lowest threshold [nS] without inhibition: 42.66 / 42.73 / 22.31 / 42.68 /
23.10; with it, up to 52.45 / 52.54 / 34.57 / 52.29 / 35.40 (at dt_inh −0.2 or
−0.4 ms).

- **With KLT, inhibition shifts the centre by at most 49 µs and changes the
  width by at most 10 µs** (207 to 223 against 217 to 219 µs), in both models,
  and the balanced rest moves nothing by more than 2 µs. That is closer to
  Roberts 2013, Franken 2015 and Casarez 2026 (no significant shift of best
  ITD) than to Myoga 2014, though not their narrowing either: at −0.2 ms the
  width is 217 to 220 µs against 217 to 219 µs without inhibition, where Myoga
  report 208 against 221 µs. Myoga's shifts, −73 µs with inhibition leading by
  0.1 ms and +41 µs lagging by 0.6 ms, are not reproduced: here −19 µs at
  dt_inh −0.1 ms, and 0 at +0.6 ms. Myoga's shifts are of the AP-probability
  optimum in their model; this table's centre is the threshold window's, on
  the signed delay above.
- **Replacing KLT by an equal leak makes the shift four times larger** (up to
  −213 µs at +0.1 to +0.2 ms) and the window about twice as wide, in both
  models: the Kv1 history effect Roberts et al. invoke is what keeps the
  centre in place here.
- **Held at 3% above the threshold without inhibition, the excitation does not
  fire at all** for dt_inh ≤ +0.2 ms in any configuration, and the KLT → leak
  configurations fire at no dt_inh; with KLT, +0.4 ms gives 180 /
  179 / 191 µs (shift −14 / −13 / −11 µs) and +0.6 ms the uninhibited window.
- **Noisy-trial check** (2-compartment, KLT present, dt_inh −0.2 ms, 30 trials
  per delay, 5 µs onset jitter, 1% amplitude CV): half-width 212 µs, centre
  +1 µs, against `coincidence_window_edges`' 217 µs and −5 µs.
- The IPSG kinetics are slice values (above), so this table inherits that
  assumption.

### Jing et al. 2025's deprivation scenario (#85)

**Published table (#85, decided 6 Dec 2026).** Jing et al. 2025 (J Comput
Neurosci, [doi](https://doi.org/10.1007/s10827-025-00902-9)) model auditory
deprivation in a soma–AIS two-compartment cell: in the AIS, KLT is replaced
by M-type K (21.9 nS, Table 1) and the capacitance and leak grow by 50%.
Their AIS KHT is 150 nS in the control; for the deprived cell their Table 1
has 225 nS (+50%) and their text a 50% cut, so both readings are run. Their
single-spike threshold falls from about 1360 to 500 pA, and the cell turns
from phasic to tonic (repetitive above about 1250 pA).
`uv run scripts/jing_deprivation.py` (also run by `publish_tables.py`, as
`jing_deprivation`) applies JJ's reading of that scenario to `two_cpt`:

- the cell is `two_cpt` at Goldwyn et al.'s passive targets
  (`GOLDWYN_2019`: −58 mV, 8.5 MΩ, 0.34 ms, no somatic KHT), node 3, with
  the axon compartment's KHT (`gKHT2`) as the AIS's;
- deprived: `klt_to_m=True, gM2=21.9, axon_cap_scale=1.5,
  axon_leak_scale=1.5`, and `gKHT2` 225 or 75 nS; gM has no temperature
  factor, and tau_u is Jing et al.'s 0.36 / (a + b);
- Jing et al.'s Fig 8 protocol: 50 ms somatic steps, a spike being an
  upward crossing of −20 mV by the axon compartment's V2; the single-spike
  and repetitive thresholds bisected to 1 pA (searched up to 10 nA), and
  the spike counts at their steps (400 to 2200 pA by 300 pA) and at 1.25,
  1.5 and 2 times the cell's own single-spike threshold.

Native mode, 0.9 s wall on 4 vCPUs (provenance below):

| Cell | gKHT2 [nS] | Single spike [pA] | Repetitive [pA] | Spikes, 400 to 2200 pA | Spikes, 1.25 / 1.5 / 2 × single | Type | Jing et al.: single / repetitive / type |
|---|---|---|---|---|---|---|---|
| control | 150 | 5091 | none | 0 at every step | 1 / 1 / 1 | phasic | 1360 / none / phasic |
| deprived, Table 1 (+50%) | 225 | 5226 | none | 0 at every step | 1 / 1 / 1 | phasic | 500 / 1250 / tonic |
| deprived, text (−50%) | 75 | 4263 | none | 0 at every step | 1 / 1 / 1 | phasic | 500 / 1250 / tonic |

- **The scenario does not reproduce Jing et al.'s result in this cell.** The
  control needs 5091 pA, almost four times their 1360 pA, and no step up to
  2200 pA spikes. Deprivation moves the threshold by +3% (Table 1's KHT) or
  −16% (the text's), not to 500 pA, and the cell stays phasic: one spike at
  every step up to 10 nA, never two.
- **The axon compartment is far smaller than their AIS.** Theirs is 14.5 pF
  against a 30.1 pF soma, coupled by 56.4 nS; this one is 0.095 pF against
  40.0 pF, coupled by 48.3 nS (`TwoCpt.m`'s node-3 compartment). So the
  capacitance and leak +50% move almost nothing, and the AIS's KLT, which
  the swap removes, is a small part of the cell's KLT (most of it is in the
  soma). What moves the threshold here is the AIS KHT, which is large for
  this compartment: 150 nS raises the threshold from 4155 pA (no AIS KHT)
  to 5091 pA.
- The rest of Jing et al.'s Table 1 (the soma's KLT and h halved, g_Na2
  +50%, their own conductances, capacitances and reversal potentials) is
  not part of this scenario, so this table is not a reproduction of their
  model; it is their deprivation changes applied to this repository's cell.
- Exact mode gives the control's threshold as 5091.6 pA, the same to the
  1 pA resolution.

### Provenance of the #77, #78 and #79 tables

`uv run scripts/publish_tables.py --out-dir figures/tables` reruns all three
in native mode. It refuses to start when native would not run (exit 2), fails
any table whose run falls back to `mode="exact"`, and writes
`figures/tables/provenance.json` (not tracked: `figures/` is ignored, so the
record is copied here). All three ran on 30 Nov 2026, from a clean tree, on 4
vCPUs, with mode asked and mode ran both `native`:

| Table | Script | Wall time |
|---|---|---|
| #79 2 × 2 | `scripts/na_availability.py --mode native` | 3.5 s |
| #77 `dt_inh` | `scripts/inhibition_window.py --mode native` | 18.8 s |
| #78 four protocols | `scripts/event_protocols.py --mode native` | 37.9 s |

Commit `454cecd` on the PR branch of JJBalisan/msoaxon#177, tree
`758d820837a66158765f3b417930d928c90e439b`. That is main `1522ff8` plus the
setting from #79, which changes no default, and the driver; nothing else in the
models differs. A squash merge orphans the commit; the tree hash still
names these exact files (`git rev-parse HEAD^{tree}`), and later commits on
the branch change only documentation. An earlier run on the branch's first commit (`46ae9b0`)
printed the same tables, digit for digit.

### Provenance of the #84 row

`uv run scripts/publish_tables.py --only coupling_plane_ref --out-dir
figures/tables` ran on 6 Dec 2026 from a clean tree, on 4 vCPUs, mode asked
and mode ran both `native`, in 2.1 s: commit `a241210` on the PR branch of
JJBalisan/msoaxon#183, tree `286da3ee417a46448d3f45769f2b93b724269d58`.

`mode="exact"` over the same grid (7 Dec, scipy 1.18.1, Linux x86-64) is
not the published row: 8 of its 46 points failed (listed under the row).
At the 36 points where both modes fire, its g_Na^ref is the native row's
to within 1.9e-6 relative (node 3 380.81 nS, (0.8, 0.7) 3494.02 nS,
(0.3, 0.2) 6069.81 nS); at the 8 failed points nothing was known of it.
Since #275 exact mode runs all 46 points (17 Dec, scipy 1.18.1, Windows
x86-64): every status is the native row's, g_Na^ref is within 1.9e-6
relative at all 44 points that fire, and the window within 0.1 µs.

Rerun in native mode after `calibrate_gna2` began sampling its bracket for
the first crossing (`samples=`, 6 Dec): every published cell, node 3's
point, the 45-compartment placement and the end thresholds of the two
"none" points are identical; unrounded, g_Na^ref and the window move by at
most 1.6e-5 and 1.9e-5 relative, inside the 1e-4 tolerance.

Rerun in native mode on 7 Dec after `calibrate_gna2` began refusing a low
end already at or below the target (a rising crossing) and guessing below a
ceiling under 50 nS: the row's text and JSON are identical to the 6 Dec
rerun's, every published cell included: no point's low end (1 nS) is at
or below the 26.70 nS target, and every ceiling is 106.8 nS, so the guess
stays 50 nS.

Rerun in native mode on 7 Dec after `calibrate_gna2` began refusing a
threshold that misses the target by more than `rel_tol` (a jump, not a
root): the row's text and JSON are identical to the run before it, every
published cell included; every point's threshold is within 1.6e-5 of the
26.70 nS target, under the 1e-4 tolerance, and the two "none" points are
refused as before, between samples.

### Provenance of the #85 table

`uv run scripts/publish_tables.py --only jing_deprivation --out-dir
figures/tables` ran on 6 Dec 2026 from a clean tree, on 4 vCPUs, mode asked
and mode ran both `native`, in 0.9 s: commit `c9e4772` on the PR branch of
JJBalisan/msoaxon#183, tree `ceeba2d9173805356d943fa1a8dc9636ee16ef2e`.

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

Choices to know: channel densities are per µm², so a longer node holds more
channels; the first AIS compartment keeps Constants.m's `1.66/3` slant term
(scaled with `diameter / 0.66`), so its frustum area is not exact for any
diameter; `ais_start > 0` inserts a hillock between the soma and the AIS (the
AIS's leak, KLT and h densities, no Na or KHT), a modelling choice rather than a
measured one; `hillock_klt=False` takes its KLT out (#81: at those densities a
4 µm hillock adds about 36% to the AIS's KLT, so the Goethals-Brette slope below
is given with and without it); at `ais_start=0` there is no hillock and it changes
nothing. KLT conducts at rest, so pair it with `membrane(...,
rebalance_rest=True)`; at `ais_start=4` the coincident threshold at node 4 falls
from 46.32 to 46.24 nS. The numbering stays physical: the hillock is compartment 2, the
AIS 3-4 and the last node 46, so a site keeps its label but its number moves up
by one against `ais_start=0`. The analyses' default `node=3` is the distal AIS at
`ais_start=0` and the proximal AIS beyond it. Reading there instead of at node 4
changes the threshold by 2.8% and the spike height by 49% at `ais_start=4` (11%
and 58% as `ais_start` goes to 0), so they warn: compare `node=4` there, and go by
`Morphology.labels` across a sweep. `spiking()` and the plots still read the
45-compartment layout, so they are not valid on a hillock chain. Longer axons
also take the spike-site search past `initiation.py`'s `LEAD`, tuned to the
default 0.35-0.4 ms conduction: raise `lead` with the conduction time, as the
sweeps below do. Axial resistivity stays 100 Ω·cm.

### Sweeps of the axon geometry (#81)

`uv run scripts/axon_geometry.py` (also run by `publish_tables.py`, as
`axon_geometry`) varies the 45-compartment model's axon with `with_axon` and
measures where spikes start, the thresholds, the somatic spike, the coincidence
window and conduction. `--rows` picks a part and `--quick` is a smoke test. The
tables are native mode, 56 s wall with 3 workers (provenance at the end of this
section).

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
Issue #81 gives about 60 for gerbil and 123 to 130 for mouse (Stange-Marten et al. 2017,
[doi](https://doi.org/10.1073/pnas.1702290114), of which only the abstract was read
here). Each value is reached in two ways: by the length at the default diameter,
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

### Provenance of the #81 tables

`uv run scripts/publish_tables.py --only axon_geometry --out-dir figures/tables -- --workers 3`
ran on 17 Dec 2026 from a clean tree, on Windows with 3 workers, mode asked and
mode ran both `native`, in 55.6 s: commit `f4d8900` on the branch
`docs/issue-81-geometry-rows`, tree `5b4113f6605b058e9005676fc090340701ce84f6`.
Two more runs, with `-- --workers 3 --rows lehnert ld --lead 0.5` and the same
with `--lead 0.7`, gave the table of margins. No run had to be repeated at a finer tolerance.

The counts by seed, the comparison of the two detectors spike by spike and the
changes when a choice is varied come from the script's functions on the same runs,
not from its output.

`mode="exact"` was run for five geometries (default, all internodes 50 µm, diameter
0.5 and 1.5 µm, AIS 14 µm with 50 µm internodes), with the same tolerances and
seeds. Both thresholds, the spike height, the rheobase and the window agree to
0.005%, and the conduction time to 0.2%. Every share is the same, by both detectors.
The somatic spike agrees to 0.001 mV.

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

Two things the paper doesn't state:

- **Axial resistivity.** The model's 100 Ω·cm is kept by default; Mathews
  used 200. `with_dendrites(dendrite_ra=200)` (script: `--dendrite-ra 200`)
  changes it for the dendrites only, and the results are in the section after
  this one.
- **Whether total KLT and h were conserved.** `conserve_totals=True` (default)
  keeps soma + dendrite totals equal to the lumped model's. `False` starts the
  gradient at the soma's Table 2 density, halving total KLT.

| | Lumped | Dendrites, totals conserved (default) | Dendrites, KLT from soma density | Literature |
|---|---|---|---|---|
| Soma input resistance, steady / peak | 2.4 / 4.7 MΩ | 2.6 / 4.8 MΩ | 4.9 / 7.6 MΩ | 5 MΩ (Lehnert's model); ~7 MΩ measured |
| Somatic EPSP half-width, unitary EPSG at soma | 547 µs | 527 µs | 691 µs | 0.52–0.6 ms |
| Same EPSG at mid-dendrite (100 µm): size, rise, half-width | — | 4.1 mV, 221 µs, 536 µs | 5.3 mV, 265 µs, 697 µs | |
| Mid-dendrite half-width with dendritic KLT removed | — | 689 µs | 910 µs | wider without it (Mathews 2010) |
| Threshold at 0 delay: bilateral vs unilateral | — | 58.5 vs 82.2 | 37.1 vs 44.0 | bilateral lower (Scott 2010) |
| Bilateral / summed unilateral EPSP | — | 0.98 | 1.00 | linear in vivo |
| Coincidence window at 3%, model EPSG / Myoga EPSG | 201 / 219 µs (soma input) | 165 / 181 µs | 223 / 248 µs | 221 µs (Myoga 2014) |
| EPSG-pair threshold curve at the soma vs lumped (max difference) | — | 12% | 50% | "almost identical" (Lehnert) |
| Somatic spike at 1.5 / 2 / 3× rheobase | 7.4 / 13.3 / 18.0 mV | 16.7 / 20.8 / 25.9 mV | 21.0 / 25.9 / 30.9 mV | 17 ± 2 mV mature |

Conserving the totals is the default because it reproduces what Lehnert et al.
reported for their own dendritic variant: tuning almost identical to the lumped
model. It also fixes the EPSP width and keeps the somatic spike near mature
size.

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
for synaptic strength against distance once inputs can be placed as fibres
(#78).

### Dendritic axial resistivity 200 Ω·cm

`with_dendrites(dendrite_ra=200)` uses Mathews et al.'s 200 Ω·cm in the
dendrites. The soma and axon keep 100, so their conductances stay bit-identical.
Values below are for Ra = 100 → 200.

| | Totals conserved, 100 → 200 | KLT from soma density, 100 → 200 |
|---|---|---|
| Soma input resistance, steady / peak | 2.6 / 4.8 → 2.8 / 5.0 MΩ | 4.9 / 7.6 → 5.0 / 7.8 MΩ |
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
