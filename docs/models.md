# The models

Use `Multi` for questions about the axon: its initial segment, internodes,
dendrites and where a spike starts. Use `Two` to vary the coupling between soma
and axon directly.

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
The values are module constants of `constants`, `multi`, `two` and `synaptic`.
Six of them may be rebound between runs (`multi.V_NA = 74.0`), but not while a
run is going on in another thread:

- the reversal potentials `multi.V_NA`, `multi.V_K` and `multi.V_H`. They
  are the 45-compartment model's. A `Two` ignores all three: `two.get_params`
  fixes its Na and K reversal potentials, and its `ih_reversal` sets h's;
- the Q10 factors of the time constants of the p, a and u gates,
  `constants._P_TEMP`, `constants._A_TEMP` and `constants._U_TEMP`.

A constant is on this list only if nothing else was computed from it at the
import, in Python or in Rust, no argument sets the same thing, and its effect
is one step. For these six the cached membranes, stability verdicts,
pre-stimulus runs and spike heights follow (#321), and so does every run: in
this process, in the workers of `batch` and `map_tasks`, and in a pool from
`process_pool` that you use with `submit` or `map` (each task carries the
constants that differ from the import, and the worker puts them back after it,
also when the task fails). A membrane built with `rebalance_rest=True` or
`klt_to_leak="chord"` or `"slope"` has its leak and its rest for the potentials
of the day it was built. It is refused by `multi.mso_axon(mem=...)` after a
change of `V_NA` or `V_K`, and after a change of `V_H` if its `ih_reversal` was
the default -35 mV. Build it again, or give the cell `membrane=` settings,
which it builds for the run. Other membranes can still run. Rebuild after
changing `V_NA` or `V_K` to check that `ih_reversal` remains between them: a
membrane built with `ih_reversal=-85.0` still runs after `V_K` is set to -80,
though `multi.membrane` then refuses to build it.

Any other constant is refused with an error that says why and what to use
instead, or that no argument replaces it. The import has put its value into a
function's default, a preset, a derived array or the Rust side (for example
`constants.G_NA` into the default morphology `multi.LUMPED` and into `Two`'s
fractions, and `multi.R_AXIAL` into `with_dendrites`'s default), and a new
value would change one part of the model only. A container in a constant,
such as a dict, must not be changed in place, and `importlib.reload` of an
msoaxon module is unsupported.

### Shared channels and gates

Both models use the same gating functions (`msoaxon/constants.py`). V is in
mV. Each gate relaxes as dx/dt = (x∞(V) - x) / τx(V).

| Channel, gate | Steady state x∞(V) | Time constant τ(V) | Source |
|---|---|---|---|
| Na, m | 1 / (1 + exp((V + 46) / -11)) | (0.141 - 0.0826 / (1 + exp((-20.5 - V) / 10.8))) / 3 | Scott et al. 2010 (x∞, τ as in `msoAxon.m`; `TwoCpt.m` credits Rothman & Manis 2003 for τ) |
| Na, h | 1 / (1 + exp((V + 62.5) / 7.77)) | (4 - 3.74 / (1 + exp((-40.6 - V) / 5.05))) / 3 | Scott et al. 2010 |
| KHT, p | 1 / (1 + exp(-(V + 23) / 6)) | 3^(-1.3) (100 / (4 exp((V + 60) / 32) + 5 exp(-(V + 60) / 22)) + 5) | Rothman & Manis 2003's slow variable p alone, with weight 1 (their KHT is 0.85 n² + 0.15 p), as `msoAxon.m` has it; Lehnert et al. 2014 describe their model as Rothman & Manis "without a slow activation variable"; 22 to 35 °C with Q10 = 3 |
| KLT, w | 1 / (1 + exp((V + 57.34) / -11.7)) | 21.5 / (6 exp((V + 60) / 7) + 24 exp(-(V + 60) / 50.6)) + 0.35 | Mathews et al. 2010 |
| KLT, z | 0.73 / (1 + exp((V + 67) / 6.16)) + 0.27 | 170 / (5 exp((V + 60) / 10) + exp(-(V + 70) / 8)) + 10.7 | Mathews et al. 2010 |
| h current, a | 1 / (1 + exp(0.1 (V + 80.4))) | 3^(-0.3) (79 + 417 exp(-(V + 61.5)² / 800)) | Baumann et al. 2013; 32 to 35 °C with Q10 = 3 |
| M-type K, u (off by default) | 1 / (1 + exp(-(V + 30) / 9)) | 0.36 / (a + b), a = 0.001 (V + 30) / (1 - exp(-(V + 30) / 9)), b = -0.001 (V + 30) / (1 - exp((V + 30) / 9)); 11.76 at -58 mV | Jing et al. 2025's Appendix, after Kuba et al. 2015 (`constants.uinf`, `tauu`; #85). The rates are `km.mod`'s (Mainen & Sejnowski 1996), whose Q10 of 2.3 from 23 to 35 °C would give 2.3^(-1.2) = 0.368 for 0.36 (12.02 ms at -58 mV); 0.36 is a choice of this package |

Currents, as the 45-compartment model writes them (the other is the same with the Na,
KHT, KLT and h currents' value at rest subtracted; the leak is not, below):

| Current | Expression | Reversal |
|---|---|---|
| Na | g_Na m⁴ (0.993 h + 0.007) (V - E_Na) | E_Na = 69 mV (code) |
| KHT | g_KHT p (V - E_K) | E_K = -90 mV (code) |
| KLT | g_KLT w⁴ z (V - E_K) | E_K = -90 mV (code) |
| h | g_h a (V - E_h) | E_h = -35 mV (code) |
| M-type K (off by default) | g_M u (V - E_K), without `km.mod`'s temperature factor on g_M | E_K = -90 mV (code) |
| Leak | g_lk (V - E_lk) | E_lk = v0 (code); in `mso_axon` without `rebalance_rest` this is not the rest, as the leak is too small to hold the cell at v0 (see "Initial state" below) |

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
| Compartments | 45: compartment 1 is the soma, 2 and 3 are the axon initial segment (AIS), then 21 internode-node pairs (4 = the first internode, 5 = the first node of Ranvier, ..., 45 = the last node). In a `Two` the axon is `x[:, 1]`, and `x[:, 2]` is a gate, not a voltage | `Constants.m` |
| State | 315 = 45 × [V, m, h, p, w, z, a], column-major | code |
| Initial state | V = v0 everywhere; (m, h, p, w, z, a) = (0.12, 0.67, 0.0, 0.28, 0.67, 0.22), `msoAxon.m`'s values, near the steady state at -68 mV (0.1192, 0.6699, 0.0006, 0.2868, 0.6646, 0.2244: w and z are 0.01 off two-decimal rounding), so the far axon drifts about 0.9 mV (compartment 45; the soma moves under 0.3 mV). Started at another v0, the cell goes back to about -68 mV within 5 ms, and from a v0 of about -62 mV up that start fires a spike in the far axon (+48 to +54 mV in compartment 45) with no input; a `Multi` like that warns (`msoaxon.NotAtRestWarning`) | `msoAxon.m` (`_GATE0`) |
| Rest | `membrane(rebalance_rest=True)` instead sets each leak reversal so the soma rests at v0 from steady-state gates, and the axon at `axon_rest` (default -68 mV). Without it the default cell is still settling when the input starts at 5 ms: its EPSG-pair threshold, 48.0078 nS, is about 0.03% above the 47.9923 nS of an input that starts at 12 ms. `rebalance_rest=True` is the way to start at rest: that cell's threshold, 48.0671 nS, is the same at every start, as is `Two()`'s (47.7573 nS) | code |
| Default analysis v0 | -68 mV | code |
| Integration | BDF, RTOL = ATOL = 1e-8, max step 0.1 t_end, restarted at stimulus on and off times | `msoAxon.m` (`ode15s` options) |
| Input | Current density [pA/µm²] into `input_node`; see "Stimuli" below | `msoAxon.m` |

![Schematic, not to scale. The Multi is a chain: soma (1), axon initial segment (2, 3), first internode (4), first node of Ranvier (5), then internode-node pairs up to 45. Inputs enter compartment 1 and spikes are read in compartment 3 by default. With with_dendrites() a lateral dendrite (46 to 50) and a medial dendrite (51 to 55) join the soma. The Two has a soma (1) and one axon compartment (2).](images/cell.svg)

*The compartments of the two models. A schematic, not to scale: an internode is
100 times as long as a node of Ranvier. The dendrites are there only with
`multi.with_dendrites()` (below). `docs/cell_drawing.py` draws it from the
package's own numbers. The [Glossary](glossary.md) explains "node".*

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
(2 / R_a) / (L_i / XA_i + L_{i+1} / XA_{i+1}) with R_a = 100 Ω·cm (code), in
siemens with the lengths L in cm and the cross-sections XA in cm², so × 10⁹
for nS (the tables give µm and µm²: then × 10⁵). The
fractions of the resting conductance that are KLT, h and Na
(`constants.KLT_FRAC`, `H_FRAC`, `NA_FRAC`, computed at -68 mV) are not inputs
to this model; the two-compartment model reads them (below).

#### Settings of `membrane()`

`membrane()` changes the channel set without changing the rows above. The two
sections after the table say more about the rest and about the gate settings:

| Argument | Default | Effect |
|---|---|---|
| `soma_klt_scale`, `ais_klt_scale`, `dendrite_klt_scale` | 1.0 | Multiply g_KLT in that region (Scott et al. 2005; Mathews et al. 2010). None of them reaches the nodes of Ranvier, so they cannot halve KLT in the whole cell |
| `soma_na_vhalf` | -62.5 mV | Somatic Na inactivation midpoint; -77 measured by Scott et al. 2010 (`multi.SCOTT_2010_NA`) |
| `rebalance_rest`, `axon_rest` | False, -68 mV | See "Rest" above and [How the rest is rebalanced](#how-the-rest-is-rebalanced) |
| `klt_to_leak` | None | `"chord"` or `"slope"`: KLT replaced by a leak (Mikiel-Hunter et al. 2016) |
| `ih_density_scale`, `ih_vhalf`, `ih_tau_scale` | 1.0, -80.4 mV, 1.0 | g_h, the h activation midpoint and τ_a, for the tonotopic gradient (Baumann et al. 2013; #82; see [Gate, density and temperature settings](#gate-density-and-temperature-settings)) |
| `ih_slope`, `ih_tau_fit` | 10 mV, (79, 417, -61.5, 800) | The h activation slope factor, and the (c, a, v, w) of τ_a at 32 °C, c + a exp(-(V - v)² / w) (#246; the presets in "Whole-cell h and KHT presets" set the slope factor, and Baumann et al.'s also sets τ_a) |
| `kht_vhalf`, `kht_slope`, `kht_power`, `kht_tau` | -23 mV, 6 mV, 1, None | The KHT gate's midpoint and slope factor, its power in the current (1 or 2), and a constant time constant [ms] at 35 °C in place of τ_p (#246; the same section) |
| `soma_kht_density` | None (0.1 nS/µm²) | The soma's g_KHT; `constants.G_KHT_NABEL_2019` is Nabel et al. 2019's 0.005449 (#246) |
| `ih_two_gate` | None | A `constants.TwoGateH`: a fast and a slow h gate with one steady state, each with its own time constant at 35 °C, in place of `ih_tau_fit`; the open fraction is `b + fast_share * (a - b)`, with a the fast gate; adds the slow gate b as the last state block (#248; `KHURANA_2012_H`, `KHURANA_2011_H`) |
| `ih_reversal` | -35 mV | The h reversal potential, between E_K and E_Na (#248; `KHURANA_2012_H` sets -38, `KHURANA_2011_H` -37) |
| `ih_axon_curve` | None | The h activation midpoint and slope factor [mV] in the axon, in place of `ih_vhalf` and `ih_slope` (#246; `KO_2016_H` sets -64.4, 10.0). The axon is every compartment that is not the soma or a dendrite: 2 to 45 in the default cell, of which only the AIS's two have h. The soma and the dendrites keep theirs |
| `na_act_vhalf`, `na_act_slope` | -46 mV, 11 mV | Na activation midpoint and slope (#82) |
| `dendrite_kht_scale` | 0.0 | Dendritic g_KHT as a multiple of 0.1 nS/µm², the default soma's, whatever `soma_kht_density` is (a cell with dendrites only); Nabel et al. 2019 suggests about 0.054 |
| `temperature`, `q10`, `q10_conductance` | 35 °C, 3, 2 | Every τ divided by q10^((T - 35)/10), every voltage-gated density multiplied by q10_conductance^((T - 35)/10); both Q10s are assumptions (Rothman & Manis 2003): one rate Q10 for every channel and one for every density. The one MSO measurement is channel-specific: Mathews et al. 2010 measured a Q10 of 3.3 for KLT activation in MSO patches |
| `soma_m_density`, `ais_m_density`, `node_m_density` | 0 nS/µm² | M-type K density; any > 0 adds the gate u as an eighth state block (#85) |
| `ais_cap_scale`, `ais_leak_scale` | 1.0 | Multiply the AIS's capacitance and leak (1.5 in Jing et al. 2025's deprivation scenario) |
| `morph` | `LUMPED` | The geometry: `with_dendrites`, or the axon builder under "Axon geometry" |

#### How the rest is rebalanced

`rebalance_rest` sets the leak reversals so the soma rests at `v0`, with
every gate at steady state. Without it, removing KLT makes the cell fire
with no input. The soma, AIS and any dendrites are rebalanced to `v0` and the
axon's internodes and nodes to `axon_rest` (default −68 mV, `msoAxon.m`'s
rest; at `v0 = −68` the whole cable is rebalanced to `v0`). When
the two differ, current flows along the axon at rest, so `membrane` finds
the steady state with a root solver (the soma's leak reversal holds it at
`v0` exactly) and the run starts there. It also linearises the model at that
rest with every channel active (`active-full`) and issues
`multi.UnstableRestWarning` when the leading eigenvalue has a positive real
part, so that a small disturbance can grow, naming the compartments the
growing mode lives in. A `Multi` with a rebalanced membrane is judged again
with its own `model_type`'s channels, the other gates held at rest, and warns
each time a function uses it if that rest is unstable: a passive run can be
stable where the full model is not, and a sodium-only run unstable where it
is stable.
`axon_rest=v0` rebalances the whole cable, which warns above about −60.5 mV.
A `Multi` whose v0 is not −68 mV and whose membrane has no
`rebalance_rest` warns too, once a call (`msoaxon.NotAtRestWarning`): it
only starts at v0. With the other membrane settings at their defaults it
goes back to about −68 mV within 5 ms, and from a v0 of about −62 mV up
that start fires a spike in its far axon; other settings can change both
(with `klt_to_leak="chord"` from −60 mV the soma falls to −81.7 mV and no
spike is fired). A search (a threshold, a rheobase, a window) refuses a
cell that fires so, with `FiresWithoutInputError`. It looks at every
compartment before the input starts, not only at the cell's `node`, and
counts as a spike a rise of at least 30 mV above the compartment's own
starting voltage with an upstroke of at least 100 mV/ms that reaches
−30 mV or more, whatever the search's criterion is. A slow drift is
searched, with the warning above. So is a cell that starts far below its
rest and only returns to it, such as `Multi(v0=-140.0)`. So is a cell at rest whose axon rests above its soma, such as
`Multi(v0=-80.0, node=45, membrane={"rebalance_rest": True})`, whose node
rests 11.82 mV above it. `ap_amplitude` measures a
cell off its rest by `peak_above_rest` from the soma's voltage just before
the step, since the soma has left v0 by then; where the cell starts at
rest, it is the peak above v0. A sweep over v0 so sees a jump at −68 mV:
0.13 mV for the default cell, and more where a membrane setting moves the
rest without `rebalance_rest` (2.24 mV with `soma_klt_scale=2`).

#### Gate, density and temperature settings

These gate knobs are for the cell-to-cell diversity along the frequency map
that the papers name (Baumann et al. 2013; Bondy et al. 2021; Nabel et al.
2019). All default to `msoAxon.m`'s literals, so nothing moves:

- `ih_density_scale` (× gh everywhere), `ih_vhalf` (mV, default −80.4) and
  `ih_tau_scale` (× the h activation time constant). `ih_slope` and
  `ih_tau_fit` reach the measured whole-cell curves ("Whole-cell h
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
  selects Nabel's own gate, part open near rest.
- `temperature` (°C, default 35), `q10` (default 3) and `q10_conductance`
  (default 2): every gate's time constant is divided by
  `q10 ** ((temperature − 35) / 10)`, on top of the Q10 factors `constants.py`
  already holds for `taup` and `taua`, and every voltage-gated density is
  multiplied by `q10_conductance ** ((temperature − 35) / 10)`. These are the
  two values Rothman & Manis 2003 suggested for scaling to 38 °C, as summarised
  by Manis & Campagnola 2018, who add that no data directly support them;
  applying the second to every voltage-gated density is this repo's reading.
  35 °C is `msoAxon.m`'s, so it changes no bit whatever the Q10s. The leak and
  the synaptic kinetics take no Q10. One rate Q10 for every channel and one for
  every density are assumptions, not data: the one MSO measurement is
  Mathews et al. 2010's Q10 of 3.3 for KLT activation, a single channel. Slower conduction also takes spike-site search past
  `initiation.py`'s `LEAD`, tuned to the default 0.35-0.4 ms: below about 30 °C
  the reported sites are wrong unless `lead` is raised to match.

The `Membrane` holds every density a run uses, and the capacitance, per
compartment: `mem.g_na`, `g_kht`, `g_klt`, `g_h`, `g_lk`, `g_m` and `cap`. The
morphology holds the ones they start from, and `membrane()` never changes it:
`mem.morph` is the very object it was given. So a membrane built from
`mem.morph` has only the settings asked for in that call. The numbers the Rust
right-hand side already takes from Python (`_fast._gating(mem)`) carry the
knobs, so `rust/` is unchanged, and `tests/test_fast.py` checks the Rust
right-hand side against the reference with every knob off its default.
`describe()` names the settings given.

The curve and density knobs (`na_act_*`, `ih_*`, `dendrite_kht_scale`)
move the model's rest. Without `rebalance_rest=True` the gates start at
`msoAxon.m`'s literals, so a model type that freezes a gate ignores the
matching knob (`na_act_*` in a frozen-m model) and the cell can drift from
`v0` or fire at zero input. Pair them with `rebalance_rest=True`, which
re-balances the leak at the new gates and keeps rest at `v0`.

### Two-compartment model (`two.two_cpt`, `TwoCpt.m`)

Soma (1) coupled to one axon compartment (`node`, 2 to 45), after Goldwyn,
Remme & Rinzel 2019. State: 11 = [V1, V2, w1, h1, w2, m1, m2, h2, p, a1, a2].
Currents are in pA. Every Na, KHT, KLT and h current has its value at rest
subtracted, so the model has no rest drift; z is held at z∞(v0) and τz is
unused; every gate starts at its exact steady state at v0. Integration:
BDF, RTOL = ATOL = 1e-8, max step 0.1 ms. Input: the soma if `input_node` is 1,
else the axon compartment. Each event in `Events` has its own node.
`EPSG`, `EPSGpair`, `Synaptic` and `SynapticPair` use the voltage where
they enter, like events. For axonal inputs this differs from `TwoCptODE.m`,
which uses the soma voltage.

The values below are `two.get_params(-68.0, node, 1, "active-full")`, which
is what the golden traces and the analyses use for nodes 3 and 5. A
`msoaxon.Two` at any other node needs its `gNa2` in `params` (#438), unless
its model type has no axonal Na and so does not use the value.

| Parameter | Node 3 | Node 5 | Source |
|---|---|---|---|
| r1, soma input resistance (passive) [MΩ] | 10 | 10 | `TwoCpt.m`; Goldwyn et al. 2019 give 8.5 (`two.GOLDWYN_2019`) |
| τ_est, passive soma decay [ms] | 0.71 | 0.71 | `TwoCpt.m`; Goldwyn et al. 2019 give 0.34 |
| couple12 (soma to axon) | 0.9762 | 0.779 | `Coupling.mat` (`data/coupling.json`, by node) |
| couple21 (axon to soma) | 0.2931 | 0.029 | `Coupling.mat` |
| area ratio, axon / soma | 0.002370 | 0.0002370 | derived: SA(node) / SA(1) |
| g_C, coupling [nS] | 41.06 | 2.967 | derived: (1000 / r1) couple21 / (1 - couple12 couple21), r1 in MΩ |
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

#### Settings of the two-compartment model

The coupling `node` looks up (forward and backward constants, the area ratio,
the KLT and h fractions and the axonal Na conductance) is a default, not a
limit: keyword-only arguments of `two_cpt` and `two.get_params` replace any of
it, each `None` keeping the lookup's value, so a call without them is not
changed.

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
| `soma_na_vhalf`, `axon_na_vhalf` | Na inactivation midpoint [mV] (default −62.5); see [Somatic spike](spike-and-resonance.md#somatic-spike) | finite |
| `klt_to_leak` | replace the soma's and the axon's KLT by a leak that keeps rest: `"chord"` adds the KLT conductance at rest, `"slope"` the slope of the model's own steady-state KLT current (z frozen at rest); `None` keeps KLT. Scaled by `klt1`, `klt2`. See [Resonance](spike-and-resonance.md#resonance) and [Inhibition](events.md#inhibition-the-ipsg-and-dt_inh) | `None`, `"chord"`, `"slope"` |

They are validated before any run. The coupling plane of Goldwyn et al. 2019 is
a sweep of `couple12` and `couple21`; searches take them in the cell's
`params` (`coincident_threshold(Two(params={"couple12": 0.5}), 0.1)`). Jing et al.
2025 ([doi](https://doi.org/10.1007/s10827-025-00902-9)) connect their soma and
AIS by an axial conductance g_ax of 56.4 nS, which multiplies the voltage
difference as `gC` does here. On node 3's constants that is
`two_cpt(..., 3, "active-full", ..., gC=56.4)`.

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
| `conserve_totals` | True | This package's choice, not the paper's construction: Lehnert et al. 2014 kept the soma's KLT ("The peak conductance at the somatic compartment was thereby identical to that of the simpler model"), gave h the same gradient, and then matched the input resistance and rest to the simpler model by adjusting the peak h and leak conductances. Neither option takes that last step. True scales soma and dendrite KLT and h by one factor so their totals equal the lumped soma's: soma g_KLT 1.55 → 2.942, g_h 0.02 → 0.03796; dendrite g_KLT 2.245, 1.308, 0.7617, 0.4436, 0.2584; g_h 0.02897, 0.01688, 0.009829, 0.005724, 0.003334. False keeps the soma's Table 2 densities (dendrite g_KLT 1.183, 0.6890, 0.4013, 0.2337, 0.1361) and halves total KLT |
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

The rebalanced control has -206.5 mV and 3793 pA (45 compartments,
without dendrites). The leak reversals follow from rebalancing and are not
measured values. The two-compartment `klt_to_m` variants only swap the channel.
Channel shifts, temperatures, a rest that is not uniform and the whole-cell h
and KHT presets (above) are refused.

The exporter raises `ValueError` for any field of `TwoCptParams`, `Membrane`,
`Morphology` or `constants.GateFits` that it does not export and that is not at
its default, including one it does not know. The exception is a list of fields
that it ignores, with the reason for each in the script: `couple12`, `couple21`,
`gTot1`, `gTot2`, `tau1` and `tau2`, which the model's equations do not use,
`Membrane.settings`, and `Morphology`'s densities, which the membrane's
replace, `jac`, `lateral` and `medial`. It also raises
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
equations at random states (dV/dt to a relative 1e-10 plus 1e-6 mV/ms, the gates'
rates to 1e-9 plus 1e-9 /ms), and the axial conductances under both simulators'
rules. With the `neuroml` dependency
group (`uv run --group neuroml pytest tests/test_export_neuroml.py`) it also
checks the schema and runs every file in EDEN 0.2.3, an independent simulator
with a fixed time step, a first-order method and single precision. Largest
difference from the numpy equations under scipy's BDF, which the package
held during the port, over all variants and recorded compartments [mV]:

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
by hand for every variant, is within 0.0007 mV of msoaxon's own voltages
(version 2's solver, 2.0.0rc2.dev0, tolerance 1e-9, 31 Dec 2026) for
`two_node3`, 0.007 mV for `multi` and 0.02 mV for every other variant, except
for the 45-compartment Kv7 variants' spikes at node 45: 0.106 (`klt_density`)
and 0.095 mV (`jing_21.9nS`). The files themselves ask for a fixed step of
0.5 µs, and NEURON then uses a first-order method: the axon's spike is up to
1.5 mV (`two_node3`) and 11 mV (`multi`, node 45) off, everything else up to
0.17 mV.

Against the scipy runs of the table, the same runs in NEURON are within
0.02 mV, with the same exception: 0.10 and 0.09 mV. That is NEURON's
integration error: at a tolerance of 1e-10 they are 0.011 and 0.009 mV.

On Linux, EDEN 0.2.3 (the version in `uv.lock`) crashes with a segmentation
fault where glibc is newer than 2.28, its own version, as on Ubuntu 24.04. The
EDEN tests then fail. The nightly CI job therefore runs them in an AlmaLinux 8
container.

`scripts/neuroml_deposit.py` builds the folder that is published: every variant
with msoaxon's own voltage curves and check files for Open Source Brain's OMV, a
README, the licence (`GPL-3.0-only`), the metadata for citing it and checksums.
The steps of publishing are at the top of the script. The folder will be a
repository of its own, `JJBalisan/msoaxon-neuroml` on GitHub, and a record on
Zenodo. Neither exists yet. Besides the sources of the two models, the folder
cites Scott et al. 2010 and Jing et al. 2025, which its `scott_na`,
`klt_to_m` and `kv7_deprivation` variants take values from.

The 45-compartment defaults start from `msoAxon.m`'s rounded gates, NeuroML
from the steady state; the comparisons start both at the steady state. The
package's own start differs from it by up to 0.3 mV while it settles.

### Stimuli

| Stimulus | Parameters | Source |
|---|---|---|
| `EPSG`, `EPSGpair`, `EPSGbilateral` | Unitary conductance g (e^(-t/τdecay) - e^(-t/τrise)) / peak, peak normalised to 1 (time constants less than 25% apart take the difference as −e^(-t/τdecay) expm1(−t (τdecay − τrise) / (τrise τdecay)), the same function without the loss of digits, up to the alpha function of equal ones); `epsg_tau` = (0.1, 0.18) ms; reversal 0 mV; amplitude `amp` in nS | Franken et al. 2015 waveform, as used in the MATLAB; Myoga et al. 2014 used a decay of 0.3 ms |
| `Events` | The same waveform for each `Event`, with its own peak `g` in nS and time constants; `amp` is a number without a unit that multiplies every `g`: an event gives `amp * g * (e_rev - v) * epsg_unitary(t - onset, tau)` pA, with v its compartment's voltage | as above |
| `Events` inhibition (`synaptic.ipsg`) | τ = (0.28, 1.5) ms, reversal -80 mV, 40 nS (papers span 30 to 60) | Roberts et al. 2013; Myoga et al. 2014; slice values |
| `Synaptic`, `SynapticPair` | Gammatone-filtered, rectified noise convolved with an EPSG: `syn_freq` 350 Hz, `gE` 1.3e7 (arbitrary units), `VsynE` 0 mV, seed 1396, `diff` 1.0 ms | `Synaptic.m` (numpy's RNG, so statistically equal to MATLAB's, not identical) |
| `step`, `ramp`, `ramp2`, `sine` | Current `amp` [pA]; sine at `sine_freq` = 200 Hz, half-wave rectified in both models: `amp` max(0, sin(2πf(t − `start`)/1000)), with t in ms and f, the `sine_freq`, in Hz, so the half where the sine is negative is zero (for a negative `amp` too) and the mean over a whole cycle is `amp`/π | `msoAxon.m`, `TwoCptODE.m`; windows differ between the models (table above `two.applied_current`). In a `Multi` away from the soma, see `input_scaling` below |

The conductance table of `Synaptic` and `SynapticPair` ends at
`SynParams.t_end`, with no input after it: its grid of 0.01 ms steps keeps the
points up to `t_end`, as MATLAB's `0:dt:t_end` does, so an end between two
points ends the input at the one before. Left out, that is 20 ms, whatever the
run's length: if it then ends before both the stimulus and the run, the run
issues `msoaxon.ShortInputWarning`, once per call site (in the parent process,
for `batch` and `map_tasks`). Give `t_end`, the run's length or the shorter one
you mean, to silence it. A run with no `syn` at all gets a table of its own
length.

A `sine` of very high frequency makes a long and large run. While it is on,
each solver step is held to a quarter of its period (up to the rounding of the
times), so that no half-wave is stepped over, whatever the tolerance: about 4 ×
`f` × (time on in ms) / 1000 steps or more, and the run keeps a row for each.
1e8 Hz for 5 ms are 2 million rows:
0.19 GB for a `Two` (96 bytes a row) and 5 GB for a default `Multi` (2.5 kB a
row), and up to about three times that while it runs. From about a million such
steps on, the run issues `msoaxon.StimulusWarning` before it starts, with the
frequency, the steps and the memory; a search does so once. Nothing is refused.
So fast an input is hardly worth its cost: from about 100 kHz the soma follows
only its mean, and a `step` of `amp`/π gives the same rise to about 1%.

In the 45-compartment model only the EPSGs (`EPSG`, `EPSGpair`,
`EPSGbilateral`, `Events`) enter a compartment other than the soma as their
arguments say. `msoAxon.m` divides the other inputs by the soma's area, and
that is kept (docs/validation.md, "Quirks kept on purpose"):

- A `ramp`, `ramp2` or `sine` at another `input_node` puts `amp` times that
  compartment's area over the soma's into it: in the default morphology
  `amp`/422 at compartment 3, the distal AIS, and `amp`/4220 at a node of
  Ranvier (another morphology has other areas, and so other factors). For
  `amp` pA there, multiply `amp` by that number.
- A `Synaptic` or `SynapticPair` input away from the soma is scaled the same
  way: its conductance there is 1/422 of the table's at compartment 3 of the
  default morphology.
- A `step` enters the soma, whatever `input_node` is.

Such a run issues `msoaxon.StimulusWarning` with the factor, and its result
is as before. This is `input_scaling="area"`, the default of `msoaxon.run` and
`multi.mso_axon`. `input_scaling="none"` gives the whole input at `input_node`,
with no warning about the site: all of `amp` [pA] for a `step`, `ramp`, `ramp2`
or `sine`, and for `Synaptic` and `SynapticPair` the whole conductance of the
table, the total that the soma gets at `input_node=1` (not one per area). At
the soma it changes no bit, and the EPSGs and `Events` are whole either way.
See [the step example](inputs.md#choose-where-the-input-enters).

`"none"` is for a `Multi` only. In the two-compartment model an `input_node`
other than 1 gives the axon compartment the whole current. No analysis function
and no published number uses a current away from the soma.

A second stimulus site a call would not use (`input_node2`) is an error
(#281); an `input_node` it would not use is not: a `step` away from the soma
warns as above, and `Events` ignores it. The coincidence
functions take no `stim` (#323): `input_node2` puts the second EPSG
of the pair at another site, and without it both enter at `input_node`; with
`dt_inh` / `inh` in `coincidence_window` and `spike_probability` it splits their pair over two
sites. The sites are for calls without `events=`: with them, which bring their
own compartments, `input_node2` and an `input_node` other than 1 raise, unless
the criterion of `coincident_threshold` or its curve is a `Relative` one, whose
reference spike is measured with the pair at those sites. Without them a
`Relative` criterion's reference follows the events: a `PairSource`'s own
time constants and compartments, with its pre-pulses and inhibition; for a
tuple of events the pair read from its excitatory events; a source that is a
function of your own keeps the call's pair (#428; the table in
[The reference spike of a relative criterion](spike-criterion.md#the-reference-spike-of-a-relative-criterion)).

A spike is counted at the cell's `node`, compared with the soma. An input that
enters the axon beyond that compartment can fire the axon further down without
meeting the criterion there. For `coincident_threshold` with the default cell,
whose `node` is 3: at delay 0 ms, with the other arguments at their defaults,
`input_node=3` gives 3.5310 nS and `input_node=4` is a `ValueError` that names
the compartments that met the criterion. With `Multi(node=10)`, `input_node=4`
gives 0.9897 nS. For an input in the axon, give the cell a `node` beyond the
input.

`coincident_threshold` raises that error where its search finds nothing at the
`node`, but in a run at the largest amplitude that ran another compartment of
the axon stood the criterion above the soma and above its own start at one
moment (#506). That must come from the input: the cell is run once more without
it, and only what stands the criterion higher than in that run counts (#476). A
spike that the input only moves to another time does not. To tell, the peaks of
the two runs are matched by height, the highest with the highest and so on, and
one of them must be the criterion above its match. So a drift, a spike or
repeated firing that the axon has by itself also gives `inf`: with
`Multi(v0=-60.0)`, `events=synaptic.PairSource(start=0.1)` and `ceiling=0.3` the
answer is `inf`, although compartment 45 spikes. The error can
also come from an input at the soma: with a short AIS
(`multi.with_axon(ais_length=5.0)`), or with a `ceiling` just below the
threshold at the `node`. A compartment close to the input can meet the
criterion by the input alone, with no spike. `inf` stays the answer where no
compartment met the criterion, and for a cell with no sodium current, which
cannot fire. With `ceiling=math.inf` it comes with a `SearchLimitWarning`.

The other searches (`coincident_threshold_curve`, `lowest_threshold`,
`coincidence_window`, `rheobase_current` and the resonance searches) return
`inf` in both cases: there it means that no amplitude tried met the criterion
at the cell's `node`, and the axon may have fired elsewhere. The same spike test
is used by them and by `spike_probability`.
