# Somatic spike and resonance

## Somatic spike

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
  The measured fall is smaller: dendrotoxin-K lowered the threshold current
  from 2.7 ± 0.19 to 0.9 ± 0.09 nA in the same five P20–21 cells (Scott et
  al. 2005, Results and Fig. 5D,F).
- **Valid range: about 1.4× to 4.6× rheobase** (multi and two models, 10 mV
  criterion). `ap_amplitude` returns `distinct=True` there. Outside it the
  step still fires but `distinct` is `False`, and `amplitude`, `t_inflection`
  and `v_inflection` are `nan` (`fired` is `True`, `peak_above_rest` and
  `t_spike` stay valid, and so does `trace`, which is kept only with
  `with_trace=True`). Below rheobase `fired` is `False` and every number is
  `nan`. The inflection is distinct when the d²V/dt² peak in the search window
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
  `max_step` 3, 4, 6 and 7 µs instead of 5 moves its values by up to 0.0004 mV
  (0.0001 mV in 1.x's exact mode). Over every amplitude on this page, 1.x's
  three modes at tolerances of 1e-8, 1e-9 and 1e-10 differ by up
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
  rests with about 8× the available somatic Na that was measured. −62.5 mV
  (slope 7.77) is Scott et al. 2010's own model, in their appendix; Lehnert et
  al. 2014 took "the specific model for the sodium channel" from Scott 2010,
  and `msoAxon.m` from Lehnert. Why Scott's model sits 15 mV above Scott's
  measurement, the paper does not say. `two_cpt` has the same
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
  both models, V½ at the soma only: `uv run
  scripts/na_availability.py`, 3.5 s wall on 4 vCPUs (commit,
  tree and every run's command under "Provenance of the #77, #78 and #79
  tables" in [Events, inhibition and deprivation](events.md)). It matches the earlier exact-mode run on 1.12.1 to the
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
    rebalance (#128). Scott 2010 measured −77 mV in somatic patches and used
    −62.5 mV in their model, which Lehnert 2014 took over (`msoAxon.m` uses
    it in every compartment).
- `rebalance_rest`: sets the leak reversals so the soma rests at `v0`, with
  every gate at steady state. Without it, removing KLT makes the cell fire
  with no input. The soma, AIS and any dendrites are rebalanced to `v0` and the
  axon's internodes and nodes to `axon_rest` (default −68 mV, `msoAxon.m`'s
  rest; at `v0 = −68` the whole cable is rebalanced to `v0`, as before). When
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
  cell that fires so, with `FiresWithoutInputError`: it looks at every
  compartment before the input starts, not only at the cell's `node`, and
  counts one as having crossed the criterion if it has risen above its own
  starting voltage, and above the soma by more than it stood above it at the
  start, both by more than the criterion (a criterion on voltages: a slow
  drift that large is refused too, and a spike with which the soma rises can
  be missed; a test for the spike itself is #476). A cell at rest whose far axon rests above its soma is not
  refused by this, nor one whose soma only falls; the older check at the
  cell's own `node` has no such allowance, and refuses
  `Multi(v0=-80.0, node=45, membrane={"rebalance_rest": True})`, whose node
  rests 11.82 mV above its soma. `ap_amplitude` measures a
  cell off its rest by `peak_above_rest` from the soma's voltage just before
  the step, since the soma has left v0 by then; where the cell starts at
  rest, it is the peak above v0. A sweep over v0 so sees a jump at −68 mV:
  0.13 mV for the default cell, and more where a membrane setting moves the
  rest without `rebalance_rest` (2.24 mV with `soma_klt_scale=2`).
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
    the synaptic kinetics take no Q10. One rate Q10 for every channel and one for
    every density are assumptions, not data: the one MSO measurement is
    Mathews et al. 2010's Q10 of 3.3 for KLT activation, a single channel. Slower conduction also takes spike-site search past
    `initiation.py`'s `LEAD`, tuned to the default 0.35-0.4 ms: below about 30 °C
    the reported sites are wrong unless `lead` is raised to match.

  The `Membrane` holds every density a run uses, and the capacitance, per
  compartment: `mem.g_na`, `g_kht`, `g_klt`, `g_h`, `g_lk`, `g_m` and `cap`. The
  morphology holds the ones they start from, and `membrane()` never changes it:
  `mem.morph` is the very object it was given (#322). So a membrane built from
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

The defaults are `msoAxon.m`'s membrane, unchanged.

## Resonance

`uv run scripts/resonance.py` reproduces this; `figures/resonance/` gets the
curves and a JSON. `--quick` is a smoke test.

Mikiel-Hunter, Kotak & Rinzel 2016
([doi](https://doi.org/10.1371/journal.pcbi.1005166)) give three frequencies for
their gerbil MSO model at 35 °C, all KLT dependent: **242 Hz** subthreshold
resonance, **285 Hz** spike resonance and **317 Hz** for the EPSC-train
threshold minimum. The old row of the table in
[Other benchmarks](literature.md#other-benchmarks) gave the model's 400–500 Hz
from `BinarySearch.m`'s `sine` sweep, which stops after one half-cycle
(`start + 1/(2f)`; thresholds 4.2–4.3 nA at 400–600 Hz, lowest at 500 Hz in
both models), and set it against the subthreshold number: a single pulse's
width against a resonance, a mismatch of measure.
`msoaxon/resonance.py` measures all three the way the paper does:

- **Subthreshold:** the soma's impedance from a 20 pA rectified `sine` at one
  frequency per run (no chirp: a new stimulus would need the Rust side). The
  half-wave sine is I/π + (I/2) sin ωt plus even harmonics, so over whole cycles
  the response at the fundamental, divided by the stimulus's own, is the
  impedance. It changes by at most 2% when one setting is changed at a time (5 to
  80 pA, 30 to 100 ms of settling, 4 to 20 cycles; 20 to 800 Hz, both models) and
  by at most 0.5% at 350 Hz; with several changed together, by up to 3.5% at 20
  Hz. The solver's largest step, a 64th of the period, adds a smaller error:
  against a step 8 times finer, |Z| reads 0.03 to 0.09% low (20 to 800 Hz,
  both models; 0.07% on average), and the amount changes from one frequency to
  the next, a ripple of about 0.06%. The peak is broad, so a small change in
  the measured |Z| can move the resonance frequency a little: with a
  largest step of 0.002 ms, `f_res` of the default scan moved by 0.6 Hz
  (45-compartment) and 0.1 Hz (2-compartment).
  The same read makes these numbers differ a little between platforms
  ([#518](https://github.com/JJBalisan/msoaxon/issues/518)). The impedance is
  read by linear interpolation between the adaptive solver's steps, and where
  the steps fall differs in the last bit from one platform to another.
  Between Linux and Windows this was measured for one number: |Z| of the
  2-compartment model at 350 Hz differs by 1.7 parts in 10,000. The rest was
  measured on Windows, by changing `v0` or the solver's tolerance in their
  last bits, which moves the steps too; another platform is expected to act
  like such a change. |Z| then moved by several parts in 10,000: by 5.2 for
  the 2-compartment model at 200 Hz, by 3.0 for the 45-compartment at 350 Hz,
  and by 6.2 for the 2-compartment at 199 Hz. `f_res` moved
  by about 1 Hz, and each of the table's three printed one lower: the
  45-compartment's went from 363.3 to 362.2 Hz, the rest-rebalanced one's
  from 366.8 to 366.3 Hz and the 2-compartment's from 354.92 to 354.45 Hz.
  These are examples from the cases tried, not bounds. In
  those cases Q and the input resistance kept the digits in the table, and
  the table's threshold frequencies their whole hertz. A threshold printed
  with more digits can change in its last one (see the sine scan's example
  below). On one platform the results are the same from run to run, in one
  process or several. A read that does not depend on the steps is planned.
  Q is the peak over |Z| at 20 Hz, not over the input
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
  pass. The parabola gives the frequency only (`f_best`, `f_res`). The value
  beside it (`threshold`, `z_peak`, and so `dip` and `q`) is the best run's, at
  a frequency nearby: for a threshold result `r`,
  `r.freqs[r.thresholds.index(r.threshold)]`. For `Two()` with
  `freqs=(300, 400, 500), n_fine=3, dur=20, rel_tol=1e-2` the sine scan gives
  437.5 Hz and 3488.1 pA, the run at 450 Hz; a run at the unrounded fitted
  frequency (`r.f_best`) needs about 3469 pA.
  The last printed digit of each can differ on another platform: with
  the solver's tolerance changed in its last bit, 3488.1 read 3488.2 pA.
- **Firing ranges (#305):** near resonance a train has no single threshold. The
  45-compartment cell fires in several ranges of the amplitude, with gaps
  between them, and the ranges get narrower without end: one measured is
  0.0005% wide. Which of the narrowest fire differs between the solvers. The
  threshold reported is therefore the lower edge of the lowest range found that is
  at least **0.1%** wide (`_bisect.MIN_WIDTH`, over that edge). **Narrower ranges exist
  below it and are left out on purpose.** A range almost exactly 0.1% wide can
  tip either way, and where a range crosses that width the curve steps from one
  frequency to the next, by up to 1.4% in the 45-compartment cells. The result
  is inf where only narrower ranges fire up to the search's ceiling.
  `_bisect.lowest_crossing` defines the width.
- **What the search can still miss (#557):** it does not test every amplitude,
  so it does not promise the lowest of all ranges 0.1% wide. A range 0.111% wide
  or wider that lies wholly in the 0.32% below the value returned is always
  found (the width is tested from a value up to `rel_tol`, at most 0.01%, above
  the range's edge, so one 0.1% to 0.11001% wide can fail the test). Further
  down the search passes over steps of 0.32% where the peak without a spike is
  under 8 mV (80% of the criterion) and rises with the amplitude. It stops at
  the first of these with a peak under 6 mV, or about 5.3% down. A range that
  lies there is missed, and the threshold is then too high. When the search
  passed over such steps right below the value too, it was up to 0.37% too high
  in 1 of 295 searches with random cells and trains, and in 11 of 450 around one
  cell where that was known to happen. With the present rule none of these 745
  missed a range that a scan of every step of 0.08% down to 5.3% finds.
- The thresholds below follow this rule. Checked in 1.x's exact
  mode, the printed values are the same.

| | R_in (steady) | Subthreshold resonance, Q | Spike resonance | EPSG-train minimum |
|---|---|---|---|---|
| Mikiel-Hunter 2016 (model, 35 °C) | | 242 Hz, 1.88 | 285 Hz | 317 Hz |
| 45-compartment (`msoAxon.m`) | 2.5 MΩ | 363 Hz, 2.79 | 428 Hz | 427 Hz |
| 45-compartment, rest rebalanced | 2.4 MΩ | 367 Hz, 2.82 | 438 Hz | 430 Hz |
| 45-compartment, KLT frozen at its resting conductance (`klt_to_leak="chord"`) | 9.1 MΩ | none (low-pass) | none (rises with frequency) | none (falls to 800 Hz) |
| 45-compartment, KLT replaced by its slope conductance (`klt_to_leak="slope"`) | 2.6 MΩ | none (Q 1.00) | none (2% dip at 154 Hz) | none (flat) |
| 2-compartment (`TwoCpt.m`) | 2.4 MΩ | 355 Hz, 2.76 | 429 Hz | 419 Hz |

The three subthreshold resonance frequencies can differ by about 1 Hz between
platforms: in the cases tried each printed one lower (362, 366 and 354 Hz).
See "Subthreshold" above.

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
  and prints in each arm's summary line. Away from
  the dip a train needs the single-event threshold, so the membrane does not
  sum EPSGs at rates that do not match its ring.
- **Train length:** from 50 to 500 ms (the paper's) the 45-compartment thresholds
  fall 0–12% (sine, most at 100 Hz) and 0–4% (EPSG); the 2-compartment ones do
  not move, except the sines at 100 Hz (down 5%) and 150 Hz (down 3%). The
  45-compartment minima move from 428 to 424 Hz (sine) and 427 to 424 Hz (EPSG).
- **Not done:** the paper's dV/dt criterion, hyperpolarising half-cycle scaling
  (0.5) and 0.3 ms EPSC are not reproduced; the repo's criterion, a rectified
  sine and the repo's EPSG are used. The two-compartment model has the same
  substitution (`two_cpt(klt_to_leak=...)`: the soma's and the axon's KLT
  become leak, rest kept because the model subtracts each current's resting
  value). `scripts/resonance.py` has an arm for each, outside `--quick` (they
  take minutes there), but their results are not in the table above.

With `klt_to_leak` the leak is in the `Membrane` (`mem.g_lk`): pass `mem` to
`mso_axon`. Its morphology alone has the original leak, and KLT.
