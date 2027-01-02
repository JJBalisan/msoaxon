# Moving from msoaxon 1.x to 2.0

For scripts and results of msoaxon 1.14.0.

## The main steps

1. Install `msoaxon-core` (see "Installing").
2. Remove `mode=`, `MSOAXON_MODE=exact` or `fast`, `--mode` and any filter
   for `msoaxon.DriftWarning`.
3. Give each function a cell, `Multi(...)` or `Two(...)`, in place of
   `"multi"` or `"two"`, `v0`, `node`, `mem=` and `model_kw`.
4. Use the new names of the table below. An old name raises Python's plain
   error for an unknown name (`AttributeError`, `ImportError` or
   `TypeError`); the table says what replaces it.
5. Where a function returned a dict, read the result by field:
   `r.amplitude`, not `r["amplitude"]`; `r._asdict()` gives the dict. A
   result that was a tuple still unpacks and indexes. `ap_amplitude` has an
   eighth field, `fired`, so unpacking seven values fails. `msoaxon.run` and
   `halving_threshold` return ordinary tuples.
6. Look for the lines that fail without an error ("Lines that run but mean
   something else").

## Installing

Installing msoaxon from PyPI installs `msoaxon-core` too. msoaxon needs it
at its own version: without it `import msoaxon` fails and says how to repair
that. Remove the old package first: `uv pip uninstall msoaxon-fast`. Never run
`pip install msoaxon-fast`: this project has not put that name on PyPI and
never will, so whatever is there is somebody else's code.
[The Rust engine](rust.md#the-rust-right-hand-sides) says how to install
from a checkout, with and without cargo.

## Old name, new call

After the cell and the one or two arguments that every call needs, all
else is given by keyword.

| 1.14.0 | 2.0 |
|---|---|
| `"multi", node=3, v0=-68.0, mem=multi.membrane(-68.0, ih_density_scale=1.5)` | `Multi(v0=-68.0, node=3, membrane={"ih_density_scale": 1.5})` |
| `"two", model_kw={"gC": 56.4, "tol": 1e-5, "model_type": "active-H"}` | `Two(params={"gC": 56.4}, tol=1e-5, model_type="active-H")` |
| `model_kw={"max_step": x}` | `max_step=x`, a keyword of the function (`resonance.best_frequency` takes it in `kw=`). Of the functions that take a cell, only `msoaxon.run` takes `stop_on_spike` |
| `_dispatch.run_model("two", stim, start, stop, I, node, t_end, v0, input_node)` | `msoaxon.run(Two(v0, node), stim, start, stop, amp, t_end, input_node=input_node)` |
| `coincidence.threshold("two", 0.1)` | `coincidence.coincident_threshold(Two(), 0.1)` |
| `coincidence.threshold_curve("two", delays)` | `coincidence.coincident_threshold_curve(Two(), delays)` |
| `coincidence.half_width(delays, thresholds, margin)` | `coincidence.threshold_curve_width(delays, thresholds, margin)` |
| `coincidence.window("two", margin, threshold0=th)`, a tuple | `coincidence.coincidence_window(Two(), margin, threshold=th)`, a `Window(width, threshold)` |
| `coincidence.window_edges("two", margin, events=f)` | `coincidence.coincidence_window_edges(Two(), margin, events=f)` |
| `coincidence.best_delay("two")` | `coincidence.lowest_threshold(Two())`, a `LowestThreshold(delay, threshold)` |
| `coincidence.spike_height("two")` | `coincidence.axon_spike_height(Two())` |
| `coincidence.resolve_criterion(c, "two")` | `coincidence.spike_criterion(Two(), c)`: the cell comes first, also where 1.14.0 had the new name |
| `coincidence.calibrate_gna2(target, node, v0, model_kw={"gC": 56.4})` | `coincidence.calibrated_gna2(Two(v0, node, params={"gC": 56.4}), target)`: the cell comes first and holds the settings, `tol` and `model_type` as its own arguments; `max_step` is the function's |
| `coincidence.probability_trials("two", delays, amplitude)` | `coincidence.spike_probability(Two(), delays, amp)` |
| `coincidence.trial_spikes("two", event_lists)` | `coincidence.spiking_trials(Two(), event_lists)` |
| `coincidence.bilateral_probability("two", delays)` | `coincidence.bilateral_spike_probability(Two(), delays)` |
| `coincidence.fibre_window_trials("two", delays)` | `coincidence.fibre_window(Two(), delays)`, a `FibreWindow(probability, summaries)` |
| `coincidence.itd_sweep("two", itds)` | `coincidence.itd_tuning(Two(), itds)`, an `ItdTuning(probability, summary)` |
| `coincidence.prepulse_thresholds("two", pre_dts)` | `coincidence.prepulse_coincident_thresholds(Two(), pre_dts)`, a `PrepulseThresholds(baseline, thresholds)` |
| `somatic.fires("two", I)` | `somatic.step_fires(Two(), I)` |
| `somatic.response("multi", I)`, a tuple | `somatic.step_response(Multi(), I)`, a `Response(spiked, peak)` |
| `somatic.rheobase("two", rel_tol=1e-3)` | `somatic.rheobase_current(Two(), rel_tol=1e-3)` |
| `somatic.spike_amplitude("two", I)`, a dict with `trace`, or `None` | `somatic.ap_amplitude(Two(), I, with_trace=True)`, always a `SpikeAmplitude` |
| `measure.passive_step("multi", -60.0, I=-5.0)`, a dict | `measure.passive_response(Multi(v0=-60.0), amp=-5.0)`, a `Passive(rin_steady, rin_peak, tau)` |
| `measure.soma_on_grid(t, x, v0, t0, t1)` | `measure.soma_voltage(t, x, v0, t0, t1)`, a `SomaGrid(t, v)` |
| `measure.curve_summary(x, p)`, a dict | `measure.tuning_summary(x, p)`, a `Tuning` |
| `measure.train_rin("two", rate=x)`, a dict | `measure.train_resistance(Two(), freq=x)`, a `TrainResistance` |
| `initiation.find_spikes(t, x, morph)` | `initiation.spike_sites(t, x, morph)` |
| `initiation.group_fractions(spikes, morph)` | `initiation.site_fractions(spikes, morph)` |
| `initiation.sustained_input(t_end=40, g_e=5e6, tol=1e-4)` | `initiation.initiation_fractions(Multi(tol=1e-4), g_e=5e6, t_end=40)`: a `Multi` only. `Fractions` is a named tuple |
| `resonance.sample_times(f)` | `resonance.impedance_times(f)` |
| `resonance.impedance("multi", f, node=5)` | `resonance.soma_impedance(Multi(node=5), f)`; `cycles` is 2 at least; with an `amp` below 1 pA, what the sine adds to the fitted response must be at least 1e-6 mV and ten times the fitted drift without the sine |
| `resonance.sine_threshold("two", f, dur=50.0)` | `resonance.sine_threshold_current(Two(), f, dur=50.0)` |
| `resonance.epsg_train(rate, dur, node)` | `resonance.epsg_train_events(freq, dur=dur, input_node=node)` |
| `resonance.epsg_train_threshold("two", rate)` | `resonance.epsg_train_threshold_conductance(Two(), freq)` |
| `resonance.scan(fn, "two", freqs, True, key=abs)`, a dict | `resonance.best_frequency(fn, Two(), freqs, maximum=True, key=abs)`, a `Scan` |
| `resonance.subthreshold("two", freqs=...)`, a dict | `resonance.subthreshold_resonance_scan(Two(), freqs=...)`, a `SubthresholdResonance` |
| `resonance.spike_resonance("two", freqs=...)`, a dict | `resonance.spike_resonance_scan(Two(), freqs=...)`, a `ThresholdResonance` |
| `resonance.epsg_resonance("two", rates=...)`, a dict | `resonance.epsg_resonance_scan(Two(), freqs=...)`, a `ThresholdResonance` |
| `threshold.binary_search(stim_type, n_points, node, factor, max_I, ...)` | `threshold.halving_threshold(...)`, the same by position, with `model_kw` by keyword as before; by name `stim`, `criterion` and `max_amp` |
| `stim="EPSGbilateral", input_node=a, input_node2=b` in `coincidence` | `input_node=a, input_node2=b`: a second site makes the pair bilateral. No `stim=` |
| `multi.mso_axon(stim_type=..., I=...)`, `two.two_cpt(...)` | `stim=` and `amp=`; by position nothing changes |
| `resonance.impedance_times(f=x)`, `resonance.soma_impedance(cell, f=x)`, `resonance.sine_threshold_current(cell, f=x)` | `freq=x` |
| `coincidence.spike_probability(cell, delays, amplitude=x)` | `amp=x` |
| `rate=` of `synaptic.epsc_train`, `factor=` of the `spiking` functions | `freq=`, `criterion=` |
| `synaptic.SynParams(freq=x)`, `SynParams(f=x)` | `SynParams(syn_freq=x)`, `SynParams(sine_freq=x)` |
| `Window.th0`, `WindowEdges.th0`, `WindowEdges.best`, `PrepulseThresholds.th0` | `.threshold`, `.threshold`, `.delay`, `.baseline` |
| `mem.key`, `mem.key[0]`, `mem.morph_key`, `multi.Applied`, `Morphology.applied` | `mem.settings`, `mem.v0`, `mem.morph`, `mem.settings`, `mem.settings` |
| `mem.morph.g_na` (and `g_klt`, `g_h`, `g_kht`, `g_lk`, `cap`) | `mem.g_na`: `mem.morph` holds the values the membrane started from |

Gone, with nothing in their place: `multi.axial_current`,
`multi.external_current`, `multi.bilateral_current`, `multi.events_current`,
`two.event_currents`, `synaptic.event_currents` and `constants.h_open`
(`msoaxon-core` computes them inside a run); `initiation.LAG`,
`initiation.PEAK_FRAC`, `initiation.PAD`, `initiation.STAND_OUT` and
`initiation.SPACING` (they set nothing); `multi.warn_if_unknown` (delete the
call); `msoaxon.DriftWarning`; `Stimulus.t_end_local`; and the `mode` of
`plotting.meta()`. The MATLAB files are at the tag `v1.14.0` only; the three
`.mat` files are in `tests/data/matlab/`.

Of the model constants in `constants`, `multi`, `two` and `synaptic`, a
script may still set six: `multi.V_NA`, `V_K`, `V_H` and the Q10 factors
`constants._P_TEMP`, `_A_TEMP` and `_U_TEMP`. Any other is refused with an
error that names the argument to use instead
([The models](models.md#model-descriptions)). Pass analysis settings as
arguments. Assigning `coincidence.FACTOR = 20` gives no error; it leaves the
default criterion of `coincident_threshold` at 10 mV and can change the
reference spike of a `Relative` criterion. For a criterion of 20 mV, give
`criterion=20`.

Some model constants have no argument: the soma's area, length and
cross-section (`constants.SA`, `L`, `L_CM`, `SA_CM`, `XA`, `XA_CM`, `R_CYL`)
go together into the axial coupling. `dataclasses.replace(m, sa=...)` changes
the membrane area only. For 20% more soma area:

```python
import dataclasses

from msoaxon import multi

m = multi.with_axon()
sa = m.sa.copy()
sa[0] *= 1.2
larger = dataclasses.replace(m, sa=sa)
step = "step", 5, 8, 1500, 3, "active-full", 12, -68, 1
t, x = multi.mso_axon(*step, morph=larger)
```

The soma's peak, `x[:, 0].max()`, is -62.697998 mV. In 1.14.0, set
`constants.SA = constants.SA.copy()`, then `constants.SA[0] *= 1.2`: the same
step with `morph=multi.with_axon()` gives -62.697996 mV. The first axial link is
0.08% different, so it is not the same model.

## Lines that run but mean something else

- `Multi(morph=mem.morph)` and `multi.mso_axon(..., morph=mem.morph)` run the
  plain cell, without the membrane's settings. Write `Multi(morph=cell,
  membrane={...})` and `multi.mso_axon(..., mem=mem)`.
- `morph.jac * other` multiplies entry by entry: `jac` is a
  `scipy.sparse.csc_array`. Write `morph.jac @ other`.
- `r is None` and `r.amplitude is None` are never true for `ap_amplitude`.
  Write `not r.fired` and `not r.distinct`; a missing number is `nan`.
- `case Window(width=w, th0=t)` in a `match` no longer matches. Write
  `threshold=t`.
- `inh=0` ran the default inhibition and `syn=0` the default input. Both are
  a `TypeError` now, as is `True`, text or a `Fraction` for a number
  ([The Python port](port.md#the-new-api)).

## Numbers that change

With the same versions of numpy and scipy, most calls give the numbers of
1.14.0's `"native"` mode. The table gives the main causes of a difference;
the [changelog](../CHANGELOG.md) has the rest. 1.14.0 ran exact mode by itself
where `msoaxon-fast` was not installed. The last digits of a number can
differ between platforms.

| Cause | Example | 1.14.0 | 2.0 |
|---|---|---|---|
| Exact or fast mode: the fifth to seventh digit | soma peak of `multi.mso_axon("EPSG", 5, 10, 60, 3, ...)` | −57.831051 mV | −57.831153 mV |
| | coincident threshold of `Multi()`, delay 0, `rel_tol=1e-3` | 48.007661 nS | 48.007855 nS |
| | rheobase of `Two()`, `rel_tol=1e-3` | 3851.486 pA | 3851.501 pA |
| Sine and EPSG-train thresholds: `rel_tol` is 1e-4 at most, and the result is the lower edge of the lowest firing range found that is at least 0.1% wide | defaults, `Two()`: sine at 300 Hz; EPSG train at 400 Hz | 4486.32 pA; 84.161 nS | 4484.96 pA; 84.140 nS |
| | EPSG train at 420 Hz, `Multi(membrane={"rebalance_rest": True})`, `rel_tol=1e-4` | 82.99 nS | 83.43 nS |
| The impedance reads the voltage by a cubic spline | `abs(Z)` of `soma_impedance`; `f_res` | | about 0.07% higher; within about 0.6 Hz |
| No settled stop: a run that does not spike goes to its end ([Validation](validation.md#deliberate-differences)) | pair threshold of `Two(node=45, params={"gNa2": 140.0})` | 8.86 nS | 2.77 nS |
| | rheobase of `Multi(node=5)`: another value inside `rel_tol` | 3565.01 pA | 3564.83 pA |
| A `Relative` criterion measures its spike with the call's own sites, inhibition and `epsg_tau` | `coincidence.window("multi", 0.03, dt_inh=-0.2, criterion=Relative(0.5), input_node=3, delay_tol=1e-3, rel_tol=1e-3)` | 144.351 µs, 7.0573 nS | 134.677 µs, 3.2838 nS |
| Two different sites: the window adds both edges, and each EPSG stays at its site | `coincidence_window(Multi(), 0.1, input_node=1, input_node2=2)` (1.14.0: with `stim="EPSGbilateral"`); sites exchanged | 1.3236 ms; 0.2178 ms | 0.7707 ms; 0.7707 ms |
| `lowest_threshold` with a `span` above 0.5 ms checks a grid of delays | `lowest_threshold(Two(), span=3.0)` | 84.1 nS at 2.35 ms | 47.757 nS at 0.0007 ms |
| With a given `threshold`, the width is nan if (1 + `margin`) × `threshold` does not fire at delay 0 | `coincidence_window(Two(), 0.1, threshold=40.0)`; with 45.0 (49.5 nS fires) | 0.0000976 ms; 0.218917 ms | nan; 0.218917 ms |
| A negative `ramp2` falls to its target and holds | `run(Multi(), "ramp2", 5, 6, -100.0, 15, max_step=0.01)`, soma at 10 and 15 ms | −69.708, −71.779 mV | −68.380, −68.377 mV |
| `peak_above_rest` of a `Multi` that does not start at rest is measured from the voltage just before the step | `ap_amplitude(Multi(v0=-55.0), 6000.0)` | 20.347 mV | 33.329 mV |
| One number given as `np.float16`, `np.float32` or `np.longdouble` is used as its double | `coincident_threshold(Two(), np.float16(0.1))` | 49.2523 nS | 49.2045 nS |
| `morph=mem.morph` runs the plain cell | soma peak with `ih_density_scale=1.5` | −57.847192 mV | −57.831153 mV |
| A `Multi` builds its membrane at its own `v0` | `resonance.impedance("multi", 350.0, v0=-65.0, model_kw={"mem": multi.membrane(-68.0, rebalance_rest=True)})` | 6.4263−1.6099j MΩ | no such call |
| `synaptic.EPSG_TAU` and the axon's geometry constants were applied in part | soma peak of the EPSG run of the first row with `EPSG_TAU = (0.2, 0.6)`, now `syn=SynParams(t_end=12, epsg_tau=(0.2, 0.6))` | −57.83 mV | −54.71 mV |
| One of the six constants set between two runs: 1.14.0 kept the old start | soma peak of the step `multi.mso_axon("step", 5, 8, 1500, 3, "active-full", 12, -68, 1)` with `multi.V_H = -40.0` set after a run of it | −62.47 mV | −61.83 mV |
| The default EPSG kinetics given as a list give MATLAB's peak factor, as the tuple does | `synaptic.epsg_inv_peak([0.1, 0.18])` | 4.6910833504 | 4.6910916170 |
| A noise table ends at the last grid point up to `t_end` | last time of `synaptic.synaptic(SynParams(t_end=20.006))` | 20.01 ms | 20.00 ms |
| `stop_on_spike` is watched from t = 0, so a spike before the stimulus ends the run | end of `msoaxon.run(Multi(v0=-60.0, node=20), "step", 5.0, 15.0, 0.0, 20.0, stop_on_spike=10.0)` | 20 ms | 0.2596 ms |

A cell that does not start at rest (`Multi(v0=-60.0)` without
`rebalance_rest`) gives the same run, with a `msoaxon.NotAtRestWarning`. A
search on it is refused where the cell fires before its input
(`msoaxon.FiresWithoutInputError`). Other input that 1.14.0 took in silence
is refused by name: a search on `Multi(node=1)`, a pair delay below −5 ms or
from 15 ms up, `workers=0`, and a `Two` with axonal Na at a node other than 3
or 5 without `gNa2`. `Two(node=7, params={"gNa2": 140.0})` gives 1.14.0's
result.

## From 2.0 to 2.1

A search refuses a cell that spikes before its input
(`msoaxon.FiresWithoutInputError`). In 2.1 a spike there is one compartment that rises by at least
30 mV, with an upstroke of at least 100 mV/ms, and reaches −30 mV or more
(#476). So:

- changing `criterion` no longer changes whether a cell is refused for what it
  does before its input (the run with no input at all still goes by the
  criterion);
- some cells that drift before their input, and were refused for it, can now be
  searched. `msoaxon.NotAtRestWarning` still says that they drift;
- some cells that spike before their input, and were searched, are now refused;
- a cell that starts far below its rest and only returns to it is searched, as
  in 2.0.

What to do: if a search now raises `FiresWithoutInputError`, start the cell at
its rest (`v0`, or `rebalance_rest` for a `Multi`). Do not change `criterion`
for it.

A run may take at most 10 million steps (#664). A `max_step` so small that the
run would need more is refused with `ValueError` before the run starts, for
example `msoaxon.run(Two(), "step", 5, 10, 100, 20, max_step=1e-7)`. What to
do: give a longer `max_step`, or a shorter run.

`batch` refuses a keyword it does not know with `TypeError` before it starts.
In 2.0 every row ran and held the error. What to do: correct the name of the
keyword; there are no rows to read.

A `Multi`'s `node` goes up to the cell's own number of compartments, or the
compartment before the first dendrite (#606).

A conductance input at the axon of `Two` uses the axon's own voltage, not the
soma's (#583). Events there always did, and input at the soma gives the same
numbers. What changes for `Two()` with `input_node=3`:

| | 2.0 | 2.1 |
|---|---|---|
| threshold, `criterion=10` | 2.971 nS | 3.482 nS |
| `axon_spike_height` | 56.7 mV | 37.3 mV |
| threshold, `criterion=Relative(0.2)` | 3.323 nS | 2.532 nS |
| threshold, `criterion=Relative(0.5)` | 4.848 nS | 6.290 nS |

A `Relative` criterion is a part of the spike's height, so a small one now gives
a lower threshold.

In `spike_probability` and `spiking_trials` an event of 0 nS has no effect any
more: it uses no random draw (#477), and a trial is run without it (#649).
Results with a seed can change where such an event is given.

A NumPy number inside `Relative` counts as the plain float (#343). A noise table
no longer depends on another thread that changes the number of BLAS threads
(#645).

`resonance.epsg_resonance_scan` takes `freqs=` only, no longer `rates=`.

The peak resistance is read by a cubic spline (#570): `rin_peak` of
`measure.passive_response(Two())` goes from 4.8711 to 4.8730 MΩ. `rin_steady`
and `tau` do not change.
