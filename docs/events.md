# Events, inhibition and deprivation

A default `Multi` is still settling when a run begins, so the threshold of
the same pair of inputs [depends on when they start](#when-the-events-start).
With [inhibition](#inhibition-the-ipsg-and-dt_inh), the window can be
asymmetric about zero delay. In the
[deprivation scenario](#jing-et-al-2025s-deprivation-scenario) the
two-compartment cell stays phasic, but the deprived cell of Jing et al. 2025
becomes tonic.

## Event-list input

[Choose an input](inputs.md) has a first run of this kind, with an IPSG and
two EPSGs.
`stim="Events"` drives either model with any number of synaptic
conductance events, each an `msoaxon.Event(t, node, g, tau, e_rev)`: an
EPSG-shaped conductance (`epsg_unitary`, peak `g` nS) from onset `t`,
entering compartment `node` with reversal `e_rev` and its own `(rise, decay)`.
Events add, never end, and may share a compartment or an onset. The run's `amp`
scales every peak, so `amp=1.0` uses them as given; `start`, `stop` and
`input_node` are ignored. Pass them in `SynParams(events=(...))`, and run them
with `msoaxon.run`:

```python
import msoaxon
from msoaxon import Two

syn = msoaxon.SynParams(
    t_end=20.0,
    events=(
        # a leading IPSG: inhibition
        msoaxon.Event(t=4.7, node=1, g=30.0, tau=(0.28, 1.5), e_rev=-80.0),
        msoaxon.Event(t=5.0, node=1, g=50.0),  # the EPSG pair
        msoaxon.Event(t=5.2, node=1, g=50.0),
    ),
)
t, x = msoaxon.run(Two(), "Events", 0, 0, 1.0, 20, syn=syn)
print(f"axon above soma, at most: {(x[:, 1] - x[:, 0]).max():.1f} mV")
```

```text
axon above soma, at most: 1.2 mV
```

A spike is counted when the axon rises 10 mV above the soma. Here it rises
1.2 mV, so the cell does not fire. Without the inhibition it rises 3.5 mV: more,
but still no spike. These inputs are too weak on their own.

What it shares with the other stimuli: every onset is a breakpoint, the
stimulus-free prefix before the first onset is cached, the settled stop (off by
default) uses the slowest event's decay, and `two_cpt` maps node 1 to the soma
and any other node to the axon. Two details matter when comparing inputs.

- **It is not bit-identical to `EPSGpair`.** The pair multiplies amplitude and
  driving force after summing its two waveforms; a list sums per event. The
  right-hand sides agree to 1e-12, and a single event is bit-identical to the
  matching `EPSG` (`tests/test_events.py`).
- **Each conductance uses its own compartment's voltage.** In `two_cpt`
  this also holds for an axonal `EPSG` or `EPSGpair`. For a pair split
  between soma and axon, give each event its own site.

**Rust.** It runs in the Rust right-hand side
(`Stim::Events`): the event arrays of `synaptic.event_arrays` are handed
over once, and each call adds the events' currents per compartment in list
order, as `np.bincount` does, so the rates are bit-identical to numpy's on
darwin-arm64 (`tests/test_fast.py`). The integrator agrees with the reference to the
golden tolerance (`tests/test_events.py`); there is no Events golden trace.

Breakpoint policy (30 Nov 2026): one solver restart per onset,
dense lists included. A Casarez-style hundred-synapse drive is a hundred or
more restarts per run; there is no coarser restart grid.

<a id="when-the-events-start-560"></a>

### When the events start

A default `Multi` is still settling when a run begins (see "Rest" in
[The models](models.md#45-compartment-model-multimso_axon-msoaxonm)), so the
same events at another time can give another answer. The threshold of two
EPSGs that start together,
`coincident_threshold(cell, 0.0, events=(Event(t), Event(t)))`:

| Both EPSGs at | `Multi()` | `Multi(membrane={"rebalance_rest": True})` | `Two()` |
|---|---|---|---|
| 0 ms | 46.21 nS | 48.07 nS | 47.76 nS |
| 1 ms | 48.44 nS | 48.07 nS | 47.76 nS |
| 5 ms (the usual start) | 48.01 nS | 48.07 nS | 47.76 nS |

The usual start is 5 ms: a plain pair and a `PairSource` put their first EPSG
there, and the published numbers use it. To compare with them, start your
events at 5 ms too. `rebalance_rest` starts the cell at rest, so the time no
longer matters; `Two()` starts at rest by itself. msoaxon gives no warning for
events that start earlier.

<a id="events-from-the-searches-and-the-protocols-78"></a>

### Events from the searches and the protocols

See [Search for a threshold](inputs.md#search-for-a-threshold) for the
choice between a tuple and a source. With `events=` the stimulus becomes
`"Events"`.

- An event source works with `coincident_threshold`,
  `coincident_threshold_curve`, `coincidence_window`, `spike_probability` and
  the somatic protocols `step_fires`, `step_response` and `rheobase_current`.
- A fixed tuple has no delay to vary. `coincidence_window` always varies the
  delay, so it raises a `ValueError` for a tuple. `coincident_threshold`,
  `coincident_threshold_curve` and `spike_probability` take a tuple only when
  every requested delay is zero. The somatic protocols have no delay and take
  a tuple as it is.

Two events of 1 nS at 5 ms give 47.757 for `Two()`, and two of 50 nS give
0.95512, which is 47.756 nS each. A custom source with peaks of `50 * amp`
also gives a threshold in multiples of 50 nS. Use `PairSource.pre` for fixed
pre-pulses and `node2` for a second compartment.

The search runs a source with `amp = 1` and the amplitude it is looking for, so
calls without `events` are untouched (the golden traces, the benchmark and
`scripts/benchmark_search.py --check` do not move), and `coincident_threshold`
of a `PairSource`, or of two events with a peak of 1 nS, agrees with the
`EPSGpair` threshold within the search tolerance. The results
`LowestThreshold.threshold` and `Window.threshold` are in the same unit as `amp`.
`coincidence_window(events=...)` measures a window on a *signed* delay,
`coincidence_window_edges` returns both edges and the centre: the reference is
the lowest threshold over delay (`lowest_threshold`), and with a plain identical
pair it reproduces `coincidence_window`'s width to a few µs.
A call with `events=`, `dt_inh=` or `inh=` measures the window about the delay
with the lowest threshold, and one with a plain pair about delay 0, so the two
can differ slightly.
With two input sites (`input_node2`), a plain pair's window adds its two
edges, each with the earlier EPSG at the fixed onset, so the width does not
depend on which site is named first. A `PairSource` with a negative delay
moves the first onset instead (the second EPSG comes before `start`). For a
cell that is not at rest at its start the two can then differ slightly:
`Multi()` with sites 1 and 2 gives 0.77071 ms by `coincidence_window` and
0.77043 ms from the edges of `PairSource(node=2, node2=1)`; a rebalanced cell
gives the same width both ways. Both widths are at a margin of 10% above the
plain pair's threshold at delay 0: the second is from
`coincidence_window_edges` with `reference=(0.0, win.threshold)`, where `win` is the
plain pair's window. At the 3% of the tables on these pages
`coincidence_window` gives 0.5409 ms.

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

**Published tables (30 Nov 2026).** Both models, one solver
restart per onset: `uv run scripts/event_protocols.py`
at its defaults, 37.9 s wall for all four on 4 vCPUs (provenance
below, after the inhibition table). **The grids are the script's defaults, smaller
than the papers':** 30 trials per delay and 8 repeats for the fibre drive,
and 11 ITDs (0.1 ms steps) × 30 trials for the ITD sweep, against Casarez's
101 ITDs (10 µs steps) × 400 trials. Two inputs are **assumptions**, not
measurements: the pre-pulse size (Franken 2015 give their pre-pulse as the
EPSP it makes, about 3 mV, not as a conductance, so four sizes are swept) and
the ITD sweep's
unitary conductance, `CASAREZ_G` = 1.1 nS (calibrated to this model so that
the sweep is tuned; Casarez's own value is not in those notes).

1. Fibre drive: n fibres × 37 nS per side, Gaussian onset jitter of standard
   deviation 0.32 ms (an assumption, below),
   delays −0.8 to +0.8 ms in 0.1 ms steps, 30 trials per delay, 8 repeats.

   | model | fibres/side | P(ITD 0) | P(\|ITD\| 0.8 ms) | half-width [µs], mean ± sd (range) |
   |---|---|---|---|---|
   | 45-compartment | 2 | 0.37 | 0.07 | 752 ± 153 (464–976) |
   | 45-compartment | 3 | 0.70 | 0.24 | 1053 ± 97 (910–1225) |
   | 2-compartment | 2 | 0.37 | 0.07 | 728 ± 136 (464–943) |
   | 2-compartment | 3 | 0.68 | 0.24 | 1008 ± 73 (904–1139) |

   Every repeat falls below half maximum. Two fibres per side (74 nS per
   side, 148 nS from both) fire the cell about a third of the time at ITD 0,
   three (111 nS per side) 70%. Couchman 2010 estimate that 2–4 synchronous
   fibres (about 90 nS in all) fire it; the jitter spreads these inputs in
   time, so that is a comparison, not a calibration. Every trial has both
   sides, also at ±0.8 ms. The half-widths are 2–5 times the 3% window of a
   deterministic pair, because the jitter dominates. It is an assumption, and
   wider than Myoga 2014's: their 320 µs (one of five widths, 80 to 640 µs)
   is the half-width of a gamma distribution, where a Gaussian of standard
   deviation 0.32 ms is 0.75 ms wide at half maximum.

2. Pre-pulse: the EPSG-pair threshold rise [nS] after one EPSG of the given
   peak at −1.0 / −0.75 / −0.5 ms, for each EPSG of the pair. Tolerance 1e-4.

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

   The rise scales with the assumed pre-pulse. At every size the rise at
   −0.5 ms is less than half that at −0.75 ms. **This table is not
   comparable with Franken 2015's +7.2 / +6.6 nS** (at 1.0 / 0.75 ms):
   Franken varied one main EPSG after a pre-pulse of a ~3 mV EPSP, where the
   table gives the rise of each EPSG of a pair (the two add, so one EPSG
   would need twice the rise), and their threshold is the 50% point of a
   spike probability, this one a deterministic threshold. The comparison in
   Franken's own protocol is in
   [Comparison with the literature](literature.md): there the models
   give about twice Franken's rise.

3. EPSC trains: 20 current pulses of 3 nA, the soma input resistance during
   the train (Khurana 2011: a rise of up to 60%).

   | model | rate [Hz] | Rin rest [MΩ] | Rin train [MΩ] | change | mean depolarisation [mV] |
   |---|---|---|---|---|---|
   | 45-compartment | 100 | 2.62 | 2.62 | +0% | +0.21 |
   | 45-compartment | 200 | 2.81 | 2.73 | −3% | +0.41 |
   | 45-compartment | 300 | 2.86 | 2.70 | −6% | +0.59 |
   | 45-compartment | 400 | 2.79 | 2.37 | −15% | +0.77 |
   | 2-compartment | 100 | 2.70 | 2.69 | −0% | +0.18 |
   | 2-compartment | 200 | 2.90 | 2.80 | −3% | +0.36 |
   | 2-compartment | 300 | 2.95 | 2.78 | −6% | +0.53 |
   | 2-compartment | 400 | 2.89 | 2.41 | −17% | +0.71 |

   **Neither model reproduces Khurana's rise in these trains:** the input
   resistance falls by up to 17% during a train, where the slices rose by up
   to 60%, while the trains depolarise the soma by under 1 mV on average over
   one period (within the period it swings by several mV either way). Which
   current causes the fall is not measured here. Khurana's rise built up
   gradually over trains of 10 to 2000 ms, measured after the train; these 20
   pulses last under 200 ms and are probed during the train, so a slower rise
   is not tested. Khurana's model kept the sum of the Ih and KLT *currents*
   nearly constant, which does not require either conductance to stay put. "Rin rest" is the same probe without the train, timed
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

<a id="objects-of-a-class-of-your-own-493"></a>

### Objects of a class of your own

If your code has its own class for a synaptic input, make msoaxon's object
from it with `of`:

```python
import dataclasses

from msoaxon import Event, Two, coincidence


@dataclasses.dataclass
class Synapse:
    t: float
    g: float
    label: str


synapses = [Synapse(5.0, 1.0, "left"), Synapse(5.0, 1.0, "right")]
events = [Event.of(s) for s in synapses]
coincidence.coincident_threshold(Two(), events=events)
```

`Event`, `Inhibition`, `PairSource`, `Fixed`, `SynParams`, `Relative`, `Spike`,
`Multi` and `Two` have it. `X.of(obj)`:

- reads each field of `X` once, by its name, and checks it as `X(...)` does. A
  field that `obj` does not have gets its default (`node`, `tau` and `e_rev`
  above); without a default it is an error that names the field. So a field
  that has another name in your class is not found: check the names.
- returns a plain `X`, also for an object of a class derived from `X`. The
  events and the `Inhibition` that it holds are converted too, and lists and
  arrays are copied. An object that is an `X` itself is returned as it is, with
  what it holds.
- takes the fields only. A `__call__` of your own is not kept: give such an
  event source as it is.
- refuses an object with none of the fields, one of another of the nine classes
  (`Multi.of(Two())`), and a class in the place of an object (`Event.of(Synapse)`).

You do not have to convert. An object that is not converted is used without
these checks, and may be read more than once: see [the notes on the
port](port.md).

<a id="inhibition-the-ipsg-and-dt_inh-77"></a>
<a id="inhibition-the-ipsg-and-dt-inh-77"></a>

### Inhibition: the IPSG and `dt_inh`

`synaptic.ipsg(t, g=40, node=1, tau=(0.28, 1.5), e_rev=-80)` is one glycinergic
event: rise 0.28 ms (Roberts 2013), decay 1.5 ms (Myoga 2014; Roberts 2013
used 1.85), 30 to 60 nS, reversal -80 mV. **These are slice kinetics: in vivo IPSG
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
(width `hi - lo`, centre `(hi + lo) / 2`, which stands in for the optimum
Myoga et al. report shifting: the peak of the AP-probability curve they fit
to their recordings, which the midpoint matches only if that curve is
symmetric), with the excitation 3% above the lowest threshold over delay.
Inhibition can give that threshold a second minimum, so `lowest_threshold` then
also checks 21 delays over the ±0.5 ms, with one run each.
`spike_probability` jitters every event by `jitter`, the inhibitory ones by
`inh_jitter` instead when that is given (0.0 holds them fixed). An event of
0 nS is no input: it keeps its onset whatever the jitter, and no onset is drawn
for it, so the noise of the other events is the same with and without it (#477).
The draw of the trial's amplitude stays, one per trial. The rule also holds when
that amplitude, or a scaling in your own source, makes the conductance exactly
0. Such an event is checked at its own onset: at 20 ms, the end of the run, it is
always refused, and at 19.999 ms always accepted. Before, the jitter decided. A
pair of EPSGs without events follows the same rule at an amplitude of 0. An event
of a class of your own always draws its onset, as before.

`scripts/inhibition_window.py` prints width and centre against `dt_inh` for the
45-compartment model with KLT present, with the rest balanced, and with KLT
replaced by an equal leak at rest (`membrane(klt_to_leak="chord")`: each
compartment's KLT conductance at rest added to its leak; the script sets
`rebalance_rest=True` with it), and for the
two-compartment model with KLT present and with the same substitution
(`two_cpt(klt_to_leak="chord")`).

**Published table (30 Nov 2026).** 40 nS IPSG (rise 0.28 ms,
decay 1.5 ms, reversal −80 mV, at the soma), Myoga's EPSG (0.1, 0.3) ms,
excitation 3% above the lowest threshold over delay with the IPSG present,
search tolerances 1e-4. Width and centre of the window on the signed delay
(the second EPSG's onset after the first) in µs; the centre is given as its
shift from the same configuration without inhibition (`none`, whose centre is
0). `uv run scripts/inhibition_window.py`, 18.8 s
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
−0.4 ms). The third column is `klt_to_leak="chord"` with
`rebalance_rest=True`, the second column's cell with the substitution. With
`klt_to_leak="chord"` alone the 22.31 nS is 23.17 nS.

- **With KLT, inhibition shifts the centre by at most 49 µs and changes the
  width by at most 10 µs** (207 to 223 against 217 to 219 µs), in both models,
  and the balanced rest moves nothing by more than 2 µs. The shifts have the
  sign of Myoga 2014's and 60 to 70% of their size: Myoga measured −73 ± 2 µs
  with inhibition lagging by 0.1 ms and +41 ± 2 µs with it leading by 0.6 ms;
  here −49 µs at dt_inh +0.1 ms and +24 µs at −0.6 ms (45-compartment; at
  −0.2 ms, −5 µs against Myoga's 6 ± 3 µs). With Myoga's 60 nS IPSG in place
  of this table's 40 nS, the 45-compartment model gives −70 and +32 µs. Roberts
  2013, Franken 2015 and Casarez 2026 found no significant shift of best ITD.
  The narrowing is not reproduced: at −0.2 ms the width is 217 to 220 µs
  against 217 to 219 µs without inhibition, where Myoga report 208 against
  221 µs. Myoga's shifts are measured, in slices
  under conductance clamp with a 60 nS IPSG, as the peak of a curve fitted to
  the AP probability; this table's centre is the midpoint of a deterministic
  threshold window, on the signed delay above.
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
- The same table with Myoga's 60 nS IPSG, at this package's reversal and at
  theirs, is in [Comparison with the literature](literature.md). The
  two belong together.

<a id="jing-et-al-2025s-deprivation-scenario-85"></a>
<a id="jing-et-al-2025-s-deprivation-scenario-85"></a>

### Jing et al. 2025's deprivation scenario

**Published table (6 Dec 2026).** Jing et al. 2025 (J Comput
Neurosci, [doi](https://doi.org/10.1007/s10827-025-00902-9)) model auditory
deprivation in a soma–AIS two-compartment cell: in the AIS, KLT is replaced
by M-type K (21.9 nS, Table 1) and the capacitance and leak grow by 50%.
Their AIS KHT is 150 nS in the control; for the deprived cell their Table 1
has 225 nS (+50%) and their text a 50% cut, so both readings are run. Their
single-spike threshold falls from about 1360 to 500 pA, and the cell turns
from phasic to tonic (repetitive above about 1250 pA).
`uv run scripts/jing_deprivation.py` (also run by `publish_tables.py`, as
`jing_deprivation`) applies this reading of that scenario to `two_cpt`:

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

0.9 s wall on 4 vCPUs (provenance below):

| Cell | gKHT2 [nS] | Single spike [pA] | Repetitive [pA] | Spikes, 400 to 2200 pA | Spikes, 1.25 / 1.5 / 2 × single | Type | Jing et al.: single / repetitive / type |
|---|---|---|---|---|---|---|---|
| control | 150 | 5091 | none | 0 at every step | 1 / 1 / 1 | phasic | 1360 / none / phasic |
| deprived, Table 1 (+50%) | 225 | 5226 | none | 0 at every step | 1 / 1 / 1 | phasic | 500 / 1250 / tonic |
| deprived, text (−50%) | 75 | 4263 | none | 0 at every step | 1 / 1 / 1 | phasic | 500 / 1250 / tonic |

- **The scenario does not reproduce Jing et al.'s result in this cell.** The
  control needs 5091 pA, almost four times their 1360 pA, and no step up to
  2200 pA spikes. Deprivation moves the threshold by +3% (Table 1's KHT) or
  −16% (the text's), not to 500 pA, and the cell stays phasic: never more than
  one spike, at any step up to 10 nA.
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
- 1.x's exact mode gave the control's threshold as 5091.6 pA, the same to the
  1 pA resolution.

<a id="provenance-of-the-77-78-and-79-tables"></a>

### Provenance of the inhibition, event and spike tables

`uv run scripts/publish_tables.py --out-dir figures/tables` reruns all three
and writes
`figures/tables/provenance.json` (not tracked: `figures/` is ignored, so the
record is copied here). It exits with 1 if a script fails. All three ran on 30
Nov 2026, from a clean tree, on 4 vCPUs, in native mode (the version of that
day recorded the mode asked for and the mode that ran):

| Table | Script | Wall time |
|---|---|---|
| 2 × 2 | `scripts/na_availability.py` | 3.5 s |
| `dt_inh` | `scripts/inhibition_window.py` | 18.8 s |
| four protocols | `scripts/event_protocols.py` | 37.9 s |

Commit `454cecd`, tree
`758d820837a66158765f3b417930d928c90e439b`. That is main `1522ff8` plus the
somatic Na setting, which changes no default, and the driver; nothing else in the
models differs. A squash merge orphans the commit; the tree hash still
names these exact files (`git rev-parse HEAD^{tree}`), and later commits on
the branch change only documentation. An earlier run on the branch's first commit (`46ae9b0`)
printed the same tables, digit for digit.

<a id="provenance-of-the-84-row"></a>

### Provenance of the coupling sweep

`uv run scripts/publish_tables.py --only coupling_plane_ref --out-dir
figures/tables` ran on 6 Dec 2026 from a clean tree, on 4 vCPUs, mode asked
and mode ran both `native`, in 2.1 s: commit `a241210`, tree `286da3ee417a46448d3f45769f2b93b724269d58`.

1.x's `mode="exact"` over the same grid (7 Dec, scipy 1.18.1, Linux x86-64) is
not the published row: 8 of its 46 points failed (listed under the row).
At the 36 points where both modes fired, its g_Na^ref was the native row's
to within 1.9e-6 relative (node 3 380.81 nS, (0.8, 0.7) 3494.02 nS,
(0.3, 0.2) 6069.81 nS); at the 8 failed points nothing was known of it.
In later runs, exact mode ran all 46 points (17 Dec, scipy 1.18.1, Windows
x86-64): every status was the native row's, g_Na^ref was within 1.9e-6
relative at all 44 points that fire, and the window within 0.1 µs. 2.0.0
removed exact mode, so this cannot be run again.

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

<a id="provenance-of-the-85-table"></a>

### Provenance of the deprivation table

`uv run scripts/publish_tables.py --only jing_deprivation --out-dir
figures/tables` ran on 6 Dec 2026 from a clean tree, on 4 vCPUs, mode asked
and mode ran both `native`, in 0.9 s: commit `c9e4772`, tree `ceeba2d9173805356d943fa1a8dc9636ee16ef2e`.
