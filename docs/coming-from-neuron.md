# Coming from NEURON

You know NEURON's Python interface and are new to msoaxon. msoaxon is not a
general simulator. It holds two published models of one cell, a principal
neuron of the gerbil's medial superior olive (MSO), and protocols that measure
a cell in one call: the rheobase, the threshold of two coincident inputs, the
coincidence window, resonance, and where in the axon a spike starts. Use it for
those numbers on this cell, also with another axon or other channel densities.

A cell of your own is a `Cell`: sections with `L`, `diam` and `nseg`, a
shape from an SWC file, and channels from files
([A cell of your own shape](general-cell.md)). Cells can drive each other
in one direction, and many cells can share input fibres
([Spikes, chains and populations](networks.md)).

Use NEURON for a network with loops, for synapses that change, for ions
that build up, and for a mechanism that the five functions of a
[channel file](channel-files.md) cannot describe. msoaxon does not read or
run NEURON code (Python, hoc or mod files); its solver is its own. The
other way works: see [the export](#taking-the-models-into-neuron).

## Terms

| NEURON | Nearest in msoaxon |
|---|---|
| `Section`, `nseg`, segment | A `Cell` has `sections`, each with `L`, `diam`, `nseg`, a `parent`, and `Ra` and `cm` for the cell. `Cell.from_swc` reads them from a morphology file. The two models have no sections: `Multi()` is 45 compartments in a row: 1 the soma, 2 and 3 the axon initial segment, then internodes and nodes. `Two()` is a soma and one axon compartment. `multi.with_axon` and `multi.with_dendrites` change the shape |
| a position, `sec(0.5)` | A compartment number, counted from 1: `input_node=1`, `Multi(node=3)`, `Event(node=1)`. In a `Cell` the soma is 1 and the compartments of each section follow |
| `IClamp`: `delay`, `dur`, `amp` | `msoaxon.run(cell, "step", start, stop, amp, t_end)`. `start` and `stop` are both times. Also `"ramp"` and `"sine"` |
| `Exp2Syn` | `msoaxon.Event(t, node, g, tau, e_rev)`, or the stimuli `"EPSG"` and `"EPSGpair"`: a rise and a decay time constant, and a peak of `g` |
| `ExpSyn` | none: an event needs a rise time above 0 and below its decay time |
| `NetCon` | `chains.Link(source, target, delay=..., strength=...)` in a `Chain` or a `Population`: each spike of the source gives the target one event. The threshold is the source's spike rule. Alone, an `Event` holds its own time, place and peak |
| `NetStim`, `VecStim` | A tuple of events in `msoaxon.SynParams(events=...)`; you make the times yourself. [Events](events.md) has the details |
| `h.finitialize(v_init)` | `Multi(v0=...)` or `Two(v0=...)`, -68 mV by default. It is more than a start: a `Two` rests at its `v0`, and a `Multi` goes back to about -68 mV from another, with a warning. A `Cell` needs its `v0`, and warns if it does not rest there |
| `h.run()`, `h.continuerun(tstop)` | `msoaxon.run(..., t_end)`. One call is one whole run from t = 0. A run cannot be continued |
| `Vector.record` | none needed: `run` returns the times `t` and the state `x`, with the voltage of every compartment in its first columns |
| `APCount` | `somatic.step_fires`; the searches count spikes themselves, by another rule (see [Traps](#traps)) |
| `CVode`, `h.dt` | The steps are always variable (BDF, tolerances of 1e-8: `tol=` of the cell, `max_step=` of `run`). There is no fixed `dt`, so the times in `t` are not evenly spaced |
| `h.celsius` | `Cell(celsius=...)` and `Multi(membrane={"temperature": ...})`, 35 °C by default. `Two` has no temperature |
| `insert`, density mechanisms, mod files | A fixed set: Na, KHT, KLT, h and a leak, and M-type K if you ask. The keywords of `membrane=` and `params=` set densities and gates, and `model_type` switches channels off. That is for `Multi` and `Two`. A `Cell` takes any channel, by name or from a [channel file](channel-files.md) of your own, with `gbar` in S/cm² for each. A file is data, not code: there are no mod files |
| `ParallelContext` | `msoaxon.batch`, for many runs on all cores. A `Population` runs its cells that way |

## Units

Both use ms, mV, µm and °C. The rest:

| Quantity | NEURON | msoaxon | NEURON's number becomes msoaxon's |
|---|---|---|---|
| Injected current: `IClamp.amp`; `amp` of a step | nA | pA | × 1000 |
| Synaptic conductance: `Exp2Syn.g` and the weight of its `NetCon`; `Event.g`, `amp` of an EPSG | µS | nS | × 1000 |
| Channel density: `gnabar_hh`, `g_pas`; `soma_kht_density` in `membrane=` | S/cm² | nS/µm² | × 10 |
| Channel density of a `Cell`: `gbar`, `g_pas` | S/cm² | S/cm² | the same |
| Specific capacitance: `cm`; `myelin_cap` of `multi.with_axon` | µF/cm² | µF/cm² | the same |
| Whole capacitance of a compartment of `Two`: the fields `cap1`, `cap2` that `two.get_params` returns | none (`cm` × area) | pF | µF/cm² × area in µm² × 0.01 |
| Whole conductance of a compartment of `Two`: `gNa2`, `gKHT` | none (density × area) | nS | S/cm² × area in µm² × 10 |
| Axial resistivity: `Ra`; 100 in `Multi` | Ω·cm | Ω·cm | the same |

## One example, both ways

A passive `Two` is two leaky compartments and a coupling conductance, which
NEURON can describe exactly. So here both run the same cell: 1 nA into the soma
from 5 to 10 ms. First msoaxon, which also prints the cell's numbers:

```python
import numpy as np

import msoaxon
from msoaxon import Two, two

p = two.get_params(-68.0, 3, 1, "passive")
print(f"capacitance {p.cap1:.2f} and {p.cap2:.4f} pF")
print(f"leak {p.glk1:.2f} and {p.glk2:.3f} nS, coupling {p.gC:.2f} nS")
cell = Two(model_type="passive")
t, x = msoaxon.run(cell, "step", 5, 10, 1000, 15, max_step=0.01)
for when in (5.5, 10.0):
    soma, axon = (np.interp(when, t, x[:, column]) for column in (0, 1))
    print(f"{when} ms: soma {soma:.2f} mV, axon {axon:.2f} mV")
```

```text
capacitance 71.00 and 0.1682 pF
leak 99.02 and 1.001 nS, coupling 41.06 nS
5.5 ms: soma -62.95 mV, axon -63.10 mV
10.0 ms: soma -58.01 mV, axon -58.25 mV
```

The same cell in NEURON 9.0.2, each compartment a cylinder of 100 µm²:

```python
import math

from neuron import h

h.load_file("stdrun.hoc")  # gives h.continuerun

# On 100 um2, 1 pF is 1 uF/cm2 and 1 nS is 0.001 S/cm2.
side = math.sqrt(100 / math.pi)  # length and diameter [um]
soma, axon = h.Section(name="soma"), h.Section(name="axon")
axon.connect(soma(1))
for sec, cap, leak in ((soma, 71.00, 99.02), (axon, 0.1682, 1.001)):
    sec.L = sec.diam = side
    sec.cm = cap  # pF, here also uF/cm2
    sec.insert("pas")
    sec.g_pas, sec.e_pas = leak / 1000, -68  # nS to S/cm2; mV
    # the two half cylinders in series are the coupling of 41.06 nS
    sec.Ra = 1000 / 41.06 * math.pi * side / 0.04  # ohm cm

stim = h.IClamp(soma(0.5))
stim.delay, stim.dur, stim.amp = 5, 5, 1  # ms, ms, nA
v_soma = h.Vector().record(soma(0.5)._ref_v, 0.5)  # every 0.5 ms
v_axon = h.Vector().record(axon(0.5)._ref_v, 0.5)
h.cvode.active(True)  # variable steps, as msoaxon always takes
h.cvode.atol(1e-8)
h.finitialize(-68)  # mV
h.continuerun(15)  # ms
for k in (11, 20):  # 5.5 and 10 ms
    print(f"{k / 2} ms: soma {v_soma[k]:.2f} mV, axon {v_axon[k]:.2f} mV")
```

```text
5.5 ms: soma -62.95 mV, axon -63.10 mV
10.0 ms: soma -58.01 mV, axon -58.25 mV
```

The two agree to the digits shown. msoaxon's tests never need NEURON: they run
the first half only, and the NEURON half was run by hand.

## Taking the models into NEURON

`uv run scripts/export_neuroml.py --out-dir neuroml` writes both models and the
dendritic variant as NeuroML 2 files, with LEMS files for rest, a current step
and pairs of EPSGs. NEURON runs them through jNeuroML.
[NeuroML export](models.md#neuroml-export-scriptsexport_neuromlpy) lists the
variants and gives the agreement: NEURON 9.0.2 with CVODE was within 0.02 mV of
the models' numpy equations under scipy's BDF, and within 0.10 mV in the spikes
of the two Kv7 variants with 45 compartments. Those runs were made by hand.

Limits: the script is in the repository and the source package, not in the
wheel. It refuses channel shifts, temperatures, a rest that is not uniform and
the whole-cell h and KHT presets.

## Traps

- **Counting from 1.** `input_node`, `node` and `Event(node=...)` count
  compartments from 1. Python counts the columns of `x` from 0, so the soma is
  `x[:, 0]` and compartment 3 is `x[:, 2]`.
- **What a spike is.** msoaxon counts a spike when the axon (the cell's `node`,
  compartment 3 by default) rises 10 mV above the soma. It is not a fixed
  voltage. In the [quickstart](quickstart.md) the spike peaks at -22.1 mV in the
  axon and at -51.1 mV in the soma: an `APCount` at its default of -20 mV would
  count neither. For a `Cell`, a spike is its `node` rising 23.5 mV above the
  voltage it had at the start of the run.
- **Temperature.** The rates are written for the gerbil's 35 °C, not for
  NEURON's default of 6.3 °C. `Multi(membrane={"temperature": ...})` and
  `Cell(celsius=...)` change them; there is no global variable like
  `h.celsius`.
- **A step goes into the soma.** In a `Multi`, a `"step"` enters the soma
  whatever `input_node` says, with a `StimulusWarning`. Add
  `input_scaling="none"` to put it where you say.
