# Glossary

Words with a special meaning on these pages. Each entry ends with the page
that has the details. The compartment numbers are in the drawing of
[The models](models.md#45-compartment-model-multimso_axon-msoaxonm).

- **Node.** Three meanings. (1) In `Multi(node=3)`: the compartment where
  spikes are read, 1 to 45. (2) In `Event(node=1)`: the compartment where an
  input enters, as `input_node` is for other inputs. (3) "Node 1" in the
  results: the first node of Ranvier, which is compartment 5 of the default
  cell ("node 2" is compartment 7). [The models](models.md),
  [Axon geometry](geometry.md)
- **Compartment.** One piece of the cell, with one voltage. Compartments are
  counted from 1, the columns of the result `x` from 0. In a `Multi` the first
  columns are the voltages (mV): `x[:, 2]` is compartment 3.
  [Quickstart](quickstart.md)
- **AIS.** The axon initial segment: compartments 2 and 3 of the default cell,
  between the soma and the first internode. [The models](models.md)
- **Internode.** The piece of axon before each node of Ranvier: compartments
  4, 6, ... 44 of the default cell. It has no Na channels.
  [Axon geometry](geometry.md)
- **EPSG and IPSG.** Excitatory and inhibitory postsynaptic conductance: a
  synaptic input, with its peak in nS. An EPSG reverses at 0 mV,
  an IPSG at -80 mV by default.
  [Events](events.md)
- **KLT, KHT, h current.** Three ion currents. KLT is the low-threshold K
  current: its gate opens around -57 mV. KHT is the high-threshold K current:
  its gate opens around -23 mV. The h current opens when the voltage falls.
  [The models](models.md#shared-channels-and-gates)
- **Rest and `v0`.** `v0` is the voltage (mV) at which every compartment
  starts, -68 by default. A `Two` rests at `v0`. A `Multi` rests near -68 mV
  whatever `v0` is, unless `rebalance_rest` is set. [The models](models.md)
- **`rebalance_rest`.** A setting, `Multi(membrane={"rebalance_rest": True})`.
  It sets the leak so that the soma rests at `v0`, and the cell starts at
  rest. [The models](models.md)
- **Rheobase.** The smallest current step into the soma, 100 ms long, that
  makes the cell spike, in pA. [Somatic spike](spike-and-resonance.md)
- **Spike and the 10 mV rule.** A run has a spike when the voltage at the
  cell's `node` is more than 10 mV above the soma's at the same moment.
  The argument `criterion` changes the 10 mV. [What counts as a spike](spike-criterion.md)
- **Coincident threshold.** The smallest peak conductance (nS) of each of two
  EPSGs that makes the cell spike. The two start together unless you give a
  delay. [Quickstart](quickstart.md)
- **Coincidence window and "3% window".** The range of delays between two
  EPSGs, with either one first, at which the cell still spikes. The EPSGs are
  a margin above the coincident threshold: 3% for the "3% window". The
  function gives the width in ms, the tables in µs. [Literature](literature.md)
- **`dt_inh`.** The start of the IPSG after the first EPSG of a pair, in ms.
  A negative value means that the inhibition comes first. [Events](events.md)
- **ITD.** Interaural time difference: the difference in the time at which a
  sound reaches the two ears.
  In `itd_tuning`: the time (ms) by which the inputs of the second side follow
  those of the first. [Events](events.md)
- **`"chord"` and `"slope"`.** The two values of `klt_to_leak`, which replaces
  KLT by a leak. `"chord"` keeps the KLT conductance of the resting cell, and
  the input resistance rises. `"slope"` keeps the input resistance.
  [The models](models.md)
- **Q and Q10.** Two different things. Q measures the resonance: the largest
  impedance of the soma over its impedance at the lowest frequency of the
  scan, 20 Hz by default. Q10 is the factor by which a rate changes when the
  temperature rises by 10 °C. [Resonance](spike-and-resonance.md#resonance),
  [The models](models.md)
- **Golden trace.** A stored voltage trace (`tests/golden_traces.json`). A
  run of the same case must match it to a relative 1e-4 and an absolute
  0.005 mV. [The Rust engine](rust.md#agreement-contract)
- **Settled stop.** A rule that ended a run early when the cell seemed to
  have come to rest without a spike. It is off: such a run goes on to its end.
  [Validation](validation.md#deliberate-differences)
- **Tight run.** The same run with a solver tolerance of 1e-11 (msoaxon's
  usual one is 1e-8), to show the solver's error.
  [msoaxon against the MATLAB code](compare-matlab.md#how-it-was-measured)
