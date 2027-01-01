# Choose an input

Use a current step to test excitability, a pair of excitatory synaptic
conductances (EPSGs) to test coincidence, or a list of events to control
each synapse. For example, give the cell an inhibitory conductance (IPSG)
at 4.7 ms and two EPSGs at 5.0 and 5.2 ms.

```python
import msoaxon
from msoaxon import Event, SynParams, Two, synaptic

events = (
    synaptic.ipsg(4.7, g=30.0),
    Event(5.0, 1, 50.0),
    Event(5.2, 1, 50.0),
)
syn = SynParams(t_end=20.0, events=events)
t, x = msoaxon.run(Two(), "Events", 0, 0, 1.0, 20, syn=syn)
```

Each event gives its own onset in ms, compartment and peak in nS. The
events add, even when they start together or enter the same compartment.
Here `amp=1.0` keeps all three peaks as given. Changing it would scale
the inhibition too.

## Choose the units of amplitude

| Stimulus | What to give as `amp` |
|---|---|
| `step`, `ramp`, `ramp2`, `sine` | Current in pA |
| `EPSG`, `EPSGpair` | Peak conductance in nS |
| `EPSGbilateral` (`Multi` only, needs `input_node2`) | Peak conductance in nS |
| `Events` | A multiplier for all event peaks |

For filtered noise, use `Synaptic` or `SynapticPair`. For these, `amp` has
no effect. Set the size of the conductance with `gE` in `SynParams`. If you
supply a `SynParams`, set `t_end` to cover the input. Check the
[waveforms and defaults](models.md#stimuli) for each stimulus.

## Choose where the input enters

For a `Multi`, use `input_scaling="none"` to deliver the full step to
compartment 3. With the default scaling, a step goes to the soma even
when you specify another site. A ramp, sine or filtered noise away from the
soma is scaled down by the compartment's area. See the
[factors](models.md#stimuli).

```python
import msoaxon
from msoaxon import Multi

t, x = msoaxon.run(
    Multi(), "step", 5, 6, 50.0, 10, input_node=3, input_scaling="none"
)
```

For `Events`, put the time and the site in each event. The `start` and
`stop` of `msoaxon.run` have no effect. `input_node` does not place the
events either, but it is still checked. In `Two` and the default `Multi`
it must be from 1 to 45, so 0 and 46 raise an error. In `Two`, event
node 1 is the soma and nodes 2 to 45 all mean the axon compartment. An
event uses the driving force at its own site. See [event timing](events.md)
before moving an input earlier in a run, especially with a
[cell still settling](cells.md#decide-whether-to-start-at-rest).

## Search for a threshold

Pass a tuple to scale all peaks together. The result is a multiplier.
For a fixed tuple, leave the delay at zero. The onsets are already in
the events. A tuple therefore cannot give a coincidence window.

```python
from msoaxon import Event, Two, coincidence

pair = (Event(5.0, 1, 50.0), Event(5.0, 1, 50.0))
print(coincidence.coincident_threshold(Two(), events=pair))
```

To vary the delay, find a window or keep inhibition fixed, pass an event
source. The search calls it with `(delay, amp)` and uses the events it
returns.
`PairSource` sets each excitatory peak to `amp` nS, so this time the
threshold is in nS per EPSG.

```python
from msoaxon import Two, coincidence, synaptic

source = synaptic.PairSource(
    start=5.0, inh=synaptic.Inhibition(dt=-0.3, g=30.0)
)
print(coincidence.coincident_threshold(Two(), 0.2, events=source))
```

The delay places the second EPSG relative to the first. A negative
`dt` puts the IPSG before the first EPSG. It keeps its peak while the
search changes excitation. For a window or spike probability, you can
give `dt_inh` in place of `events`. Giving both raises a `ValueError`.
The inhibitory kinetics come from slices.
See [inhibition and the window](events.md)
for the assumptions and how to read the two edges.
