# Spikes, chains and populations

This page is about more than one cell: the spike times of a cell, how they
are kept in a file, cells that drive each other, and many cells that share
their input.

## Spike times and their files

In a `Multi` and a `Two`, a spike is counted when the axon rises 10 mV
above the soma. That is the rule of every search on these two models.
`trains.crossing_times` gives the time of each such crossing in a finished
run. It reads this rule only: for a `Cell`, see
[The spikes of a Cell](#the-spikes-of-a-cell) below. The time is read between the solver's
samples, on a smooth curve through them, so it does not depend on where the
steps fall. With a solver tolerance 10 times tighter, a time moved by less
than 1 µs in every case that was tried. For inputs well above threshold it
moved by 0.0002 to 0.004 µs. It moved most for a cell that barely fires: up
to about 0.55 µs.

A `Train` holds the spike times of one source, in ms. The source is the name
of a cell or of an input fibre. The population is the name of its group.
`trains.save` writes trains to a file, and `trains.load` reads them back:

```python
import msoaxon
from msoaxon import Two, trains

syn = msoaxon.SynParams(
    t_end=20.0,
    events=(msoaxon.Event(t=5.0, g=120.0), msoaxon.Event(t=9.0, g=120.0)),
)
t, x = msoaxon.run(Two(), "Events", 0, 0, 1.0, 20, syn=syn)
times = trains.crossing_times(t, x, site=2)  # a Two's axon is column 2

trains.save("spikes.csv", [trains.Train("cell 1", "MSO left", times)])
for train in trains.load("spikes.csv"):
    print(train.source, train.population, [round(s, 3) for s in train.times_ms])
```

```text
cell 1 MSO left [5.321, 9.336]
```

For a `Multi`, `site` is the cell's `node` (3 by default). Another
`criterion` is a keyword, in mV.

The file is a CSV file, and its name ends in `.csv`. The first row is
`source,population,time_ms`. Then there is one row for each spike. A source
without spikes has one row with an empty time, and no other row.

`trains.save` writes a time as Python writes a number, such as `5.25` or
`1e-05`. It keeps every digit, so a file gives back the same numbers. It
writes a file whole or not at all: if it fails, a file that was there
before is still as it was.

`trains.load` also reads a time as other programs write a decimal number:
`1E-05`, `+5.0`, `.5`, or with spaces around it. It reads a file with a
UTF-8 byte order mark, as Excel writes one. It refuses `nan`, `inf`, `_`
in a number and hex numbers.

There is no NumPy file format. To use an array of times, make a `Train` of
it: `trains.Train("cell 1", "MSO left", array)`.

**The unit is part of the format.** Times are in ms, under the name
`time_ms`. A file without that name is refused. msoaxon does not guess a
unit.

**A file is not trusted.** `trains.load` checks the whole file before it
returns anything:

- the layout above, and nothing else in the file;
- names of 1 to 200 printable characters;
- times that are finite, from 0 to 10^9 ms, and rising within a train;
- a size of at most 64 MiB, 5 million spikes and 100 000 trains.

It reads text only. It never loads pickled data, and nothing in a file
runs. `trains.save` refuses to write a file that is larger than
`trains.load` reads.

**Names are kept as they are.** A spreadsheet program reads a cell that
starts with `=`, `+`, `-` or `@` as a formula. msoaxon does not change such
a name. Take care before you open a CSV file from someone else in a
spreadsheet.

### The spikes of a Cell

A [`Cell`](general-cell.md) has another rule: a spike is its `node` rising
23.5 mV above the voltage it had at the start of the run.
`trains.crossing_times` always compares a compartment with the soma, so
on a run of a `Cell` it does not give the cell's spikes. Give it the
node's voltage beside the node's voltage at the start, in the soma's
place:

```python
import numpy as np

import msoaxon
from msoaxon import Cell, trains

cell = Cell(
    sections=[
        {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1},
        {"role": "axon", "L": 30.0, "diam": 1.0, "nseg": 3, "parent": 1},
    ],
    Ra=150.0,
    cm=1.0,
    g_pas=5e-5,
    e_pas=-68.0,
    v0=-68.0,
    channels=[
        {"channel": "na", "gbar": 0.4, "role": "axon"},
        {"channel": "na", "gbar": 0.02, "role": "soma"},
        {"channel": "klt", "gbar": 0.015},
    ],
    ena=69.0,
    ek=-90.0,
    node=4,
    hold="offset",
)
syn = msoaxon.SynParams(
    t_end=20.0,
    events=(msoaxon.Event(t=5.0, g=20.0), msoaxon.Event(t=12.0, g=20.0)),
)
t, x = msoaxon.run(cell, "Events", 0, 0, 1.0, 20, syn=syn)

own = x[:, cell.node - 1]  # the voltage of the cell's node
rise = np.column_stack([np.full_like(own, own[0]), own])
times = trains.crossing_times(t, rise, site=2, criterion=23.5)
print([round(s, 3) for s in times])
```

```text
[5.243, 12.314]
```

The last three lines before the `print` are the reading. They work for a
cell of one compartment too. A `Chain` and a `Population` read a `Cell`
in this way themselves, so their trains need no such step.

## Short-term depression: inputs that tire

Short-term depression means that an input that is used often gets weaker
for a while. `trains.depressing_events` turns the spike times of one input
into events whose peaks follow it:

- The first event has the full peak `g`.
- Each event uses the part `u` of the strength that is there.
- Between events the strength comes back, with the time constant
  `recovery_ms`.

```python
import msoaxon
from msoaxon import Two, trains

fibre = trains.Train("fibre", "input", [5.0, 7.5, 10.0, 12.5, 15.0, 65.0])
events = trains.depressing_events(
    fibre.times_ms, g=120.0, u=0.15, recovery_ms=25.0
)
print([round(event.g, 1) for event in events])

syn = msoaxon.SynParams(t_end=70.0, events=events)
t, x = msoaxon.run(Two(), "Events", 0, 0, 1.0, 70, syn=syn)
print([round(s, 1) for s in trains.crossing_times(t, x, site=2)])
```

```text
[120.0, 103.7, 91.2, 81.6, 74.1, 112.3]
[5.3, 7.8, 10.4, 65.3]
```

The fourth and the fifth event are too weak to make a spike. After a rest
of 50 ms the input is nearly back, and the cell fires again. Without
depression, the same six events of 120 nS give six spikes. The 120 nS is made
up to show this. It is not a measured value.

The rule is the synapse with one exponential recovery of Rudnicki and
Hemmert 2017 ([doi:10.3389/fncom.2017.00016](https://doi.org/10.3389/fncom.2017.00016),
equation 2). Events that are `dt` ms apart settle at the peak
`g * (1 - e) / (1 - (1 - u) * e)`, with `e = exp(-dt / recovery_ms)`.

`u` and `recovery_ms` have no default. These are published values:

| Where | `u` | `recovery_ms` | Source |
|---|---|---|---|
| Inputs of a model MSO neuron, 36 nS when rested | 0.15 | 25 | Brughera et al 2021, Table 1 |
| Inputs of a model bushy cell | 0.5 | 25 | Brughera et al 2021, Table 1 |
| Inputs of a model bushy cell | several | 90 | Rudnicki and Hemmert 2017 |

Brughera et al 2021 is
[doi:10.1007/s10162-021-00797-0](https://doi.org/10.1007/s10162-021-00797-0).
For the MSO neuron, depression is one of the cases they model. In the
others its inputs do not tire (`u` = 0).

What to know:

- **One call is one input.** Fibres do not tire each other. Call
  `depressing_events` once for each fibre and join the results.
- **The result is plain events.** Every place that takes events takes
  them: the "Events" stimulus, and a chain's own events
  (`Chain(cells, links, inputs={"first": events})`). The run does not know
  that the input tired.
- **A link can tire too.** A `Link` of a chain takes the same `u` and
  `recovery_ms`: see [A link that tires](#a-link-that-tires). Without
  them a link gives every spike the same `strength`.
- **The order of the times does not matter.** The input tires in the order
  of time. Each event keeps its place in the result.
- **Only this one rule is here.** There is no second, slow recovery, no
  facilitation and no chance in the release.


## A chain of cells

A `Chain` runs cells that drive each other in one direction. Its members
have names. A member is a cell (`Multi`, `Two` or `Cell`) or an input
fibre: a `Train` with fixed spike times. A `Link` joins two members. Each spike of
its source gives its target one synaptic event:

- `delay` ms after the spike,
- with a peak of `strength` nS,
- in compartment `site` of the target (1, the soma, by default).

```python
from msoaxon import Two, chains, trains

fibre = trains.Train("fibre", "input", [5.0, 9.0])
chain = chains.Chain(
    {"fibre": fibre, "first": Two(), "second": Two()},
    [
        chains.Link("fibre", "first", delay=0.5, strength=120.0),
        chains.Link(
            "first", "second", delay=1.0, strength=120.0, hypothesis=True
        ),
    ],
)
for name, run in chain.run(20.0).items():
    print(name, [round(s, 3) for s in run.train.times_ms])
```

```text
first [5.821, 9.836]
second [7.142, 11.171]
```

The numbers in this example are made up to show the call. They are not
measured values.

`chain.run(t_end)` runs each cell once, after every cell that drives it.
For each cell it returns the run (`t`, `x`), the cell's spikes (`train`) and
the events that the cell was given (`events`). `msoaxon.run` with the same
events gives the same run, bit for bit. A cell can also have events of its
own: `Chain(cells, links, inputs={"first": (msoaxon.Event(t=5.0),)})`.

What to know:

- **`delay` and `strength` have no default.** You choose them, and you say
  where they come from.
- **A link between two cells is a hypothesis.** `Multi` and `Two` are
  models of MSO cells. In the models and abstracts that were read for the
  plan of this work, no published evidence of functional synapses from one
  mature MSO cell to another was found. That was a study of published
  models, not a survey of the anatomy. msoaxon takes such a link only with
  `hypothesis=True`, and `chain.hypotheses` lists these links. That holds
  for a `Cell` too: msoaxon does not know which neuron it stands for. A
  link from a fibre needs no mark.
- **Loops are refused.** A chain goes one way. A link back to an earlier
  cell is an error.
- **A link is excitatory unless you say otherwise.** Its event has the
  default kinetics and reversal of [`Event`](events.md). For an inhibitory
  link, give `tau` (rise and decay, in ms) and `e_rev` (in mV):

  ```python
  from msoaxon import chains, synaptic

  chains.Link(
      "fibre",
      "first",
      delay=0.5,
      strength=40.0,
      tau=synaptic.IPSG_TAU,
      e_rev=synaptic.IPSG_E_REV,
  )
  ```

  `IPSG_TAU` (0.28 and 1.5 ms) and `IPSG_E_REV` (-80 mV) are those of
  `synaptic.ipsg`. They were measured in slices:
  [Inhibition](events.md#inhibition-the-ipsg-and-dt_inh) says by whom and
  what is not known.
- **A cell's spikes are read at its `node`**, by the cell's own rule: for
  a `Multi` and a `Two` the rule of
  [Spike times and their files](#spike-times-and-their-files), for a
  `Cell` its node 23.5 mV above its start.
- **Units are yours to check.** Times and `delay` are in ms, `strength` in
  nS, the criterion in mV. msoaxon does not judge whether a number is
  plausible. It warns once in a run (`msoaxon.StimulusWarning`) if a link
  from a fibre that fires gives no input: every event of it would start at
  or after the end of the run. That can be what you want. It is also what
  a delay of 500 for 500 µs gives. `runs[name].events` shows the events
  that a cell got.
- A link's `site` must be a compartment of its target. This is checked when
  the chain is made.
- An event that would start at the end of the run or later is left out.
  A cell that gets no event is run with one event of 0 nS, which is no
  input.
- The start time of the events matters, as for every run: see
  [When the events start](events.md#when-the-events-start).

### A link that tires

A link can have
[short-term depression](#short-term-depression-inputs-that-tire). Give it
`u` and `recovery_ms`, the two numbers of `trains.depressing_events`. Its
`strength` is then the peak of the rested link:

```python
from msoaxon import Two, chains, trains

fibre = trains.Train("fibre", "input", [5.0, 7.5, 10.0, 12.5, 15.0, 65.0])
link = chains.Link(
    "fibre", "cell", delay=0.5, strength=120.0, u=0.15, recovery_ms=25.0
)
run = chains.Chain({"fibre": fibre, "cell": Two()}, [link]).run(70.0)["cell"]
print([round(event.g, 1) for event in run.events])
print([round(s, 1) for s in run.train.times_ms])
```

```text
[120.0, 103.7, 91.2, 81.6, 74.1, 112.3]
[5.8, 8.3, 10.9, 65.8]
```

These are the peaks of the example above, and the same four spikes, each
0.5 ms later: the link's delay. The numbers are made up to show the call.

The link's events are those of `depressing_events` for the times at which
its spikes arrive, each spike's time plus `delay`. The same events given
to `msoaxon.run` by hand give the same run, bit for bit.

What to know:

- **Both numbers or neither.** `u` and `recovery_ms` have no default. A
  link with only one of them is refused. They are checked as
  `depressing_events` checks them.
- **Each link tires by itself.** A link does not tire another link. That
  holds for two links from the same source too, also into the same cell.
- **Every run starts rested.** The first spike that arrives has the full
  `strength`. Nothing is kept from one `chain.run` to the next.
- **The link tires in the order in which its spikes arrive.**
- **A link from a cell can tire as well**, with `hypothesis=True` as for
  every link between cells.
- **An event that would start at the end of the run or later is left
  out**, as for every link. It would be the last, so no other event
  changes.
- **Without `u` and `recovery_ms` nothing changes.** Such a chain gives the
  bits that it gave before.
- **A population does not take a tiring link yet.** `Population` refuses
  one. Use a chain, or give the cell the events of `depressing_events`.

## A population of cells

A `Population` runs many cells that share input fibres. Each cell has its
own settings and is on one side. A fibre is a `Train` with fixed spike
times. A `Link` from a fibre to a cell works as in a chain. Two cells that
share a fibre each have a link from it, and they get the same spikes.

```python
from msoaxon import Two, chains, populations, trains

fibres = [
    trains.Train("fibre 1", "input", [5.0, 13.0]),
    trains.Train("fibre 2", "input", [5.0]),
]
cells = {"left 1": Two(), "left 2": Two(v0=-66.0), "right 1": Two()}
sides = {"left 1": "left", "left 2": "left", "right 1": "right"}
links = [
    chains.Link("fibre 1", name, delay=0.5, strength=60.0) for name in cells
] + [
    chains.Link("fibre 2", name, delay=0.5, strength=60.0)
    for name in ("left 1", "left 2")
]
population = populations.Population(cells, sides, fibres, links)
result = population.run(20.0, workers=1)
for train in result.spikes:
    print(train.source, train.population, len(train.times_ms))
print(result.summed)
```

```text
left 1 left 1
left 2 left 1
right 1 right 0
{'left': 100.0, 'right': 0.0}
```

The numbers in this example are made up to show the call. They are not
measured values. Here one fibre alone does not fire a cell, and two
together do.

`population.run(t_end)` returns two things:

- `spikes`: a `Train` for each cell. Its source is the cell's name and its
  population is the cell's side. `trains.save` writes them to a file.
- `summed`: the summed rate of each side, in spikes per second. It is the
  number of spikes of all cells of the side, over the length of the run.
  Above, the left side has 2 spikes in 20 ms: 100 spikes per second.

What to know:

- **The cells run as rows of [`msoaxon.batch`](api.md).** `workers` and
  `executor` mean what they mean there. The result does not depend on
  them: 1 worker and 8 workers give the same bits. In a script that uses
  more than one worker, put the call under `if __name__ == "__main__":`.
- **One cell is a single run.** `population.inputs(t_end)` gives the events
  of each cell. `msoaxon.run` with a cell's events gives that cell's run.
- **The cells do not act on each other.** A link here starts at a fibre.
  For a link between cells, use a chain.
- **msoaxon has no default fibres.** It sets no number of fibres, no rate
  and no strength. The spike times of the fibres are yours: made by hand,
  drawn at random, or read from a file with `trains.load`.
- In a pool, each cell's task carries the events of that cell only. What
  is sent grows with the number of cells.
- **Units are yours to check**, as for a chain. A run warns once
  (`msoaxon.StimulusWarning`) if a link from a fibre that fires gives no
  input before the end of the run. `population.inputs(t_end)` shows the
  events that each cell gets. A link's `site` is checked when the
  population is made.
