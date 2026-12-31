# Spikes, chains and populations

This page is about more than one cell: the spike times of a cell, how they
are kept in a file, cells that drive each other, and many cells that share
their input.

## Spike times and their files

A spike is counted when the axon rises 10 mV above the soma. That is the
rule of every search in msoaxon. `trains.crossing_times` gives the time of
each such crossing in a finished run. The time is read between the solver's
samples, on a smooth curve through them, so it does not depend on where the
steps fall. With a solver tolerance 10 times tighter, a time moves by less
than a thousandth of a microsecond.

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

The file's name chooses the format:

| Ending | Layout |
|---|---|
| `.csv` | The first row is `source,population,time_ms`. Then one row for each spike. A source without spikes has one row with an empty time. |
| `.npz` | NumPy's format, with four arrays: `source` and `population` (one text for each train), `count` (its number of spikes) and `time_ms` (all times, train after train). |

Both keep every digit, so a file gives back the same numbers.

**The unit is part of the format.** Times are in ms, under the name
`time_ms`. A file without that name is refused. msoaxon does not guess a
unit.

**A file is not trusted.** `trains.load` checks the whole file before it
returns anything:

- the layout above, and nothing else in the file;
- names of 1 to 200 printable characters;
- times that are finite, from 0 to 10^9 ms, and rising within a train;
- a size of at most 64 MiB, 5 million spikes and 100 000 trains.

It never loads pickled data. Such a file is refused, and nothing in it runs.

## A chain of cells

A `Chain` runs cells that drive each other in one direction. Its members
have names. A member is a cell (`Multi` or `Two`) or an input fibre: a
`Train` with fixed spike times. A `Link` joins two members. Each spike of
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
  models of MSO cells. No published evidence of synapses from one MSO cell
  to another was found. msoaxon takes such a link only with
  `hypothesis=True`, and `chain.hypotheses` lists these links. A link from
  a fibre needs no mark.
- **Loops are refused.** A chain goes one way. A link back to an earlier
  cell is an error.
- **A link is excitatory.** Its event has the default kinetics and reversal
  of [`Event`](events.md). There is no inhibitory link yet.
- **A cell's spikes are read at its `node`**, by the rule of the section
  above.
- An event that would start at the end of the run or later is left out.
  A cell that gets no event is run with one event of 0 nS, which is no
  input.
- The start time of the events matters, as for every run: see
  [When the events start](events.md#when-the-events-start).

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

- **The cells run through [`msoaxon.batch`](api.md).** `workers` and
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
- In a pool, each task carries the events of the whole population. For a
  very large population this costs memory.
