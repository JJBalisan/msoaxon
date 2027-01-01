# Spikes, chains and populations

This page is about more than one cell: the spike times of a cell, how they
are kept in a file, and cells that drive each other.

## Spike times and their files

A spike is counted when the axon rises 10 mV above the soma. That is the
rule of every search in msoaxon. `trains.crossing_times` gives the time of
each such crossing in a finished run. The time is read between the solver's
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
  models of MSO cells. In the models and abstracts that were read for the
  plan of this work, no published evidence of functional synapses from one
  mature MSO cell to another was found. That was a study of published
  models, not a survey of the anatomy. msoaxon takes such a link only with
  `hypothesis=True`, and `chain.hypotheses` lists these links. A link from
  a fibre needs no mark.
- **Loops are refused.** A chain goes one way. A link back to an earlier
  cell is an error.
- **A link is excitatory.** Its event has the default kinetics and reversal
  of [`Event`](events.md). There is no inhibitory link yet.
- **A cell's spikes are read at its `node`**, by the rule of the section
  above.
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
