# Spikes, chains and populations

This page is about more than one cell: the spike times of a cell, and how
they are kept in a file.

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
