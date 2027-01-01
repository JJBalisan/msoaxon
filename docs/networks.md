# Spikes, chains and populations

This page is about more than one cell: the spike times of a cell, and how
they are kept in a file.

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
