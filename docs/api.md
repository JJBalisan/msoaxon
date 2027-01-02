# API reference

The public API of msoaxon: the functions, cells and results, taken from the
package's own exports and the docstrings. The matplotlib examples of the
other pages are not run when the site is built.

Versions follow [semantic versioning](https://semver.org/): a name on this
page, and its arguments, stay until the next major version. That holds for the
eight [builders](#builders) too. The other functions of `msoaxon.multi`,
`msoaxon.two` and `msoaxon.synaptic`, and the fields of the objects that the
builders return, may change in any version.

## msoaxon

The names `import msoaxon` provides: the cells (`Multi`, `Two`, and `Cell`,
[a cell of your own shape](general-cell.md)), `run` and `batch`,
`batch_part` and `join_batch`, `Compare`, the input, the warnings, and
`FiresWithoutInputError`, the error of a search on a cell that fires before its
input starts.

```{public-api} msoaxon
```

### A batch on a queue

For a sweep that is too long for one job, `batch_part` computes and saves part
k of n, and `join_batch` reads the parts. Save this as `sweep.py`:

```python
import sys

from msoaxon import Multi, Two, batch_part, join_batch, measure

if __name__ == "__main__":
    if sys.argv[1] == "join":
        print(len(join_batch("sweep")), "rows")
    else:
        cells = [Multi(), Two()] * 50
        k = int(sys.argv[1])
        batch_part(measure.passive_response, cells, "sweep", k, 7, workers=2)
```

Run `python sweep.py 0` to `python sweep.py 6`, in any order or at once, then
`python sweep.py join`. With Slurm, the seven jobs are

```bash
sbatch --array=0-6 --cpus-per-task=2 --wrap='python sweep.py $SLURM_ARRAY_TASK_ID'
```

[A batch on a cluster](cluster.md) has complete job scripts, and the same with
Dask.

The rows and their seeds are those of one `batch` with the same arguments, to
the last bit on the same kind of computer with the same libraries. Of each
seven cells in a row every part gets one.

**When a job stops**, run it again with the same arguments: it computes only the
rows that are not saved. A killed process loses at most the rows in flight; a
power cut can lose more, since the files are not forced to disk. A row whose run
raised is saved with its `error` and is not tried again: for that, use a new
folder. Warnings are not saved: the run that computes a row shows them, and they
can be lost when it is killed or stopped by an error. Two jobs may run the same
part at once. If both saved a row, a good one counts before a failed one, and
two different good results are an error. Of two failed ones the first that is
read is kept, also when their errors differ.

**A change between jobs** is refused if it is one of the cells, the seed, the
keywords, msoaxon's own files (its version too), the minor version of Python, or
the code, defaults or attributes of the function itself (its place in the file
does not matter). The type counts too: `1`, `1.0` and `True` are three values,
and so is the order of a dict. **Not seen** are the functions that it calls,
globals (msoaxon's constants too), files that it reads, and numerical libraries.
After such a change use a new folder. As with `batch`, settings of the calling
process (`numpy.seterr`, NumPy's global random state) reach the rows that run in
it, and not those in a pool; the only row left of a part runs in the process,
unless an executor was supplied.

**Do not edit or reload msoaxon while a sweep is under way**; after editing it,
start Python again. The check compares the package's files as they were on disk
when each process first read them. It does not see `importlib.reload`, and it
reads the source files, not the loaded bytecode: a stale `.pyc` file, which
Python can use after two edits of the same size within a second, is not seen
either. An installation without the `.py` files is refused.

**The function** must be at the top level of a module, or a `functools.partial`
of one. A bound method, an object with `__call__`, a lambda and a nested
function are refused before anything is saved: pass their settings as keywords.
So is a decorated function if the decorator returns another one around it
(`functools.wraps`, `functools.lru_cache`); one that returns the function
itself, such as one that only registers it, is taken.

The function and its arguments are compared again before and after every row, in
the process that runs it, with the files of msoaxon as that process first read
them. So a pool that still holds an older version of the function, or that was
started before msoaxon was edited, is an error, and so is a run that changes a
default, an attribute or an argument in place (`x *= 2`), which the next row
would get. That row is not saved. Nor is one that failed with a warning, which a
warning filter made an error: another part may not have the filter, so the part
stops. Remove it.

**Arguments** can be what results can be (below), and functions. A
`functools.partial` can have no attributes of its own. An array must be
writeable and without gaps: a slice with a step such as `x[:, ::2]` reaches a
worker process in another order in memory, which changes the last bit of a sum.
The error names the argument and the fault; give a copy, `x[:, ::2].copy()`.

**Results** can be numbers, text, None, tuples, lists, dicts, numeric NumPy
arrays, and msoaxon's own result types, up to 64 MiB a row as saved (an array
takes twice its size). So return the numbers that you need, not the full traces
of `run`: 64 MiB hold 4 million float64 numbers. Another type is an error that
names the row: a subclass too, an array that is not in the computer's own byte
order, and a type that NumPy reads back as another (`numpy.longlong` is
`numpy.int64` on Linux and macOS). A slice with gaps comes back without them, as
from a pool, and a read-only array comes back writeable.

**The folder** is for one batch only. It holds one small file for each part and
one for each run of a part, whatever the number of rows; parts from several
computers can be copied into one folder if they ran the same files of msoaxon.
Its compiled part counts too: that for another system, or one built from source
again, can differ, and is refused. Checksums find damage, not deliberate
changes. Reading the files runs no code from them.

## msoaxon.somatic

The soma on its own: rheobase and spike amplitude.

```{public-api} msoaxon.somatic
```

## msoaxon.measure

Passive properties and the soma's response to a train.

```{public-api} msoaxon.measure
```

## msoaxon.coincidence

Thresholds, the coincidence window and the spike probability.

```{public-api} msoaxon.coincidence
```

## msoaxon.resonance

Impedance and resonance, subthreshold and at threshold.

```{public-api} msoaxon.resonance
```

## msoaxon.initiation

Where in the axon a spike starts.

```{public-api} msoaxon.initiation
```

## msoaxon.threshold

The halving search of `BinarySearch.m`.

```{public-api} msoaxon.threshold
```

## msoaxon.trains

Spike times with their source, and their files. See
[Spikes, chains and populations](networks.md).

```{public-api} msoaxon.trains
```

## msoaxon.chains

Cells that drive each other in one direction. See
[Spikes, chains and populations](networks.md#a-chain-of-cells).

```{public-api} msoaxon.chains
```

## msoaxon.populations

Many cells with shared input fibres, and the summed rate of each side. See
[Spikes, chains and populations](networks.md#a-population-of-cells).

```{public-api} msoaxon.populations
```

## msoaxon.channels

Ion channels as files: the seven that msoaxon ships, and your own. A file
holds one channel's gates and open fraction, its paper and its licence. A
`Cell` takes them by name or as loaded files
([A cell of your own shape](general-cell.md#channels)). The format of a
file, field by field: [Write a channel file](channel-files.md).

```{public-api} msoaxon.channels
```

## msoaxon.cards

Model cards: what each model of msoaxon is, where its values are from
and how far it was checked. `msoaxon.get_model(name)` returns the
model that a card describes.

```{public-api} msoaxon.cards
```

## msoaxon.comparison

Several models measured with the same inputs, in one table: `msoaxon.Compare`
is `comparison.Compare`. It holds the models, and each `run` of it is one
comparison. A row holds one number with the spike rule and the input scale it
was found with, or the reason that there is none.

A spike is read by two rules, and each row names its own. By the common rule
the compartment `node` rises 23.5 mV above the voltage it had at the start of
the run. A passive cell passes that height too with a large enough step, so a
model with nothing that can drive a spike (no channel whose gates move in the
run and whose reversal is above 0 mV: no sodium) has a reason in these rows
and no number. Every other model has the plain number, and two things are
then in it:

- Near 23.5 mV the spike of a cell with weak sodium can be graded. Its height
  grows with the step, and the threshold is where it passes 23.5 mV, not where
  an all-or-none spike starts.
- A cell that does not start at its rest (it gives `NotAtRestWarning`) moves
  by itself as well. The rule reads from the start of the run, so the number
  holds that movement and the step's together.

```python
import msoaxon

models = msoaxon.Compare({"multi": msoaxon.Multi(), "two": msoaxon.Two()})
table = models.run()
print(table)
table.to_csv("models.csv")
```

Several comparisons of the same models: run the object again with other
inputs, and add the tables. The column `inputs` holds the name of each
`Protocol`, which says where a row is from, so give each its own name.

```python
from msoaxon.comparison import Protocol

strong = models.run(Protocol(name="strong", step_pa=5000.0))
wide = models.run(Protocol(name="wide", margin=0.1))
both = table + strong + wide
print(both.row("two", "spiked", "paper", inputs="strong").value)
both.to_csv("comparisons.csv")
```

```{public-api} msoaxon.comparison
```

## Builders

These make the settings of a cell or the input of a search. The keywords of
`membrane` (but for `v0` and `morph`) are the keys of `Multi(membrane={...})`,
and those of `get_params` (but for `v0`, `node`, `input_node` and
`model_type`) the keys of `Two(params={...})`. `with_axon` and
`with_dendrites` make the `morph` of a `Multi`, and `tree` makes one from
parts of your own. `compartments` gives the compartments of a cell that have a
role, one of `multi.ROLES`. `PairSource` is an event source for `events=`, and
`Inhibition` its `inh`.

### msoaxon.multi

```{public-api} msoaxon.multi
```

### msoaxon.two

```{public-api} msoaxon.two
```

### msoaxon.synaptic

```{public-api} msoaxon.synaptic
```

% For developers: each section above is one line, `public-api` and a module.
% A new module needs its line here; tests/test_docs.py fails when one is
% missing.
