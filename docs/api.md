# API reference

The public API of msoaxon: the functions, cells and results that stay in 2.0.0,
taken from the package's own exports and the docstrings. Old names that 2.0.0
removes are not listed; the tables of old and new names are in
[Moving from 1.x to 2.0](migration-2.0.md). The matplotlib examples of the other
pages are not run when the site is built.

Versions follow [semantic versioning](https://semver.org/): a name on this
page, and its arguments, stay until the next major version. That holds for the
six [builders](#builders) too. The other functions of `msoaxon.multi`,
`msoaxon.two` and `msoaxon.synaptic`, and the fields of the objects that the
builders return, may change in any version.

Each section below is one line, `public-api` and a module. A new module
needs its line here; tests/test_docs.py fails when one is missing.

## msoaxon

The names `import msoaxon` provides: the cells, `run` and `batch`, the input,
the warnings, and `FiresWithoutInputError`, the error of a search on a cell
that fires before its input starts.

```{public-api} msoaxon
```

### A batch on a queue

Save this as `sweep.py`. Each job reads the same inputs and writes its own
part in a fresh shared directory. Run `python sweep.py 0` through
`python sweep.py 6` in any order, then `python sweep.py` to join.

```python
import sys

from msoaxon import Multi, Two, batch, measure

if __name__ == "__main__":
    cells = [Multi(), Two()] * 50
    k = int(sys.argv[1]) if len(sys.argv) > 1 else None
    rows = batch(measure.passive_response, cells, workers=2,
                 parts=("sweep", k, 7))
    print(len(rows), "rows")
```

For Slurm, submit `sbatch --array=0-6 --cpus-per-task=2
--wrap='python sweep.py "$SLURM_ARRAY_TASK_ID"'`. On another queue pass
its zero-based job number. Workers need the same directory path within
each job. Separate machines can also copy the numbered folders into one
directory before joining.

Each block of seven cells sends one to each job, rotating the starting
job. Seeds follow the original row numbers. Repeat an interrupted job
with the same arguments. Each worker publishes one file per finished row
by atomic rename, including errors. Use one writer per part and a file
system with atomic rename. Joining reads every part, even empty ones.

The manifest checks the package version, part number and count, and a
SHA-256 digest of ordered cell fields, seed, quantity name and module,
bound partial arguments and keywords in order. It cannot see changes to
function bodies, closures, globals, external files or numerical libraries.
Use a new directory after changes and matching software and hardware for
bitwise results. Checksums detect damage, not deliberate edits.

Rows use JSON with binary values in hex (64 MiB per encoded row). Use
plain numbers, strings, booleans, None, lists, tuples, dictionaries and
ordinary numeric NumPy arrays or scalars. Named results are saved field
by field. Custom result objects, including named tuples kept whole after
a field name collision, cannot be saved.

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

## Builders

These make the settings of a cell or the input of a search. The keywords of
`membrane` (but for `v0` and `morph`) are the keys of `Multi(membrane={...})`,
and those of `get_params` (but for `v0`, `node`, `input_node` and
`model_type`) the keys of `Two(params={...})`. `with_axon` and
`with_dendrites` make the `morph` of a `Multi`. `PairSource` is an event source
for `events=`, and `Inhibition` its `inh`.

### msoaxon.multi

```{public-api} msoaxon.multi
```

### msoaxon.two

```{public-api} msoaxon.two
```

### msoaxon.synaptic

```{public-api} msoaxon.synaptic
```
