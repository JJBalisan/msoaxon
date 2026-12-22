# API reference

The public API of msoaxon: the functions, cells and results that stay in 2.0.0,
taken from the package's own exports and the docstrings. Old names that 2.0.0
removes are not listed; the table of old and new names is in
[The Python port](port.md#the-new-api). The matplotlib examples of the other
pages are not run when the site is built.

Each section below is one line, `public-api` and a module. A new module
needs its line here; tests/test_docs.py fails when one is missing.

## msoaxon

The names `import msoaxon` provides: the cells, `run` and `batch`, the input
and the warnings.

```{public-api} msoaxon
```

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
