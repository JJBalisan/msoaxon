# msoaxon

````{important}
**These pages are for msoaxon 2.0.0rc1, a trial version of 2.0.0.** Please try
it and [tell us what breaks](https://github.com/JJBalisan/msoaxon/issues). For
results you publish, keep 1.14.0 until 2.0.0 is out. To install the trial
version, in a new virtual environment with Python 3.11 or newer:

```bash
pip install msoaxon==2.0.0rc1
```

Code written for 1.x needs changes: the [migration guide](migration-2.0.md)
lists each one.
````

Simulate the axon of a neuron that compares the timing of sounds at the two
ears: a principal cell of the medial superior olive (MSO). Two models, one with
45 compartments and one with two, and the searches and measures built on them.

Which page answers your question?

| You want to | Read |
|---|---|
| fire a first spike, find a threshold, change the cell | [Quickstart](quickstart.md) |
| know a function, its arguments, units and results | [API reference](api.md) |
| know the model, every setting, and how the results compare with experiments | [PYTHON.md](python.md) |
| move code from msoaxon 1.x to 2.0 | [Migration guide](migration-2.0.md) |
| see what changed between versions | [Changelog](changelog.md) |
| report a problem or change the code | [Contributing](contributing.md) |

The source is on [GitHub](https://github.com/JJBalisan/msoaxon). The pages are
built from `docs/` and the docstrings of the package.

```{toctree}
:hidden:
:caption: Pages

quickstart
python
api
migration-2.0
changelog
contributing
```
