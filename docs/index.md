# msoaxon

````{important}
**These pages are for msoaxon 2.0.0rc2, a trial version of 2.0.0.** Please try
it and [tell us what breaks](https://github.com/JJBalisan/msoaxon/issues). For
results you publish, wait for 2.0.0. To install the trial
version, in a new virtual environment with Python 3.11 or newer:

```bash
pip install msoaxon==2.0.0rc2
```
````

Simulate the axon of a neuron that compares the timing of sounds at the two
ears: a principal cell of the medial superior olive (MSO). Two models, one with
45 compartments and one with two, and the searches and measures built on them.

Which page answers your question?

| You want to | Read |
|---|---|
| fire a first spike, find a threshold, change the cell | [Quickstart](quickstart.md) |
| start from NEURON: its terms and units in msoaxon, and one cell in both | [Coming from NEURON](coming-from-neuron.md) |
| choose between the two models | [The models](models.md) |
| choose a model, set its shape, channels or rest | [Choose a cell](cells.md) |
| build a neuron of another shape, with channels from files | [A cell of your own shape](general-cell.md) |
| write the file of an ion channel of your own | [Write a channel file](channel-files.md) |
| apply a current or search with synaptic inputs | [Choose an input](inputs.md) |
| know what a word means here: node, EPSG, rheobase, 3% window | [Glossary](glossary.md) |
| know a function, its arguments, units and results | [API reference](api.md) |
| know how the port is laid out, and the rules of the API | [The Python port](port.md) |
| know the models, every setting and their stimuli | [The models](models.md) |
| know how the Rust engine runs them, and how close it is to the reference | [The Rust engine](rust.md) |
| see how the port was checked, and where it differs from the MATLAB on purpose | [Validation](validation.md) |
| see msoaxon beside the original MATLAB code: results, speed, accuracy, size | [msoaxon against the MATLAB code](compare-matlab.md) |
| compare the results with experiments and other models | [Literature](literature.md), [Somatic spike and resonance](spike-and-resonance.md) |
| know what counts as a spike in a search, and choose another criterion | [What counts as a spike](spike-criterion.md) |
| understand `inf`, `nan` or an error | [The Python port, "When there is no result"](port.md#when-there-is-no-result) |
| drive the cell with lists of synaptic events, inhibition or deprivation | [Events](events.md) |
| vary the axon's geometry, or add dendrites | [Axon geometry and dendrites](geometry.md) |
| run a very large batch on a cluster, with Slurm or Dask | [A batch on a cluster](cluster.md) |
| make a published table again, or see which run gave it | [Provenance of the published tables](provenance.md) |
| move a script of msoaxon 1.14.0 to 2.0 | [Migration guide](migration-2.0.md) |
| see what changed between versions | [Changelog](changelog.md) |
| cite msoaxon | [How to cite](https://github.com/JJBalisan/msoaxon#how-to-cite) |
| report a problem or change the code | [Contributing](contributing.md) |
| know how the code is built, how it checks its inputs, and how it is tested | [Architecture](architecture.md), [How inputs are checked](input-checks.md), [Testing](testing.md) |
| release a version, or publish the website | [Releasing](releasing.md) |

The source is on [GitHub](https://github.com/JJBalisan/msoaxon). The pages are
built from `docs/` and the docstrings of the package.

```{toctree}
:hidden:
:caption: Pages

quickstart
coming-from-neuron
cells
general-cell
channel-files
inputs
glossary
port
models
rust
validation
compare-matlab
compare-matlab-run
compare-matlab-residuals
literature
spike-criterion
spike-and-resonance
events
networks
geometry
cluster
provenance
api
migration-2.0
changelog
contributing
architecture
input-checks
testing
releasing
```
