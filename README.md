# msoaxon

Simulate the axon of a neuron that compares the timing of sounds at the two
ears: a principal cell of the medial superior olive (MSO).

Use it to ask: how much input makes this cell fire? How closely must two inputs
coincide? What changes if the axon or its ion channels change?

It holds two models based on published work: one with 45 compartments (after
Lehnert et al. 2014) and one with two (after Goldwyn et al. 2019). You can run
both on the same stimuli (steps, ramps, sines, EPSGs and EPSG pairs) and compare
their spiking thresholds.

```bash
pip install msoaxon==2.0.0rc1
```

2.0.0rc1 is a trial version of 2.0.0: please try it and
[tell us what breaks](https://github.com/JJBalisan/msoaxon/issues). Give the
version exactly as shown, in a new virtual environment with Python 3.11 or
newer. For results you publish, keep 1.14.0 until 2.0.0 is out. There are
wheels for CPython on Linux (glibc; x86_64 and aarch64), macOS (arm64 and
x86_64) and Windows (x86_64), so this needs no compiler there.

To work on the code, or to run the scripts in the table below (they are in
the repository and in the source package, not in the wheel; the quickstart
script is in the repository only):

```bash
git clone https://github.com/JJBalisan/msoaxon
cd msoaxon
uv sync                        # needs uv: https://docs.astral.sh/uv
uv run docs/quickstart.py      # a first spike and some thresholds
```

`uv sync` compiles the Rust part of msoaxon, which takes a few minutes the first
time and needs [Rust](https://rustup.rs).

```python
from msoaxon import Multi, coincidence, multi, somatic

cell = Multi()  # the 45-compartment model
# the smallest current step that fires it
print(f"{somatic.rheobase_current(cell):.0f} pA")
# two synaptic inputs at the same time: how strong must each one be?
print(f"{coincidence.coincident_threshold(cell, 0.0):.1f} nS")
# with inputs 3% stronger than that: the window in which they fire it. Either
# input may come first, by up to half of it (about 100 µs)
print(f"{1000 * coincidence.coincidence_window(cell, 0.03).width:.0f} µs")

# the same cell with an axon initial segment of 30 µm instead of 20 µm, and the
# leak adjusted so that it still rests at -68 mV
long_ais = Multi(
    morph=multi.with_axon(ais_length=30), membrane={"rebalance_rest": True}
)
print(f"{somatic.rheobase_current(long_ais):.0f} pA")
```

```text
3784 pA
48.0 nS
201 µs
2956 pA
```

The [quickstart](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/quickstart.md) goes through a first spike, the thresholds
and a changed cell step by step; you need no Python experience.
The pages in [docs/](https://github.com/JJBalisan/msoaxon/tree/v2.0.0rc1/docs) have the details:
the [models](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/models.md), the [Rust engine](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/rust.md),
[validation](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/validation.md), calibration presets, the somatic spike, the
coincidence window and benchmarks ([literature](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/literature.md)).
Code written for msoaxon 1.x needs some changes for 2.0: the
[migration guide](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/migration-2.0.md)
lists each one.

## Installing and testing

```bash
uv sync                  # builds the Rust extension too (needs cargo)
uv run pytest            # the tests, in parallel
```

These steps are for a checkout of the repository. The source package has no
`rust/`, so `uv sync` fails there. Install it together with the `msoaxon_core`
wheel or source package of the same release:
`uv pip install --no-sources . path/to/msoaxon_core-...`.

msoaxon needs its Rust extension, `msoaxon-core`, at its own version: without it
`import msoaxon` fails and says how to repair that. The whole integration is in
Rust. The threshold searches of `scripts/benchmark_search.py` took 1.5 s with
it in 1.x, against 46 s in the numpy and scipy code ([the Rust engine](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/rust.md)
has the table). The two agree closely, but not digit for digit: that page gives
the limits, the measured differences and the exceptions under "The BDF
integrator in Rust", and under "The Rust right-hand sides" how to install
without cargo: check
out a release's tag and install the prebuilt wheel of the same release.

The scripts are in the
[repository](https://github.com/JJBalisan/msoaxon/tree/v2.0.0rc1/scripts) and in
the source package, not in the wheel:

| Script | Produces |
|---|---|
| `scripts/combine_all.py` | One stimulus on both models, plotted together |
| `scripts/making_threshold_graphs.py` | Spiking-current thresholds vs stimulus |
| `scripts/coincidence_window.py` | Coincidence-detection windows vs Myoga et al. 2014 |
| `scripts/dendrites.py` | The dendritic 45-compartment variant vs the lumped model |
| `scripts/somatic_spike.py` | Somatic spike size vs Scott et al. 2005 |
| `scripts/benchmark_search.py` | Timings of the threshold searches as they run in Rust, and their simulation counts from a second pass made from Python |
| `scripts/export_neuroml.py` | Both models, the dendritic variant and their settings as NeuroML 2 files |

## The MATLAB files

The comparison of the two models began in 2019 as MATLAB code; in 2026 it was
ported to Python, the `msoaxon` package, which is now the reference. The MATLAB
files, an earlier draft (`msoAxon.m~`) and the 2019 threshold graphs
(`EPSGpair_Thresholds*.jpg`) are no longer on `main`: they stay unchanged at the
tag [v1.14.0](https://github.com/JJBalisan/msoaxon/tree/v1.14.0), and each file
named below links to it. [msoaxon against the MATLAB code](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/compare-matlab.md)
compares the two on one machine: results, speed, accuracy and size.

| File | What it did | Python |
|---|---|---|
| [`Combine_all.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Combine_all.m) | Sets the parameters and runs both models on one stimulus | `scripts/combine_all.py` |
| [`Graphing.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Graphing.m) | Plots the results of [`Combine_all.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Combine_all.m) | `msoaxon/plotting.py` |
| [`TwoCpt.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m), [`TwoCptODE.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCptODE.m) | Two-compartment model: parameters, and its ODEs | `msoaxon/two.py` |
| [`msoAxon.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m) | The 45-compartment model | `msoaxon/multi.py` |
| [`Constants.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Constants.m), [`Area.mat`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Area.mat), [`Fractions.mat`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Fractions.mat), [`Coupling.mat`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Coupling.mat) | Areas, fractions and coupling constants | `msoaxon/constants.py`, `msoaxon/data/` |
| [`Synaptic.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Synaptic.m) | The synaptic input type | `msoaxon/synaptic.py` |
| [`Spiking.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Spiking.m) | Spike counting | `msoaxon/spiking.py` |
| [`BinarySearch.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/BinarySearch.m) | Binary search for the spiking current threshold | `msoaxon/threshold.py` |
| [`Making_Threshold_graphs.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Making_Threshold_graphs.m) | Threshold graphs, via [`BinarySearch.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/BinarySearch.m) | `scripts/making_threshold_graphs.py` |
| [`fitExp.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/fitExp.m) | Fits the inverse of the time constant | Not ported (see [Validation](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/validation.md)) |

## How to cite

[CITATION.cff](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/CITATION.cff) has
the reference; on GitHub, "Cite this repository" gives it as BibTeX or text.
Name the version you used (`msoaxon.__version__`) too.

## Contributing

Questions, error reports and small fixes are welcome:
[CONTRIBUTING.md](https://github.com/JJBalisan/msoaxon/blob/main/CONTRIBUTING.md) says how.

## Credits

- **The two-compartment model** started from the MATLAB code of Joshua H.
  Goldwyn, Michiel W. H. Remme and John Rinzel for
  [their paper of 2019](https://doi.org/10.1371/journal.pcbi.1006476):
  [TwoCompartmentModel](https://github.com/jhgoldwyn/TwoCompartmentModel),
  GPL-3.0. It was changed from 2019 on (`TwoCpt.m`, `TwoCptODE.m`).
- **The MATLAB code of the 45-compartment model** (`msoAxon.m`, `Constants.m`,
  `Synaptic.m`), which follows
  [Lehnert et al. 2014](https://doi.org/10.1523/JNEUROSCI.4038-13.2014), was
  built by JJ Balisanyuka-Smith and Madison Shoraka during a summer research
  internship supervised by Joshua H. Goldwyn.
- **The Python package** and all work since 2020 are by JJ Balisanyuka-Smith.

msoaxon is the work of JJ Balisanyuka-Smith, who designed it, directed it and
checked its results. AI tools helped to write and review the code and
documentation: Anthropic's Claude for both, and OpenAI models for review. The
author takes full responsibility for the content.

## Licence

Copyright (C) 2019-2026 JJ Balisanyuka-Smith and the msoaxon contributors. Parts
of the two-compartment model: copyright (C) 2018 Joshua H. Goldwyn, Michiel W. H.
Remme and John Rinzel.

GNU General Public License v3.0; see [LICENSE](https://github.com/JJBalisan/msoaxon/blob/main/LICENSE).
