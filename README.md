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

The [quickstart](https://github.com/JJBalisan/msoaxon/blob/main/docs/quickstart.md) goes through a first spike, the thresholds
and a changed cell step by step; you need no Python experience.
[PYTHON.md](https://github.com/JJBalisan/msoaxon/blob/main/PYTHON.md) has the details: validation, the Rust modes, calibration
presets, the somatic spike, the coincidence window and benchmarks.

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
`import msoaxon` fails and says how to repair that. Runs use native mode by
default: the whole integration is in Rust. The threshold searches of
`scripts/benchmark_search.py` then take 1.5 s instead of 46 s (PYTHON.md has the
table). `MSOAXON_MODE=exact` runs the numpy reference instead. The two agree
closely, but not digit for digit: PYTHON.md gives the limits, the measured
differences and the exceptions under "Native mode". How to choose a mode is
under "Fast mode" there, and so is how to install without cargo: check out a
release's tag and install the prebuilt wheel of the same release.

| Script | Produces |
|---|---|
| `scripts/combine_all.py` | One stimulus on both models, plotted together |
| `scripts/making_threshold_graphs.py` | Spiking-current thresholds vs stimulus |
| `scripts/coincidence_window.py` | Coincidence-detection windows vs Myoga et al. 2014 |
| `scripts/dendrites.py` | The dendritic 45-compartment variant vs the lumped model |
| `scripts/somatic_spike.py` | Somatic spike size vs Scott et al. 2005 |
| `scripts/benchmark_search.py` | Simulation counts and timings of the threshold searches |
| `scripts/export_neuroml.py` | Both models, the dendritic variant and their settings as NeuroML 2 files |

## The MATLAB files

The comparison of the two models began in 2019 as MATLAB code (`msoAxon.m` and
`TwoCpt.m`). In 2026 it was ported to Python, the `msoaxon` package, which is
now the reference: its results are pinned by the golden traces in `tests/`. The
MATLAB files stay as the history. They are unchanged from 2019 and no longer
have to match the Python.

| File | What it did | Python |
|---|---|---|
| `Combine_all.m` | Sets the parameters and runs both models on one stimulus | `scripts/combine_all.py` |
| `Graphing.m` | Plots the results of `Combine_all.m` | `msoaxon/plotting.py` |
| `TwoCpt.m`, `TwoCptODE.m` | Two-compartment model: parameters, and its ODEs | `msoaxon/two.py` |
| `msoAxon.m` | The 45-compartment model | `msoaxon/multi.py` |
| `Constants.m`, `Area.mat`, `Fractions.mat`, `Coupling.mat` | Areas, fractions and coupling constants | `msoaxon/constants.py`, `msoaxon/data/` |
| `Synaptic.m` | The synaptic input type | `msoaxon/synaptic.py` |
| `Spiking.m` | Spike counting | `msoaxon/spiking.py` |
| `BinarySearch.m` | Binary search for the spiking current threshold | `msoaxon/threshold.py` |
| `Making_Threshold_graphs.m` | Threshold graphs, via `BinarySearch.m` | `scripts/making_threshold_graphs.py` |
| `fitExp.m` | Fits the inverse of the time constant | Not ported (see PYTHON.md) |

`msoAxon.m~` is an earlier draft of `msoAxon.m`, kept as part of that record.
`EPSGpair_Thresholds*.jpg` are the 2019 threshold graphs that the Python is
compared with.

## Contributing

Questions, error reports and small fixes are welcome:
[CONTRIBUTING.md](https://github.com/JJBalisan/msoaxon/blob/main/CONTRIBUTING.md) says how.

## Licence

GNU General Public License v3.0; see [LICENSE](https://github.com/JJBalisan/msoaxon/blob/main/LICENSE).
