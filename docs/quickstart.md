# Quickstart

You will fire one spike, find two kinds of threshold, and change the cell. You
need no Python experience; if you know MATLAB, most of it will look familiar.

## Install

You need Python 3.11 or newer. In a terminal, make a new virtual environment
and install msoaxon into it:

```bash
python -m venv msoaxon-env
source msoaxon-env/bin/activate    # Windows: msoaxon-env\Scripts\activate
pip install msoaxon==2.0.0rc2
```

On some computers the first command is `python3`. Give the version exactly as
shown: it is a trial version of 2.0.0. This needs no compiler. There are wheels
for CPython on Linux (glibc; x86_64 and aarch64), macOS (arm64 and x86_64) and
Windows (x86_64).

The sections below explain the code step by step. Copy it into a file
`first_spike.py` as you read, and run the file:

```bash
python first_spike.py
```

That takes a few seconds.

**To change msoaxon itself, or to run the scripts of the repository,** you need
[uv](https://docs.astral.sh/uv/getting-started/installation/),
[git](https://git-scm.com/downloads) and [Rust](https://rustup.rs) instead:

```bash
git clone https://github.com/JJBalisan/msoaxon
cd msoaxon
uv sync                        # fetches Python and all packages, compiles
uv run docs/quickstart.py      # runs the code of this page
```

The third line compiles for a few minutes, once. On Windows, Rust also needs
Microsoft's C++ build tools (several GB); its installer offers them. The file
`docs/quickstart.py` holds the code of this page up to "Your own cell". To try
your own changes, copy it, edit the copy and start it with `uv run`. In the
file the code stands under `def main():`; the last section says why.

## One spike

First load the parts you need. `import` does what adding a toolbox to the path
does in MATLAB.

```python
import matplotlib.pyplot as plt

import msoaxon
from msoaxon import Multi, coincidence, multi, somatic
```

`Multi()` is a neuron of the gerbil's medial superior olive (MSO): a soma and its
axon in 45 compartments, resting near -68 mV. This sends a current of 4000 pA
(4 nA) into the soma from 5 to 10 ms, and follows the cell for 15 ms:

```python
cell = Multi()
t, x = msoaxon.run(cell, "step", start=5, stop=10, amp=4000, t_end=15)
soma = x[:, 0]  # compartment 1
axon = x[:, 2]  # compartment 3, in the axon initial segment
print(f"peak: soma {soma.max():.1f} mV, axon {axon.max():.1f} mV")
```

```text
peak: soma -51.1 mV, axon -22.1 mV
```

**Is that a spike?** Yes. In this neuron the spike starts in the axon, and only a
small part of it reaches the soma. That is why msoaxon looks at the axon: it
counts a spike when the axon rises 10 mV above the soma.

**Units** are mV, ms, pA and nS. Lengths of the axon are in µm.

**Counting:** compartments count from 1, as in MATLAB, but Python counts the
columns of `x` from 0. So compartment 3 is `x[:, 2]`, where MATLAB has `x(:, 3)`.
Each row of `x` belongs to one time in `t`.

The compartments of a `Multi`:

- 1: the soma
- 2 and 3: the axon initial segment
- 4: the first internode
- 5: the first node of Ranvier
- then internodes and nodes in turn, up to 45: the last node

In a `Two`, the model with two compartments, the axon is `x[:, 1]`. There
`x[:, 2]` is a gate, not a voltage.

The plot goes to the file `first_spike.png`:

```python
plt.plot(t, soma, label="soma")
plt.plot(t, axon, label="axon initial segment")
plt.xlabel("time [ms]")
plt.ylabel("voltage [mV]")
plt.legend()
plt.savefig("first_spike.png")
```

## Thresholds

The rheobase is the smallest current step that fires the cell. `rheobase_current`
finds it by trying many steps. Each step is 100 ms long, and this length is
fixed:

```python
print(f"rheobase: {somatic.rheobase_current(cell):.0f} pA")
```

```text
rheobase: 3784 pA
```

For a shorter pulse, search yourself. This finds the threshold of a step of
0.5 ms. It halves the range between a current that does not fire the cell and
one that does, until the two are 1 pA apart:

```python
low, high = 0, 20000  # pA: low does not fire, high does
while high - low > 1:
    amp = (low + high) / 2
    t, x = msoaxon.run(cell, "step", start=5, stop=5.5, amp=amp, t_end=20)
    if (x[:, 2] - x[:, 0]).max() > 10:  # a spike
        high = amp
    else:
        low = amp
print(f"threshold of a 0.5 ms step: {high:.0f} pA")
```

```text
threshold of a 0.5 ms step: 3975 pA
```

MSO neurons compare when the inputs from the two ears arrive. Here two equal
synaptic inputs (EPSGs) reach the soma, up to 0.2 ms apart. How strong must each
one be to fire the cell?

```python
for delay in (0.0, 0.1, 0.2):
    g = coincidence.coincident_threshold(cell, delay)
    print(f"two EPSGs {delay} ms apart: {g:.1f} nS each")
```

```text
two EPSGs 0.0 ms apart: 48.0 nS each
two EPSGs 0.1 ms apart: 49.4 nS each
two EPSGs 0.2 ms apart: 54.2 nS each
```

The further apart the inputs are, the stronger they must be.

## Your own cell

Change the shape with `morph` and the ion channels with `membrane`. This cell has
an axon initial segment of 30 µm instead of 20 µm, and half the low-threshold
potassium conductance (KLT) at the soma:

```python
changed = Multi(
    morph=multi.with_axon(ais_length=30),
    membrane={"soma_klt_scale": 0.5, "rebalance_rest": True},
)
print(f"rheobase, changed cell: {somatic.rheobase_current(changed):.0f} pA")
```

```text
rheobase, changed cell: 1957 pA
```

This cell fires at about half the current. `"rebalance_rest": True` keeps the
resting voltage at -68 mV. Without it, a change of the channels can also move the
resting voltage (here to about -66 mV), and then you would see two effects at
once.

## Many runs at once

Some functions use all the processor cores of your computer, such as
`coincident_threshold_curve`, `spike_probability`, the resonance scans and
`msoaxon.batch`. They start more Python processes, and each of those loads your
script again. So a script that calls one must have this form, with all its code
but the imports in `main`. Put this one in a file of its own:

```python
import msoaxon
from msoaxon import Multi, coincidence, multi, somatic


def main():
    curve = coincidence.coincident_threshold_curve(Multi(), [0.0, 0.1, 0.2])
    print(curve.round(1))

    lengths = [10, 20, 30]  # of the axon initial segment, in µm
    cells = [Multi(morph=multi.with_axon(ais_length=n)) for n in lengths]
    rows = msoaxon.batch(somatic.rheobase_current, cells)
    for length, row in zip(lengths, rows):
        print(f"initial segment {length} µm: rheobase {row['value']:.0f} pA")


if __name__ == "__main__":
    main()
```

```text
[48.  49.4 54.2]
initial segment 10 µm: rheobase 5991 pA
initial segment 20 µm: rheobase 3784 pA
initial segment 30 µm: rheobase 2938 pA
```

`msoaxon.batch` computes one quantity for many cells and gives one row per
cell. A whole row is about 5,000 characters, as it holds all the settings of
the cell, so print only the result, `row["value"]`. `ais_length` changes only
the initial segment; `internode_length` sets the length of the internodes.

Without the last two lines every new process would start the calculation anew.
Python stops that with a long error, which ends in `BrokenProcessPool`.

## Where to go next

- `help(coincidence.coincident_threshold)` in Python explains a function; it works
  for every function. `python` starts Python (`uv run python` in the
  repository).
- The [API reference](api.md) lists every function with its arguments and units.
  [Events](events.md) shows how to drive the cell with your own synaptic input.
- [The models](models.md) describes the model and every setting, and
  [Comparison with the literature](literature.md) how the
  results compare with experiments.
- The table in the [README](../README.md) lists ready-made scripts that draw whole
  figures.
