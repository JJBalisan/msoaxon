# A cell of your own shape

`Multi` and `Two` are the two models of the papers. `Cell` is for any other
neuron: you give its sections, its passive numbers and its channels, and it
goes wherever a `Multi` goes: `msoaxon.run`, the protocols, `batch`,
`batch_part`, a `Chain` and a `Population`.

The words and units are NEURON's where the quantity is the same: `L` and
`diam` in um, `nseg`, `Ra` in Ohm cm, `cm` in uF/cm^2, `g_pas` and `gbar`
in S/cm^2, `e_pas`, `ena` and `ek` in mV, `celsius`.

## Make a cell

A soma and a short axon, with sodium and low-threshold potassium channels:

```python
from msoaxon import Cell, run, somatic

cell = Cell(
    sections=[
        {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1},
        {"role": "axon", "L": 30.0, "diam": 1.0, "nseg": 3, "parent": 1},
    ],
    Ra=150.0,
    cm=1.0,
    g_pas=5e-5,
    e_pas=-68.0,
    v0=-68.0,
    channels=[
        {"channel": "na", "gbar": 0.4, "role": "axon"},
        {"channel": "na", "gbar": 0.02, "role": "soma"},
        {"channel": "klt", "gbar": 0.015},
    ],
    ena=69.0,
    ek=-90.0,
    node=4,
    hold="offset",
)

t, x = run(cell, "step", 5.0, 10.0, 300.0, 20.0)
print("the axon's end rises", round(x[:, 3].max() - x[0, 3]), "mV")
print(round(somatic.rheobase_current(cell), 1), "pA just fires it")
```

Every argument is a keyword. The cell is checked when it is made, and a
message names the entry in words and counts from 1, such as
"channel 2" for the second entry of `channels`.

- `sections` is a list of dicts, the soma first. `parent` is the number of
  the section it hangs on, counted from 1. It hangs on the parent's far
  end, or with `at` on the middle of that compartment of the parent, as a
  side branch. `role` is `"soma"`, `"dendrite"` or `"axon"`.
- Compartment 1 is the soma. The compartments of each section follow in
  the order of `sections`: here the axon is compartments 2 to 4. The
  columns of `x` begin with the voltage of each compartment.
- `node` is the compartment where a spike is read, and `v0` the voltage
  that every compartment starts at.
- `Ra`, `cm`, `g_pas` and `e_pas` take one number, or one for each
  compartment. `g_pas` also takes a rule of the distance from the soma,
  as a channel's `gbar` does ([Channels](#channels)).

Two cells with the same values are equal. A cell cannot be changed: for
another condition make another cell, for example with
`dataclasses.replace(cell, celsius=25.0)`.

## Channels

A channel is a file: its gates, its open fraction, the paper the numbers
are from and the licence. msoaxon ships seven, and reads your own.

```python
from msoaxon import channels

print(channels.names())
klt = channels.get("klt")
print(klt.ion, "|", klt.source)
gate = klt.version().gates["w"]
print(gate.inf(-60.0), gate.tau_ms(-60.0))
```

In `channels` of a cell, `channel` is one of these names, or a file of
your own that `channels.load(path)` has read:
[Write a channel file](channel-files.md) gives the format, with a file to
copy. `version` picks one of the file's versions; left out, it is the
file's default.

`gbar` is the density. It is one number, one number for each compartment,
or a rule of the distance from the middle of the soma:

```python
from msoaxon import Cell

soma = {"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}
dendrite = {"role": "dendrite", "L": 100.0, "diam": 2.0, "nseg": 5}
cell = Cell(
    sections=[soma, {**dendrite, "parent": 1}],
    Ra=150.0,
    cm=1.0,
    g_pas=5e-5,
    e_pas=-68.0,
    v0=-68.0,
    channels=[
        {
            "channel": "ih",
            "gbar": {"rule": "line", "gbar": 1e-5, "slope": 2e-7},
            "role": "dendrite",
        },
        {"channel": "klt", "gbar": 0.01, "role": "soma"},
    ],
    ek=-90.0,
)
print(cell.node, len(cell.sections))
```

A rule is a dict. Its density at the distance x, in um, along the cell
from the middle of the soma:

| `rule` | Its keys | The density at x |
|---|---|---|
| `"constant"` | `gbar` | `gbar` |
| `"step"` | `gbar`, `gbar_far`, `at` | `gbar` before x = `at`, `gbar_far` from there on |
| `"line"` | `gbar`, `slope` | `gbar` + `slope` times x |
| `"exponential"` | `gbar`, `length` | `gbar` times exp(-x / `length`) |

`gbar` and `gbar_far` are in S/cm^2, `slope` in S/cm^2 per um, `at` and
`length` in um. A `length` below 0 makes a density that grows with the
distance. Its size is from 0.001 to 1e6 um.

Every rule can have `begin` and `end`, in um: before `begin` and after
`end` the density is 0. Left out, the rule holds everywhere.

A rule gives a compartment the mean of the density over its length: the
integral of the rule from the compartment's near end to its far end,
over the length. So the whole conductance of a stretch is the rule's, for
any `nseg`. Where `begin` or `end` falls inside a compartment, the part
outside counts as 0.

With `"take": "centre"` in the rule, a compartment gets the value at its
middle, or 0 if its middle is before `begin` or after `end`. For a
constant and a line the two are the same number, unless `begin` or `end`
falls inside the compartment.

A rule that gives a density below 0 anywhere in a compartment is refused.
With `"take": "centre"` only the middle of each compartment counts for
this. A rule that reaches no compartment is refused too.

`role` keeps an entry to the sections of that role. A rule is asked only
there. Numbers that you give must be finite and 0 or above in every
compartment. A channel has one entry per compartment: two entries for the
same channel must have separate places, as the two `na` entries above.

`g`, in place of `gbar`, is the whole conductance of each compartment in
nS: one number, or one for each compartment.

A sodium channel needs `ena` and a potassium channel `ek`. `celsius` is
35 by default, where the files hold. At another temperature every time
constant is divided by `3 ** ((celsius - 35) / 10)`.

## Rest

A cell rests where its currents cancel. That need not be `v0`. A cell
that starts away from its rest drifts before any input, and every call
that runs it warns once with a `NotAtRestWarning`. You can then give the `v0` that it
settles at, or `hold="offset"`:

```python
import dataclasses
import warnings

from msoaxon import Cell, NotAtRestWarning, run

drifting = Cell(
    sections=[{"role": "soma", "L": 20.0, "diam": 20.0, "nseg": 1}],
    Ra=150.0,
    cm=1.0,
    g_pas=5e-5,
    e_pas=-68.0,
    v0=-68.0,
    channels=[{"channel": "klt", "gbar": 0.015}],
    ek=-90.0,
)
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    t, x = run(drifting, "step", 5.0, 10.0, 0.0, 50.0)
print([w.category is NotAtRestWarning for w in caught])
print("it moves", round(abs(x[-1, 0] - x[0, 0]), 1), "mV with no input")

held = dataclasses.replace(drifting, hold="offset")
t, x = run(held, "step", 5.0, 10.0, 0.0, 50.0)
print("held, it moves", round(abs(x[-1, 0] - x[0, 0]), 6), "mV")
```

`hold="offset"` adds to each compartment the constant current that
cancels the others at `v0`, so that `v0` is a rest. That current is not
in any paper: it is a choice of yours, and it makes another cell. If the
leak of a compartment is too small to pass it, the cell is refused. If
the rest it makes is unstable, every call that runs it warns once with
an `UnstableRestWarning`.

## Where an input goes

An input to a `Cell` goes whole into the compartment that `input_node`
names, by default the soma: a step, a ramp and a sine give it `amp` pA,
and a `"Synaptic"` conductance is the one `SynParams` gives. An `"EPSG"`
is never cut off, so its `stop` means nothing. This is not what a `Multi`
does. It keeps the habits of msoAxon.m: a step enters the soma whatever
`input_node` is, the other inputs are scaled by the area of their
compartment over the soma's, and an EPSG ends at `stop`. Pass
`input_scaling="area"` for msoAxon.m's step and scaling on a `Cell`; the
run then warns with a `StimulusWarning`, and its EPSG stays whole. One
habit is a `Cell`'s too: a `"ramp"` is off before 5 ms, and a run that
starts one earlier warns. Start a ramp at 5 ms or later.

## What counts as a spike

For a `Cell`, a spike is `node` rising a criterion above the voltage it
had at the start of the run. A protocol that is given no `criterion` uses
23.5 mV. `Multi` and `Two` keep the papers' rule and their 10 mV.
For 10 mV on a `Cell` give the number, `criterion=10.0`.

No height fits every cell. For a cell of one compartment with small
spikes 23.5 mV is not reliable: give your own `criterion` there.

## From a morphology file

`Cell.from_swc` makes a cell with the shape of an SWC file. The file
gives the sections, and you give the rest of the cell as for `Cell`:

```python
import pathlib
import tempfile

from msoaxon import Cell

swc = """# a soma, a dendrite that forks, and an axon
1 1 0 0 0 10 -1
2 3 10 0 0 1 1
3 3 110 0 0 1 2
4 3 110 80 0 1 3
5 3 110 -60 0 1 3
6 2 0 10 0 0.5 1
7 2 0 310 0 0.5 6
"""
with tempfile.TemporaryDirectory() as folder:
    path = pathlib.Path(folder, "cell.swc")
    path.write_text(swc, encoding="utf-8")
    cell = Cell.from_swc(
        path,
        Ra=150.0,
        cm=1.0,
        g_pas=5e-5,
        e_pas=-68.0,
        v0=-68.0,
        channels=[{"channel": "klt", "gbar": 0.01, "role": "soma"}],
        ek=-90.0,
        hold="offset",
    )
print(len(cell.sections), "compartments")
print("the last:", dict(cell.sections[-1]))
```

The soma is one compartment, the first. Each stretch between the soma, a
fork, a change of the role and an end is cut into compartments of one
length. Each compartment is a section with `nseg` 1, so `cell.sections`
shows the numbers that `node` counts by. The file's types are the roles:
1 is the soma, 2 an axon, 3 and 4 a dendrite.

A compartment is at most `cut` of the length constant at `frequency`
long, 0.05 at 100 Hz by default, as NEURON's `d_lambda` rule. That holds
on average over a stretch: where the stretch is thinner than its
average, a compartment is longer than that. `longest`, in um, sets the
length in place of the two.

A compartment has the area of the file's pieces. Where the radius
changes inside it, its section also has the key `axial_diam`: two
diameters in um, for its near and its far half, which give the axial
resistance of the file's cones. You can give `axial_diam` to a section
of your own that tapers. It needs `nseg` 1 and is not for the soma.

## A cell of whole compartments

Some models have no shape. They are a few compartments, each with a
capacitance and its conductances, and a conductance between them. Write
such a cell with `compartments` and `links` in place of `sections`:

```python
import msoaxon
from msoaxon import somatic

cell = msoaxon.Cell(
    compartments=[
        {"cap_pf": 30.0, "g_leak_ns": 16.0, "e_leak_mv": -58.0},
        {"cap_pf": 14.0, "g_leak_ns": 4.0, "e_leak_mv": -60.0},
    ],
    links=[{"from": 1, "to": 2, "g_ns": 56.0}],
    channels=[
        {"channel": "klt", "g": [200.0, 50.0]},
        {"channel": "kht", "g": [0.0, 100.0]},
        {"channel": "na", "version": "scott_2010", "g": [0.0, 3000.0]},
    ],
    ena=55.0,
    ek=-106.0,
    v0=-58.0,
    node=2,
    hold="offset",
)
t, x = msoaxon.run(cell, "step", 5.0, 10.0, 200.0, 20.0)
print(x[:, 1].max())
print(somatic.rheobase_current(cell))
```

Each compartment has exactly three numbers: `cap_pf`, its capacitance in
pF, above 0; `g_leak_ns`, its leak in nS, 0 or above; and `e_leak_mv`,
the leak's reversal in mV. A link joins two compartments, counted from
1, with `g_ns` nS between them. Which end is `from` and which is `to`
does not matter, and neither does the order of the links. A cell of one
compartment has `links=[]`.

A channel has `g`: one number for each compartment, in nS, and 0 where
the channel is not. `gbar` and `role` are of sections and are refused
here. The rest is as for sections: `ena`, `ek`, `celsius`, `v0`, `node`,
`tol` and `hold`, the warning of a start that is no rest, and every
place a `Cell` goes. Compartment 1 is where an input enters unless
`input_node` names another, and the input goes whole into it.

What is refused, each with a message that says why:

- `sections`, `Ra`, `cm`, `g_pas` or `e_pas` beside `compartments`. A
  cell has one form.
- A loop of links, two links between one pair, and a compartment that
  the links do not join to the first. The links make a tree.
- A compartment with no leak and no channel: it has no rest of its own.
- `input_scaling="area"`: such a cell has no area to scale by.
- A function that reads the parts of a `Multi`'s axon, as for every
  `Cell`.

## Limits

What `Cell` does not check:

- That `nseg` is large enough. A section that is cut too coarsely runs,
  and gives the answer of the coarse cell. `Cell.from_swc` cuts by a
  rule; a cell that you write by hand is cut as you say.
- That a value is in the unit it should be. `L`, `diam`, `Ra`, `cm` and
  `g_pas` far from any neuron's get a warning, and the ranges are wide. A
  channel's density is only checked to be finite and not below 0.
- That `v0` is a rest, beyond the warning. A drift of less than 0.1 mV in
  the first 50 ms gives no warning.
- Whether the rest that `hold="offset"` makes is stable, for a cell of
  more than 2000 state variables (its compartments and their gates).
- Whether a spike began somewhere else. A search on a `Multi` says so
  when its input fires the axon and `node` shows no spike. On a `Cell`
  the search returns `inf`: read the spike at the compartment where you
  expect it.

What a `Cell` cannot have:

- Reversals that differ between compartments: `ena` and `ek` are the
  whole cell's.
- A conductance that changes with temperature: `celsius` changes the
  time constants only.

Two protocols refuse a `Cell` and say why:
`initiation.initiation_fractions` needs a `Multi`, whose axon has named
parts, and `coincidence.calibrated_gna2` needs a `Two`.

The reference is in the [API](api.md): `msoaxon.Cell` and
`msoaxon.channels`.
