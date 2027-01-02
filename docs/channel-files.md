# Write a channel file

A channel file holds one ion channel: its gates, its open fraction, where
the numbers are from and the licence. `channels.load(path)` reads and
checks your file, and a [`Cell`](general-cell.md) takes what it returns.

The file is strict JSON in UTF-8. Nothing in it is run: a gate is built
from five functions of the voltage, each with named numbers.

## A complete file

This example writes a file, loads it and uses it in a cell. The text
between the triple quotes is the file. Save it as `kx.json` and load it
from there in your own work.

```python
import pathlib
import tempfile

from msoaxon import Cell, channels, somatic

text = """{
  "format": "msoaxon-channel",
  "version": 1,
  "name": "kx",
  "ion": "k",
  "source": "An example, with numbers of no paper.",
  "licence": "CC0-1.0",
  "default": "fit",
  "versions": {
    "fit": {
      "gates": {
        "n": {
          "mode": "inf_tau",
          "inf": {
            "function": "sigmoid",
            "base": 0.0,
            "scale": 1.0,
            "mid_mv": -50.0,
            "slope_mv": -8.0
          },
          "tau_ms": {
            "function": "gaussian",
            "base": 0.5,
            "scale": 2.0,
            "mid_mv": -55.0,
            "width_mv2": 400.0
          }
        }
      },
      "open": [{"weight": 1.0, "powers": {"n": 4}}]
    }
  }
}
"""
with tempfile.TemporaryDirectory() as folder:
    path = pathlib.Path(folder, "kx.json")
    path.write_text(text, encoding="utf-8")
    kx = channels.load(path)

gate = kx.version().gates["n"]
print(kx.name, kx.ion, list(kx.versions))
print("at -50 mV:", gate.inf(-50.0), "and", round(gate.tau_ms(-50.0), 2), "ms")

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
        {"channel": "klt", "gbar": 0.015},
        {"channel": kx, "gbar": 0.005},
    ],
    ena=69.0,
    ek=-90.0,
    node=4,
    hold="offset",
)
print(round(somatic.rheobase_current(cell), 1), "pA just fires it")
```

This channel has one gate, `n`. Its steady state is 1 / (1 + exp((V + 50)
/ -8)). Its time constant is 0.5 + 2 exp(-(V + 55)^2 / 400) ms. The open
fraction is n^4. The current of a compartment is its conductance times
the open fraction times (V - `ek`).

The cell keeps the loaded channel, not the path: the file is not read
again.

## The fields of a file

| Field | Needed | What it is |
|---|---|---|
| `format` | yes | The text `"msoaxon-channel"` |
| `version` | yes | The whole number 1: the version of this format |
| `name` | yes | The channel's name: a lower-case letter, then up to 31 lower-case letters, digits or `_` |
| `ion` | yes | `"na"`, `"k"` or `"nonspecific"`. For `"na"` the cell gives the reversal potential as `ena`, for `"k"` as `ek` |
| `reversal_mv` | with `"nonspecific"` only | The reversal potential in mV, from -200 to 200. A file for `"na"` or `"k"` must not have it |
| `source` | yes | Where the numbers are from |
| `notes` | no | Anything a reader should know |
| `licence` | no | The licence under which the file may be used |
| `versions` | yes | One to eight versions, each under a name of its own |
| `default` | yes | The name of the version that a cell takes if it names none |
| `why` | with two or more versions | Why that version is the default |

`source`, `notes`, `licence` and `why` are text of 1 to 2,000 characters.
Leave an optional field out; do not give it as empty text.

Several versions are for a channel whose paper and code disagree, or that
has two fits: both are kept in one file. In a cell, `{"channel": kx,
"gbar": 0.005, "version": "fit"}` picks one.

## A version

| Field | Needed | What it is |
|---|---|---|
| `gates` | yes | Up to eight gates, each under a name of its own. The names follow the rule for `name` |
| `open` | yes | The open fraction: a list of one to eight terms |
| `note` | no | Text about this version |

A term of `open` is `{"weight": w, "powers": {...}}`. `powers` gives a
whole number from 1 to 8 for each gate of the term. The term is the
weight times each gate to its power, and the open fraction is the sum of
the terms. So `[{"weight": 1.0, "powers": {"m": 3, "h": 1}}]` is m^3 h.

A weight is from 1e-9 to 1, and the weights must not add up to more than
1. Every gate must be in one term at least. A channel without gates has
`"gates": {}` and the one term `{"weight": 1.0, "powers": {}}`: it is
always open.

## A gate

A gate `x` follows dx/dt = (inf(V) - x) / tau(V), with V in mV and tau in
ms. `mode` says how the file gives inf and tau:

| `mode` | Its fields | inf and tau |
|---|---|---|
| `"inf_tau"` | `inf`, `tau_ms`: a function each | as given |
| `"inf_rates"` | `inf`: a function. `numerator_ms`: a number from 1e-9 to 1e9. `base_ms`: a number from 0 to 1e9. `terms`: a list of one to eight functions | inf as given; tau = `numerator_ms` / (the sum of `terms`) + `base_ms` |
| `"alpha_beta"` | `alpha_per_ms`, `beta_per_ms`: a function each | inf = alpha / (alpha + beta); tau = 1 / (alpha + beta) |

Every field of the mode is needed. A gate may also have `tau_scale`, a
fixed factor on its time constant:

| `tau_scale` | tau becomes |
|---|---|
| `{"kind": "times", "value": f}` | tau times f |
| `{"kind": "over", "value": f}` | tau divided by f |
| `{"kind": "q10", "q10": q, "measured_c": a, "target_c": b}` | tau times q^((a - b) / 10) |

`value` is from 1e-6 to 1e6, `q10` from 1 to 10, and the two temperatures
from 0 to 50 °C. The `q10` kind is for a fit that was made at one
temperature and is used at another: it is part of the file and does not
change with the cell.

A cell takes a file's time constants as those at 35 °C. At another
`celsius` it divides every time constant by 3^((celsius - 35) / 10).

## A function

A function is an object whose `function` names one of five. V is the
voltage in mV and d = V - `mid_mv`.

| `function` | Its value | Its numbers |
|---|---|---|
| `"constant"` | `value` | `value` |
| `"sigmoid"` | `base` + `scale` / (1 + exp(d / `slope_mv`))^`power` | `base`, `scale`, `mid_mv`, `slope_mv`; `power` may be left out and is then 1 |
| `"exponential"` | `scale` exp(d / `slope_mv`) | `scale`, `mid_mv`, `slope_mv` |
| `"linoid"` | `scale_per_mv` d / (1 - exp(-d / `slope_mv`)) | `scale_per_mv`, `mid_mv`, `slope_mv` |
| `"gaussian"` | `base` + `scale` exp(-d^2 / `width_mv2`) | `base`, `scale`, `mid_mv`, `width_mv2` |

A linoid at d = 0 has the value `scale_per_mv` times `slope_mv`, its
limit there.

The limits of the numbers:

| Number | From | To |
|---|---|---|
| `mid_mv` | -200 | 100 |
| `slope_mv`, of either sign | 0.5 in size | 1000 in size |
| `width_mv2` | 1e-6 | 1e6 |
| `power` | 0.001 | 8 |
| `value`, `base`, `scale`, `scale_per_mv` | -1e9 | 1e9 |

`value`, `base` and `scale` have the unit of the field that the function
is in: none in `inf` and `terms`, ms in `tau_ms`, 1/ms in `alpha_per_ms`
and `beta_per_ms`. `scale_per_mv` is that unit per mV.

A midpoint has its own sign and a slope either sign. So 1 / (1 + exp(-(V
+ 46) / 11)), which rises with V, is a sigmoid with `mid_mv` -46 and
`slope_mv` -11. A sigmoid with a `slope_mv` above 0 falls with V.

## What is checked

`channels.load` refuses a file that is not as this page says. The error is
a `channels.ChannelFileError`, which is a `ValueError`. Its message names
the file and the field, such as `kx.json:
versions.fit.gates.n.inf.slope_mv: must be between 0.5 and 1000 in size,
of either sign, got 0.1`.

- The file is at most 65,536 bytes of JSON in UTF-8. No key is there
  twice, and no number is NaN or infinite.
- A field that the format does not know is refused, and so is a missing
  one. For `slope` the message says that with its unit it is `slope_mv`.
- A number must be a number: text, `true` and `false` are refused.
- From -200 to 100 mV, every gate's steady state stays from 0 to 1 and
  its time constant from 1e-9 to 1e12 ms, with its `tau_scale`. This is
  decided for every voltage of that range, not for a sample.
- Each function of `terms`, and each of the two rates, is 0 or above in
  that range.

The last two checks can refuse a gate that would do no harm. The range is
cut into pieces every 50 mV and at each `mid_mv` of the functions that
are added. On a piece, the sum is taken to be as small as the lowest
values of its functions there together. Two steep exponentials that cross
far from both midpoints can so be refused, with a time constant that
looks too long. Give one of them the voltage of the crossing as its
`mid_mv`, with its `scale` changed to match, and the file loads.

Beyond -200 to 100 mV nothing is promised.

## What is not in a file

- The density: `gbar` or `g` of the entry in the cell's `channels`.
- The reversal potential of sodium and potassium: the cell's `ena` and
  `ek`.
- The temperature of a run: the cell's `celsius`.
- Expressions or code. A curve that the five functions cannot make has
  no place in a file.

## The files that msoaxon ships

The seven channels of `channels.names()` are files of this format. They
are in the folder `data/channels` of the installed package, and are good
examples to read:

```python
from importlib import resources

from msoaxon import channels

folder = resources.files("msoaxon") / "data" / "channels"
print(channels.names())
print((folder / "klt.json").read_text(encoding="utf-8")[:60])
```

`klt.json` has two gates in the mode `inf_rates`. `ih.json` is a
`nonspecific` channel with a `tau_scale` of the kind `q10`. `kv7.json`
has a gate in the mode `alpha_beta`. `na.json` has two versions, a `why`
and an open fraction of two terms.

The reference is in the [API](api.md): `msoaxon.channels`.
