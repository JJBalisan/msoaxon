# Choose a cell

Use `Multi` to follow a spike along the axon or to change its shape. Use
`Two` to model the soma and axon as two coupled compartments. You can ask
the same question of either cell. For example, how much current at the
soma just makes it fire?

```python
from msoaxon import Multi, Two, somatic

for cell in (Multi(), Two()):
    print(type(cell).__name__, somatic.rheobase_current(cell), "pA")
```

## Choose what to change

Both cells default to `v0=-68.0` mV, `node=3`, `model_type="active-full"`
and `tol=1e-8`. The solver uses `tol` for both relative and absolute
error. The [input site](inputs.md) is a separate choice.

`node` does not mean the same thing in the two models:

- In `Multi`, it is the compartment where a spike is read. It does not
  change the cell.
- In `Two`, it chooses the compartment of the 45-compartment axon whose
  properties make the second compartment. Another `node` is another cell.
  The rheobase is 3851 pA at node 3 and 3536 pA at node 5.

For `Two`, only nodes 3 and 5 come with their own axonal sodium
conductance. At any other node from 2 to 45, a model type with axonal
sodium, such as the default, needs `gNa2` in `params`. Node 1 is the soma
and is refused.

A cell keeps its settings. Make a new cell for each condition so you can
run it alongside the original.

## Change the shape or the membrane

In the default `Multi`, compartment 1 is the soma, 2 and 3 form the axon
initial segment (AIS), and 21 internode and node pairs follow. To separate
a change in AIS length from a change in low-threshold potassium conductance
(KLT), try each on its own. Here all three cells start at rest.

```python
from msoaxon import Multi, multi, somatic

rest = {"rebalance_rest": True}
control = Multi(membrane=rest)
longer = Multi(morph=multi.with_axon(ais_length=30), membrane=rest)
less_klt = Multi(membrane={**rest, "soma_klt_scale": 0.5})
for cell in (control, longer, less_klt):
    print(somatic.rheobase_current(cell), "pA")
```

Give `morph` the shape and `membrane` the arguments to `multi.membrane`.
Channel densities are per unit area. A longer node therefore has more
channels at the same density. To put inputs on separate dendrites, use
`multi.with_dendrites()` as the shape. It takes membrane from the lumped
soma, keeping the total area. See [axon dimensions](geometry.md#axon-geometry)
and [dendrites](geometry.md#dendrites) for the compartment layout.

For `Two`, give `params` the arguments to `two.get_params`. Use the
[two-compartment table](models.md#two-compartment-model-twotwo_cpt-twocptm)
to choose the coupling or membrane settings.

## Use a published preset

The `multi` and `two` modules each supply dictionaries of settings. Use
the dictionary for your model. `KHURANA_2012_H` changes the h current and
has two sources. The activation curve, the conductance and the reversal
potential are from Khurana et al. 2012. That paper does not say how the
time constants depend on voltage, so the two gates and their time
constants are from Khurana et al. 2011.

```python
from msoaxon import Multi, Two, multi, two, somatic

for cell in (
    Multi(membrane=multi.KHURANA_2012_H),
    Two(params=two.KHURANA_2012_H),
):
    print(somatic.rheobase_current(cell), "pA")
```

To change high-threshold potassium current (KHT) too, combine the settings
with `{**multi.KHURANA_2012_H, **multi.NABEL_2019_KHT}`. Check the
[preset table](models.md#whole-cell-h-and-kht-presets) before interpreting
a difference. A preset can change conductance and reversal potential as
well as gating.

## Decide whether to start at rest

In a default `Multi`, `v0` sets the initial voltage. The gates start near
their steady state at -68 mV. The cell can still be settling when the
input arrives. Changing the initial voltage alone can even produce a spike
without input. See [initial state and rest](models.md#45-compartment-model-multimso_axon-msoaxonm).

With `rebalance_rest=True`, the cell starts at rest and the soma rests at
`v0`. The leak of the internodes and nodes is balanced for `axon_rest`,
which defaults to -68 mV. The whole-cell h and KHT presets for `Multi`
already request this. To set somatic rest, leave `axon_rest`
unchanged and set `v0` on the cell.

```python
from msoaxon import Multi, somatic

cell = Multi(
    v0=-58.0, membrane={"soma_na_vhalf": -77.0, "rebalance_rest": True}
)
print(somatic.rheobase_current(cell), "pA")
```

If `v0` and `axon_rest` differ, as here, current flows along the axon at
rest and the resting voltage varies along it. In this cell the soma rests
at -58.0 mV, the first internode at -59.3 mV, the first node at -60.3 mV
and the last node at -67.9 mV.

This matters when you look for a spike. By default a spike counts once the
voltage at `node` is 10 mV above the soma. A compartment that rests below
the soma must first make up that difference. In this cell it is 0.17 mV at
the default `node=3`, but 9.9 mV at `node=45`. See the
[spike criterion](spike-criterion.md#which-voltages-are-compared).

For the effect of changing the onset time on each model, see
[the paired inputs](events.md#event-list-input).
