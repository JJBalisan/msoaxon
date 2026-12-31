# Moving from msoaxon 1.x to 2.0

Most code needs three changes:

1. install `msoaxon-core`;
2. remove `mode=`;
3. give each function a cell, `Multi(...)` or `Two(...)`, in place of `model`,
   `v0`, `node`, `mem=` and `model_kw`.

The new call gives the same number as the old one, to the last digit, except
where this page says otherwise ("Numbers that change", at the end). One
exception is general: a threshold search of a cell with changed settings can
end on another value inside its tolerance (`rel_tol`) than 1.14.0's did; see
"Late spikes" there. Two more depend on how a number is given, not on the
call: a single number given as `np.float16`, `np.float32` or `np.longdouble`,
and the default EPSG kinetics given as a list; see "Narrow NumPy numbers" and
"The default kinetics in a list" there. Compare
the two with the same versions of numpy and scipy: another version of those can
change the last few digits by itself.

**If you ran 1.x without `msoaxon-fast`** (a plain `uv sync`; it then warned
that it ran `mode="exact"`), all your numbers were exact-mode numbers, though
your code never said so. They all change a little, as the first four rows of
"Numbers that change" show: most in the fifth to seventh digit.

**Read "Membranes" first.** One change there gives no error: code that passes
`mem.morph` still runs, but on the plain cell, without the membrane's settings.

## Installing

| 1.x | 2.0 |
|---|---|
| msoaxon ran without its compiled part, more slowly and with a warning | msoaxon needs `msoaxon-core` at its own version; without it `import msoaxon` fails and says how to repair that |
| `pip install "msoaxon[fast]"`, `uv sync --extra fast` | the same commands still work; the extra adds nothing now |
| package `msoaxon-fast`, module `msoaxon_fast` | package `msoaxon-core`, module `msoaxon_core` |
| a wheel installed by hand: `msoaxon_fast-1.14.0-...whl` | `uv pip uninstall msoaxon-fast`, then install the `msoaxon_core` wheel of the same release as msoaxon (another version fails at import) |
| numpy, scipy, matplotlib, threadpoolctl at any version | at least numpy 2.0.0, scipy 1.13.0, matplotlib 3.9.0 and threadpoolctl 3.1.0 |

Never run `pip install msoaxon-fast`: this project has not put that name on
PyPI and never will, so whatever is there is somebody else's code.

## Modes

1.x had three ways to run a model: `"exact"` (numpy and scipy), `"fast"` and
`"native"` (Rust). 2.0 keeps only the last, without a name. Its numbers are
1.14.0's `"native"` numbers.

| 1.x | 2.0 |
|---|---|
| `multi.mso_axon(..., mode="exact")`, `mode="fast"`, `mode="native"` | `multi.mso_axon(...)`: leave `mode` out. Any `mode=` is a `TypeError` |
| `two.two_cpt(..., mode="exact")` | `two.two_cpt(...)` |
| `MSOAXON_MODE=exact` or `fast` in the shell | unset it: either is a `ValueError`. `MSOAXON_MODE=native` is still accepted |
| `warnings.filterwarnings("ignore", category=msoaxon.DriftWarning)` | delete the line: `msoaxon.DriftWarning` is gone |
| `python scripts/<script>.py --mode exact` | `python scripts/<script>.py` (no script takes `--mode`) |
| results of `"exact"` or `"fast"` | msoaxon 1.14.0, from its tag and GitHub release |

## Membranes

| 1.x | 2.0 |
|---|---|
| `Multi(morph=mem.morph)`, with `mem = multi.membrane(-68.0, morph=cell, ih_density_scale=1.5)` | `Multi(morph=cell, membrane={"ih_density_scale": 1.5})`. **The old line runs without an error, but on the plain cell** |
| `multi.mso_axon(..., morph=mem.morph)` | `multi.mso_axon(..., mem=mem)`. **The old line runs without an error, but on the plain cell** |
| `b = multi.membrane(-68.0, morph=a.morph, soma_klt_scale=0.5)` after `a = multi.membrane(-68.0, morph=cell, ih_density_scale=1.5)` | `b = multi.membrane(-68.0, morph=cell, ih_density_scale=1.5, soma_klt_scale=0.5)`: all settings in one call. The old lines run, but `b` loses `a`'s settings |
| `mem.morph.g_na`, `.g_klt`, `.g_h`, `.g_kht`, `.g_lk`, `.cap` | `mem.g_na`, `mem.g_klt`, `mem.g_h`, `mem.g_kht`, `mem.g_lk`, `mem.cap`. The old names still exist, but hold the values the membrane started from: with `temperature=30.0` the largest `mem.morph.g_na` was 2.828 nS/µm² and is 4.0 now, and `g_klt` was 1.096 and is 1.55 |
| `mem.key[0]` | `mem.v0` |
| `morph.jac * other` with `morph.jac` a `scipy.sparse.csc_matrix` (the matrix product) | `morph.jac @ other`. `Morphology.jac` is a `scipy.sparse.csc_array` now, as scipy 2.0 asks: **`*` multiplies entry by entry**, so the old line runs but gives another result (for the default cell, `jac * jac` has 943 stored entries, `jac @ jac` 3,435). Since SciPy 1.14, use `.toarray()` for `.A` and `.T.conjugate()` for `.H` |
| `mem.key` | `mem.settings`: `((name, value), ...)`, the voltage and every setting not at its default |
| `mem.morph_key` | `mem.morph` |
| `multi.Applied`, `Morphology.applied` | `mem.settings` |
| `multi.warn_if_unknown(...)` | delete it |
| `multi.with_axon() == multi.LUMPED` is False | it is True: two cells are equal when their contents are. Compare `a.key == b.key` to ask how they were built |
| `cell.g_h[0] *= 2` | `g_h = cell.g_h.copy(); g_h[0] *= 2; cell = dataclasses.replace(cell, g_h=g_h)`: the arrays are read-only |
| a float32, float16 or integer density array | `np.asarray(x, dtype=float)`; the other types are a `TypeError` |
| `cell.labels + ["x"]` | `list(cell.labels) + ["x"]`: `labels` is a tuple |
| `pickle.load(...)` of a 1.x cell or membrane | build it again; save its settings, not the object |
| `Membrane(...)` by hand | `multi.membrane(...)`, or `dataclasses.replace` on its result (it has the new required fields `v0`, `cap`, `g_kht`, `g_h` and `g_lk`) |

## Cells

A cell is `msoaxon.Multi(v0, node, model_type, morph, membrane, tol)`, the
45-compartment model, or `msoaxon.Two(v0, node, model_type, params, tol)`, the
two-compartment one. In a `Multi`, `node` is the compartment where the spike is
detected, and changes nothing in the run. In a `Two` it is the axon compartment
that the model's second compartment stands for: it sets the coupling and the
channel fractions, and so the run itself, and the spike is detected in that
second compartment. A cell keeps its own copy of its settings: a list or array
among `params` or `membrane` (such as `ih_tau_fit`) becomes a tuple, and a dict,
a set, a masked value or an object of your own class there is a `ValueError`.

`TwoCpt.m` calibrated the axonal Na conductance, `gNa2`, for nodes 3 and 5 only,
and gives every other node 140 nS. A `Two` at another node ran with that value
without a word; it is now a `ValueError` where the cell is used, unless its
`params` give `gNa2`. For 1.x's result, write
`Two(node=7, params={"gNa2": 140.0})`. To calibrate it, use
`coincidence.calibrated_gna2(Two(node=7), target)`, which takes the cell without
one. This holds for the model types with axonal Na, `"active-full"` and
`"Active-sodium"`. The others, such as `"active-H"`, do not use the value: their
cells run at any node without it, as in 1.x. `two.two_cpt` and
`two.get_params` are as they were.

A cell is checked where it is written. `Multi(...)` and `Two(...)` refuse a
`node` outside the model's range (1 to 45 for a `Multi`, to 46 on a morphology
with a hillock; 2 to 45 for a `Two`), an unknown `model_type` and a `tol` that
is not > 0, with a `ValueError` that ends in `(node of Multi())`. The ranges
of the values in `membrane` and `params` are checked at the first use, where
the cell is built.

A function that takes a cell takes all else by keyword now, but for the one or
two arguments that every call needs (a delay, a frequency, a current): each table
shows which.

| 1.x | 2.0 |
|---|---|
| `"multi", node=3, v0=-68.0` | `Multi(v0=-68.0, node=3)`; these are the defaults, so `Multi()` |
| `"two"` | `Two()` |
| `"multi", v0=-60.0` (any v0 but −68 mV, without `rebalance_rest`) | `Multi(v0=-60.0)`: a run gives the same numbers, with a `msoaxon.NotAtRestWarning` once a call; a search is refused when, before the input, a compartment spikes: it rises by at least 30 mV above its own start, with an upstroke of at least 100 mV/ms (see "Wrong input that now raises"). Without `rebalance_rest` the cell only starts at v0. With the other settings at their defaults, the soma returns to about −68 mV within 5 ms, and from about −62 mV up the far axon fires at the start without input, in 1.x too. Other membrane settings can change both results: with `klt_to_leak="chord"` from −60 mV the soma is at −81.7 mV at 5 ms and no spike is fired, and for a membrane with `klt_to_leak` the warning names no resting voltage. With the default settings `coincident_threshold(Multi(v0=-60.0), 0.0)` is refused (`FiresWithoutInputError`, #430) and `coincident_threshold(Multi(v0=-80.0), 0.0)` is searched, and `ap_amplitude` measures its `peak_above_rest` from the soma's voltage just before the step. `Multi(v0=-60.0, membrane={"rebalance_rest": True})` is a cell at rest at −60 mV, with other numbers. `multi.mso_axon` called directly warns once a run |
| `mem=multi.membrane(-68.0, ih_density_scale=1.5)` | `Multi(membrane={"ih_density_scale": 1.5})`. The membrane is built at the cell's own `v0` (one call this changes is under "Resonance and threshold") |
| `model_kw={"gC": 56.4, "tol": 1e-5}` (two compartments) | `Two(params={"gC": 56.4}, tol=1e-5)`. `Two(params=model_kw)` refuses `tol` |
| `model_kw={"model_type": "active-H"}` | `Two(model_type="active-H")` or `Multi(model_type=...)` |
| `model_kw={"max_step": x}` or `{"stop_on_spike": y}` | `max_step=x`, as a keyword of the function, where it takes it (see "Run options"); no function below takes `stop_on_spike` |
| any other `model_kw` key | not taken by the functions below; `msoaxon.run(cell, ..., **kw)` still takes it |

## Run options

`max_step` (the solver's largest step, in ms) and `stop_on_spike` (end the run
as soon as the axon compartment, `node` for `Multi`, the second compartment for
`Two`, rises this many mV above the soma) were keys of `model_kw`. Now
`max_step` is a keyword of the functions below; leaving it out, or giving
`None`, means the function's own default, as leaving the key out did. None of
them takes `stop_on_spike`: `msoaxon.run(cell, ..., stop_on_spike=y)` still
does.

| Function | `max_step=` |
|---|---|
| every `coincidence` function but `threshold_curve_width` | yes |
| `somatic.step_fires`, `step_response`, `rheobase_current`, `ap_amplitude` | yes |
| `measure.passive_response`, `train_resistance` (default 0.01), `initiation.initiation_fractions` | yes |
| `resonance.soma_impedance`, `subthreshold_resonance_scan`, `sine_threshold_current`, `epsg_train_threshold_conductance`, `spike_resonance_scan`, `epsg_resonance_scan` | yes |

- `ap_amplitude` takes no `stop_on_spike`: it needs the whole spike.
- **The measurements that read their runs whole take no `stop_on_spike`:**
  `soma_impedance` and its scans, `passive_response`, `train_resistance` and
  `initiation_fractions`. 1.x took it in `model_kw` and returned a wrong number
  without a word for a run it ended early: with `model_kw={"stop_on_spike":
  0.01}`, the impedance of `Two` at −55 mV and 350 Hz came out near 0 MΩ instead
  of 6.734−1.763j (its last digit can differ on another platform: a change of
  `v0` in its last bits gave up to 6.73445, close to printing 6.735; see
  [Somatic spike and resonance](spike-and-resonance.md#resonance)), and with
  `stop_on_spike` 5.0 the initiation sites of
  `Multi()` counted 0 spikes instead of 25. Now `stop_on_spike=` is a
  `TypeError` that says why. Leave it out.
- **`msoaxon.run` and `multi.mso_axon` watch `stop_on_spike` from t = 0**
  (#510). Before, a cell that reached the criterion before its stimulus ran on
  to `t_end`: `msoaxon.run(Multi(v0=-60.0, node=20), "step", 5.0, 15.0, 0.0,
  20.0, stop_on_spike=10.0)` ended at 20 ms and now ends at 0.2596 ms. This
  concerns a `Multi` that is not at rest, and the default `Multi()` with a
  criterion of 0.042 mV or less. No search, threshold or probability changes.

## Results

Functions that returned a tuple or a dict now return a named tuple: `r.width`
in place of `r[0]`, `r.amplitude` in place of `r["amplitude"]`. A named tuple
still unpacks (`width, th0 = coincidence.coincidence_window(...)`), and
`r._asdict()` gives the dict, with the same keys in the same order. Each table
below names the new type.

`initiation.Fractions`, a frozen dataclass before, is a named tuple too. Its
fields, their order and `distal` are as they were. `dataclasses.replace(f, ...)`
is `f._replace(...)` now, `dataclasses.asdict(f)` is `f._asdict()`, and
`dataclasses.fields(f)` is `f._fields`; setting a field is still an
`AttributeError`, no longer a `dataclasses.FrozenInstanceError`. A pickle of a
`Fractions` made by an earlier version does not load (a `TypeError` about 5
missing arguments): compute it again. `initiation.Spike` stays a frozen
dataclass.

A row of `msoaxon.batch(initiation.initiation_fractions, ...)` changes with it.
The result was whole under `row["value"]`, which is a `KeyError` now: the row
has the columns `n_spikes`, `ais`, `node1`, `node2` and `other` in its place, as
for every named tuple, so `row["value"].ais` is `row["ais"]`. `distal` is a
property, not a field, and has no column: `row["value"].distal` is
`row["node1"] + row["node2"]`.

## Constants that a script sets

1.x let a script rebind any module constant (`constants.G_NA = ...`). Most of
them changed the model in part only: the import had copied the value into a
default argument, a preset or a derived array, a worker process read the
defaults again, and a pool of your own ignored the change. In 2.0 a constant is
either followed completely or refused with an `AttributeError` that names what
to use. Setting the very same object is still allowed.

**Still work, and are followed everywhere** (one process, `batch`,
`map_tasks`, a `process_pool()` that you use with `submit` or `map`): the
reversal potentials `multi.V_NA`, `V_K` and `V_H`, and the Q10 factors
`constants._P_TEMP`, `_A_TEMP` and `_U_TEMP`. A membrane built with
`rebalance_rest=True` or `klt_to_leak="chord"` or `"slope"` is refused by
`mso_axon(mem=...)` after a change of `V_NA` or `V_K`, and after a change of
`V_H` if its `ih_reversal` was the default -35 mV. Other membranes can still
run. Rebuild after changing `V_NA` or `V_K` to check that `ih_reversal` remains
between them.

**Refused**, with the replacement. Each line ran in 1.14.0 (the constant set,
then the fresh builder `multi.with_axon()`, since `multi.LUMPED` was built at the
import) and in 2.0 with the replacement (`multi.mso_axon("step", 5, 8, 1500,
3, "active-full", 12, -68, 1, ...)`, the peak of the soma and a digest of the
whole trace). Same bits means the traces are equal to the last bit:

| 1.x script | 2.0 | 1.14.0 and 2.0 |
|---|---|---|
| `constants.G_NA = constants.G_NA * 1.2` (also `G_KLT`, `G_KHT`, `G_H`, `G_LK`; the arrays are read-only, so `G_NA[0] *= 1.2` was an error) | `m = multi.with_axon(); Multi(morph=dataclasses.replace(m, g_na=m.g_na * 1.2))`, with `g_klt`, `g_kht`, `g_h`, `g_lk`. The default `Multi()` did not follow it in 1.x either | same bits for all five (soma peak -61.5815, -62.4730, -61.6968, -61.6658 and -61.7123 mV) |
| `multi.R_AXIAL = 200.0` | `m = multi.with_axon(); Multi(morph=dataclasses.replace(m, g_ax=m.g_ax * 100.0 / 200.0))`. For the dendrites, `multi.with_dendrites(dendrite_ra=...)` | same bits (-61.6892 mV) |
| `multi.RTOL = multi.ATOL = 1e-4` | `Multi(tol=1e-4)` or the call's `tol=`. It sets both tolerances; one alone has no argument | same bits (-61.6893 mV) |
| `constants.E_H = -40.0` | no effect in 1.x either (`multi.V_H` was the live one). `Multi(membrane={"ih_reversal": -40.0})`, or `multi.V_H = -40.0`, which still works | 1.x: no change (-61.6929 mV). 2.0: -61.8257 mV, which 1.14.0 gives for `multi.V_H = -40.0` set before the first run |
| `synaptic.EPSG_TAU = (0.2, 0.6)` | `synaptic.SynParams(t_end=12, epsg_tau=(0.2, 0.6))` or `synaptic.Event(t, tau=(0.2, 0.6))` | **not the same**: 1.x applied it in part (peak -57.83 mV), 2.0 applies it all (-54.71 mV) |
| `synaptic.IPSG_G = 60.0` (and `IPSG_TAU`, `IPSG_E_REV`) | `synaptic.Inhibition(g=60.0, tau=..., e_rev=...)` | 1.x: `Inhibition().g` stayed 40; 2.0: 60 |
| `multi._AXON_DIAM = 1.0`, `_NODE_LEN`, `_INTERNODE_LEN`, `_AIS_LEN`, `_MYELIN_CM` | `multi.with_axon(diameter=1.0, node_length=2.0, internode_length=120.0, ais_length=40.0, myelin_cap=0.02)` | **not the same**: 1.x changed `_AXON_DIAM` in part (-61.6929 mV, the baseline's -61.6929 to 4 digits) and the others not at all; 2.0 applies them (-61.7008 mV for the diameter, -61.6959 mV for `node_length=2.0`) |
| `two.R1_DEFAULT`, `two.NA_VHALF` | `Two(params={"r1": 3.0})`, `Two(params={"soma_na_vhalf": -60.0, "axon_na_vhalf": -60.0})` | not compared with 1.14.0 |

**No replacement argument** (and so none to use; the constants stay as they
are): the soma's area, length and cross-section (`constants.SA`, `L`, `L_CM`,
`SA_CM`, `XA`, `XA_CM`, `R_CYL`) go together into the axial coupling.
`dataclasses.replace(m, sa=...)` changes the membrane area only: for 20% more
soma area it gives -62.697998 mV, and 1.14.0 with `constants.SA` set gives
-62.697996 mV, with a first axial link that is 0.08% different, so it is not the
same model; `constants.V_REST_REF`; `synaptic.T0`, `EPSG_NORM` and
`EPSG_T_FLOOR`; `constants.NA_H_SLOPE` and the fractions and couplings of `Two`
(`KLT_FRAC`, `H_FRAC`, `NA_FRAC`, `KHT_FRAC`, `AREA_RATIO`, `COUPLING1`,
`COUPLING2`; `Two(params={"klt1": ...})` and the other fractions set one
value, but not these arrays); the presets (pass your own dict); `multi.LUMPED` (give `morph=`);
`multi.ACTIVE_GATES` (give `model_type=`); `two.MAX_STEP` on a `Two` cell
(give `max_step=` to the call: `msoaxon.run`, `two.two_cpt` and the analysis
functions that take a cell have it, `resonance.best_frequency` in `kw=`); and
the structure constants (`N_CPT`, `_PARENT`, ...), which are not settings.

For the six that still work, 1.14.0's answer depended on when you set them. With
`multi.V_H = -40.0` set before the first run, the peak of the same step is
-61.83 mV, in 1.14.0 (all three modes) and in 2.0. Set after a run of the same
call, it is -62.47 mV in 1.14.0 (all three modes) and -61.83 mV in 2.0. With
`multi.V_K = -85.0` it is -61.05 mV, but -59.98 mV in 1.14.0 when set after a
run. The reason is that 1.14.0 kept the part of a run before the stimulus, to
use it again for the same settings, and did not count these six among them: the
second run started from a stretch computed with the old value. So a 1.x script
that sets one of them between two runs can give another number in 2.0.

In `msoaxon.batch`, a function of your own may return a named tuple with a field
of one of the row's own names, such as `node`, `seed` or `error`. That field
replaced the cell's `node` or the row's `seed`, or was lost. Now the row holds
the whole tuple as `row["value"]`; rename the field to get a column for each.

## Wrong input that now raises

These calls gave a number without an error in 1.x and in the first 2.0
builds; they now raise a `ValueError` that names the argument. `itd_tuning`
takes `repeats=1` only (it returned the first repeat of several: use
`bilateral_spike_probability` for separate repeats). `klt_to_m` and
`soma_klt_to_m` must be `True` or `False` (a NumPy bool too), not a text, `nan`,
`None` or a number. The spike counters in `spiking` need traces of one length,
finite values and criterion, and the columns of the model, and they subtract in
floating point. `initiation.spike_sites` takes a `lead` of 0 or more. A
threshold curve for `threshold_curve_width` starts at delay 0 and has no
negative threshold; `tuning_summary` takes probabilities in [0, 1].
`measure.soma_voltage` refuses a grid outside the run's times (a run that
stopped on a spike has no later voltage) and leaves `t1` out, as documented.
`synaptic.interp_g` and `plotting.threshold_residual` need arrays of matching
shape and increasing times.
`passive_response` and `soma_impedance` refuse a test current whose response
is below what the solver resolves (1e-9 mV and 1e-6 mV), and say what amp to
use; below 1 pA `soma_impedance` also runs the membrane's drift without the
sine and wants a response ten times it. A `delay_tol` above a `span` that is not 0 in `lowest_threshold`, a negative seed and a
negative `syn.t_end` also raise, naming the argument.

**Only plain numbers are taken.** 1.x did not look at what kind of thing a
number was, so `delays=range(5)`, a generator, a `Fraction`, a masked array,
`"0.2"` or `True` for a number ran where Python and NumPy could read it, each
as they happened to. 2.0 takes, where a
number or numbers are expected, an `int` or a `float` (NumPy's too), a NumPy
array of whole or real numbers, and a list or a tuple of these. Everything else
is a `TypeError` that names the argument and the function and says what to
pass instead:

| 1.x | 2.0 |
|---|---|
| `delays=range(5)`, a generator, an iterator, a `deque`, `d.values()` | `list(...)` of it |
| a pandas Series | `series.to_numpy()` |
| a masked array | `.filled(...)` or `.compressed()` of it |
| a `Fraction`, a `Decimal`, `"0.2"`, an object with `__float__` | `float(...)` of it |
| an `IntEnum`, a subclass of `int` or `float` of your own | `int(...)` or `float(...)` of it |
| `True` or `False` for a number (they were 1 and 0) | the number |
| `None` inside a list of numbers. `None` inside a list could become `nan` on conversion to float. In 1.14.0, `delays` in `coincident_threshold_curve` and `itds` in `itd_tuning` raised `TypeError` instead. | `float("nan")` where a `nan` is a documented marker |
| `stop_on_spike=0` | a criterion above 0 |

A NumPy `Generator`, `SeedSequence`, `BitGenerator` or `RandomState` is still
taken as a seed, a whole float too (`1396.0` is `1396`), and event sources, `Relative`, `Inhibition` and `SynParams`
objects, option names, flags and `None` as a default are as they were. The
numbers in an `Event`, `Inhibition`, `PairSource`, `Fixed`, `SynParams`,
`Relative`, `Spike`, `Multi`, `Two`, `Membrane` or `Morphology` follow the same
rule. That is for objects of these classes themselves. Fields of a class of your
own are read as in 1.x, without a check for plain numbers at entry. A value can
still be refused when passed on to a function or used to make an object of
msoaxon's own. `Event.of(obj)` makes a checked `Event` from an object of yours,
and the other classes named here have `of` too, but for `Membrane` and
`Morphology` (#493). The whole rule, with what is refused and what stays as it
is, is in [the notes on the port](port.md).

**Calls that ran in 1.x and are refused now**, besides the numbers above:

| 1.x | 2.0 |
|---|---|
| `syn=0`, `""`, `False`, `[]` or `{}`: `msoaxon.run(..., syn=0)` ran as with no `syn` | a `TypeError`, "syn must be a SynParams, got 0. Pass synaptic.SynParams(...)". Leave `syn` out, or pass `None` |
| the same values as `inh`: `coincidence_window(Two(), 0.03, inh=0)` ran the default `synaptic.Inhibition()`, not the pair without inhibition | a `TypeError`, "inh must be an Inhibition, got 0. Pass synaptic.Inhibition(...)". Pass `synaptic.Inhibition()` for the result 1.x gave, or leave `inh` out for no inhibition |
| `criterion=True` (it was 1 mV) | `criterion=1`; `True` is a `TypeError` |
| `criterion=Fraction(10)` (it was 10 mV) | `criterion=10`, or `float(...)` of it |
| `Multi(morph=0)`, which ran the default morphology | `Multi()`; `morph=0` is a `TypeError` when the cell is made |
| `multi.membrane(-68.0, morph="")`, and `""`, `0`, `False` or an empty list, tuple or dict as `morph=` of `multi.membrane`, `multi.mso_axon`, `initiation.spike_sites` or `initiation.site_fractions`, which ran the default morphology | a `TypeError`, "morph must be a Morphology, got ''. Pass multi.LUMPED, or None for the default". Leave the argument out, or pass `None`. An array there, and any of these as `mem=` of `multi.mso_axon` or `msoaxon.run`, failed in 1.14 too, without the argument's name; now the error names it (#487) |
| `dataclasses.replace(mem, rate="2")`, and text, a `Fraction`, `True` or a masked value in another number field of a `Membrane` or a `Morphology` | a `TypeError` that names the field, "rate must be a number, got '2'". Write the number (#487) |
| `dataclasses.replace(morph, g_klt=masked)`: a masked array lost its mask, and the values under it were used | a `TypeError` that names the field. Pass `masked.filled(...)`. An array of another class derived from `numpy.ndarray` is refused too: pass `np.array(x)` (#487) |
| `Multi(v0=60.0)`, `Two(v0=60.0)`: a `v0` outside -150 to 50 mV | a `ValueError` when the cell is made |
| `prepulse_coincident_thresholds(..., g_pre=-1.0)` | a `ValueError`, "g_pre must be >= 0" |
| `coincidence_window(Two(), 1e-5)`: a `margin` below `rel_tol` with no `threshold=` | a `ValueError` that names both numbers: lower `rel_tol` or raise the margin |
| `measure.passive_response(Two(), n_grid=2)` | `n_grid` of at least 400 (`measure.MIN_GRID`) |
| `synaptic.current_event(nan, 1.0)`, `synaptic.epsg_unitary(nan)`, `PairSource()(nan, 1.0)`: a result with the `nan` in it | a `ValueError` that names the argument |
| `threshold.sweep_setting("EPSGpair", 2, nan)[0]`, `threshold.sweep_x("EPSGpair", 2, nan)`, `multi.initial_state(multi.LUMPED, multi.membrane(-68.0), nan)[0]`, `spiking.matlab_round(1.1, -inf)`: `nan`; `measure.soma_voltage` with `nan` soma samples: a grid with `nan` | a `ValueError` that names the argument |

For the built-in kinds listed in the port notes, only `None` selects the
default. An object of your own class that says it is false can still select
the default, as in 1.x. A `SynParams` given as
`inh` did not run in 1.x either (`AttributeError: 'SynParams' object has no
attribute 'dt'`); 2.0 refuses it by name, "inh must be an Inhibition", as it
does each of msoaxon's six input classes in the wrong role. A `Decimal` as
`criterion` did not run in 1.14.0 either, in `coincident_threshold` and in
`somatic.rheobase_current` (Python's `TypeError`); 2.0 refuses it by name and
says to pass `float(...)` of it.

These too, in the coincidence searches, the cells and the pools:

| 1.x | 2.0 |
|---|---|
| a search or a spike test on a 45-compartment cell with `node=1`, as `coincidence.threshold("multi", 0.0, node=1)`: the ordinary pair threshold and the rheobase were `inf`, since the spike test compared the soma with itself | `coincidence.coincident_threshold(Multi(node=1), 0.0)` is a `ValueError` that says so. Give a `node` from 2 up. `msoaxon.run` and the measures that test no spike still take `Multi(node=1)` |
| `multi.membrane(-60.0, rebalance_rest="False")`: any value that Python takes as true rebalanced the cell, this text too | a `ValueError`: `rebalance_rest` must be `True` or `False`. It is raised when the membrane is built: by `multi.membrane`, or by the first run or search of `Multi(membrane={"rebalance_rest": "False"})` |
| `coincidence.threshold("two", -6.0)`, a plain pair with a delay below −5 ms: 95.5 nS, with the second EPSG starting before the run | `coincidence.coincident_threshold(Two(), -6.0)` is a `ValueError`; a delay of exactly −5 ms is taken. The same in `coincident_threshold_curve`, `spike_probability` and `calibrated_gna2`. The threshold searches with `events=synaptic.PairSource()` refused such an onset already, but only when a run reached it |
| a pair delay that puts an EPSG outside the run in another way, taken in silence: `coincident_threshold(Two(), 16.0)` gave 95.5 nS, one EPSG's threshold; `spike_probability(Two(), [-6], 96, events=synaptic.PairSource())`, and the same with `dt_inh=` or `inh=`, ran the second EPSG at 0 ms; `threshold.halving_threshold("EPSGpair", 2, ..., epsg_pair_dt=-6)` | a `ValueError` before any run (#459). A plain pair's delay is from −5 to below 15 ms (the first EPSG starts at 5 ms and the run ends at 20 ms) in `coincident_threshold`, `coincident_threshold_curve`, `spike_probability` and `calibrated_gna2`, and the `max_delay` of `coincidence_window` is below 15 ms for a plain pair (#551). The events of a `synaptic.PairSource` are checked at every delay before the first run, also in `lowest_threshold` and `prepulse_coincident_thresholds`. A sweep of `halving_threshold` needs the second EPSG of every point within the run. `spike_probability` still moves an onset before 0 ms to 0 ms, without an error, in two cases: where its jitter put it there, and where the events come from a function of your own, a class derived from `PairSource`, a tuple of events or, for the IPSG alone, an `Inhibition` of a class of your own |
| `coincidence.threshold("multi", 0.0, v0=-60.0)`, a search on a 45-compartment cell whose start fires a spike in the far axon before the input: 46.748 nS, for the cell as that spike left it | `coincidence.coincident_threshold(Multi(v0=-60.0), 0.0)` raises `msoaxon.FiresWithoutInputError`, a `ValueError`, which names the compartment that spiked. The searches read every compartment before the input starts. `Multi(v0=-63.0)`, which only drifts, is searched as before. Add `rebalance_rest=True` to the membrane for a cell at rest at that voltage |
| `workers=0` or a negative whole number of workers, in `map_tasks` or any function with `workers`. Without an executor, 0 selected the default number of workers and a negative integer ran in the calling process; with an executor, `workers` was ignored | a `ValueError` that says what to write: `None` and `1` respectively. `workers` is a whole number of at least 1, or None, and is checked with an executor too (#434) |
| `resonance.impedance_times(350.0, settle=0)`: the times from the onset on | a `ValueError`, "settle must be > 0", as `soma_impedance` always had it (#550) |
| `coincidence.best_delay("two", span=5.5)`, which searches such delays | `coincidence.lowest_threshold(Two(), span=5.5)` is a `ValueError`: without `events` the `span` is 5 ms at most |
| `coincidence.threshold("multi", 0.0, input_node=4)`, an input in the axon beyond the compartment that the spike test reads (`node`, 3 by default): `inf`, although the axon fired from compartment 4 on | `coincidence.coincident_threshold(Multi(), 0.0, input_node=4)` is a `ValueError` that names the compartments that met the criterion (#506). Give the cell a `node` beyond the input: `Multi(node=10)` gives 0.9897 nS. An input at the soma can raise it too, where only compartments beyond the `node` answer. `inf` stays for a cell with no sodium current, and in `coincident_threshold_curve`, `lowest_threshold` and every other search |

## Names that are gone

Each old function name is gone in 2.0. Using one raises an error that names
the new function and this page:

```text
AttributeError: somatic.spike_amplitude was renamed in msoaxon 2.0; use somatic.ap_amplitude (see the migration guide, docs/migration-2.0.md)
```

`from msoaxon.somatic import spike_amplitude` raises an `ImportError` with the
same text. The tables below give each of these with its new call.

That is for the functions of 1.x's public API. Some lower-level helpers went
too, and the error for them says so:

- `multi.axial_current`, `multi.external_current`, `multi.bilateral_current`,
  `multi.events_current` and `two.event_currents`: nothing replaces them. The
  compiled package `msoaxon-core` computes these currents inside a run;
- `multi.Applied` and `multi.warn_if_unknown`, and the fields `key` and
  `morph_key` of a membrane and `applied` of a morphology: see "Membranes";
- `synaptic.event_currents` and `constants.h_open`: nothing replaces them.
  No run called either: `msoaxon-core` computes an event's current and the
  open fraction of the two-gate h current inside a run. An event's current
  at time `t` is `scale * g * (e_rev - v) * synaptic.epsg_unitary(t - onset,
  tau)`, and the open fraction is `b + fast_share * (a - b)`;
- `initiation.LAG`, `initiation.PEAK_FRAC`, `initiation.PAD`,
  `initiation.STAND_OUT` and `initiation.SPACING`: nothing replaces them.
  They were copies of the detector's numbers (0.1 ms, 0.5, 8 samples, 1e-7
  and 1e-5 ms), and setting one changed nothing: the detector in
  `msoaxon-core` has its own. `initiation.REACH` and `initiation.LEAD` stay;
- the field `t_end_local` of the stimulus settings (`Stimulus.t_end_local`):
  nothing replaces it; it was the ramp's `stop` plus 5 ms. The class, an
  object pickled by an older version and the constructor say so too. It
  was the 14th field: `two_pi_f` and `events`, which came after it, are
  given by name now, and a call with more than 13 arguments by position
  is refused, so that no old call gives one field's value to another.

Four fields of the results that 1.13 and 1.14 had under the new function
names, and one keyword, have a new name in 2.0. An old one raises an error
that names the new one and this page:

| Old | New |
|---|---|
| `Window.th0` | `Window.threshold` |
| `WindowEdges.th0` | `WindowEdges.threshold` |
| `WindowEdges.best` | `WindowEdges.delay` |
| `PrepulseThresholds.th0` | `PrepulseThresholds.baseline` |
| `coincidence_window(threshold0=...)`, as 1.x's `coincidence.window` | `coincidence_window(threshold=...)` |

```text
AttributeError: Window.th0 was renamed in msoaxon 2.0; use Window.threshold (see the migration guide, docs/migration-2.0.md)
```

The values and their order are as they were, so a result still unpacks and
indexes as before; `_asdict()` and `_replace()` use the new names. So do the
rows of `msoaxon.batch`, whose columns are the result's fields: a row of
`coincidence_window` has `threshold` where it had `th0`.

An old name as a keyword is a `TypeError` that names the new one too: in
`Window(width=..., th0=...)`, in `win._replace(th0=...)` and `copy.replace(win,
th0=...)`, and in `msoaxon.batch(coincidence_window, cells, threshold0=...)`.

One use fails without an error. A `match` statement with a keyword pattern,
`case Window(width=w, th0=t)`, does not match any more, and Python goes on to
the next `case`: it treats a missing attribute as no match. Write
`case Window(width=w, threshold=t)`, or the pattern by position, `case Window(w,
t)`, which is unchanged. `Window.th0` on the class itself, not on a result, gives
Python's own `AttributeError`.

Some arguments have a new name as well (#438, #550): a frequency is `freq` and
the size of an input is `amp` in every function now. The old keyword raises a
`TypeError` that gives the new one:

```text
TypeError: soma_impedance() got an unexpected keyword argument 'f'. f= was renamed in msoaxon 2.0; use freq= (see the migration guide, docs/migration-2.0.md). The keywords are: ...
```

A call that gives the argument by position, such as
`soma_impedance(Two(), 350.0)`, needs no change. The new names move no number
(the impedance moved for another reason, see "Numbers that change"). They
are in the tables below: `f` of `resonance.impedance_times`, `soma_impedance`
and `sine_threshold_current`; `rate` of `resonance.epsg_train_events`,
`resonance.epsg_train_threshold_conductance`, `measure.train_resistance` and
`synaptic.epsc_train`; and `amplitude` of `coincidence.spike_probability`.

The two frequencies of a `SynParams` say which one they are (#550): `freq`, of
the synaptic noise, is `syn_freq`, and `f`, of the sine, is `sine_freq`. Their
places and their defaults are the same. The old name is an error that gives the
new one in the constructor and in `dataclasses.replace` (a `TypeError`), and
where it is read or set, as in `syn.f = 500` (an `AttributeError`). An object of
a class of your own that has the field under its old name only is refused with a
`TypeError` by a run that reads the field, and by `SynParams.of`. A `SynParams`
that 1.x pickled loads with its values under the new names.

Two names stay, since neither is the frequency of a regular train: `rate` of
`synaptic.fibre_events` is the mean rate of a Poisson process, and `rate` of a
`Membrane` is the temperature factor of its time constants.

The same error comes where another function hands the keyword on:
`msoaxon.batch(resonance.soma_impedance, cells, f=350.0)`, and
`resonance.best_frequency(..., kw={"f": ...})`, each before any run. The
scans set the frequency themselves and take none of `f`, `rate` and `freq`. No column
of a `batch` row changes: its columns are the cell's fields and the result's
fields, and none is named after an argument.

`plotting.meta()`, and so the `meta` part of a figure's JSON file, has no
`mode` now, only `script`, `args` and `version`. A script that reads old and
new files can use `meta.get("mode")`.

## Running a model

| 1.x | 2.0 |
|---|---|
| `_dispatch.run_model("two", stim, start, stop, I, node, t_end, v0, input_node, syn, **kw)` | `msoaxon.run(Two(v0, node), stim, start, stop, amp, t_end, input_node=input_node, syn=syn, **kw)` |
| `multi.mso_axon(stim_type=..., I=...)` and `two.two_cpt(stim_type=..., I=...)`, the two given by name | `stim=` and `amp=`, the names `msoaxon.run` has. By position nothing changes: `multi.mso_axon("step", 5, 8, 1500, ...)` is the same call. An old name is a `TypeError` that gives the new one |
| `threshold.sweep_setting(stim_type=...)`, `threshold.sweep_x(stim_type=...)` and `two.applied_current(..., stim_type=...)`, the stimulus given by name | `stim=`, as everywhere else. By position nothing changes: `threshold.sweep_x("ramp", 2)` is the same call. The old name is a `TypeError` that gives the new one. The refusals that said `stimType` say `stim`: `unknown stim 'x'`, `stim 'x' is not supported by the threshold search`, `no x-axis for stim 'x'` |
| `msoaxon.find_spikes`, `msoaxon.group_fractions`, `msoaxon.sustained_input` | from `msoaxon.initiation`, under their new names below |
| `multi.mso_axon(..., mem=m)` with a membrane built by `multi.membrane` | the same, and `msoaxon.run(Multi(v0), ..., mem=m)`: of the functions that take a cell, `msoaxon.run` alone still takes `mem=`, for a `Multi`. `NotAtRestWarning` goes by that membrane |
| a `"sine"`, `"ramp"` or `"ramp2"` in the 45-compartment model at an `input_node` other than 1, as `_dispatch.run_model("multi", "sine", ..., input_node=3)` | the same result, and, when that compartment's area differs from the soma's, a `msoaxon.StimulusWarning` that says what enters: the amplitude times that compartment's area over the soma's (1/422 at compartment 3 of the default morphology, 1/4220 at a node of Ranvier), with the number to multiply by. For `"Synaptic"` and `"SynapticPair"`, `amp` is required but ignored, and the same factor applies to the conductance set by `SynParams.gE`. A `"step"` enters the soma whatever `input_node` is, and warns whenever `input_node` is other than 1. `msoaxon.run(..., input_scaling="none")` gives the whole input at `input_node`, without this warning. EPSGs, `Events` and the two-compartment model do not warn about the site |
| `two.get_params(v0, 1, ...)`, node 0 or −1: the coupling of node 45, 44 or 43, with the soma's area for node 1; `two.get_params(v0, 3, 1, "active-ful")`: no channels at all | a `ValueError`, as `two_cpt` gives: `node` must be 2..45, `input_node` 1..45 and `model_type` one of the model types. Valid calls give the same parameters, to the bit |

## Events and input sites

The coincidence functions that took `stim=` (`coincident_threshold`,
`coincident_threshold_curve`, `coincidence_window`, `axon_spike_height`,
`spike_criterion` and `spike_probability`) take none now: the input sites say
which pair runs. `input_node=` and `input_node2=` stay, for calls without
`events=`. With `events=`, only the threshold and its curve take explicit
sites, and only for a `Relative` criterion (the table's last row). No
function took `source=`. This change of keywords alone gives the same
results, to the last digit. `spike_probability` with two different sites has
changed for another reason (see "Numbers that change").

| 1.x | 2.0 |
|---|---|
| `coincidence.threshold("multi", d, stim="EPSGbilateral", input_node=a, input_node2=b)` | `coincidence.coincident_threshold(Multi(), d, input_node=a, input_node2=b)`: a second site makes the pair bilateral |
| `stim="EPSGpair"`, with or without `input_node=a` | leave `stim` out: without `input_node2` both EPSGs enter at `input_node` |
| `dt_inh=` or `inh=` with `input_node=a, input_node2=b` | the same call: the inhibition's pair is split over the two sites, as before |
| any other `stim=` | none: `stim=` is a `TypeError` that names this page and the keywords the function takes |
| `events=e, input_node=a`, `a` other than 1: `input_node` was ignored | `events=e`: the events bring their own compartments, and an `input_node` other than 1 is a `ValueError` now, except in the last row's calls. `input_node=1`, the default, is still taken |
| `events=e, input_node2=b` | the same `ValueError` as in 1.x, except in the last row's calls |
| `coincidence.threshold(..., events=e, criterion=Relative(f), stim="EPSGbilateral", input_node=a, input_node2=b)`, or `threshold_curve` | the same call under the new name, without `stim=`: with a `Relative` criterion the threshold and its curve measure the reference spike with the pair at the sites. `coincidence_window` and `spike_probability` refuse the sites with `events=`, as 1.x refused `input_node2` there, and with a criterion in mV all four refuse them |

`coincidence_window` measures its window about one of two delays, as in 1.x:

- with a plain pair, with or without a second site, about delay 0. It takes a
  `threshold` (1.x: `threshold0`);
- with `events=`, `dt_inh=` or `inh=`, about the delay with the lowest threshold
  (as `coincidence_window_edges` does). It refuses `threshold`.

So a pair given as `events=synaptic.PairSource(node=a, node2=b)` can give a
slightly different window from the same pair given as `input_node=a,
input_node2=b`.

## Coincidence

All arguments after the cell, and after `delay`, `delays`, `margin` or
`amp` (1.x's `amplitude`), are keywords now.

| 1.x | 2.0 |
|---|---|
| `coincidence.threshold("two", 0.1, rel_tol=1e-3)` | `coincidence.coincident_threshold(Two(), 0.1, rel_tol=1e-3)` |
| `coincidence.threshold("two", 0.1, model_kw={"max_step": 0.01})` | `coincidence.coincident_threshold(Two(), 0.1, max_step=0.01)` |
| a threshold search with `ceiling=math.inf` on a cell that cannot fire: the solver's `RuntimeError` | `coincidence.coincident_threshold(Two(model_type="active-H", node=9), 0.0, ceiling=math.inf)` returns `inf` with a `msoaxon.SearchLimitWarning`, which gives the largest amplitude that ran. `inf` there means "no spike at the amplitudes that ran". The sine and train thresholds do the same; for them `inf` means that no range of amplitudes at least 0.1% wide fired among those that ran, and single amplitudes may have fired. With `ceiling=math.inf`, if the guess ran and the solver failed on the way up before a spike, the search also tries below the guess, and a `Relative` search can try above it again. A threshold found is returned unless another run failed during these further tries. Otherwise, if the search can report that it found no threshold, it returns `inf` with the warning. A finite ceiling gives no warning: a solver failure at an amplitude the search tries raises a `RuntimeError` that names the amplitude and advises a lower ceiling |
| `coincidence.threshold_curve("two", delays)` | `coincidence.coincident_threshold_curve(Two(), delays)` |
| `coincidence.half_width(delays, thresholds, margin)` | `coincidence.threshold_curve_width(delays, thresholds, margin)` |
| `coincidence.window("two", margin)`, a tuple | `coincidence.coincidence_window(Two(), margin)`, a `Window(width, threshold)` |
| `coincidence.window("two", margin, threshold0=th)` | `coincidence.coincidence_window(Two(), margin, threshold=th)`: `threshold0=` is a `TypeError` that names `threshold=` |
| `coincidence.best_delay("two")` | `coincidence.lowest_threshold(Two())`, a `LowestThreshold(delay, threshold)` |
| `coincidence.window_edges("two", margin, events=f)` | `coincidence.coincidence_window_edges(Two(), margin, events=f)` |
| `coincidence.spike_height("two")` | `coincidence.axon_spike_height(Two())` |
| `coincidence.resolve_criterion(c, "two")` | `coincidence.spike_criterion(Two(), c)`: the cell comes first |
| `coincidence.spike_criterion(c, cell)`, the order of 1.13 and 1.14 | `coincidence.spike_criterion(cell, c)`: the first two arguments changed places. The old order is a `TypeError` that gives the new call |
| `coincidence.calibrated_gna2(target, cell)`, the order of 1.13 and 1.14 | `coincidence.calibrated_gna2(cell, target)`: the same |
| `coincidence.calibrate_gna2(target, node, v0, model_kw=kw, ...)` | `coincidence.calibrated_gna2(Two(v0, node, ...), target, ...)`: the cell comes first; a `Two` only, whose `params` may not set `gNa2` |
| `coincidence.probability_trials("two", delays, amplitude, ...)` | `coincidence.spike_probability(Two(), delays, amp, ...)` |
| `coincidence.spike_probability(cell, delays, amplitude=x)` | `coincidence.spike_probability(cell, delays, amp=x)`; by position, as in the row above, nothing changes |
| `coincidence.trial_spikes("two", event_lists)` | `coincidence.spiking_trials(Two(), event_lists)` |
| `coincidence.bilateral_probability("two", delays, ...)` | `coincidence.bilateral_spike_probability(Two(), delays, ...)` |
| `coincidence.fibre_window_trials("two", delays, ...)` | `coincidence.fibre_window(Two(), delays, ...)`, a `FibreWindow(probability, summaries)` |
| `coincidence.itd_sweep("two", itds, ...)` | `coincidence.itd_tuning(Two(), itds, ...)`, an `ItdTuning(probability, summary)` |
| `coincidence.prepulse_thresholds("two", pre_dts, ...)` | `coincidence.prepulse_coincident_thresholds(Two(), pre_dts, ...)`, a `PrepulseThresholds(baseline, thresholds)` |

## Somatic, measure and initiation

| 1.x | 2.0 |
|---|---|
| `somatic.fires("two", I)` | `somatic.step_fires(Two(), I)` |
| `somatic.response("multi", I)`, a tuple | `somatic.step_response(Multi(), I)`, a `Response(spiked, peak)` |
| `somatic.rheobase("two", rel_tol=1e-3)` | `somatic.rheobase_current(Two(), rel_tol=1e-3)` |
| `somatic.rheobase("multi", mem=multi.membrane(-68.0, ih_density_scale=1.5))` | `somatic.rheobase_current(Multi(membrane={"ih_density_scale": 1.5}))` |
| `somatic.rheobase("two", model_kw={"max_step": 0.01})` | `somatic.rheobase_current(Two(), max_step=0.01)` |
| `somatic.spike_amplitude("two", I)`, a dict with `trace` | `somatic.ap_amplitude(Two(), I, with_trace=True)`: `r["amplitude"]` is `r.amplitude`; `trace` is None without `with_trace=True`. Never None itself: `if r is None:` becomes `if not r.fired:` (below) |
| `measure.passive_step("two")`, a dict | `measure.passive_response(Two())`, a `Passive(rin_steady, rin_peak, tau)` |
| `measure.passive_step("multi", -60.0, I=-5.0)` | `measure.passive_response(Multi(v0=-60.0), amp=-5.0)`, the same numbers (rin_steady 2.438 MΩ); it now warns (`msoaxon.NotAtRestWarning`), as this cell only starts at −60 mV and rests near −68 mV. A cell at rest at −60 mV is `Multi(v0=-60.0, membrane={"rebalance_rest": True})`: 0.731 MΩ |
| `measure.passive_step("multi", max_step=0.01)` | `measure.passive_response(Multi(), max_step=0.01)` |
| `measure.soma_on_grid(t, x, v0, t0, t1)` | `measure.soma_voltage(t, x, v0, t0, t1)`, a `SomaGrid(t, v)` |
| `measure.curve_summary(x, p)`, a dict | `measure.tuning_summary(x, p)`, a `Tuning` |
| `measure.train_rin("two")`, a dict | `measure.train_resistance(Two())`, a `TrainResistance` |
| `measure.train_rin("multi", max_step=0.005)` | `measure.train_resistance(Multi(), max_step=0.005)` |
| `initiation.find_spikes(t, x, morph)` | `initiation.spike_sites(t, x, morph)`; `morph` None is `multi.LUMPED` |
| `initiation.group_fractions(spikes, morph)` | `initiation.site_fractions(spikes, morph)` |
| `initiation.sustained_input(t_end=40, g_e=5e6, tol=1e-4)` | `initiation.initiation_fractions(Multi(tol=1e-4), g_e=5e6, t_end=40)`: a `Multi` only |
| `initiation.sustained_input(freq=600, g_e=3e7)` gave 1 of 4 starts to the AIS, with a `DeprecationWarning` for the old name and no warning about the look-back | `initiation.initiation_fractions(Multi(), freq=600, g_e=3e7)`: the same fractions, and a `msoaxon.ShortLeadWarning`. The function issues it when it finds a look-back that is too short or cut off; `lead=1.0` gives 3 of 4, without it. A read without the warning is not proof that the sites are right ([geometry](geometry.md)). The default call, `initiation_fractions(Multi())`, gives 24 of 25 starts to the AIS and one to node 1, without a warning |

`spike_amplitude` returned `None` for a step that does not fire, and `None` for
the amplitude and the inflection of a spike without a distinct one.
`ap_amplitude` always returns a `SpikeAmplitude`, with `nan` in those places and
a last field, `fired`:

| The step | `fired` | `distinct` | `peak_above_rest`, `t_spike` | `amplitude`, `t_inflection`, `v_inflection` |
|---|---|---|---|---|
| does not fire | False | False | `nan` | `nan` |
| fires, inflection not distinct | True | False | numbers | `nan` |
| fires, inflection distinct | True | True | numbers | numbers |

Look for old checks by hand, since they raise nothing. `r is None` and
`r.amplitude is None` are False for every step now, and `if r:` is true for
every step, as for any tuple with fields. Write `not r.fired` and
`not r.distinct`. Arithmetic with a missing amplitude gives `nan`, where `None`
raised a `TypeError`. Unpacking into seven names raises a `ValueError`: there are
eight fields. In a row of `msoaxon.batch`, `row["value"]` for a step that does not
fire is a `KeyError`; the row has the same columns as any other.
[When there is no result](port.md#when-there-is-no-result) has the rule
for every function.

## Resonance and threshold

| 1.x | 2.0 |
|---|---|
| `resonance.sample_times(f)` | `resonance.impedance_times(f)` |
| `resonance.impedance_times(f=x)` | `resonance.impedance_times(freq=x)`; by position nothing changes |
| `resonance.soma_impedance(cell, f=x)` | `resonance.soma_impedance(cell, freq=x)`; by position nothing changes |
| `resonance.sine_threshold_current(cell, f=x)` | `resonance.sine_threshold_current(cell, freq=x)`; by position nothing changes |
| `resonance.impedance("multi", f, node=5)` | `resonance.soma_impedance(Multi(node=5), f)` |
| `resonance.impedance("multi", f, model_kw={"max_step": 0.01})` | `resonance.soma_impedance(Multi(), f, max_step=0.01)` |
| `resonance.impedance("multi", 350.0, v0=-65.0, model_kw={"mem": multi.membrane(-68.0, rebalance_rest=True)})`: a membrane built at −68 mV, run from −65 mV | **no 2.0 call.** `Multi(v0=-65.0, membrane={"rebalance_rest": True})` builds the membrane at −65 mV, which gives another number: 4.3581+1.2310j MΩ against 6.4263−1.6099j. From −68 mV both build the same membrane; 1.14.0 gives 6.4272−1.6095j and 2.0 gives 6.4319−1.6108j, by its new read of the voltage (see "Numbers that change"). The last digits can differ on another platform: a change of `v0` in its last bits moved 2.0's by up to 0.0001 (real part) and 0.0004 (imaginary part), and 1.14.0's by up to 0.003; see [Somatic spike and resonance](spike-and-resonance.md#resonance) |
| `resonance.impedance(..., cycles=1)`, or `subthreshold(..., cycles=1)`: over one cycle the fit that removes the drift took up part of the response, and `abs(Z)` of `Two()` at 300 Hz was 4.80 MΩ against 6.57 with 10 cycles | `cycles=2` or more: 1 is a `ValueError` now. From 2 cycles on, `abs(Z)` of `Two()` is within 4% of the 10-cycle value from 50 to 1000 Hz (3.4% at 285 Hz) |
| `resonance.sine_threshold("two", f, dur=50.0)` | `resonance.sine_threshold_current(Two(), f, dur=50.0)` |
| `resonance.epsg_train(rate, dur, node)` | `resonance.epsg_train_events(freq, dur=dur, input_node=node)` |
| `resonance.epsg_train(rate=x)` | `resonance.epsg_train_events(freq=x)`; only the frequency keeps its place. Pass `dur` and `input_node` by name |
| `resonance.epsg_train_threshold("two", rate)` | `resonance.epsg_train_threshold_conductance(Two(), freq)` |
| `resonance.epsg_train_threshold("two", rate=x)` | `resonance.epsg_train_threshold_conductance(Two(), freq=x)` |
| `measure.train_rin("two", rate=x)` | `measure.train_resistance(Two(), freq=x)` |
| `synaptic.epsc_train(n, rate=x, amp=a)` | `synaptic.epsc_train(n, freq=x, amp=a)`; by position nothing changes |
| `synaptic.SynParams(freq=x)`, `syn.freq` | `synaptic.SynParams(syn_freq=x)`, `syn.syn_freq`; by position nothing changes |
| `synaptic.SynParams(f=x)`, `syn.f` | `synaptic.SynParams(sine_freq=x)`, `syn.sine_freq`; by position nothing changes |
| `resonance.scan(fn, "two", freqs, True, key=abs)`, a dict | `resonance.best_frequency(fn, Two(), freqs, maximum=True, key=abs)`, a `Scan`; `fn` is one of the new functions, or your own `fn(cell, freq, **kw)`, called with the frequency by position |
| `resonance.subthreshold("two", freqs=...)`, a dict | `resonance.subthreshold_resonance_scan(Two(), freqs=...)`, a `SubthresholdResonance` |
| `resonance.spike_resonance("two", freqs=...)`, a dict | `resonance.spike_resonance_scan(Two(), freqs=...)`, a `ThresholdResonance` |
| `resonance.epsg_resonance("two", rates=...)`, a dict | `resonance.epsg_resonance_scan(Two(), freqs=...)`, a `ThresholdResonance` (`rates=` is still taken) |
| `threshold.binary_search(stim_type, n_points, node, factor, max_I, ...)` | `threshold.halving_threshold(...)` with the same arguments by position, `model_kw` included: it runs both models, so it takes no cell. By name, `stim_type` is `stim` and `max_I` is `max_amp`; an old name is a `TypeError` that gives the new one |
| `factor=` in `threshold.binary_search`, `spiking.spiking`, `spiking.spike_indices` and `spiking.count_spikes` | `criterion=` in `threshold.halving_threshold` and the three `spiking` functions, in the same place: a call that gives it by position is unchanged, and `factor=` is a `TypeError` that names `criterion=`. It is a number, axon - soma in mV: these four do not take a `Relative`, which the `criterion` of `coincidence` and `somatic` does |

## The MATLAB files

| 1.x (up to 1.14.0) | 2.0 |
|---|---|
| `msoAxon.m`, `TwoCpt.m`, `TwoCptODE.m`, `BinarySearch.m`, `Combine_all.m`, `Constants.m`, `Graphing.m`, `Making_Threshold_graphs.m`, `Spiking.m`, `Synaptic.m`, `fitExp.m` and the three `EPSGpair_Thresholds*.jpg` at the top of the repository | at tag v1.14.0 only: `git checkout v1.14.0 -- '*.m'`, or `https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m` (the same address for the others) |
| `Area.mat`, `Coupling.mat`, `Fractions.mat` at the top | `tests/data/matlab/` |

## A worked example

A 1.14.0 script that finds the coincidence threshold and the rheobase of the
45-compartment cell with more h current, and runs it once in exact mode:

```python
# 1.14.0
import warnings
import msoaxon
from msoaxon import coincidence, multi, somatic

warnings.filterwarnings("ignore", category=msoaxon.DriftWarning)
mem = multi.membrane(-68.0, ih_density_scale=1.5)
g = coincidence.threshold("multi", 0.0, rel_tol=1e-3, model_kw={"mem": mem})
r = somatic.rheobase("multi", mem=mem, rel_tol=1e-3)
run = ("EPSG", 5, 10, 60, 3, "active-full", 12, -68.0, 1)
t, x = multi.mso_axon(*run, morph=mem.morph, mode="exact")
```

In 2.0:

```python
# 2.0
from msoaxon import Multi, coincidence, multi, somatic

cell = Multi(membrane={"ih_density_scale": 1.5})  # mem= and model_kw= go
g = coincidence.coincident_threshold(cell, 0.0, rel_tol=1e-3)
r = somatic.rheobase_current(cell, rel_tol=1e-3)
mem = multi.membrane(-68.0, ih_density_scale=1.5)
run = ("EPSG", 5, 10, 60, 3, "active-full", 12, -68.0, 1)
t, x = multi.mso_axon(*run, mem=mem)  # not morph=mem.morph; no mode
```

The `DriftWarning` line goes, since the name is gone. `mem=` and
`model_kw={"mem": ...}` become the cell's `membrane={...}`. `morph=mem.morph`
becomes `mem=mem`: the old line would still run, but without the extra h
current. `mode="exact"` goes. `g` and `r` are 1.14.0's numbers. The run is
1.14.0's `"native"` run, not its exact one, which differs a little (below).

## Numbers that change

Every old call on this page was run with msoaxon 1.14.0 and its new call with
2.0, on the same computer. These are the ones that do not give the same
number:

| Call | 1.14.0 | 2.0 |
|---|---|---|
| `multi.mso_axon("EPSG", 5, 10, 60, 3, ...)`, `mode="exact"` or `"fast"` | soma peak −57.831051 mV, 379 steps | −57.831153 mV, 436 steps |
| `two.two_cpt(...)`, `mode="exact"` | soma peak −57.689079 mV | −57.689516 mV |
| rheobase of `Two()`, `rel_tol=1e-3`, with `MSOAXON_MODE=exact` | 3851.486 pA | 3851.501 pA |
| coincident threshold of `Multi()`, delay 0, `rel_tol=1e-3`, `MSOAXON_MODE=exact` or `fast` | 48.007661 nS | 48.007855 nS |
| `resonance.sine_threshold("two", 300, dur=20, rel_tol=1e-2)` | 4518.60 pA | 4484.92 pA |
| `resonance.epsg_train_threshold("two", 400, dur=20, rel_tol=1e-2)` | 84.666 nS | 84.140 nS |
| `resonance.spike_resonance("two", freqs=(300, 400, 500), n_fine=3, dur=20, rel_tol=1e-2)` | best 437.554 Hz, 3498.06 pA | 437.518 Hz, 3488.15 pA; the last digit of each can differ on another platform, see [Somatic spike and resonance](spike-and-resonance.md#resonance) |
| `resonance.epsg_resonance("two", rates=(300, 400, 500), n_fine=3, dur=20, rel_tol=1e-2)` | best 429.851 Hz, 84.666 nS | 429.189 Hz, 84.140 nS |
| `resonance.impedance(...)`, now `resonance.soma_impedance`, with the default `max_step` | `abs(Z)` 0.04 to 0.09% too low, by an amount that differs between platforms | about 0.07% higher; with a small `max_step` the change is smaller (0.0002% at 350 Hz with 0.002 ms) |
| `resonance.subthreshold(...)`, now `resonance.subthreshold_resonance_scan` | `f_res` can differ by about 1 Hz between platforms | on Windows 0.6 Hz lower for `Multi()` and 0.1 Hz lower for `Two()`, on macOS 0.5 Hz and 0.1 Hz higher: the old value depended on the platform, the new one hardly does; `z_peak` and `z_low` about 0.07% higher, `q` within 0.03% |
| the impedance from a membrane built at another voltage | see "Resonance and threshold" | |
| `coincidence.window("multi", 0.03, dt_inh=-0.2, criterion=Relative(0.5), input_node=3, delay_tol=1e-3, rel_tol=1e-3)` (or `inh=`) | width 144.351 µs, th0 7.0573 nS | 134.677 µs, 3.2838 nS |
| the same with `input_node=3, input_node2=5` | 170.702 µs, 10.6011 nS | 77.842 µs, 2.0434 nS |
| `coincidence.spike_probability(Multi(), [0, 0.2], 40, events=PairSource(tau=(0.2, 0.6)), epsg_tau=(0.2, 0.6), criterion=Relative(0.5), n_trials=20, amp_cv=0.1, seed=1)` | 0.75, 0.8 | 0.8, 0.8 |
| `coincidence.coincidence_window(Multi(), 0.1, input_node=1, input_node2=2)` | width 1.3236 ms | 0.7707 ms |
| the same with `input_node=2, input_node2=1` | width 0.2178 ms | 0.7707 ms |
| `coincidence.coincidence_window(Two(), 0.1, threshold=40.0)` (1.x: `threshold0=`): a threshold below the real one (47.757 nS) | width 0.0000976 ms | nan |
| the same with `threshold=47.7558 / 1.1, max_delay=0.001`: delay 0 does not spike, 0.0005 ms does | width 0.0010625 ms | nan |
| `run(Multi(), "ramp2", 5, 6, -100.0, 15, max_step=0.01)`, soma at 10 and 15 ms | −69.708, −71.779 mV | −68.380, −68.377 mV |
| the same with `Two()` | −69.632, −71.806 mV | −68.259, −68.254 mV |
| `multi.mso_axon(..., morph=mem.morph)` with `ih_density_scale=1.5` | soma peak −57.847192 mV | −57.831153 mV: the plain cell (see "Membranes") |
| `synaptic.synaptic(SynParams(t_end=20.006))`: an end between two points of the 0.01 ms grid | last point 20.01 ms, 6.4775 at 20.008 ms | last point 20.00 ms, 0 at 20.008 ms |
| `somatic.spike_amplitude("multi", 6000.0, v0=-55.0)["peak_above_rest"]`, now `somatic.ap_amplitude(Multi(v0=-55.0), 6000.0).peak_above_rest`: measured from the soma's voltage just before the step, where the cell does not start at rest | 20.347 mV | 33.329 mV |
| the same with `v0=-75.0` | 41.045 mV | 34.236 mV |
| `coincidence.best_delay("two", span=3.0)`, now `coincidence.lowest_threshold(Two(), span=3.0)` | 84.1 nS at 2.35 ms | 47.757 nS at 0.0007 ms |
| the same with `span=2.1` | 95.5 nS at 1.49 ms | 47.757 nS at 0.0007 ms |
| `coincidence.probability_trials("multi", [-0.2, 0.2], 65.0, stim="EPSGbilateral", input_node=50, input_node2=51, n_trials=1, jitter=0, amp_cv=0, model_kw={"mem": multi.membrane(-68.0, morph=multi.with_dendrites())})`, now `coincidence.spike_probability(Multi(morph=multi.with_dendrites()), [-0.2, 0.2], 65.0, input_node=50, input_node2=51, n_trials=1, jitter=0, amp_cv=0)` | 1, 1 | 0, 1 |
| the same with the delay `np.array([0.2], dtype=np.float16)`, the mirror-image sites 46 and 51, and 52.95 nS | 1 | 0 |

- The impedance rows: the voltage between the solver's steps is read by a cubic
  spline, where 1.x read it linearly (#518). See
  [Somatic spike and resonance](spike-and-resonance.md#resonance).
- The `peak_above_rest` rows: where a `Multi` does not start at rest (a v0
  other than −68 mV without `rebalance_rest`), the soma has left v0 by the
  time of the step, and the peak is now measured from the soma's voltage just
  before the step. Where the cell starts at rest it is the peak above v0, as
  before. The 1.14.0 numbers of these two rows are from its exact mode.
- The `lowest_threshold` rows: with a `span` above the default 0.5 ms the
  search of a plain pair could miss the dip near delay 0 and end on a side dip
  or on the flat part of the curve. Where the threshold at delay 0 is finite,
  it now checks a grid of delays at most 0.05 ms apart, and keeps the threshold at delay 0 if that is lower. For
  `Two()` and `Multi()` the default call gives the same result as before this
  correction, to the bit, with 21 more runs. Other cells can give a lower
  threshold even at the default span: `Multi(node=2)` gives 53.18964 nS,
  where 2.0's code before the correction gave 53.18978 nS. This also changes
  `coincidence_window` and `coincidence_window_edges` where they take their
  reference threshold from a `PairSource` without inhibition or a pre-pulse
  (`coincidence_window(Multi(node=2), 0.03, events=synaptic.PairSource())`:
  0.191271 ms, was 0.191279 ms). A search with
  inhibition or a pre-pulse is as before at the default span; with a `span`
  above 0.5 ms it is checked at more delays, and can find a lower minimum. A
  dip narrower than the grid can still be missed. The 1.14.0 numbers of these
  two rows and of the next two are from its exact mode.
- The `spike_probability` rows: with two different sites and without `events`,
  `dt_inh` or `inh`, 1.x always put the earlier EPSG at `input_node`, so a
  negative delay put the EPSGs at the wrong sites, and near delay 0 the jitter
  exchanged the sites in about half of the trials. Each EPSG now stays at its
  own site, as with `events=synaptic.PairSource(node=..., node2=...)`. The
  site-order fix alone leaves one-site and event calls unchanged. In
  native-mode comparisons before and after it, mirror-image sites with Python
  float or float64 delays differed only within rounding, about 1e-10 nS in
  the cases measured. A float32 or float16 delay at two different sites is
  now computed in double precision, which can change results at positive
  delays too, also at mirror-image sites (the last row). At one site an
  array of float32 or float16 delays is still computed in its own type. In
  one trial without noise, `spike_probability(Two(), np.array([0.1],
  dtype=np.float16), 49.23, n_trials=1, amp_cv=0, jitter=0)` gives
  probability 0, and the same delay in a float64 array gives 1. With the
  default noise and 200 trials the two give 0.47 and 0.485. Only a single
  number is made a double (see "Narrow NumPy numbers" below). Changing from
  1.x's
  exact mode can move a threshold further, as for any call (see the mode
  rows).
- The `synaptic` row: the noise table of `Synaptic` and `SynapticPair` keeps
  the grid points up to `t_end`, as MATLAB's `0:dt:t_end` does; 1.x rounded an
  end between two points to the nearer one, up to 5 µs after `t_end`. Ends on
  the grid, which every published number uses, keep their table to the bit.
- The mode rows: 2.0 gives 1.14.0's `"native"` numbers. Exact and fast mode
  always differed from those a little. 1.x ran exact mode by itself where
  `msoaxon-fast` was not installed.
- Settings given as `np.float32`, `np.float16` or a small integer type: a
  `Two` cell's numbers, and `t_end`, `syn_freq` and `gE` of a synaptic input, are
  computed in double now, as a membrane's were. 1.x computed them in their own
  type, and could then give a later call with the same numbers in double the
  cached result. Python's numbers and `np.float64` give what they gave.
  `random_in` must be a whole number.
- The `Relative` rows: with `dt_inh=` or `inh=` and input sites other than the
  default, `coincidence_window` and `spike_probability` measure a `Relative`
  criterion's spike with the pair at those sites and under the IPSG, the
  spike the cell fires in that call (#428); 1.x measured it with the plain
  pair at node 1. `spike_probability` changes with it: at 3.5 nS and one
  site, with `n_trials=10, amp_cv=0.1, seed=1`, 0.8 at delay 0 in place of 0.
  A criterion in mV is unaffected by this change. With a `Relative` one, the
  time constants, sites and pre-pulses of an event source can change a
  result too (the next note).
- The `spike_probability` row: with `events=`, `dt_inh=` or `inh=`,
  `spike_probability` measures a `Relative` criterion's spike with the call's
  `epsg_tau`, as `coincidence_window` does; 1.x measured it with the default
  time constants. The spike of `Multi()` with `epsg_tau=(0.2, 0.6)` is
  38.001 mV in place of 38.425 mV, so the criterion is 19.00 mV, not 19.21.
  With `events=`, 2.0 also takes the source's own pair as the reference
  (#428). So with a `Relative` criterion, the source's time constants, sites,
  inhibition and pre-pulses can change the result, also with the default
  `epsg_tau`; a criterion in mV is unaffected by this change. The table of
  reference pairs is in [the literature page](literature.md).
- The `coincidence_window` rows with two sites: with `input_node2` at another
  site than `input_node`, the window need not be symmetric about delay 0, and
  1.x returned twice the edge on the side of positive delay. It now adds the
  two edges, each with the earlier EPSG at the fixed onset as in a plain
  pair: `input_node` first for one, `input_node2` first for the other (0.6618
  + 0.1089 ms above). So the width does not depend on the order of the sites.
  At the mirror-image sites of `with_dendrites()` the two edges agree to about
  1e-11 ms, and calls with one site are unchanged, to the bit, but for a
  narrow NumPy number (below): `coincidence_window(Two(), np.float16(0.1))`
  gave a width of 0.3512611260 ms and gives 0.3523384962 ms, the width for
  the same margin as a Python float.
- The `ramp2` rows: a negative `ramp2` now falls to its target and holds
  there. 1.x, as both MATLAB files, took `min(ramp, I)`, which for a negative
  `I` gave the whole current before the onset and a ramp that never stopped
  falling after it. Positive ramps are unchanged, to the bit, but for a
  narrow NumPy number (below): `run(Two(), "ramp2", 5.0, np.float16(6.3),
  3000.0, 10.0)` gave 335 samples and gives 338, as for the same end as a
  Python float.
- The `threshold` row: an input that does not spike at delay 0 has no
  window, but 1.x bisected down to delay 0 and returned its last bracket.
  The width is now nan, as `coincidence_window_edges` gives nan edges. A
  given `threshold` is checked with one run at delay 0 first, as the
  firing need not stop at one delay: `Two()` at margin 0.1 with
  `threshold=47.7558 / 1.1` and `max_delay=0.001` gave 0.0010625 ms (row
  above).
- The sine and EPSG-train thresholds: since #305 these searches find the
  threshold to 1e-4 at least: a larger `rel_tol`, 1.x's default 1e-3 too, acts
  as 1e-4, which is now the default (`resonance.REL_TOL`: 0.001 in 1.x, 0.0001
  in 2.0). That finer tolerance is the main reason why the `Two()` rows above
  move; the change of name is none. A small difference stays when 1.14.0 gets
  `rel_tol=1e-4` too, since the search itself changed: 4485.04 against
  4484.92 pA (300 Hz) and 84.1402 against 84.1396 nS (400 Hz), inside the
  tolerance. So calls that give no `rel_tol` change a little as well.
  With the defaults, the sine threshold of `Two()` at 300 Hz goes from 4486.32
  to 4484.96 pA, and the EPSG-train threshold at 400 Hz from 84.161 to
  84.140 nS.
- Some models fire in more than one range of amplitudes. Since #305 these two
  searches return the lower edge of the lowest range that is at least 0.1%
  wide. There the threshold can move by more than the tolerance, and at the
  same `rel_tol` too: for `Multi()` with a rebalanced membrane, the 420 Hz
  EPSG-train threshold at `rel_tol=1e-4` goes from 82.99 to 83.43 nS.

Two more changes show only in some cells. The first cell here is
`late = Two(params={"couple12": 0.1, "couple21": 0.1, "gNa2": 2e4})`; 1.14.0
took the same settings as `model_kw=`:

| Call | 1.14.0 | 2.0 |
|---|---|---|
| `coincidence.coincident_threshold(late, 0.0)` | 9.5519 nS | 9.1549 nS |
| `coincidence.coincidence_window(late, 0.03)` | width 0.14020 ms, th0 9.5519 nS | 0.13641 ms, 9.1549 nS |
| `coincidence.spiking_trials(late, [(Event(5.0, 1, 9.2), Event(5.0, 1, 9.2))])` | False | True |
| `somatic.rheobase_current(Two(node=9, model_type="active-H"))` | `RuntimeError`: "Step size is too small" | inf: this cell cannot fire |

- **Narrow NumPy numbers:** a single real number given as `np.float16`,
  `np.float32` or `np.longdouble`, or as a 0-d array of one, is used as the
  double of its value, in every public function. Python computes with such a
  number in its own type (`5.0 + np.float16(0.1)` is a float16), so a call ran
  at another delay, time or amplitude than the one given:
  `coincident_threshold(Two(), np.float16(0.1))` gave 49.2523 nS and gives
  49.2045 nS, which is what the same value gives as a Python float. A call
  with Python numbers or float64 is not changed. Not made doubles: the
  numbers inside an array or a list of more than one (delays of a curve were
  already taken one by one, the delays of `spike_probability` at one site
  are not), the fields of an `Event`, a `PairSource` or a cell, and
  `measure.soma_voltage`'s `t0`, `t1` and `dt`, where a float32 0.01 is the
  0.01 it prints as.
- **The default kinetics in a list:** `synaptic.epsg_inv_peak([0.1, 0.18])`
  gave the exact peak factor, 4.6910833504174905, and gives MATLAB's
  1 / 0.21317, 4.69109161701928, as the tuple `(0.1, 0.18)` always did (1.76e-6
  apart in proportion). With it move `synaptic.epsg_unitary(t, [0.1, 0.18])`
  and `measure.train_resistance(cell, probe_tau=[0.1, 0.18])`: for `Two()`
  with `n=3`, `rin_rest` goes from 3.099959696165849 to 3.0999542334432113
  MOhm. An array of the two, which raised, gives the tuple's numbers. No run
  or search changes: they read the kinetics as a tuple, in any container.
- **Late spikes (#363):** near an unstable rest a cell can hesitate for
  milliseconds and then fire. In the run of the third row the axon first rises
  10 mV above the soma at 16.08 ms, 11 ms after the input, in both versions.
  1.14.0's searches ended a run early when it looked settled, before that spike,
  so they called it silent and gave a threshold that is too high: by 0.03% to
  4% in the cells first found, but for `Two(node=45, params={"gNa2": 140.0})`
  the pair threshold was 8.86 nS with that stop and is 2.77 nS without it. 2.0
  runs it to its end ([Validation](validation.md), "Settled stop, off"). This can
  change any threshold, window or spike count of a cell with changed settings.
  Without that stop, a search of such a cell can also end on another value
  inside its `rel_tol`, with no late spike in it: the rheobase of
  `Multi(node=5)` goes from 3565.01 to 3564.83 pA.

## From 2.0 to 2.1

A search refuses a cell that spikes before its input
(`msoaxon.FiresWithoutInputError`). In 2.1 a spike there is a rise of at least
30 mV with an upstroke of at least 100 mV/ms in one compartment
([#476](https://github.com/JJBalisan/msoaxon/issues/476)). So:

- changing `criterion` no longer changes whether a cell is refused for what it
  does before its input (the run with no input at all still goes by the
  criterion);
- some cells that drift before their input, and were refused for it, can now be
  searched. `msoaxon.NotAtRestWarning` still says that they drift;
- some cells that spike before their input, and were searched, are now refused.
