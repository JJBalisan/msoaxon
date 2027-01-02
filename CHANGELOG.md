# Changelog

Versions follow [semantic versioning](https://semver.org/). The Python
package is the reference: a release pins the numbers the analysis produces,
and a change that moves them beyond the golden-trace tolerance is a new
minor version at least. The `msoaxon-core` crate in `rust/` carries the
same version as the package, bumped in the same release PR. Between releases
`main` has the next version with the ending `.dev0`.

## Unreleased

Version 2.1.0. Some numbers move; "Numbers that change" lists them, and
[From 2.0 to 2.1](docs/migration-2.0.md#from-20-to-21) says what to do.

### Numbers that change

- A conductance input at the axon of `Two` uses the axon's own voltage, as it
  always did in `Multi` and for events. Before, it used the soma's. A threshold
  for such input with a criterion in mV rises: with 10 mV from 2.971 to
  3.482 nS. `axon_spike_height(Two(), input_node=3)` falls from 56.7 to 37.3 mV,
  so a small `Relative` criterion gives a lower threshold (`Relative(0.2)`:
  2.532 nS, was 3.323) and a large one a higher (`Relative(0.5)`: 6.290, was
  4.848).
  Input at the soma is the same, bit for bit (#583).
- `measure.passive_response` reads `rin_peak` with a cubic spline between the
  solver's steps, not with a straight line. At the default tolerance it was up
  to 2.2e-3 off in the cells tested, and is now within 2e-4.
  `Multi(tol=1e-11)` gives 4.7638 MΩ (was 4.7633) and `Two()` 4.8730 (was
  4.8711). `tau` and `rin_steady` do not change (#570).
- `spike_probability` draws no onset for an event of 0 nS, so to add one
  leaves the noise of the other events as it was. Seeded results with such an
  event can change (#477).
- `spike_probability` and `spiking_trials` run a trial without its events of
  0 nS. Before, such an event could make a drift of the cell count as a spike
  (#649).
- `Relative` takes a NumPy number or a zero-dimensional array as the plain
  float: `Relative(np.float16(.5))` gives the result of `Relative(.5)`. Before,
  the search computed in the narrow type (#343).
- A noise table is computed again if another thread changed the number of BLAS
  threads meanwhile, so its last digits no longer depend on that. After five
  tries it stops with an error (#645).

### Added

- `msoaxon.Cell` is a cell of any shape: sections, passive numbers and
  channels, in NEURON's words and units. It goes wherever a `Multi` goes. A
  spike of a `Cell` is its `node` rising a criterion above the voltage at the
  start of the run, 23.5 mV if a protocol is given none; `Multi` and `Two`
  keep their 10 mV and every number. An input goes whole into the
  compartment that `input_node` names, as in NEURON
  ([A cell of your own shape](docs/general-cell.md), #622).
- `Cell.from_swc` makes a cell with the shape of an SWC file and cuts it into
  compartments by the length constant. A section that tapers can have
  `axial_diam`, which keeps the axial resistance of the file's cones (#622).
- `msoaxon.channels` holds the ion channels as files: `names()` and `get(name)`
  for the seven that msoaxon ships, `load(path)` for your own, which is
  checked the same way (#622).
- A `Cell` that starts away from its rest warns once in every call that
  runs it (`NotAtRestWarning`). `hold="offset"` adds the constant current that makes
  `v0` a rest, and the cell is refused if its leak cannot pass it (#622).
- A `Cell` with `hold="offset"` whose rest is unstable warns once in every
  call that runs it (`UnstableRestWarning`), as a `Multi` does (#622).
- [Write a channel file](docs/channel-files.md) gives the format of a channel
  file, field by field, with a file to copy (#622).
- `msoaxon.trains` holds spike times with their source: `crossing_times`
  reads them from a run, and `save` and `load` keep them in a CSV file (#610).
- `msoaxon.chains` runs cells that drive each other in one direction, linked
  by their spikes (#611).
- `msoaxon.populations` runs many cells that share input fibres, and gives
  the spikes of each cell and the summed rate of each side (#633).
- `multi.tree` builds a cell from a list of compartments with their parents,
  and `multi.compartments` and `multi.ROLES` name the parts of a cell (#609).
- `multi.cylinders` gives `multi.tree` its numbers from lengths and diameters
  (#609). With `side=` a part leaves the middle of its parent (#667).
- `trains.depressing_events` turns the spike times of one input into events
  that get weaker when the input is used often: short-term depression with one
  recovery time. `u` and `recovery_ms` have no default (#636).
- `multi.with_axon(n_nodes=...)` gives the axon 1 to 999 nodes. With 21, the
  default, the cell is the same to the bit. On an axon with side branches,
  `initiation.spike_sites` reads the sites on the way from the soma to its
  `reference` and those beyond it; sites on other branches are left out (#640).
- `msoaxon.batch_part(quantity, cells, folder, k, n)` computes part k of n of a
  `batch`, and `msoaxon.join_batch(folder)` returns all rows, as `batch` would:
  for a sweep that is split over the jobs of a cluster's queue. Each row is
  saved as it ends, and a part that was stopped goes on where it was (#346).
- [A batch on a cluster](docs/cluster.md) and `scripts/cluster_sweep.py` show
  one sweep as an array of jobs, and with Dask through `executor=`. Dask stays
  optional (#346).
- `scripts/neuroml_deposit.py` builds the folder of NeuroML files that is to be
  published, with msoaxon's curves, checks and metadata (#86).

### Removed

- The errors for names of version 1.x no longer name the new call: Python's
  plain error is raised. The table in the
  [migration guide](docs/migration-2.0.md) has the new names.
- `resonance.epsg_resonance_scan` no longer takes `rates=`; give `freqs=`.

### Changed and repaired

- `initiation` reads the order of an axon from the cell's connections, not
  from its numbers. A chain numbered from its far end gives the same sites
  and fractions. Sites on more than one branch are read along the path to
  `reference`; with no `reference`, and in `initiation_fractions`, they are
  refused (#666, #640).
- Worker processes that run only msoaxon's own functions use one BLAS thread.
  On Windows each then needs about 0.1 GB, not 1.5 GB. `one_blas_thread=True`
  of `process_pool` and `map_tasks` does the same for your own functions (#372).
- Worker processes end when the process that started them is killed (#504).
- `batch`, `map_tasks` and the searches no longer wait for ever when two tasks
  cannot be sent to their workers. Ctrl-C while their workers start or end no
  longer hangs or leaves one running (#607).
- `batch` refuses a keyword that the function does not take before the first
  row, also for `msoaxon.run`, the resonance scans and the other functions that
  hand keywords on. Before, it put the error in every row for these.
- An error that a signal handler raises while msoaxon works comes back as it
  is, and is not taken for one of msoaxon's own (#646).
- That holds in `batch` too: the handler's error ends the call. It was
  saved as the text of a row, and the batch went on (#646).
- `plotting.load` finds the file of a name with a dot in it, such as
  `plot.v1.2`, and reads it as UTF-8.
- Ctrl-C while msoaxon loads NumPy's C interface gives `KeyboardInterrupt`, not
  a `PanicException`. `import msoaxon` now loads it (#585).
- A search refuses a cell for what it does before its input only if a
  compartment spikes there (a rise of 30 mV, a slope of 100 mV/ms and a voltage
  of −30 mV or more), whatever the criterion. A cell that starts far below its
  rest and only returns to it is searched, as in 2.0. A `Two` is checked
  for every input, and an event of 0 nS no longer makes a drift a spike
  (#476).
- `coincident_threshold`'s error for an axon that fires past the node counts
  only what the input adds to a run without it (#476).
- `Multi(node=...)` is checked against the cell's own morphology, not against
  the default chain of 45 compartments (#606).
- `spiking_trials` names a bad event by its trial and place, except in the
  first list of each group of 16. A wrong `epsg_tau` or nested `diff` of a
  `SynParams` is named (#486).
- `coincidence_window` and `coincidence_window_edges` with an event source
  return Python floats, also where `max_delay` or `delay_tol` is a NumPy number.
  The values are the same (#343).
- A `max_step` that needs more than 10 million steps for the run's length
  (`t_end / max_step`) is a `ValueError`, raised before the run starts. Such a
  run kept every step and filled the memory: `max_step=1e-9` took 4.8 GB in
  22 s. It holds for `run`, `mso_axon`, `two_cpt` and every function that runs
  them (#664).
- The packages give their licence as `GPL-3.0-only` in the field that the
  package index reads (`License-Expression`).

### Documentation

- New pages, among them a glossary, a page for users of NEURON, how to choose a
  cell and an input, what counts as a spike, and the checks of the input. The
  models page has a drawing of the cell with its compartment numbers.
- The design files of the port to Rust are no longer on `main`; they stay at
  the tag `v2.0.0rc1` (#344).

## 2.0.0rc2 (1 Jan 2027)

A second trial version of 2.0.0, with two repairs and shorter documentation. No
published number moves.

- With NumPy 2.6 on Windows, an input with synaptic noise is made as fast as
  with earlier versions, and has the same last digits. In 2.0.0rc1 a new noise
  input took up to 60 times longer there. The repair also works with
  threadpoolctl 3.1.0 and while another thread of the program holds its own
  thread limit (#604).
- On macOS with Python 3.13, a script that starts a pool without
  `if __name__ == "__main__":` gets the message that explains it, not Python's
  own error about its fork server (#584).
- The README and the main documentation describe the current API directly. The
  shorter [migration guide](docs/migration-2.0.md) gives the steps, a table of
  old and new calls, and the main numbers that differ from 1.14.0 (#644).
- The quickstart begins with `pip`, and shows a threshold for a short pulse and
  how to run many cells at once. The models page says when to use `Multi` and
  when `Two`.

## 2.0.0rc1 (31 Dec 2026)

A trial version of 2.0.0. The Rust solver ("native mode") is now the only one:
exact and fast mode are gone, and msoaxon needs its compiled part,
`msoaxon-core`, to import. The old function names that 1.x kept with a
`DeprecationWarning` are gone, and every function that runs a model takes a cell
(`Multi` or `Two`). Some arguments and result fields have a new name. A
membrane now holds all of its densities. The 2019 MATLAB files are no longer on
`main`. The [migration guide](docs/migration-2.0.md) lists every
change that 1.x code needs, with the calls before and after.

### What changes for you

**Code that stops working.** Each of these raises an error that says what to do
instead:

- `mode=` in any call (`TypeError`, also `mode="native"`; the error links the
  migration guide, #550), and `MSOAXON_MODE` set to `exact` or `fast`
  (`ValueError`). Leave `mode` out and unset the variable;
  `MSOAXON_MODE=native` is still accepted (#321).
- `msoaxon.DriftWarning`, for example in a warnings filter (#321).
- `import msoaxon` without `msoaxon-core`, with a broken one, with one of
  another version, or with only the old `msoaxon-fast` (#321).
- The 37 old names of `coincidence`, `somatic`, `measure`, `initiation`,
  `resonance` and `threshold.binary_search`, `_dispatch.run_model`, and
  `find_spikes`, `group_fractions` and `sustained_input` at the top of
  `msoaxon` (#323). Each one's error names its replacement and the migration
  guide.
- Arguments and result fields that have a new name in 2.0 (#438). The old name
  is an error that gives the new one: a `TypeError` for an argument, an
  `AttributeError` for a field. A call that gives the argument by position
  needs no change, a result unpacks and indexes as before, and no number
  changes.
  - `threshold`: `Window.th0`, `WindowEdges.th0` and
    `coincidence_window(threshold0=...)`; `WindowEdges.delay` was `best`, and
    `PrepulseThresholds.baseline` was `th0`. `_asdict()`, `_replace()` and the
    columns of `msoaxon.batch` use the new names. A `match` statement with the
    pattern `case Window(th0=t)` raises nothing and no longer matches.
  - `freq`: `f` of `resonance.impedance_times`, `soma_impedance` and
    `sine_threshold_current`, and `rate` of `resonance.epsg_train_events`,
    `epsg_train_threshold_conductance`, `measure.train_resistance` and
    `synaptic.epsc_train` (#550).
  - `syn_freq` and `sine_freq`: `freq` and `f` of `SynParams` (#550). Setting
    the old name on an object is an error too. If an object of your own
    class has only the old name, `SynParams.of` and a run that reads the field
    raise a `TypeError`.
  - `amp`: `amplitude` of `coincidence.spike_probability`, and `I` of
    `multi.mso_axon` and `two.two_cpt`; `max_amp`: `max_I` of
    `threshold.halving_threshold`.
  - `stim`: `stim_type` of `multi.mso_axon`, `two.two_cpt`,
    `two.applied_current`, `threshold.halving_threshold`, `sweep_setting` and
    `sweep_x`.
  - `criterion`: `factor` of `threshold.halving_threshold`, `spiking.spiking`,
    `spiking.spike_indices` and `spiking.count_spikes`, which take a number in
    mV and no `Relative`.

  Error messages use the new names too: `freq must be > 0`,
  `amp must be finite`, `unknown stim 'x'`.
- `synaptic.event_currents`, `constants.h_open`, five constants of
  `initiation` and the field `t_end_local` of a run's stimulus settings, none
  of which a run used (#438), and the current helpers of `multi` and `two`,
  such as `multi.axial_current` (#321): see "Removed".
- The `mem=` and `model_kw=` arguments of the functions that take a cell: a
  `Multi`'s `membrane={...}` and a `Two`'s `params={...}` hold what they held
  (#323). The same for `model=`, `v0=` and `node=` there: the cell holds them.
  One exception: `msoaxon.run(Multi(), ..., mem=...)` still takes a membrane.
- `Membrane.key`, `Membrane.morph_key`, `Morphology.applied`, `multi.Applied`
  and `multi.warn_if_unknown` (#322).
- A density array of a morphology or membrane that is not float64 (`TypeError`):
  1.x computed float32 or integer arrays in their own type (#322).
- Cells pickled by 1.x: build them again (#322).
- `stim=` of the coincidence functions: `input_node2` makes the pair
  bilateral, as `stim="EPSGbilateral"` did, and without it both EPSGs enter at
  `input_node`, as `"EPSGpair"` did. With `events=`, only
  `coincident_threshold` and its curve take an `input_node` other than 1 or
  an `input_node2`, and only for a `Relative` criterion. In every other call
  with `events=`, an `input_node` other than 1 is a `ValueError`; it was
  ignored (#323).
- `stop_on_spike=` of `resonance.soma_impedance`,
  `subthreshold_resonance_scan`, `measure.passive_response`,
  `train_resistance` and `initiation.initiation_fractions` (`TypeError`). They
  read their runs whole, so a run it cut short could only be an error (#323).
- Setting a module constant, such as `constants.G_NA`, `multi.R_AXIAL`,
  `multi.RTOL` or `synaptic.EPSG_TAU` (`AttributeError`). In 1.x such a change
  reached the model in part only: 107 of the 110 constants tested left a copy,
  a cache or the worker processes at the old value. The message names the
  argument to use instead; the migration guide has the whole table. Six can
  still be set, and now work completely, in worker processes too: `multi.V_NA`,
  `V_K` and `V_H`, and the Q10 factors `constants._P_TEMP`, `_A_TEMP` and
  `_U_TEMP`. A membrane built with `rebalance_rest=True` or
  `klt_to_leak="chord"` or `"slope"` is refused after a change of `V_NA` or
  `V_K`, and after a change of `V_H` if its `ih_reversal` was the default
  -35 mV. Other membranes can still run. Rebuild after changing `V_NA` or
  `V_K` to check that `ih_reversal` remains between them (#410).
- `coincidence.spike_criterion(criterion, cell)` and
  `calibrated_gna2(target, cell)`, the order of the names that 1.x had: the
  cell now comes first, as in the other quantities (#422).
- Input that gave a wrong number without an error (`ValueError`, #409, #422):
  - `itd_tuning` with `repeats` other than 1; it kept the first repeat only;
  - `klt_to_m` or `soma_klt_to_m` that is not `True` or `False`;
  - spike counters with traces of two lengths, too few columns, or a criterion
    that is not finite; `spike_sites` with a negative `lead`;
  - `threshold_curve_width` for a curve that does not start at delay 0,
    or has a negative threshold, `tuning_summary` with a probability outside 0
    to 1, and `soma_voltage` for times beyond the run;
  - `interp_g` and `threshold_residual` with arrays that do not match, or times
    that are not in increasing order;
  - `lowest_threshold` with a `delay_tol` above its `span` (unless that is 0),
    and a `SynParams.t_end` below 0 or not finite;
  - `passive_response` and `soma_impedance` with a current too small to
    measure with; the message gives one that works;
  - `soma_impedance` and its scans with `cycles` below 2, where the impedance
    was 27% to 48% off;
  - `two.get_params` with a node other than 2 to 45, an input node other than 1
    to 45 or an unknown model type, which gave another cell;
  - a dict, a set or another value that can change among the settings of a
    `Multi` or `Two` (#417);
  - a search or a spike test on `Multi(node=1)`: its spike test would compare
    the soma with itself, so the ordinary pair threshold and the rheobase were
    `inf` (#446);
  - a `rebalance_rest` that is not `True` or `False`, when the membrane is
    built: the text `"False"` rebalanced the cell (#446);
  - a plain EPSG pair with a delay below -5 ms, which started its second EPSG
    before the run, and `lowest_threshold` without `events` with a `span`
    above 5 ms, which searches such delays (#442);
  - a pair delay that puts an EPSG outside the run at its other end, such as
    15 ms or more for a plain pair, which gave the answer of one EPSG; and an
    event of a `PairSource` before the run in `spike_probability`, which moved
    it to 0 ms (#459, under "Changed");
  - a search on a `Multi` in which, before the input, a compartment rises by
    more than the criterion both from its own start and relative to the
    soma, such as `coincident_threshold(Multi(v0=-60.0), 0.0)`, which
    returned 46.748 nS: it raises `FiresWithoutInputError`, itself a
    `ValueError` (#430).
- `SynParams.random_in` must be a whole number of 0 or more; the error names it.
  1.x also took a tuple such as `(1, 2)` (#419).
- `resonance.impedance_times` with `settle=0`: a `ValueError`,
  "settle must be > 0", as `soma_impedance` has it (#550).
- `workers=0` and a negative `workers`, in `map_tasks`, `batch` and every
  function with `workers` (`ValueError`). Without an executor, `0` selected
  the default number of workers and a negative integer ran in the calling
  process: write `None` and `1`. With an `executor=`, `workers` was ignored
  and is now checked (#434).
- What is no plain number where a number is expected: a `range`, a
  generator, a `Fraction`, a `Decimal`, text such as `"0.2"`, `True` and
  `False`. Some of these ran in 1.x: a `range` or a pandas Series as
  `delays`, a `Fraction` as a delay, `criterion=True`, which was 1 mV.
  Write `list(...)` or `float(...)` of it, or the number (#431).
- A false value as `syn` or `inh`, which ran a default: `0`, `""`, `False`,
  `[]` and `{}`. For the built-in kinds listed in the port notes, only
  `None` selects the default. An object of your own class that says it is
  false can still select the default, as in 1.x. Leave the argument out, or
  pass `synaptic.Inhibition()` for the result that `inh=0` gave (#431).
- `nan` or `inf` where it gave a result with a `nan` in it, such as
  `current_event(nan, 1.0)`, `PairSource()(nan, 1.0)`,
  `sweep_x("EPSGpair", 2, nan)` and `matlab_round(1.1, -inf)`: a
  `ValueError` that names the argument (#431).
- `Multi(v0=60.0)` and any `v0` outside -150 to 50 mV, `stop_on_spike=0`
  or below in `msoaxon.run`, a negative `g_pre`, a `margin` below `rel_tol`
  where a window searches its own threshold, `passive_response` with
  `n_grid` below 400, and `Multi(morph=0)`, which ran the default
  morphology. "Changed" below has each of them (#431).
- A field of a `multi.Membrane` or a `multi.Morphology` that is no plain value,
  such as `dataclasses.replace(mem, rate="2")` or a masked array of densities,
  and a false value such as `""` or `0` as `morph=`, which ran the default
  morphology. "Changed" below has the rule (#487).
- `dataclasses.replace`, `asdict` and `fields` on an `initiation.Fractions`,
  which is a named tuple now: a `TypeError` of Python's own. Use `_replace`,
  `_asdict` and `_fields`. A pickle of one made by 1.x does not load, and in
  `msoaxon.batch` the fields are columns, not one object under `value` (#438).
- `coincidence.coincident_threshold` where the axon of a `Multi` that can fire
  met the criterion only at another compartment than the cell's `node`, such as
  `coincident_threshold(Multi(), 0.0, input_node=4)`: a `ValueError`, where it
  returned `inf` (#506).
- A `Two` with axonal Na at another `node` than 3 or 5 whose `params` give no
  `gNa2`, such as `Two(node=7)`: a `ValueError` where it is used. For the old
  result write `Two(node=7, params={"gNa2": 140.0})` (#438).
- A `Multi(...)` or a `Two(...)` with a `node`, a `model_type` or a `tol` that
  no run takes: the `ValueError` now comes where the cell is made, not at its
  first use (#438).

**Code that runs but gives other results, without an error.** Code that passed
`mem.morph` on, as in `Multi(morph=mem.morph)` or `mso_axon(...,
morph=mem.morph)`, to carry h, KHT, leak or capacitance settings now gets the
plain cell. Pass `mem=` or `Multi(membrane={...})` instead (#322). The same
holds for reading densities from `mem.morph.g_h`, `g_kht`, `g_lk` or `cap`: read
`mem.g_h` and so on. In the example tried, with `ih_density_scale=1.5`, the
soma's last voltage is -68.12 mV instead of -66.83 mV.

A check for `None` on the result of `somatic.ap_amplitude` never matches now,
and raises nothing: write `not r.fired` for `r is None`, and `not r.distinct`
for `r.amplitude is None`. `if r:` is true for every step now: write
`if r.fired:`. The result has an eighth field, so unpacking it into seven names
is a `ValueError` (#438, under "Changed").

**Results that can differ from 1.14.0's:**

- **Everything that ran in exact or fast mode** now runs in native mode. Native
  mode's results are 1.14.0's to the bit for a call with Python numbers or
  float64, but for the changes listed below;
  exact mode's differ from them within
  the limits of the agreement contract ([the Rust engine](docs/rust.md)). For
  example, the rheobase of `Two()` with `rel_tol=1e-3` is 3851.50 pA, not
  exact mode's 3851.49 pA (#321).
- **Sine and EPSG-train thresholds** (`resonance`) are now the lower edge of the
  lowest firing range at least 0.1% wide (#305). Where a model fires in
  several ranges they can be lower or higher than before. The search does not
  test every amplitude: the docstrings and
  [Somatic spike and resonance](docs/spike-and-resonance.md) say which ranges
  it can still miss (#557).
- **In these searches a `rel_tol` above 1e-4 now acts as 1e-4** (#305), so a
  threshold lies within 1e-4 of the firing edge whatever you ask for. The
  default, `resonance.REL_TOL`, was 0.001 and is 0.0001 now (#422). This
  moves the thresholds of `Two()` (20 ms, `rel_tol=1e-2`): the 300 Hz sine from
  4518.60 to 4484.92 pA, the 400 Hz EPSG train from 84.67 to 84.14 nS, the
  spike-resonance minimum from 3498.06 to 3488.15 pA and the EPSG-resonance
  minimum from 84.67 to 84.14 nS. 1.14.0's values lay inside the firing range,
  within its 1% tolerance.
- **Searches near an unstable rest** no longer stop a silent run early. A cell
  can fire milliseconds after its voltages start to fall, and the search then
  gave a threshold 0.03% to 4% too high in the cells first found (#363). One
  cell found later is far worse: the pair threshold of
  `Two(node=45, params={"gNa2": 140.0})` was 8.86 nS and is 2.77 nS.
  Without that stop, a search of a cell with changed settings can also end on
  another value inside its `rel_tol`: the rheobase of `Multi(node=5)` goes
  from 3565.01 to 3564.83 pA.
- **`somatic.rheobase_current`** of a cell that cannot fire, such as
  `Two(model_type="active-H", node=9)`, returns `inf` where native mode stopped
  with "Step size is too small" (#339).
- **`with_axon() == LUMPED`** is now true: cells are equal when their contents
  are, to the last bit, and the caches go by contents too (#322).
- **A run cut short by `stop_on_spike`** can no longer happen in the five
  functions above, which take no `stop_on_spike=` now. 1.x took it in
  `model_kw` and returned a wrong number silently for such a run: an impedance
  of about 0, an input resistance of 0.167 MΩ instead of 2.952, or 0 spikes
  (#323).
- **`coincidence.coincidence_window` and `spike_probability` with `dt_inh=` or
  `inh=` and input sites other than the default** measure a `Relative`
  criterion's spike with the pair at those sites, as `coincident_threshold`
  does; before, with the pair at node 1 (#323). The reference spike is also
  that of the pair with the IPSG now (#428, under "Changed"), so with a
  `Relative` criterion a call with `dt_inh=` or `inh=` can change at the
  default sites too. No call with a criterion in mV changes by either. On
  `Multi()` with `dt_inh=-0.2`, `Relative(0.5)`, `delay_tol=1e-3`,
  `rel_tol=1e-3` and `input_node=3`, the window at 3% goes from 144.351 µs
  (threshold 7.0573 nS) to 134.677 µs (3.2838 nS), and with `input_node2=5` too
  from 170.702 µs (10.6011 nS) to 77.842 µs (2.0434 nS). No published number
  moves.
- **`coincidence.spike_probability` with `events=`, `dt_inh=` or `inh=`**
  measures a `Relative` criterion's reference spike with the call's
  `epsg_tau`, as `coincidence_window` does; before, with the default time
  constants (#323). With `events=` the reference is now the pair of the
  source itself (#428, under "Changed"). So with a `Relative` criterion, the
  source's time constants, sites, inhibition and pre-pulses can change the
  result, also in a call that gives no `epsg_tau`; a criterion in mV is
  unaffected by these two changes. The table of reference pairs is in
  [the literature page](docs/literature.md). On `Multi()` with
  `epsg_tau=(0.2, 0.6)` the reference spike is 38.001 mV, not 38.425 mV. No
  published number moves.
- **`coincidence.coincidence_window` with an `input_node2` at another site than
  `input_node`** adds the edges of both sides; it doubled one of them. On
  `Multi()`, sites 1 and 2 gave 1.3236 ms and sites 2 and 1 gave 0.2178 ms; now
  both give 0.7707 ms. These are widths at a margin of 10%; at the usual 3%
  both now give 0.5409 ms (#409).
- **Searches that answered `inf` or missed the lowest firing range** (#418):
  - one whose guess does not fire, with nothing firing above it, now looks below
    the guess too (`rheobase_current(Two(), guess=300000)`: 3850.7 pA);
  - a `guess` above the `ceiling` starts at the ceiling;
  - `lowest_threshold` and `coincidence_window_edges` with a prepulse search all
    delays: 17.388 nS at -0.5 ms, not 111.6 nS at 0.008 ms, in one example.
- **`multi.V_NA`, `V_K`, `V_H`, `constants._P_TEMP`, `_A_TEMP` or `_U_TEMP`
  set between two runs** now counts for all of the second run (#410). 1.14.0
  kept the part of a run before the stimulus, to use it again for the same
  settings, and did not count these six among them. With `multi.V_K = -85.0` set
  after a run of the same call, the peak of a step in the soma was -59.98 mV; it
  is -61.05 mV, which 1.14.0 gives too when `V_K` is set before the first run.
- **Very short inputs at a tight tolerance** are no longer stepped over: with
  `tol=1e-11` a pair with a rise of 0.01 ms left a cell at rest, and the search
  said `inf`. At the default tolerance no run changes, to the bit (#418).
- **A negative `ramp2`** falls to its target and holds there. It jumped to the
  whole current at the onset and then fell without end (#409).
- **An EPSG whose two time constants nearly agree** has the right size; it could
  be twice too large. A rise of 0.001 ms no longer ends in a solver error
  (#414).
- **The noise input** ends at `SynParams.t_end`, not up to half a grid step
  later. An end on the 0.01 ms grid gives the same input as before (#414).
- **`coincidence_window` with a `threshold` too small to fire** at delay 0, even
  after its `margin` is added, gives nan, not a tiny width (#409).
- **`measure.soma_voltage`** leaves `t1` out of its grid, as documented: from 5
  to 5.2 ms at 0.01 ms it gives 20 samples, not 21 (#422).
- **Settings given as `np.float32`** are computed in double, so a call no longer
  depends on the precision of the one before; the last digits can change (#417).
- **A single number given as `np.float16`, `np.float32` or `np.longdouble`**, or
  as a 0-d array of one, is used as the double of its value in every public
  function (#509). Python computes with such a number in its own type
  (`5.0 + np.float16(0.1)` is a float16), so the call ran at another delay,
  time or amplitude than the one given:
  `coincident_threshold(Two(), np.float16(0.1))` gave 49.2523 nS and gives
  49.2045 nS, and `coincidence_window(Two(), np.float16(0.1)).width` gave
  0.3512611260 ms and gives 0.3523384962 ms. Each is now what the same value
  gives as a Python float. With `np.float32` the difference was about 6e-8 of
  the result. The gate and rate functions of `constants` follow the same rule:
  `constants.taum(np.float16(-60.3))` gave 0.0463 and gives 0.04632679. Not
  converted are the numbers inside an array or a list of more than one, the
  fields of an `Event` or a `PairSource`, and the `t0`, `t1` and `dt` of
  `measure.soma_voltage`: a float16 array of delays at one site in
  `spike_probability` is still computed in float16.
- **The default EPSG kinetics given as the list `[0.1, 0.18]`** take MATLAB's
  peak factor 1 / 0.21317, as the tuple always did, not the exact peak, which
  is 1.76e-6 lower in proportion (#509). This moves `synaptic.epsg_inv_peak`
  (4.6910833504174905 to 4.69109161701928), `synaptic.epsg_unitary`, and
  `measure.train_resistance` with `probe_tau=[0.1, 0.18]` (`Two()`, `n=3`:
  `rin_rest` 3.099959696165849 to 3.0999542334432113 MΩ). An array of the
  two, which failed, gives the tuple's numbers. No run or search changes.
- **A run with `stop_on_spike` stops on a crossing that comes before its
  stimulus starts** (#510): the criterion is watched from t = 0. Before, a cell
  that fired with no input ran on to `t_end`:
  `msoaxon.run(Multi(v0=-60.0, node=20), "step", 5.0, 15.0, 0.0, 20.0,
  stop_on_spike=10.0)` ended at 20 ms and now ends at 0.2596 ms. This changes
  runs through `msoaxon.run` or `multi.mso_axon` of a `Multi` that reaches the
  criterion with no input: one that is not at rest, and also the default
  `Multi()` with a criterion of 0.042 mV or less, since its node rises that
  much above the soma in its first 0.02 ms. Every other run is the same to the
  bit, and no search, threshold or probability changes.
- **`coincidence.lowest_threshold` of a plain pair with a `span` above the
  default 0.5 ms** could miss the dip near delay 0:
  `lowest_threshold(Two(), span=3.0)` gives 47.76 nS near delay 0, not 84.1 nS
  at 2.35 ms. For `Two()` and `Multi()` the default call gives the same
  result as before, to the bit. Other cells can change a little at the default
  span too, and so can a window that takes its reference threshold from a
  `PairSource` (#442, under "Fixed").
- **`coincidence.spike_probability` with `input_node2` at another site than
  `input_node`**, and without `events`, `dt_inh` or `inh`, keeps each EPSG at
  its own site; the earlier EPSG was always at `input_node`. Any such call can
  change, at negative delays and at delays within the jitter of 0, and with
  float32 or float16 delays at positive ones too (#443, under "Fixed").
- **`somatic.ap_amplitude(...).peak_above_rest` of a `Multi` that does not
  start at rest** is measured from the soma's voltage just before the step,
  not from v0: 33.329 mV, not 20.347 mV, for
  `ap_amplitude(Multi(v0=-55.0), 6000.0)` (#430, under "Fixed").
- **A threshold search with `ceiling=math.inf` in which the solver fails on
  the way up before a spike** stopped with the solver's `RuntimeError`. If
  the guess ran, it now tries further amplitudes, and can return a threshold
  or `inf` with `msoaxon.SearchLimitWarning` (#429, under "Fixed").
- **`morph.jac * other`** multiplies entry by entry: `Morphology.jac` is a
  `scipy.sparse.csc_array` now. Write `morph.jac @ other` for the matrix
  product (#445).

These move no published number.

**New to catch or to filter.** An input away from the soma of a `Multi` gives
the result it gave, and can now issue `msoaxon.StimulusWarning`: a `"step"`
there always warns, and a `"ramp"`, `"ramp2"`, `"sine"`, `"Synaptic"` or
`"SynapticPair"` warns when the compartment's area differs from the soma's
(#441). `msoaxon.FiresWithoutInputError` can be imported from `msoaxon`
(#446), and more searches raise it (#430 and #477, under "Fixed"). A search with
`ceiling=math.inf` whose way up ends where the solver fails can return `inf`
with `msoaxon.SearchLimitWarning` (#429, under "Fixed").
`initiation.initiation_fractions` gives the results it gave, and can now
issue `msoaxon.ShortLeadWarning` when it finds a look-back that is too short
or cut off (#444).

Published numbers that move, none of them by a change to the model: the
resonance numbers ([Somatic spike and resonance](docs/spike-and-resonance.md))
follow the new train search (#305). The EPSG-train
minimum is 427 Hz, not 430 Hz (45 compartments, default), 430 Hz, not 446 Hz
(rest rebalanced), and 419 Hz, not 420 Hz (two compartments). The rebalanced
sine minimum is 438 Hz, not 439 Hz. The page now says that the place of a
minimum is uncertain by about 10 to 15 Hz, and it corrects how far the
thresholds fall from 50 to 500 ms: 0 to 12% for sines and 0 to 4% for EPSGs,
not 2 to 6%. In the two-compartment model the 150 Hz sine also falls by 3%.
This settles the note on 446 and 154 Hz under 1.14.0's known faults: 154 Hz
stays.

One published spike lies on an edge: in the axon geometry tables, the spike of
"diameter 0.8 µm" starts at almost the same moment in the AIS and at a node,
and on some computers the node is first, so 35% reads 37% and 24% reads 25%
in four places. The printed numbers stay, with a note under each of the three
tables; the nightly check accepts either set as a whole (#318).

### Added

- `of`, which makes one of msoaxon's input objects from an object of a class
  of your own: `Event.of(obj)`, and the same for `Inhibition`, `PairSource`,
  `Fixed`, `SynParams`, `Relative`, `Spike`, `Multi` and `Two` (#493). It reads
  each field once, by its name, and checks it as the constructor does. An
  object that is not converted is used as before. `docs/events.md` has an
  example.
- A website, built with Sphinx from `docs/`: the quickstart, the eight pages
  that were PYTHON.md, the migration guide, the changelog, CONTRIBUTING and an
  API reference taken from the docstrings. It is built on pull requests and on
  a tag, and published to GitHub Pages only when the repository variable
  `PUBLISH_DOCS` is `true` (#324).
- The [migration guide](docs/migration-2.0.md) lists every change that 1.x
  code needs for 2.0 (#321, #322, #323), with the calls before and after and
  the numbers that change. The error for a removed name points to it.
- The README's "Credits" name the people behind the 2019 MATLAB code, and
  `CITATION.cff` lists the papers and the code that the models started from
  (#427). `msoaxon-core`'s page has the same credits, both pages say how AI
  tools were used, and both packages name their author and link to the
  repository.
- The README starts with `pip install msoaxon==2.0.0rc1`.
- `help()` and the website say what each field of a result is, with its unit
  and when it is `nan` or `inf`: 13 results had this only in comments of the
  source, such as `coincidence.Window` and `resonance.Scan` (#550).
- `docs/events.md` and the functions that take events say that the time an
  event starts matters in a default `Multi`, which is still settling early in a
  run, with a table of the threshold by that time (#560).
- `input_scaling="none"`, an option of `msoaxon.run` and `multi.mso_axon`,
  gives the whole input at `input_node` of a `Multi`: all of `amp` for a
  `"step"`, `"ramp"`, `"ramp2"` or `"sine"`, and the whole conductance for a
  `"Synaptic"` or `"SynapticPair"`. The default, `input_scaling="area"`, keeps
  `msoAxon.m`'s share, with every step in the soma (see "Known faults"), to the
  bit (#472).
- A 1.x keyword that the functions taking a cell lost (`mem=`, `model_kw=`,
  `model=`, `v0=`, `node=`, `mode=`) gets an error that says what to write
  instead.
- A repeatable comparison with the original 2020 MATLAB code, run for run on
  one machine (#329). `scripts/compare_matlab/` and the hand-started
  `compare-matlab` workflow run the unchanged MATLAB files (taken from tag
  v1.14.0) and msoaxon on one machine. They write a Markdown page of
  results, speed and accuracy: `docs/compare-matlab-run.md` is that page for
  one run, as `scripts/compare_matlab/report.py` wrote it. The generated
  page gives no cause of a difference: causes are examined by hand from the
  raw files. [docs/compare-matlab.md](docs/compare-matlab.md), written by
  hand, gives results, speed, accuracy, start-up, memory and the size of
  both projects,
  with the cause of each difference. Its main comparison comes from that one
  run of the workflow. A later check on Windows reused the run's MATLAB data
  and ran msoaxon again to explain the remaining differences at a tight
  tolerance: `docs/compare-matlab-residuals.md`, written by
  `scripts/compare_matlab/residuals.py`. In the run, the 45-compartment
  model's thresholds are equal at all 25 delays and at all 100 delays of the
  larger job, and one run of that model takes 141–556 ms in MATLAB and
  4.09–19.9 ms in msoaxon over the eight inputs. These are new published
  numbers. The workflow no longer sets `MSOAXON_MODE`, which 1.x used to
  select the mode (#440).
- A `v*` tag attaches the five `msoaxon-core` wheels, the two source packages
  and msoaxon's own wheel to a draft release of the tag; a release candidate
  is marked as a pre-release. Uploads to PyPI are prepared, in two jobs that
  each wait for the maintainer's approval. They stay off until the repository
  variable `PUBLISH_PYPI` is `true` (#320).
- `scripts/check_published.py`, run nightly, checks the published tables against
  a native run of the scripts behind them (#318, #28).
- `msoaxon.NotAtRestWarning`: a `Multi` whose v0 is not -68 mV and whose
  membrane has no `rebalance_rest` does not start at rest. With the other
  settings at their defaults, the soma returns to about -68 mV within 5 ms,
  and from about -62 mV up the far axon fires without input. Other membrane
  settings can change both results: with `klt_to_leak="chord"` from -60 mV
  the soma is at -81.7 mV at 5 ms and no spike is fired, and for a membrane
  with `klt_to_leak` the warning names no resting voltage. The warning gives
  the cell to paste, and by itself changes no result (#412, #446). A search
  can now refuse a cell that is not at rest, and `peak_above_rest` of such a
  cell has another reference (#430, under "Fixed").
- `msoaxon.StimulusWarning`: a run whose stimulus gives no input, or another one
  than its arguments say, warns with the call to make instead: an EPSG that
  stops before or soon after it starts, a `Multi` ramp that starts before 5 ms,
  a `Two` `ramp2` that starts at another time than 5 ms, and a sine of `f = 0`.
  These are the MATLAB code's quirks, kept: the results do not change (#412).
- A `"sine"` so fast that it forces about a million solver steps or more warns
  before the run starts (`msoaxon.StimulusWarning`), with its frequency, the
  steps and the memory: 1e8 Hz for 5 ms take 2 million steps, 0.19 GB in a `Two` and 5 GB
  in a `Multi`. Nothing is refused, and no result changes (#449).
- The `msoaxon-core` packages carry the copyright and licence texts of the Rust
  code compiled into them (`THIRD-PARTY-LICENSES.txt`), and no longer hold
  folder names of the computer that built them (#421).
- `msoaxon.FiresWithoutInputError`: the error of a search on a cell that fires
  before its input starts can now be imported from `msoaxon`, so that a scan
  over many cells can catch exactly this. It is still a `ValueError` (#446).
- `initiation.initiation_fractions` takes `lead`, the look-back in ms from the
  last node's spike, as `initiation.spike_sites` does. Its default is the
  0.6 ms that was fixed before. In 30 comparisons at that default,
  `initiation_fractions` gave the same fractions as before. On
  `multi.with_axon(internode_length=150)` with the default input, the default
  `lead` gave 8 of the 25 spikes (32%) to the AIS, and `lead=1.5` gives all
  25. The 8 of 25 is an observed result: it is 0.0006 ms of `lead` from a
  change of that count on either side. `lead=0` is taken: the search then
  starts at the last node's rise and can extend 0.1 ms after it, and what it
  finds depends on the machine (with 400 µm internodes, 2 to 9 of the 25
  spikes on the five platforms tried) (#444).
- `msoaxon.ShortLeadWarning`: `initiation_fractions` issues it, once a call,
  when it finds a look-back that is too short (a longer one names another
  site for some spikes, or finds spikes that this one loses) or cut off (the
  window starts no earlier than 1.5 ms before the last node's spike, nor than
  halfway to the previous spike). Its text says which. The warning is a
  heuristic: it caught these two faults in many of the reads that were tested
  and missed them in others, so a read without the warning is not proof that
  the sites are right. Compare with a longer look-back (`lead=math.inf`, or
  twice the lead). Unchanged fractions do not establish that the sites are
  right: on the default cell with `freq=550` and `g_e=4e7`, 31 of 32 starts
  are in the AIS at `lead=0.9` and at `lead=math.inf`, without the warning,
  and readings with `reference=7`, `11` and `15` (compartment numbers, each
  at `lead` 0.6 and 1.0) give 32 of 32. Where the sites matter, compare with
  a nearer reference even if the fractions agree:
  [geometry](docs/geometry.md) gives the calls, and lists reads that stayed
  quiet although nearer references give another count. A call that was
  silent can now warn: on the default cell,
  `initiation_fractions(Multi(), freq=600, g_e=3e7)` gives 1 of 4 starts to
  the AIS, as before, and now the warning (`lead=1.0` gives 3 of 4, without
  it). `initiation.spike_sites` does not warn. A call in which a spike is
  named outside the AIS, or at the very start of its window, reads its run
  once more: the default call, which names 1 of its 25 spikes at node 1, took
  about 14% more CPU time in the case measured (#444).
- `msoaxon.SearchLimitWarning`: with `ceiling=math.inf`, if the guess ran and
  the solver failed on the way up before a spike, a threshold search also
  tries below the guess. If it then can report that it found no threshold, it
  returns `inf` with this warning, which names the last amplitude that ran on
  the way up and the next, which failed. A finite ceiling gives no warning
  (#429, under "Fixed").
- `somatic.rheobase_current` takes `ceiling=`, the largest step worth trying,
  as the other threshold searches do. The default is the 1e6 pA it always had,
  and gives the same results to the bit. With `events=` it is in the scale's
  units, and `ceiling=math.inf` works as for `coincident_threshold` (#550).
- A whole float is taken as a seed, as it was for `SynParams.random_in`:
  `seed=1396.0` is `seed=1396`, in every function with a `seed` or an `rng`,
  `batch` included. `0.5` and `True` are still refused (#550).
- Two comparisons with the literature in
  [the literature page](docs/literature.md) (#436). They are new published
  numbers; none that was published before changes.
  - Franken et al. 2015's pre-pulse experiment in their own protocol. The
    models disagree with the paper in size: after a pre-pulse of a 3 mV EPSP
    the main EPSG's threshold rises by 15.8 nS (1.0 ms) and 15.3 nS (0.75 ms)
    in the 45-compartment model, about 2.2 times their 7.2 and 6.6 nS. The
    50% spike probability criterion does not close the gap.
  - Myoga et al. 2014's inhibition at their 60 nS, in two tables that belong
    together. In the 45-compartment model with KLT, at this package's
    reversal (-80 mV), the window's centre moves by -70 µs with the IPSG
    lagging by 0.1 ms and by +32 µs with it leading by 0.6 ms, against their
    -73 and 41 µs. At their reversal (-90 mV) the same model overshoots: -94
    and +51 µs, about 29% and 24% beyond their best delays, and about 18%
    and 50% as changes from their 7 µs without inhibition. The
    two-compartment model gives other shifts.
  - `scripts/franken_prepulse.py` is new, and `scripts/inhibition_window.py`
    takes `--inh-reversal`, `--rel-tol` and `--delay-tol`; its defaults give
    the published 40 nS table, to the bit. The nightly check of the published
    numbers reads the new tables, and `tests/test_text_numbers.py` checks 24
    numbers of the text in the full test suite.

### Changed

- msoaxon now needs its compiled part, `msoaxon-core`, as an ordinary
  dependency at exactly msoaxon's version. It is no longer an extra.
  Without it, `import msoaxon` is an `ImportError` that names the one command
  that repairs it; 1.x warned and ran in exact mode. The extra `fast` is still
  accepted, so old install commands work, but it is empty (#321).
- The compiled package `msoaxon-fast` is now called `msoaxon-core`, and its
  module `msoaxon_fast` is `msoaxon_core`. In a checkout, `uv sync` swaps them.
  If you installed a wheel by hand, run `uv pip uninstall msoaxon-fast` and
  install the `msoaxon_core` wheel of the same release (#321).
- The functions take a cell: `Multi(...)` or `Two(...)` in place of `model`,
  `v0`, `node`, `mem` and `model_kw`. Their new names give the old names'
  numbers to the bit for a call with Python numbers or float64, but for the
  changes listed above (#323). The run options that went in `model_kw` are
  keyword `max_step=`, on every function that takes a cell (in `coincidence`,
  `somatic`, `measure`, `initiation` and `resonance`, scans included). `None`
  is the function's own default; a value that the cell's own keywords hold
  too is refused. `resonance.best_frequency(fn, cell, ...)` is the exception: it
  hands `kw={"max_step": ...}` on to the function it is given. None of them
  takes `stop_on_spike=` (see above); `msoaxon.run` and the models still do.
  `initiation_fractions` takes a `Multi` only.
- Error messages name the new functions, for example
  `passive_response needs a nonzero step amp`,
  `coincidence.coincident_threshold(...)` and `somatic.rheobase_current(...)`
  for a cell that fires with no input. `calibrated_gna2` says "the cell's
  params cannot set gNa2" where it said "model_kw cannot set gNa2". A keyword
  that `resonance`'s scans or `best_frequency` get twice is refused before a
  pool gets any work, with `best_frequency() got multiple values for keyword
  argument 'v0'` instead of `dict() got multiple values ...`. The warning
  about node 3 being the proximal AIS names the first line outside msoaxon, as
  `UnstableRestWarning` does (#323).
- Messages a new user can act on (#345). `FiresWithoutInputError` names the
  cell as code to paste (`somatic.rheobase_current(Multi(v0=-65.0, node=3,
  membrane={'soma_klt_scale': 0.0})): ...`) and says to add
  `rebalance_rest=True` to its membrane. An unknown keyword of `Multi`, `Two`,
  `membrane={...}`, `params={...}`, `msoaxon.run` and the functions that take
  a cell lists the valid keywords, the closest to the wrong one first; in a
  scan, the function it runs names the keyword. The error types and their
  order are as before. A refused `msoaxon-core` is reported once, whichever
  process.
- A membrane holds every density that a run uses, capacitance and leak
  included: `Membrane` has the fields `cap`, `g_kht`, `g_h`, `g_lk`, `v0` and
  `settings`. `membrane()` never changes the morphology: `mem.morph` is the one
  you gave. Building several settings takes one `membrane()` call (#322).
- The arrays of a morphology and a membrane are read-only copies, always
  float64 or int64, and `labels` is a tuple. Index arrays of any integer type,
  lists and numpy arrays of labels are taken (#322).
- `scripts/export_neuroml.py` also exports dendritic cells with `klt_to_leak`,
  `ih_density_scale`, `dendrite_kht_scale` or `soma_kht_density`, which it
  refused (#322).
- The scripts no longer take `--mode`; they run in native mode. No published
  number changes (#321).
- The sections "Fast mode" and "Native mode" are now "The Rust right-hand
  sides" and "The BDF integrator in Rust" ([the Rust engine](docs/rust.md));
  "Modes of 1.x" says what `exact`, `fast` and `native` were (#324).
- PYTHON.md's text is now eight pages of the website (`docs/port.md`,
  `models.md`, `rust.md`, `validation.md`, `literature.md`,
  `spike-and-resonance.md`, `events.md`, `geometry.md`), moved without a change
  to any number, table or sentence. PYTHON.md stays as a short page that links
  each old section and anchor to its new place (#324).
- The lowest versions msoaxon installs with are now numpy 2.0.0, scipy 1.13.0,
  matplotlib 3.9.0 and threadpoolctl 3.1.0; `pyproject.toml` named none before.
  A weekly CI run tests the newest and the lowest versions (#341).
- The API reference says which names and arguments keep their form until the
  next major version, and lists the builders `multi.membrane`,
  `multi.with_axon`, `multi.with_dendrites`, `two.get_params`,
  `synaptic.PairSource` and `synaptic.Inhibition` (#419).
- `measure.passive_response` says what `rin_steady` is: the resistance at the
  end of the 40 ms step, 15% to 20% above the steady value, since the h current
  takes about a second to settle. The name and the value stay (#412).
- `UnstableRestWarning` of a `Multi` judges only the channels that the run uses
  and names them, so a passive cell no longer warns of the full model's rest and
  a sodium-only one can (#414).
- The account of the literature was checked against the papers (#420). Two
  comparisons change: the model shows Myoga et al. 2014's shifts with their
  sign, at 60% to 70% of the size (the page had their lead and lag swapped), and
  the pre-pulse table cannot be compared with Franken et al. 2015. No result of
  the model changes.
- A release tag must be on `main`. Its files are built without a cache by tools
  of fixed versions, and hashed before any other program runs (#422). The newest
  release heading of this changelog must be the tag's version with the tag's day
  in UTC, and for a final release `CITATION.cff` must name that version and day
  too; otherwise nothing is released (#341).
- In the 45-compartment model, an input at an `input_node` other than 1 that
  does not enter as its arguments say now issues `msoaxon.StimulusWarning`
  with what really enters: a `"step"` always, and a `"ramp"`, `"ramp2"`,
  `"sine"`, `"Synaptic"` or `"SynapticPair"` when the compartment's area
  differs from the soma's. For a `"ramp"`, `"ramp2"` or `"sine"` the amplitude
  is scaled by that compartment's area over the soma's. For `"Synaptic"` and
  `"SynapticPair"`, `amp` is required but ignored: the same area factor
  applies to the conductance set by `SynParams.gE`. In the default morphology
  the factor is 1/422 at compartment 3 and 1/4220 at a node of Ranvier; the
  text gives the number to multiply by, and names `input_scaling="none"`
  (see "Added"). A `"step"` enters the soma. No result
  changes: this is `msoAxon.m`'s behaviour, kept. EPSGs, `Events` and every
  `Two` do not warn about the input site; the warnings about the timing of an
  input (#412,
  under "Added") still apply. The docstrings of `msoaxon.run` and
  `multi.mso_axon` and [the models page](docs/models.md) now say so, and that
  a `"sine"` is half-wave rectified in both models, with a mean of `amp`/π
  (#441).
- `msoaxon-core` is built with pyo3 0.30.1 and the `numpy` crate 0.30.0 (they
  were 0.25), so two security advisories against pyo3 (RUSTSEC-2026-0176 and
  -0177) no longer apply. The wheels are still `cp311-abi3`, the module still
  declares that it needs the GIL, and no result changes. A direct call of
  `msoaxon_core` with an argument of the wrong type still raises `TypeError`,
  with another text. For example, a float32 array where float64 is required
  gives "'ndarray' object is not an instance of 'ndarray'", with "while
  processing 'xs'" in the notes; the text no longer names the two types.
  `inspect.signature(msoaxon_core.Integrator)` now gives `()` where it raised
  `ValueError`; calling `Integrator()` still raises `TypeError` (#445).
- Building `msoaxon-core` from source needs maturin `>=1.9.4,<2` (the minimum
  was 1.5). pyo3's deprecated `extension-module` feature is no longer turned
  on for the wheels: on Unix, maturin keeps libpython out of the extension by
  itself from that version. The prebuilt wheels do not change in tags, files
  or linked libraries (#464).
- `msoaxon-core`'s locked crates no longer hold the four versions that their
  authors withdrew (`serde`, `serde_core` and `serde_derive` 1.0.229,
  `pin-project-lite` 0.2.17), and `serde_json` is 1.0.157; `uv.lock` has
  pillow 13.0.0. No result changes. A weekly job (`audit.yml`) checks both lock
  files for security advisories, and the Rust crates for withdrawn versions
  too; a red scheduled run opens an issue. Both parts are green. The Python
  part passes over six listed advisories in three packages that `uv.lock`
  cannot renew yet: two in docutils 0.22.4 (locked for Python 3.11 and 3.12
  only, where Sphinx needs `docutils<0.23`), three in soupsieve 2.10 (for
  Python below 3.11.5 only), and one in pillow 13.0.0, which has no repaired
  version yet. Docutils and soupsieve are for the documentation. Pillow also
  comes with Matplotlib, which msoaxon requires; msoaxon's wheel does not fix
  its version, so your own installation decides it.
  `.github/audit-ignores.toml` lists each advisory by its id, with the reason
  and a day to look again, 31 January 2027: after that day the job is red
  until the list is looked at. Any other advisory is red at once, also a new
  one in the same three packages, and so is a listed package whose locked
  version has changed. For pillow the job is red again as soon as a repaired
  version exists (#445, #473).
- A `Relative` criterion's reference spike follows the call. `Relative(f)` is
  a fraction of the spike of an EPSG pair at twice its 10 mV threshold. That
  pair is now the pair of the call itself; it was the plain pair with the
  call's `epsg_tau` and sites, whatever drove the cell (#428):
  - with `events=PairSource(...)`, the source's `tau`, `node` and `node2`;
  - with `dt_inh=` or `inh=`, that pair with the IPSG, so the spike the cell
    fires under the inhibition;
  - in `prepulse_coincident_thresholds`, the pair with each pre-pulse (the
    threshold with no pre-pulse keeps the plain pair's);
  - for `spiking_trials`' lists and a tuple of events, the pair read from
    their excitatory events; for `bilateral_spike_probability`,
    `fibre_window` and `itd_tuning`, one EPSG a side with the drive's `tau`,
    at its `nodes`;
  - an event source that is a function of your own cannot be read and keeps
    the call's pair. Where a call with `events=` also gives an `epsg_tau`
    other than the default, an `input_node` other than 1 or an `input_node2`,
    that setting is the call's. With `events=`, only the threshold and its
    curve take explicit sites, and only for a `Relative` criterion:
    `coincidence_window` and `spike_probability` refuse them, and all four
    refuse them for a criterion in mV.

  With the default time constants and sites, in the call and in its source,
  and no inhibition or pre-pulse nothing changes, to the bit, and no
  criterion in mV changes. Examples on
  `Multi()` with `Relative(0.5)`:
  `coincident_threshold(Multi(), 0.0, events=PairSource(tau=(0.2, 0.6)))` is
  37.051 nS (37.060 with the plain pair as the reference);
  `coincidence_window(Multi(), 0.03, dt_inh=-0.2, delay_tol=1e-3,
  rel_tol=1e-3)` is 198.857 µs wide (198.889);
  `prepulse_coincident_thresholds(Multi()).thresholds` are 66.874, 68.784 and
  58.022 nS (66.979, 68.932 and 58.125); and
  `coincident_threshold(Multi(), 0.0, events=PairSource(node=3))` is 3.4547 nS
  (6.9513). On `Two()`, `events=PairSource(node=2)` gives 6.2898 nS (6.3633).
  The first call with a given inhibition or pre-pulse measures its spike,
  which costs one search more. For another reference, give the criterion in
  mV: `spike_criterion()` turns a `Relative` one into mV for the pair you
  name. [The migration guide](docs/migration-2.0.md) has the rest.
- `map_tasks`, `batch` and every function with `workers`: `workers` must be a
  whole number of at least 1 (an int, or a float or NumPy number that is
  whole: `2.0` is 2), or None for all CPUs. `workers=0` and a negative whole
  number now raise a `ValueError` that says what to write. Without an
  executor, `0` previously selected the default worker count and a negative
  integer ran in the calling process: use `None` and `1`. With an executor,
  `workers` was ignored and is now checked. `1.5` and `-1.5` are refused
  with "workers must be a whole number" (#434). `"2"` and `True` are
  refused as no plain number (#431).
- `scripts/random_sweep.py` prints one line for the `NotAtRestWarning`s of
  the cells it draws away from their rest, with the number of distinct
  warnings and the first text. Every other warning is shown as before (#440).
- `scripts/planted_faults.py` (new, run by hand): plants one small fault at a
  time in a copy of the code and says whether a test notices. Its 53 faults
  are in `scripts/planted_faults.toml` (#440).
- CI: dropped jobs are started again six times at most (it was three), and
  only if the run has not moved on (#440). A restart that GitHub refuses
  because the run has moved on is no longer a failure, and a push that
  arrives during a restart is reported, as is a branch that cannot be read
  after it (#341). The nightly report closes its
  issue with a comment when a green run reports and the newest run of the
  same workflow and branch is green (#440). The check of test durations
  names every test whose best time is over 20 s and at most 30 s, as a
  warning and without failing, so a test is seen before it reaches the limit
  of 30 s; the limit itself is as before (#341).
- The migration guide's opening now says, as this changelog does, that a
  threshold search of a cell with changed settings can end on another value
  inside its `rel_tol` than 1.14.0's did (#449).
- Tests: `BELOW_STEPS` is now in the list that holds Rust's constants against
  Python's, with a test that only Rust's own constants are outside it;
  `itd_tuning` has a value test with a curve that is not zero (#449).
- Tests: the record of what each call with a changed membrane or morphology
  ends in now holds with the oldest NumPy and SciPy that msoaxon takes too,
  which end 82 of its 24,327 calls in another way (#502).
- Tests: three engine tests catch the three deliberate faults that no test had
  noticed: a search's runs that ignore `max_step`, a trial that stops as settled
  at the whole criterion, and a pair's peak without the time before the input
  (#488).
- Unusual inputs that ran before are refused now, each before any run
  (#431). [The notes on the port](docs/port.md) have the whole rule, and
  [the migration guide](docs/migration-2.0.md) says what to write instead.
  - `Multi(v0=...)` and `Two(v0=...)` take a `v0` from -150 to 50 mV, both
    ends included. Outside it, or not finite, is a `ValueError` when the
    cell is made; `Multi(v0=60.0)` and `Multi(v0=-1e6)` made a cell before.
    `multi.mso_axon` and `two.two_cpt` refuse `v0=60.0` in the same words.
  - `stop_on_spike` must be above 0 in `msoaxon.run`, for both models. With
    0, a run of a `Two` ended at 0 ms, before its input. The message says to
    give a positive criterion, such as 10. `inf` is still taken.
  - `prepulse_coincident_thresholds(Two(), g_pre=-1.0)` is a `ValueError`,
    "g_pre must be >= 0"; it returned thresholds.
  - **Only plain numbers are taken.** Where a number or numbers are
    expected, msoaxon takes a Python `int` or `float`, a NumPy integer or
    floating scalar, a NumPy array (`numpy.ndarray` itself) of a whole or
    real dtype, and a list or a tuple of these. Msoaxon's own named tuples
    holding numbers and `synaptic.DefaultTEnd` are taken too. Anything
    else is a
    `msoaxon._checks.NotPlainError`, which is a `TypeError` and also a
    `ValueError`. It names the argument and the function and, for most
    kinds, says what to write: "delays must be a number, or a list, a tuple
    or an array of numbers, got range(0, 3): range is not taken. Pass
    list(...) of it (delays of coincident_threshold_curve())". `True` and
    `False`, NumPy's too, and an array of bools give a plain `TypeError`
    that is no `ValueError`: "node must be a number, not a bool, got True
    (node of Multi())". Refused are a `range`, a generator, an iterator, a
    set, a dict and its views, a `deque`, a `UserList`, a memoryview, an
    `array.array`, a sequence class of your own, an object that only has
    `__float__`, `__index__` or `__array__`, a pandas Series (it ran as
    `delays` in 1.14.0), a `Fraction`, a `Decimal`, a
    complex number, text and bytes, a date or a time span, an object of a
    class derived from `list`, `tuple`, `int` or `float` (a named tuple of
    your own, an `IntEnum`), a masked array, a record array, a matrix, and
    an array of objects, complex numbers, dates, text or records. `None`
    inside a list
    of numbers is refused too: write `float("nan")` where a `nan` is a
    documented marker. Some of these ran before: `delays=range(3)`, a
    `Fraction` as a delay, and `criterion=True`, which was 1 mV.
    `measure.soma_voltage` no longer takes `t0=False` as 0.
  - The numbers in an object of msoaxon's own input classes (`Event`,
    `Inhibition`, `Relative`, `PairSource`, `Fixed`, `SynParams`) follow
    the same rule. `Event(1.0, g=True)` is refused when it is made. A field
    set after the object was made is refused by the function that is given
    the object, by name: "criterion.fraction must be a number, got
    Fraction(1, 2): ... (criterion.fraction of spike_criterion())",
    "events[0].g must be a number, ... (events[0].g of
    coincident_threshold())". That is for objects of exactly these
    classes. Fields of a class of your own are read as in 1.x, without a
    check for plain numbers at entry. A value can still be refused when
    passed on to a function or used to make an object of msoaxon's own.
    With `class MyEvent(Event)`,
    `coincident_threshold(Two(), 0.0, events=(MyEvent(5.0, 2,
    Fraction(30)),))` still returns a threshold. To have such
    an object checked, convert it: `Event.of(obj)` (#493).
  - A limit, in `docs/port.md`: in a few places the text of a refusal can
    still run code of the caller's, such as the `repr()` of a value (issue
    #486).
  - **`syn` and `inh`.** For the built-in kinds listed in the port notes,
    only `None` selects the default. An object of your own class that says
    it is false can still select the default, as in 1.x. `0`, `""`,
    `False`, `[]` and `{}` ran a default before: `msoaxon.run(...,
    syn=0)` ran as with no `syn`, and `coincidence_window(Two(), 0.03,
    inh=0)` gave the result of `inh=synaptic.Inhibition()`, not that of no
    inhibition. They are a `TypeError` now: "syn must be a SynParams, got 0.
    Pass synaptic.SynParams(...) (syn of msoaxon.run())", "inh must be an
    Inhibition, got 0. Pass synaptic.Inhibition(...) (inh of
    coincidence_window())". Refused by name are the kinds of Python's and
    NumPy's own that `docs/port.md` lists (among them a number, text, a
    list, a dict, a `deque`, a generator and a built-in function) and an
    object of one of msoaxon's six input classes in the wrong role: a
    `SynParams` as `inh`, an `Event` as `syn`. A `SynParams` as `inh`
    failed before too, with "'SynParams' object has no attribute 'dt'".
    Any other object is not refused by name: `syn=iter([1.0])` fails with
    Python's `AttributeError` for the field that is missing. The refusal by
    name is for the arguments `syn` and `inh`: `synaptic.synaptic(0)` and a
    `PairSource(inh=0)` that is called fail as in 1.x, with Python's
    `AttributeError`.
  - `Multi(morph=0)` is a `TypeError` when the cell is made; it ran the
    default morphology.
  - `coincidence_window` and `coincidence_window_edges` refuse a `margin`
    below `rel_tol` when they search for the threshold themselves: the
    input would be inside that threshold's own tolerance. The message names
    both numbers. With `threshold=` given to `coincidence_window`, a
    margin below `rel_tol` is taken as before.
  - `measure.passive_response` needs `n_grid >= 400` (`measure.MIN_GRID`);
    it took 2.
  - `initiation.spike_sites` checks the number of columns against
    `morph.n`. For 45 compartments it takes 45, 315, 360 or 405 columns,
    and also accepts one column broadcast across the array. Equal widths
    cannot establish which morphology the run used.
  - Arrays of one or more dimensions for `t_end`, `max_step` or a cell's
    `tol` now raise `ValueError` naming the argument. Zero-dimensional
    numeric arrays still run. `t_end=None`, `v0=None` and `max_step=None`
    for a `Two` now raise a named `ValueError` where they raised
    `TypeError`.
  - `batch(..., seed=-1)` says "seed must be >= 0, got -1 (seed of
    batch())"; it said "expected non-negative integer". A seed that is a
    float is a `TypeError` that names the argument and what `batch` takes;
    it was NumPy's, about `SeedSequence`.
  - `nan` and `inf` are a `ValueError` in more places: in `current_event`,
    `epsc_train`, `ipsg`, `event_syn`, a `PairSource` or a `Fixed` that is
    called, `synaptic.synaptic`, `interp_g`, `epsg_inv_peak`, `epsg_unitary`,
    `epsg_near` and `epsg_floor`; for an infinite number of workers in `batch`
    and `process_pool`; and for a `chunksize` of `map_tasks` that is not finite.
    `PairSource` checks delay and amplitude. `Fixed` checks amplitude and
    ignores delay. The sweep helpers require finite `i` and `epsg_pair_dt`.
    `initial_state` requires finite `v0`, `matlab_round` finite `x` and
    `digits`, and `soma_voltage` finite soma samples. In 1.14.0,
    `current_event(nan, 1.0)`, `epsg_unitary(nan)` and `PairSource()(nan, 1.0)`
    returned a result with the `nan` in it; `sweep_setting("EPSGpair", 2,
    nan)[0]`, `sweep_x("EPSGpair", 2, nan)`, `multi.initial_state(multi.LUMPED,
    multi.membrane(-68.0), nan)[0]` and `matlab_round(1.1, -inf)` gave `nan`;
    and `soma_voltage` gave a grid with `nan` for a state with `nan` soma
    samples. Documented markers are kept: `inf` as `stop_on_spike`, as `ceiling`
    and as the `t_end` of `event_syn`, and a `nan` `threshold` given to
    `coincidence_window`, which gives a `nan` window.
  - A list that holds itself is a `ValueError` that names the argument:
    "delays must not contain itself, nor be nested more than 64 deep
    (delays of coincident_threshold_curve())". For `delays` it was NumPy's
    error about an inhomogeneous shape.
- The fields of a `multi.Membrane` and of a `multi.Morphology` are checked as
  plain values (#487): when the object is made (by the class,
  `dataclasses.replace`, `multi.membrane()`, `with_dendrites()` or
  `with_axon()`), and again by every public function that is given one, because
  a field can be set on the object afterwards. A plain value gives the result
  it gave, to the bit. [The notes on the port](docs/port.md) have the whole
  rule.
  - A number field (`rate`, `ih_rate`, `v0`, `na_act_vhalf`, `na_act_k`,
    `ih_vhalf`, and `n` of a morphology) must be one plain number, as must
    each number in `fits` and `reversals`. `dataclasses.replace(mem,
    rate="2")`, a `Fraction`, a `Decimal`, a complex number, an object with
    `__float__`, `True` and a masked value ran before; they are a `TypeError`
    that names the field and the class: "rate must be a number, got '2': text
    is not taken. Pass float(...) of it (rate of Membrane())". `None`, a list,
    a tuple and an array of one number are refused too, and an `n` that is not
    whole.
  - An array field must be a `numpy.ndarray` itself, or a list or a tuple of
    plain numbers. A masked array, an array of a class derived from
    `numpy.ndarray`, a generator, text, and a list that holds `True` or a
    `Fraction` are refused, and so is a `jac` that is no scipy sparse array or
    matrix and no plain array or list. The rule for the dtype (#322, above)
    now also holds for an array set on the object after it was made. `None` is
    taken only where it is the field's default.
  - `reversals` and `y0_gates` must be a tuple, a list or a `numpy.ndarray`
    itself. An array of reversals has one element per entry along its first
    axis. The parts of a scipy `csc_array` given as `jac` must fit together;
    one that did not could run where the run did not use it.
  - A list or a tuple nested more than 64 deep in a field is a `ValueError`
    that names the field.
  - Where a membrane or a morphology is expected (`mem=` and `morph=` of
    `multi.mso_axon`, `mem=` of `msoaxon.run` with a `Multi`, `morph=` of
    `multi.membrane`, `initiation.spike_sites` and
    `initiation.site_fractions`), only `None` is the default. `""`, `0`,
    `False`, an empty list, tuple or dict and an array ran the default cell
    before, or failed without the argument's name; they are a `TypeError`:
    "morph must be a Morphology, got ''. Pass multi.LUMPED, or None for the
    default (morph of membrane())".
  - An object of a class of your own, derived from `Membrane` or
    `Morphology`, is outside this and is used as in 1.x.
- A pair delay that puts an EPSG outside the run (0 to 20 ms) is a
  `ValueError` before any run (#459). It was taken without a word, or refused
  only after some runs.
  - A plain pair's delay is from -5 to below 15 ms in `coincident_threshold`,
    `coincident_threshold_curve`, `spike_probability` and `calibrated_gna2`.
    From 15 ms on the answer was that of one EPSG.
  - `coincidence_window` refuses a `max_delay` of 15 ms or more for a plain
    pair (#551). It tried that delay, with the second EPSG at or after the end
    of the run.
  - The events of a `synaptic.PairSource`, also of the pair that `dt_inh=` or
    `inh=` makes in `spike_probability`, are checked at every delay before the
    first run. `spike_probability` moved an onset before the run to 0 ms. It
    still does so where its jitter put the onset there, and for events from a
    function of your own, a class derived from `PairSource`, a tuple of events
    or, for the IPSG alone, an `Inhibition` of a class of your own.
  - `threshold.halving_threshold("EPSGpair", ...)` refuses an `epsg_pair_dt`
    whose last point leaves the run.

  No published number uses such a delay.
- `Multi(...)` and `Two(...)` refuse, where the cell is made, what no run takes
  (#438): a `node` outside the model's range (1 to 45 for a `Multi`, to 46 on a
  morphology with a hillock; 2 to 45 for a `Two`), an unknown `model_type` (for
  a `Multi` also `'Active-sodium'`, a spelling that only the two-compartment
  model takes) and a `tol` that is not one finite number above 0. Such a cell
  was made before and refused at its first use. The `ValueError` has the same
  text and ends in the cell's name: "node must be 1..45 (1-indexed), got 46
  (node of Multi())". `dataclasses.replace` checks the same way. A cell out of
  a pickle, one changed with `object.__setattr__` and one of a class of your
  own are still refused at their use, and the ranges of the values in
  `membrane` and `params` are still checked there. The error for an unknown `model_type` of a
  `Multi`, or of `multi.mso_axon`, lists only the types that a `Multi` takes,
  and `'Active-sodium'` there is answered with "did you mean 'active-sodium'?".
  No result changes.
- A `Two` with axonal Na at another `node` than 3 or 5 is refused where it is
  used, unless its `params` give `gNa2` (#438). `TwoCpt.m` calibrated the axonal Na conductance
  for those two nodes only and gives every other node 140 nS: such a cell ran
  with that value without a word. The `ValueError` names both ways on. For the
  old result, write `Two(node=7, params={"gNa2": 140.0})`. To calibrate it, use
  `coincidence.calibrated_gna2(Two(node=7), target)`, which still takes the
  cell without a `gNa2`. The types with axonal Na are `"active-full"` and
  `"Active-sodium"`; a cell of any other `model_type`, such as
  `Two(model_type="active-H", node=9)`, does not use the value and runs without
  it, as in 1.x.
  `scripts/coincidence_window.py` has an option `--gna2` for it. `two.two_cpt`
  and `two.get_params` are as they were. No result changes.
- `coincidence.coincident_threshold` raises a `ValueError` where it returned
  `inf` although the axon of a `Multi` that can fire met the spike criterion at
  another compartment than the cell's `node` (#506). An example is
  `coincident_threshold(Multi(), 0.0, input_node=4)`, whose spike test reads
  compartment 3. The message names the compartments. Give the cell a `node`
  beyond the input, or a lower `criterion`. An input at the soma can raise it
  too, where only compartments beyond the `node` answer. `inf` stays where no
  compartment met the criterion, for a cell with no sodium current, which cannot
  fire, and for a `ceiling` below 1e-300, with which the search makes no run.
  The curve, `lowest_threshold`, the windows and the other searches still give
  an `inf` threshold. No finite answer changes.
- `initiation.Fractions`, the result of `site_fractions` and
  `initiation_fractions`, is a named tuple like msoaxon's other results; it was
  a frozen dataclass (#438). Its fields, their order and `distal` are unchanged.
  It now unpacks, and has `_replace`, `_asdict` and equality with a tuple.
  `dataclasses.replace`, `asdict` and `fields` no longer work on it, and a
  pickle of a `Fractions` made by 1.x does not load. In `msoaxon.batch` a row of
  `initiation_fractions` has the five fields as columns, where the whole result
  was under `value`. `initiation.Spike` stays a frozen dataclass.
- `somatic.ap_amplitude` always returns a `SpikeAmplitude` (#438). For a step
  that does not fire it returned `None`; now every number in the result is
  `nan`. For a spike without a distinct inflection `amplitude`, `t_inflection`
  and `v_inflection` were `None`; now they are `nan`. A new last field, `fired`,
  says whether the step fired. **Old checks raise nothing:** `r is None` is
  never true now, so write `not r.fired`, and `not r.distinct` for `r.amplitude
  is None`; `if r:` is true for every step, so write `if r.fired:`. Unpacking
  into seven names is a `ValueError`. In `msoaxon.batch` a step that does not
  fire gives the same columns as any other, not `{"value": None}`. No number of
  a step that fires changes.
- One table in [the notes on the port](docs/port.md), "When there is no
  result", says what each function returns then: `inf` for a threshold that was
  not found, `nan` for a derived number (#438). It also has the one search that
  raises, `coincident_threshold` where the axon fired elsewhere (#506).
- `resonance.soma_impedance`, and so `subthreshold_resonance_scan`, reads the
  voltage between the solver's steps by a cubic spline; it was a linear read
  (#518). With the default step that read was 0.04 to 0.09% low, by an amount
  that changed with where the steps fall, which differs in the last bit between
  platforms: |Z| could differ by several parts in 10,000 and `f_res` by about 1
  Hz. **The numbers move:** |Z| rises by about 0.07%, or less with a small
  `max_step`. `f_res` of the default scans moves by up to about 0.6 Hz, up or
  down, because the old value depended on the platform: for `Multi()` it falls
  by 0.6 Hz on Windows and rises by 0.5 Hz on macOS. Q moves by at most 0.03%
  there. A change in the last bits of `v0` now moves |Z| by at most 2.8 parts
  in 100,000 (in the cases tried). The digits in the resonance table are the
  same. The solver's steps, the spikes and the thresholds do not change.

### Fixed

- A search with a tolerance below the spacing of floats, such as
  `rel_tol=1e-20`, ends with the closest value there is; it ran for ever. No
  result of a search that ended moves (#337).
- Ctrl-C stops a call within about 0.1 s and raises `KeyboardInterrupt`; it
  waited until the call had ended. In a terminal this also holds for calls with
  `workers` above 1 (well within 1 s): the tasks still queued end without
  running. An interrupt of the script alone, such as Jupyter's button, lets the
  tasks that the workers already have finish. Results are unchanged to the bit
  (#349).
- Native mode no longer stops with "Step size is too small" when a voltage far
  outside anything physiological (about +4.9 V or -5.7 V) meets an overflow in
  the Jacobian. Runs that finished before are unchanged to the bit (#339).
- Searches no longer stop a silent run early, which could miss a late spike
  near an unstable rest (#363, see above). A pair threshold or window of two
  compartments takes about a quarter more solver steps, a rheobase of 45
  compartments 13 to 14% more.
- Calculations in several threads (`executor=ThreadPoolExecutor(...)`): a full
  cache no longer raises `KeyError`, and `calibrated_gna2` no longer hides other
  threads' `UnstableRestWarning` or leaves a warning filter behind (#373).
- The default number of worker processes: on Windows with more than 61 logical
  CPUs a call with more than 61 tasks no longer fails, and on Linux a cluster
  job uses only the CPUs it was given (#371).
- A script without `if __name__ == "__main__":` that uses worker processes ends
  in one error that names this as the usual cause, also when the pool breaks
  while a worker starts. The quickstart explains it (#422).
- `threshold_curve_width` and `spike_sites` read a field of a packed NumPy
  record array right. They gave a width of -3e231 ms for 3 ms, or missed a spike
  (#417).
- A run that does not fit in memory raises `MemoryError`; it ended the Python
  process (#417).
- `multi.jac_sparsity` returns a copy: changing it changed later cells (#417).
- `batch` keeps a result whole under `value` when one of its fields has a name
  of the row's own, such as `seed`; and editing a list of settings no longer
  rewrites finished rows (#417).
- `import msoaxon` also checks the version that the loaded `msoaxon-core` was
  built as, and says to restart Python after an update (#417).
- Runs shorter than 1e-9 ms are stepped to their end (#418).
- `site_fractions` and `initiation_fractions` work for a morphology with fewer
  than two compartments labelled "node" (#419).
- `scripts/combine_all.py`: `ModelComparison2` and `Multigraph` name the node
  that was run (they always said node 3), `TwoCompartment` draws the
  two-compartment run (it drew the other model), and `--replot` keeps a short
  pulse. `--replot` puts figures right whose JSON was saved before (#419).
- A figure's JSON no longer gives the git tag of your own project as msoaxon's
  version (#422).
- `coincidence.lowest_threshold` of a plain pair with a wide `span` returned a
  side dip of the threshold curve, or a point on its flat part, and not the
  minimum: `lowest_threshold(Two(), span=3.0)` gave 84.1 nS at 2.35 ms, where
  the threshold at delay 0 is 47.76 nS. Even `span=2.1` gave 95.5 nS, on the
  flat part. Where the threshold at delay 0 is finite, the plain pair is now
  checked on a grid of delays, as a source with inhibition or a pre-pulse
  already was; the grid is never coarser than 0.05 ms (it was 21 delays whatever
  the span); and the result is never above the threshold at delay 0. A dip
  narrower than the grid's spacing can still be missed. For `Two()` and
  `Multi()` the default `span=0.5` gives the same result as before, to the bit,
  with 21 more runs (for `Multi()` about 0.14 s of 0.61 s on the computer used).
  Other cells can give a lower threshold even at the default span:
  `Multi(node=2)` gives 53.18964 nS at delay 0, where it gave 53.18978 nS at
  0.00004 ms. A wider span can do so for the default cells too (`Multi()` with
  `span=1.0`: 48.007833 nS, was 48.007851). `coincidence_window` takes its
  reference threshold from this search when it is given `events`, `dt_inh` or
  `inh`, and `coincidence_window_edges` when it is given `events` and no
  `reference`, so with a `PairSource` without inhibition or a pre-pulse they
  change with it: `coincidence_window(Multi(node=2), 0.03,
  events=synaptic.PairSource())` is 0.191271 ms, was 0.191279 ms.
  `coincidence_window` without any of the three does not use this search. A
  source with inhibition or a pre-pulse is searched as before at the default
  span; with a span above 0.5 ms it is checked at more delays than before
  (#442).
- A plain EPSG pair with a delay below -5 ms started its second EPSG before the
  start of the run, and the result was returned without a word.
  `coincident_threshold`, `coincident_threshold_curve`, `spike_probability`
  and `calibrated_gna2` now raise `ValueError` for such a delay, and
  `lowest_threshold` without `events` for a `span` above 5 ms. A delay of
  exactly -5 ms is taken. The threshold searches with
  `events=synaptic.PairSource()` already refused an onset before the run. For
  delays of 15 ms and more, and for the events of `spike_probability`, see
  #459 under "Changed" (#442).
- Messages that misled (#446):
  - A search or a spike test on `Multi(node=1)` raises a `ValueError` that says
    why: its spike test would compare the soma with itself. Before, the
    ordinary pair threshold and the rheobase returned `inf`, and
    `ap_amplitude` returned None, without a word.
    `msoaxon.run` and the measures that test no spike still take such a cell.
  - `multi.membrane(v0, rebalance_rest=...)` refuses a value that is not
    `True` or `False`, and so does a run or a search of a `Multi` with that
    setting; `Multi(membrane={"rebalance_rest": "False"})` alone is still
    built. Before, the text `"False"` rebalanced the cell.
  - `NotAtRestWarning` no longer says that a membrane with `klt_to_leak` goes
    back to about -68 mV: with `"chord"` from -60 mV the soma is at -81.7 mV
    at 5 ms. For such a membrane it names the starting voltage and no resting
    voltage.
  - The error for setting `constants.SA` or `constants.SA_CM` no longer
    recommends `dataclasses.replace(m, sa=...)`, which is not the same model,
    as the migration guide says.
  - `msoaxon.run(cell, ..., model_kw=...)`, and `v0=`, `node=` and `model=`,
    name what replaces the keyword. `msoaxon.run` still takes `mem=` for a
    `Multi`, and `NotAtRestWarning` now goes by that membrane: a run of
    `Multi(v0=-60.0)` with a membrane rebalanced at -60 mV warned and no
    longer does.
  - The error for a cell that fires with no input, from the `coincidence`
    functions: where it shows a call as code to paste, that call included
    `stim=`, a keyword that 2.0 removed, so it failed when pasted, and it
    named `coincident_threshold` whichever function was called. It now
    shows the search that failed, with the settings needed to repeat it: no
    `stim=`, the arguments that are not at their defaults, and `max_step`
    after the cell. A curve shows the one delay that failed, and with a
    `Relative` criterion the call can be `axon_spike_height`, the search that
    measures the spike first. Replace the parts in angle brackets, such as
    `<a PairSource>`, `<a float32>` or `<a float16>`.
- `coincidence.spike_probability` with `input_node2` at another site than
  `input_node`, and without `dt_inh`, `inh` or `events`, always put the earlier
  EPSG at `input_node`. A negative delay therefore put the EPSGs at the wrong
  sites, and near delay 0 the jitter exchanged the two sites in about half of
  the trials. Each EPSG now stays at its own site, as with
  `events=synaptic.PairSource(node=..., node2=...)`: for
  `Multi(morph=multi.with_dendrites())` with sites 50 and 51 at 65 nS and no
  noise, delays of -0.2 and +0.2 ms give 0 and 1 (the thresholds there are
  72.7 and 57.9 nS), where both gave 1. Every call with two different sites
  and without `events`, `dt_inh` or `inh` is computed this way, so any of them
  can change:
  - Sites that are not mirror images of each other: results can change at
    negative delays and at delays within the jitter of 0.
  - Mirror-image sites, such as the two dendrites' matching compartments,
    with delays given as Python floats or float64: it is the same cell seen in
    a mirror, so the results are equal, except for a trial within rounding of
    its threshold (about 1e-10 nS in the cases measured), which can fall the
    other way. With delay -0.2 ms, one trial and no noise, sites 46 and 51 at
    52.98955833560825 nS gave 1 and now give 0.
  - A float32 or float16 delay with two different sites is computed in double
    precision. Before, the second onset was rounded to the delay's type. This
    can change results at positive delays too, also at mirror-image sites:
    with a delay of `np.float16(0.2)` ms at sites 46 and 51, one trial and no
    noise, 52.95 nS gave 1 and now gives 0.

  This fix alone leaves calls with one site, with `input_node2` equal to
  `input_node`, or with `events`, `dt_inh` or `inh` the same to the bit. All
  of these compare native mode before and after the fix; a change from 1.x's
  exact mode can move a threshold further. No published number uses a call
  with two different sites (#443).
- A threshold search with `ceiling=math.inf` on a cell that cannot fire
  stopped with the solver's `RuntimeError`: nothing spikes, so the search
  stepped its amplitude up until the solver failed. Now, with
  `ceiling=math.inf`, if the guess ran and the solver failed on the way up
  before a spike, the search also tries below the guess. A search with a
  `Relative` criterion can try above it again. A threshold found is
  returned, without a warning, unless another run failed during these
  further tries, which raises the solver's error. Otherwise, if the search
  can report that it found no threshold, it returns `inf` with the new
  `msoaxon.SearchLimitWarning`. The warning names the last amplitude that ran
  on the way up and the next, which failed:
  `coincident_threshold(Two(model_type="active-H", node=9), 0.0,
  ceiling=math.inf)` gives `inf` and says, on
  Windows and Linux, "the largest
  that ran there was 1759218604441600.0 nS: at the next,
  3518437208883200.0 nS, the solver failed". Where the solver fails depends
  on the platform's arithmetic (about 1e12 nS on a Mac with an Intel
  processor). `inf` there means "no spike at the amplitudes that ran", not
  "none at any amplitude". For the sine and EPSG-train thresholds it means
  that no range of amplitudes at least 0.1% wide fired among those that ran:
  single amplitudes may have fired. This holds for the searches that take
  `ceiling`, in both models: `coincidence.coincident_threshold`,
  `resonance.sine_threshold_current`,
  `resonance.epsg_train_threshold_conductance` and, through their keywords,
  the two resonance scans. The new search runs only after a solver error.
  The solver's `RuntimeError` is still raised where the run at the
  guess itself fails and where something spikes next to a failed run. A
  finite ceiling gives no warning: `ceiling=1e5` here returns `inf`, and a
  failure of the solver at an amplitude that the search tries still raises
  (#429), as with `ceiling=1e300` and, on Windows, with `ceiling=2.5e13`,
  which is below the largest amplitude that ran with no ceiling. The message
  of that `RuntimeError` now names the amplitude that failed and advises a
  ceiling below it; so do the errors of the searches whose range is fixed
  (`lowest_threshold`, the curves and windows) and of
  `halving_threshold`, each with the advice that fits it (#477).
- Every threshold search now makes one run with no input, whatever its guess
  (a function that makes several searches, as a curve over delays, makes one
  in each. Only the minimisation over the delay, in `lowest_threshold` and the
  windows that use it, does not repeat it at a delay, the same to the bit,
  where it was silent. The reference spike of a `Relative` criterion has a
  search of its own).
  It made that run only when a run fired, so a cell that fires with no input
  after the input's start could be refused from one guess and searched from
  another. It now raises `FiresWithoutInputError` from every guess, also where
  the search returned `inf`; `halving_threshold` raises it too. No other
  result changes. A search takes one run more where nothing fired at the
  guess, and an event source of your own is then called at amplitude 0 as
  well (#477).
- Sine and EPSG-train thresholds (`resonance`) could pass over a firing range
  just below the value they gave, and so be too high, by up to 0.37% in rare
  cases (1 of 295 random searches). They now look at every step of 0.08% in
  the 0.32% below: `sine_threshold_current(Multi(node=4,
  membrane={"rebalance_rest": True}), 314.4, dur=38.3)` is 3808.2 pA, not
  3819.0. Such a search takes about 8% more runs, at worst 1.8 times as many.
  No published number moves (#557).
- A search on a `Multi` is refused when, before the input, a compartment
  rises by more than the criterion both from its own starting voltage and
  relative to the soma. A `Multi` with another v0 than -68 mV and no
  `rebalance_rest` is not at rest, and with the
  other settings at their defaults its start fires a spike in the far axon
  from a v0 of about -62 mV up. The check for "fires with no input" looked
  only at the cell's `node`, where that spike is about 5 mV high, so
  `coincident_threshold(Multi(v0=-60.0), 0.0)` returned 46.748 nS for the
  cell as the spike left it. The check now reads every compartment of the
  45-compartment model before the input starts, by the rule above, and the
  searches (thresholds, curves, windows, `lowest_threshold`,
  `rheobase_current`, the train thresholds, the halving search) raise
  `FiresWithoutInputError`, which names the compartment and what was
  measured. `coincidence_window` with a given
  `threshold` checks it too. This is a criterion on voltages, not a test for
  a spike: it also refuses a cell in which a compartment drifts up so with no
  spike. The rise relative to the soma must also exceed the criterion before
  the input. With the default settings
  `coincident_threshold(Multi(v0=-80.0), 0.0)` is searched, while the -60 mV
  call is refused. With `criterion=120.0` the -60 mV call returns `inf`.
  Cells that do not cross it are searched as before, for
  example `Multi(v0=-63.0)` and `Multi(v0=-60.0, membrane={"klt_to_leak":
  "chord"})`. A cell built at rest settles a little at its start, and a
  criterion below that is refused: 0.04 mV for the default cell (#430).
- `somatic.ap_amplitude(...).peak_above_rest` of a `Multi` that does not start
  at rest is measured from the soma's voltage just before the step, not from
  v0, which the soma has left by then:
  `ap_amplitude(Multi(v0=-55.0), 6000.0).peak_above_rest` is 33.329 mV (was
  20.347), and for `Multi(v0=-75.0)` 34.236 mV (was 41.045). Where the cell
  starts at rest (every `Two`; a `Multi` at -68 mV or with `rebalance_rest`)
  it is still the peak above v0, to the bit: the default cell's stays
  33.766 mV. The other fields do not change. In a sweep over v0 the value so
  jumps at -68 mV, where the reference changes: by 0.13 mV for the default
  cell (#430).
- The cache of runs before the stimulus is limited to 256 MiB as well as to
  64 runs: those used longest ago are dropped first, and a single run larger
  than that is not kept. With a late input and a small `max_step` it could
  hold gigabytes. With 20 `Multi` cells, input at 500 ms and `max_step=0.01`,
  the process used 2.6 GB. No result changes (#432).
- `msoaxon_core`, called directly, refuses bad input with a `ValueError` where
  it panicked, ran without end or took the value in silence: for example a
  table that starts with NaN, an end time or edge that is not finite, a
  negative, NaN or infinite `rtol` or `atol`, a `max_step` below 0 or NaN, a
  NaN spike criterion, and an event onset that is not finite. It raises
  `MemoryError`, not a panic or the end of the process, for a sequence,
  table, key or state too large for memory, and so does
  `initiation.spike_sites` where memory runs out while it copies the trace or
  reads its spikes. A model with more compartments than memory holds can
  still end the process in the solver's own matrices. Calls through msoaxon's
  own functions are unchanged (#435).
- `coincidence.axon_spike_height`, and a `Relative` criterion that measures it,
  say which compartments fired where the axon of a `Multi` fired but not at the
  cell's `node`, as with `input_node=4`. The message said that no EPSG pair
  spikes. It is a `ValueError` as before (#550).
- `msoaxon.batch(resonance.subthreshold_resonance_scan, ...,
  stop_on_spike=...)` is refused with a `TypeError` before the first run, not
  in each row (#550).
- More error messages print the call that was made, as code to paste (#460):
  - "no EPSG pair up to the ceiling spikes" (`axon_spike_height`, and a
    `Relative` criterion whose reference is the plain pair): for a plain
    reference pair, the message showed `max_step` among the `Two`'s `params`,
    which refuse it, and the removed keyword `stim`. It now reads, for
    example,
    `coincidence.axon_spike_height(Two(v0=-45.0, node=3), max_step=0.01)`.
  - `somatic.rheobase_current`'s message of a cell that fires with no input
    left out `max_step`, `criterion`, `rel_tol` and `guess`, so the pasted
    call could succeed, and showed events as `events=True`.
  - With a `Relative` criterion whose reference is measured through events and
    does not spike, `coincidence_window`, `spiking_trials`,
    `bilateral_spike_probability`, `fibre_window` and `itd_tuning` named a
    `coincident_threshold` in place of their own call.
  - The message of one delay of `coincident_threshold_curve` now says that
    it shows that delay alone.

  Only the texts of these errors change, except where making the message
  could itself raise an unrelated error. For a cell that fires with no
  input, `coincident_threshold` with `guess=10**5000` or
  `rel_tol=10**5000` raised Python's `ValueError` about the length of the
  integer; it now raises `FiresWithoutInputError`, with the value shown as
  `<a int>`.
- Scripts and plotting, small faults (#448):
  - `scripts/benchmark_search.py` printed "runs 0, sim 0.0 ms" for all 20
    searches, which run whole in Rust. It now times each search as msoaxon
    makes it. It counts runs and simulated time on a second pass made from
    Python, and reports any difference between the two results. Its help and
    the README row distinguish the two passes. `--check` with
    `--no-settled-stop` is refused: it compared nothing.
  - `na_availability.py`, `inhibition_window.py`, `event_protocols.py` and
    `initiation_site.py` write a `"meta"` entry in their JSON (script,
    version, arguments, seeds), so a `--quick` file can be told from a full
    one.
  - `publish_tables.py` stops with a message when git is missing, and when
    it is not in msoaxon's own checkout (an unpacked source package inside
    another repository), before any table runs. It asks git without
    `GIT_DIR`, `GIT_WORK_TREE` and the like, so another checkout's commit is
    not recorded. `plotting.version()`, which gives each script's
    `meta["version"]`, asks git in the same way, and takes `git describe`
    only in msoaxon's own checkout; elsewhere it gives the package version.
  - `coincidence_window.py`, `dendrites.py`, `event_protocols.py` and
    `inhibition_window.py` take `--workers`.
  - `combine_all.py` refuses a wrong `--graph`, a missing output folder, a
    `--window` that is not T0 < T1 and a negative `--factor` before its
    three runs.
  - The `dendrites.py` figure shows panel E's curves to their end, and its
    legends have a strip of their own, so no text leaves the page.
  - `plotting.plot_thresholds` and `plotting.threshold_ratio_panel` mark
    missing values (nan or infinite) on the panel's edge, with a legend entry.
    In `plot_thresholds`, positive infinity with a given ceiling keeps its
    hollow marker at the ceiling. `threshold_ratio_panel` draws no ratio for a
    curve whose first value is inf, nan or not above 0, and says so in its
    label.

  No published number or stored table changes by these.
- For `lead=Decimal("NaN")` and `lead=10**400`, `initiation.spike_sites` now
  raises a `ValueError` naming `lead`. These calls raised
  `decimal.InvalidOperation` and `OverflowError`, respectively.
  `initiation_fractions` refuses both in the same way (#444).
- msoaxon no longer uses scipy's sparse matrix classes, which scipy 2.0
  deprecates: with scipy 2.0.0rc1, `python -W error -c "import msoaxon"`
  failed. The Jacobian patterns (`Morphology.jac`, `multi.jac_sparsity`) are
  now `scipy.sparse.csc_array`; a pattern given as a sparse matrix or a dense
  array is still taken. The change of class can be seen: `*` between two
  patterns is entry by entry (use `@` for the matrix product), and
  `isinstance(morph.jac, scipy.sparse.csc_matrix)` is false. No result
  changes. The weekly run with the newest dependencies has a third job, with
  the newest pre-releases of numpy, scipy and matplotlib (#445).
- The documentation is brought up to date for 2.0 (#447, #437).
  [Validation](docs/validation.md) describes the comparison with the 2020
  MATLAB files (#329). [The Rust engine](docs/rust.md) names what judges the
  Rust integrator: the golden traces, the parity fixtures, the reference model
  and the nightly check of the published numbers. The pages give the margin of
  the 0.7707 ms window, the `rebalance_rest=True` of the inhibition table's
  "KLT → leak" column, the measured fall of the threshold current with
  dendrotoxin (Scott et al. 2005), the accuracy of `soma_impedance`, and how
  much the default `Multi` is still settling at 5 ms. The docstring of
  `coincidence_window` no longer says that the threshold curve stays up
  once it has risen: through 1.5 ms the curves of the default `Two()` and
  `Multi()` have only tiny dips on their plateau, and then they fall to
  about 1.77 times the threshold at delay 0 near 2.25 ms. `Two` is said to
  ignore
  `multi.V_NA`, `V_K` and `V_H`, and the README's links go to the release's
  pages.
- `map_tasks` and `batch` take a generator of tasks or cells with a pool too
  (before: "object of type 'generator' has no len()" with more than one
  worker). For a pool that `map_tasks` makes itself, a generator is read whole
  before the first task runs, so it must end; with `workers=1` and no
  executor `map_tasks` reads each task at its turn, as before, and a pool of
  your own (`executor=`) gets the iterable as it is. `batch` reads all cells
  before it runs a quantity. A lambda, or a function defined inside another,
  that would be sent to worker processes is refused with a `TypeError` that says
  "a function at the top level of a module", before any worker process
  starts (before: an error from pickle, after the pool had started). Only
  these two are refused early: any other callable goes to the pool as
  before. Without `executor=`, one task or `workers=1` runs in the calling
  process, with any function. A supplied thread pool accepts both kinds of
  function. A supplied process pool refuses them even for one task (#434).
- Threads and pools (#433; no wrong number was known from any of these):
  - A quantity that makes a pool of its own by default, run through
    `batch(..., executor=ThreadPoolExecutor(n))` or `map_tasks` with such an
    executor, gets that thread's share of the CPUs for it, and no longer a
    pool of all CPUs in every thread (3 threads on 32 CPUs: 3 pools of 10
    processes, not of 32). A `workers=` that is asked for is used as given.
    A quantity that you start in a thread yourself, without `executor=`,
    still makes a pool of all CPUs.
  - Two noise tables computed at the same time in two threads no longer
    leave BLAS at one thread for the rest of the process: a process
    computes one table at a time. The cost: threads that each need a new
    table now wait for each other, so tables that are not cached come more
    slowly from several threads than before (in the case measured, sixteen
    new tables of 150 ms asked for by 4 threads took 0.935 s, and 0.284 s
    before). Cached tables and worker processes are not affected.
  - Where the platform's start method is fork (Linux before Python 3.14),
    msoaxon no longer replaces the forkserver preload list that an
    application set before: it adds its own modules to it.
- `.github/third_party.py` takes a comment of a crate's source file as a
  licence only when it has a copyright line and a licence grant together. A
  comment with only a word like "permission" above the real block is passed
  by, and a source file without such a block is an error. The notice itself
  is unchanged (#463).
- A pool no longer takes a task for one of its own process by the process id
  alone. In containers or on a cluster two processes can have the same id,
  and such a task then ran on the worker's constants, not on the ones its
  sender had changed. A process is now known by its id and a random mark of
  its own. Where no two processes share an id, nothing changes (#449).
- Four errors say what the caller gave (#431):
  - `msoaxon.run(Multi(), ..., tol=1e-6)` said "_simulate() got multiple
    values for keyword argument 'tol'". It now says that `tol` belongs to
    the cell, as in `Multi(tol=1e-06)`; the same for `model_type`.
  - `Multi(morph="lumped")` failed at the first run with "'str' object has
    no attribute 'labels'". It is a `TypeError` when the cell is made, and
    says what a morph is.
  - A solver failure names the stimulus and its amplitude: "... Step size
    is too small at time = 5 (stimulus 'step', amplitude 1e+30)".
  - A run of a `Multi` with `t_end=1e-20` said "max_step is too short to
    step at 0", though no `max_step` was given. It now names `t_end`:
    "t_end=1e-20 ms is too short for a run". A `max_step` that is too
    short is named with its value.
- More argument errors now name the function that the caller used
  (#431): "(stop_on_spike of msoaxon.run())", "amp must be finite, got nan
  (amp of step_response())", "delays must be finite, got nan (itds of
  itd_tuning())". `passive_response` names an `amp` that is not finite for
  a `np.float32` and a 0-d array too.
- The docstrings of `run`, `mso_axon` and `two_cpt`, and `docs/port.md`,
  say that the cost of a run grows about as `t_end / max_step` and that
  nothing limits it. That of `passive_response` says that the result holds
  for small amplitudes only (#431).
- A `numpy.random.RandomState` given as `seed` or `rng` works on NumPy 2.0 and
  2.1 as on later versions, with the same numbers. `spike_probability`,
  `bilateral_spike_probability`, `fibre_window`, `itd_tuning`, `fibre_events`
  and `bilateral_events` failed there with NumPy's "SeedSequence expects int
  or sequence of ints for entropy not RandomState(MT19937)" (#508).
- `calibrated_gna2` takes `samples` as any whole number (`np.int64(9)`, `9.0`),
  as the other counts are taken; it refused all but a Python int (#509).
- `coincidence_window_edges` takes a NumPy array as `reference`; it failed with
  NumPy's error about the truth value of an array (#509).
- A search over the delay (`coincidence_window_edges`, `lowest_threshold`,
  `coincidence_window`, `coincident_threshold_curve`) with an events function
  or a `PairSource` whose first event is at 0 ms failed with an error that
  named an onset the caller never wrote, or, with a `Multi`, `mso_axon() got
  an unexpected keyword argument '_until'`. Such a search tries negative
  delays too, and at time 0 there is no room for one. It is still refused, as
  a `ValueError` that says which delay put which event outside the run and
  that the events need room (the default onset is 5 ms) (#505).
- A `multi.Membrane` or a `multi.Morphology` that was changed in place after a
  first use, a mask that was lost, and an executor of your own (#487):
  - An object of these two classes that was changed with
    `object.__setattr__` gave results of its old state. With `delay=0.1`,
    `coincident_threshold` of a cell whose morphology had its `g_klt` set to a
    quarter still gave 49.43 nS, where a new cell with that morphology gives
    26.28 nS. The values that the object holds now are used.
  - A masked array in a field lost its mask without a word:
    `dataclasses.replace(multi.LUMPED, g_klt=masked)` with every value masked
    and 0.0 underneath gave the morphology with no KLT. It is refused by name.
  - A function reads the membrane, the morphology or the cell that it is given
    once, into a checked copy of its own, and computes with the copy. A change
    that your own code makes to the object while the call runs, for example
    from an events function, no longer reaches the calculation.
    [The notes on the port](docs/port.md) say what this does not cover.
  - After a cell with a morphology of a class of your own, changed in place
    since, a cell with an equal `multi.Morphology` could be given the changed
    object's membrane. The two kinds are kept apart now.
  - An executor passed as `executor=` was handed the membrane that msoaxon
    keeps for a cell between calls, so changing what its `map` was given
    changed later runs of that cell (a 2 ms step went from 274 samples to
    291). The tasks of msoaxon's own functions now get objects with storage of
    their own. Two things can still be shared, as in 1.x: a task can hold the
    label objects, or the object of a class of your own, of an earlier cell
    with equal numbers (issue #519); and a function of yours that
    `best_frequency` calls, or an event source, gets your own objects.
- An object of a class derived from `multi.Morphology` or `multi.Membrane` that
  was changed in place after a first use (`object.__setattr__`) still gave
  results of its old state (#503), and so did a `Morphology` in a cell of a
  class derived from `Multi`, for `axon_spike_height`. At `delay=0.1`,
  `coincident_threshold` of such a cell whose morphology had its `g_klt` set to
  a quarter gave 49.43 nS, where a new cell gives 26.28 nS. So did `==` and
  `hash` of any `Morphology` once it had been compared or hashed. What such an
  object remembers of its contents is now used only while its fields hold the
  same objects. A field in a slot of a derived class is not looked at. No call
  with an object as it was made changes.
- A rename hint is given only for a keyword that the call really has (#525).
  The public functions read the refused keyword from the text of Python's error.
  A keyword name that is a `str` subclass can put any name into that text
  through its `__str__`, and then got the hint of an old keyword that the call
  did not give. The hint, and the list of keywords after it, is now decided from
  the call's own keys of exact type `str`. A call where a key of another type
  comes before the refused one gets Python's own error, unchanged. Ordinary
  calls give the same errors as before.
- The error for a call of 1.x says what replaces it in four more places, and no
  longer guesses beside it:
  - `coincidence.spike_criterion(criterion, cell)` and
    `calibrated_gna2(target, cell)`, the order of 1.14.0, say that the cell
    comes first now and give the call.
  - A keyword with a known replacement, such as `stim_type=` of
    `multi.mso_axon` or `model=` of `coincident_threshold`, gets that and the
    keywords that the function takes, without a "Did you mean" for another one.
  - `threshold.halving_threshold(..., mode=...)` says that `mode=` was removed.
  - `somatic.ap_amplitude(..., stop_on_spike=...)` says that it needs the whole
    spike.

  The types of the errors and every call that worked are as they were.
- The error for setting a constant that a preset holds, such as
  `constants.IH_KHURANA_2011`, says only what works. It gave the advice to
  rebind the preset, which is refused too. It now shows two calls that give the
  setting: `Multi(membrane={**multi.KHURANA_2011_H, 'ih_vhalf': -65.0})` and
  `Two(params={**two.KHURANA_2011_H, 'ih_vhalf': -65.0})`.
- The engine's refusal of an unknown stimulus says `stim` (#526): `unknown stim
  "x"`, where it said `unknown stim_type "x"`, for both models. The public
  functions refuse an unknown stimulus before the engine sees it, so only a
  direct call of `msoaxon_core` reaches this text. Only the text changes.
- Two results that depended on what had run before, for cells of a class of
  your own. No number changes, and plain values, NumPy's too, are as before.
  - With a `tol` that is a `Fraction`, a `Decimal` or a complex number equal to
    a float, `spike_criterion`, `axon_spike_height` and a search with a
    `Relative` criterion used the spike height that msoaxon kept for a plain
    cell, and refused the call when none was kept. It is refused in both cases
    now (#522).
  - With a `membrane=` setting that msoaxon refuses (a `Fraction`, `True` for a
    number, a tuple of a class of your own for `ih_tau_fit`), a `Multi` was
    given the membrane kept for an equal plain cell, and refused when none was
    kept. It is refused in both cases now (#519).

### Removed

- Exact mode and fast mode, fast mode's self-check at first use, and
  `msoaxon.DriftWarning`. For exact mode, use msoaxon 1.x (#321).
- The 37 old names that 1.x kept with a `DeprecationWarning` (#323): 15 in
  `coincidence`, 4 in `somatic`, 4 in `measure`, 3 in `initiation` (also at the
  top of `msoaxon`), 9 in `resonance`, `threshold.binary_search` and
  `_dispatch.run_model`. Each one's error names its replacement and the
  guide, for example `somatic.spike_amplitude was renamed in msoaxon 2.0; use
  somatic.ap_amplitude (see the migration guide, ...)`; `hasattr` stays false.
  For a name that nothing replaces the error says "was removed" (#438).
  The migration guide gives each with its new name. A membrane built at
  another voltage than the run starts from, which `model_kw={"mem": ...}` could
  hold, has no 2.0 call.
- `Membrane.key` and `Membrane.morph_key` (use `v0`, `settings` and `morph`),
  `Morphology.applied`, `multi.Applied` and `multi.warn_if_unknown` (#322).
- The helpers `multi.axial_current`, `multi.external_current`,
  `multi.bilateral_current`, `multi.events_current` and `two.event_currents`:
  nothing replaces them, since `msoaxon-core` computes these currents inside a
  run (#321).
- `synaptic.event_currents` and `constants.h_open`, which no run called
  (`msoaxon-core` computes both inside a run); the constants `initiation.LAG`,
  `PEAK_FRAC`, `PAD`, `STAND_OUT` and `SPACING`, copies of the detector's
  numbers that set nothing; and the field `t_end_local` of a run's stimulus
  settings. Each raises an error that says so, and the migration guide lists
  them. No result changes (#438).
- The 2019 MATLAB files (`msoAxon.m`, `TwoCpt.m`, `TwoCptODE.m`,
  `BinarySearch.m`, `Combine_all.m`, `Constants.m`, `Graphing.m`,
  `Making_Threshold_graphs.m`, `Spiking.m`, `Synaptic.m`, `fitExp.m`) and their
  three figures are no longer on `main`. They stay at tag v1.14.0, and the
  MATLAB comparison takes them from there. The three `.mat` files the tests
  read are now in `tests/data/matlab/` (#324).
- `stim=` of `coincident_threshold`, `coincident_threshold_curve`,
  `coincidence_window`, `axon_spike_height`, `spike_criterion` and
  `spike_probability`: a `TypeError` that says to use `input_node2` (see
  above). This alone changes no result, to the bit; the window's own
  changes are listed above (#323).

### Known faults, not fixed yet

- In the 45-compartment model, a current stimulus at an `input_node` other
  than 1 does not give the current its amplitude says:
  `msoaxon.run(Multi(), "sine", ..., amp, input_node=k)`, and the same for
  `"ramp"` and `"ramp2"`, gives `amp` times the area of compartment k over the
  soma's (about 422 times less at compartment 3 of the default morphology);
  the conductance of a
  `"Synaptic"` or `"SynapticPair"` there is scaled in the same way; and a
  `"step"` always enters the soma. This is `msoAxon.m`'s behaviour,
  kept on purpose ([validation](docs/validation.md), "Quirks kept on
  purpose"). Where what enters differs from the arguments, such a run now
  warns (`StimulusWarning`, see "Changed"), and the docstrings say what
  enters. The default stays; `input_scaling="none"` gives the whole
  input at `input_node` (#472). EPSGs and events are right, and no analysis
  function uses a current away from the soma (#441).
- `initiation.initiation_fractions` can name a later compartment than the
  true start of a spike when its look-back from the last node's spike (`lead`,
  0.6 ms by default) does not hold that start: for example at the default
  `lead` on an axon that conducts more slowly, such as
  `multi.with_axon(internode_length=150)`. The function now takes a longer
  `lead`, and warns (`ShortLeadWarning`, see "Added") in many of the reads
  that were tested where the look-back is too short or cut off; it misses
  others. A read without the warning is not proof that the sites are right.
  Compare with a longer `lead`; where the sites matter, compare with a nearer
  reference even if the fractions agree ([geometry](docs/geometry.md))
  (#444).

## 1.14.0 (21 Dec 2026)

Mostly corrections: searches that stopped a run too early or missed a
threshold, cells that shared another cell's cached results, and the detector of
where a spike starts. PYTHON.md now publishes native mode's numbers. New are
presets for the h and high-threshold K currents measured in MSO cells, off by
default, sweeps of the axon geometry, a NeuroML export and a quickstart.

### What changes for you

No default setting and no golden trace moves, and every new model setting is
off by default. These results can differ from 1.13.0's:

- **Spike amplitudes** (`somatic.ap_amplitude`, `spike_amplitude`), by up to
  0.23 mV in the cells tried (#28).
- **Thresholds from a search.** Where 1.13.0 stopped a run too early and missed
  its spike, the change is large: a rheobase of 9577 pA is now 9352 pA (#279),
  and one of inf is now 619 pA (#293). Other thresholds can move within the
  search's tolerance.
- **Thresholds just below a search's ceiling**: found, where the search gave inf,
  if the search's next step would have gone past the ceiling (#299).
- **`coincidence.lowest_threshold` with inhibition or an event source of your
  own**, and `coincidence_window(dt_inh=...)`, which uses it: they can find a
  lower threshold at another delay. One of 73.80 nS is now 54.59 nS, and one of
  inf is now 123.30 nS (#300).
- **Where a spike starts** (`initiation.spike_sites`, `initiation_fractions`):
  fewer spikes start at a node and more in the axon initial segment (AIS), by up
  to 9 percentage points on PYTHON.md's settings. A spike's time can also move a
  little where its site stays the same (#314).
- **Native mode's yes or no** for a spike that crosses the criterion in the same
  solver step as the check that ends a settled run early. A change was seen only
  with criteria below 1 mV; the default is 10 mV (#262).
- **`msoaxon.batch` over `coincidence.fibre_window` or
  `coincidence.itd_tuning`**: each row now has its own seed, so the numbers are
  different. Direct calls return the same as before (#263).
- **`coincidence.threshold_curve_width`** (and the deprecated `half_width`) next
  to an infinite threshold: nan, not 0 or a width that is too small (#277).
- **Copied or changed cells** that kept their old `key`: voltages were off by
  up to 0.24 mV in the example tried (#294). Two `klt_to_leak` morphologies run
  without their membrane could also share a cached run, up to 0.16 mV off
  (#282).
- **Cells built from numpy scalars of lower precision**, such as
  `np.float32(200)`: they are now computed in double. The change was at most
  6e-4 mV in an example with `np.float16` (#282).

These calls now raise an error:

- a value that is not finite, a compartment that is not a whole number, or a
  value without a meaning, such as `stop` before `start`, a negative channel
  scale or `n_trials=0`. The `ValueError` names the argument and comes before the
  run; only `spiking_trials` checks each group of trials just before it runs, so
  earlier groups may have run. `inf` is still allowed where it has a meaning,
  such as `stop` (the input
  stays on) (#281);
- `membrane()` with `klt_to_leak`, `ais_cap_scale` or `ais_leak_scale` on a
  morphology that already holds it, also a copy with a `key` of its own (#304);
- an infinite `t_end`, a `tol` that is not finite or not above 0, or a `max_delay`
  that is not finite (#278);
- an argument that was ignored before: a `stim` other than `"EPSGpair"` with
  `dt_inh` or `inh`; `input_node2` without `"EPSGbilateral"`, `dt_inh` or `inh`;
  and `input_node2` with `events`, unless a `Relative` criterion uses it (#281);
- a search on a cell that fires before its input starts (#280);
- `mso_axon` with a `mem` and a changed copy of its morphology as `morph`
  (#294).

**Old pickles.** A `Morphology` pickled by 1.13.0 or older, also inside a pickled
`Multi`, still loads, but it does not say which settings its arrays hold (#304):

- A membrane built from it issues a `UserWarning`. The results are wrong only if
  the arrays hold the densities of a temperature other than 35 °C.
- `membrane()` refuses to apply a setting to it that is stored in the
  morphology's arrays:
  the h and KHT densities, a temperature, the AIS scales and `klt_to_leak`.
  Build the morphology again with this version.
- A pickled `Membrane` passed as `mem=` runs as before, without a warning.

Numbers published in PYTHON.md that move, none of them by a change to the
model:

- 32 of the 87 spike amplitudes print 0.1 or 0.2 mV differently, by at most
  0.19 mV unrounded. The 45-compartment model at 3× rheobase has 18.0 mV, not
  18.2 (#28).
- 15 table cells and 27 values in the text print differently: 26 because the page
  now gives native mode's numbers, 15 that were out of date in exact mode too, and
  one by the fix of #279. No conclusion changes (#28).
- Seven passages now give numbers that can be reproduced, with their settings: the
  EPSP half-width, the AIS's lead, the AIS upstrokes, the tie near threshold, the
  impedance's settings, node 3 behind a hillock, and the random sweep of native
  against exact mode, which is a new one (#28).
- 40 table values and five sentences on the share of spikes that start at a node
  are those of the corrected detector. No conclusion changes (#314).

### Added

- `docs/quickstart.md`: a first spike, the thresholds and a changed cell, step by
  step, for readers without Python experience. `docs/quickstart.py` is its code
  in one file. README starts with what msoaxon is for and a short example.
- `CONTRIBUTING.md` says which contributions are welcome and how to set up, test
  and send one. `CITATION.cff` gives GitHub's "Cite this repository" the latest
  release, and a test compares it with this file. There is an issue template.
- Presets for the h current measured in gerbil MSO cells, in `multi` and `two`
  (#246, #248):
  - `BAUMANN_2013_VENTRAL_H`: the activation curve and time constant of Baumann
    et al. 2013's ventral cells, at the model's own h conductance.
  - `KHURANA_2011_H`: the two-gate current of Khurana et al. 2011 (65% fast, 35%
    slow), with 70 nS and a reversal potential of -37 mV. Use it for responses
    slower than about 10 ms.
  - `KHURANA_2012_H`: the activation curve of Khurana et al. 2012, with the same
    two gates, 70 nS and -38 mV.
  - `KO_2016_H`: the curves of Ko et al. 2016, the soma's and, in the axon, the
    axon initial segment's. The 70 nS is Khurana et al. 2012's; the time
    constant and the reversal potential stay the model's.
- `NABEL_2019_KHT` in `multi` and `two`: the KHT gate that Nabel et al. 2019
  fitted in mature gerbil MSO cells. In `multi` it also sets their density on
  the soma (#246).
- The settings behind these presets, in `multi.membrane`, `two.get_params` and
  `two_cpt`:
  - `ih_slope` and `ih_tau_fit`, and in `two_cpt` also `ih_vhalf` (#246);
  - `ih_axon_curve`, the h midpoint and slope factor of the axon alone (#246);
  - `ih_reversal`, the h reversal potential, -35 mV by default (#248);
  - `ih_two_gate`, a fast and a slow h gate with a time constant each, as a
    `constants.TwoGateH`. The state then has the slow gate as its last block (45
    compartments) or its last two entries (`two_cpt`) (#248);
  - `kht_vhalf`, `kht_slope`, `kht_power` and `kht_tau`, and in `membrane()`
    also `soma_kht_density` (#246);
  - `gh`, in `two_cpt` and `two.get_params` only: the maximal h conductance in
    nS, the same at every v0. The rest stays at v0, but input resistance, time
    constant, threshold and spike height change with it (#246).
- `scripts/axon_geometry.py` sweeps the axon geometry of the 45-compartment
  model over Lehnert et al. 2014's ranges and at L/d 60 and 120: initiation
  site (by `initiation.spike_sites` and by Lehnert et al.'s own detector),
  threshold, somatic spike and window. It also gives the Goethals-Brette
  threshold slope with hillock KLT on and off, and the myelin capacitance at
  which conduction fails. The tables are in PYTHON.md, "Sweeps of the axon
  geometry" (#81).
- `scripts/export_neuroml.py` writes 16 variants of the models as NeuroML 2: the
  two-compartment model, and the 45-compartment model with and without
  dendrites. The files are checked against each model's right-hand side, the
  NeuroML schema and, in the EDEN simulator, `mode="exact"`. The tools are in an
  optional `neuroml` dependency group (#86).
- `scripts/random_sweep.py` compares native with exact mode over 400 random runs
  (#28). `scripts/publish_tables.py` also writes the axon geometry sweeps and, in
  native mode only, the random sweep.
- `Morphology.applied` records the settings that a morphology's arrays hold, so
  that `membrane()` does not apply one twice. A copy whose arrays you replace must
  say which settings the new arrays hold: `applied=multi.Applied()` if all of them
  are fresh, or for one array, for example,
  `applied=m.applied._replace(ais_cap_scale=1.0)` (#304).
- `msoaxon.ShortInputWarning`, when a `SynParams` has no `t_end` and its 20 ms
  conductance table ends before both the stimulus and the run. Give `t_end` to
  silence it (#281).
- A nightly run of the full test matrix. A red nightly run, of the tests or of
  the wheels, opens an issue (#230).
- A test that `input_node2` reaches `coincident_threshold`,
  `coincident_threshold_curve`, `coincidence_window` and `spike_probability`
  (#240).

### Changed

- `somatic.ap_amplitude` and `spike_amplitude` place the spike's start between
  the solver's samples where they settle it, and fall back to the 1 µs grid
  where they do not. The start is still the peak of the soma's d²V/dt², and
  what counts as `distinct` is the same. Before, the result
  could depend on the mode and the tolerance: 26.1 or 25.8 mV for dendrites at
  the soma's channel density at 2× rheobase, now 25.9 (#28).
- PYTHON.md publishes the numbers of native mode, the default with the
  extension, not those of exact mode (#28).
- `Multi` cells, and morphologies, built with the same settings are equal and
  hash alike, also after pickling (#282).
- A whole number given as a float or a numpy number (`3.0`, `np.int64(3)`)
  works as a compartment in every mode (#281).
- A rebalanced rest and its stability check use the Rust right-hand side in
  native and fast mode. Building such a membrane took 2.9 ms instead of 8.7 in a
  test. No
  published table moves (#28).
- Between releases `main` has the next version with the ending `.dev0`. The
  steps for a prebuilt wheel check out its release's tag. `msoaxon.__version__`
  is that of the source that runs, also in an editable install after a change of
  branch, and the figures and parity records name it (#325).
- `import msoaxon` no longer imports `scipy.integrate`. Only `mode="exact"` and
  `"fast"`, which run scipy's solver, do (#28).
- `_parallel.map_tasks` runs in-process by default inside a worker process,
  so `msoaxon.batch` over a quantity with a pool of its own
  (`coincidence.spike_probability` with more than 16 trials in total, over
  all its delays) no longer starts a pool of all CPUs in each worker (#241).
  An explicit positive `workers=`, or an `executor=`, is honoured as before,
  and so are calls in the main process. With `batch(..., workers=1)` the rows
  run in-process, and so do the quantity's own trials, unless the quantity
  itself asks for more than one worker (#303). No result moves.
- The 95% coverage gate is in CI's coverage job only
  (`coverage report --fail-under=95`), no longer in `pyproject.toml`, so a
  local `pytest --cov` without the Rust extension reports and does not fail.
  It now rounds to one decimal, so it passes from about 94.95%, not 94.5%
  (#227). The job also fails when a test job did not succeed (#230).
- CI: a new push cancels the test run of the commit it replaces, on a pull
  request and on main; runs for tags, nightly runs and runs started by hand are
  never cancelled. A pull request runs on the Macs only if it changes the crate,
  `uv.lock`, `_parallel.py`, `_fast.py` or `test.yml`. Lint is part of the
  required check, jobs that GitHub dropped start again by themselves, and main
  builds the wheels only when `rust/` or a wheel workflow changed (#230).
- CI builds the source packages of `msoaxon` and `msoaxon-fast` and installs
  them, and native mode is tested on Python 3.11 to 3.14. Both packages now
  contain the licence; `msoaxon-fast` had none. `msoaxon`'s source package holds
  only the package, its tests and its scripts: no MATLAB files, prototypes, crate
  or CI setup (#28).

### Fixed

- Searches no longer stop a run while axon minus soma still grows. The spike
  could be missed, mostly with criteria below 10 mV. The 9577 pA above is
  `Two(node=9, model_type="active-KLT+H")` at 5 mV in native mode; exact mode
  gave inf, and now 9351 pA (#279).
- Searches no longer miss a spike that comes milliseconds after a strong step in
  a cell left depolarised: a run stops early only once every voltage is below
  -50 mV. The 619 pA above is `rheobase_current` of
  `Multi(model_type="active-sodium", node=9)` with `guess=20949.6`,
  `criterion=27.11` and `rel_tol=0.01`. Pair and window searches on
  45-compartment `active-sodium` cells can take twice the solver steps (#293).
- A threshold search whose next step would go past its ceiling tries the
  ceiling before it returns inf. It missed a threshold between the last
  amplitude tried and the ceiling. A first guess above the ceiling still gives
  inf without a run (#299).
- `lowest_threshold` finds a lower minimum away from delay 0 when there is
  inhibition or an event source of your own. It looks at 21 delays: one run at
  each, or whole searches where nothing fires yet. A minimum narrower than their
  spacing can still be missed. In
  native mode `lowest_threshold` with inhibition takes 68% longer, and
  `coincidence_window(dt_inh=...)` 57% (#300).
- `bilateral_spike_probability`, `fibre_window` and `itd_tuning` count a trial in
  which no fibre releases as one without input. It stopped them with an error
  (#301).
- A search on a cell that fires before its input starts raises
  `_bisect.FiresWithoutInputError`. It returned a threshold for the cell after it
  had already fired, such as a rheobase of 562 pA for
  `Multi(v0=-63.0, node=10, model_type="active-sodium")`. Single runs and trials
  with an absolute criterion do not raise; a `Relative` one is measured by a
  search, which may (#280). The message shows the membrane settings that are off
  their default, also those that the morphology already held (#302).
- `initiation.spike_sites` is less sensitive to where the solver's steps fall: it
  reads the slopes from a cubic spline through the samples. A slope peak must
  stand out from rounding, and the spline leaves out samples less than 1e-5 ms
  after the one before; a spike is still found on all samples. A spike whose AIS
  rose just after the search window opened could be given to node 1 or 2. Native
  and exact mode now agree on PYTHON.md's settings. A voltage that is not finite
  raises a `ValueError` where a slope is read from it (#314).
- A `Multi` whose rebalanced rest is unstable issues `UnstableRestWarning` once
  in every call that uses it, at the caller's line. It warned only the first time
  that a process used the cell. `coincidence.axon_spike_height`,
  `spike_criterion` and their old names repeat a run's warnings when the height
  comes from their cache (#317).
- `msoaxon` compares its version with that of the installed `msoaxon-fast` on
  import. If they differ, it warns, says what to do and runs in exact mode. `main`
  with the released 1.13.0 wheel stopped with a `ValueError` (#325).
- Native mode tests a spike crossing and the settled check between the ends of
  each solver step, as exact mode does. It could miss a crossing, or date it
  inside the step before, so that the output times went backwards (#262).
- Native mode stops a run whose axon minus soma is exactly on the spike
  criterion where a solver step starts, as exact mode does, unless the margin
  then falls; it used to run on. A crossing found just past the end of a run
  (up to 2e-9 ms at t = 1e5 ms) is no longer output after `t_end`. Every other
  run keeps its steps bit for bit (#242).
- `msoaxon.batch` gives each row of `fibre_window` and `itd_tuning` its own seed
  and reports it. Every row ran with seed 0, so equal cells gave equal rows and
  `seed=` had no effect. Both functions now show `seed` (default 0) in their
  signature (#263).
- A morphology or membrane copied with `dataclasses.replace` under its old
  `key`, or changed after a run, no longer gets a cached pre-stimulus run, spike
  height or stability verdict of other contents (#294).
- The key of a `klt_to_leak` morphology holds `rebalance_rest`, `soma_na_vhalf`
  and the M densities, so two that differ only in these no longer share a cached
  pre-stimulus run (#282).
- A `Multi` cell with both `morph=` and a setting that changes channel densities
  or the AIS membrane (`ih_density_scale`, `temperature`, `dendrite_kht_scale`,
  `klt_to_leak`, `ais_cap_scale`, `ais_leak_scale`) can be run. It raised "mem
  was built for a different morphology", and so did `initiation_fractions` with
  such a setting and no `morph=` (#272).
- Some invalid values gave a wrong result without an error: a nan time dropped
  the stimulus, `bilateral_spike_probability` at a delay of `-inf` gave 1.0, a
  `max_delay` of -1 gave a negative width, and `Multi(node=2.5)` ran (#281).
- An infinite `t_end` used up the memory or never returned, and a negative `tol`
  gave wrong numbers in native mode. Both models now refuse them (#278).
- Exact and fast mode no longer stop a search with "f(a) and f(b) must have
  different signs" when scipy cannot locate the moment a run has settled: the
  run ends at that step. They also finish long runs of model types with channels
  switched off, which failed with "Factor is exactly singular". Runs that
  finished before are unchanged to the bit (#275, #276).
- When there is no memory left to hand a native run's result to numpy, the run
  raises `MemoryError`. It ended in a Rust panic, which `except Exception` does
  not catch and which a process pool reported as a `PicklingError`. The returned
  times now have `flags.owndata` False, as the voltages already had (#265).
- `_dispatch.describe`, which error messages use, no longer raises for a
  membrane with the M current (#85).

### Removed

- `prototype/diffsol-real`, an experiment from the Rust port, and its CI steps
  (#28).

### Known faults, not fixed yet

- Near resonance the 45-compartment cell fires in separate ranges of train
  amplitude, and a train threshold can be up to 1.4% above the lowest one that
  fires (#305). PYTHON.md's resonance numbers are from the same searches. Two of
  them are not native mode's yet: 446 Hz is 451 Hz in native mode, and 154 Hz
  is 155 Hz.
- A search with a `rel_tol` below about 1e-16 may not end (#337).
- In native mode, `rheobase_current` of some two-compartment `active-H` cells
  that cannot fire stops with a solver error instead of returning inf (#339).

## 1.13.0 (16 Dec 2026)

The Rust port (#28): native mode now runs most searches, the trials and the
spike readouts whole in Rust, and a new API takes model objects
(`msoaxon.Multi`, `msoaxon.Two`) in place of `model="multi"` and its keywords;
37 old names are deprecated and go in 2.0.0. Both models gain an M-type K
current and a Scott et al 2010 Na setting, off by default (#79, #85). The
fast-mode self-check covers the two-compartment port, `two_cpt` rejects a
calibration or conductance it cannot run with before it runs, and `PYTHON.md`'s
documented numbers are corrected (#135, #162, #168, #169, #170, #171). No
default and no golden trace moves. Computed results move only in their last
digits: through the searches' log-space prediction (rel 2.3e-12 at most over
the parity references), a Synaptic table built on several BLAS threads, or, off
linux x86_64, the spline behind a native spike amplitude.

### Added

- `msoaxon.batch(quantity, cells, *, seed, workers, executor, **kw)`, the
  #88 batch entry point (plan row 15b; API8 (a), API9 (a)): one new-API
  quantity over a list of `Multi`/`Two` cells, one task per cell through
  `map_tasks`, a list of dict rows back in the order of the cells. A row
  holds `model`, the cell's fields, `seed`, the result's fields (a
  NamedTuple's, or `value`) and `error` (None, or the exception of that
  cell's run, so one failed run does not lose the rest). Row i's seed is
  `SeedSequence(seed).spawn(len(cells))[i]` as an int, passed as `seed=`
  when the quantity takes one, so rows do not depend on the workers and
  each reruns alone (`tests/test_batch.py`).
- The new Python API's first names (plan row 15b; options and JJ's answers
  in [`docs/design/api-options.md`](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/design/api-options.md)): the model objects `msoaxon.Multi` and
  `msoaxon.Two` (`msoaxon/models.py`), frozen and hashable, carrying v0,
  node, model type, morphology and membrane (`Multi`) or `two.get_params`
  keywords (`Two`), and the solver tolerance; and, beside the old names,
  `somatic.rheobase_current`, `somatic.ap_amplitude` (returns
  `SpikeAmplitude`) and `measure.passive_response` (returns `Passive`). They take no `mode`; `MSOAXON_MODE`
  selects it. Each returns exactly what the old function returns for the
  same arguments, in native and exact mode (`tests/test_api.py`).
  `mso_axon` and `two_cpt` take `tol=` (rtol = atol; None keeps `RTOL`),
  and `passive_step` takes `node=`, so the model objects reach them; their
  defaults are unchanged. No result moves.
- New names in `coincidence`, thresholds and windows (15b): `threshold` →
  `coincident_threshold`, `threshold_curve` → `coincident_threshold_curve`,
  `half_width` → `threshold_curve_width`, `window` → `coincidence_window`
  (returns `Window(width, th0)`), `best_delay` → `lowest_threshold`
  (returns `LowestThreshold(delay, threshold)`), `window_edges` →
  `coincidence_window_edges`, `spike_height` → `axon_spike_height`,
  `resolve_criterion` → `spike_criterion`, `calibrate_gna2` →
  `calibrated_gna2` (a `Two` only). Each returns exactly what its old
  function returns, in native and exact mode
  (`tests/test_api_coincidence.py`).
- More of the new API's names, beside the old ones: `msoaxon.run(cell,
  stim, start, stop, amp, t_end, ...)`, one run (`_dispatch.run_model`;
  returns the model's `(t, x)`); `somatic.step_fires` and
  `somatic.step_response` (returns `Response(spiked, peak)`);
  `measure.train_resistance` (`TrainResistance`), `measure.soma_voltage`
  (`SomaGrid`) and `measure.tuning_summary` (`Tuning`), for `train_rin`,
  `soma_on_grid` and `curve_summary`; `initiation.initiation_fractions`
  (a `Multi`), `initiation.spike_sites` and `initiation.site_fractions`,
  for `sustained_input`, `find_spikes` and `group_fractions`, returning
  `Fractions` and `Spike` as before. Each returns exactly what its old
  function returns, in native and exact mode (`tests/test_api_cell.py`).
  `train_rin` takes `node=`, and `sustained_input` takes `v0=`, `node=`
  and `model_type=`, defaults unchanged. No result moves.
- The resonance module's new names (plan row 15b), beside the old ones:
  `resonance.soma_impedance`, `sine_threshold_current`,
  `epsg_train_threshold_conductance`, `best_frequency` (returns `Scan`)
  and, for `subthreshold`, `spike_resonance` and `epsg_resonance`,
  `subthreshold_resonance_scan` (returns `SubthresholdResonance`),
  `spike_resonance_scan` and `epsg_resonance_scan` (both return
  `ThresholdResonance`), and the helpers `impedance_times` and
  `epsg_train_events`. Each returns exactly what the old function returns,
  in native and exact mode (`tests/test_api_resonance.py`). `impedance`
  takes `node=` (default 3, as before), so `Two(node=...)` reaches it.
- New names in `coincidence`, trials and sweeps (15b): `probability_trials`
  → `spike_probability`, `trial_spikes` → `spiking_trials`,
  `bilateral_probability` → `bilateral_spike_probability`,
  `fibre_window_trials` → `fibre_window` (returns `FibreWindow(probability,
  summaries)`), `itd_sweep` → `itd_tuning` (returns `ItdTuning(probability,
  summary)`), `prepulse_thresholds` → `prepulse_coincident_thresholds`
  (returns `PrepulseThresholds(th0, thresholds)`). Each returns exactly what
  its old function returns for the same seed, in native and exact mode.
- A Scott et al 2010 Na inactivation setting for both models (#79):
  `constants.NA_VHALF_SCOTT_2010` (-77 mV), `constants.NA_H_SLOPE` (7.77
  mV), `constants.NA_VHALF_DEFAULT` (-62.5 mV), and the presets
  `multi.SCOTT_2010_NA` and `two.SCOTT_2010_NA`, selected through
  `soma_na_vhalf`. Defaults unchanged (`tests/test_scott_na.py`).
  `scripts/publish_tables.py` reruns the #79, #77 and #78 tables in native
  mode, refuses to run or fails rather than fall back to exact, and records
  commit, tree, command, wall time and the mode that ran
  (`tests/test_publish_tables.py`); the tables are published
  in `PYTHON.md` (#77, #78, #79), with the pre-pulse size and the 1.1 nS
  unitary conductance marked as assumptions.
- An M-type (Kv7) K current in both models, off by default (#85). The gate
  is Jing et al 2025's (Appendix, after Kuba et al 2015): `km.mod`'s rates
  (V-half -30 mV, slope 9 mV) with tau_u = 0.36 / (a + b), 11.76 ms at -58
  mV (JJ, 6 Dec 2026: 0.36, not `km.mod`'s Q10 factor 2.3^-1.2 = 0.368):
  `constants.uinf` and
  `constants.tauu`, its constants passed to Rust through `_fast._gating()`.
  `multi.membrane(soma_m_density=, ais_m_density=, node_m_density=)` adds an
  eighth state block, `u`, which moves with KLT's `w`; `ais_cap_scale` and
  `ais_leak_scale` scale the AIS's capacitance and leak.
  `two_cpt(gM1=, gM2=)` appends `u1, u2` to the state; `klt_to_m` and
  `soma_klt_to_m` swap a compartment's KLT for M of the same maximal
  conductance, and `axon_cap_scale`, `axon_leak_scale` scale the axon
  compartment. The Rust right-hand sides, analytic Jacobians and the native
  integrator's tree solver take the extra gate; without it every state,
  key and bit is as before.
  A nonzero `gM1`/`gM2` or a KLT -> M swap with a model type that has no
  KLT raises rather than running without M.
- `two_cpt(gKHT2=)`: KHT in the two-compartment model's axon compartment
  (#85, Jing et al 2025's AIS KHT), off by default (0). Its gate p2 is the
  soma's KHT gate at V2, appended after u1 and u2 (14 states); its resting
  current is subtracted and the leak keeps its value. Ported to the Rust
  right-hand side and its Jacobian; without it every state and bit is as
  before (`tests/test_kht2.py`).
- `coincidence.calibrate_gna2(target, node, v0)` (#163, option 3): the
  two-compartment `gNa2` whose pair threshold at delay 0 is `target`, for any
  node and `v0`, including the nodes on `TwoCpt.m`'s placeholder 140 nS. It
  returns `GNa2Calibration(gNa2, threshold)` and sets no default: at node 3 it
  gives 117.64 nS for the 45-compartment model's 48.008 nS at -68 mV and
  62.76 nS for the rebalanced 66.592 nS at -58 mV, where `gNa2` stays 119
  (`tests/test_gna2_calibration.py`; `PYTHON.md`, "Quirks kept on purpose").
  The threshold need not fall monotonically with `gNa2`, so the bracket is
  sampled at `samples` (9) log-spaced points and the first crossing from the
  low end is solved: the smallest `gNa2` that brings the threshold down to
  the target. A low end whose threshold is already at or below the target
  raises, since its first crossing would be a rising one, not g_Na^ref.
  So does a threshold at the `gNa2` found that misses the target by more
  than `rel_tol`, relative: a jump across the target, which Brent's method
  converges onto as onto a root.
- `scripts/coupling_plane_ref.py` (#84, JJ's 6 Dec decision): at each point
  of Goldwyn et al 2019's coupling plane, g_Na^ref (the `gNa2` at which a
  coincident pair of Goldwyn's unitary EPSGs, 26.70 nS peak each, just
  reaches threshold; `TwoCpt.m`'s cell at -68 mV) and the 3% window there,
  and the 45-compartment model placed by its window. `publish_tables.py`
  runs it as `coupling_plane_ref` (`tests/test_coupling_plane_ref.py`).
- `scripts/jing_deprivation.py` (#85, JJ's 6 Dec decision): Jing et al
  2025's deprivation scenario in the two-compartment model at Goldwyn's
  passive targets (KLT2 -> M of 21.9 nS, axon capacitance and leak +50%,
  the axon's KHT 150 nS in the control and 225 or 75 nS deprived), with
  their Fig 8 protocol: single-spike and repetitive thresholds and the
  firing type against their 1360 -> 500 pA. `publish_tables.py` runs it as
  `jing_deprivation` (`tests/test_jing_deprivation.py`).
- `multi.with_axon(hillock_klt=False)` gives the hillock (`ais_start > 0`)
  no KLT, for #81's Goethals-Brette slope; the default keeps it, and without
  a hillock the option changes nothing, so every array and key is as before
  (`tests/test_axon_geometry.py`).
- `spiking.spike_indices`: the sample of each spike by BinarySearch.m's rule;
  `count_spikes` is its length.
- `scripts/kv7_deprivation.py`: Jing et al 2025's deprivation scenario
  (KLT swapped for M, AIS capacitance and leak +50%) in both models, gKHT at
  0, 150 and 225 nS, and a nodal x AIS Kv7 sweep in the 45-compartment
  model. Its numbers are proposals, not published rows.
- The #28 port's parity harness (PR 2, #181): `scripts/parity.py` and checks
  P1-P4 in `tests/test_parity.py`. The reference fixtures,
  `tests/parity_fixtures.json` from the `parity fixtures` workflow, came in
  #191; until then the comparisons against them were skipped. P3f measures `passive_step` at solver
  rtol = atol 1e-11 (JJ, 7 Dec 2026), so its `rin_peak` reference moves from
  4.7621 to 4.7633 MΩ (native: 4.7567 to 4.7633); `tau` stays 0.1217 ms.
  `passive_step`'s own default (1e-8) and the tables that use it do not move.
  P2 runs the two-compartment model at rtol = atol 1e-11 (JJ, 7 Dec 2026), so
  native's `BinarySearch.m sine` value moves from 11563.11 to 11559.45 pA,
  exact's; of the P2 references, `rheobase two` moves most, 3850.634 to
  3850.766 pA (rel 3.4e-5). `two.RTOL` and `benchmark_search.py` do not move.
- The #28 port's shared constants (PR 3): `msoaxon-core`'s `consts` module
  holds the stimulus, spike-test and search constants Python and the crate
  share, and a test holds all 17 equal to Python's. Results unchanged.
- The #28 port's segment rules (PR 4): `msoaxon-core`'s `segments` module
  has `breakpoints`, `input_end` and `pre_stimulus_is_quiet`, equal to
  `_solve`'s on every argument `tests/test_segments.py` tries (P5). The
  Rust delay search and trials (PRs 10 and 14c) rebuild each run's edges
  with them; Python still computes the breakpoints the whole-run driver
  (PR 5) runs between. Results unchanged.
- The #28 port's searches (PR 8): `msoaxon-core`'s `searches` module holds
  `smallest_firing`, `crossing` and `smallest_crossing`, generic over the
  response, and `msoaxon_fast` exposes them. A test holds them to probe the
  same inputs as `_bisect`'s, in the same order (P7).
- Tests for the gaps the #28 port's mutation checks left (#219): a bilateral
  `axon_spike_height`, `initiation_fractions`' node, the 0.5 settled-stop
  fraction in native trials, settled "two" pair trials, and `batch` over
  `spike_probability`. Results unchanged.

### Deprecated

- The 37 old names the new API replaces (plan row 15c, #231, #238): 15 in
  `coincidence`, 9 in `resonance`, 4 each in `measure` and `somatic` and 3 in
  `initiation` (`coincidence.threshold`, `resonance.scan`,
  `measure.passive_step`, `somatic.rheobase`, `initiation.find_spikes`, ...),
  and `threshold.binary_search` and `_dispatch.run_model`.
  Each still works and returns what it returned; a call from outside msoaxon
  warns `DeprecationWarning`, at the caller's line, naming the new name. So
  do the re-exports `msoaxon.find_spikes`, `msoaxon.group_fractions` and
  `msoaxon.sustained_input`. They go in 2.0.0. `calibrate_gna2`, added above,
  is one of the 37: call `calibrated_gna2`. No result moves
  (`tests/test_deprecated.py`).
- Of those, `threshold.binary_search` (`BinarySearch.m`'s halving search) is
  now `threshold.halving_threshold`, with the same arguments and the same
  values, and `_dispatch.run_model` gives way to `msoaxon.run` (#238).

### Changed

- No script calls a deprecated name (#231, #234), which
  `tests/test_deprecated.py` checks. The new names take no `mode`, so a
  script's `--mode` reaches them through `MSOAXON_MODE`. No result moves.

- `PYTHON.md`'s "Port contract", "Fast mode" and "Native mode" describe the
  crate as it stands, and its current-use text and examples call the new API's
  names (plan row 16, #233). The port's plan and its progress table are
  [`docs/design/rust-port.md`](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/design/rust-port.md) (#178, #225).

- The crate is split (#28 port, PR 1, #180): `rust/msoaxon-core` holds the
  models and the integrator without pyo3, and `msoaxon-fast` is the PyO3
  binding over it. Results unchanged.

- CI: the 95% coverage floor applies to the pure-Python and native runs'
  combined data, in a `coverage` job of its own (#223); the pure-Python macOS
  and Windows jobs have 20 minutes, not 10 (#224); `pytest-fast` also runs on
  macOS x86_64, and tests and lints `msoaxon-core` (#179, #180).

- Native mode runs `coincidence.threshold`'s search over a
  `synaptic.PairSource` whole in Rust (#28 port, PR 14d, first half), so
  `coincidence.prepulse_thresholds` does too: one "Events" run's setup at
  amplitude 1 (`_dispatch.search`), with the run's leading events, the
  pre-pulses and the IPSG, held at their peaks
  (`msoaxon_fast.Integrator.hold_events`) while each probe sets the pair's.
  Every threshold is unchanged to the bit, on both models, with pre-pulses
  before and after the pair, other g_pre, delays, nodes and EPSG kinetics,
  and with an IPSG or a bilateral pair (`tests/test_driver.py`). A default
  `prepulse_thresholds` call (four thresholds) takes 15 ms in place of
  30 ms on "two" and 345 ms in place of 367 ms on "multi" (median, one
  BLAS thread, linux x86_64). Any other event source still probes from
  Python, a subclass of `PairSource` included: Rust scales the last two
  events, and a subclass may put the pair elsewhere (#220).

- Native mode computes `coincidence.half_width` in Rust (#28 port, PR 14d):
  `msoaxon-core`'s `half_width` module finds the first threshold above
  `(1 + margin)` times the first and interpolates with the crate's port of
  `np.interp` (`Table::interp`'s segment step, now shared), raising what the
  Python raises (IndexError on no thresholds, np.interp's ValueErrors on a
  short `delays` or the `[-1:1]` slice of a negative first threshold). The
  width is numpy's to the bit on 3,000 random curves, on `threshold_curve`
  output of both models and on the edge cases (`tests/test_fast.py`). A
  float32 or int margin stays in numpy. One call on a 16-point curve takes
  0.5 us in place of 2.3 us; it was never a cost.

- Native mode runs `coincidence.trial_spikes`' trials in Rust (#28 port, PR
  14c, first half), and with it `bilateral_probability`,
  `fibre_window_trials`, `itd_sweep` and `probability_trials` with events:
  each task of up to 16 event lists is one call (`_dispatch.event_trials`),
  which sets each list's events on one run and rebuilds its edges, quiet
  prefix and settled stop as Python would. Every trial's spike and end
  time are the per-trial runs' to the bit, and every protocol's result is
  unchanged (`tests/test_driver.py`). On a loaded 4-core machine, one
  worker: 6.4 to 6.0 ms a trial (multi), 1.04 to 0.76 ms (two).

- Native mode runs `resonance.sine_threshold`'s and
  `resonance.epsg_train_threshold`'s searches whole in Rust (#28 port, PR
  14b), as the coincident threshold's and rheobase's: one run's setup
  (`_dispatch.search`), each probe setting the amplitude. An "Events"
  stimulus can now take its run's `I` that way too: every peak is rescaled
  from the table, as building it would. Every threshold is unchanged to the
  bit (`tests/test_driver.py`). `impedance` stays one run and a numpy
  least-squares fit, and `scan` and `subthreshold` call these.

- Native mode reads `initiation.find_spikes` in Rust (#28 port, PR 14a):
  `msoaxon_fast.find_spikes` finds each 60 mV upstroke, its steepest
  rise by a parabola through the dV/dt peak, and the eligible compartment
  that led it, as numpy does. The spikes are numpy's to the bit on the runs
  in `tests/test_initiation.py`, uneven noisy traces included. On a 100 ms
  run with 25 spikes the readout takes 7 ms against 110 ms. The square is
  `pow`, as numpy's `x**2` is; `x*x` differs in the last bit for about 1
  value in 1,000, and the tests would not catch that change. The sweep in
  `scripts/initiation_site.py` gives the same table in native and exact
  mode (run with one BLAS thread).

- Native mode runs `somatic.rheobase`'s step search whole in Rust (#28 port,
  PR 11): it sets up the step's run once (`_dispatch.search`) and
  `msoaxon_fast.Integrator.smallest_crossing` runs the search on it, with
  `_bisect.smallest_crossing`'s `descent` (rheobase's 2.0), which
  `_fast.NativeSearch` now passes on. Every rheobase is unchanged to the bit
  (`tests/test_driver.py`); a two-compartment rheobase takes 13 ms in place
  of 15. Under `events=` it stays in Python. `_dispatch.search` now returns
  None before running anything outside native mode: in exact and fast mode
  the searches of PRs 9 and 10 ran their quiet prefix once more than the
  Python search, and the criterion table's run counts are exact again.

- Native mode's `somatic.spike_amplitude` takes its spline from Rust (#28
  port, PR 12): `msoaxon-core`'s `spline` module is scipy's not-a-knot
  `CubicSpline`, built as scipy builds it (the slopes by LAPACK's `dgtsv`
  elimination, `x**2` by libm's `pow`) and evaluated as `PPoly` evaluates;
  `msoaxon_fast.cubic_spline` exposes it. It equals scipy to rel 1e-12 on
  random data and on the solver's samples (`tests/test_spline.py`), and to
  the bit on linux x86_64 from four points up, so every amplitude there is
  unchanged. The other modes keep scipy.

- Native mode runs `threshold.binary_search`'s halving searches whole in
  Rust (#28 port, PR 14): `threshold._point` sets up each sweep point's run
  once (`_dispatch.search`) and `msoaxon_fast.Integrator.halving` runs
  BinarySearch.m's search (`searches::halving`, `threshold._search`'s
  loop) on it, setting each probe's amplitude. Every threshold is unchanged
  to the bit, and the P4 jpg grid still matches; each search is about 14
  runs, so the time barely moves. `msoaxon-core` also ports
  `spiking.matlab_round` (`searches::matlab_round`, held to Python's on
  10,500 values); the rounding of the results stays in Python.

- Native mode runs `coincidence.probability_trials`' EPSG-pair trials in
  Rust, 16 a call (#28 port, PR 14c): the noise is still drawn in Python
  from the seed, and `msoaxon_fast.Integrator.pair_trials` sets each trial's
  amplitude and both onsets (`set_pair`, which replaces PR 10's `set_stop`)
  on one run's right-hand side, solves its quiet prefix and rebuilds its
  edges and settled stop as Python would. Every trial's yes/no and end time
  are unchanged to the bit (`tests/test_driver.py`: both models, other nodes,
  the bilateral pair, with and without noise, signed delays, either onset
  order, an amplitude at a 1e-9 threshold, settled stops on and off). A two-compartment trial takes about 0.45 ms, not 0.7 ms; a multi
  trial about 7.2 ms, not 7.7 ms (its time is in the solves; linux x86_64,
  shared machine). Event trials (`events=`, `dt_inh`, `inh`) run as
  `trial_spikes`' do (above).

- Native mode runs `coincidence.window`'s delay search whole in Rust (#28
  port, PR 10): `_dispatch.search`'s run, set up at delay 0, now also offers
  `delay()`, and `msoaxon_fast.Integrator.delay_crossing` moves the second
  EPSG on the same right-hand side for each probe, rebuilds that run's edges
  and settled stop with the crate's `segments` rules, and runs
  `_bisect.crossing`'s search in `msoaxon-core`. Every width is unchanged to
  the bit; one `window("two", 0.2)` delay search takes 8.4 ms, not 15.0 ms,
  and one `window("multi", 0.2)` 77 ms, not 86 ms (its time is in the
  solves; linux x86_64). Event sources (`window_edges`, `best_delay`) still
  search over the delay from Python.

- Native mode runs `coincidence.threshold`'s EPSG-pair searches whole in
  Rust (#28 port, PR 9; `threshold_curve` too): the runs of a search differ
  only in the amplitude, so Python sets up one run (`_dispatch.search`, a
  private `_decide="search"` through `run_model`) and
  `msoaxon_fast.Integrator.smallest_crossing` sets each probe's amplitude on
  the same right-hand side and runs `_bisect.smallest_crossing`'s search in
  `msoaxon-core`. Every threshold is unchanged to the bit; the 13 pair
  searches of `benchmark_search.py` take 0.82 s, not 1.14 s (median of 5,
  linux x86_64). Event-driven searches (`events=`) still probe from Python,
  except over a `synaptic.PairSource` (PR 14d, above), and
  `benchmark_search.py` no longer counts the runs of a Rust search
  (`--check` searches from Python).

- Native mode decides the searches' runs in Rust (#28 port, PR 7):
  `_dispatch.spikes` and `response` pass a private `_decide=True` through
  `run_model` to `mso_axon`/`two_cpt` and `_solve.integrate`, which return a
  `_solve.Decision` (spiked, peak, t_last) instead of (t, x). In native
  mode Rust reads the run (`msoaxon_fast.Integrator.decide_segments`), so no
  trajectory crosses the binding; the other modes read their arrays with
  `_solve.spike_decision`, the rule `_dispatch._margin_run` applied before.
  Every decision and search value is unchanged to the bit
  (`benchmark_search.py`'s 31 values; `tests/test_driver.py`). A
  `run_model` stand-in that returns (t, x) is still read the same way.

- Native mode's pre-stimulus prefix cache is in Rust (#28 port, PR 6):
  `msoaxon-core`'s `quiet` module, 64 prefixes, oldest dropped first, keyed
  as `_solve._QUIET_CACHE` (the model settings pickled, y0, b and the
  tolerances by their bits). Exact and fast mode keep the dict, with its
  own 64, so a process that mixes modes holds up to 128. Results
  unchanged to the bit, and `benchmark_search.py`'s 20 searches hit it as
  often as the dict (277 lookups, 5 misses). `_solve.quiet_cache_len()` and
  `_solve.clear_quiet_cache()` cover both caches, and the tests and
  `scripts/phase0_harness.py` use them in place of the dict.

- Native mode runs each model run's segment loop in Rust (#28 port, PR 5):
  `_solve.integrate` makes one call to
  `msoaxon_fast.Integrator.run_segments` for every segment after the cached
  pre-stimulus prefix, not one call per segment. Every computed result is
  unchanged to the bit (`tests/test_driver.py` holds it to the Python loop
  for every golden case and stop). The P1 port test in
  `tests/test_parity.py` is no longer an expected failure. A diffsol failure
  is still `RuntimeError("integration failed on [a, b]: diffsol: ...")`, but
  Rust raises it directly, without a chained `ValueError`, and prints a and b
  as floats (`[5.0, 5.1]`, where the other modes print the edges as given,
  `[5, 5.1]`).

- `_bisect`'s log-space prediction takes `math.log` and `math.exp`, not
  numpy's (JJ, 9 Dec 2026), so Python and the Rust searches (PR 8) probe the
  same inputs: numpy's vector `exp` differs from libm's in the last bit for
  about 3% of arguments. Of the parity references, 2 of P2's 31 values move,
  by rel 2.3e-12 at most, and 4 of P3's 26, by rel 3.2e-13 at most.

- Native mode is about 20% faster on `benchmark_search.py`'s 20 searches
  (1.99 s to 1.60 s, median of 5, linux x86_64), with every computed
  result unchanged to the bit on that machine (#28). The settled event's
  root computes only the voltages' rates, through the same code as the
  right-hand side (`eval_v`), not the whole right-hand side; the tree
  solver reads the Newton matrix in place and walks the gates without a
  division per gate. The two models share one copy of the gating kinetics
  and of the Events, Synaptic and EPSG input construction in
  `msoaxon-core`. One message changes: when more than one `Events` table
  column has the wrong length, the multi-compartment model now names `k`
  first, as the two-compartment model always did.
- CI: the macOS `msoaxon-fast` wheels build in a workflow of their own,
  `wheels-macos.yml`, so a lost or queued macOS runner no longer holds up the
  Linux and Windows wheels on a pull request (#222). Both wheel workflows now
  also run on pushes to main and nightly. A `v*` tag still builds all five
  wheels in one run of `wheels.yml` and attaches them to its release.
- CI: pytest spreads the tests with `--dist worksteal` (#243, the first step
  of #230), and the Python 3.12 `pytest` job, which also runs the slow script
  tests, has 30 minutes, not 20 (#244). The same tests run.

### Fixed

- Native mode no longer fails when two breakpoints nearly coincide. Onsets
  more than 0 but less than about 1e-13 ms apart at t = 5 raised
  `RuntimeError: integration failed on [...]: ... Stop time is at the
  current state time`, because diffsol cannot step to a stop time within
  100 eps (|t| + |h|) of the current one. The minimiser behind
  `coincidence.lowest_threshold` can try such delays, which stopped the full
  `scripts/inhibition_window.py`. The Rust integrator now crosses a segment
  that short with one Euler step, events included. The breakpoints are
  still Python's, and every run that worked keeps its steps bit for bit
  (#239).

- Native mode no longer gives up on long runs whose Newton failures add up.
  diffsol counts them over a whole solve and stopped at the 51st, although
  every step had recovered: some 200 ms `Synaptic` runs with doubled myelin
  capacitance raised `RuntimeError: integration failed on [...]: ...
  Exceeded maximum number of nonlinear solver failures (51)` (#245), and so
  did the default two-compartment cell at 876 ms of a 1500 ms run. The
  limit of 50 now applies to each step. Every run that worked keeps its
  steps bit for bit.

- `PYTHON.md`'s initiation-site table gave 350 Hz at `gE` 1.04e8 as 1%
  (201 spikes). The sweep finds 1 distal spike in 201, 0.5%, which rounds
  to 0% as the table's other cells do; it now reads 0%. Nothing computed
  moves.

- The Synaptic conductance table no longer depends on how many BLAS threads
  the machine has. Its two `np.convolve` calls are BLAS dot products, and
  OpenBLAS splits them differently with more threads, which changed up to
  7,427 of a table's values by up to 8e-16 relative. `synaptic._table` now
  runs them on one BLAS thread through `threadpoolctl`, a new dependency.
  This also stops pool workers each starting a BLAS thread per core: one
  200 ms run at 200 Hz took 245 s that way against about 2 s. A Synaptic
  result computed on a multi-core machine can move in its last digits; the
  golden traces still pass. Single-threaded OpenBLAS can still pick a
  different kernel on a different CPU, so the bits are fixed per machine,
  not across machines.

- `_fast.self_check` samples `two._rhs` against `msoaxon_fast.TwoCptRhs` on
  three configurations (an EPSG pair into node 3's soma; a step into node 5's
  axon on Goldwyn et al 2019's calibration; two "Events" at node 4 with KLT
  replaced by a leak), 24 states by default, beside the 45-compartment port's
  24, and takes `port="multi"` or `"two"` for one port alone. The first-run
  `DriftWarning` reports each port, so a `two_cpt` run's warning now says
  whether the code that run uses was bit-identical here, where it used to
  report on the 45-compartment port alone (#168). The `pytest-fast` jobs
  print the self-check per port.
- `PYTHON.md`, criterion table: the 45-compartment row's 3% window is 201.2 →
  199.8 µs and its rheobase 3784 → 3850 pA (+1.7%), not 201.1 → 199.7 and
  3785 → 3852 (+1.8%), remeasured in exact mode; the other cells and the Myoga
  and 0.5% window bullets hold. The "about 7% more simulations at 50%" bullet
  now says what it counts: the table's coincident threshold, 3% window and
  rheobase searches through `_dispatch.run_model`, 95 → 106 simulations over
  the three models (12% more), per model and per search; `tests/test_criterion.py`
  pins the two-compartment counts.
- `PYTHON.md`, Na availability: the 45-compartment −58 mV rows are rerun with
  #128's soma-only rebalance (`scripts/na_availability.py --mode exact`):
  rheobase 5602 and 6835 pA (were 5289 and 6438), 3% windows 132 and 127 µs
  (137 and 133), a steady rest so Rin is measurable (0.57 and 0.56 MΩ), and
  the somatic peaks move by up to 1.2 mV. The bullets quoting them follow
  (rheobase +48%, not +39%). The other twelve rows are unchanged.
- `PYTHON.md`, three claims that could not be reproduced as written (#171)
  now name what they measure: the noisy-trial check of the coincidence window
  is `TwoCpt.m` at the 3% margin, where `probability_trials`' default noise
  (3% amplitude CV, 15 µs jitter) gives an 80% peak and a width 11% wider
  than `window()`'s (was "near 85%", "about 10%");
  `scripts/coincidence_window.py` now runs that second noisy check too and
  saves it as `noisy_check_default_noise`. The EPSG-train minimum is 13.9%
  (45-compartment) and 12.3% (`TwoCpt.m`) below the 100 Hz threshold (was
  "12–14%", unnamed) and the 100 Hz sine threshold is 2.8× and 3.0× its
  minimum (was "2.8×"); `scripts/resonance.py` prints each resonant arm's
  dip. Both were measured in native mode, which the text says.
- `two_cpt` and `two.get_params` raise `ValueError` naming the argument for
  a `v0`, `r1`, `tau_est`, `gC`, `area_ratio`, `gNa2` or `gKHT` that is not
  finite, and for an `r1` or `tau_est` that is not > 0 (every capacitance and
  conductance is a multiple of them): `tau_est must be > 0, got 0.0`, as
  `multi.membrane` reports `axon_rest`. `tau_est=0`, `tau_est=nan` and
  `gNa2=inf` used to run on to numpy's `LinAlgError` in 1.12.0's rest check,
  after `RuntimeWarning`s from `two._rhs`, with no argument named (#170).
- `PYTHON.md`, "Spike criterion": the margin is node minus soma at the same
  instant, so at a rebalanced rest other than −68 mV
  (`membrane(rebalance_rest=True)`, where the axon keeps `axon_rest`) it
  includes the compartments' resting offset. On the −58 mV cell node 3 rests
  0.170 mV below the soma (1.7% of the 10 mV) and node 45 9.87 mV below it;
  removing node 3's offset would lower that cell's rheobase by about 0.25%
  (5602 → 5588 pA at V½ −62.5, 6835 → 6816 at −77; native, `rel_tol` 1e-4).
  The Na availability −58 mV rows were measured with the offset in the
  margin and stay; the comment on `_common.FACTOR` points there (#135).
- `PYTHON.md`'s "2-compartment, Goldwyn 2019 calibration" rows (the 167 µs
  window, 26.35 nS threshold, 20.2 mV spike and 2070 pA rheobase) and the
  sentences quoting them are relabelled "`TwoCpt.m` at Goldwyn's passive
  targets" or `GOLDWYN_2019`, and "Lineage" tabulates what the preset keeps
  from `TwoCpt.m` against Goldwyn et al 2019's model (somatic Na, h, `gNa2`
  119 nS, E_K −90 mV, E_Na 69 mV; KHT 0 is the one thing it drops). The
  preset, its numbers and the golden traces are unchanged; the comment on
  `two.GOLDWYN_2019` says the same (#162).
- `PYTHON.md`, the `gNa2` quirk: records #163's decisions: a helper that
  calibrates `gNa2` to a target threshold for any `v0` and node
  (`calibrate_gna2`, above), and `GOLDWYN_2019` keeping 119 nS at −58 mV, as
  `TwoCpt.m` has it. The calibrated values are given beside it: 62.76 nS for
  `TwoCpt.m`'s own passive targets, 66.5 nS for the preset's (JJ, 30 Nov and
  6 Dec 2026). No default moves (#163).

## 1.12.1 (7 Nov 2026)

Fixes to 1.12.0's `UnstableRestWarning` for `two_cpt`. No published number
moves.

### Fixed

- Pool workers adopt the parent's warning filters for msoaxon's warnings
  (`_parallel.warning_filters`), so `warnings.simplefilter("ignore",
  msoaxon.UnstableRestWarning)` also silences a search's runs in a
  `process_pool`, where `two_cpt` warns. Only `PYTHONWARNINGS` did before.
  The same goes for `DriftWarning`.
- The warning names the run's own node and rest. The cache keeps the leading
  eigenvalue, not the message, so two nodes given the same parameters by
  explicit knobs no longer share one node's text.
- `two.py`'s comment on the threshold said frozen gates give zero
  eigenvalues; none do. It now gives the measured gap: stable rests lead at
  −0.0028 to −0.0033 /ms, the least unstable found at +0.0088 /ms (node 32,
  −65 mV). The tests now pin the eigenvalue, the warning's caller, its node,
  that rest and the cache key.
- `PYTHON.md`: the passive-step peak is 4.8690 and 4.8711 MΩ (exact and native,
  at the default −2 pA step), not 4.867 and 4.869, and settled to three digits;
  the 1e-6 `tau` on the default grid is 0.1135 ms, not 0.1133. 1.12.0's entry
  below says `tau` keeps its value at 1e-10: that holds on the 20001-point grid
  only (0.1187 at 1e-8, 0.1189 at 1e-10 on the default). Node 4 is unstable at
  −55 and −50 mV, now listed.

## 1.12.0 (7 Nov 2026)

`two_cpt` now runs at the 45-compartment model's solver tolerance and, with the
extension, in native mode, which makes the searches' two-compartment runs about
60 times faster. Its published numbers move a little and 23 of its golden traces
with them, by at most 0.027 mV; the 45-compartment model's do not. At an unstable
rest (nodes from 6 outward at −58 mV, for example) exact and native results can
differ by tens of mV, and `two_cpt` now warns.

### Added

- `two_cpt(..., mode=...)`: the two-compartment model gets the Rust
  right-hand side (`rust/src/two.rs`, `msoaxon_fast.TwoCptRhs`) and the
  native integrator, with the modes of `mso_axon`; `_dispatch.run_model`
  passes `mode` to both models. Fast runs are bit-identical to `"exact"` on
  darwin-arm64; the mode is part of `two_cpt`'s quiet-prefix key (#108).
- `two_cpt` issues `UnstableRestWarning`, in every mode, when the leading
  eigenvalue at its starting state has a positive real part. The class moves to
  `_common`; `multi.UnstableRestWarning` and `msoaxon.UnstableRestWarning` are
  the same class (#108).

### Changed

- `two.RTOL` and `two.ATOL` are 1e-8, not `TwoCpt.m`'s 1e-6: at 1e-6 native and
  exact differ by about the golden tolerance, and which runs cross it depends on
  the platform. In exact mode the passive-step `tau` goes from 0.1137 to 0.1197
  ms on a grid of 20001 points, its value at 1e-10 too, the 3% window from 198.9
  to 199.0 µs, Goldwyn's from 167.2 to 167.4 µs and the subthreshold resonance
  from 354 to 355 Hz; the somatic spike's `max_step` spread of up to 0.11 mV goes
  to 0 (#108).
- `two_cpt`'s default mode is `mso_axon`'s: `MSOAXON_MODE` if set, else `"native"`
  with the extension and `"exact"` without it (#108).
- `rust/src/integrate.rs` runs over a `Model` trait (`MultiRhs` with the
  tree solver, `TwoCptRhs` with faer's sparse LU) (#108).
- `tests/test_golden.py` passes `mode` to the two-compartment cases too, so
  their `"exact"` runs stay exact under any `MSOAXON_MODE`, and now also runs
  them in fast and native mode (#108).
- `--mode` in `scripts/na_availability.py`, `scripts/event_protocols.py` and
  `scripts/inhibition_window.py` now applies to both models (#108).

### Fixed

- Native mode capped every step at `max_step` except possibly the first of
  a segment: diffsol's initial-step heuristic can pick a longer one when the
  cap is small. The first stop time now follows the step it chose (#108).
- `spike_height`'s cache key has the effective mode for `two_cpt` too, so a
  height computed under one `MSOAXON_MODE` isn't served under another (#108).
- Native `two_cpt` with a sine input and `SynParams(f=None)` raises `TypeError`,
  as exact mode does, instead of running with no stimulus (#108).

## 1.11.0 (6 Nov 2026)

The two-compartment model's KHT is corrected, so its published numbers move a
little and 17 of its golden traces with them; the 45-compartment model's do not.
`membrane()` also gets the knobs for the cell-to-cell diversity the papers name
(#82) and `multi.with_axon` the axon geometry (#81); their defaults are today's
literals, so those two move nothing. `PYTHON.md` gains model-description tables
and one agreement contract (#86).

### Fixed

- `two.py`'s `gKHT` comes from the resting fractions like every other
  conductance: KHT's 0.46% share of the 45-compartment soma's resting conductance,
  823 nS at -68 mV and 156 nS at -58 mV, not `TwoCpt.m`'s 0.0114 nS, a probable
  slip that left KHT with no effect. The leak gives up that share and KHT's current
  at rest is subtracted, so the conductances still sum to the total and rest stays
  at `v0`. Rheobase goes from 3846 to 3851 pA and from 1961 to 1963 pA at -58 mV,
  the coincident threshold from 47.72 to 47.76 nS, the 3% window from 199.0 to
  198.9 µs and the somatic spike at 2× from 13.0 to 12.9 mV. `TwoCpt.m` is
  unchanged.

### Added

- `multi.with_axon(...)`, a `Morphology` builder for the axon geometry that
  `constants.py` folds into `SA`, `cap` and `g_ax`: internode length,
  diameter, node length, AIS length and start, myelin capacitance, per-pair
  `internode_scale` and `node_scale` vectors for distal shortening, and
  `hold_ld` to hold or free L/d. At the defaults every array is bit-identical
  to `LUMPED`'s (pinned in `tests/test_axon_geometry.py`), so no number and
  no golden trace moves. `ais_start > 0` inserts a hillock and the numbering
  stays physical, so every later compartment moves up by one and the analyses
  warn that their default `node=3` is then the proximal AIS. Python only; Rust
  still takes the arrays. The sweeps in #81 stay open.
- `membrane(ih_density_scale=, ih_vhalf=, ih_tau_scale=)` for the h current's
  density, half-activation and time constant, `na_act_vhalf=` and
  `na_act_slope=` for the Na activation curve, `dendrite_kht_scale=` for KHT
  in the dendrites (a multiple of the somatic density, the same along them as
  in Nabel et al. 2019; the default 0 keeps them without), and `temperature=`
  with `q10=` and `q10_conductance=`: Q10 factors on every gate's time constant
  and every voltage-gated density, relative to the model's 35 C. Fast and native
  modes honour all of them through the gating constants and arrays they already
  take (`rust/` is unchanged). `Membrane.key` and `describe()` carry the knobs.
  No MSO Q10 has been measured: the defaults 3 and 2 are Rothman & Manis 2003's.
- `constants.minf`, `ainf` and the six `tau*` functions take the midpoint,
  slope or rate factor as optional arguments.
- `two_cpt` and `two.get_params` take `gKHT=`. `GOLDWYN_2019` sets it to 0, since
  Goldwyn's model has none.
- `PYTHON.md` has a model description per model (45-compartment,
  two-compartment, dendritic variant): the shared gates and currents, then
  every parameter with its value, units and source, read from the code, in
  the manner of Nordlie, Gewaltig & Plesser 2009. One "Agreement contract"
  paragraph states the cross-platform tolerance and cites Lopes et al. 2022;
  the passages that said it piecemeal now point to it. Docs only, no result
  moves. Refs #86.

## 1.10.0 (2 Nov 2026)

The figures are redrawn to one style (#137): paper-width PNG plus PDF,
one model-to-colour map, units on every axis (#138), no non-measurement
drawn as data (#136), a JSON beside every figure that `--replot` redraws
(#139), a reproducible threshold composite (#140) and trace figures that
mark the compared values (#141). Arguments no cell or search can use now
raise a `ValueError` (#72), and `describe()` names `klt_to_leak` (#129).
No published number moves: every input that is now refused used to fail
or return a meaningless result, and the golden traces are bit-identical.

### Added

- `msoaxon/msoaxon.mplstyle`, the figures' shared style (8 pt text, 7 pt
  ticks and legends, no top or right spines, constrained layout, 300 dpi,
  text kept as text in PDFs), and in `msoaxon.plotting`: `use_style()`,
  `agg()`, `figure(width="single" | "double" | inches)` at 3.4 or 7.0 in,
  `save(fig, path)` writing PNG and PDF (SVG on request), `units()` (µs,
  MΩ), `panel_label()` and `threshold_ratio_panel()` (#137).
- Every figure has a JSON that redraws it: `plotting.save(..., data=,
  args=)` writes `<name>.json` beside the images, with a `meta` entry (the
  script, its arguments, `git describe` or the package version, and the
  model mode), and each plotting script takes `--replot JSON` to redraw
  from it without simulating. The threshold sweeps write
  `<stim>_thresholds_cpt<node>.json`; `somatic_spike.json` keeps the
  traces, `dendrites.json` panel B's waveforms and panel E's curves, and
  `combine_all.py --out` writes the runs it draws (thinned to at most 2000
  samples, `plotting.thin`). Drawn arrays are rounded to 6 significant
  digits (`plotting.compact`); results already in the JSON are not. The
  dendrites figure names its variant (KLT setting, dendrite Ra) in its
  title (#139).

### Changed

- Every plotting script and `plotting.graphing` / `threshold_figure` draw
  through `plotting.figure` and write through `plotting.save`: figures are
  7.0 in wide (3.4 in for a threshold panel), at 300 dpi, with a PDF beside
  each PNG. `coincidence_window.py` panel A and `dendrites.py` panel E share
  one function. Display only; no computed number changes (#137).
- The configuration in `FiresWithoutInputError` and `spike_height`
  messages names `klt_to_leak` in `mem=membrane(...)`, read from the
  morphology's key where the setting lives; no result changes (#129).
- Arguments no cell or search can use raise a `ValueError` naming the
  argument, before any simulation: `coincidence.window` and
  `window_edges` with `margin <= 0` (the delay search assumes the input
  spikes at its best delay), `half_width` with `margin < 0`, a float
  spike criterion `<= 0` (`ZeroDivisionError` or `inf` before),
  `multi.with_dendrites` with `n_seg`, `length` or `diameter <= 0`,
  `mso_axon` and `two_cpt` with `t_end <= 0` or `max_step <= 0`
  (`mso_axon(max_step=0)` silently ran with its default),
  `two_cpt(r1 <= 0)`, and `SynParams` with equal or non-positive
  `epsg_tau` (NaN conductances before) (#72).
- `spiking.matlab_round(x, digits)` with `digits > 0` divides by
  `10 ** digits`, so `matlab_round(0.3, 1)` is 0.3, not
  0.30000000000000004; `digits <= 0`, the only values the package uses,
  is unchanged bit for bit (#72).
- Coverage floor (`fail_under`) raised from 90 to 95, just under
  the 96.1% the full suite measures without the Rust extension, as
  CI's coverage job runs (#72).
- Docs: `coincidence.window`'s run count, `Morphology.g_na`'s note on
  `membrane()`, the #41 note and an over-long line in this file, and
  `ruff.toml`'s header (#72).
- One colour per model in every figure, colour-blind safe (Okabe-Ito,
  `plotting.COLOURS`: 45-compartment `#0072B2`, TwoCpt.m `#D55E00`,
  Goldwyn 2019 `#009E73`); a model's variants (KLT replaced, frozen or
  removed, rest rebalanced, dendritic) keep its colour and differ by line
  style (`plotting.model_style`). Ordered parameters (rheobase multiple,
  Multigraph node, dendritic site, Goldwyn's coupling strengths) use one
  sequential map (`plotting.sequential`), with the soma in black.
  Legends that covered data moved below their panels; every axis names its
  unit, with µs, µm and MΩ glyphs (`plotting.glyphs`), and EPSG
  thresholds are in nS per EPSG. Display only (#138).
- `making_threshold_graphs.py` writes the 2 x 4 composite
  `thresholds_overview.png` (and PDF, JSON) as its main output: one column
  per stimulus, one row per `--node` (now repeatable, default 3 and 5),
  the rows of a column on one y axis, a residual strip under each panel
  ((two - multi) / multi in percent, `plotting.threshold_residual`), and
  the ramp's and sine's optima marked (`plotting.mark_minimum`). It is
  drawn by `plotting.threshold_grid`. The single panels need
  `--per-stimulus`. `SWEEPS` entries are a `Sweep` named tuple carrying
  the units; the EPSG-pair delay is drawn in µs, as in the coincidence
  figures, and the two-compartment curve is dashed so the
  45-compartment curve shows where they agree. Same thresholds, same
  search (#140).
- Trace figures show the event and the compared values (#141):
  `plotting.graphing` draws a few ms around the first trace to rise 10 mV
  (`plotting.event_window`; `window=None` or `combine_all.py --full` for the
  whole run, `--window T0 T1` for any), shares the y axis between panels
  that compare voltages, draws the soma thin on top, titles every panel
  the same way, gives Multigraph a colour bar for node order, and draws
  `Contour` as a compartment-by-time heat map. `somatic_spike.png` aligns
  each trace at its inflection point, brackets the amplitude, and draws
  Scott et al 2005's values as a band or lines. `resonance.png` marks
  each model's resonances, with their offsets from Mikiel-Hunter et al
  2016 in the legend, and labels its log axes with plain numbers
  (`plotting.plain_log_ticks`). `dendrites.png` panel E marks each
  curve's 3% half-width and half Myoga's 221 µs window. Display only.

### Fixed

- Threshold figures no longer draw a search's ceiling as a measurement:
  a point equal to `max_I` ("no threshold found") is a hollow marker on a
  labelled dotted line, unjoined to the curve, and every point has a
  marker, with the search's rounding (10 pA, 1 for EPSGpair) under the
  title. New `plotting.ceiling_mask` and `plotting.plot_thresholds` (#136).
- The coupling plane's colour scales span at least 10% of their median
  (`plotting.colour_limits`) instead of stretching a 2 µs spread over the
  whole map, and a coarse grid writes each cell's value (#136).
- `coincidence_window.png` draws `window()`'s widths in a strip under the
  probability panel instead of at invented heights on the probability
  axis, and gives each noisy-trial probability a 95% Wilson interval
  (`plotting.wilson_interval`, `plotting.width_strip`), with the trial
  count in the legend. Display only; no computed number changes (#136).

## 1.9.0 (29 Oct 2026)

`rebalance_rest=True` no longer builds a cell that fires on its own (#128):
it rebalances the soma and AIS to `v0` and leaves the axon at its own rest,
and every rebalanced membrane is checked for a stable rest. The repository
is renamed `msoaxon` (formerly Comparison-2-Axon-Models). The golden traces
are bit-identical, since their rebalances at −68 mV take the old uniform
path, and no tolerance moved. Only a rebalance away from −68 mV starts from
a different state.

### Added

- `axon_rest` on `multi.membrane` (default `None`, meaning
  `multi.AXON_REST = -68.0`): the rest the axon's internodes and nodes are
  rebalanced to. `axon_rest=v0` rebalances the whole cable as before; it is
  the last field of `Membrane.key` (#134).
- `multi.UnstableRestWarning` and `multi.rest_jacobian(mem)`: a rebalanced
  membrane is linearised at its rest and warns, naming the compartment
  family of the growing mode, when the leading eigenvalue's real part is
  positive. About 17 ms per new setting, cached after (#134).
- `Membrane.v_rest`: the root-found steady state when the soma and axon
  rests differ, which `initial_state` starts from (#134).

### Changed

- `rebalance_rest=True` rebalances the soma, the AIS and any dendrites to
  `v0`, and the axon to `axon_rest`. A whole cable rebalanced above
  −60.54 mV put the nodes past their Hopf bifurcation and fired at 461 Hz
  with no input; the soma-only cell at −58 mV is stable (#134).
- `klt_to_leak` with a non-uniform rest substitutes KLT at each
  compartment's own rest; the uniform case is unchanged bit for bit (#134).
- `scripts/na_availability.py`'s `ripple()` watches every compartment
  against its own rest, not only the soma (#134).
- The docs and PyPI trusted publisher name the repository `msoaxon` (#142).

### Known

- The spike criterion (node minus soma, 10 mV) assumes a shared rest. With
  the soma-only rebalance at −58 mV, node 3 rests 0.17 mV below the soma,
  which raises rheobase by about 0.25%. Left unchanged, because changing it
  moves published numbers (#134).

## 1.8.0 (27 Oct 2026)

Phase 1's third round, three lanes reviewed and merged in parallel: native
mode becomes the default, the two-compartment model can trade its KLT for a
leak that keeps rest, and the coupling plane of Goldwyn et al. 2019 gets its
sweep. The golden traces, the 28 pinned thresholds and the benchmark's 300
runs hold in every mode and no tolerance moved. Under the new default the
results move within the solver tolerance (at most 0.31 of the golden
tolerance over the 15 golden cases, with every last-time equal); `mode="fast"`
or `MSOAXON_MODE=fast` gives the previous numbers bit for bit.

### Added

- `klt_to_leak` (`"chord"` | `"slope"` | `None`) on `two_cpt` and
  `two.get_params`, replacing the soma's and the axon's KLT by a leak that
  keeps rest; no existing result changes (#132).
- `scripts/coupling_plane.py`: the two-compartment window and threshold over
  the (forward, backward) coupling plane of Goldwyn et al. 2019, with the
  45-compartment model located on it (#84). A cell counts as spiking only
  with a spike of at least 30 mV, since graded responses also clear the
  10 mV criterion. `--quick`, `--step`, `--ceiling`, `--mode`, `--workers`;
  saves `figures/coupling_plane/coupling_plane.{png,json}`. With
  `tests/test_coupling_plane.py` and the plane-sweep protocol in PYTHON.md
  under the free two-compartment coupling (#130).

### Changed

- `mode="native"` (diffsol's BDF in Rust) is now the default whenever the
  `msoaxon-fast` extension is installed (#106). Results move within the
  solver tolerance; `mode="fast"` and `mode="exact"`, or
  `MSOAXON_MODE=fast|exact`, give the previous results. Without the
  extension the default is still `"exact"` (#131).
- A diffsol failure in native mode raises
  `RuntimeError("integration failed on [a, b]: diffsol: ...")`, like
  scipy's in the other modes, instead of `ValueError`. Both DriftWarnings
  name the new default (#131).
- `scripts/inhibition_window.py` builds its equal-leak column from
  `membrane(klt_to_leak="chord")` instead of its own helper (printed tables
  unchanged; JSON digits differ at 1e-7) and adds the two-compartment
  equal-leak column; `scripts/resonance.py` adds two-compartment
  substitution arms (#132).

## 1.7.0 (26 Oct 2026)

Phase 1's second round and the three Python lanes from the 25 October
literature review, reviewed and merged in parallel: native mode fills its
Jacobian analytically, the searches take event lists, the two-compartment
model's coupling and Na availability are free parameters, inhibition is an
event with a timing axis, and the resonance protocol replaces the old
half-wave-sine row. Model results are unchanged: fast stays bit-identical
to the reference on darwin-arm64, the golden traces, the 28 pinned
thresholds and the benchmark's 300 runs hold in every mode, no tolerance
moved, and the default mode is still `"fast"`.

### Added

- `events=` on `coincidence.threshold`, `threshold_curve`, `window`,
  `probability_trials` and `somatic.fires`, `response`, `rheobase`: an
  event tuple or an event source (a callable giving the events for a delay
  and an amplitude); calls without it are unchanged. On top of it:
  `coincidence.window_edges`, `best_delay`, `trial_spikes`,
  `bilateral_probability`, `fibre_window_trials`, `itd_sweep`,
  `prepulse_thresholds`; `synaptic.PairSource`, `Fixed`, `fibre_events`,
  `bilateral_events`, `current_event`, `epsc_train`;
  `measure.curve_summary`, `train_rin`; and `scripts/event_protocols.py`
  for the fibre-drive, pre-pulse, EPSC-train and ITD protocols (#78).
- Inhibition as an event: `synaptic.ipsg`, `synaptic.Inhibition`,
  `PairSource(inh=...)`, and `dt_inh` / `inh` on `coincidence.window` and
  `probability_trials` (`inh_jitter` on the latter), with
  `scripts/inhibition_window.py` (#77).
- Keyword-only `gC`, `couple12`, `couple21`, `area_ratio`, `klt1`, `klt2`,
  `h1`, `h2`, `na1` and `gNa2` on `two_cpt` and `two.get_params`, each
  defaulting to the `node` lookup's value, validated before any run (#84);
  `soma_na_vhalf` and `axon_na_vhalf` on the same (default −62.5 mV),
  `TwoCptParams.na_vhalf1` and `na_vhalf2`, and `scripts/na_availability.py`
  for the rest × Na V½ 2 × 2 of both models (#79).
- `msoaxon.resonance` (the soma's impedance, and the sine-train and
  EPSG-train thresholds over frequency), `scripts/resonance.py`, and
  `membrane(klt_to_leak="chord" | "slope")`, which replaces KLT by a leak
  that keeps the rest potential; the default membrane is unchanged (#83).

### Changed

- Native mode fills the BDF Jacobian analytically (`MultiRhs::jacobian`)
  instead of by forward differences: the same steps on the EPSGpair and
  step harness cases (the Synaptic goldens move by a few steps, within
  tolerance), about 8–10% less CPU per run, and an exact Jacobian where the
  old fill was off by up to 1.5e-4 relative (#105).
- PYTHON.md: the "Best frequency for half-wave sine input" row is replaced
  by subthreshold, spike and EPSG-train resonance rows against
  Mikiel-Hunter et al. 2016, with a Resonance section that says why the
  model's frequencies sit 1.3–1.5× above the paper's; the two-compartment
  keyword table and the proposed Na-availability 2 × 2 are documented.
- CI: the `pytest` job's timeout is 20 minutes; the 3.12 slow-test run,
  which runs every script's `--quick` smoke test without the Rust
  extension, outgrew 10.

## 1.6.0 (26 Oct 2026)

Phase 1 of the Rust port (#28), three parallel lanes: the `"Events"` stimulus
joins the Rust right-hand side, native mode meets the 8x bar with a structured
Newton solve, and CI builds the crate on every wheel platform with a cache.
Model results are unchanged: fast stays bit-identical to the reference on
darwin-arm64, the golden traces, the 28 pinned thresholds and the benchmark's
300 runs hold in every mode, and the default mode is still `"fast"`.

### Added

- `mode="fast"` and `mode="native"` run the `"Events"` stimulus in the Rust
  right-hand side instead of falling back to `"exact"` with a warning: the
  event table goes to Rust whole and each event is evaluated at its own
  compartment in numpy's summation order, so fast is bit-identical to
  `"exact"` on darwin-arm64 and native agrees within the golden tolerance
  (#107).
- Native mode solves the Newton matrix directly on the model's
  tree-plus-diagonal structure, with faer's sparse LU as the fallback (none
  occurs on the golden cases or the benchmark). The integrator is about 1.4x
  faster and a threshold search about 8x faster than fast mode (0.121 s
  against the 0.963 s baseline; the coincidence window 8.8x). PYTHON.md's
  "Native mode" section describes the solve and the `max_step` emulation
  (#105).

### Changed

- Native mode bounds `max_step` through the step controller's growth limits
  rather than a stop-time hop at every capped step, so a capped 110 ms step
  refactorises 1492 times instead of 13008; uncapped runs take the same steps
  as before (#105).
- `rust/Cargo.toml` depends on `diffsol-la =0.3.0` directly (the linear-solver
  trait diffsol does not re-export).
- CI: `Swatinem/rust-cache` in the fast and wheel jobs (second-run job times
  about halved), the `prototype/diffsol-real` crate built and tested on
  ubuntu, [`prototype/diffsol-probe`](https://github.com/JJBalisan/msoaxon/tree/v2.0.0rc1/prototype/diffsol-probe) frozen as a snapshot, and the fast jobs
  run on Windows and linux-aarch64 too, so native mode has run on every wheel
  target (#106, #109, #113, #114). On linux-aarch64 Rust fuses the
  multiply-add in `interp` and numpy's build does not, one ulp apart; the
  non-bitwise comparison allows 1e-15 absolute for it.

### Fixed

- Native mode: a non-terminal root crossed in the step before a stop time no
  longer panics inside diffsol (`StopTimeBeforeCurrentTime`); the stop time is
  re-armed after every root (#106).
- `prototype/diffsol-real` builds against the merged `core.rs` again
  (its stimulus spec lacked the new `events` field), which is what its
  new CI step exists to catch (#113).

## 1.5.0 (26 Oct 2026)

The first release with the Rust integrator (#28, Phase 0 and lane D): an
opt-in `mode="native"` that runs the whole 45-compartment integration in Rust,
a fix to the synaptic inputs' driving force that changes results for off-soma
synaptic runs only, and the Phase 0 tooling. The golden traces, the 28 pinned
thresholds, the somatic table and the benchmark's 300 runs are unchanged in
every mode, and the default mode stays `"fast"`.

### Added

- `mode="native"` (or `MSOAXON_MODE=native`): the Rust right-hand side under a
  Rust BDF integrator (diffsol 0.18.0, pure Rust) takes the whole time loop
  out of Python; `mso_axon` still splits the run at the stimulus breakpoints
  and keeps the pre-stimulus cache. It agrees with the reference within the
  solver tolerance on every golden trace (`tests/test_golden.py` runs each
  multi case in native too, at most 31% of the tolerance consumed, `t_last`
  exact), `benchmark_search --check` flips none of its 300 spike decisions,
  and thresholds and windows run 7.2x / 7.9x faster than fast mode. Opt-in:
  the default stays `"fast"` until #106; `"Events"` falls back to `"exact"`
  in native as in fast (#107). PYTHON.md gains "Native mode: the BDF
  integrator in Rust" (#102).
- `scripts/phase0_harness.py`: golden-margin, search-timing and step-count
  measurements per mode, the baseline the integrator is judged by (#101).
- [`prototype/diffsol-probe/`](https://github.com/JJBalisan/msoaxon/tree/v2.0.0rc1/prototype/diffsol-probe) and `prototype/diffsol-real/`: the Phase 0 probe
  (a toy system with the model's sparsity and its REPORT.md) and the E1
  experiment crate (diffsol over the real right-hand side). Reference code,
  not shipped behaviour (#100, #104).

### Changed

- The Rust right-hand side lives in a pyo3-free `rust/src/core.rs` with a
  thin binding in `lib.rs`, and the crate also builds as an rlib. No
  behaviour change (#99).
- The `msoaxon-fast` crate depends on diffsol, pinned at `=0.18.0` until
  #110: the extension grows from 0.70 to 1.85 MB (about 1.15 MB more per
  wheel), a clean build takes about ten times longer (about 100 s on an M1
  Max), and `rust/Cargo.lock` holds 162 crates, all pure Rust with
  permissive licences.

### Fixed

- `Synaptic` and `SynapticPair` inputs at `input_node != 1` drove their
  compartment with the soma's driving force, `V[0] - VsynE`, in the
  reference and, bit for bit, in the Rust port. Both now use the input
  compartment's voltage, in the same evaluation order, so fast stays
  bit-identical to exact. Every golden synaptic case has `input_node=1`, so
  the golden traces are unchanged; results change only for off-soma synaptic
  runs. The native Jacobian pattern drops the entry the bug had required
  (#103).

## 1.4.0 (25 Oct 2026)

The last batch before the Rust port (#28): a general synaptic input, a
measurement of where spikes start, two corrected helpers, documentation
brought up to the 25 Oct 2026 literature review, and a CI that can hold long
port runs. Model results are unchanged: the golden traces, the 28 pinned
thresholds, the somatic table and the benchmark's 300 runs all hold. Only
`measure.passive_step` on a membrane that is not rest-balanced returns
different, now correct, numbers.

### Added

- `stim_type="Events"` for both models: a list of synaptic conductance events
  (`msoaxon.Event`, in `SynParams.events`), each with its own onset,
  compartment, peak, kinetics and reversal, so inhibitory and multi-fibre
  inputs can be composed; every onset is a breakpoint and the settled stop and
  quiet-prefix cache apply. It sits beside the EPSG stimuli rather than
  replacing them, whose float order the golden traces pin; a single event is
  bit-identical to `EPSG`. `mode="fast"` falls back to `"exact"` with a
  warning until the Rust side follows (#78).
- `msoaxon.initiation`: reads which compartment of the 45-compartment model
  fires first for each spike (`find_spikes`, `group_fractions`,
  `sustained_input`), with `scripts/initiation_site.py` sweeping input
  frequency and conductance. PYTHON.md's spike initiation row is now a
  measurement: the AIS for an EPSG pair, and 1–8% of spikes at node 1 or 2
  under sustained input at the default drive (#80).

### Changed

- The Rust toolchain is pinned to 1.99.1 (`rust/rust-toolchain.toml`,
  `rust-version`, and the CI and wheels workflows) so compiler releases cannot
  change CI results or the extension's bits unasked.
- CI: every job has a `timeout-minutes`, runners are pinned (`ubuntu-24.04`,
  `macos-26`, `windows-2025-vs2026`), and the suite also runs on Windows and
  Python 3.14. The two tests that need a forkserver context are skipped on
  Windows (#70).
- PYTHON.md follows the 25 Oct 2026 literature review: the "Missing relative
  to current models" list names each remaining gap with its issue; the
  input-resistance benchmark names the membrane behind each value (2.4 / 4.7
  MΩ rebalanced, 2.5 / 4.8 MΩ default); the best-frequency row compares
  against Mikiel-Hunter 2016's 285 / 317 Hz; the coincidence-window findings,
  the `soma_na_vhalf` note (33% of somatic Na inactivated at rest against
  Scott 2010's 92%) and the dendrites section carry their literature targets;
  and a section documents the event-list input (#87).

### Fixed

- `measure.passive_step` gave wrong input resistance and time constant on a
  membrane that is not rest-balanced (61 / 69 MΩ and τ 0 for the default
  membrane, instead of about 2.5 / 4.8 MΩ and 0.12 ms) and for a positive
  step current: it subtracted `v0` rather than the drift-free baseline and
  assumed a negative step. It now subtracts an identical run without the
  step, works for either sign of `I`, and raises `ValueError` for `I == 0`.
  Results on rest-balanced membranes, and so the dendrites table, are
  unchanged (#68).
- `coincidence.threshold`, `threshold_curve`, `window`, `somatic.rheobase`
  and `threshold.binary_search` raise `ValueError` for a `guess`, `rel_tol`,
  `delay_tol` or `zoom` that is not > 0 (and `_bisect.smallest_crossing` for
  a `descent` not > 1), instead of searching for ever (#69).

## 1.3.3 (23 Oct 2026)

Preparation for the Rust port (#28): every number the port must copy has one
source, the solver driver's rules have direct tests, and the Rust right-hand
side takes its constants from Python. Results are bit-identical; one NaN edge
far outside any script's reach is fixed.

### Changed

- The magic numbers shared by the Python models and the Rust port are named
  once: `_solve.RAMP_RISE`, `EPSG_TAIL`, `SETTLED_FRACTION` and
  `SPIKE_TEST_FRACTION`; the solver tolerances and step sizes (`multi.RTOL`,
  `ATOL`, `MAX_STEP_FRACTION`; `two.RTOL`, `ATOL`, `MAX_STEP`); the search
  constants in `_bisect` (`PREDICT_MARGIN`, `STALL_PROBES`, `PEAK_FLOOR`,
  `LOG_SLOPE`, `MIN_STEP_UP`); `synaptic.EPSG_NORM`; and the analysis
  defaults `START`, `T_END`, `FACTOR`, now defined in `_common` and
  re-exported by `coincidence`, `threshold` and `somatic`. Each holds exactly
  the literal it replaced (#28).
- `_common.Stimulus` carries the ramp `slope`, `t_top` and `t_end_local`,
  the sine `two_pi_f` and the EPSG `inv_peak`, computed once per run instead
  of on every right-hand side call, with the operand order the inline
  expressions had. `multi.initial_state` and `two.initial_state` build the
  initial state; `_dispatch.axon_column` replaces three copies of the
  compared-column rule, and `spikes` and `response` share one body (#28).
- The Rust right-hand side (`msoaxon-fast`) no longer holds its own copies of
  the reversal potentials or the gating-kinetics constants: `multi.V_NA`,
  `V_K`, `V_H`, `constants._P_TEMP` / `_A_TEMP` and the literals of the
  gating functions are passed in by `_fast` when a run is built, so a change
  in Python can no longer be mistaken for hardware drift by the self-check.
  `msoaxon_fast.interp` exposes the port's `np.interp` for the tests (#28,
  #71).
- `cargo test` runs in the `pytest-fast` CI job: nine crate tests, among them
  a bit-exact guard on one right-hand-side evaluation and the interpolation
  edge cases (#71).

### Fixed

- `synaptic.epsg_unitary` returned `nan` for onsets more than about 71 ms in
  the past (35 ms for a 0.05 ms rise), which crashed both models for an
  EPSGpair whose second onset was 80 ms after the first. It now returns
  `-0.0`, as it already did for slightly negative times; every reachable
  value is unchanged bit for bit, and `Epsg::unitary` in the Rust port does
  the same (#71).

### Removed

- The unreachable midpoint branch in `_bisect.crossing` (#71).

### Tests

- `tests/test_solve.py` pins the solver driver's rules: `breakpoints`,
  `input_end` for every stimulus, `pre_stimulus_is_quiet`, `spike_event`,
  `settled_event`, `interp_g`, and the two/multi quiet-prefix difference
  (#71).
- `tests/test_analysis.py` pins `epsg_unitary` after, just before and far
  before onset, and an EPSGpair 80 ms apart on both models (#71).
- `tests/test_somatic.py` gives each somatic table point its own tolerance
  from the measured `max_step` spread: 0.1 and 0.25 mV for the 2-compartment
  1.5x and 3x points, 0.06 mV elsewhere (#28).
- PYTHON.md gains a "Port contract" section: which tests survive a new
  integrator, which retire, which can flip, and the Python-only behaviour the
  port must reproduce or keep (#28).

## 1.3.2 (23 Oct 2026)

Housekeeping; results are unchanged. The parameter bundles become typed
dataclasses, the worker pool and `spiking()` get a public, checked
interface, and the Rust crate takes the package's version from here on.

### Changed

- The parameter bundles are frozen dataclasses with typed, documented
  fields: `_common.Stimulus`, `multi.Morphology`, `multi.Membrane` and
  `two.TwoCptParams` replace the `types.SimpleNamespace` objects. Attribute
  names and the cache keys are unchanged, so results are bit-identical
  (golden traces, `tests/test_settled.py`, the fast-mode BITWISE tests and
  `_fast.self_check`); `two._rhs` is about 4% faster. `tests/test_params.py`
  pins frozenness, identity hashing and the key tuples (#42).
- The Na conductance expression `g * m**4 * (0.993 * h + 0.007)` is written
  once, as `constants.na_open(m, h, g)`, with the evaluation order every copy
  had (#45).
- `msoaxon.process_pool` and `msoaxon.map_tasks` are public, re-exported
  from the package; the analysis scripts use them instead of the private
  `msoaxon._parallel` (#45).
- `spiking.spiking` accepts `model="two"` or `"multi"` (and the `"Two"` /
  `"Mult"` aliases of the port) and raises `ValueError` for any other name
  instead of treating it as the 45-compartment model (#45).
- `msoaxon-fast` carries the same version as `msoaxon`, bumped in the same
  release PR, so release wheels are named after the release;
  `tests/test_version.py` keeps `rust/pyproject.toml`, `rust/Cargo.toml` and
  `rust/Cargo.lock` in step with the package. The wheels workflow can publish
  to PyPI by trusted publishing, but stays off until the `PUBLISH_PYPI`
  repository variable is `true` (PYTHON.md "Fast mode" has the steps) (#57).
- Internal: `_fast.effective` and `_fast.resolve` lose their always-true
  `covered` parameter, left over from #37 (#45).

### Fixed

- Threshold searches that climb to their ceiling no longer emit numpy
  `overflow` RuntimeWarnings: `_bisect._predict`'s log-amplitude
  extrapolation along a flat curve overflows `np.exp`, which is now
  suppressed where it happens; the returned `inf` ("does not reach the
  criterion") is unchanged, and so are the searches (#45).

### Notes

- Those overflow warnings (e.g. a 30 mV criterion with Goldwyn's
  calibration) never came from the model: `smallest_crossing` clamps the
  prediction's `inf` to 2x, so every result before the fix was already
  right (#45).

## 1.3.1 (23 Oct 2026)

The published somatic spike table moves: `spike_amplitude`'s inflection
pick is now stable across platforms, and the old values turn out to have
been artefacts of the old pick. Everything else (golden traces, thresholds,
windows, script outputs) is unchanged.

### Fixed

- `somatic.spike_amplitude` picks the inflection from the second derivative
  of a cubic spline through the solver's own samples, evaluated on the 1 us
  grid, instead of the argmax of a twice-differentiated linear interpolant.
  The old pick turned every solver step into a tooth of d2V/dt2 and the
  argmax into a lottery over the teeth, so it followed the solver's step
  placement: the dendrotoxin row at 1.5x rheobase gave 25.08 mV on macOS and
  25.97 mV on the Linux runners, and under small `max_step` changes the
  2-compartment 2x value spread 12.8-17.6 mV. The published table changes
  with the pick (at 1.5x / 2x / 3x rheobase): 45-compartment 7.4 / 13.3 /
  18.2 mV (was 7.6 / 13.4 / 19.4), 2-compartment 6.4 / 13.0 / 17.8 mV (was
  6.2 / 15.6 / 17.6), dendrotoxin 25.4 / 28.2 / 31.7 mV (was 25.1 / 27.9 /
  31.9), and the dendritic variants' rows in PYTHON.md likewise. The new
  values move by at most 0.06 mV under the same step changes (0.2 mV for the
  2-compartment 3x point), and the dendrotoxin test is pinned to 0.1 mV
  instead of bounded (#56).

### Changed

- `scripts/coincidence_window.py` and `scripts/dendrites.py` search each
  delay-0 threshold once and share it between the windows (`threshold0=`)
  and the curves: 18 searches become 6, and 12 become 5, for 130 and 82
  fewer simulations per full run. `coincidence_window.py` and
  `scripts/making_threshold_graphs.py` queue all their curve points and
  sweeps on the shared pool at once instead of draining it between batches.
  Every JSON output is byte-identical; the wall-clock gain is within noise,
  since the windows now wait for the delay-0 job (#43).
- `synaptic.synaptic()` caches its table on `(t_end, freq, gE, random_in)`,
  the fields that fix the waveform, in a 16-entry cache, and returns
  read-only arrays (#43).

### Docs

- README.md is a short landing page: what the repo is, quick start, the
  scripts, and a table of the historical `.m` files with their Python
  replacements. It replaces the 2019 to-do fragments and the unused
  Zilany/Bruce/Carney note (#44).
- Stale descriptions corrected: the `coincidence` module docstring
  (predictive search, not bisection), the "simulations per point" counts in
  `making_threshold_graphs.py` (about 8 for EPSGpair, about 14 for the other
  sweeps) and PYTHON.md (about 10 per threshold on average, at most 13).
  MATLAB-era claims in `constants.py`, `multi.py` and `_bisect.py` now say
  that the golden traces, not bit-identity with MATLAB, pin the results
  (#44).
- PYTHON.md prose is wrapped to about 80 columns, with no wording changes
  (#44).

## 1.3.0 (23 Oct 2026)

Results are unchanged: the golden traces, thresholds, windows and the
somatic table keep their numbers. `spike_amplitude` gains a flag, the
`somatic` and BinarySearch.m searches gain model keywords, three bad inputs
fail early, and fast mode ships as wheels.

### Added

- `model_kw` on `somatic.fires`, `response`, `rheobase` and
  `spike_amplitude`, and on `threshold.binary_search`, passed to the models
  per call the way `coincidence.threshold` does: `mode`, `morph`,
  `model_type`, `max_step` and, for "two", `r1`/`tau_est`. `mem=` stays as
  a shorthand for `model_kw={"mem": ...}` and raises if given both ways.
  Goldwyn's rheobase (2070 pA) is now reproducible through the public API,
  `somatic.rheobase("two", v0=-58, model_kw={"r1": 8.5, "tau_est": 0.34})`
  (#40, #29).
- Prebuilt `msoaxon-fast` wheels (Linux x86_64 and aarch64, macOS arm64 and
  x86_64, Windows x86_64; one abi3 wheel per platform covers Python
  3.11-3.13) are built, smoke-tested and attached to each GitHub release by
  `.github/workflows/wheels.yml`, so fast mode no longer needs cargo;
  PYTHON.md says how to install one. The 0.1.0 wheels are also on the
  1.2.1 release, whose crate is identical (#39).

### Fixed

- `somatic.spike_amplitude` no longer returns a number when the soma has
  no distinct inflection: about 0 mV at 10x rheobase, where the axon crosses
  the criterion before the inflection window opens, and inflated 9-12 mV at
  1.05x and 1.2x, a smooth hump. The result carries a `distinct` flag; when
  it is False, `amplitude`, `t_inflection` and `v_inflection` are None while
  `peak_above_rest`, `t_spike` and `trace` stay valid. The inflection counts
  as distinct when the d2V/dt2 peak in the search window is the largest
  before the spike peak, is not at a window edge, and is at least
  `somatic.D2_MIN` = 100 mV/ms^2. PYTHON.md states the valid range, about
  1.35x to 4.5x rheobase for the multi and two models; the published 1.5x,
  2x and 3x values are unchanged (#38).
- `two_cpt` and `mso_axon` reject a `ramp` or `ramp2` with `stop <= start`
  with `ValueError("ramp needs stop > start")` before any mode dispatch;
  `stop == start` used to raise `ZeroDivisionError` and `stop < start` gave
  a negative slope silently (#37).
- `coincidence.window()` returns `(nan, th0)` when the threshold is not
  finite (nothing fires up to the ceiling, e.g. a fixed 30 mV criterion
  with Goldwyn's calibration) instead of failing inside scipy with
  `ValueError: array must not contain infs or NaNs` (#37).

### Changed

- `threshold.sweep_setting("Synaptic", ...)`, and so
  `binary_search("Synaptic", ...)`, raise "not supported" like
  `SynapticPair`; MATLAB's pinned `I = 0` only ever reported the ceiling
  (#37).
- Fast mode has no ramp exception any more: `_fast.covers()` is gone and
  every configuration `multi._rhs` handles runs in `mode="fast"` (#37).

### Tests

- `tests/test_threshold_search.py` pins `threshold._search`'s probe
  sequence, returned value and run count with a fake predicate, including
  the never-fires case (#46).
- `tests/conftest.py` adds a `fresh_quiet_cache` fixture; the quiet-prefix
  cache tests use it instead of clearing `_solve._QUIET_CACHE` by hand
  (#46).
- pytest runs with `--strict-markers`, so a misspelt marker fails instead
  of silently running in the `-m "not slow"` jobs (#46).
- The dendrotoxin spike-amplitude test bounds the 1.5x and 3x amplitudes
  (20-40 mV) instead of pinning them: Linux gives 25.97 mV at 1.5x where
  macOS gives 25.08, so that membrane's inflection pick is platform
  sensitive at about 1 mV; the PYTHON.md dendrotoxin row (25.1, 31.9 mV)
  is from macOS (#38).

## 1.2.1 (13 Oct 2026)

Tests and housekeeping only; results are unchanged.

### Tests

- A slow regression test pins all 28 EPSG-pair thresholds of the jpg grid
  (`making_threshold_graphs.py --only EPSGpair --jpg-grid`: delays 0-0.6
  ms, nodes 3 and 5, both models) exactly, as multiples of q = 150/128,
  guarding `threshold.binary_search`'s halving output. It replaces the test
  that pinned two of them. The table also records each point's value in
  the repo's MATLAB jpgs: 20 of 28 match and the other 8 are one output
  (2q) away, as history rather than a requirement. The script's EPSG-pair
  grid moved into `epsgpair_grid()` so the test runs the same grid.

### Notes

- 1.2.0's "13 runs instead of 11" for the 45-compartment, model-EPSG 3%
  window counts the delay search's probes; counting `window()`'s
  `max_delay` probe as well gives 14. #41 looked at whether the hedge
  should apply to that search and closed it as accepted, with no change:
  other hedge values save that one window and move others by one run.
- `msoAxon.m~`, a tracked editor backup that differs from `msoAxon.m`, is
  kept as part of the historical record (an earlier draft of the 45-CPT
  model); README.md now says so, and `*~` is ignored so no new backups get
  committed (#45).

## 1.2.0 (13 Oct 2026)

### Changed

- The predictive (B4) search no longer bisects right after a prediction
  overshoots: it probes a quarter of the bracket back from the overshoot
  (`_bisect.HEDGE`), which usually lands just short of the threshold and
  gives the next prediction a close point. The bilateral-dendrite threshold
  at 0.3 ms delay takes 13 runs instead of 17 (bisection: 15); the twelve
  benchmark thresholds take 125 instead of 145, and none takes more. The
  twelve windows of coincidence_window.py take 113 instead of 120, though
  one (45-compartment, model EPSG, 3%) takes 13 instead of 11.
  Thresholds and windows move within their search tolerances (benchmark
  thresholds by at most 3.2e-5 relative, rel_tol 1e-4; the twelve windows
  of coincidence_window.py by at most 0.08 us, delay_tol 0.1 us); the
  golden traces and single runs are unchanged (#18).
- The settled stop computes only the voltage derivatives it checks
  (`multi._dv`, `two._dv`), not the whole right-hand side. In exact mode a
  check costs about 20 µs instead of 81 µs (45-CPT) and 4 µs instead of
  13 µs (2-CPT). The settled checks fall from 11% to 3% of the 45-CPT
  BinarySearch.m ramp point (factor 30), which runs about 7% faster; the
  2-CPT ramp point gains about 3% and an EPSG-pair threshold search about
  1%. Event values, stop times, trajectories, thresholds and run counts are
  identical. `_rhs` itself is unchanged. Fast mode keeps slicing the Rust
  right-hand side: all its settled checks cost under 2% of that ramp point,
  too little for a Rust dV-only entry point to save a measurable amount.
- `somatic.rheobase` uses the predictive (B4) search
  (`_bisect.smallest_crossing`) instead of yes/no bisection. Near rheobase
  the multi and two step responses rise smoothly through the 10 mV
  criterion (9.96 mV at 0.9999x, 10.02 at 1.00005x; the spike takes off
  1-2% above), as the EPSG pairs do: with the overshoot hedge above,
  rheobase takes 10 runs instead of 15 for both multi and two. With KLT
  blocked the response is all or none (0.3 mV just below, a 15 mV spike
  just above); there the search makes exactly bisection's 19 runs, to the
  same value. Rheobase moves
  within rel_tol (multi 3784.180 -> 3784.101 pA, -2.1e-5; two 3845.947 ->
  3845.990 pA, +1.1e-5; KLT blocked unchanged), and rheobase now depends on
  the search, so this is a minor version (#19).

### Added

- `somatic.response()`: a step run's (spiked, peak axon - soma).
- `descent=` on `_bisect.smallest_crossing`: the first step down when the
  guess spikes (default 1.25, unchanged; rheobase uses 2) (#19).

## 1.1.0 (12 Oct 2026)

### Added

- `mode="fast"`: the 45-compartment right-hand side (`multi._rhs`) in Rust,
  as the optional `fast` extra (`uv sync --extra fast`, needs cargo; the
  `msoaxon-fast` package in `rust/`). scipy's BDF solver is unchanged. Single
  runs, thresholds and windows are about 2.7 times faster on an M1 Max. The
  port covers every stimulus, the chain and dendrite morphologies,
  `membrane()` overrides and every model type (#30).
- `mode=` on `mso_axon` and `_dispatch.run_model` (so also in `model_kw`):
  `"exact"` runs the numpy reference, `"fast"` the Rust port. The default is
  `"fast"` when the extension is installed, else `"exact"`; the
  `MSOAXON_MODE` environment variable overrides it, in pool workers too
  (#30).
- `msoaxon.DriftWarning`, issued once per process at the first fast run.
  The run self-checks the port against numpy on 24 states and says whether
  it was bit-identical on this machine: it is on darwin-arm64, and on other
  hardware it may differ in the last bits (#30).
- CI: a `pytest-fast` job on Linux and macOS lints the crate (`cargo fmt`,
  `clippy -D warnings`), builds it and runs the suite in fast mode (#30).

## 1.0.0 (12 Oct 2026)

The first versioned release, and the first in which the Python package,
not the MATLAB code, is the reference.

### Decisions

- Python is the reference. The `.m` files stay as the historical original,
  and MATLAB compatibility is no longer a requirement (#17, #25).
- The predictive (B4) search's thresholds and windows are the reference
  values. They differ from MATLAB's bisection by less than 0.4 µs and
  1e-4 relative (#17).
- The settled stop stays on (#20). `fitExp.m` will not be ported (#22).
- Results are hardware agnostic: tests compare against relative
  tolerances, and the golden traces use one tier on every platform (#26).

### Added

- `criterion=` on the coincidence and somatic searches. A float is an
  absolute criterion in mV (default 10.0), and `coincidence.Relative(f)` is
  a fraction of each configuration's own spike height, from the new cached
  `coincidence.spike_height()`. PYTHON.md explains why 10 mV stays the
  default, with the Goldwyn caveat (#21, #29).
- `_bisect.FiresWithoutInputError`: a search on a cell that fires with no
  input raises, naming the configuration and suggesting
  `rebalance_rest=True`. Before, the threshold search looped for ever and
  the rheobase search returned about 0 (#27).
- `msoaxon.__version__`.
- CI: `ruff check` is enforced (#25), and a macOS (arm64) job runs next to
  Linux (#26).

### Changed

- Full type annotations across `msoaxon/` and `scripts/` (#25).
- Reassigning `coincidence.FACTOR` or `somatic.FACTOR` at runtime no longer
  changes the searches; pass `criterion=` instead (#29).

## 0.1.0 (Sep 2026, untagged)

The Python port of the MATLAB model comparison (#1–#24): both models,
every stimulus, the threshold sweeps and graphs, the literature comparison,
dendrites, the somatic spike, the B4 search, and the Google-style refactor
with golden-trace tests.
