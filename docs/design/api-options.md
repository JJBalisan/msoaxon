# New Python API: options for JJ (plan row 15a)

Status: answered by JJ, 9 Dec 2026 (see `rust-port-decisions.md`): the
recommended option on every card except API1 and API2, where JJ chose (c).
No code. Plan row 15a of
`docs/design/rust-port.md` (D2b, N2); written against `main` at v1.12.1.
15b builds the chosen API over the crate in native mode, with the #88 batch
entry point (N4b); 15c deprecates the old names and moves the scripts.

## Summary: one card per decision

| # | Decision | Options | Recommended |
|---|---|---|---|
| API1 | What the new API covers | (a) a core of 10 entry points + `msoaxon.protocols` for the rest; (b) the core only, the rest left as they are; (c) a new name for every public function | (a) |
| API2 | Where the names live | (a) top level `msoaxon.<name>`; (b) a subpackage `msoaxon.api`; (c) new names inside today's topic modules | (a) |
| API3 | How the entry points are named | (a) the quantity (`rheobase`, `coincidence_window`); (b) a verb (`find_rheobase`); (c) today's names, moved | (a) |
| API4 | How the model and its options are passed | (a) frozen model objects `Multi(...)`, `Two(...)`; (b) a model string and flat keywords; (c) a model string and one `model_kw` dict, as now | (a) |
| API5 | What the entry points return | (a) a float, or a NamedTuple when there are several numbers; (b) frozen dataclasses; (c) floats, tuples, arrays and dicts as now | (a) |
| API6 | Units in argument names | (a) bare names, units in the docstring, as now; (b) unit suffixes (`delay_ms`) | (a) |
| API7 | How the solver mode is chosen | (a) no `mode` argument; `MSOAXON_MODE` until 2.0; (b) a `mode=` keyword on every entry point; (c) a process-wide setter | (a) |
| API8 | The #88 batch entry point's shape | (a) `batch(quantity, cells)`: rows in, rows out; (b) a grid object `Sweep`; (c) every entry point takes a list of cells | (a) |
| API9 | Seeds in a batch | (a) one base seed, spawned per row; (b) a required `seed` per row; (c) a seed hashed from the row's parameters | (a) |

JJ answers each card with a letter, or with changes. The answers are
recorded in `docs/design/rust-port-decisions.md` and 15b follows them.

## 1. The problem

`msoaxon/__init__.py` re-exports the models (`mso_axon`, `two_cpt`), the
initiation readout, `Event`, `SynParams`, `process_pool`, `map_tasks` and
two warnings. The analyses are module functions: 15 in `coincidence`
(`threshold`, `threshold_curve`, `window`, `probability_trials`, ...), 4 in
`somatic` (`rheobase`, `spike_amplitude`, ...), `measure.passive_step`, the
`resonance` scans, `threshold.binary_search`. What is wrong for the port:

- D2b asks for a new, smaller API, chosen here from written options before
  any code (N2). The scripts, tests and published tables call the old names.
- The model is a string (`"multi"`, `"two"`) and its options travel three
  ways: `model_kw={...}` (`coincidence`, `somatic`, `resonance`),
  `**model_kw` (`measure`, `initiation.sustained_input`) and `mem=`
  (`somatic`). Scripts build the dict by hand
  (`scripts/na_availability.py:79-82`, `scripts/coupling_plane_ref.py:124`).
- `node` is the readout compartment for `"multi"` but the compartment whose
  coupling constants set the second compartment for `"two"`
  (`msoaxon/two.py:585`). `v0` is passed beside a `mem` built by
  `multi.membrane(v0, ...)` at its own rest; nothing checks they agree.
- The solver tolerance is a module global (`multi.RTOL`, `two.RTOL`, 1e-8);
  P2 and P3f run at 1e-11 by patching it (`scripts/parity.py:99-106`).
- `mode=` rides inside `model_kw`; D3a removes `"exact"` and `"fast"` at
  2.0, so each signature carrying it would change twice.
- Returns are floats, tuples, NamedTuples (`WindowEdges`), frozen
  dataclasses (`Fractions`), arrays and dicts (`passive_step`,
  `spike_amplitude`, the `resonance` scans).
- There is no batch entry point (N4b). The nearest pattern is
  `probability_trials`: it draws every trial from one `default_rng(seed)`
  in the parent, then maps the runs, so workers do not change the result.

Constraints every option keeps: the old names keep working, warning
`DeprecationWarning`, for one minor release (15c), and go with
`mode="exact"` in 2.0.0 (N1a); `mode="exact"` stays the reference until
retirement, the old names keeping `mode=` and their Python bodies (A3, D3a,
15b); seeds and Synaptic tables stay inputs to the crate, drawn and built
in Python (A6); plotting, the builders and the scripts stay in Python (A7,
D5); `mso_axon` and `two_cpt` keep their MATLAB argument order; units stay
mV, ms, nS, pA, MΩ.

## 2. The options

Sample calls show published numbers (`PYTHON.md`'s criterion table; P3):
45-compartment 48.01 nS, 201.2 µs, 3784 pA; 2-compartment 47.76 nS,
199.0 µs, 3851 pA; `rin_peak` 4.7633 MΩ at tolerance 1e-11.

### API1. What the new API covers

**(a) A core of 10 entry points, the rest in `msoaxon.protocols`
(recommended).** The core is what the scripts and the published tables use
most (section 3): `run`, `rheobase`, `spike_amplitude`,
`coincident_threshold`, `threshold_curve`, `coincidence_window`,
`spike_probability`, `passive_response`, `resonance_scan`,
`initiation_fractions`, plus `batch`. The specialised protocols
(`calibrate_gna2`, `prepulse_thresholds`, `itd_sweep`,
`fibre_window_trials`, `bilateral_probability`, `best_delay`,
`window_edges`, `train_rin`, `binary_search`, `fires`, `response`) and
the helpers (`half_width`, `curve_summary`, `trial_spikes`, ...) move to
`msoaxon.protocols` under their current names, with the core's model
argument.

```python
th = msoaxon.coincident_threshold(msoaxon.Multi(), delay=0.0)  # 48.01 nS
cal = protocols.calibrate_gna2(
    26.70, msoaxon.Two(params={"couple12": c12, "couple21": c21})
)
```

Trade-off: two places to look, each with one argument convention; the core
fits on one page of documentation.

**(b) The core only; the protocols stay where they are, undeprecated.**
Less to build in 15b and nothing for 15c to move in `event_protocols.py`
or `inhibition_window.py`. The protocols keep `model: str` and `model_kw`,
so the package has two conventions after 2.0, or a second rename later.

**(c) A new name for every public function.** One convention everywhere,
but about 40 new names, most called by one script each; 15b and 15c both
grow well past 400 lines.

### API2. Where the names live

**(a) Top level, `msoaxon.<name>` (recommended).** The old modules stay
as they are until 2.0 and are then deleted or reduced to what stays (the
builders, `synaptic`, `plotting`). The new names must not equal a submodule
name: importing the submodule `msoaxon.threshold` rebinds the package
attribute to the module, and `from msoaxon import threshold` (as
`scripts/benchmark_search.py` does) gets whichever is bound. This rules
out `threshold`, `measure`, `resonance`, `somatic`, `coincidence`,
`initiation`, `spiking`, `synaptic`; API3's names avoid them.

`rb = msoaxon.rheobase(msoaxon.Two())  # 3851 pA`. Trade-off: one import,
and old and new names never share a file; the top level grows from 14
names to about 30.

**(b) A subpackage, `msoaxon.api`.** No clash with module names, and the
split from the old names is plain. At 2.0 the prefix stays for good or
moves to the top level, a second rename.

**(c) New names inside the topic modules** (`coincidence.coincidence_window`
beside `coincidence.window`). The scripts' imports stay; each module holds
both generations until 2.0.

### API3. How the entry points are named

**(a) Name the quantity (recommended).** Reads as what comes back, and
matches the names already used in `PYTHON.md`'s tables.

| Today | (a) quantity | (b) verb |
|---|---|---|
| `_dispatch.run_model` | `run` | `simulate` |
| `somatic.rheobase` | `rheobase` | `find_rheobase` |
| `somatic.spike_amplitude` | `spike_amplitude` | `measure_spike_amplitude` |
| `coincidence.threshold` | `coincident_threshold` | `find_threshold` |
| `coincidence.threshold_curve` | `threshold_curve` | `find_threshold_curve` |
| `coincidence.window` | `coincidence_window` | `find_window` |
| `coincidence.probability_trials` | `spike_probability` | `simulate_trials` |
| `measure.passive_step` | `passive_response` | `measure_passive` |
| `resonance.subthreshold`, `spike_resonance`, `epsg_resonance` | `resonance_scan` | `scan_resonance` |
| `initiation.sustained_input` | `initiation_fractions` | `measure_initiation` |

Trade-off: a noun does not say whether the call searches (seconds) or runs
once (milliseconds); the docstring has to.

**(b) A verb prefix.** Says what the call does (`find_` searches,
`measure_` runs once); longer names, and a prefix rule to keep.

**(c) Today's names, moved** (`msoaxon.api.threshold`). Least to relearn;
`threshold` and `window` say less than the tables' names, and under
API2 (a) `threshold` clashes with the module.

### API4. How the model and its options are passed

**(a) Frozen model objects (recommended).** Two dataclasses, picklable (so
they cross a process pool) and hashable:

```python
@dataclass(frozen=True)
class Multi:
    v0: float = -68.0                   # rest [mV]; the Membrane is built at it
    node: int = 3                       # readout compartment, 1-indexed
    model_type: str = "active-full"
    morph: Morphology | None = None     # multi.with_dendrites(...), with_axon(...)
    membrane: Mapping[str, Any] | None = None  # keywords of multi.membrane(v0, ...)
    tol: float = 1e-8                   # rtol = atol of the BDF

@dataclass(frozen=True)
class Two:
    v0: float = -68.0
    node: int = 3                       # the compartment it stands for (two.py:585)
    model_type: str = "active-full"
    params: Mapping[str, float] | None = None  # two.get_params keywords: gC, gNa2, ...
    tol: float = 1e-8

Cell = Multi | Two
def rheobase(cell: Cell, *, criterion: Criterion = 10.0,
             rel_tol: float = 1e-4, events: EventsLike | None = None) -> float
def coincident_threshold(cell: Cell, delay: float = 0.0, *, epsg_tau=EPSG_TAU,
             input_node=1, input_node2=None, criterion=10.0, events=None,
             rel_tol=1e-4) -> float      # same keywords as coincidence.threshold
```

```python
scott = msoaxon.Multi(
    v0=-58.0, membrane={"soma_na_vhalf": -77.0, "rebalance_rest": True}
)
msoaxon.rheobase(scott)
msoaxon.coincidence_window(
    msoaxon.Two(tol=1e-11), margin=0.03
)  # at P2/P3f's 1e-11
plane = [msoaxon.Two(params={"couple12": a, "couple21": b}) for a, b in grid]
```

Trade-off: the readout node, rest, membrane and tolerance travel together,
so `v0` and the membrane cannot disagree and no module global is patched;
`Two.params` is checked against `get_params`'s keywords when the object is
built. The cost is one more concept, and a sweep writes
`dataclasses.replace(cell, ...)` or builds a list.

**(b) A model string and flat keywords.**

```python
msoaxon.rheobase("multi", v0=-58.0, soma_na_vhalf=-77.0, rebalance_rest=True)
msoaxon.coincident_threshold(
    "two", delay=0.0, couple12=c12, couple21=c21, tol=1e-11
)
```

Closest to `two_cpt`'s own keywords. Model
keywords and analysis keywords share one namespace, so each entry point
must route and validate per model (`rel_tol` against `tol`, `node` still
meaning two things), and a batch row is a loose dict.

**(c) A model string and one `model_kw` dict everywhere.** The smallest
change from today: `passive_step`, `train_rin` and `sustained_input` move
from `**model_kw` to `model_kw=`. It keeps the hand-built dicts, the two
meanings of `node` and the module-global tolerance.

### API5. What the entry points return

**(a) A float, or a NamedTuple when there are several numbers
(recommended).** One number is a float (`rheobase`, `coincident_threshold`);
several are a NamedTuple with units in the docstring; a curve is an array.
Unpacking stays as today (`width, th0 = window(...)`), the package already
uses the form (`WindowEdges`, `GNa2Calibration`), and `._asdict()` is a
batch row.

```python
class Window(NamedTuple):
    width: float  # [ms]; nan if the input still spikes at max_delay
    th0: float  # the threshold the margin is taken from [nS]


class Passive(NamedTuple):
    rin_steady: float
    rin_peak: float
    tau: float  # MΩ, MΩ, ms


w = msoaxon.coincidence_window(
    msoaxon.Multi(), margin=0.03
)  # Window(0.2012, 48.01)
msoaxon.passive_response(msoaxon.Multi(tol=1e-11)).rin_peak  # 4.7633
```

`SpikeAmplitude` takes the dict's keys as fields (`amplitude`, `distinct`,
`peak_above_rest`, ...). Trade-off: a NamedTuple can be indexed by position
by mistake, and the dict's `"trace"` moves behind `with_trace=True`, since
a batch row should not hold arrays.

**(b) Frozen dataclasses.** No positional indexing, can carry methods
(`Window.microseconds()`), as `Spike` and `Fractions` already are. Callers
that unpack `(width, th0)` today must change, and rows need
`dataclasses.asdict`.

**(c) As now.** No work in 15b, but dicts keep string keys that a typo
misses, and each function has its own form.

### API6. Units in argument names

**(a) Bare names, units in the docstring, as now (recommended).**
`coincident_threshold(cell, delay=0.1)` is 0.1 ms; `delay`, `margin`,
`amp`, `tol` match the models' own arguments and `PYTHON.md`.

**(b) Unit suffixes** (`delay_ms`, `g_ns`, `amp_pa`). Self-describing in a
batch table, but long, and it differs from `mso_axon`, `two_cpt` and the
builders, which keep bare names. The batch table can carry units in its
column metadata either way.

### API7. How the solver mode is chosen

**(a) No `mode` argument in the new API; `MSOAXON_MODE` until 2.0
(recommended).** The new names run native. Until 2.0,
`MSOAXON_MODE=exact` selects the reference for them as it does today: it is
read per call (`_fast.resolve`) and forwarded to pool workers
(`_parallel.worker_init`). The old names keep `mode=`. At 2.0 the variable
goes and no new signature changes.

```python
msoaxon.rheobase(
    msoaxon.Two()
)  # native; under MSOAXON_MODE=exact, the reference
```

Trade-off: a script cannot mix modes inside one process without setting the
variable; `publish_tables.py` already passes `--mode` per subprocess, so the
scripts' `--mode` becomes "set the variable before the first call".

**(b) A `mode=` keyword on every new entry point** (or a `mode` field on
`Multi`/`Two`). Explicit per call, but D3a removes it at 2.0, so every new
signature breaks once more.

**(c) A process-wide setter** (`msoaxon.set_mode("exact")`). No signature
change at 2.0, but pool workers see it only if `worker_init` forwards it,
which the environment variable already gets.

### API8. The #88 batch entry point (N4b)

N4b: parameter sets in, a table of summaries out, deterministic seeds,
process-pool friendly. #28's 25 Oct comment names the callers: simulation-
based inference and the 45-vs-2 agreement map.

**(a) `batch(quantity, cells)`: rows in, rows out (recommended).**

```python
def batch(quantity: Callable[..., Any], cells: Sequence[Cell], *,
          seed: int = 0, workers: int | None = None,
          executor: Executor | None = None, **kw: Any) -> list[dict[str, Any]]
```

Each row is the cell's fields, the row's seed, the result's fields
(`._asdict()`, or `value` for a float), and `error` (`None`, or the
message of a failed run, so one "Step size is too small" in 10^4 rows does
not lose the rest; `scripts/coupling_plane_ref.py` keeps a `status` and
`note` per point for the same reason). One task per cell through
`map_tasks`; rows come back in the order of `cells`.

```python
cells = [msoaxon.Two(params={"couple12": a, "couple21": b}) for a, b in grid]
rows = msoaxon.batch(msoaxon.coincidence_window, cells, margin=0.03, workers=8)
rows = msoaxon.batch(
    msoaxon.spike_probability,
    cells,
    delays=d,
    amplitude=50.0,
    n_trials=200,
    seed=7,
)
```

Trade-off: a list of dicts needs no new dependency (no pandas today) and
writes to JSON or CSV directly; several quantities per cell take one
`batch` call each, or a function of the caller's own.

**(b) A grid object.** `Sweep(msoaxon.Two(), couple12=[...],
couple21=[...]).run(msoaxon.coincidence_window)` returns a numpy structured
array over the product. Convenient for grids, but SBI draws parameter sets
from a prior, not a grid, and an error message per row needs a fixed-width
string column.

**(c) Every entry point takes a list of cells** and returns an array. No
extra function, but every entry point repeats the seeds and error rows.

### API9. Seeds in a batch

All three keep A6: the row's seed draws its events and Synaptic table in
Python, and the crate gets them as inputs.

**(a) One base seed, spawned per row (recommended).** Row *i* gets
`np.random.SeedSequence(seed).spawn(len(cells))[i]`, recorded in the row as
the integer `generate_state(1)[0]` and passed as the quantity's `seed=`.
Independent of workers and chunking, and rows do not share streams.

`rows[12]["seed"]` reruns row 12 alone.

**(b) A required `seed` per row**, given by the caller. Fully explicit; the
caller must keep them distinct, and nothing stops two rows sharing one by
mistake.

**(c) A seed hashed from the row's parameters.** The same parameter set
always gets the same noise, wherever it sits in the list; two identical
rows then give identical results, which defeats repeats, and the hash must
be stable across Python versions (`hash()` of a str is not).

## 3. What 15c must move

Calls of the analysis functions in `scripts/` (by `grep`, at v1.12.1):
`coincidence.threshold` 6, `somatic.rheobase` 5, `coincidence.window` 5,
`measure.passive_step` 4, `_dispatch.run_model` 4, `somatic.spike_amplitude`
3, `coincidence.probability_trials` 2, `threshold.binary_search` 2, and one
each of `window_edges`, `prepulse_thresholds`, `itd_sweep`,
`fibre_window_trials`, the three `resonance` scans, `sustained_input`,
`find_spikes`, `curve_summary`. `multi.membrane` (13) and `two.get_params`
(3) stay builders under every option; under API4 (a) their keywords move
into `Multi.membrane` and `Two.params`. `publish_tables.py` calls no
analysis function: it runs the scripts as subprocesses with `--mode`, which
under API7 (a) the scripts turn into `MSOAXON_MODE`.

## 4. Left to 15b

Under API4 (a), 15b stores `Multi.membrane` and `Two.params` as sorted
tuples so the objects stay hashable. `run` keeps `run_model`'s stimulus
arguments (`stim, start, stop, amp, t_end, input_node, syn`), with `events=`
as the general form, unless JJ wants a stimulus type decided here too.

---

Created by Claude on 9 December 2026
