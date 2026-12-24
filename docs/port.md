# Python port

A numpy/scipy port of the MATLAB model comparison. The Python package is the
reference: its results, pinned by `tests/test_golden.py` to the tolerance in
"Agreement contract" ([The Rust engine](rust.md#agreement-contract)),
are the ones the analyses of these pages use. The `.m` files
are the historical original it was ported from. They stay at the tag
`v1.14.0`, untouched, but the Python no longer has to match them: where this page says
the port reproduces the MATLAB, that describes how it was built, not a promise
for future changes.

```bash
uv sync                                                    # builds rust/ too; needs cargo (rustup.rs)
uv run pytest                                              # the tests, in parallel (-n 0: serially)
uv run pytest --cov                                        # plus line + branch coverage (CI gates 95%, slow scripts included)
uv run scripts/combine_all.py --stim EPSGpair --node 3     # Combine_all.m
uv run scripts/making_threshold_graphs.py --node 3         # Making_Threshold_graphs.m
uv run scripts/making_threshold_graphs.py --only EPSGpair --jpg-grid   # the repo's jpgs
```

`dendrites.py`, `coincidence_window.py`, `somatic_spike.py` and `resonance.py` take `--quick`
(coarse delay grids, 1% threshold tolerance, fewer multiples), and
`making_threshold_graphs.py` takes `--points N`. The same code runs in seconds
instead of minutes; the numbers are for smoke tests, not results.
`tests/test_scripts.py` runs every script this way; those tests are marked
`slow` (`uv run pytest -m "not slow"` skips them), and CI runs them on one
Python version only. Most scripts start one worker per CPU. To keep memory
down, set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` and, on Python 3.13 or
later, `PYTHON_CPU_COUNT=2`: the tests pass these on to the scripts.

Each process also keeps the stretch before the stimulus of its last runs, so
that the next run of the same cell starts from it: up to 64 of them and 256 MiB
in all, the one used longest ago dropped first (one larger than that is not
kept). The limit
is on the buffers kept (times, states and keys); a few fixed bytes for each
run are not counted. With a late input and a small `max_step` a single one is
large (121 MiB for a `Multi` with its input at 500 ms and `max_step=0.01`).
`_solve` is a private interface for diagnosis, not part of the API: after
`from msoaxon import _solve`, `_solve.quiet_cache_bytes()` says how much is
kept and `_solve.clear_quiet_cache()` drops it all and changes no result.
A run that a caller still holds stays, and whether the system gets the memory
back then is the allocator's choice.

`tests/test_forwarding.py` checks, without running a model, that each new name
hands every argument and default on to its old function and the result back; a
new public function in those modules needs a row in its table.

| MATLAB | Python |
|---|---|
| [`Constants.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Constants.m) → [`Area.mat`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Area.mat), [`Fractions.mat`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Fractions.mat) | `msoaxon/constants.py` (computed on import) |
| [`Coupling.mat`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Coupling.mat) | `msoaxon/data/coupling.json` |
| [`TwoCpt.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCpt.m), [`TwoCptODE.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/TwoCptODE.m) | `msoaxon/two.py` → `two_cpt(...)` |
| [`msoAxon.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/msoAxon.m) | `msoaxon/multi.py` → `mso_axon(...)` |
| [`Synaptic.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Synaptic.m) | `msoaxon/synaptic.py` (`SynParams` replaces the `Syn` struct) |
| [`Spiking.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Spiking.m) | `msoaxon/spiking.py` |
| [`BinarySearch.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/BinarySearch.m) | `msoaxon/threshold.py` → `halving_threshold(...)` |
| [`Graphing.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Graphing.m) | `msoaxon/plotting.py` → `graphing(graph, ...)` |
| [`Combine_all.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Combine_all.m), [`Making_Threshold_graphs.m`](https://github.com/JJBalisan/msoaxon/blob/v1.14.0/Making_Threshold_graphs.m) | `scripts/` |

`two_cpt` and `mso_axon` take the MATLAB argument order
`(stimType, start, stop, I, node, type, tEnd, v0, inputNode, syn)`. `node` and
`inputNode` stay **1-indexed** like the MATLAB code. Output arrays are
0-indexed: `y[:, node-1]` is compartment `node` of the 45-CPT model, and its 315
state columns keep MATLAB's column-major layout `[V(45), m, h, p, w, z, a]`, so
`z1` is `y[:, 225]`.

Code that isn't a port of a MATLAB file:

| Module | What it holds |
|---|---|
| `msoaxon/_common.py` | stimulus bundle and argument checks shared by both models |
| `msoaxon/_solve.py` | the ode15s stand-in: segmented BDF, pre-stimulus cache, spike stop |
| `msoaxon/_dispatch.py` | `_run` / `spikes`: one entry point for a `Multi` or `Two` cell |
| `msoaxon/_parallel.py` | `map_tasks`; pass one `executor=` to reuse a process pool across calls |
| `msoaxon/_bisect.py` | the predictive search behind `coincidence.coincident_threshold`, `coincidence.coincidence_window` and `somatic.rheobase_current` |
| `msoaxon/coincidence.py` | Myoga-style coincidence windows; `input_node=`, `input_node2=` pick the input sites (a second site makes the pair bilateral); the cell carries the model's options, such as `Multi(morph=...)` |
| `msoaxon/somatic.py` | rheobase and the Scott et al. 2005 somatic spike amplitude, on a cell |
| `msoaxon/measure.py` | input resistance and time constant from a current step; soma trace on a grid |
| `msoaxon/resonance.py` | soma impedance, sine-train and EPSG-train thresholds over frequency (#83) |
| `msoaxon/_fast.py` | the Rust extension: its import, and what the models hand it |
| `rust/` | the `msoaxon-core` extension (PyO3, built by maturin): both right-hand sides, the BDF integrator and the searches in Rust |

## The new API

For code written for 1.x, [the migration guide](migration-2.0.md) gives
each old call with its new one.

Plan row 15 replaces the `model="multi"` string, `v0`, `node`, `mem=` and
`model_kw` with one model object, `msoaxon.Multi(v0, node, model_type,
morph, membrane, tol)` or `msoaxon.Two(v0, node, model_type, params, tol)`.
Both are frozen and hashable, and equal when their settings are; two
morphologies are equal when their contents are, whatever their `key` (#322).
A list or array among `membrane` or `params` is kept as a tuple, so editing it
later does not change the cell, and what a cell cannot keep unchanged (a dict,
a set) is a `ValueError`.
Their defaults are today's (-68 mV, node 3, `"active-full"`, tolerance 1e-8).
`Multi.membrane` holds the keywords of
`multi.membrane`, which is built at the object's `v0`; `Two.params` holds
`two.get_params` keywords (`r1`, `gC`, `couple12`, ...). `tol` is the
solver's rtol = atol for that call, in place of patching `multi.RTOL`.

```python
from msoaxon import Multi, Two, measure, somatic

somatic.rheobase_current(Two())  # 3851 pA
somatic.rheobase_current(
    Multi(v0=-58.0, membrane={"soma_na_vhalf": -77.0, "rebalance_rest": True})
)
measure.passive_response(Multi(tol=1e-11)).rin_peak  # 4.7633 MΩ
```

In `somatic`, `measure`, `initiation` and `coincidence` the old names are gone in 2.0.0
(#323; the migration guide lists each): `rheobase_current` (was `rheobase`),
`ap_amplitude` (was `spike_amplitude`; a `SpikeAmplitude` NamedTuple, the
trace only with `with_trace=True`), `passive_response` (was
`measure.passive_step`; `Passive(rin_steady, rin_peak, tau)`). In
`coincidence`: `coincident_threshold`,
`coincident_threshold_curve`, `threshold_curve_width` (from `half_width`),
`coincidence_window` (`Window(width, th0)`), `lowest_threshold`
(`best_delay`; `LowestThreshold(delay, threshold)`),
`coincidence_window_edges`, `axon_spike_height`, `spike_criterion`
(`resolve_criterion`) and `calibrated_gna2(Two(...), target)`; for
trials, `spike_probability`, `spiking_trials`, `bilateral_spike_probability`,
`fibre_window` (`FibreWindow`), `itd_tuning` (`ItdTuning`) and
`prepulse_coincident_thresholds` (`PrepulseThresholds(th0, thresholds)`).
`msoaxon.run(cell, stim, start, stop, amp, t_end)` is one run, returning
the model's `(t, x)`. Also gone: `somatic.fires` (now `step_fires`),
`somatic.response` (`step_response`; `Response(spiked, peak)`),
`measure.train_rin` (`train_resistance`; `TrainResistance`),
`measure.soma_on_grid` (`soma_voltage`; `SomaGrid(t, v)`),
`measure.curve_summary` (`tuning_summary`; `Tuning`),
`initiation.sustained_input` (`initiation_fractions`, a `Multi` only),
`find_spikes` (`spike_sites`) and `group_fractions` (`site_fractions`; `Spike`
lists and `Fractions`, as before), the last three also from `msoaxon` itself.
In `resonance` the old names are gone too: `impedance` → `soma_impedance`,
`sine_threshold` → `sine_threshold_current`, `epsg_train_threshold` →
`epsg_train_threshold_conductance`, `scan` → `best_frequency` (`Scan`),
`subthreshold` → `subthreshold_resonance_scan` (`SubthresholdResonance`),
`spike_resonance` → `spike_resonance_scan` and `epsg_resonance` →
`epsg_resonance_scan` (both `ThresholdResonance`), `sample_times` →
`impedance_times`, `epsg_train` → `epsg_train_events`. `threshold.binary_search`
(`BinarySearch.m`) is `halving_threshold`, with its old arguments, `model_kw`
included: it runs both models, so it takes no cell. None of the new names
takes `mode`. 1.x kept the old names for
one release with a `DeprecationWarning`; before they went, each new name gave
what its old one did, to the bit, as a NamedTuple where the old one gave a
dict (with the same keys, in order). `_dispatch.run_model`, `msoaxon.run`'s
old name, is gone too: msoaxon's own functions hand on a cell, and `_dispatch`
takes nothing else.

`msoaxon.batch(quantity, cells, seed=0, workers=None, executor=None, **kw)`
computes one of these over many cells (#88), a dict row per cell: `model`,
the cell's fields, `seed`, the result's fields (or `value` for a float) and
`error`, None unless that cell's run raised. A result with a field of one of
the row's own names, such as `node` or `seed`, is whole under `value`, so that
neither replaces the other. Row i's seed is
`np.random.SeedSequence(seed).spawn(len(cells))[i]` as an int, passed as
the quantity's `seed=` when it takes one (None in the row otherwise), so
the rows do not depend on `workers`. To rerun row i, call `quantity(cells[i],
**kw)` with the same keywords, and add `seed=rows[i]["seed"]` only if that is
not None: `rheobase_current` below takes no seed. Only a named tuple becomes
fields; the `Fractions` of `initiation_fractions` are whole under `value`. Inside a worker process a
quantity that has `workers` of its own (`spike_probability`) runs
in-process by default, so `batch` starts one pool, not one more per worker;
with `workers=1` the rows run in-process, and so do the quantity's own trials
unless the quantity itself asks for more than one worker.

The rules of `batch` and `map_tasks` (#434):

- `workers` is a whole number of at least 1 (an int, or a float or NumPy
  number that is whole), or None for all CPUs. `0` and
  negative numbers raise `ValueError`: until 2.0.0, `0` was all CPUs and `-1`
  ran in-process, without saying so.
- The cells or tasks may be a generator. In-process (`workers=1`)
  `map_tasks` reads each task when its turn comes. For a pool that it makes
  itself, it first reads a generator into a list: the generator must end,
  and the list takes about 8 MB per million tasks. A pool of your own
  (`executor=`) gets your iterable as it is, and may start tasks while you
  still produce them. `batch` always reads all cells first.
- For worker processes the function must be at the top level of a module. A
  lambda, or a function defined inside another, raises `TypeError` before
  any process starts. In-process (`workers=1`) and in threads any function
  runs. A function that is defined under `if __name__ == "__main__":` only
  is not found by a spawned worker either; that is not checked beforehand,
  and the pool reports it.

In a `ThreadPoolExecutor` that you pass as `executor=`, a quantity that makes
a pool of its own by default gets that thread's share of the CPUs: 3 threads
on 32 CPUs make 3 pools of 10 processes, not of 32 (#433). A quantity that you
start in a thread yourself, without `executor=`, still makes a pool of all
CPUs. A process computes one noise table (`synaptic.synaptic`) at a time, so
that the BLAS thread count is put back as it was: threads that each need a
new table wait for each other (sixteen new tables of 150 ms took 1.017,
0.950 and 0.935 s when 1, 2 and 4 threads asked for them; before, 0.945,
0.517 and 0.284 s). Tables that are cached, and worker processes, are not
affected. One limit remains with threads and Ctrl-C (read from the code, not
tested): a run asks for Ctrl-C only in the thread that was Python's main
thread when msoaxon was imported. In a process that was forked later from
another thread (`os.fork`, or a pool of your own with the `fork` start
method), a run therefore ends before `KeyboardInterrupt` is raised. msoaxon's
own pools never fork.

```python
import msoaxon
from msoaxon import Two, somatic

if __name__ == "__main__":
    cells = [Two(), Two(node=5)]
    rows = msoaxon.batch(somatic.rheobase_current, cells, workers=2)
```

In a script, the `if __name__ == "__main__":` line is needed: the worker
processes load the script again, and without it each would start `batch` too.

**Ctrl-C** in a terminal raises `KeyboardInterrupt` in the script within
about 0.1 s in-process. With `workers` above 1, on the pool that `batch` or
`map_tasks` makes itself, it reaches the worker processes too: each stops its
run, the tasks still queued end without running, and the script gets
`KeyboardInterrupt` once the workers have ended, well within 1 s (0.1 to
0.3 s measured). Two cases are not covered. An interrupt that reaches the
script alone (Jupyter's interrupt button, a signal sent to its process only)
cancels the tasks not yet handed out, but those the workers hold (the
running ones, and up to one more than there are workers; with `chunksize`,
that many chunks of tasks) still run to their end before it is raised. On a
pool of your own (`executor=`) Ctrl-C does what `concurrent.futures` does:
the call's tasks not yet handed out are cancelled, and the others still run.
A terminal's Ctrl-C also reaches your worker processes, and interrupts the
task each is running.

**Invalid input** raises a `ValueError` that names the argument, before that run
starts. Times, amplitudes, potentials and time
constants must be finite, and compartments (and `n_seg`) whole numbers, of any
type: `3.0` and `np.int64(3)` are `3`. `inf` (not `-inf`) stays allowed where it
has a meaning: `stop` (the input stays on; not for the ramps), `stop_on_spike`
(never), `max_step` (no limit) and `klt_lambda` (a uniform density). What a
stimulus ignores is not checked, such as `start` and `stop` with `Events`. The
searches, scans and measures check their delays, frequencies, tolerances and
drive before their first run; there `ceiling` may be `inf` too. A value without
a meaning is refused as well: a `stop` before `start`, a count below 1, a
negative scale or spread, or delays, frequencies or times that fall where a
curve is read from them. A scale of 0 stays allowed (it switches a channel off), and so do signed delays.
