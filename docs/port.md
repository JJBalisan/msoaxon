# Python port

A Python interface to a Rust implementation of the MATLAB models. The Python
package is the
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

`tests/test_forwarding.py` checks the wrappers in its table, without running
a model: each hands every argument and default on to the code that runs it and
the result back. A new public function in those modules needs a row there.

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
`z1` is `y[:, 225]`. The three `.mat` files that the tests read are in
`tests/data/matlab/`.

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

A model is one object, `msoaxon.Multi(v0, node, model_type, morph, membrane,
tol)` or `msoaxon.Two(v0, node, model_type, params, tol)`.
Both are frozen and hashable, and equal when their settings are; two
morphologies are equal when their contents are, whatever their `key` (#322).
A list or array among `membrane` or `params` is kept as a tuple, so editing it
later does not change the cell, and what a cell cannot keep unchanged (a dict,
a set) is a `ValueError`. A search or a spike test on a `Multi` needs a
`node` from 2 up: a spike is compartment `node` rising above the soma, and
compartment 1 is the soma.
Their defaults are -68 mV, node 3, `"active-full"` and a tolerance of 1e-8.
`Multi.membrane` holds the keywords of
`multi.membrane`, which is built at the object's `v0`; `Two.params` holds
`two.get_params` keywords (`r1`, `gC`, `couple12`, ...). `tol` is the
solver's rtol = atol for that call.

```python
from msoaxon import Multi, Two, measure, somatic

somatic.rheobase_current(Two())  # 3851 pA
somatic.rheobase_current(
    Multi(v0=-58.0, membrane={"soma_na_vhalf": -77.0, "rebalance_rest": True})
)
measure.passive_response(Multi(tol=1e-11)).rin_peak  # 4.7633 MΩ
```

`msoaxon.run(cell, stim, start, stop, amp, t_end)` is one run, returning
the model's `(t, x)`. The functions that take a cell, by module:

- `somatic`: `rheobase_current`, `step_fires`, `step_response`
  (`Response(spiked, peak)`) and `ap_amplitude` (a `SpikeAmplitude`
  NamedTuple, the trace only with `with_trace=True`).
- `measure`: `passive_response` (`Passive(rin_steady, rin_peak, tau)`) and
  `train_resistance` (`TrainResistance`). `soma_voltage` (`SomaGrid(t, v)`)
  and `tuning_summary` (`Tuning`) read a finished run or curve.
- `coincidence`: `coincident_threshold`, `coincident_threshold_curve`,
  `coincidence_window` (`Window(width, threshold)`), `lowest_threshold`
  (`LowestThreshold(delay, threshold)`), `coincidence_window_edges`,
  `axon_spike_height`, `spike_criterion` and `calibrated_gna2(Two(...),
  target)`; for trials, `spike_probability`, `spiking_trials`,
  `bilateral_spike_probability`, `fibre_window` (`FibreWindow`), `itd_tuning`
  (`ItdTuning`) and `prepulse_coincident_thresholds`
  (`PrepulseThresholds(baseline, thresholds)`). `threshold_curve_width`
  reads a finished curve.
- `initiation`: `initiation_fractions` (a `Multi` only). `spike_sites` and
  `site_fractions` read a finished run (`Spike` lists and `Fractions`).
  The slopes come from a spline through the samples of a spike's window and
  up to eight on each side; in each compartment the last slope peak counts
  that is at least half as high as the largest.
- `resonance`: `soma_impedance`, `sine_threshold_current`,
  `epsg_train_threshold_conductance`, `best_frequency` (`Scan`),
  `subthreshold_resonance_scan` (`SubthresholdResonance`),
  `spike_resonance_scan` and `epsg_resonance_scan` (both
  `ThresholdResonance`). `impedance_times` and `epsg_train_events` take no
  cell.

`threshold.halving_threshold(stim, n_points, node, criterion, max_amp)`
(`BinarySearch.m`) runs both models, so it takes no cell: model keywords go
in its `model_kw` dict, by keyword only. It returns an ordinary tuple of two
lists, and `msoaxon.run` an ordinary tuple `(t, x)`.

Most other results with several values are named tuples: read them by field,
unpack them, or take `r._asdict()`. That of `ap_amplitude` has eight fields, the
last of them `fired`. `epsg_train_events` returns an ordinary tuple of events;
threshold curves and spike probabilities are arrays. After the cell and the one or two arguments that every
call needs (a delay, a frequency, a current), all else is given by keyword.
`max_step` (the solver's largest step, in ms) is a keyword of each function
that takes a cell; `resonance.best_frequency` takes it in `kw=`. Of these,
only `msoaxon.run` takes `stop_on_spike`, which
ends the run as soon as the axon compartment rises that many mV above the
soma, and is watched from t = 0. The measures read their runs whole, which
it would cut short.

The spike criterion is `criterion` in every public function. In
`halving_threshold`, `spiking.spiking`, `spike_indices` and `count_spikes` it
is a number, axon - soma in mV; the `criterion` of `coincidence` and
`somatic` also takes a `Relative`.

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
not None: `rheobase_current` below takes no seed. A named tuple becomes
fields, the `Fractions` of `initiation_fractions` too; any other result is whole
under `value`. Inside a worker process a
quantity that has `workers` of its own (`spike_probability`) runs
in-process by default, so `batch` starts one pool, not one more per worker;
with `workers=1` the rows run in-process, and so do the quantity's own trials
unless the quantity itself asks for more than one worker.

The rules of `batch` and `map_tasks` (#434):

- `workers` is a whole number of at least 1 (an int, or a float or NumPy
  number that is whole), or None for all CPUs. `0` and
  negative numbers raise `ValueError`.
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
new table wait for each other (sixteen new tables of 150 ms took about one
second, whether 1, 2 or 4 threads asked for them). Tables that are cached,
and worker processes, are not affected.
One limit remains with threads and Ctrl-C (read from the code, not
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
`batch`, `map_tasks` and the scans say so when no worker could start. A
`submit` or `map` of your own on a `process_pool()` gives Python's own error
there (`BrokenProcessPool`, or on a fork server a `RuntimeError` or
`EOFError`): its futures and its shutdown are the standard library's.
With your own `submit`, a pool that is shut down with `cancel_futures=True`
while two of its tasks cannot be sent may wait without end, as Python's own
pool does; a pool that `batch` or `map_tasks` makes ends with their error.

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

**Memory of the workers.** The BLAS library of NumPy and SciPy (OpenBLAS in
the usual wheels) can set memory aside for one thread per CPU: on Windows with
24 CPUs, 1.5 GB for each worker process. In a pool that msoaxon makes for its
own functions only (the scans and searches with `workers`, and `batch` or
`map_tasks` with a function of msoaxon's), each worker has one BLAS thread, and
takes about 0.1 GB. msoaxon's numbers are the same to the last digit (#372). A
pool that may run code of yours keeps all threads: your own function, a source
of events or a cell class that you wrote, and every `process_pool()`. For less
memory there, ask for it:

```python
if __name__ == "__main__":
    with msoaxon.process_pool(2, one_blas_thread=True) as pool:
        rows = msoaxon.batch(somatic.rheobase_current, cells, executor=pool)
```

`map_tasks(..., one_blas_thread=True)` does it for the pool that the call makes.
The last digits of `np.dot`, `@` or `np.linalg` in your function may then
change, and differ from `workers=1`, which runs in your own process. Programs
that such a worker starts have the setting too. A worker forked from a server
that has NumPy loaded is limited after its start; with Apple's Accelerate that
needs macOS 15, and holds for the thread that runs the tasks. If you have set
`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` or another variable for BLAS threads
before the pool is made, msoaxon changes nothing.

**If the parent process dies**, each worker started by msoaxon has a
thread waiting for that event. It exits the worker even in the middle of
a task, as soon as the thread can run Python. The task's cleanup code
may never run. This also applies to `process_pool()`. If you supply your
own executor, its workers keep their usual behaviour. On Linux and macOS,
if the parent had forked a process that still runs, the workers end up to
about 1 s later, counted from when the dead parent has been waited for (its
process id is free then).

Only msoaxon's workers end this way, those of a pool that a task made
with msoaxon included. Processes that a worker's task starts by itself
(with `subprocess` or `os.fork`, say) can live on: ending them is up to
your code. The thread also means that a task that calls `os.fork()` in a
worker gets Python's `DeprecationWarning` about a fork in a multi-threaded
process (Python 3.12 or newer).

**Invalid input** raises a `ValueError` that names the argument, before that run
starts. Times, amplitudes, potentials and time
constants must be finite, and compartments (and `n_seg`) whole numbers, of any
type: `3.0` and `np.int64(3)` are `3`. `inf` (not `-inf`) stays allowed where it
has a meaning: `stop` (the input stays on; not for the ramps), `stop_on_spike`
(never), `max_step` (no limit) and `klt_lambda` (a uniform density). Of what a
stimulus ignores, such as `start` and `stop` with `Events`, the type is checked
and the numerical meaning is not: `start=False` is refused by name, a `stop`
before `start` is not. The
searches, scans and measures check their delays, frequencies, tolerances and
drive before their first run; there `ceiling` may be `inf` too. A value without
a meaning is refused as well: a `stop` before `start`, a count below 1, a
negative scale or spread, or delays, frequencies or times that fall where a
curve is read from them. A scale of 0 stays allowed (it switches a channel off), and so do signed delays.

**Only plain numbers are taken.** Where a number or numbers are expected,
msoaxon takes:

- a number: a Python `int` or `float`, or a NumPy integer or floating scalar
  (`np.float64`, `np.float32`, `np.int64`);
- a NumPy array (`numpy.ndarray` itself) of a whole or real dtype, 0-d too;
- a list or a tuple of these, nested up to 64 deep. No NumPy array has more
  dimensions; a deeper one, or one that contains itself, is a `ValueError`
  where the value is used. (In a field of a `SynParams` that the chosen
  stimulus does not use it decides nothing, like any other value there.)

Everything else is refused with a `TypeError` that names the argument and the
function and says what to write instead, before anything runs:

```text
delays must be a number, or a list, a tuple or an array of numbers, got range(0, 3): range is not taken. Pass list(...) of it (delays of coincident_threshold_curve())
```

Refused are `True` and `False` (Python takes them as 1 and 0), a `range`, a
generator or an iterator (`list(...)` of it is taken), a set, a dict and its
views, a `deque`, a `UserList`, a memoryview, an `array.array`, a sequence class
of your own, an object that only has `__float__`, `__index__` or `__array__`
(for a pandas Series or data frame pass `.to_numpy()`), a `Fraction`, a
`Decimal`, a complex number (a finite one too), text and bytes (`"0.2"`), a date
or a time span, and a subclass of `list`, `tuple`, `float`, `int`, a NumPy scalar
type or `numpy.ndarray` that msoaxon did not make: a masked array (pass
`.filled(...)` or `.compressed()`), a record array, a matrix, an `IntEnum`, a
named tuple of your own. An array of bools, objects, complex numbers, dates,
text or records is refused too. The error is a `msoaxon._checks.NotPlainError`,
which is a `TypeError` and also a `ValueError`. One exception: `True` and
`False` are refused with a plain `TypeError`, which is no `ValueError` and no
`NotPlainError` (`Event(1.0, g=True)`: "g must be a number, not a bool"), so
code that catches `ValueError` for a wrong value does not take a bool for
one. A `nan` or an `inf` in a plain number is a `ValueError` where it has no
meaning.

A single real number given as `np.float16`, `np.float32` or `np.longdouble`,
or as a 0-d array of one, is used as the double of its value, in every public
function: `coincident_threshold(Two(), np.float16(0.1))` gives what the same
value gives as a Python float. Python would compute with such a number in its
own type (`5.0 + np.float16(0.1)` is a float16). In an array of such
numbers, the delays of a threshold curve are used in double precision too. In
`spike_probability`, a plain pair at one site keeps the precision given; two
different sites, `events=`, `dt_inh=` or `inh=` make the delays doubles. Not made doubles: the fields of an `Event`, a `PairSource`
or a cell, and `measure.soma_voltage`'s `t0`, `t1` and `dt`.

These are no numbers, and stay as they are:

- `events`: a callable or a `PairSource`, or a list, a tuple or an iterator of
  `Event` objects;
- `Event`, `Inhibition`, `Relative`, `PairSource`, `Fixed` and `SynParams`
  objects (their numbers follow the rule, every field of them, also when a
  field is set later: every function that is given one checks it again before
  it computes). An object of a class of your own derived from one of them is
  taken too, but its numbers are not checked in 2.0: see below;
- the dict given as `membrane=` or `params=` (its numbers follow the rule) and
  the dict that `event_arrays` returns;
- A `Morphology` and a `Membrane` are objects whose numeric fields follow the
  rules below when the object is of the exact msoaxon class.
- option names, such as `"active-full"` or `klt_to_leak="chord"`;
- `None` where it is a default, as the whole argument. Inside a list or a
  tuple of numbers it is refused: write `float("nan")` where a `nan` is a
  documented marker;
- a seed that is a NumPy `Generator`, `SeedSequence`, `BitGenerator` or
  `RandomState`, in `spike_probability`, `bilateral_spike_probability`,
  `fibre_window`, `itd_tuning`, `fibre_events` and `bilateral_events`
  (`batch` takes a whole number, a sequence of whole numbers or `None`, and
  `SynParams.random_in` a whole number only). A whole float is a whole
  number: `1396.0` is `1396`;
- the documented markers: `+inf` for "no limit", and a `nan` or `inf` threshold
  given to the window functions;
- flags such as `rebalance_rest=True`, and the markers of
  `spiking.count_rising_edges`, which may be bools.

What msoaxon hands out is taken back where it holds numbers: its named tuples
(`constants.TwoGateH` and `HTau`, a `Window`, a `SomaGrid` and the other
results), its arrays, its `np.float64` results and `synaptic.DefaultTEnd`.
These are known by the classes themselves: a class of your own with the same
name, one that says it is NumPy's or msoaxon's, or one that says it equals
`float` (a metaclass can) is refused.

What is refused is refused by its class alone. No method of the object is
called to decide: not `__float__`, `__index__`, `__array__`, `__iter__`,
`__len__`, `__eq__` or `__hash__`. So a conversion of your own never runs
inside a check, and an error of it is never taken for a refusal. The message is
written from the class where msoaxon can tell: it shows the value where Python
or NumPy writes it (text, a complex number, a `Fraction`, a NumPy scalar) and
the class otherwise: `got a mypackage.Volts object`.

An object that holds numbers is checked if it is an object of one of msoaxon's
own classes, the class itself: `Event`, `Inhibition`, `PairSource`, `Fixed`,
`SynParams`, `Relative`, `Spike`, `Multi` and `Two`. A number in it that is not
plain is refused before anything is computed with it, also one that was set
after the object was made. What is checked, and where:

- An `Event`: all five fields, by every function that computes with it,
  whatever holds the events: a list, a tuple, a deque, a named tuple, an
  iterator, an array of objects, what a source of your own hands back, or an
  object of a class of your own (a `SynParams`-like object, a source derived
  from `Fixed`, a list class). A `SynParams` and a `Fixed` also check the
  `Event`s that they are given when they are made, if a list or a tuple holds
  them (another holder may be an iterator, which a look would use up: its
  events are checked by the run or the call that reads them).
- A `SynParams`: its numbers when it is made, and again by every run.
- An `Inhibition`, a `PairSource` and a `Relative`: when made, when a
  function is given one, and where its fields are read (a `PairSource` at
  each call of it: a search calls it many times, and a function of yours may
  have changed it in between). An `Inhibition` itself is checked also when
  a source of a class of your own derived from `PairSource` holds it.
- A `Spike`: all three fields, by `site_fractions`.
- A `Multi` and a `Two`: when made. A cell is frozen; a `node` that was
  forced to another value afterwards is refused by the function that is
  given the cell.

Each function computes with what it read and checked, never with a second
look at the object. It
reads a `SynParams`, a `PairSource` (with its `Inhibition`) and a cell into a
copy of its own, checks the copy and uses the copy; it reads an `Event`, an
`Inhibition` in a source of yours, a `Relative` and a `Spike` field by field
into values of its own, checks those and uses those. So code of yours that
runs in between (a property of another object in the same list, a source
that a search calls) and changes the object does not reach the computation:
either what was read is used, or the next function that reads the object
refuses what it finds. `spike_probability` goes through what holds the
events twice, once for the onsets and once for the trial; an `Event` is then
read and checked at each of the two by itself, and nothing of one is paired
with the other. Every field of a `Multi` and of a `Two` (the `v0`, the `tol`,
the `node`, the `morph`, the `membrane=` and `params=` settings) is checked
again, as when the cell was made, by every function that is given the cell,
before a stored membrane is looked up.
Your object is never changed, and the events inside a
`SynParams` or a `Fixed` stay your objects. What a `Fixed` or a search hands
back for an `Event` are new `Event`s (with the amplitude or the jitter
applied).

**An object of a class of your own is outside this promise in 2.0.** That is
an object of a class derived from one of these classes (`class
MyEvent(Event)`), and an object that only looks like one (a dataclass or any
other object with the same fields). It is used as it is:

- Its fields are not checked as plain numbers. A `Fraction` or `True` in a
  field is computed with, and fails where Python or NumPy fails on it. Such a
  value can still be refused further on, where msoaxon makes an object of
  its own from it (a `PairSource` makes `Event`s of its fields) or gives it
  to a function as a plain argument.
- A field may be read more than once in a call. A property that gives another
  value at each reading gives msoaxon different values.
- The methods of your class are called: `__bool__` in `syn or ...` and
  `inh or ...` (an object that says it is false is replaced by the default),
  `__call__` (whatever can be called is an event source when given as
  `events`), `__iter__` and `__eq__`.
- Your class is handed back: `Fixed((MyEvent(...),))(0.0, 2.0)` returns
  `MyEvent` objects. It makes them with `dataclasses.replace`, so an
  event-like object that is no dataclass fails there with Python's
  `TypeError`.
- For a `Relative` criterion, the reference pair is read off the `Event`
  objects among the events (`isinstance`). An object that only looks like an
  `Event` is not counted.

So if you want the checks, convert the object first: `Event.of(e)` for each of
your events, and the same for the other eight classes (#493). It reads each
field once, checks it and returns an object of msoaxon's own class:
[Objects of a class of your own](events.md#objects-of-a-class-of-your-own-493).

This is tested, not only said. Of the 4,609 calls in
`tests/field_read_counts.py`, 830 are refusals with checks of their own.
`tests/test_field_read_counts.py` compares the other 3,779 with a stored record
of the result and the class of the error, and 1,907 of them also with the exact
number of readings of each field. The record was made twice, by the code before the checks of
this section (#431) and by the code with them:

- 416 calls with derived classes whose fields count their readings,
  look-alike classes and dataclasses (frozen and not), classes with a
  `__call__` of their own, one object given twice, cells and spikes of a
  derived class, and pools of threads and of processes. 409 of them are made
  four times: as they are; with every unused field raising; with every unused
  field changing the object; with dunder methods that raise. The 7 with a
  pool of processes are made once.
- 3,376 calls, each made once. 3,368 have one field set after the object was
  made: every field of every class, in a derived class and in a look-alike,
  set to a `Fraction`, `True`, text and a masked array, in every function
  that takes such an object. Eight give a class that says it is NumPy's or
  Python's own (`__module__`).
- 817 calls, each made once, with what is no object with fields (43 kinds:
  numbers, text, containers, iterators, functions, a module, a class, and
  stand-ins for a pandas Series and data frame) given as the `syn`, the
  `inh`, the `criterion`, the cell and one of the events.

Of the first 3,792, the result, the class of the error and the number of
readings of each field are the same without the checks and with them, also
in the 2,092 calls that fail on both, except in 552 calls, which end at one
of the refusals named above:

- A value of your object goes into an `Event` that msoaxon makes. A
  `PairSource` makes its EPSGs and its IPSG as `Event`s, of its own fields
  and of its `Inhibition`'s, and an `Event` refuses a number that is not
  plain: `(g of Event())`.
- A value of your object goes into a public function as a plain argument: a
  cell's `v0` and `tol` are the model's arguments of those names, and the
  criterion that a `Relative`'s `fraction` gives is the runs' criterion:
  `(tol of two_cpt())`.
- Where a number or a `Relative` is expected (`criterion`), an object that
  only looks like a `Relative` is refused when the call is entered, like any
  other value that is no plain number, with a `NotPlainError`.

In each of the 552 the error is the refusal of a value that is no plain
number, and it names that argument; each call's refusal (its class, the
argument, the function) is recorded and asserted for that call, and the
comparison fails for a difference anywhere else. In 129 of the 552 a field
is read less often, because the call ends earlier; in the other 423 every
field is read as often. In 482 more calls only the text of the error
differs: it ends with the function that you called, `... (events[0] of
step_fires())`. Its class is the same.

Of the 817 calls, 300 receive a named refusal for the `syn` (102), the `inh`
(80 and, with both `dt_inh` and `inh`, 22 more) or the `criterion` (96).
Every call in which it is the cell or one of the events has the same outcome
without the checks and with them, and so has every call with a
Python-defined function, a `functools.partial`, a module, a class or a list
iterator as the `syn` or the `inh`; as the `criterion` each of these is
refused by the rule for plain arguments above, with a `NotPlainError`.

For a run the record also holds where the trace spikes, exactly.
`tests/test_event_holders.py` gives an `Event` with a number that is not
plain to every function that takes events, in every kind of holder, and
wants the refusal each time; `tests/test_nested_own_objects.py` does the
same for an `Event`, an `Inhibition` and a `Spike` inside an object of a
class of the caller's, and changes an `Event` between its check and its use.
A further test reads msoaxon's source for every read of a field of an input
object, fails on one that is not listed with its reason, and counts that a
function which reads an object of msoaxon's own class reads each field once
(`tests/test_field_reads.py`).

Three things hold for msoaxon's own classes and plain values. Only `None`
is the default `syn` and the default `inh`: `""`, `0`, `{}` and `False` are
refused. What is refused as the `syn` of a
run (`msoaxon.run`, `mso_axon`, `two_cpt`) with "syn must be a SynParams",
and as the `inh` of `coincidence_window` and `spike_probability` with
"inh must be an Inhibition", is an object whose class is itself (not a
class derived from it, and not what a class says of itself) one of a
written list of kinds of Python's and NumPy's own. An object of such a
kind can hold no attribute and none can be read through it, so that none
could ever have had the fields: a number of any kind (a bool, an int, a
float, a complex number, a `Decimal`, a `Fraction`, a NumPy scalar), text,
bytes, a bytearray and a memoryview, a list, a tuple, a dict and its
views, a set, a frozenset, a `deque`, an `array.array`, a NumPy array, a
range, a slice, a built-in function, a bare `object()` and a generator.
The list of built-in kinds includes built-in functions and built-in
methods such as `[].append`. A bound method of a Python-defined function
is not on it: fields can be read through its function. The
six msoaxon input classes `Event`, `Fixed`, `Inhibition`, `PairSource`,
`Relative` and `SynParams` are handled separately. An object of one of
those exact classes given in the wrong role (an `Event` as the `inh`) is
refused by name.
Everything else is used as it is, whether it has the fields or not:
`syn or SynParams(...)`, then its fields are read. msoaxon asks nothing of
such an object before that, so none of your code runs earlier.
That includes every class derived from `SynParams` or `Inhibition`, a
function, a `functools.partial`, a module, a class and a bound method
(each can have the fields), a NumPy ufunc, every iterator but a generator
(of a list, a `map`, a `reversed`, one of your own), an array class of
your own, an object whose `__getattr__` supplies the fields, a class of
yours derived from `list` or `tuple` (a named tuple) and what pandas hands
out. What happens without the fields depends on the object: most fail
with Python's `AttributeError` for the
field that is missing (`iter([1.0])`, a function); one that says it is
false is replaced by the default and runs (an array class of yours with
one zero in it); an array class with two elements fails with NumPy's
`ValueError`, because it cannot say whether it is true. The
refusal by name is for these arguments only: `synaptic.synaptic(0)`
and a `PairSource(inh=0)` that is called fail with Python's
`AttributeError` for the field that is missing.
Events given
as an iterator in a `SynParams` or to `event_arrays` are read once, so the
check does not use the iterator up. And a field of a `SynParams` that the
chosen stimulus does not use decides nothing: a run with a step does not
fail for an `epsg_tau` that no EPSG could have.

The known limits of this in 2.0, where code of your own can still run while an
error is written or an input is read (nothing of it reaches a result):

- An argument that is no number (a cell, a morphology, a model type or another
  option) is refused by its own check, and that may show the value as `repr()`
  writes it and compare it with `==`. `Multi(morph=0)`,
  `multi.membrane(-68.0, morph=0)` and `multi.mso_axon(..., morph=0)` refuse
  the argument. The same applies to an empty string. An object of a
  caller-defined class that evaluates to false selects the default.
- What holds input objects is read as Python reads it: a field by attribute
  access (a property of your class runs), a holder that is no list or tuple (a
  deque, a named tuple) by `tuple(...)`, and keywords by `dict(...)`. An error
  raised there comes out as it is, without the argument's name.
- An array of bools, complex numbers or text is shown as NumPy writes it,
  unless NumPy's print options name a `formatter` or an `override_repr`: then
  only its dtype and shape are shown.
- A list or an array that your own function changes in place while a search
  that was given it is running, and a change to msoaxon's own classes, are
  outside all of this.

**The fields of a `Membrane` and of a `Morphology` are checked as plain
values** (#487), in an object of one of these two classes itself: when it is
made (by the class, by `dataclasses.replace`, by `multi.membrane()`,
`with_dendrites()` and `with_axon()`), and again by each public function that
is given one, because a field can be set on the object afterwards. Built-in
operations capture an exact cell and its exact morphology before revalidating
the cell's settings or consuming labels or events. In `run`, the library also
captures explicit membranes and morphologies before its keyword checks. Other
public functions can hash caller-defined keyword names in their
argument-validation decorators before capturing the cell (#519).
A morphology supplied both directly and through a membrane is read once. A
nested operation captures its own arguments independently.

Built-in work submitted to a caller's executor gets new exact membrane and
morphology objects with separate numeric storage. The cache can supply a
previous equal cell's morphology. A task can therefore retain another
caller's key objects or subclass instance. This can prevent process
submission or affect a later calculation (#519, for 2.1). Custom
callbacks receive the caller's own arguments.

*The limit of this.* The two paragraphs above cover what msoaxon is given
and what it hands on as arguments. They do not cover a change to an object while a run that was given it is in flight; code
that runs while Python itself binds a call's arguments, before msoaxon is
entered; objects reached through a traceback or a frame; or a change to
msoaxon's own module values, such as `multi.LUMPED`.

Numeric arrays are copied by value in C order, preserving their
dtype, shape and values. So are a 0-d array, the numbers in a list and
inside gate fits, and the three arrays of a scipy `csc_array`: the operation
computes with its own checked copy, and its cache keys use the copy's values,
so a change to the original object after an earlier use is seen by the
next call. A cached membrane may retain its checked
morphology. The cache tells an exact morphology from an object of a class of the
caller's by the identity of the class, a plain whole number: a class can
define hashing and equality of its own (in a metaclass), and the cache calls
neither, so no such method can receive the cached copy. A list, a tuple or a
named tuple nested more than 64 deep in a field (`fits`, `y0_gates`,
`settings`, `key`) is refused by name, when the object is made and when it is
read: none is used without being examined and copied. Every number, the
depth of nesting and the dtype of every array, of all the objects of a call
(a membrane's morphology too), are checked before anything is converted, and
so before any labels are read: an array of another dtype is refused by its
name whatever the labels do. A sparsity pattern is converted after these
checks, and that can follow the labels of another object of the same call.
A number given as a 0-d array is copied when the object is made:
the object holds an equal 0-d array of its own, not the one that was given.
The error names the field and the class (`rate of Membrane()`):

- a number field (`rate`, `ih_rate`, `v0`, `na_act_vhalf`, `na_act_k`,
  `ih_vhalf`, and `n` of a morphology) must be one plain number: a Python
  `int` or `float`, a NumPy integer or floating scalar, a 0-d
  `numpy.ndarray` of such a dtype, or `synaptic.DefaultTEnd`. Text (`rate="2"`), a `Fraction`, a
  `Decimal`, a complex number, an object with `__float__`, `True`, a masked
  value, a 0-d array of a class derived from `numpy.ndarray`, `None`, and a
  list, a tuple or an array of one number are refused. `n` must also be whole
  in value, judged in the number's own kind: `45.5` is refused, `45.0` is
  taken, and so is an `int` of any size. An accepted scalar keeps its original
  representation, including `synaptic.DefaultTEnd`. The check does not convert
  it to a Python `float` or `int`;
- an array field must be a `numpy.ndarray` itself, or a list or a tuple of
  plain numbers; its dtype is checked (float64, or integers for
  `parent`, `child`, `lateral` and `medial`, which number compartments),
  also for an array set on the object after it was made. A masked array, an
  array of a class derived from `numpy.ndarray`, a generator, text, and a list
  that holds `True` or a `Fraction` are refused. So is a `jac` that is no
  scipy sparse array or matrix and no plain array or list of numbers or bools,
  and a scipy `csc_array` whose `data`, `indices` or `indptr` is no plain
  array (a masked one), whose shape is no tuple of whole numbers, or that
  scipy cannot make again from those parts (index arrays that do not fit
  each other). Such a pattern is refused when the morphology is made, and
  when a membrane is made of a morphology that holds it.
  `None` is taken only where it is the field's default (`lateral`, `medial`,
  `g_m`, `v_rest`, `y0_gates`): a required array and the `jac` are refused as
  `None`;
- `reversals` and `y0_gates` must be a tuple or a list itself, or a
  `numpy.ndarray` itself of numbers: each of the reversals `None` (the marker
  of a reversal that was given) or one plain number, each of `y0_gates` as an
  array field. A deque, a generator, a masked array, an array of objects and
  a holder of a class of your own are refused before they are read. An
  array of reversals must have at least one dimension and one element per
  entry along its first axis. The number of reversals is not checked here;
- the numbers in `fits`, when it is a `constants.GateFits` itself, are plain
  numbers, with `None` only where the default fits hold it (`two_gate`, `e_h`,
  `ih_axon`). The `morph` of a membrane must be an object that can be a
  morphology: `0`, `""`, `False`, a list and `None` are refused by name, and
  a membrane is not made of a `Morphology` itself that would be refused;
- Where `mem` or `morph` is optional, only `None` selects the default. The
  cell and membrane builders, `multi.mso_axon`, and `msoaxon.run` with a
  `Multi` reject built-in values such as `0`, `False` and empty text by name.

An object of a class of the caller's, derived from `Membrane` or `Morphology`
or only like one, is outside this and is used as it is: its fields are not
checked, a field may be read more than once (a property of it runs each
time), it keeps every attribute of its own, and one that is false to
Python is taken as not given. `labels`, `key`, `settings` and `chain` are not
checked as numbers; a `fits` that is no `GateFits` itself is used as it is.

A keyword that a function hands on to another is checked when the function is
entered, also when there is nothing to compute, and the error names the
function that was called: the `g`, `tau` or `nodes` that
`bilateral_spike_probability` gives to the fibres, a scan's `amp`, and the
keywords in `model_kw=` of `threshold.halving_threshold` and in `kw=` of
`resonance.best_frequency` (`model_kw['max_step'] must be ... of
halving_threshold()`). The one exception is `batch`: what a row's call raises
is that row's `"error"`, so a keyword of the quantity that is no
plain number is refused in every row, in the quantity's name, and with no cell
there is no row and no error. `batch`'s own `seed` and `workers` are checked
when it is entered.

The error says what to pass instead only where that is then taken and loses
nothing: `int(...)` for a seed or a count (`int(...)` of the real part for
`7+0j`), no `float(...)` for a complex number with an imaginary part or for
text that a float cannot hold (`"1e500"`), and no `list(...)` for an argument
that is one number. This is tested for every numeric argument of the public
functions: each advice is applied, and the call must then do what it does for
the plain value. For the fields of input objects it is tested by cases.

**The cost of a run** grows about as `t_end / max_step`: the solver chooses its
own steps up to `max_step`, and a run that stops on a spike ends early. Nothing
limits it, so a very small `max_step` runs for a very long time.

## When there is no result

One rule holds for the functions of the API. A **threshold** that was not
found is `inf`. For the thresholds of a sine and of an EPSG train this is also
the answer if the search found firing only in ranges narrower than 0.1%. A **derived number** (a width, a
frequency, a delay, a fraction, an amplitude) that does not exist is `nan`. A
result is never `None`, so its fields can be read, and put into an array,
without a check.

| Function | Where there is no result | It gives |
|---|---|---|
| `somatic.rheobase_current`, `coincidence.coincident_threshold`, `resonance.sine_threshold_current`, `resonance.epsg_train_threshold_conductance` | nothing fires up to the ceiling | `inf` |
| `coincidence.coincident_threshold` and `axon_spike_height` of a `Multi` | no spike at the cell's `node`, but the axon met the criterion at another compartment (#506) | a `ValueError` that names the compartments |
| `coincidence.coincident_threshold_curve`, `prepulse_coincident_thresholds` | nothing fires up to the ceiling at one delay or pre-pulse | `inf` in that place |
| `coincidence.lowest_threshold` | nothing fires at any delay | `threshold` `inf`, `delay` `nan` |
| `coincidence.coincidence_window` | nothing fires | `threshold` `inf`, `width` `nan` |
| | it still spikes at `max_delay` | `width` `nan` |
| `coincidence.coincidence_window_edges` | nothing fires | `threshold` `inf`, `lo`, `hi` and `delay` `nan` |
| | it still spikes at `max_delay` on one side | that edge `nan` |
| `coincidence.threshold_curve_width` | the curve does not cross the level | `nan` |
| `resonance.spike_resonance_scan`, `epsg_resonance_scan` | nothing fires at any frequency | `threshold` `inf`, `f_best` and `dip` `nan`, `resonant` False |
| `resonance.subthreshold_resonance_scan` | the cell is not resonant | `f_res` and `z_peak` `nan`, `resonant` False |
| `measure.tuning_summary` | the curve does not fall below half its peak | `width`, `centre`, `lo` and `hi` `nan`; for a curve of zeros `centroid` too |
| `initiation.site_fractions`, `initiation_fractions` | there is no spike | `n_spikes` 0 and the four fractions `nan` |
| `initiation.spike_sites` | there is no spike | an empty list |
| `somatic.ap_amplitude` | the step does not fire | `fired` False and every number `nan` |
| | it fires, but the inflection is not distinct | `distinct` False; `amplitude`, `t_inflection` and `v_inflection` `nan` |

In this table a cell "fires" when the compartment that the spike test reads, the
cell's `node`, meets the criterion. Only `coincident_threshold` looks at the rest
of the axon where its search finds nothing. With `inf` from another search the
axon may have fired elsewhere ([the models page](models.md)).

Two kinds of function do not follow it:

- `threshold.halving_threshold` returns its ceiling, `max_amp`, where nothing
  fires below it, as `BinarySearch.m` does.
- `coincidence.axon_spike_height`, `coincidence.spike_criterion` with a
  `Relative` criterion, and `coincidence.calibrated_gna2` raise a `ValueError`:
  the height, or the conductance, that they were asked for does not exist.

`ap_amplitude`'s `trace` is no number and can be `None`: without
`with_trace=True`, since it was not asked for, and for a step that does not
fire, with `with_trace=True` too. Read `fired` before you use it.
