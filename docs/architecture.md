# Architecture

This page is for developers. It says which part of the code does what, and
why it is built that way. Python describes the cell, sets up the experiment
and reports the result. Rust evaluates the equations and advances them in time.

```{code-block} text
Multi or Two          the cell                      msoaxon/models.py
  coincidence, ...    the question asked of it      one module per topic
    _dispatch         one run, trial or search      msoaxon/_dispatch.py
      mso_axon, two_cpt   checks, membrane, start   msoaxon/multi.py, two.py
        _solve, _fast     restarts, stops, cache    msoaxon/_solve.py, _fast.py
          msoaxon_core    the Python binding        rust/src/lib.rs
            msoaxon-engine  equations and solver    rust/msoaxon-engine/src/
```

## One run, step by step

```python
import msoaxon

cell = msoaxon.Multi()
t, x = msoaxon.run(cell, "step", 5, 10, 4000.0, 15)
soma, axon = x[:, 0], x[:, cell.node - 1]
```

This puts 4000 pA into the soma from 5 to 10 ms and ends at 15 ms. Each row of
`x` is the state at one time in `t`. The first columns are the voltages [mV].
Compartments are numbered from 1, columns from 0.

1. A `Multi` or a `Two` holds what stays the same from run to run: the starting
   voltage `v0`, the compared node, the channels, the solver's tolerance. A
   `Multi` rests at its `v0` only with `rebalance_rest=True`. The cell is
   frozen. The stimulus and its site belong to the call.
2. `_dispatch._run` makes most runs. It resolves the cell (`models._resolve`
   builds or looks up the membrane) and calls `multi.mso_axon` or `two.two_cpt`.
   The exception in the package is `initiation.initiation_fractions`, which
   calls `multi.mso_axon` itself.
3. The model function checks its arguments, sets the start and lists the times
   at which the input switches on or off (`_solve.breakpoints`). The solver
   restarts at each of them, so that no step passes over an edge.
4. `_fast.py` gives the settings to the Rust model. `_solve.integrate` takes the
   stretch before the first input from a cache, where it can, and makes one call
   that runs the other segments.
5. Back come all accepted solver steps, so `t` is not evenly spaced. To compare
   two traces, interpolate both to the same times.

## Where to look

| Question | Start in |
|---|---|
| a channel, the leak, the rest of `Multi` | `multi.membrane`; the equations are in `core.rs` |
| the shape of the axon or the dendrites | `multi.with_axon`, `multi.with_dendrites` |
| a conductance of `Two` | `two.get_params`; the equations are in `two.rs` |
| a synaptic event: onset, peak, site | `synaptic.py` |
| a constant both languages use | `constants.py`, `_solve.py`, `consts.rs` |
| does the cell fire? | `_solve.spike_decision`, `_dispatch.spikes` |
| a threshold | `coincidence.py`, `somatic.py` or `resonance.py`, then `_bisect.py` |
| a refused argument | `_checks.py`, `_common.py`; [How inputs are checked](input-checks.md) |
| many cells or many runs | `_batch.py`, `_parallel.py` |

[The Python port](port.md) says which module came from which MATLAB file, and
what the main other modules hold.

## Python and Rust

There are two crates. `rust/msoaxon-engine` has the equations, the solver and
the searches, and must not depend on Python; the tests on GitHub check that.
`rust/src/lib.rs` is the thin binding, built as the package `msoaxon-core`. It
reads Python's arguments and hands back the results.

These stay in Python on purpose: the builders (`multi.membrane`,
`two.get_params`, `synaptic`), plotting and everything random. Noise is drawn
in Python and passed to Rust as input, so a seed does not depend on the crate.

`segments.rs` and most of `searches.rs` repeat functions of `_solve.py` and
`_bisect.py`. Change both sides together: tests compare them bit for bit. The
equations in `core.rs` keep the order of operations of the old numpy code.
Reordering a sum moves the last digit, and so the solver's steps.

## The solver

The solver is [diffsol](https://github.com/martinjrobins/diffsol)'s BDF, a
method for stiff equations, at one fixed version. It is pure Rust, so there is
no C or Fortran library to build. What `integrate.rs` adds to it:

- The Jacobian has few entries, at known places. The code hands over that
  pattern and fills it from formulas. In the
  [trial that chose diffsol][trial], a model of 315 states took 28 times less
  time per step with a sparse matrix than with a full one.
- diffsol has no largest step. `integrate.rs` limits the growth of the step,
  and sets a stop time where that is not enough.
- The step that finds an event ends after it. The state at the event is
  interpolated, not read from the end of the step.
- diffsol limits Newton failures over a whole solve. Here the limit is for each
  step, so that a long run does not fail for its length.

In a search the stretch before the first input is the same at each amplitude,
unless an event source of your own moves its onsets with the amplitude.
`quiet.rs` keeps it, by a key that the model functions and `_fast.py` make from
the settings. A new setting that changes the cell must be in that key. The cache
saves time and must never change a result.

## Searches

A cell fires when its node rises above the soma by the criterion, 10 mV unless
the call says otherwise. A run for a search stops there. A search returns
numbers, not the traces. To look at a strange threshold, run the cell just below
and just above it and plot the node minus the soma.

A threshold search for a pair of EPSGs, a train of them, a current step or a
sine runs in Rust as a whole. If it finds no threshold, Python may make more
runs, to say why. With a tuple of events or an event source of your own, and for
the two edges of a window with events or inhibition, Python makes each run.

A threshold search also makes one run with the searched amplitude at 0, and
refuses a cell that fires in it
([the spike criterion](spike-criterion.md#a-cell-that-fires-before-its-input)). Inputs that are not
searched, such as an inhibition or a fixed earlier event, stay on in that run. A
search with a `ceiling` of 0 is the exception: it returns `inf` without this
run. A relative criterion still needs its own reference runs first, and raises
if they give no spike.

## Rules of the public functions

- Most functions that measure a cell take the cell first and are named after the
  quantity (`rheobase_current`). Two that differ: `resonance.best_frequency`
  takes the function that it scans before the cell, and
  `threshold.halving_threshold` takes no cell. The docstring gives the units.
- One number usually comes back as a float (`soma_impedance` gives a complex
  number), and different numbers of one result as a named tuple. One value for
  each delay or trial usually comes back as an array (`spike_probability`), and
  `msoaxon.batch` gives a list of rows, each a dict.
- A constant of the five modules in `_watch.WATCHED` (such as `multi` and
  `synaptic`) can be changed between runs only if it is one of the few in
  `_watch.SUPPORTED`. The others there are refused. For most of them a change
  would reach only a part of the model, because msoaxon used them when it was
  imported or Rust has a copy. Constants of the other modules are not watched:
  do not change them, but pass the argument (`criterion=20.0`, not
  `coincidence.FACTOR = 20.0`, which gives no error, leaves the default
  criterion as it is and can change the reference of a `Relative` one).
- `msoaxon.batch` makes one task per cell, and gives each row its own seed if
  the quantity takes one.
- A pool that msoaxon makes never forks the process that called it, because a
  fork of a process with threads can hang. Where the system's default is to
  fork, msoaxon uses `forkserver`: a separate server process, without other
  threads, forks the workers (`pool_context` in `_parallel.py`).

[trial]: https://github.com/JJBalisan/msoaxon/tree/v2.0.0rc1/prototype/diffsol-probe
