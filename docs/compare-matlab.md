# msoaxon against the original MATLAB code

In this one run, on one machine, msoaxon took less time for every single run
and delay sweep. For single runs the median speed ratios were 32.6× for 45
compartments and 19.7× for two. The codes were timed as shipped and
[do not do the same work per call](#how-it-was-measured). For the sweep of five
delays msoaxon took less time on one core than on all cores. In the
45-compartment model MATLAB's solver was the more accurate at the same nominal
tolerance.

The two codes also differ in how they search for spikes and how they handle
KHT in the two-compartment model. Read the [causes](#every-difference-and-its-cause)
alongside the [timings](#headline-numbers).

msoaxon 2.0.0 beside the MATLAB code of 2020 that it was ported from, on
one machine: the results of the same inputs, the speed, the accuracy for the
time spent, start-up and memory, and the two projects themselves.
The MATLAB files are the unchanged ones at the tag
[v1.14.0](https://github.com/JJBalisan/msoaxon/tree/v1.14.0); msoaxon is
2.0.0rc1: the run was made on commit `10176f3d`, which holds `main` as it
was at `1287c5b`. The line and test counts are of that commit.

These comparisons use somatic input for the two-compartment model.
They do not establish agreement for axonal conductance. For that input
msoaxon now uses the axon voltage and `TwoCptODE.m` uses the soma voltage.

The numbers on this page are from one run of the hand-started
`compare-matlab` workflow,
[run 51400476439](https://github.com/JJBalisan/msoaxon/actions/runs/51400476439),
of 23 December 2026, with one exception that the page marks each time: the
figures for msoaxon at tolerances of 1e-12 and 1e-13, and those with
`TwoCptODE.m`'s resting KHT put back. They are from a later check on
another machine (Windows), which ran msoaxon again beside MATLAB's runs of
that run's files. [The run's page](compare-matlab-run.md) is what
`scripts/compare_matlab/report.py` writes from that run's files:
every table of it, with how each number was measured. This page gives its
headline numbers, the cause of each difference, and what the script cannot
measure: what each code can do and what it costs.
[What remains between the tight runs](compare-matlab-residuals.md) is a
second page from the same files, made by
`scripts/compare_matlab/residuals.py`: it is that later check, and shows
the cause of the differences that are left when both codes run at a tight
tolerance. The run's raw files are
its artifact `compare-matlab`, which GitHub keeps for 90 days.

## How it was measured

- **One machine for both.** One GitHub-hosted machine (`ubuntu-24.04`):
  an AMD EPYC 9V74, 4 processors. MATLAB R2026b with no toolbox; msoaxon 2.0.0rc1 on
  Python 3.13.18 with numpy 2.5.3.
- **The original files unchanged, at their own settings.** `msoAxon.m`,
  `TwoCpt.m`, `BinarySearch.m` and `Synaptic.m` are called as they are, from
  an empty folder with the tag's folder first on MATLAB's path. Their own
  solver settings are kept (`ode15s`; `msoAxon.m` at a tolerance of 1e-8,
  `TwoCpt.m` at 1e-6 with a largest step of 0.1 ms), and so is MATLAB's own
  choice of one computational thread on this machine. One thing only is
  edited, and in a scratch copy: the tolerance, for the tight runs that
  the accuracy is measured against.
- **msoaxon as shipped.** Public calls, the Rust integrator, the default
  tolerance of 1e-8 in both models.
- **The two codes do not do the same work per call.** The times compare
  the codes as shipped, and msoaxon integrates less for the same result, in
  two ways. In a search, `BinarySearch.m` integrates every trial to its end
  time of 20 ms and then looks through the saved trace for a spike;
  msoaxon stops a trial at its first spike. So the eight model runs that
  each code makes for a threshold are not eight equal integrations. And
  msoaxon keeps the stretch before the input starts (here the first 5 ms),
  which is the same for every run of one cell, and does not integrate it
  again; MATLAB integrates it every time. That helps the trials of a
  search with an EPSG pair, and the timed repeats of a single run after
  the first of them (a round's time is the median of its repeats). The
  warm-up run is of the cell at node 3. The 45-compartment model keeps one
  stretch shared by all nodes, so its input 3, at node 5, finds it kept; the
  two-compartment model keeps a separate one for each node, so its input 3 starts
  with nothing kept. It does not hold everywhere: the two-compartment model
  keeps nothing for a step or a `Synaptic` input, so its two step inputs
  and its rheobase search gain nothing from it. A first run in a new
  process has nothing kept (and pays other first-call costs): for input 1
  in the 45-compartment model it took 22.6 ms against 16.8 ms for the
  repeats. How much of each ratio comes from these two was not measured.
- **Taking turns, several rounds.** The speed part runs five times, MATLAB
  and msoaxon in turns, and who goes first changes with the round; the
  larger job three times; each start-up five times. A table gives the median
  with the range, never the best case alone.
- **The inputs** are in `scripts/compare_matlab/cases.json`: eight runs of
  20 ms (three EPSG pairs, two EPSGs, two steps, one ramp), a run of 100 ms
  without input, one `Synaptic` input, the threshold of an EPSG pair at 25
  and at 100 delays, and the rheobase.
- **`Synaptic.m`'s noise** comes from MATLAB's random generator, which numpy
  cannot repeat. MATLAB's own conductance trace is saved and handed to
  msoaxon, so both run the same input.
- **Reading a run between its points.** The two solvers save different time
  points. To compare two runs, one is read at the other's time points by a
  cubic spline through its samples, on each stretch between the times at
  which the input starts and stops. Straight lines between the samples
  would add 0.003 to 0.006 mV to a difference of the 45-compartment model,
  far more than either solver's error; the run's page gives that figure
  beside the other.

## To repeat it

```bash
gh workflow run compare-matlab.yml -R JJBalisan/msoaxon --ref main
gh run download RUN -R JJBalisan/msoaxon -n compare-matlab -D results
uv run scripts/compare_matlab/report.py results page.md RUN
uv run scripts/compare_matlab/residuals.py results residuals.md RUN
```

The workflow needs nothing but a public repository on GitHub: MathWorks
licenses MATLAB there without charge. It never runs on a pull request. It
takes a little over an hour. The last two commands write the run's page and the page of what
remains between the tight runs again from the files; the workflow also
shows the first as the run's summary. The second runs msoaxon on your
machine, beside MATLAB's saved runs. A new run gives
other times, and on another processor the last digits of a difference may
change; the thresholds are whole numbers and should not.

With a MATLAB of your own, each part runs alone (`OUT` and `ORIG` are
folders: the results, and the `.m` and `.mat` files of v1.14.0):

```bash
matlab -batch "addpath('scripts/compare_matlab'); compare_msoaxon('results', 'OUT/matlab_results.json', 'ORIG')"
uv run scripts/compare_matlab/compare_python.py results OUT/python_results.json --matlab-results OUT/matlab_results.json
```

and so on for `accuracy`, `speed` (rounds 1 to 5), `job` (rounds 1 to 3),
`startup.py` and `size.py`, as `.github/workflows/compare-matlab.yml` lists
them.

## Headline numbers

MATLAB's value, msoaxon's, and MATLAB's over msoaxon's. A time is the
median over the rounds with the range in brackets; where a row says so,
it is the range over the eight inputs. The run's page says how each row
was measured. Three things to read with the table:

- The times are of the two codes as shipped, which do not do the same work
  per call (above): msoaxon stops a search's trial at the first spike and,
  for most inputs, keeps the stretch before the input.
- MATLAB is on one computational thread, its own choice on this machine. In
  the rows "MATLAB serial, msoaxon on all cores" MATLAB's time is the same
  serial time as in the row above, against msoaxon on four cores. Only the
  last sweep of 100 delays asks MATLAB for four threads.
- Memory is in MiB (2^20 bytes): 797.3 and 87.54 MiB are 836.0 and 91.79 MB.
  Sizes on disk further down are in MB (10^6 bytes).

|  | MATLAB | msoaxon | MATLAB over msoaxon |
|---|---|---|---|
| One run, 45 compartments: range over the 8 inputs | 141–556 ms | 4.09–19.9 ms | 32.6× (24.3–36.8) |
| One run, two compartments: range over the 8 inputs | 15.1–32 ms | 0.919–1.57 ms | 19.7× (16.1–24) |
| Sweep of 5 delays, both models, bisection: MATLAB serial, msoaxon on one core | 16.77 (16.59–16.86) s | 0.1955 (0.1953–0.1999) s | 85.8 (83.89–85.9)× |
| Sweep of 5 delays, both models, bisection: MATLAB serial, msoaxon on all cores | 16.77 (16.59–16.86) s | 0.3973 (0.3921–0.4041) s | 42.26 (41.05–42.73)× |
| Sweep of 25 delays, both models, bisection: MATLAB serial, msoaxon on one core | 84.98 (83.97–85.02) s | 1.094 (1.093–1.095) s | 77.63 (76.74–77.75)× |
| Sweep of 25 delays, both models, bisection: MATLAB serial, msoaxon on all cores | 84.98 (83.97–85.02) s | 0.5067 (0.505–0.5072) s | 167.7 (166.3–167.8)× |
| Sweep of 100 delays, both models, bisection: MATLAB on one thread, msoaxon on one core | 443.3 (441.8–445.8) s | 5.984 (5.973–6.013) s | 73.97 (73.72–74.5)× |
| Sweep of 100 delays, both models, bisection: MATLAB on 4 threads, msoaxon on all cores | 366 (364.9–369.8) s | 2.837 (2.825–2.849) s | 129 (128.1–130.9)× |
| A new process: start, one 45-compartment run, stop | 3.501 (3.364–3.58) s | 0.3603 (0.3577–0.3718) s | 9.506 (9.328–9.966)× |
| Peak memory of that process | 797.3 (796.6–799.2) MiB | 87.54 (87.43–87.76) MiB | 9.113 (9.083–9.131)× |
| Solver's error at its own tolerance, 45 compartments: range over the 8 inputs | 3.05e-06–1.52e-05 mV | 1.91e-05–0.000205 mV | 0.0994× (0.0649–0.251) |
| Solver's error at its own tolerance, two compartments: range over the 8 inputs | 0.000167–0.00175 mV | 4.08e-06–6.42e-05 mV | 43.5× (7.95–169) |

The results in short: the 45-compartment model gives the same thresholds in
both codes at every delay tested, and voltages whose differences are all
traced to the solvers. The two-compartment model differs, by up to 0.72 mV and at 2
of 100 delays by 2 or 3 nS, because msoaxon computes its `gKHT` differently
on purpose; with `TwoCpt.m`'s value msoaxon reproduces MATLAB's thresholds
at every delay.

## Every difference and its cause

A difference gets one of three causes: **the solver** (it shrinks to
nothing when both sides run at a tight tolerance), **a departure made on
purpose** ([Validation](validation.md) lists them under "Deliberate
differences"), or **UNEXPLAINED**. No difference of this run is left
UNEXPLAINED. Two did not pass the limits below as the run's page has
them: the two `Synaptic` runs, whose tight runs differ by more than
1e-5 mV. Everything else passed, the rest run and the eight inputs of the
two-compartment model with `TwoCpt.m`'s `gKHT` included. A further check,
which [the second page](compare-matlab-residuals.md) holds, shows the
cause of the two `Synaptic` remainders, and also of the small remainders
of the two-compartment model, which were within the limits. That page's
msoaxon runs were made on another machine than the run's.

What each comparison allows:

| Comparison | Counts as the same when |
|---|---|
| Thresholds and rheobase by the same search (`BinarySearch.m` and its port `halving_threshold`) | the values are equal: they are whole nS, and pA rounded to 10 |
| Voltages, cause "the solver" | the two tight runs agree to 1e-5 mV, and the difference at the codes' own tolerances is no larger than the two solvers' errors added (each run against its own tight run) |
| Voltages, cause "a departure" | the two tight runs agree to 1e-5 mV once msoaxon is given the MATLAB file's value |
| Times, memory, sizes | nothing is allowed or refused: they are reported |

**The 45-compartment model (`msoAxon.m`, `Multi`).**

- *Voltage, eight inputs:* MATLAB and msoaxon differ by 1.6e-5 to 2.2e-4 mV.
  Cause: **the solver.** msoaxon's own error is 1.9e-5 to 2.0e-4 mV and
  MATLAB's 3.0e-6 to 1.5e-5 mV; the two tight runs agree to 3.6e-7 mV or
  better.
- *Thresholds:* equal at all 25 delays, at all 100 delays of the larger
  job, and for the rheobase (3780 pA). No difference.
- *Rest:* both drift alike, by −0.103 mV at the soma in 100 ms (the model
  starts from rounded gate values, a quirk kept on purpose). They differ by
  4.1e-6 mV. Cause: **the solver** (tight runs: 1.2e-8 mV).
- *`Synaptic`:* 0.0030 mV; msoaxon's own error for this input is
  0.0027 mV, and MATLAB's 0.0003 mV. Between the two tight runs 3.5e-5 mV
  remain, in the axon near 9.34 ms: more than the 1e-5 mV allowed, so the
  run's page alone does not show the solver as the cause. The second page
  does. Cause: **the solver**, msoaxon's: for this input 1e-11 is not yet
  tight enough. msoaxon's run at 1e-11 is 3.3e-5 mV from its own run at
  1e-13; at 1e-12 it is 2.6e-6 mV from MATLAB's tight run and at 1e-13
  6.5e-7 mV (the later check, on the other machine). MATLAB's reference
  stays at 1e-11, the only tight run of it there is. So this shows that
  the two codes agree to the chosen limit of 1e-5 mV, not that either is
  that close to the exact solution. Why this input needs a tighter
  tolerance than the others was not examined; its conductance has a corner
  every 0.01 ms.

**The two-compartment model (`TwoCpt.m`, `Two`).**

- *Voltage, eight inputs:* 0.014 to 0.19 mV. Cause: **a departure made on
  purpose**, the `gKHT` of the two-compartment model. `TwoCpt.m` has
  0.0114 nS, which leaves its KHT without effect; `two.py` computes it as
  it does every other conductance. The difference stays when both run at a
  tight tolerance (0.014 to 0.19 mV), so it is not the solver. With
  `TwoCpt.m`'s `gKHT` the two tight runs agree to 2.3e-6 mV or better.
- *What is left with `TwoCpt.m`'s `gKHT`, at the codes' own tolerances:*
  0.0003 to 0.0019 mV. Cause: **the solver**, at `TwoCpt.m`'s tolerance of
  1e-6. MATLAB's own error at that tolerance is 0.0002 to 0.0017 mV, and
  msoaxon's with that `gKHT` and tolerance 0.0002 to 0.0017 mV as well; the
  difference is below the two added for every input. As shipped, msoaxon
  runs this model at 1e-8, the second departure made on purpose for it, and
  its error is 4e-6 to 6e-5 mV.
- *Thresholds:* equal at 24 of the 25 delays and at 98 of the 100; at
  0.44 ms MATLAB has 93 nS and msoaxon 95, at 2.24 ms 83 and 86. The
  rheobase is equal (3850 pA). Cause: **the same departure**, `gKHT`: with
  `TwoCpt.m`'s `gKHT` and tolerance msoaxon's thresholds equal MATLAB's at
  all 25 and all 100 delays. For the 25 delays the values also do not
  change at the tight tolerance on either side, so the solver is not the
  cause there. The 100 delays were not run at a tight tolerance.
- *Rest:* MATLAB's run moves by −3.3e-7 mV in 100 ms and msoaxon's not at
  all; they differ by 6.4e-7 mV, and by 6.8e-7 mV at the tight tolerance,
  so this is not the solver. The same 6.8e-7 mV is what remains between
  the tight runs of five of the eight inputs, and up to 2.3e-6 mV in the
  other three. All of these are within the 1e-5 mV allowed; the cause was
  looked for all the same. Cause: **a departure made on purpose**, KHT at
  rest.
  `TwoCptODE.m` keeps the KHT current at rest; `two.py` subtracts it, as it
  does Na's, KLT's and h's, and takes KHT's resting conductance off the
  leak, so that rest stays at `v0` ([Validation](validation.md), under
  `gKHT`). It does so with `TwoCpt.m`'s `gKHT` too. Shown on the second
  page, by the later check on the other machine: with `TwoCptODE.m`'s way put back in memory, msoaxon at 1e-11
  drifts by the same −3.26094e-7 mV as MATLAB's tight run and is within
  5.4e-10 mV of it over the whole rest run, and within 1.2e-7 mV for the
  eight inputs. The gap to MATLAB's tight run gets smaller for the rest run and
  for each of the eight inputs.
- *`Synaptic`:* 0.72 mV. Cause: **the same departure**, `gKHT` (0.72 mV
  between the tight runs too). With `TwoCpt.m`'s `gKHT`: 0.0034 mV at the
  codes' own tolerances (MATLAB's own error is 0.0075 mV and msoaxon's
  0.0042 mV), and 1.7e-5 mV between the tight runs, in the axon near
  9.33 ms: again more than the 1e-5 mV allowed. The second page shows two
  causes together: **the solver**, msoaxon's at 1e-11 (6.2e-6 mV from its
  own run at 1e-13), and **the departure** of KHT at rest (see Rest above).
  With msoaxon at 1e-13, 9.886e-6 mV remain; with `TwoCptODE.m`'s resting
  KHT put back as well, 1.106e-6 mV (the later check, on the other
  machine). Both are below the 1e-5 mV allowed, the first only just. What
  then remains cannot be given to one solver or the other: MATLAB's
  reference stays at 1e-11.

**Both models.**

- *Time of a peak:* up to 0.008 ms apart (0.012 ms in the run without
  input, whose peak is flat). Cause: mostly **the solver**: a peak is the
  largest saved sample, and each solver saves its own time points. In the
  two-compartment model the `gKHT` departure changes the voltage itself,
  and so moves the peak too; the two were not told apart.
- *Coincidence window:* read off the curves of the same search it is the
  same in both codes, 0.3147 ms for both models. msoaxon's own search gives
  0.3538 ms (45 compartments) and 0.3495 ms (two). Cause: **a departure
  made on purpose**, the search: `BinarySearch.m` stops at a step of
  0.59 nS and rounds to a whole nS, msoaxon's own search goes to a relative
  1e-4. The model is the same.

**Departures that these inputs do not reach.** The comparison has no
`ramp2`, `sine` or `SynapticPair` input, no negative ramp and no threshold
at the search's ceiling. So it says nothing about the negative `ramp2`,
`interp1q` out of range, or `location1` in `BinarySearch.m`'s second loop.
`Combine_all.m`, `Graphing.m` and `fitExp.m` are not run.

## Where MATLAB does as well or better

- **Accuracy of the 45-compartment model.** At the same nominal tolerance
  of 1e-8, `ode15s` is the more accurate in all eight inputs: its error is
  3.0e-6 to 1.5e-5 mV against msoaxon's 1.9e-5 to 2.0e-4 mV, 4 to 15 times
  smaller. It takes 24 to 37 times as long for it. msoaxon's tight run, the
  reference at 1e-11, is still faster than MATLAB's run at 1e-8 for every
  input (the accuracy table of the run's page).
- **The `Synaptic` input.** MATLAB's error is 0.0003 mV, msoaxon's
  0.0027 mV, in the 45-compartment model.
- **Speed.** In no timed row was MATLAB as fast as msoaxon. The smallest
  ratio of any round on this page is 9.328, for a new process to its first
  result. Among the single runs and sweeps in a running process it is
  16.13, for one EPSG in the two-compartment model.
- **More cores do not always help msoaxon.** For the sweep of 5 delays its
  pool of processes is slower than one core (0.40 s against 0.20 s),
  since starting the pool costs more than it saves.
- **Size.** The MATLAB code is 11 files and 1,326 lines of code. msoaxon is
  17,299 lines of Python and 10,070 of Rust, with 37,972 lines of tests.
  A code line here is a line that is not blank and does not begin with the
  comment sign. So the 1,326 hold the nine lines inside `Combine_all.m`'s
  block comment (1,317 without them), Python's count holds its docstrings,
  and Rust's count holds the unit tests written inside the Rust files;
  "tests" is the Python files under `tests/` only.
- **Nothing to build.** The MATLAB files ran as they are in the run's
  MATLAB, R2026b without a toolbox; other releases were not tried.
  msoaxon has a compiled part: a wheel for the common platforms, and a Rust
  toolchain to build it elsewhere.

## What each can do

Written by hand from the code of both: the 2020 files at tag
[v1.14.0](https://github.com/JJBalisan/msoaxon/tree/v1.14.0) and msoaxon
2.0.0rc1. Nothing in this table was measured.

| | The 2020 MATLAB files | msoaxon 2.0.0 |
|---|---|---|
| Models | The 45-compartment axon (`msoAxon.m`) and the two-compartment model (`TwoCpt.m`) | The same two (`Multi`, `Two`), and the same axon with dendrites (`multi.with_dendrites`: 55 compartments by default) |
| Stimuli | `step`, `ramp`, `ramp2`, `sine`, `EPSG`, `EPSGpair`, `Synaptic`, `SynapticPair` | The same eight, and `EPSGbilateral` (a pair at two sites) and `Events`: a list of synaptic events, each with its own time, size, time constants and compartment, with inhibition (an IPSG) |
| Currents | Na, KHT, KLT, h and leak; seven sets of active channels (`'active-full'`, `'passive'`, `'active-KLT'`, ...) | The same currents and sets. `membrane()` also changes them: KLT scaled by region or replaced by a leak, the midpoints and slopes of the Na, KHT and h gates, a two-gate h, an M current in place of KLT in the two-compartment model, temperature with Q10s ([The models](models.md)) |
| Cell shapes | One fixed geometry (`Constants.m`, stored in `Area.mat`); the two-compartment model's coupling for each node from `Coupling.mat`; the resting potential `v0` | The same geometry by default; axon geometry by `with_axon` (internode and node lengths, diameter, the initial segment's length and start, the myelin's capacitance), dendrites, and a rest rebalanced at another `v0` ([Axon geometry and dendrites](geometry.md)) |
| Thresholds | `BinarySearch.m`: a bisection for both models over a sweep of `step`, `ramp`, `ramp2`, `sine`, `EPSG` or `EPSGpair` | `threshold.halving_threshold`, the port of that bisection, and a search of its own to a relative tolerance: `coincidence.coincident_threshold`, its curve over the delay, `coincidence.coincidence_window`, `somatic.rheobase_current` |
| Other analyses | Spike count (`Spiking.m`); figures (`Graphing.m`, `Combine_all.m`, `Making_Threshold_graphs.m`); `fitExp.m`, which holds an unresolved merge conflict and does not run | Spike count; ports of those figures (`plotting.graphing`, `scripts/`), with the corrections that [Validation](validation.md) lists and without `fitExp.m`'s fits; spike probability over trials and ITD tuning; the somatic spike's amplitude; input resistance and time constant; impedance and resonance over frequency; the site where a spike starts; deprivation and inhibition protocols; export to NeuroML |
| Many runs | One after another | `batch`, `map_tasks` and the searches use a pool of processes (`workers`) |
| Solver | MATLAB's `ode15s` | A BDF integrator in Rust (diffsol), built into the package's extension `msoaxon-core` |
| Tests | None | A test suite (its size is in the run's page) |
| Licence of the code | GPL-3.0, as the repository's | GPL-3.0 |

## What must be installed, and what it costs

| | The 2020 MATLAB files | msoaxon 2.0.0 |
|---|---|---|
| To run it | MATLAB. No toolbox: the run's MATLAB had none | Python 3.11 or later with numpy, scipy, matplotlib, threadpoolctl and `msoaxon-core`, msoaxon's compiled part: `pip install msoaxon` |
| Price | MATLAB is commercial software and needs a licence from MathWorks; its price depends on the kind of licence and is not given here. This run used the licence that MathWorks gives public repositories on GitHub's machines without charge | None: msoaxon and everything it needs are free software (msoaxon: GPL-3.0) |
| On disk, on the run's machine | 4,478 MB | 295 MB for the whole environment of the run, with the test tools and without the documentation tools, and 97 MB for Python itself |
| A new process, to the first result | 3.501 (3.364–3.58) s | 0.3603 (0.3577–0.3718) s |
| Memory of that process | 797.3 (796.6–799.2) MiB | 87.54 (87.43–87.76) MiB |
| To build from source | Nothing | A Rust toolchain (`cargo`), for platforms without a wheel |

The sizes on disk are of this run's machine: MATLAB as MathWorks' action
installs it, and msoaxon's environment as `uv sync --locked --all-extras`
makes it: msoaxon's extras and the development group with the test
tools, which is more than a user's `pip install msoaxon` holds. Sizes on
disk are in MB (10^6 bytes), memory in MiB (2^20 bytes).

## Limits of this comparison

- One machine, one operating system (Linux), one run. GitHub's machines are
  shared, which the ranges show; another processor gives other times. The
  three machines of the first measurement, for msoaxon 1.13.0, were not
  used again.
- The times compare two whole stacks: MATLAB's `ode15s` running MATLAB code,
  and a BDF integrator in Rust running compiled right-hand sides. They do
  not say how fast `ode15s` would be with compiled right-hand sides.
- MATLAB's own choice here is one computational thread. The larger job was
  also run with MATLAB told to use all four processors, which made it 1.21
  times as fast.
- The runs inside `BinarySearch.m` cannot be checked for reaching their end
  time without changing the file; the run's page says which were checked
  directly.
- The second page's msoaxon runs were made on another machine (Windows)
  than the run's. There msoaxon's `Synaptic` runs at 1e-11 are 3.2e-5 and
  1.6e-5 mV from MATLAB's tight runs, where the run's own machine had
  3.5e-5 and 1.7e-5 mV: at that size the digits depend on the processor.
  msoaxon's own runs at 1e-11 on the two machines differ by 2.8e-6 mV
  (45 compartments) and 6.9e-7 mV (two compartments), as the second page
  says.
- The raw files are kept by GitHub for 90 days. After that the numbers are
  pinned by this page and the run's page only, and the workflow repeats the
  measurement, not these digits.
