# The Rust engine

## Agreement contract

Two runs of these models agree when they match the golden traces
(`tests/golden_traces.json`) to `rtol=1e-4, atol=5e-3` mV, with the final time
`t_last` equal to `t_end` exactly (`tests/test_golden.py`). That tolerance is
the same on every platform, and it is the only cross-platform promise: a
different libm, SIMD `exp`/`pow`, BLAS or compiler rounds in the last bits, the
adaptive solver then takes slightly different steps, and the difference grows
through a spike upstroke. Lopes et al. 2022
([doi](https://doi.org/10.3389/fninf.2022.874234)) found the same in a
Hodgkin-Huxley network at double precision: no two implementations matched
across operating systems and languages, and only builds with the same compiler
reproduced each other. Bit-identity is therefore tested platform by platform, and is no
contract: `tests/test_fast.py` asks the Rust right-hand side to equal numpy's
bit for bit on darwin-arm64 only. `tests/test_reference.py` asks it of its
own cases on every platform; on Linux x86_64 it needs numpy's AVX-512
functions off. The integrator, whose steps are its own, is judged by these:

- `tests/test_golden.py` holds every golden case to the tolerance above.
- `tests/test_parity.py` holds traces, search values, published numbers and
  the 28 halving outputs to stored fixtures, each with its own tolerance (P1
  to P4, under "Port contract" below).
- `tests/test_reference.py` and `tests/test_random_searches.py` compare runs
  and searches with a second implementation, the small numpy and scipy model
  in `tests/reference`. The nightly workflow gives the random searches new
  cells and inputs every night.
- The nightly job `published` runs `scripts/check_published.py`. It runs the
  scripts behind the published tables again and fails on a number outside the
  tolerance approved for it.

The subthreshold resonance numbers are read by a cubic spline between the
solver's steps, so that where the steps fall hardly matters: a change in the
last bits of `v0` moved |Z| by at most 2.8 parts in 100,000 and the
published frequencies by about 0.01 Hz; these are the changes seen, not bounds
(see [Somatic spike and resonance](spike-and-resonance.md#resonance), #518).

`scripts/benchmark_search.py --check` is not among them. It runs every spike
decision of 20 searches with and without the settled stop, which is off by
default (#363), so it compares the integrator with itself. `check_published.py`
runs it too, as a check of that stop.
Moving a published number beyond the golden tolerance is a new minor version
at least (CHANGELOG).

## The Rust right-hand sides

Rust runs every model whole ("The BDF integrator in Rust" below). `rust/`
began as a port of one function, the 45-compartment model's equations in
numpy, which spent nearly all of its time in numpy's per-call overhead on
45-element arrays. It first ran under scipy's BDF solver. This section says
how the port was made. "The scipy runs" below are runs of the numpy
equations under scipy's BDF, which the package held during the port.

msoaxon requires the extension, `msoaxon-core`, at exactly its own version
(#321). In a clone, `uv sync` builds `rust/` with maturin, which needs cargo
(rustup.rs). If it is missing, does not load or has another version, `import
msoaxon` raises an `ImportError` that names the problem and the command that
repairs it. The version compared is the one the loaded module was built as
(`msoaxon_core.__version__`) as well as the installed package's: a Python session
that stays open during an update keeps the old module. A build of the same
version from other source is refused by a number, `INTERFACE` in `rust/src/lib.rs`
and `_INTERFACE` in `msoaxon/_fast.py`: raise both when a change to one needs the
other. The extra `fast` is
empty: `uv sync --extra fast` and `msoaxon[fast]` work and add nothing.

**Without cargo.** Each release carries prebuilt `msoaxon-core` wheels (Linux
x86_64 and aarch64, macOS arm64 and x86_64, Windows x86_64; one wheel per
platform covers Python 3.11 and later). A wheel works only with the msoaxon of
the same version, so check out the release's tag too. With its tag and the
wheel for your computer:

```bash
git clone --branch vX.Y.Z https://github.com/JJBalisan/msoaxon
cd msoaxon
gh release download vX.Y.Z -p 'msoaxon_core-*.whl' -D wheels   # or save it from the release page
uv venv
uv pip install --no-sources . wheels/msoaxon_core-X.Y.Z-cp311-abi3-win_amd64.whl
uv run --no-sync scripts/combine_all.py
```

`--no-sources` takes the wheel in place of `rust/`. Don't run `uv sync` here,
nor `uv run` without `--no-sync`: both compile `rust/`. `main` is ahead of the
last release and its version ends in `.dev0`: no wheel fits it, so it needs
cargo. With a wheel of another version, importing it fails (#325, #321).

**Licences of the crates.** A wheel's extension has some 85 Rust crates and
the Rust standard library compiled into it. `rust/THIRD-PARTY-LICENSES.txt`
lists them with their licences and texts, and goes into every wheel and into
the crate's source package. `.github/third_party.py` writes it from
`Cargo.lock` and the crates; CI fails when it does not fit `Cargo.lock` or is
missing from a wheel. After a change of `Cargo.lock` or of the compiler, run
`uv run --no-project python -I .github/third_party.py write` and read what
changed: a licence that does not fit the GPL, or a crate without a text, stops
the script.

**No paths of the build.** The compiler writes `/cargo` and `/msoaxon` in
place of the builder's folders (`--remap-path-prefix` in `wheel-build.yml`),
and `.github/wheel_contents.py` does the same in the wheel's bill of materials
(SBOM). Only a wheel from `wheel-build.yml` is made like that: one that you
build yourself has your folders in it.

**From source packages (prepared for 2.0.0).** `uv build --sdist` and `uv build
--sdist rust` make `msoaxon-X.Y.Z.tar.gz` and `msoaxon_core-X.Y.Z.tar.gz`.
Installing both compiles the crate, for a platform without a wheel; it needs
cargo, and rustup fetches the compiler pinned in `rust-toolchain.toml`. The
`sdist` job of `wheels.yml` builds and installs them on Python 3.11 and 3.14,
and runs msoaxon's tests from its unpacked package on 3.14.
msoaxon's holds the package, `tests/` (with the three `.mat` files its tests
read) and `scripts/`, not the crate or the workflows. Tests marked `repository` need such files, or the
git history, and skip there. Two of the scripts, `text_numbers.py` and
`check_published.py`, compare results with the pages of `docs/`, which it does
not hold either: they need a checkout and say so. The same job builds msoaxon's own wheel from its
source package. A `v*` tag attaches all eight files (the five wheels, the two
source packages and that wheel) to the draft release of the tag
(`.github/release_files.py` first checks that they are whole, are the tag's and
are what their metadata says).

**On PyPI (from 2.0.0rc1 on).** Two jobs of `wheels.yml` upload after a
`v*` tag has built and released the files, by trusted publishing (no token is
stored): `pypi-core` the crate (five wheels and its source package), then
`pypi` msoaxon (its wheel and source package). A job `preflight` first checks
both packages whole (the five platforms, the version inside each file, msoaxon
requiring `msoaxon-core==` this very version, `twine check --strict`) and hashes the
files; both uploads use exactly those files. Each upload uses a GitHub environment of
its own and waits there for the maintainer's approval; PyPI allows one pending
publisher for each combination of repository, workflow and environment, so two
projects need two environments. Both are skipped until the repository variable
`PUBLISH_PYPI` is `true`, so a tag uploads nothing while it is unset. With the crate
there, `pip install msoaxon` takes the wheel from the index and needs
neither cargo nor a download by hand; `[tool.uv.sources]` stays for development only
(it makes uv build `rust/` instead of using the index).

`preflight` checks that the crate's name is `msoaxon-core` (`CRATE_PACKAGE`
in `wheels.yml` is the name), and `pypi-core` publishes it. `preflight` also
fails,
before any approval is asked for, unless msoaxon demands
`msoaxon-core==X.Y.Z`, with the version of the release and no condition.

Before the first upload, once (no job of the repository can do this):

1. Settings > Environments > New environment, twice: `pypi-core` and `pypi`.
   In each: Required reviewers: the repository's owner, alone (the
   first step fails for any other or any second reviewer; leave "Prevent
   self-review" off if the owner pushes the tag); untick "Allow
   administrators to bypass configured protection rules"; Deployment branches
   and tags: Selected, with the tag rule `v*`. The first step of each job reads
   these and fails unless that one reviewer is required and administrators
   cannot bypass it, but only after GitHub has created a missing environment
   *without* protection, so create them first.
2. On pypi.org (Your account > Publishing > Add a new pending publisher), one
   for each project, GitHub tab: owner `JJBalisan`, repository `msoaxon`,
   workflow `wheels.yml`; project `msoaxon-core` with environment `pypi-core`,
   project `msoaxon` with environment `pypi`.
3. Only then set the variable: `gh variable set PUBLISH_PYPI --body true` (or
   Settings > Secrets and variables > Actions > Variables). Delete it to stop
   uploads again.
4. The next `v*` tag builds, attaches to the draft release, and asks for the
   approval of `pypi-core`, then of `pypi`. Make the first one a release
   candidate: PyPI tries msoaxon's pending publisher only when the crate is
   already public. If it refuses msoaxon and the cause cannot be repaired, that
   version of the crate stays without its msoaxon, and the next version starts
   anew.

A file on PyPI is final: PyPI never accepts the same file name twice. If an
upload stops half way (say after the crate's wheels, before its source package),
use "Re-run failed jobs" on the run of the tag, and approve again. Each upload
job first asks PyPI which of its files exist: it leaves out a file whose
SHA-256 is the same, uploads the rest, and fails if a file on PyPI differs
(that is a different build under the same name; it cannot be replaced: yank the
version on PyPI and release the next one). If `pypi-core` is done and `pypi`
failed, re-running the failed jobs runs only `pypi`. **Never use "Re-run all
jobs" after an upload has begun:** it builds the wheels again with other
hashes, PyPI refuses those, and the files of the GitHub release are replaced
with ones that differ from PyPI's. PyPI's list of files can
lag behind an upload for some minutes. A retry in that time may offer a file
that is there already; PyPI refuses it, the job fails and nothing is harmed:
wait 15 minutes and re-run the failed jobs again.

A `v*` tag releases nothing unless its commit is on `main`.

**The website.** `docs.yml` publishes the pages on
GitHub Pages, for a `v*` tag that is a release (not for a release candidate) or by
hand on `main`, once the repository variable `PUBLISH_DOCS` is `true`. Before
that is set, the owner creates the environment, since GitHub creates a missing
one *without* protection:

1. Settings > Environments > New environment: `github-pages`. Required
   reviewers: the owner. Deployment branches and tags: Selected, with the
   branch `main` and the tag rule `v*`.
2. Settings > Pages > Source: GitHub Actions. Then look at the environment
   again: its reviewer must still be there.
3. `gh variable set PUBLISH_DOCS --body true`.

**One way to run.** Every run uses the Rust equations under the Rust
integrator below (#321). There is no `mode`: passing `mode=` to `mso_axon`,
`two_cpt` or `msoaxon.run`, or in `halving_threshold`'s `model_kw`, raises a
`TypeError`, and a run with `MSOAXON_MODE` set to anything but `native` or
nothing raises a `ValueError`; both say to leave it out. The model with
numpy's equations and scipy's solver that the tests compare with is in
`tests/reference/` ("Port contract").

**Drift.** The port keeps numpy's floating-point evaluation order expression for
expression (`m**4` is `powf(4.0)`, not `powi`; `np.interp`'s fused multiply-add
on arm64 is reproduced). On darwin-arm64, where numpy and Rust call the same
libm, it is bit-identical to the numpy equations.
Elsewhere only the golden tolerance is promised ("Agreement contract").
Everything the numpy equations handled is
ported: every stimulus (Synaptic, SynapticPair and Events included), the
lumped chain and `with_dendrites()` trees, `membrane()` overrides and every model type.

The two-compartment model's equations are ported the same way, every
stimulus and every `get_params` knob.
The quirks `TwoCpt.m` settles in its parameters (`'Active-sodium'`, the frozen
KLT inactivation `z`) reach Rust as the resolved values. Axonal conductance
uses the axon's voltage, unlike in `TwoCptODE.m`. Since
the numpy equations ran on numpy scalars, two of numpy's scalar paths are
reproduced:
`x ** 2` is libm `pow` (numpy's arrays use `x * x`; they differ in the last bit
now and then), and `i[soma].sum()` is numpy's pairwise sum.

**Speed** of that first step, both under scipy's BDF (Apple M1 Max, Python
3.12, best of 3; the machine was busy, so read the ratios rather than the
seconds):

| | numpy equations | Rust equations | Speed-up |
|---|---|---|---|
| one right-hand side call (315 states) | 63.5 µs | 3.5 µs | 18× |
| one run (EPSG pair, 20 ms) | 0.42 s | 0.15 s | 2.8× |
| one coincident threshold (45 compartments, delay 0.1 ms) | 3.16 s | 1.19 s | 2.7× |
| one coincidence window (45 compartments, margin 0.03, `delay_tol=1e-3`) | 3.78 s | 1.41 s | 2.7× |
| `scripts/benchmark_search.py --check` (all 20 searches, both models) | 274 s | 124 s | 2.2× |

Every value above came out identical with both, and `benchmark_search.py
--check` reported the same values, run counts and 0 mismatches in each. The rest
of a run is scipy's own Python (step control, the sparse finite-difference
Jacobian, LU), which caps the gain near 3×; these numbers predate the
two-compartment port (#108, timings under "The BDF integrator in Rust").

`tests/test_fast.py` compares the right-hand sides with the reference's on
sampled states across every covered configuration (to 1e-12 relative, and bit
for bit on darwin-arm64), and `tests/test_golden.py` runs every golden trace.
CI runs the suite on Linux (x86_64 and aarch64), Windows and macOS. A
pull request runs on the Macs only if it changes the crate, the locked
dependencies or one of the few other files that `changes` in
`.github/workflows/test.yml` lists; main's own runs always include them.

### The BDF integrator in Rust

It takes the rest of the time loop out
of Python: the same Rust right-hand side, integrated by a Rust BDF solver
([diffsol](https://github.com/martinjrobins/diffsol) 0.18.0, pure Rust, no
SUNDIALS or SuiteSparse) instead of scipy's. It is the only integrator
(#106). A diffsol failure raises `RuntimeError("integration failed on
[a, b]: diffsol: ...")`. diffsol gives up on the 51st Newton
failure of a whole solve, which a long run can reach although every step
recovers (#245), so msoaxon applies that limit to each step instead.

Memory, for a direct caller of `msoaxon_core` (#435): what the caller sets the
size of raises `MemoryError` if it does not fit (arrays, sequences, a
stimulus's table, a prefix's key, a trajectory, the model's copy for an
integrator or a search, the work space of `f(t, x)`). An array argument is
read after every argument of the call is converted, as it then is. The
solver's own matrices and vectors are not covered:
diffsol and faer build them with no way to fail, and their size is the number
of compartments. A model with more compartments than memory holds can still end
the process. Nor are the few small objects of fixed size that every call makes
for Python (an array's header, a float for an error's text, what is made while
the arguments are read or an error is raised): pyo3 and numpy's crate panic if
Python has no memory for one. The module's docstring says both.

What runs where: `mso_axon` still splits the run at the stimulus breakpoints
and describes the two stops; `_solve.integrate` hands every segment after
the cached prefix to `_fast.Native.run_segments`, one call to
`msoaxon_core.Integrator.run_segments` (`rust/msoaxon-engine/src/integrate.rs`).
Rust then runs the segment loop: each segment from the last state of the one
before, every step, Newton iteration, Jacobian, LU and event test, until
`t_end` (exactly) or an event, and returns the whole trajectory at once: the
start, every accepted step, and the end or the event. The pre-stimulus prefix
comes from Rust's own cache (`msoaxon_core.Integrator.quiet_prefix`,
`rust/msoaxon-engine/src/quiet.rs`): 64 prefixes and 256 MiB of buffers at
most (the fixed bytes of an entry are not counted), the one used longest ago
dropped first, a larger one not kept, by
the model's settings, with the key pickled and the floats
compared by their bits. `_solve` is a private interface for diagnosis: after
`from msoaxon import _solve`, `_solve.quiet_cache_len()` and
`_solve.quiet_cache_bytes()` read the cache and `_solve.clear_quiet_cache()`
empties it; a run that a caller still holds stays, and whether the system
gets the memory back then is the allocator's choice. The searches' yes/no runs
(`_dispatch.spikes`, `response`) go one step further: Rust reads the run as
`_solve.spike_decision` does (`Integrator.decide_segments`) and returns only
(spiked, peak, t_last), so no trajectory crosses the binding. The EPSG-pair
searches of `coincidence.coincident_threshold` (and
`coincident_threshold_curve`) go further still: their runs differ only in the
amplitude, so Python sets up one run (`_dispatch.search`) and Rust runs the
whole search (`Integrator.smallest_crossing`), setting each probe's amplitude
on the same right-hand side, with the values of `_bisect.smallest_crossing`
over `response` to the bit; `threshold.halving_threshold`'s halving searches
(`Integrator.halving`) and `somatic.rheobase_current`'s step search likewise.
`resonance`'s sine and EPSG-train thresholds run there too, but with another
search, `_bisect.lowest_crossing` (the same method with `scan=True`), because a
train can fire in several ranges of the amplitude (see "Resonance").
`coincidence.coincidence_window`'s delay search is run the same way
(`Integrator.delay_crossing`): each probe moves the pair's second EPSG and
rebuilds the run's edges and settled stop as Python would, and
`spike_probability`'s pair trials run in tasks of up to 16, each task one call
of `Integrator.pair_trials`. With two different input sites it is one call per
order of the sites that occurs among the task's trials, at most two per task.
Each trial moves both onsets and solves its own quiet prefix. An event-driven
search (`events=`, `coincidence_window_edges`, `lowest_threshold`) still probes
from Python, except a `coincident_threshold` over a `synaptic.PairSource` (as
`prepulse_coincident_thresholds` runs): Rust holds its pre-pulses and IPSG at
their peaks while each probe sets the pair's (`Integrator.hold_events`).
`coincidence.spiking_trials`' trials run in Rust a task at a time
(`Integrator.event_trials`): each sets its event list on one run and rebuilds
the edges, quiet prefix and settled stop as Python would.
`initiation.spike_sites`, which reads where each spike started from a run's
traces, runs in Rust too (`find_spikes` in the crate), with Python's spikes to the bit where
scipy's spline is the crate's (Windows and Linux on x86_64), and so does
`coincidence.threshold_curve_width` (`half_width`, numpy's width or
error) for a float margin and one-dimensional curves; any other input stays in
numpy. The integrator is built once per right-hand side and reused for every
segment of the run.

**Agreement.** The integrator's steps are diffsol's, not scipy's, so it is not bit for
bit the reference. It is judged as the contract says ("Agreement contract"
above): `tests/test_golden.py` runs every case, dendrite trees included, and
the parity fixtures, the reference model and the nightly check of the
published numbers hold the rest.

**Jacobian.** diffsol is given the pattern explicitly, not left to detect it:
`core::tree_jac_sparsity` of the run's own morphology (the Rust twin of
`multi._tree_jac_sparsity`; every stimulus couples a compartment only to
itself). The Jacobian is filled analytically (`MultiRhs::jacobian`, the exact
partial derivatives of the right-hand side on that pattern, cross-checked in
cargo against central and forward differences); diffsol's matrix-free `J v`
products stay forward differences on two right-hand-side calls (step
`1e-7 (1 + max |x|)`).

**Newton solve.** The Newton matrix I - cJ has a fixed shape (each gate
couples only to itself and its own compartment's voltage; the voltage block is
a tree), so it is solved directly on that structure: every gate is eliminated
into its compartment's diagonal, then the tree is solved leaves to root, in
O(n) with no ordering or symbolic step. A linearisation whose pattern is not
exactly that, or whose tree pivot falls under 1e-3 of its diagonal, goes to
faer's sparse LU instead (`MSOAXON_NATIVE_LOG_FALLBACK=1` logs each one; none
occurs on the golden cases or the benchmark).

**max_step.** diffsol has no step cap, so `max_step` is emulated: before every
step the controller's growth bounds are narrowed so that no step is proposed
past the cap, and should one still be longer the integrator's stop time is
moved to one `max_step` ahead. That includes a segment's first step, whose
length diffsol's initial-step heuristic picks, so a small cap can be shorter
than it (the heuristic picks about 1e-4 ms from `two_cpt`'s exact rest). Only
the step length is bounded; the tolerances are never changed.

**Events.** `spike_event` and `settled_event` carry a `spec` the Rust segment
reads; Rust evaluates the same functions as root functions, stops on a rising
crossing only (solve_ivp's `direction = 1`) and returns the state interpolated
at the root, which lies inside the last accepted step (that step's end is not
output, as in solve_ivp). The settled stop keeps the strict "every dV < 0",
and asks that axon − soma does not grow (#279) and that every voltage is below
−50 mV (#293).
With no input it can therefore fire right at `t_off` in a run that scipy
integrated to `t_end`: the same answer, an earlier stop.

`"Events"` runs in Rust like every other stimulus: its event table goes
to Rust whole and each event is evaluated at its own compartment, so the
Jacobian pattern above is unchanged.

**The two-compartment model** (#108) runs under the same integrator
(`integrate::Model`, implemented by `MultiRhs` and `TwoCptRhs`): its 11 states
have an analytic Jacobian on a fixed pattern (`two::jac_sparsity`; both
voltages couple through the axial current, and each input conductance
contributes to its own diagonal entry)
and the Newton matrix goes to faer's sparse LU, the tree solver's shape being
the 45-compartment model's. `TwoCpt.m` integrates at
`RTOL = ATOL = 1e-6`, where Rust's and the scipy runs differed by about the
golden
tolerance (rtol 1e-4 / atol 5e-3 mV) at one point on an upstroke, and which runs
crossed it depended on the platform: a synaptic input was at 0.99 of it on
darwin-arm64 and 1.09 on Linux x86-64. At 1e-8, as for the 45-compartment model,
every run in `tests/test_fast.py` is at 0.59 of it or under on darwin-arm64, and
1e-8 is the default, as for that model.

The numbers published here are the Rust integrator's, held to the golden
traces, and at the printed precision the scipy runs can differ from these numbers
in the last digit. Windows move by up to 0.3 µs, which is enough to change how
they round: scipy and Rust give 199.05 and 199.07 µs for the 3% window, 167.38 and
167.24 for `GOLDWYN_2019`'s (167.2 at rtol 1e-10 with both searches at 1e-6) and 215.26 and 215.53 for the
Myoga EPSG at the 50% criterion. `GOLDWYN_2019`'s rheobase is 2069.6 and 2069.4
pA, a sine `BinarySearch.m` point two search steps apart is 11559.4 and 11563.1
pA. The passive-step peak (`passive_response`'s default −2 pA step) is 4.8730 MΩ
and at rtol 1e-10 4.8729, so its first four digits are settled. 1.x's exact mode
gave 4.8690: it read the voltage linearly between the solver's steps, where a
cubic spline reads it now (#570). The tighter tolerance also corrected the passive-step `tau`, in
both integrators: on a grid of 20001 points it is 0.1137 ms at 1e-6 and 0.1197 at
1e-8 and 1e-10, and on `passive_response`'s default grid 0.1135, 0.1187 and
0.1189.

The golden tolerance holds for the golden runs, not for every input. In a random
sweep of 400 runs over stimuli, nodes and knobs (`scripts/random_sweep.py`), 4 of
the 364 from a stable rest went past it at a sample point, by at most 2.9 times,
and none failed in either integrator. All 4 are of the 2-compartment model, and at a
solver tolerance of 1e-12 the two integrators agree on them to under 0.1 times it.

An unstable rest is where the two integrators part. With `active-full`, only node 45
has a positive leading eigenvalue at −68 mV (0.08 /ms). More nodes join as the
rest rises: from node 17, with gaps, at −65 mV, from node 7 at −62 mV and from
node 6 at −60 and −58 mV (1.7 /ms at node 6, 38 at node 13, 57 at node 45). Nodes
3 and 5 stay stable at all of these and at −50 mV; node 4 does not, at −55 mV
(1.4 /ms) and −50 mV (3.9 /ms). Stable rests lead with a slow mode at −0.0028 to
−0.0033 /ms, and the least unstable rest found, node 32 at −65 mV, at +0.0088 /ms.
A scipy run starts exactly on that fixed
point and can hold it, and Rust's integrator falls off it, sometimes before any input
arrives: with no input at node 13 at −58 mV, scipy's stays at −58 mV, while
Rust's can fall off it: on Windows it is at −71.7 mV by 15 ms, on Linux it
stays, and a 100 nS EPSG at node 9 at −50 mV peaks at 45.1 mV in a scipy run
and never rises in Rust. Neither is a resting cell's response, so
`two_cpt` issues `UnstableRestWarning`, as `multi.membrane` does
for a rest it rebalances. A function that takes a `Two` warns for each of its
runs, and one that takes a `Multi` once a call, at the line that calls it. The
check is a Jacobian by central differences, cached by the parameters' values.
Searches that run in a worker pool warn in the
workers; `process_pool` hands them the filters for msoaxon's warnings that are
set when the pool is made, so `warnings.simplefilter("ignore",
msoaxon.UnstableRestWarning)` before it silences them too.

Speed of the 20 searches of `scripts/benchmark_search.py` (one pass at rel_tol
1e-4, the reference not recomputed; measured while the package held all
three; Apple M1 Max, Python 3.13, with other work
running at a load average of 20 to 46, so compare within the table):

| | 2-CPT runs (128) | 45-CPT runs (173) | all searches |
|---|---|---|---|
| the Rust equations under the Rust integrator | 0.09 s | 1.38 s | 1.47 s |
| the Rust equations under scipy's BDF | 3.57 s | 15.67 s | 19.24 s |
| the numpy equations under scipy's BDF | 5.80 s | 40.29 s | 46.09 s |

Rust's integrator took the two-compartment runs from 5.80 s to 0.09 s. `--check` finds no
search decision that the settled stop changes.

## Port contract

[Issue #28](https://github.com/JJBalisan/msoaxon/issues/28) ports msoaxon to
a Rust crate (plan: [`docs/design/rust-port.md`](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/design/rust-port.md); decisions:
[`docs/design/rust-port-decisions.md`](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/design/rust-port-decisions.md)). The crate is the primary interface
and Python is a front end over it (A2); the numpy and scipy code was the
port's reference until the crate replaced it (A3, D3a, N1a, #321).

**Layout.** `rust/msoaxon-engine` holds the models and everything that runs
them, with no pyo3 (`cargo tree -p msoaxon-engine` shows none): both
right-hand sides and their analytic Jacobians (`core.rs`, `two.rs`), the
BDF integrator and the whole-run driver (`integrate.rs`), the segment rules
(`segments.rs`: breakpoints, input end, the quiet-prefix test), the
quiet-prefix cache (`quiet.rs`), the searches (`searches.rs`: the
predictive and halving searches behind `coincident_threshold`,
`rheobase_current`, `halving_threshold` and the resonance thresholds), the
not-a-knot spline of `ap_amplitude` (`spline.rs`), `find_spikes`
(`initiation.rs`), `half_width` (`half_width.rs`) and the constants Python
and Rust share (`consts.rs`). `rust/src/lib.rs` is the PyO3 binding,
`msoaxon_core`, built by maturin as the package `msoaxon-core`, which msoaxon
needs at its own version ("The Rust right-hand sides" above says how to
install it). What stays in Python
by decision: plotting, the builders (`multi.membrane`, `two.get_params`,
`synaptic`), the scripts (A7, D5); the Synaptic tables and every seed,
drawn in Python and passed to the crate as inputs (A6); `measure`, which
only reads finished runs (row 13, dropped); and the event-source searches
`lowest_threshold` and `coincidence_window_edges`, whose probes call a
Python callable (row 10b, skipped).

**Parity.** The crate is held to the reference by the checks
P1-P9 ([`docs/design/rust-port.md`](https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/design/rust-port.md), section 3), with the tolerances JJ
approved (D8). `scripts/parity.py` writes the reference fixtures with their
provenance; only the `parity fixtures` workflow on `ubuntu-24.04` generates
the committed `tests/parity_fixtures.json` (Q4). P1 comes from the model in
`tests/reference`, which gives the golden traces (`tests/test_golden.py`); P2 to
P4 were made by the numpy and scipy code that the package held during the
port, and stay as they are (the fixtures' `provenance` names the commits).
`tests/test_parity.py` checks the crate against them (`uv run pytest
tests/test_parity.py -n 0 -rxXs`). Two checks tighten
the solver to rtol = atol 1e-11, where the crate and that code agree (JJ,
7 Dec 2026): P2
for the two-compartment model only (the 45-compartment one stays at 1e-8),
and P3f for the 45-compartment passive step (`Multi(tol=1e-11)`). P3g's
reference is `scripts/publish_tables.py`'s own run.

**Survive any integrator**: the step-time prefix checks in
`tests/test_analysis.py` and `tests/test_coverage.py` (events must never
alter the steps), the default-membrane check in `tests/test_somatic.py`,
and `tests/test_solve.py`.

**Can flip with another step sequence** (JJ decides, nobody loosens; A9):
the 28 jpg-grid halvings in `tests/test_coverage.py`, the sine search's
one-flip budget in `tests/test_analysis.py` (rel 2e-4) and
`tests/test_scripts.py` (rel 1e-3, one step of its rounding to 10), and
the somatic table in `tests/test_somatic.py`. The
`passive_response` pins in `tests/test_measure.py` and `tests/test_analysis.py`
run at `tol=1e-12`, with looser ones at the default: the response is a microvolt
difference of two runs, and at 1e-8 the solver's error in `rin_peak` is up to
2e-4 (#570).

**Moved** when the numpy and scipy code left the package (D3a): the bitwise
tests in
`tests/test_fast.py` compare the Rust right-hand sides with the reference's;
`tests/test_golden.py`'s exact `t_last ==` holds because the integrator lands on
`t_end`.

**The small reference** (`tests/reference/`, JJ, 17 Dec 2026) stays now that
the package has no numpy and scipy solver: both models' equations in numpy
and a short scipy loop, for the
tests alone. `tests/test_reference.py` compares the crate with it: rates,
rests, leaks and eigenvalues to the last bit, runs and thresholds within the
tolerances above. A new model setting is written in both; a test names any
setting that the reference lacks. On Linux x86_64 the bitwise tests need
numpy's AVX-512 functions off (the test file says how).

**Reproduced from Python, to the bit where it is tested:** the not-a-knot
`CubicSpline` of `ap_amplitude` (scipy's `dgtsv` slopes and libm `pow`
copied; bit-equal on linux x86_64 from four points up); `breakpoints()`,
`input_end()` and `pre_stimulus_is_quiet()` per stimulus
(`tests/test_segments.py`, P5); `interp_g` as `np.interp` with left = right = 0
and `epsg_unitary`'s `-0.0` before onset; `matlab_round`; the probe sequences
of `_bisect`'s searches (P7). Events stop on a rising root inside the last
accepted step, as solve_ivp's do; `settled_event` jumps from -1 to +1, and the
spike decision tells the stops apart by the final state, at `0.75 * factor`.

**Scope:** the Synaptic tables come from numpy's PCG64 and `np.convolve`,
whose streams are not stable across releases, so the crate takes the table
as an input. `uv.lock` pins two dependency sets (numpy 2.4.6 / scipy 1.17.1
below Python 3.12, 2.5.3 / 1.18.1 above), so "the Python reference" is
itself two.
