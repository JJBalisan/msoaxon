# Design: make msoaxon's CI faster

Status: plan, for review. No CI or code changes in this PR. Written against
`main` at aef3837 (after #224), 10 Dec 2026. Refs #28, #222.

## Summary

A PR's `tests` run takes a median of 17.3 minutes from push to the last job
finishing (116 successful PR runs, 6 Nov to 10 Dec 2026). Almost none of
that time is setup or build. The caches hit on every runner, and the Rust
build plus `uv sync` take under a minute on Linux. **The test step is
85-95% of every job's wall time.** Four causes account for most of it. All
four were measured locally on 4 cores, the size of a public-repo Linux
runner:

1. **pytest-xdist's default scheduler leaves workers idle.** The suite's
   time sits in about 120 long tests. `-n 4` with the default `--dist load`
   took 6:26 and 6:23 (two runs) for the native suite. With
   `--dist worksteal` it took 2:29 and 2:46. The pure-Python suite went from
   6:42 to 4:01. This is a one-line change to `pyproject.toml`.
2. **The 15b equivalence tests run every model twice in pure Python, in
   all 11 test jobs.** In the native job, the `exact` half of
   `tests/test_api*.py` and `tests/test_batch.py` is 398 of 563
   test-seconds (71%). Without it, the native suite finishes in 48 s.
3. **Branch coverage on Python 3.12 nearly doubles test time.**
   coverage.py's `ctrace` core makes the pure suite take 7:55 instead of
   4:01. On Python 3.14, where coverage.py uses `sys.monitoring`, it takes
   4:13 with coverage and 4:26 without. Both coverage jobs run on 3.12
   today.
4. **The slow script tests (6:04 on their own) run after the main suite**,
   in the same step of `pytest (3.12)`. That makes it a 12-19 minute job,
   which the `coverage` job waits for.

The plan has three phases:

- **Phase 1** is CI configuration only. Its PRs are about 2-120 lines each:
  - `worksteal` scheduling;
  - a concurrency group that cancels superseded PR runs;
  - coverage collected on Python 3.14;
  - the slow script tests moved to their own parallel job;
  - Rust cache hygiene;
  - the non-gating macOS x86_64 row taken off the per-PR path.
- **Phase 2** restructures the tests. The exact-mode equivalence tests are
  replaced per PR by forwarding tests that run no model, and the full exact
  equivalence moves to a nightly job. The long-pole tests are split so they
  balance across workers. The slow tier is split into two shards.
- **Phase 3** is the larger refactor. It adds a declarative old-to-new name
  map, which 15c needs anyway, and removes the double diffsol build that
  costs time on a cache miss. It also lines CI up with the port's own
  retirement step (D3a). That step, not any CI change, is what eventually
  removes the pure-Python jobs' model runs.

Projected effect, which is my inference from the local measurements and not
yet measured in CI:

- After phase 1, the critical path should fall from about 12-19 minutes to
  about 6.5-8, set by the slow tier.
- After phase 2, it should be about 4-5 minutes. Most jobs would then
  finish in 2-4 minutes.

## 1. Measured baseline

### 1.1 How it was measured

- **CI timings.** I used GitHub's REST API (`actions/runs`,
  `actions/runs/{id}/jobs`, `actions/jobs/{id}/logs`) on 11 `tests` runs
  from 9-10 Dec 2026. They are listed in References, R1-R11. Of these, 10
  runs had usable timings. I excluded run 48509483712, a re-run whose job
  `created_at` predates the re-run, and I excluded cancelled jobs.
  - Queue is job `started_at - created_at`.
  - Wall is `completed_at - started_at`.
  - Step times come from the `steps` array.
  - Run-level statistics (median 17.3 min, overlaps) come from the last 300
    workflow runs (6 Nov to 10 Dec 2026).
- **Local timings.**
  - Machine: a 4-core Linux container, Python 3.12, `uv.lock` set, Rust
    1.99.1 (from `rust/rust-toolchain.toml`).
  - Two virtualenvs: `.venv-pure` (`uv sync --locked`, no extension) and
    `.venv` (`uv sync --locked --extra fast`).
  - Per-test times come from `--junitxml` with `--durations=0`.
  - Clean Rust builds were run after `cargo clean`.
- **What I could not measure.**
  - The proxy in this environment refuses the Actions cache endpoints
    (`actions/cache/usage`, `actions/caches`, HTTP 403), so cache sizes on
    GitHub are not measured. Cache *hits* are measured from the job logs.
  - macOS and Windows were not timed locally.

### 1.2 Per-job wall time and queueing (CI, 10 runs, successful jobs)

| Job | Wall median (min-max) | Queue median (max) | Test step median | Share of wall in tests |
|---|---|---|---|---|
| `lint` | 9 s (5-17 s) | 2 s (298 s) | — | — |
| `pytest (3.11)` | 7:30 (5:05-12:23) | 2 s (21 s) | 6:54-7:44 | ~95% |
| `pytest (3.12)` (+ slow tests, coverage) | **11:56 (9:14-19:48)** | 2 s (234 s) | 11:08 / 19:08 (two step variants) | ~97% |
| `pytest (3.13)` | 6:25 (4:23-12:00) | 2 s (3 s) | 5:49-6:30 | ~93% |
| `pytest (3.14)` | 4:54 (3:29-7:37) | 2 s (164 s) | 4:38 | ~94% |
| `pytest-macos` (pure, arm64) | 5:45 (3:57-6:51) | 9 s (303 s) | 5:29 | ~95% |
| `pytest-windows` (pure) | 6:36 (5:31-9:36) | 2 s (21 s) | 6:16 | ~95% |
| `pytest-fast (ubuntu-24.04)` | 6:09 (4:02-11:09) | 2 s (270 s) | 7:36 with coverage / 4:22 without | ~85% |
| `pytest-fast (ubuntu-24.04-arm)` | 3:54 (3:22-5:46) | 4 s (302 s) | 2:58-4:35 | ~80% |
| `pytest-fast (macos-26)` | 7:31 (5:53-8:16) | **3:43 (13:43)** | 5:25-5:53 | ~75% |
| `pytest-fast (windows)` | 7:12 (6:10-10:16) | 2 s (268 s) | 5:04 | ~70% |
| `pytest-fast (macos-15-intel)` | **15:20 (8:19-20:26)** | 3 s (5:53) | 12:01-13:12 | ~85% |
| `coverage` | 14 s | 2 s | — | — |

Notes:

- Two step variants appear because #223 changed the pytest command midway
  through the sample.
- `pytest (3.12)` grew after the 15b PRs landed. Run 48514584146 logged
  `1421 passed, 813 skipped in 672.46s` [R1].
- On the critical path, the longest job is `pytest-fast (macos-15-intel)`
  or `pytest (3.12)`. `coverage` waits for `pytest (3.12)`.

### 1.3 Setup, build and test steps per job (CI medians, seconds)

| Step | ubuntu `pytest-fast` | arm `pytest-fast` | macos-26 `pytest-fast` | Windows `pytest-fast` | macos-15-intel `pytest-fast` | ubuntu `pytest (3.x)` |
|---|---|---|---|---|---|---|
| checkout + setup job | 3 | 3 | 5 | 8 | 5 | 3-6 |
| Rust toolchain | 9 | 6 | 10 | 13 | 19 | — |
| `Swatinem/rust-cache` restore | 13 | 6 | 14 | 14 | 33 | — |
| setup-uv (cache restore) | 4 | 2 | 5 | 6 | 8 | 2-3 |
| `cargo fmt` + `clippy` (both crates) | ~5 | — | ~8 | — | — | — |
| `cargo test` + `cargo test -p msoaxon-core` | 10 | 14 | 20 | 30 | 54 | — |
| prototype fmt/clippy/test (release) | ~8 | — | — | — | — | — |
| `uv sync --extra fast` (maturin build) | 12 | 12 | 18 | 27 | 45 | 1-2 (`uv sync`) |
| self-check | 5 | 6 | 8 | 11 | 17 | — |
| **pytest** | **262-456** | **178-275** | **325-353** | **304** | **721-792** | **273-1148** |
| parity harness | 5 | 6 | 10 | 10 | 19 | — |
| **everything except pytest** | **~75** | **~55** | **~100** | **~120** | **~200** | **~10** |

Cache behaviour, from the job logs of run 48514584146 [R1]:

- `Swatinem/rust-cache`: `Restored from cache key "v0-rust-...-pytest-fast-Linux-x64-..." full match: true`.
  The same full match appears on Darwin-x64 and Darwin-arm64.
- setup-uv: `Cache hit for: setup-uv-2-...` on every OS.
- With the Rust cache hit, `cargo test` builds in 1.4-3.1 s on ubuntu and
  in 11-21 s on macos-15-intel.

**Cold** (no cache) Rust builds, measured locally (4 cores):

| Build | Wall |
|---|---|
| `uv sync --extra fast` (maturin, `release`, from `cargo clean`) | 2:02 |
| `cargo test --no-run` in `rust/` (`dev`; rebuilds diffsol/faer at opt-level 0) | 1:03 |
| `cargo test -p msoaxon-core --no-run` | 0:47 |
| `prototype/diffsol-real` `cargo test --release --no-run` (own target dir; third diffsol build) | 1:40 |
| `rust/target` size after the above | 1.9 GB |

A cache miss happens on every `Cargo.lock` or toolchain change. When it
does, Rust building costs about 5.5 minutes of serial work per platform
before any test runs. On a hit it is about 30-60 s. So the Rust build is
*not* why CI is slow today. It matters only on a miss.

### 1.4 Local test timings (4 cores, `-m "not slow"`)

| Suite | `--dist load` (default) | `--dist worksteal` | CPU time (user) | Sum of test times |
|---|---|---|---|---|
| native (extension built) | 6:26, 6:23 | **2:29, 2:46** | 9:47 / 8:59 | 563 s |
| native, `-k "not exact"` (measurement only) | — | **0:48** | 2:45 | — |
| pure Python (no extension) | 6:42 (1401 passed, 825 skipped) | **4:01** | 15:08 / 14:12 | 925 s |
| pure Python, `--cov`, 3.12 / 3.14 | — | 7:55 / 4:13 | | |
| slow script tests only (`-m slow`, pure, 3.12) | — | 6:04 | | |

Where the test time goes:

| | pure Python | native |
|---|---|---|
| tests run | 1401 | 2208 |
| tests >= 1 s | 119, 836 s (90%) | 84, 458 s (81%) |
| tests < 0.1 s | 1081 | 1876 |
| `exact`-parametrized tests | 396 s (43%) | 398 s (71%) |
| `test_api*.py` + `test_batch.py` | 379 s (41%) | 390 s (69%) |
| not parametrized by mode | 529 s | 143 s |

Slowest single tests:

- Pure:
  - `test_resonance::test_spike_and_epsg_resonance_find_an_interior_minimum`: 43.7 s
  - `test_api_coincidence::test_thresholds_and_window[exact-multi]`: 30.9 s
  - `test_api_coincidence::test_event_source_windows[exact-two-gC]`: 25.0 s
  - `test_inhibition::test_the_window_centre_moves_with_the_ipsg_timing`: 24.8 s
  - `test_api_coincidence::test_spike_probability[exact-multi]`: 24.4 s
- Native: the 18 slowest tests are all `exact`-parametrized equivalence
  tests (28.1 s down to 10.1 s). The one exception is
  `test_coupling_plane_ref::test_one_point_for_real_reaches_the_reference`
  (13.4 s).

The `-k "not exact"` line is a measurement, not a proposal. It also drops
`test_golden`'s exact cases and `test_fast`'s exact comparisons, so the real
saving from phase 2 is somewhat smaller than 2:29 → 0:48.

### 1.5 Slow tests and coverage

Measured locally, 4 cores, `--dist worksteal`:

| Run | Wall |
|---|---|
| pure, Python 3.12, `-m "not slow"` | 4:01 |
| pure, Python 3.12, `-m "not slow" --cov` (CI's `pytest (3.12)` settings) | **7:55** |
| pure, Python 3.14, `-m "not slow"` | 4:26 |
| pure, Python 3.14, `-m "not slow" --cov` | **4:13** |
| pure, Python 3.12, `-m slow` (20 passed, 4 skipped) | **6:04** |

**Coverage nearly doubles the test time on 3.12 and costs nothing on 3.14.**

- coverage.py 7.16.2 uses the `ctrace` core up to Python 3.13. From 3.14
  it uses `sys.monitoring` (`sysmon`), and branch measurement with
  `sysmon` is only supported on 3.14 [T6][T7].
- `pyproject.toml` sets `branch = true`, so both coverage jobs, which run
  on 3.12 today, pay the full `ctrace` cost:
  - `pytest (3.12)`;
  - the ubuntu `pytest-fast` entry. In CI its test step is 7:36 with
    coverage against 4:22 without (1.2).

**The slow tier is about 6 minutes on its own**, set by a few long script
runs:

| Test | Time |
|---|---|
| `test_kv7_deprivation_script` | 199 s |
| `test_phase0_harness_script` | 169 s |
| `test_resonance_script` | 104 s |
| `test_event_protocols_script` | 100 s |
| `test_coupling_plane_ref::test_a_tiny_grid_runs_end_to_end` | 94 s |

`pytest (3.12)` runs this tier after the not-slow suite, in the same step,
with coverage on. Together that explains its 11-19 minute wall time: about
8 min plus 6 min with `worksteal` locally, and more under CI's default
`--dist load`.

### 1.6 Duplicated work across the matrix

| Work | Runs per push | Needed per PR? |
|---|---|---|
| Whole pure-Python suite, exact mode | 6 (3.11, 3.12, 3.13, 3.14, macOS arm64, Windows) | Python-version and OS coverage of the fallback, yes. Running it six times, no. |
| Exact half of the equivalence tests (~380-400 test-s each) | **11** (6 pure + 5 `pytest-fast`) | The forwarding they check does not depend on OS or Python version (section 4.4). |
| Golden traces in exact mode | 11 | One per gating platform (A5, D7). |
| Slow script tests | 4 (3.12 exact; ubuntu, arm and macos-26 native) | `tests/test_scripts.py:20` says the scripts do not depend on the Python version. |
| Rust lint (fmt, clippy) | 2 (ubuntu, macos-26) | Platform-independent, as `test.yml:96-97` says. |
| prototype/diffsol-real build + tests | 1 | Only when `core.rs` or the prototype changes. |

### 1.7 Queueing and superseded runs

- **Superseded runs keep running.** Of 241 `pull_request` runs (6 Nov to
  10 Dec 2026), 67 were still running when a newer run on the same branch
  and workflow started. `test.yml`, `wheels.yml` and `parity-fixtures.yml`
  have no `concurrency:` block.
- **macOS queueing is the plan's concurrency cap, not runner supply.**
  GitHub Free allows 20 concurrent jobs, at most 5 of them on macOS [G2].
  - One push runs 3 macOS jobs in `tests` (`pytest-macos`,
    `pytest-fast (macos-26)`, `pytest-fast (macos-15-intel)`).
  - A push that touches `rust/**` also runs 2 macOS wheel builds.
  - So two such pushes in flight already exceed the cap.
  - This matches the data: macOS-26 `pytest-fast` has a median queue of
    3:43 while the Linux jobs have 2 s.
  - It is my inference that the cap is the main cause. Lost runners and DNS
    failures (#222) are a separate problem that this plan does not fix,
    though fewer macOS jobs make them rarer.
- **Billing.** The repo is public (`gh api repos/JJBalisan/msoaxon` →
  `"visibility":"public"`). Standard runners are free for public repos
  [G3], so the 10x macOS billing rate does not apply today. macOS cost here
  is wall-clock time and queueing, not money. If the repo ever goes
  private, the plan below also cuts macOS minutes by about two thirds.
- I did not see the "30+ minute" queues from #222 in this 10-run sample of
  `tests`. The longest was 13:43. #222 reports them on the wheel jobs.

## 2. Root causes, ranked by minutes saved

The savings are for the critical path of one PR run (wall clock), plus the
total runner time. They are projections from the local measurements on the
same core count, not CI measurements.

| # | Cause | Evidence | Critical path saved | Runner time saved per push |
|---|---|---|---|---|
| 1 | xdist `--dist load` leaves workers idle behind long tests | local 6:23-6:26 → 2:29-2:46 native, 6:42 → 4:01 pure (1.4) | ~3-6 min on every pytest job | ~35-45 min |
| 2 | Exact-mode equivalence tests re-run every model in pure Python, in 11 jobs | 379-398 test-s per job (1.4) | ~1.5-2 min | ~15-20 min |
| 3 | Branch coverage on Python 3.12 uses coverage.py's `ctrace` core, which nearly doubles test time; both coverage jobs run on 3.12 | 4:01 → 7:55 on 3.12; 4:26 → 4:13 on 3.14 (1.5) | ~3-4 min on `pytest (3.12)` and on ubuntu `pytest-fast` | ~7 min |
| 3b | Slow script tests (6 min alone) run serially after the main suite in `pytest (3.12)`, the job `coverage` waits for | 3.12 step 11-19 min vs 3.11's 7 min (1.2); 6:04 locally (1.5) | ~5-6 min (it stops being the longest job) | 0 (the same work moves) |
| 4 | `macos-15-intel` is 2-3x slower than the other runners and is the longest job | 15:20 median wall (1.2) | ~3-7 min if it leaves the per-PR path | ~15 min |
| 5 | No concurrency group: superseded runs compete for the 5 macOS slots | 67/241 overlapping runs (1.7) | queue on macOS: up to ~14 min | all of a superseded run |
| 6 | Long single tests (44, 31, 25 s) set a floor under any scheduler | 1.4 | ~0.5 min after #1 | small |
| 7 | Rust: diffsol built three times (dev, release, prototype); 1.9 GB target to cache | 1.3 | 0 on a hit; ~2-3 min on a miss | 0 / ~10 min on a miss |
| 8 | The pure suite on four Python versions per PR | 1.2 | 0 (they run in parallel) | ~10-15 min; less contention for the 20-job cap |

Things that are **not** causes:

- Setup, `uv sync` and the uv cache: 1-4 s, hits everywhere.
- Rust compile on a cache hit.
- The parity harness: 5-19 s.
- Lint: 9 s.

## 3. What comparable projects do

This section reports what each project's workflow files or docs say. I read
the files from each project's default branch on 10 Dec 2026. Where I
generalise, I say so.

### 3.1 Cancelling superseded runs

Most projects cancel superseded runs with a `concurrency:` group:

- ruff uses
  `group: ${{ github.workflow }}-${{ github.ref_name }}-${{ github.event.pull_request.number || github.sha }}`
  with `cancel-in-progress: true` [P1].
- uv, polars, cryptography, numpy, scipy and Brian2 do the same with
  variants of the key [P2][P3][P5][P6][P7][B1].
- NEURON keys the group on `github.run_id` on master, so that master runs
  are never cancelled [B2].
- GitHub's docs describe the syntax, and `cancel-in-progress` can be an
  expression [G1].
- pydantic-core and NEST have no group [P4][B4].

### 3.2 Smaller matrix per PR, full matrix later

- **polars** runs ubuntu × 3.11-3.14 plus Windows on 3.14 only for PRs. It
  deselects `slow` tests on PRs except on 3.14. A separate
  `test-python-release` job ("Not on PRs, to spare Windows runners") runs
  for other events [P3].
- **numpy** gates every job behind a cheap `smoke_test` job. Many jobs are
  `if: github.event_name != 'push'`, and a `full` job runs on main after
  merge [P6].
- **scipy's** Windows workflow runs on PRs and maintenance branches but not
  on pushes to main. It has a "fast" and a "full" job [P7].
- **uv** opts extended suites in by PR label (`test:extended`,
  `test:macos`, ...) from a `plan.yml` job [P2].
- **Brian2** excludes `long` tests by default (`long_tests=False` adds
  `and not long`). It runs a weekly cron for dependency changes [B1].
- **Arbor** runs its sanitizer builds on a weekly cron [B3].
- **NEURON** uses `merge_group`, so the full matrix runs in the merge queue
  [B2]. A merge queue needs `merge_group` in the workflow's triggers [G4].

### 3.3 Running only what changed

- polars and Brian2 use workflow-level `paths:` [P3][B1]. numpy uses
  `paths-ignore` for docs and stubs [P6].
- ruff and uv compute changed areas in a first job (`git diff` against the
  merge base) and gate later jobs on its outputs [P1][P2].
- `dorny/paths-filter` does the same per job or step. It needs
  `pull-requests: read` on PRs [G6].

### 3.4 Build once, test many

- uv uploads its dev binaries once and downloads them in the test jobs
  [P2].
- pydantic-core uploads its wheels and tests the downloaded ones on other
  architectures [P4].
- polars has a push-only job that "only builds Polars, once per OS, to save
  the Rust cache that the jobs above restore" [P3].

### 3.5 Rust caching and compile settings

- **rust-cache everywhere.** Every Rust project above uses
  `Swatinem/rust-cache`. None of them uses sccache. ruff saves the cache
  only from main (`save-if: ${{ github.ref == 'refs/heads/main' }}`), and
  polars only on push [P1][P3]. The rust-cache README:
  - suggests saving only from the default branch;
  - notes the 10 GB per-repo cache limit;
  - says PRs can read base-branch caches;
  - says it already sets `CARGO_INCREMENTAL=0` and removes workspace-crate
    artifacts before saving [G5].
- **Debug info off.** ruff sets `CARGO_PROFILE_DEV_DEBUG: line-tables-only`
  in its test jobs [P1]. polars sets `RUSTFLAGS: -C debuginfo=0` ("keep
  memory usage down") [P3]. The Cargo book's build-performance guide
  recommends `debug = "line-tables-only"` for the dev profile and
  `debug = false` for dependencies, and says to measure [R-C2]. matklad's
  "Fast Rust Builds" recommends no incremental and no debuginfo in CI, and
  caching only dependencies [R-C3].
- **cargo-nextest.** ruff and uv use it [P1][P2]. Its benchmarks show
  1.37x-3.38x faster test execution, excluding build time [R-N1]. uv shards
  Windows tests three ways with `--partition hash:m/3` [P2][R-N2].

### 3.6 Test-level tools

- **Hypothesis profiles.** pydantic-core registers a `fast` profile
  (`max_examples=2`) for normal runs and a `slow` profile (`1_000`) for its
  coverage job [P4]. Hypothesis's built-in `ci` profile is derandomized
  with no deadline [T4].
- **pytest-split** stores `.test_durations` in the repo and shards with
  `--splits N --group i`. Its `least_duration` algorithm is described as
  "generally ... more balanced" [T2].
- **pytest-xdist.** `--dist worksteal` lets idle workers take tests from
  busy ones. The docs say it "should handle tests with significantly
  differing duration better". `--dist loadgroup` pins marked tests to one
  worker [T1].
- **pytest-testmon** selects tests from coverage.py data. Its limits are
  "pretty much the same as limits of coverage.py". It does not track static
  files. In CI it needs `.testmondata` cached per branch, and parallel jobs
  "can't merge their results" [T3].
- **Golden values with tolerances.** pytest-regressions' `num_regression` /
  `ndarrays_regression` store golden values as files and compare them with
  per-column `atol`/`rtol` [T5]. NEURON keeps model-output comparison in a
  separate repo (nrn-modeldb-ci), which diffs ModelDB model output between
  versions [B2].
- I did not find a documented "coarse tolerance in CI" mode in Brian2,
  NEURON, Arbor or NEST. Brian2 has a float32 axis, but I did not check
  whether it loosens tolerances.

### 3.7 What this means for msoaxon (my reading)

The common pattern is:

- cancel superseded runs;
- run a reduced matrix on PRs and the full one after merge or nightly;
- save caches only from main;
- keep long tests out of the default PR tier.

msoaxon's specific problem, one long-tailed suite run many times, is
addressed first by the scheduler (`worksteal`) and by not running
mode-independent checks in every mode. The projects above do not show that
directly; it follows from section 1.

## 4. Options

Saving is per PR run unless stated. Risk refers to the bit-identity and
parity guarantees (A4, A5, P1-P9) and the 95% combined coverage gate.

### 4.1 CI configuration (phase 1)

| ID | Option | Saving | Work | Risk | Rec. |
|---|---|---|---|---|---|
| C1 | `--dist worksteal` in `addopts` | ~3-6 min on every pytest job (measured locally, 1.4) | 1 line | None to results: tests are independent and both full suites passed under it. Test order per worker changes, so a hidden order dependency could surface, which is a bug worth finding. | **Yes, first** |
| C2 | `concurrency:` group, `cancel-in-progress` on PRs only, in all three workflows | a superseded run's jobs, and the macOS queue they cause | ~10 lines | None. Pushes to main are never cancelled (key on `github.sha` for push). | **Yes** |
| C3 | Collect coverage on Python 3.14, not 3.12: the `coverage-pure` artifact from `pytest (3.14)`; the ubuntu `pytest-fast` entry on 3.14 (the wheel is abi3, so the extension is the same); `coverage` set up on 3.14 | ~3-4 min on two jobs (measured: 7:55 → 4:13 locally) | ~10 lines | Coverage numbers could differ slightly between versions. `msoaxon/` has no `sys.version_info` branches (grep), so I expect no change. The 3.12 job still runs every test, just without coverage. | **Yes** |
| C3b | Move the slow script tests to their own job `pytest-slow` (3.14, pure, with coverage). `coverage` combines three files. | ~5-6 min of critical path | ~30 lines | None. The same tests run per PR, in parallel instead of serially. Coverage still combines all data. The scripts do not depend on the Python version (`tests/test_scripts.py:20`). | **Yes** |
| C4 | `macos-15-intel` `pytest-fast` off the per-PR path: run it on push to main, nightly, and on PRs that touch `rust/**` (where `wheels.yml` already builds and smoke-tests it) | ~3-7 min critical path; 1 of 5 macOS slots | ~15 lines | D7 makes macOS x86_64 non-gating; it must pass `-m "not slow"`, which main and nightly still check. Per PR, ubuntu x86_64 (same arch) and macos-26 (same OS) guard the code. A break specific to macOS x86_64 would show after merge, not before. | **Yes (JJ decides, D-1)** |
| C5 | Rust cache hygiene: `save-if` main only, `CARGO_PROFILE_DEV_DEBUG=line-tables-only` in `pytest-fast` | smaller caches, fewer evictions (10 GB limit); saves ~0 on a hit | ~6 lines | None. Debug info does not change codegen. The self-check runs the release build anyway. | **Yes** |
| C6 | The prototype steps only when `rust/msoaxon-core/src/core.rs` or `prototype/**` changed (a `git diff` step or `dorny/paths-filter`) | ~8 s on a hit; ~1:40 on a miss | ~20 lines | The prototype includes `core.rs` by `#[path]` (#113). The filter must list that file or the guard is lost. | Yes, low priority |
| C7 | PRs run 3.11, 3.12 and 3.14 (coverage, after C3); 3.13 runs on main and nightly | 0 wall; ~6 min runner time; less job-cap contention | ~10 lines | 3.13 is between two tested versions. A 3.13-only regression would show after merge. `parity-fixtures` uses 3.13, so its job still exercises 3.13 when the parity script changes. | JJ decides (D-2); I lean no until after phase 2 |
| C8 | `pytest-macos` and `pytest-windows` (pure) to nightly | ~0 wall; 1 macOS slot | ~10 lines | They are the only jobs that run the *pure fallback* as the default on macOS and Windows (spawned pool workers without the extension). Per PR, the ubuntu pure jobs and the native macOS/Windows jobs guard most of it. | JJ decides (D-3); I recommend keeping them per PR after C1, since C1 brings them to ~3-4 min |
| C9 | Merge queue with the full matrix in `merge_group` | moves C4/C7/C8 checks before merge instead of after | ~10 lines + a branch rule | Needs branch protection on `main`. `main` is unprotected today (`gh api .../branches/main` → `"protected": false`). | Not now (D-4) |
| C10 | cargo-nextest | ~0-5 s: Rust tests take 2-6 s in total (81 + 24 tests) | ~10 lines | none | **No**: nothing to gain |
| C11 | sccache | ~0 on a hit; the hit rate is already full | ~10 lines | none | **No** |
| C12 | Shard `pytest-slow` into 2 jobs with `pytest-split` (`--splits 2 --group i`, `least_duration`, committed `.test_durations` for the slow tier only) | ~2.5 min of critical path once the slow tier is the longest job; floor is the 199 s `test_kv7_deprivation_script` | ~30 lines + a durations file to refresh when slow tests change | Coverage must combine both shards (two artifacts). A test missing from the durations file still runs: pytest-split gives it the average [T2]. | **Yes, after C3b** |
| C12b | Shard the pure not-slow suite the same way | ~1-2 min after C1 and phase 2 | as C12 | as C12 | Not now; revisit if it becomes the longest job |
| C13 | pytest-testmon | variable | ~40 lines + cache plumbing | Cannot see changes in the Rust `.so` or in data files (`tests/golden_traces.json`, `msoaxon/data`). A wrong selection hides a regression. | **No** |

### 4.2 Test restructuring (phase 2)

| ID | Option | Saving | Work | Risk | Rec. |
|---|---|---|---|---|---|
| T1 | **Exact-mode equivalence tests → forwarding tests per PR; the full exact equivalence moves to nightly.** See 4.4. | ~1.5-2 min per job, 11 jobs; ~380 test-s each | 3 PRs, ~150-300 lines each | Per PR, the forwarding is still checked in both modes. Results equality is still checked in native mode. The exact old functions keep their own tests. The full exact check runs nightly, and a failure there blocks the next release (D-5). | **Yes** |
| T2 | Split the long-pole tests (`test_spike_and_epsg_resonance_find_an_interior_minimum` into sine and EPSG; the `test_inhibition` window tests by case) | ~0.5 min after C1 | ~40 lines | None: the same assertions, as separate test functions. No tolerance changes. | Yes |
| T3 | A nightly workflow (`nightly.yml`, `schedule` + `workflow_dispatch`): the full `test.yml` matrix plus the moved tests, and an issue opened on failure | enables T1, C4, C7, C8 | ~80 lines | Without a nightly job, "moved" would mean "dropped". This must land before anything moves. | **Yes, before T1** |
| T4 | Coarser solver tolerance (`tol` on the cell) in the equivalence tests only | perhaps 2-3x on what remains (not measured) | ~20 lines | The equivalence tests compare two paths at identical settings, so the tolerance does not affect what they assert. Coarser steps can change which branches run (e.g. near-threshold) and so change coverage. Elsewhere, coarser tolerances would move published numbers and decisions (A9), so no. | Only if T1 is rejected |
| T5 | Hypothesis property tests in place of parametrized grids | none measured: the grids are not the cost (1081 tests < 0.1 s) | — | — | **No** for speed. It may suit P5/P7 rule tests later. |
| T6 | Golden fixtures in place of live exact runs for the *exact* tests themselves (not the equivalence) | ~529 test-s of pure-mode tests could become fixture comparisons | large | Before retirement (D3a), `mode="exact"` is shipped, public code and the reference (A3). Not running it per PR when its code changes would leave the reference untested. | **No before the exit rule.** After it, this is what D3a already does. |

### 4.3 Code restructuring (phase 3)

| ID | Option | Saving | Work | Risk | Rec. |
|---|---|---|---|---|---|
| R1 | **Declarative name map.** One table in `msoaxon/` of (new name, old name, how the cell becomes arguments). The new names are built from it, and one generic test checks every row by spying on the old function. In 15c the table also drives the `DeprecationWarning`s. | makes T1 one test instead of five files; no further CI time | 2 PRs, ~300 lines each | Low. The public signatures stay the same. A test asserts that `inspect.signature` of each new name is unchanged. | **Yes**, folded into 15c |
| R2 | Make exact mode a recorded reference now, with fixtures from a scheduled job and no exact runs per PR | ~4 min runner time per pure job | large | Conflicts with A3 until the exit rule holds. The parity fixtures (Q4) already record exact output for P1-P4. | **No**: use the exit rule (R3) |
| R3 | Retire exact mode per section 6 of `rust-port.md` (PRs 17+) | Removes most of the pure jobs' model runs. The 6 pure jobs become import/fallback checks of under a minute, or merge into `pytest-fast`. | already planned | Already governed by the exit rule and JJ's sign-off. CI must not drive its timing. | Plan CI for it (P3-4), but do not bring it forward |
| R4 | Consolidate the 21 modules | none measured: import is not a cost (`test_script_imports` is 9.7 s and imports scripts, not modules) | large | churn during 15c | **No** |
| R5 | **Rust: build diffsol once per platform.** `cargo test` in the release profile, or `[profile.dev.package."*"] opt-level = 3` with debug off, so tests and maturin share dependency artifacts; one `CARGO_TARGET_DIR` for the prototype | ~2-3 min per platform on a cache miss; smaller cache | ~20 lines | `cargo test --release` changes the profile the crate's unit tests run in. Tests that compare floats bit for bit between Rust and numpy (self-check) already run release. The Rust unit tests would now also run optimised, which is closer to what ships. Debug assertions would be off unless `debug-assertions = true` is set. | **Yes**, measured first |
| R6 | Split `msoaxon-core` further, or feature-gate faer's rayon | not measured; faer is the longest single crate | medium | `diffsol` stays `=0.18.0`. Feature changes to it are not allowed. faer features come through diffsol. | No |
| R7 | Prebuilt-wheel reuse: build the extension once per OS in a job, upload it, and have the test jobs install it ("build once, test many") | ~10-45 s per test job; more if test jobs are sharded later | ~60 lines | The wheel built is the release wheel, the same build the self-check checks. | Not now: build time on a hit is small. Revisit with C12. |

### 4.4 T1 in detail: what each per-PR check guards

A new name today is two steps:

1. `models._args(cell)` turns the cell into the old function's arguments.
2. The old function is called with them (`msoaxon/coincidence.py:1836`).

The equivalence tests check `new(cell) == old(model, ...)` by running both.
In exact mode that is two full pure-Python searches for one equality that
does not depend on the mode.

| Property | Per PR after T1 | Nightly |
|---|---|---|
| Each new name passes the right arguments, `MSOAXON_MODE` included, to its old function | **Forwarding test** in both modes: monkeypatch the old function with a recorder that returns a sentinel; assert the call's arguments and that the sentinel comes back. No model runs, so it takes milliseconds. | same |
| `new(cell) == old(...)` on real runs | native mode, as today (~22 s of the current tests) | native and exact, as today |
| Exact-mode old functions are right | their own exact tests in the 6 pure jobs, unchanged | same |
| Batch rows equal direct calls | `test_batch` in native mode plus a forwarding test of `batch`'s per-row call | both modes |
| Coverage of the new-API lines in pure mode | the forwarding tests execute them | — |

**Done-when check for T1:**

- the forwarding test fails if one argument of one new name is changed (a
  deliberate mutation, as the parity harness's perturbation test does);
- combined coverage stays at 95% or more;
- `nightly.yml` runs the moved tests and is green.

### 4.5 The coverage gate

C3b adds a third coverage file, and C12 a fourth. T1 removes exact-mode runs of new-API lines,
but the forwarding tests execute those same lines. Projection, not
measured: combined coverage stays near the 98.8% that #223 reports.

Each phase-1 and phase-2 PR has "combined coverage >= 95%" in its done-when
check, and the `coverage` job enforces it.

## 5. Phased plan

Line counts are added + removed lines, excluding generated files, as in
`rust-port.md` section 4. Every PR keeps all checks green and states its
done-when check in its body.

### Phase 1: CI configuration

| PR | Content | Lines | Done when |
|---|---|---|---|
| 1.1 | `--dist worksteal` in `pyproject.toml` `addopts` | ~2 | Every pytest job's test step median over 5 runs falls at least 30% against section 1.2; test counts unchanged |
| 1.2 | `concurrency:` in `test.yml`, `wheels.yml`, `parity-fixtures.yml`: `group: ${{ github.workflow }}-${{ github.event.pull_request.number \|\| github.sha }}`, `cancel-in-progress: ${{ github.event_name == 'pull_request' }}` | ~15 | A second push to a PR cancels the first run; a push to main is never cancelled |
| 1.3 | Coverage on 3.14 (C3): `coverage-pure` from `pytest (3.14)`; ubuntu `pytest-fast` on Python 3.14 with `coverage-fast`; `coverage` job on 3.14; `pytest (3.12)` runs without `--cov` | ~15 | `coverage` passes at >= 95% and the combined percentage moves by at most 0.2 points; the ubuntu `pytest-fast` test step falls by at least 2 min |
| 1.4 | `pytest-slow` job (3.14, pure, `-m slow`, coverage file `coverage-slow`); every `pytest (3.x)` runs `-m "not slow"`; `coverage` needs it and combines three files | ~40 | The same test IDs run per push as before (compare `--collect-only` lists); `coverage` passes at >= 95%; no pure job runs over 8 min |
| 1.5 | Rust cache: `save-if: ${{ github.ref == 'refs/heads/main' }}` in both workflows; `CARGO_PROFILE_DEV_DEBUG: line-tables-only` in `pytest-fast` | ~8 | PR runs show `full match: true` restores from main's cache; no cache saved from PR branches |
| 1.6 | `nightly.yml`: `schedule` (daily) + `workflow_dispatch`, calling the `test.yml` jobs through `workflow_call` with a "full" input; opens or updates an issue on failure | ~120 | A dispatch run is green; a deliberately failing dispatch opens an issue |
| 1.7 | `macos-15-intel` `pytest-fast` gated to push on main, nightly, and PRs with `rust/**` changes (D-1) | ~25 | A docs-only PR runs no macos-15-intel job; a `rust/**` PR does; nightly runs it |
| 1.8 | Prototype steps behind a changed-files check on `rust/msoaxon-core/src/core.rs` and `prototype/**` | ~25 | A PR touching only `msoaxon/` skips them; a PR touching `core.rs` runs them |

Expected after phase 1 (projection from section 1.4-1.5):

- The pure jobs take ~4-5 min each.
- `pytest-slow` takes ~6.5 min. That is the longest Linux job, set by one
  199 s script test. T2 does not apply to it: splitting a script run would
  change the script.
- `pytest-fast` on ubuntu takes ~3.5 min.
- The critical path is ~6.5-8 min, set by `pytest-slow` or by the macOS
  queue. Today it is 12-19 min.

### Phase 2: test restructuring

| PR | Content | Lines | Done when |
|---|---|---|---|
| 2.1 | Marker `exact_equivalence`, registered in `pyproject.toml`; forwarding tests for `test_api.py` and `test_api_cell.py`; their exact-mode equivalence cases get the marker; `test.yml` deselects the marker, `nightly.yml` runs it | ~250 | Mutation check from 4.4 fails as expected; nightly runs the marked tests green; coverage >= 95% |
| 2.2 | The same for `test_api_coincidence.py` and `test_api_resonance.py` | ~300 | as 2.1 |
| 2.3 | The same for `test_batch.py` (`batch`'s per-row call) | ~120 | as 2.1 |
| 2.4 | Split the long-pole tests (T2) | ~60 | No test over 20 s in the native or pure `--durations` output except the slow-marked ones; same assertions |
| 2.5 | A duration guard: CI prints `--durations=25`; a short script fails if a non-slow test exceeds 30 s pure | ~60 | It fails on a deliberately slow test |
| 2.6 | Shard `pytest-slow` into 2 jobs with `pytest-split` (C12); `coverage` combines both shards' files | ~40 + durations file | Both shards together run the same test IDs as one job did; the longer shard is under 4 min; coverage >= 95% |

Expected after phase 2 (projection):

- Native jobs ~1-1.5 min of tests.
- Pure jobs ~2.5-3 min.
- With 2.6 (slow-tier shards), the critical path is ~4-5 min, set by the
  slowest slow-tier shard (199 s floor plus setup) and by macOS queueing.

### Phase 3: code refactor

| PR | Content | Lines | Done when |
|---|---|---|---|
| 3.1 | Name map (R1): one table of new name → old name and argument mapping; the new names read it; one generic forwarding test replaces the per-file ones from phase 2 | ~350 | `inspect.signature` of every new name unchanged (test); the mutation check passes; P1-P9 pass |
| 3.2 | 15c's deprecations driven by the same table (the port plan's row 15c, not extra work) | per 15c | as 15c in `rust-port.md` |
| 3.3 | Rust build sharing (R5): measure dev vs release-profile `cargo test` and the shared target dir locally, then switch | ~30 | Cold build on 4 cores ≤ 3:30 (from ~5:30 serial, 1.3); self-check and P1 unchanged; `cargo test` passes in both crates |
| 3.4 | After the exit rule and JJ's sign-off (R3): the pure jobs become a no-extension import check per OS; `pytest-fast` becomes `pytest`; coverage from one job | part of PRs 17+ | Section 6 of `rust-port.md` holds; committed fixtures gate; coverage >= 95% |

## 6. Decisions for JJ

- **D-1. `macos-15-intel` on the per-PR path (C4).**
  - (a) Run it on main, nightly and `rust/**` PRs only. *(Recommended)*
    D7 made it non-gating. It is the longest job (15:20 median) and takes
    one of the 5 macOS slots.
  - (b) Keep it on every PR.
  - (c) Nightly only.
- **D-2. Python versions per PR (C7).**
  - (a) Keep all four per PR. *(Recommended until phase 2 lands)* After C1
    they are cheap and run in parallel.
  - (b) 3.11, 3.12 and 3.14 per PR; 3.13 on main and nightly.
  - (c) Only 3.12 per PR.
- **D-3. Pure-Python macOS and Windows jobs (C8).**
  - (a) Keep per PR. *(Recommended)* They are the only check of the fallback
    as the default on those OSes, and C1 makes them ~3-4 min.
  - (b) Nightly.
- **D-4. Merge queue (C9).**
  - (a) Not now. *(Recommended)* `main` has no branch protection, and
    nightly covers the moved checks within a day.
  - (b) Protect `main`, enable the merge queue and run the full matrix in
    `merge_group`. This catches C4/C7 breaks before merge rather than the
    next morning.
- **D-5. What a red nightly blocks.**
  - (a) A red nightly blocks the next release tag, and the issue it opens
    must be closed first. *(Recommended)*
  - (b) Advisory only.
- **D-6. T1 itself (exact equivalence to nightly).**
  - (a) Forwarding tests per PR, full exact equivalence nightly.
    *(Recommended)*
  - (b) Keep exact equivalence per PR but at coarse solver tolerance (T4).
  - (c) Keep as is and accept ~1.5-2 min per job.
- **D-7. Rust tests in the release profile (R5).**
  - (a) Yes, with `debug-assertions = true` in the profile used for tests.
    *(Recommended after the 3.3 measurement)*
  - (b) Keep dev.

No option here changes a published number, the diffsol pin or any parity
tolerance.

## References

### This repository (GitHub REST API, 10 Dec 2026)

- R1 [run 48514584146](https://github.com/JJBalisan/msoaxon/actions/runs/48514584146) (`claude/ci-pure-timeouts`; job logs used for cache hits and test counts)
- R2 [run 48515895781](https://github.com/JJBalisan/msoaxon/actions/runs/48515895781)
- R3 [run 48509483712](https://github.com/JJBalisan/msoaxon/actions/runs/48509483712) (re-run; excluded from queue figures)
- R4 [run 48508224436](https://github.com/JJBalisan/msoaxon/actions/runs/48508224436)
- R5 [run 48504822444](https://github.com/JJBalisan/msoaxon/actions/runs/48504822444)
- R6 [run 48502201959](https://github.com/JJBalisan/msoaxon/actions/runs/48502201959)
- R7 [run 48499774824](https://github.com/JJBalisan/msoaxon/actions/runs/48499774824)
- R8 [run 48504716135](https://github.com/JJBalisan/msoaxon/actions/runs/48504716135) (push to main)
- R9 [run 48502061865](https://github.com/JJBalisan/msoaxon/actions/runs/48502061865) (push to main)
- R10 [run 48515830413](https://github.com/JJBalisan/msoaxon/actions/runs/48515830413) (push to main)
- R11 [run 48508219337](https://github.com/JJBalisan/msoaxon/actions/runs/48508219337) (push to main)
- [#222 macOS CI jobs: lost runners, DNS failures and long queues](https://github.com/JJBalisan/msoaxon/issues/222); [#223](https://github.com/JJBalisan/msoaxon/pull/223); [#224](https://github.com/JJBalisan/msoaxon/pull/224); [#28](https://github.com/JJBalisan/msoaxon/issues/28)
- `docs/design/rust-port.md` (A3-A5, D7, P1-P9, section 6); `docs/design/rust-port-decisions.md`

### GitHub documentation

- G1 [Control the concurrency of workflows and jobs](https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/control-workflow-concurrency)
- G2 [Actions limits (concurrent jobs per plan)](https://docs.github.com/en/actions/reference/limits)
- G3 [GitHub Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions); [GitHub-hosted runners (sizes)](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)
- G4 [Managing a merge queue](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/configuring-pull-request-merges/managing-a-merge-queue)
- G5 [Swatinem/rust-cache README](https://github.com/Swatinem/rust-cache/blob/HEAD/README.md); [mozilla-actions/sccache-action README](https://github.com/Mozilla-Actions/sccache-action/blob/HEAD/README.md)
- G6 [dorny/paths-filter README](https://github.com/dorny/paths-filter/blob/HEAD/README.md); [setup-uv caching](https://github.com/astral-sh/setup-uv/blob/HEAD/docs/caching.md); [uv cache (`uv cache prune --ci`)](https://docs.astral.sh/uv/concepts/cache/)

### Projects' CI files

- P1 [ruff `.github/workflows/ci.yaml`](https://github.com/astral-sh/ruff/blob/HEAD/.github/workflows/ci.yaml)
- P2 [uv `.github/workflows/ci.yml`](https://github.com/astral-sh/uv/blob/HEAD/.github/workflows/ci.yml) and [`test.yml`](https://github.com/astral-sh/uv/blob/HEAD/.github/workflows/test.yml)
- P3 [polars `test-python.yml`](https://github.com/pola-rs/polars/blob/HEAD/.github/workflows/test-python.yml) and [`test-rust.yml`](https://github.com/pola-rs/polars/blob/HEAD/.github/workflows/test-rust.yml)
- P4 [pydantic-core `ci.yml`](https://github.com/pydantic/pydantic-core/blob/HEAD/.github/workflows/ci.yml) and [`tests/conftest.py`](https://github.com/pydantic/pydantic-core/blob/HEAD/tests/conftest.py)
- P5 [cryptography `ci.yml`](https://github.com/pyca/cryptography/blob/HEAD/.github/workflows/ci.yml)
- P6 [numpy `linux.yml`](https://github.com/numpy/numpy/blob/HEAD/.github/workflows/linux.yml)
- P7 [scipy `windows.yml`](https://github.com/scipy/scipy/blob/HEAD/.github/workflows/windows.yml) and [`linux.yml`](https://github.com/scipy/scipy/blob/HEAD/.github/workflows/linux.yml)
- B1 [Brian2 `testsuite.yml`](https://github.com/brian-team/brian2/blob/HEAD/.github/workflows/testsuite.yml) and [`brian2/tests/__init__.py`](https://github.com/brian-team/brian2/blob/HEAD/brian2/tests/__init__.py)
- B2 [NEURON `neuron-ci.yml`](https://github.com/neuronsimulator/nrn/blob/HEAD/.github/workflows/neuron-ci.yml); [nrn-modeldb-ci README](https://github.com/neuronsimulator/nrn-modeldb-ci/blob/HEAD/README.md)
- B3 [Arbor `test-matrix.yml`](https://github.com/arbor-sim/arbor/blob/HEAD/.github/workflows/test-matrix.yml)
- B4 [NEST `nestbuildmatrix.yml`](https://github.com/nest/nest-simulator/blob/HEAD/.github/workflows/nestbuildmatrix.yml)

### Tools

- T1 [pytest-xdist: distribution modes](https://github.com/pytest-dev/pytest-xdist/blob/HEAD/docs/distribution.rst)
- T2 [pytest-split README](https://github.com/jerry-git/pytest-split/blob/HEAD/README.md)
- T3 [testmon: local use](https://testmon.org/local/), [CI](https://testmon.org/ci/), [determining affected tests](https://testmon.org/blog/determining-affected-tests/)
- T4 [Hypothesis settings and profiles](https://hypothesis.readthedocs.io/en/latest/reference/api.html)
- T5 [pytest-regressions API](https://pytest-regressions.readthedocs.io/en/latest/api.html)
- T6 [coverage.py change history (sysmon default on 3.14; no sysmon branch measurement on 3.12/3.13)](https://coverage.readthedocs.io/en/7.14.2/changes.html)
- T7 [Ned Batchelder, "Faster branch coverage measurement"](https://nedbatchelder.com/blog/202503/faster_branch_coverage_measurement)
- R-C1 [Cargo profiles](https://doc.rust-lang.org/cargo/reference/profiles.html)
- R-C2 [Cargo book: build performance](https://doc.rust-lang.org/cargo/guide/build-performance.html)
- R-C3 [matklad, "Fast Rust Builds"](https://matklad.github.io/2021/09/04/fast-rust-builds.html)
- R-N1 [cargo-nextest benchmarks](https://nexte.st/docs/benchmarks/); R-N2 [nextest partitioning](https://nexte.st/docs/ci-features/partitioning/)

---

Created by Claude on 10 December 2026
