# Design: port msoaxon to a Rust crate (#28)

Status: plan, for review. No code changes. Written against `main` at
d856981 (v1.12.1).

## 0. Where the port stands today

The issue body (12 Oct 2026) describes a Python package with only the
right-hand side in Rust. That is no longer the state of `main`:

- Both right-hand sides are in Rust, with no pyo3 in them:
  `MultiRhs` (`rust/src/core.rs:652`, `eval` at `:909`, analytic `jacobian`
  at `:1040`) and `TwoCptRhs` (`rust/src/two.rs:445`). The gating and
  reversal constants come from Python through `_fast._gating()`
  (`msoaxon/_fast.py:262`; `rust/src/core.rs:17-22`).
- A Rust BDF integrator exists and is the default mode (`"native"`) when the
  extension is installed: diffsol 0.18.0 pinned exactly
  (`rust/Cargo.toml:19`), a hand-written `OdeEquations` with the explicit
  tree pattern, an O(n) tree solver for the Newton matrix with faer sparse LU
  as fallback (`TreeLu`, `rust/src/integrate.rs:542`), emulated `max_step`,
  and the spike and settled events as root functions
  (`Integrator::run`, `rust/src/integrate.rs:688`).
- Python still drives every run. `_solve.integrate` (`msoaxon/_solve.py:264`)
  splits at breakpoints, owns the quiet-prefix cache
  (`msoaxon/_solve.py:233`), and hands each segment to
  `_fast.Native.segment` (`msoaxon/_fast.py:389`) one at a time. The
  searches (`msoaxon/_bisect.py`), `coincidence`, `somatic`, `measure`,
  `threshold`, the spike decision (`_dispatch.spikes`,
  `msoaxon/_dispatch.py:270`) and the spline in `spike_amplitude`
  (`msoaxon/somatic.py:363-365`) are Python only.
- Measured speed of the 20 benchmark searches: exact 46.09 s, fast 19.24 s,
  native 1.47 s (`PYTHON.md:492-496`). The 10-20x target in the issue is
  already met by native mode. What is left is mostly structure (the crate
  as the primary interface) rather than speed.

Two stale statements to fix in a separate PR, not here: `PYTHON.md:545`
still says "`two._rhs` has no Rust counterpart", which #108 made false;
the issue body's "Open questions" are partly answered by what landed.

## 1. Decisions already made

Recorded on #28 by JJ on 30 Nov 2026, with the 12 Oct constraints that
still stand:

| # | Decision | Source |
|---|---|---|
| A1 | The port is planned as its own project. | #28, 30 Nov 2026 |
| A2 | The Rust crate is the primary interface. Python is a front end over it, through PyO3. | #28, 30 Nov 2026 |
| A3 | The Python package stays the reference until the parity checks below pass. | #28, 30 Nov 2026 |
| A4 | Agreement is the golden-trace tolerance, rtol 1e-4 / atol 5e-3 mV, with `t_last == t_end` exactly, and `benchmark_search.py --check` flips no decision. | #28 body; `tests/test_golden.py:54,303` |
| A5 | Tolerances, not bits, across platforms. Bit-identity stays a single-platform test. | #28, 25 Oct; `PYTHON.md:63-82` |
| A6 | Synaptic / SynapticPair tables are inputs to the crate, never regenerated in Rust (numpy PCG64 streams are not stable). | #28, 23 Oct |
| A7 | Plotting stays in Python. | #28 body |
| A8 | rustfmt and `clippy -D warnings` in CI; toolchain pinned at 1.99.1, bumped in four places together. | #28 body; `rust/rust-toolchain.toml` |
| A9 | Pins that a new step sequence can flip (the 28 jpg-grid points, the one-flip budgets) are decided by JJ, not loosened. | #28, 23 Oct; `PYTHON.md:516-520` |

## 2. Open decisions for JJ

Each has a recommendation. Nothing in section 4 past PR 2 starts until D1-D4
are answered.

**D1. BDF integrator: keep diffsol, or write our own.**
- (a) Keep diffsol `=0.18.0` with the custom `TreeLu`, as now.
- (b) Hand-write a BDF (variable order 1-5, NDF or plain) shaped to the
  block structure.
- (c) Another crate (e.g. a SUNDIALS binding).

Recommendation: (a). It passes the golden traces and `--check`, costs about
22 µs per step on the real model with 15 µs of that solver overhead
(`prototype/diffsol-real/REPORT.md`, Q3), and already has the parts a
hand-written BDF would need (explicit pattern, structured linear solve,
events). (b) is weeks of work for a speed target that is already met, and
it would move every step again. (c) adds a C build to every wheel. Revisit
only if a trigger fires: diffsol's API makes a needed feature impossible
(dense output at user times, #80), or an upgrade past 0.18 is forced and
moves the golden traces past tolerance.

**D2. Python API stability promise during and after the port.**
- (a) Every public Python signature and return type stays as it is through
  1.x; the bodies call the crate. Changes wait for 2.0.
- (b) A new, smaller Python API generated from the crate, with the old
  names deprecated over one minor version.
- (c) No promise.

Recommendation: (a). The scripts, the tests and the published tables call
the current names (`coincidence.threshold`, `somatic.rheobase`,
`model_kw`, `mode=`). Keeping them lets the existing suite be the parity
harness with no rewrite. A 2.0 API can follow the exit rule.

**D3. When and how Python retires.**
- (a) Delete the numpy/scipy paths from `main` once the exit rule (section 6)
  holds.
- (b) Freeze them: the last release with the Python reference is tagged,
  its golden fixtures and published-number fixtures are kept in the repo,
  and `mode="exact"` is removed from `main` in a later PR.
- (c) Keep `mode="exact"` permanently as an oracle.

Recommendation: (b). The frozen tag keeps an executable reference without
asking every future change to update two implementations (the cost the
13 Oct comment names: the voltage block written twice, guarded by
`tests/test_settled.py`).

**D4. Crate layout.**
- (a) One Cargo workspace: `msoaxon-core` (no pyo3; the models, integrator,
  driver, searches) and `msoaxon-py` (the PyO3 binding, built by maturin).
- (b) One crate with a `python` feature.

Recommendation: (a). It makes "primary crate" testable
(`cargo tree -p msoaxon-core` shows no pyo3) and matches the existing split
in the sources (`rust/src/lib.rs:1-10`).

**D5. What stays in Python after retirement.** Recommendation: plotting
(A7), the morphology and membrane builders (`multi.membrane`,
`with_dendrites`), Synaptic table generation (A6), the scripts and
`publish_tables.py`. The crate takes arrays and tables and never recomputes
geometry (#28, 25 Oct).

**D6. Scope of the exit rule.** The issue scope lists the searches,
`coincidence`, `somatic`, `measure` and `threshold`. `initiation`,
`resonance`, `probability_trials`, `bilateral_probability` and the #88
batch entry point are also Python today.
- (a) Exit rule covers the five listed modules only; the rest stay Python
  over the crate's run API.
- (b) Exit rule covers every analysis module.

Recommendation: (a). The others call `run_model`/`spikes` and get the
speed from the crate already. Port them later if profiling says so.

**D7. Platforms that gate the exit rule.** Recommendation: Linux x86_64,
Linux aarch64 and macOS arm64 gate it; Windows x86_64 and macOS x86_64 must
build wheels and pass `-m "not slow"`. Today only Windows does that in
`test.yml` (`.github/workflows/test.yml:101-105`: ubuntu, macos-26,
windows, ubuntu-arm); macOS x86_64 is only built and smoke-tested in
`wheels.yml`, so PR 1 adds a macOS x86_64 row to `test.yml`. The macOS x86_64 runner
(`macos-15-intel`, `.github/workflows/wheels.yml:38`) is the one most likely
to disappear.

**D8. Tolerances for the published numbers (section 3, P3).** The values
proposed are derived from measured spreads. JJ approves or changes them
before PR 2 lands, since they become the definition of "done".

**D9. Breakpoint policy for dense event lists.** `_solve.breakpoints`
restarts the integrator at every onset (`msoaxon/_solve.py:35-63`); its
docstring says the policy for hundreds of events is open. Recommendation:
keep the Python rule exactly for parity; change it later, behind a parity
run, as its own PR.

## 3. Parity checks (pass/fail)

"Reference" means the Python package at the commit where PR 2 lands, in
`mode="exact"` unless a row says native, on one declared platform and
Python (recommend macOS arm64, Python 3.13, the `uv.lock` set for >= 3.12),
written to fixture files with provenance (commit, command, platform,
versions), the way `scripts/publish_tables.py` records its runs. "Port"
means the crate driving the whole run, called through the Python front end.

| ID | Check | Pass when |
|---|---|---|
| P1 | Golden traces, every case in `tests/golden_traces.json`, both models, dendrite trees included | `assert_allclose(rtol=1e-4, atol=5e-3)` at every sample and `t_last == t_end` exactly (`tests/test_golden.py:54,303`) on every gating platform (D7) |
| P2 | `scripts/benchmark_search.py --check`, all 20 searches | 0 flipped spike decisions; every search value within rel 2e-4 of the reference (the budget of `tests/test_analysis.py:122`) |
| P3a | Rheobase, 100 ms somatic step, node 3, v0 -68 mV: 2-CPT 3850.9 pA, 45-CPT 3784.1 pA (`tests/test_somatic.py:82`; `PYTHON.md:920`, `:1160`) | rel 2e-4 (±0.8 pA) |
| P3b | Rheobase at the 50% criterion: 3850, 3881, 2072 pA (`PYTHON.md:918-921`) | rel 2e-4 |
| P3c | Coincident thresholds: 48.01, 47.76, 26.35 nS at 10 mV; 48.81, 48.26, 26.39 nS at 50% (`PYTHON.md:918-921`) | rel 2e-4 |
| P3d | 3% coincidence windows: 201.2, 199.0, 167.4 µs (model EPSG); 219, 217, 182 µs (Myoga EPSG) (`PYTHON.md:806-810`, `:918-924`) | abs 0.5 µs. Native already moves windows by up to 0.3 µs (`PYTHON.md:449-454`) |
| P3e | Somatic spike amplitude at 1.5/2/3x rheobase: 45-CPT 7.4/13.3/18.2 mV, 2-CPT 6.3/12.9/17.4 mV | abs 0.06 mV per point (`tests/test_somatic.py:83-95`) |
| P3f | `passive_step` default: `rin_peak` 4.869 MΩ, `tau` 0.1187 ms | rel 1e-3 (only three digits are settled, `PYTHON.md:456-461`) |
| P3g | The Scott Na / rest tables (`PYTHON.md:1157-1166`) and the #77/#78 tables, published in native mode | per column: rheobase rel 2e-4, Rin rel 1e-3, half-width abs 1 µs, window abs 0.5 µs, spike abs 0.06 mV, "no inflection" unchanged. Reference is the `publish_tables.py` native run |
| P4 | The 28 jpg-grid halving outputs (`tests/test_coverage.py:166-201`) | equal, as exact multiples of 150/128, with 20 of 28 matching the jpgs. A flip is reported to JJ (A9) |
| P5 | Port of the Python-only rules, each against the Python function on a table of cases: `breakpoints`, `input_end`, `pre_stimulus_is_quiet` incl. the two-CPT exclusion (`tests/test_solve.py`), `np.interp` edge rules, `matlab_round`, `axon_column`, the 0.75 x factor stop test (`msoaxon/_solve.py:31-32`) | exact equality |
| P6 | Single source of the voltage block: the settled root sees exactly the RHS's leading entries; events never alter steps (step-time prefix tests, `tests/test_analysis.py:366`, `tests/test_coverage.py:439,450`) | bit-equal on one platform, as now |
| P7 | Searches: on a deterministic synthetic response, the Rust `smallest_firing`, `crossing`, `smallest_crossing` probe the same x sequence as `_bisect` | exact equality of the probe sequence and the result |
| P8 | Speed: `benchmark_search.py` total, port vs native today, same machine, median of 3 | port <= 1.0x native's time. Not a wall-clock bound |

The random sweep in `PYTHON.md:463-467` (12 of 392 runs past the golden
tolerance by at most 2.25x, 1 of 423 failing with "Step size is too small")
is a report, not a gate: native already behaves this way, so the port must
not make it worse (no more than 12 past, none past 2.25x, failures not
increased).

## 4. Milestones: PRs of 400 lines or fewer, in landing order

Line count is lines added plus removed, excluding pure renames, lockfiles
and generated fixtures. Each PR keeps the suite green on all CI rows, keeps
Python the default reference (A3), and lists its "done" check in the body.

| PR | Content | Done when |
|---|---|---|
| 1 | Workspace split (D4): move `core.rs`, `two.rs`, `integrate.rs` to `msoaxon-core`; `lib.rs` to `msoaxon-py`. CI and wheels follow; add a macOS x86_64 (`macos-15-intel`) row to `test.yml`'s `pytest-fast` matrix (D7). | `cargo test -p msoaxon-core` passes with no pyo3 in `cargo tree`; wheels build on all five rows; the new macOS x86_64 row passes `-m "not slow"`; P1 passes |
| 2 | Parity harness: `scripts/parity.py` writes the reference fixtures with provenance; `tests/test_parity.py` runs P1-P4 against them (slow-marked); D8 tolerances in one table. | fixtures committed; the harness passes against today's native; deliberately perturbing one tolerance makes it fail |
| 3 | Shared constants: `SETTLED_FRACTION`, `SPIKE_TEST_FRACTION`, `RAMP_RISE`, `EPSG_TAIL`, `_bisect`'s constants, `START/T_END/FACTOR` as a `consts` module, plus a test that Python and Rust values are equal. | the equality test passes; no literal of these values left in `rust/` outside `consts` (grep check) |
| 4 | Segment rules in Rust: `breakpoints`, `input_end`, `pre_stimulus_is_quiet`, per stimulus and for `Events`. | P5 for these three |
| 5 | Whole-run driver in Rust: segments, duplicate-start drop, event stop (today `_solve.integrate`'s loop, `msoaxon/_solve.py:310-335`). Native `integrate` calls it in one crossing of the binding. | P1, P6 |
| 6 | Quiet-prefix cache in Rust, keyed as `_quiet_prefix` (`msoaxon/_solve.py:233-261`), size 64, mode in the key. | P1; the cache-separation tests (`tests/test_somatic.py:57`) pass; hit count matches Python's on the benchmark |
| 7 | Spike decision in Rust: `_margin_run` / `spikes` / `response` return (fired, margin) from one call. | P2 with 0 flips; P5 for the stop test |
| 8 | Searches in Rust, generic over a response closure: `smallest_firing`, `crossing`, `_predict`, `smallest_crossing`, `FiresWithoutInputError` mapping. | P7; `tests/test_bisect.py` and `tests/test_search_args.py` pass unchanged |
| 9 | `coincidence.threshold` and `threshold_curve` over PRs 7-8. | P3c; P2 |
| 10 | `coincidence.window`, `best_delay`, `window_edges`, `spike_height` / `Relative`. | P3d; P3c at 50% |
| 11 | `somatic.fires`, `response`, `rheobase`. | P3a, P3b |
| 12 | Not-a-knot cubic spline in Rust, and `spike_amplitude`. | spline equals `scipy.interpolate.CubicSpline` to rel 1e-12 on random data and on the solver samples; P3e |
| 13 | `measure`: `soma_on_grid`, `passive_step`, `curve_summary`, `train_rin`, with `np.interp` edge rules. | P3f; `tests/test_measure.py` passes |
| 14 | `threshold.binary_search` (MATLAB halving) and `matlab_round`. | P4 |
| 15 | Front-end flip: the public Python functions call the crate in native mode; `mode="exact"` keeps the Python bodies (D2a). | full suite passes with no test edits other than marking; P1-P8 pass; one parity report attached to the PR |
| 16 | Docs: `PYTHON.md` "Port contract" and "Native mode" rewritten for the crate, CHANGELOG minor version. | doc review by JJ |
| 17+ | Retirement (D3), only after the exit rule holds: tag, then remove `mode="exact"` and the scipy driver in PRs of 400 lines or fewer. | section 6 |

PRs 4 and 8 do not depend on each other and can be reviewed in parallel;
PR 7's stop-test rule (the 0.75 x factor test, P5) can also be written on
its own then. PR 7 as a whole depends on PR 5: today's spike decision runs
the model before reading the result (`_margin_run` calls `run_model`,
`msoaxon/_dispatch.py:188-206`), so "(fired, margin) from one call" needs
the whole-run driver. PRs 5-6 depend on 4; 9-14 depend on 7-8. If a PR
would exceed 400 lines (likely candidates: 5, 10, 12, 15), split it before
review, not after.

## 5. Risks and mitigations

| Risk | What could happen | Mitigation |
|---|---|---|
| Numerical drift | Moving the loop into Rust changes nothing about steps if done right, but any reordering (segment start, cache reuse, event position) moves results within tolerance, and near threshold a decision can flip. | P1, P2 and P6 on every PR from 5 on; step-time prefix tests ported first; any published number moving past P3 is a minor version (`CHANGELOG.md:3-7`) and needs JJ |
| BDF step control | diffsol has no `max_step` (emulated, `PYTHON.md:416-422`); its initial step differs from scipy's; "Step size is too small" where exact finishes (1 of 423); unstable rests diverge (`PYTHON.md:469-486`). A diffsol upgrade changes all of these. | keep `diffsol = "=0.18.0"`; any upgrade is its own PR gated on P1-P2; keep the random sweep as a tracked report; keep `UnstableRestWarning` in every mode |
| Events and root finding | The settled event is a -1/+1 step function; a root solver can place it differently from scipy's brentq; the stop test at 0.75 x factor exists because 0.5 misread three ramp runs. | P5, P6; keep the stop test value in `consts` (PR 3); keep the spike/settled cases from `tests/test_events.py` |
| Build and CI on Linux and macOS | maturin/manylinux on Linux, two macOS archs, the intel runner aging out, a toolchain bump moving bits on darwin-arm64 (`rust/rust-toolchain.toml` comment). | pin the toolchain (A8); one parity job per gating platform; wheel smoke test per row (already in `wheels.yml`); macOS x86_64 non-gating (D7) |
| Two references | `uv.lock` resolves two numpy/scipy sets by Python version, so "the reference" is two. | fixtures generated once on a declared platform and set (section 3), with provenance |
| Work done twice | New features (#77-#88) land in Python during the port and each needs a Rust twin. | from PR 15 on, new model features land in the crate first; until then, a feature PR that touches the RHS must touch both (the self-check already fails otherwise) |
| Scope creep | The port drifts into redesign (new API, new breakpoint policy, fixed-step). | D2a, D9: parity first, changes after, each as its own PR |

## 6. Exit rule

The port is done, and Python can retire as the reference, when all of the
following hold on one commit of `main`:

1. PRs 1-16 are merged.
2. P1-P8 pass in CI on every gating platform (D7), with the crate driving
   every run, on that commit and on the release tag cut from it.
3. Every number published in `PYTHON.md` has been regenerated by the crate
   path with recorded provenance, and each is within its P3 tolerance, or
   its change is recorded in a CHANGELOG minor version that JJ approved.
4. No default code path imports `scipy.integrate` (a test asserts it).
5. JJ signs off in writing on the retirement PR.

Then (D3b): tag the last release with the Python reference, keep its golden
and published-number fixtures in the repo as the frozen oracle, and remove
`mode="exact"` and the scipy driver in follow-up PRs.

**Stop condition.** If PR 5 cannot pass P1 without changing the step
sequence native has today, or P8 shows the crate-driven run slower than
native, stop and bring it back to JJ before PR 6: the remaining value of
the port is structural, and it is not worth a regression.

---

Created by Claude on 30 November 2026
