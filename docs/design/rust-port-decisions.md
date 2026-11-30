# Rust port (#28): decisions, done checks, open questions

The review-loop decisions file for the port. The plan is
`docs/design/rust-port.md` (PR #178); this file does not repeat its tables,
it cites them by ID. Check IDs P1-P8 are the plan's parity checks; finding
severities are written "sev-1/2/3" to keep them apart.

## Decided

A1-A9 in the plan's section 1 (JJ on #28, 30 Nov 2026, and the 12 Oct
constraints). Nothing else is decided: D1-D9 below carry the plan's
recommendation, not an answer.

## Done checks

Each passes or fails on a named command. "Status" is today, on this branch.

| ID | Check (plan section 3) | Decided by | Status |
|---|---|---|---|
| P1 | golden traces, rtol 1e-4 / atol 5e-3 mV, `t_last == t_end` exactly (A4) | `tests/test_golden.py` per mode; `tests/test_parity.py` for the port | Python and native pass; port: strict xfail (stub) |
| P2 | `benchmark_search.py --check`: 0 flips, rel 2e-4 | `uv run python scripts/benchmark_search.py --check` | not wired to the port |
| P3a-g | published numbers, tolerances per plan row | PR 2's `tests/test_parity.py` | tolerances open (D8) |
| P4 | 28 jpg-grid halving outputs equal | `tests/test_coverage.py` | Python passes; port: none |
| P5 | Python-only rules, exact equality | per-rule tests, PRs 4, 7, 14 | none |
| P6 | settled root sees the RHS's leading entries; events never alter steps; bit-equal on one platform | `tests/test_settled.py`, step-prefix tests | Python passes; port: none |
| P7 | searches probe the same x sequence | PR 8's test | none |
| P8 | `benchmark_search.py` total, port <= 1.0x native, median of 3, same machine | PR 15's parity report | the only performance target |

Integrator acceptance (hold under any D1 answer): P1 including
`t_last == t_end`; P6; the random sweep (`PYTHON.md:463-467`) no worse than
native: at most 12 of 392 runs past the golden tolerance, none past 2.25x,
"Step size is too small" failures not more than 1 of 423;
`UnstableRestWarning` still raised in every mode.

Crate checks, on every PR from this one (CI `pytest-fast`, ubuntu and macOS
rows): `cargo fmt --check -p msoaxon-core`, `cargo clippy -p msoaxon-core
--all-targets -- -D warnings`, `cargo test -p msoaxon-core`, and the parity
harness reporting `XFAIL` until the port agrees, then `PASSED`.

## Exit rule

The plan's section 6, unchanged, including its stop condition (PR 5 cannot
pass P1 without changing native's step sequence, or P8 shows the crate
slower: stop and bring it to JJ before PR 6). Reviewer rounds, if JJ asks
for them: no open sev-1 or sev-2 in scope, every sev-3 has a disposition,
the checks above pass, at most 5 rounds, JJ signs off with time and commit.

## Pre-mortem: why the port could fail

1. A new step sequence flipped a near-threshold decision (P2, P4) and the
   pin got loosened instead of decided (A9). Check: P2/P4 on every PR from 5.
2. diffsol had to move past 0.18.0 and moved every trace. Check: the
   `=0.18.0` pin; an upgrade is its own PR gated on P1-P2.
3. The reference was two references (two numpy/scipy sets in `uv.lock`).
   Check: fixtures from one declared platform with provenance (Q4).
4. Work done twice: #77-#88-style features landed in Python mid-port.
   Check: plan risk table, "work done twice".
5. The macOS x86_64 runner disappeared and a gating platform went dark (D7).
6. The harness passed vacuously. Check: `test_compare_rejects_a_perturbed_trace`
   and the strict xfail (a broken harness cannot pass as the expected
   failure: it must raise `PortMismatchError`).

Assumptions the work rests on: voltages in mV, times in ms, conductances in
nS, currents in pA, as in the Python package; golden samples at
`test_golden.TIMES`; event times on BDF dense output; the Synaptic tables are
inputs (A6).

## Open questions for JJ

The plan's D1-D9 (section 2) with its recommendations, plus these raised by
starting the project:

- **Q1 Phase 1 scope.** The plan has PRs 1-17 and no phases. (a) Phase 1 =
  PRs 1-8: the crate drives whole runs for `multi` and `two`, every stimulus
  incl. `Events` (already in `rust/src/core.rs:284`), searches generic;
  analysis modules wait. (b) Phase 1 = PRs 1-15: everything to the
  front-end flip. (c) Phase 1 = `multi` only; `two` follows.
- **Q2 This PR is a "PR 0"** the plan does not list, and it creates
  `tests/test_parity.py`, PR 2's filename. (a) Keep both; PR 2 grows this
  file. (b) Rename this skeleton.
- **Q3 Skeleton placement presumes D4(a).** `rust/msoaxon-core` is a
  workspace member beside `msoaxon-fast`; no files moved. If D4 is (b), the
  member is deleted and the stub moves behind a feature.
- **Q4 Reference platform** for fixtures: (a) macOS arm64, Python 3.13 (plan's
  recommendation); (b) ubuntu x86_64 CI, so fixtures regenerate in CI.
- **Q5 Base branch.** (a) Each PR into `main`, Python stays default (plan);
  (b) an integration branch `port/rust`, merged to `main` at the exit rule.
- **Q6 The `parity-port` binary** stands in for the PyO3 front end the plan
  names. (a) Remove it in PR 1 once `msoaxon-py` exists; (b) keep it as a
  Python-free CLI for the crate.

## Log

- 30 Nov 2026: project started (review-loop gate 1); skeleton, CI steps and
  harness in the first draft PR. No reviewers (JJ's say-so only).
