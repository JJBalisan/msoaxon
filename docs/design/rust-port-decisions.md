# Rust port (#28): decisions, done checks, open questions

The review-loop decisions file for the port. The plan is
`docs/design/rust-port.md` (PR #178); this file does not repeat its tables,
it cites them by ID. Check IDs P1-P9 are the plan's parity checks; finding
severities are written "sev-1/2/3" to keep them apart.

## Decided

- A1-A9: the plan's section 1 (JJ on #28, 30 Nov 2026, and the 12 Oct
  constraints).
- D1-D9 and Q1-Q6: JJ on #179, 30 Nov 2026 ("Decision (JJ, 30 Nov 2026)",
  issuecomment-7285758311), tabled in the plan's section 2. In short: D1
  diffsol `=0.18.0` + TreeLu; **D2 a new, smaller Python API, old names
  deprecated over one minor**; **D3 delete the exact Python paths at the
  exit rule**; D4 workspace core + py; D5, D7, D8 approved as proposed;
  **D6 every analysis module**; D9 the Python breakpoint rule kept; Q1
  phase 1 = PRs 1-15 (now 1-15c); Q2 PR 2 grows `tests/test_parity.py`;
  Q3 the skeleton stands; **Q4 fixtures from ubuntu x86_64 CI**; Q5 each
  PR into `main`; Q6 `parity-port` goes in PR 1. Bold: against the plan's
  first recommendation.
- N1 (a) the old names and `mode="exact"` are removed together in
  2.0.0; N2 (a) the new API's shape is decided in PR 15a from written
  options with sample calls. JJ on #179, 30 Nov 2026
  (issuecomment-7286250487).
- N3 (a) P9 tolerances set from the measured native-vs-exact spread, in
  PR 2; N4 (b) the #88 batch entry point is part of PR 15b. JJ in the
  kickoff session, 30 Nov 2026: "Measure spread" and "Part of PR 15b".
- PR 1 layout: the binding keeps its name, Cargo package `msoaxon-fast` at
  `rust/` (the plan's "msoaxon-py" is its role); PR 1 stacks on #179 and
  retargets to `main` once #179 merges. JJ in the kickoff session, 30 Nov
  2026: "Keep msoaxon-fast" and "Stack on #179".

## Done checks

Each passes or fails on a named command. "Status" is today, on this branch.

| ID | Check (plan section 3) | Decided by | Status |
|---|---|---|---|
| P1 | golden traces, rtol 1e-4 / atol 5e-3 mV, `t_last == t_end` exactly (A4) | `tests/test_golden.py` per mode; `tests/test_parity.py` for the port | Python and native pass; port: strict xfail (stub) |
| P2 | `benchmark_search.py --check`: 0 flips, rel 2e-4 | `uv run python scripts/benchmark_search.py --check` | not wired to the port |
| P3a-g | published numbers, tolerances per plan row (D8, approved) | PR 2's `tests/test_parity.py` | not wired |
| P4 | 28 jpg-grid halving outputs equal | `tests/test_coverage.py` | Python passes; port: none |
| P5 | Python-only rules, exact equality | per-rule tests, PRs 4, 7, 14 | none |
| P6 | settled root sees the RHS's leading entries; events never alter steps; bit-equal on one platform | `tests/test_settled.py`, step-prefix tests | Python passes; port: none |
| P7 | searches probe the same x sequence | PR 8's test | none |
| P8 | `benchmark_search.py` total, port <= 1.0x native, median of 3, same machine | PR 15b's parity report | the only performance target |
| P9 | the D6b analysis modules: their tests unchanged, published numbers within tolerance | PRs 14a-14d | tolerances measured in PR 2 (N3a), then approved by JJ |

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

None open: D1-D9, Q1-Q6 and N1-N4 are answered (above). New ones go here
as they come up.

## Log

- 30 Nov 2026: project started (review-loop gate 1); skeleton, CI steps and
  harness in the first draft PR. No reviewers (JJ's say-so only).
- 30 Nov 2026: JJ answered D1-D9 and Q1-Q6 on #179; plan updated (PRs
  14a-14d for D6b, 15a-15c for D2b, CI fixtures for Q4, D3a retirement);
  N1-N4 open.
- 30 Nov 2026: JJ answered N1 (a, 2.0.0) and N2 (a, decided in 15a);
  N3 and N4 open.
- 30 Nov 2026: JJ answered N3 (a, measured spread) and N4 (b, batch
  entry point in 15b). No open questions.
- 30 Nov 2026: PR 1 (workspace split) opened, stacked on #179.
