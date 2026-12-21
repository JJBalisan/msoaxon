# Rust port (#28): decisions, done checks, open questions

Names (21 Dec 2026, #321): the package `msoaxon-fast` below is now
`msoaxon-core`, and the crate `msoaxon-core` below is now `msoaxon-engine`.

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
- P9's table (below): trial spike counts stay strictly equal; the
  EPSG-train minimum is gated at abs 6 Hz. JJ in the kickoff session,
  9 Dec 2026: "Approve, gate EPSG min".
- PR 1 layout: the binding keeps its name, Cargo package `msoaxon-fast` at
  `rust/` (the plan's "msoaxon-py" is its role); PR 1 stacks on #179 and
  retargets to `main` once #179 merges. JJ in the kickoff session, 30 Nov
  2026: "Keep msoaxon-fast" and "Stack on #179".

## Done checks

Each passes or fails on a named command. "Status" is today, on this branch.

| ID | Check (plan section 3) | Decided by | Status |
|---|---|---|---|
| P1 | golden traces, rtol 1e-4 / atol 5e-3 mV, `t_last == t_end` exactly (A4) | `tests/test_golden.py` per mode; `tests/test_parity.py` for the port | Python and native pass; port: strict xfail (stub) |
| P2 | `benchmark_search.py --check`: 0 flips, rel 2e-4 | flips: `uv run python scripts/benchmark_search.py --check`; values: `tests/test_parity.py` against `scripts/parity.py`'s fixtures | values wired, fixtures committed (run 48285296133, `main` 7827fef); native passes all 20, the two-compartment model at solver tolerance 1e-11 (JJ, 7 Dec); port: none |
| P3a-g | published numbers, tolerances per plan row (D8, approved) | PR 2's `tests/test_parity.py` (`TOLERANCES`; P3g stays with `publish_tables.py`) | P3a-f wired; fixtures committed (run 48285296133); native passes P3a-f, P3f at solver tolerance 1e-11 (JJ, 7 Dec); port: none |
| P4 | 28 jpg-grid halving outputs equal | `tests/test_coverage.py`; `tests/test_parity.py` against the fixtures | Python passes; native equals the fixtures (28 of 28); port: none |
| P5 | Python-only rules, exact equality | per-rule tests, PRs 4, 7, 14 | none |
| P6 | settled root sees the RHS's leading entries; events never alter steps; bit-equal on one platform | `tests/test_settled.py`, step-prefix tests | Python passes; port: none |
| P7 | searches probe the same x sequence | PR 8's test | none |
| P8 | `benchmark_search.py` total, port <= 1.0x native, median of 3, same machine | PR 15b's parity report | the only performance target |
| P9 | the D6b analysis modules: their tests unchanged, published numbers within tolerance | PRs 14a-14d | measured in PR 2 (N3a); tolerances below, approved by JJ 9 Dec |

Integrator acceptance (hold under any D1 answer): P1 including
`t_last == t_end`; P6; the random sweep (`scripts/random_sweep.py`) no worse
than native: at most 4 of 364 runs past the golden tolerance, none past 2.9x,
no failures (a different set of runs from the 12 of 392, 2.25x and 1 of 423
first written here, whose script was not kept);
`UnstableRestWarning` still raised in every mode.

Crate checks, on every PR from this one (CI `pytest-fast`, ubuntu and macOS
rows): `cargo fmt --check -p msoaxon-core`, `cargo clippy -p msoaxon-core
--all-targets -- -D warnings`, `cargo test -p msoaxon-core`, and the parity
harness reporting `XFAIL` until the port agrees, then `PASSED`.

## P9 tolerances (N3a): approved by JJ, 9 Dec

Measured native against exact, both modes from one commit on one linux
x86_64 container, each script at its defaults: the `coincidence` rows on
9 Dec (7827fef), the `initiation` and `resonance` rows on 6 Dec (#181).
Spreads are the largest over every value the script reports. "Equal" means
equal to the bit. Thresholds are in nS, times and windows in us. The
measurements were script outputs compared by hand; PRs 14a-14d re-measure
them with a checked-in comparison and hold the port to this table in
`tests/test_parity.py`'s `TOLERANCES`, so the numbers live in one place.

| Module, function | Measured by | Measured spread | Tolerance |
| --- | --- | --- | --- |
| `coincidence`: `fibre_window_trials`, `half_width`, `itd_sweep`, `trial_spikes` | `event_protocols.py` (fibres 8 repeats x 30 trials; ITD 30 trials) | equal: 566 probabilities, 32 half-widths, both models' ITD curves and summaries | equal spike counts at fixed seeds |
| `coincidence.probability_trials` | `coincidence_window.py` (200 trials), `inhibition_window.py` (30) | equal: every probability, peak, half-width and centre | equal spike counts at fixed seeds |
| `coincidence.bilateral_probability` | not measured: no script with a published number calls it | - | equal spike counts, as the other trials; measured in PR 14c |
| `coincidence.prepulse_thresholds` | `event_protocols.py` | thresholds rel 1.6e-6; rises abs 0.0015 nS at most; rel 7.3e-4 at most (0.0014 nS on a 1.95 nS rise) | thresholds rel 2e-4 (P3c's); rises abs 0.01 nS |
| `coincidence` thresholds over delay (`threshold_curve`, the windows' `th0`) | `coincidence_window.py`, `inhibition_window.py` | rel 4.7e-5 | rel 2e-4 (P3c's) |
| `coincidence` windows (`window`, `window_edges`) | `coincidence_window.py`, `inhibition_window.py` | half-widths abs 0.29 us (3%: 0.15); signed edges abs 0.68 us | abs 1 us (P3d's 0.5 us does not hold for the inhibition edges) |
| `coincidence.best_delay` | `inhibition_window.py` | abs 3.5 us (the optimum is flat) | abs 5 us |
| `measure.train_rin` (EPSC trains) | `event_protocols.py` | Rin rel 3.4e-5; change abs 3e-5; depolarisation abs 3.4e-5 mV | Rin rel 1e-3, mV abs 0.06 (P3g's) |
| `initiation` | `initiation_site.py`, 2 of 20 cells (#181, 6 Dec) | counts and site fractions equal; pair threshold rel 2.8e-7 | counts and fractions equal; thresholds rel 2e-4. Partial: the full grid is re-measured in PR 14a |
| `resonance` | `resonance.py`, all seven arms (#181, 6 Dec) | six arms equal; the rebalanced 45-compartment arm moves: Rin rel 1.1e-3, Q/dip rel 3.6e-3, resonance frequencies abs 1.2 Hz, EPSG-train minimum abs 5.1 Hz, phases rel 6e-3 | Rin and Q/dip rel 5e-3; frequencies abs 2 Hz; phases rel 1e-2; the EPSG-train minimum abs 6 Hz (flat: dip 1.16) |

JJ's rulings (9 Dec): (1) "equal spike counts" stays strict once the
port's own steps run the trials; a near-threshold trial that flips comes
to JJ under A9, and the rule is not loosened. (2) The EPSG-train minimum
is gated at abs 6 Hz, not only reported. The rebalanced arm's 5.1 Hz is
inside it, though 5 Hz is the size of a published difference (446 against
451 Hz).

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

D1-D9, Q1-Q6 and N1-N4 are answered (above). None pending.

## The new Python API (plan row 15a): answered by JJ, 9 Dec 2026

Options in `docs/design/api-options.md`. 15b and 15c follow these.

| # | Decision | JJ's answer |
|---|---|---|
| API1 | Scope | (c) a new name for every public function (about 40), not only a core |
| API2 | Where the names live | (c) inside today's topic modules (`coincidence`, `somatic`, ...) |
| API3 | Naming | (a) name the quantity (`rheobase`, `coincident_threshold`, `coincidence_window`, ...) |
| API4 | Model and options | (a) frozen model objects `Multi(...)`, `Two(...)` |
| API5 | Returns | (a) a float, or a NamedTuple when there are several numbers |
| API6 | Units in names | (a) bare names, units in docstrings |
| API7 | Mode | (a) no `mode` argument; `MSOAXON_MODE` selects exact until 2.0 |
| API8 | Batch (#88) | (a) `batch(quantity, cells, *, seed, workers, executor, **kw) -> list[dict]` |
| API9 | Batch seeds | (a) one base seed, `SeedSequence(seed).spawn(n)[i]` per row |

API1 (c) with API2 (c) puts old and new names in the same modules during the
deprecation release; where a quantity name equals an old name, 15b must pick
the new name so that the two never collide (for example `coincidence.threshold`
stays the old name and `coincidence.coincident_threshold` is new).

Follow-ups (JJ, 9 Dec 2026, on PR 15b-1):

- A quantity name that equals an old name takes a qualifier:
  `somatic.rheobase_current`, `somatic.ap_amplitude`, and the same pattern
  for later clashes (e.g. `resonance.sine_threshold_current`).
- API1 covers the pure helpers too (`soma_on_grid`, `curve_summary`,
  `find_spikes`, `group_fractions`, `sample_times`, `epsg_train`): each gets
  a new quantity-style name.
- `run` (one model run) is top level: `msoaxon.run`.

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
- 6 Dec 2026: PR 2 started: `scripts/parity.py`, P1-P4 in
  `tests/test_parity.py` (skipped until `tests/parity_fixtures.json` is
  committed from the `parity fixtures` workflow's artifact). Against that
  artifact (PR #183's run, not committed) and a local exact run alike,
  today's native fails two rows: P2 `BinarySearch.m sine` (one halving step, rel
  3.2e-4) and P3f `rin_peak` (rel 1.1e-3); P1, P3a-e, P3f `tau` and P4
  pass. Not loosened (A9): for JJ.
- 7 Dec 2026: JJ: P3f measures `passive_step` at solver rtol = atol 1e-11,
  where both modes give `rin_peak` 4.7633 MΩ (4.7621 exact, 4.7567 native at
  1e-8); D8's rel 1e-3 unchanged. P2's `BinarySearch.m sine` row stays open.
- 7 Dec 2026: JJ: P2 tightens its solver tolerance like P3f. With the
  two-compartment model at rtol = atol 1e-11, `BinarySearch.m sine` is
  11559.45 pA in both modes (native 11563.11 at 1e-8); D8's rel 2e-4
  unchanged. Exact itself flips at 1e-10 (11563.11; native 11559.45), and
  both modes give 11559.45 at every tolerance from 3e-11 down to 1e-12 (a
  reviewer's sweep, 7 Dec: 3e-11, 2e-11, 1.5e-11, 1e-11, 7e-12, 5e-12,
  3e-12, 2e-12, 1e-12), so 1e-11 is not a lone point of agreement.
- 9 Dec 2026: PR 15a: the new API's options written up
  (`docs/design/api-options.md`); API1-API9 answered by JJ the same day
  (all recommended options except API1 (c) and API2 (c)).
