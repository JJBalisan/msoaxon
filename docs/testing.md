# Testing

This page is for developers. It says what each group of tests compares, so that
you know which one to run and what a failure means.
[Contributing](contributing.md#running-the-tests) has the commands for setting
up and for the normal set.

## Start small

Run one file while you work, in one process:

```bash
uv run pytest -q -n 0 tests/test_events.py
```

Without `-n`, pytest starts one worker for each CPU. After a change in `rust/`,
`uv run` builds the Rust part again by itself before the tests start.

| You changed | Run first |
|---|---|
| a channel, the leak or the rest | `test_reference.py`, `test_rest.py` |
| a synaptic event | `test_events.py`, `test_segments.py` |
| the solver, or how a run stops | `test_golden.py`, `test_solve.py`, `test_late_spike.py` |
| a search | `test_bisect.py`, `test_searches.py` |
| the check of an argument | `test_input_validation.py`, `test_messages.py` |
| a public name | `test_forwarding.py`, `test_docs.py` |
| a script | `test_scripts.py`, with the slow tests |
| a number on a page | `test_text_numbers.py`, `test_check_published.py` |

## What a result is compared with

**The small reference.** `tests/reference/` has the equations of both models a
second time, in numpy, with scipy's solver. `test_reference.py` compares it with
the Rust models. The rates of change, the resting state and the leak must be the
same to the last bit on systems where numpy and Rust round alike; traces and
thresholds have a tolerance. The reference uses
the same `multi.membrane` and `two.get_params` as the package, so it cannot find
a mistake in those. A new setting needs its term in the reference and a case in
`cases.py`.

**Golden traces.** `golden_traces.json` holds the soma and the axon voltage at
eight times for each model type and each stimulus but `"Events"`, which
`test_events.py` tests. Both the package and the reference must agree with it.

**Fixtures.** `parity_fixtures.json` holds the reference numbers of four checks.
P1, the golden cases, is made again from the model in `tests/reference/`. P2 to
P4, the searches and the published numbers, keep the results of msoaxon 1.x's
exact mode, which solved the equations with scipy. That mode is gone, so they
cannot be made again. The committed file comes from the workflow
`parity-fixtures.yml`, on one system, and never from your own computer: the last
digits depend on the system and on numpy.

**The rules twice.** Python and Rust both have the rules for the restart times
and most of the searches. Tests call both with the same input.
`test_segments.py` does it for the restart times. `test_searches.py` does it for
the searches, and compares each amplitude that they try.

**Whole runs.** `test_random_searches.py` draws cells and inputs. It checks the
thresholds with complete runs just below and just above them; the text at its
top names the few draws that it skips or counts apart. A failure prints its
seed; set `MSOAXON_RANDOM_SEED` to that number to repeat it.

**The pages.** `scripts/check_published.py` runs the scripts behind most tables
in the docs and compares the numbers. `scripts/text_numbers.py` does it for many
numbers in sentences. The top of `check_published.py` says what it leaves out.
Both read the pages that `scripts/manual.py` lists.

## Tolerances

| Quantity | Allowed difference |
|---|---|
| voltage of a golden trace | 1e-4 of the value, plus 0.005 mV |
| rheobase or threshold | 2e-4 of the value |
| width of a coincidence window (3%) | 0.5 µs |
| height of the somatic spike | 0.06 mV |
| input resistance and time constant | 1e-3 of the value |
| the halving search of the MATLAB code | none |

These are the values of `TOLERANCES` in `test_parity.py`. A number may move
within them. A yes or no may not: if a trial near the threshold changes its
answer, do not widen a tolerance. Report it, as
[Contributing](contributing.md#numbers) says.

A few comparisons run the solver at a tolerance of 1e-10 or 1e-11. Some look at
a small difference between two runs, or at a search that ends on a grid, where
the default of 1e-8 is too coarse. Others check that a result at the default
hardly changes at a finer tolerance (`test_finer_tolerance.py`).

## When a comparison fails

1. Compare the rates of change at one state first. If they differ, the equations
   or the settings do. A finer solver tolerance will not help.
2. Then compare the traces at the same times, with both at a finer `tol`. If the
   difference goes away, it came from the solver's steps.
3. Then look at the search: the amplitudes it tried, and the node minus the soma
   at the last one that fired and the last one that did not.

On Linux with an x86-64 processor that has AVX-512, the tests for identical bits
need numpy's functions for it switched off. The top of `test_reference.py` has
the command.

## Is the test itself any good?

A new test must fail without the change. `scripts/planted_faults.py` asks the
same of the suite: it puts one small fault at a time into a copy of the
code and runs the normal tests. It takes hours, so it is run by hand. If you
change a line that holds one of its faults, `test_planted_faults_script.py`
fails until you correct `planted_faults.toml`.

## What GitHub runs

- **Each pull request:** the workflow `test.yml`: the lint job, the suite on
  Linux (Python 3.11 to 3.14) and on Windows, and the slow tests on Linux. The
  Macs join in if the crate, the locked packages or a few other files change.
  The tests must reach 95% of the lines and branches together. A normal test
  that takes more than 30 seconds is run again alone, up to twice, and only its
  best time counts: if that is over 30 seconds too, the job fails
  (`tests/check_durations.py`). Some files start more: a change in `docs/` or
  `msoaxon/` builds the website, and one in `rust/` the wheels.
- **Each night:** all of `test.yml`, with the Macs, and among others the
  published tables, more random searches and the slowest numbers in the text. A
  red night opens an issue, or adds a comment to the one that is open.

Tests marked `slow` are the longer ones. Most run whole scripts or make
expensive comparisons, such as the fixtures in `test_parity.py`.

The mark `repository("docs/")` is for a test that cannot run from msoaxon's
source package, which has the tests but not the whole repository. Its text says
what the test needs, such as `docs/`, `.github`, `rust/` or the git history.
`conftest.py` skips these tests if it finds the file `PKG-INFO`, which only an
unpacked source package has. In a clone the mark skips nothing.
