# Contributing to msoaxon

Thank you for looking at msoaxon. JJ (@JJBalisan) maintains it and decides what
goes in.

- **Questions, and reports of errors in the model, the code or the text:** open
  an [issue](https://github.com/JJBalisan/msoaxon/issues).
- **Small fixes:** a pull request is welcome, without asking first.
- **Larger changes, and any change to the model:** open an issue first, and
  start once JJ has agreed to it there.

## Reporting a problem

Send the version (the "Version" lines of
`uv pip show msoaxon msoaxon-core`; the other lines show your folders), your
system, the shortest code that shows the problem, its full output, and what
you expected.

## Setting up

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[Rust](https://rustup.rs), then:

```bash
git clone https://github.com/JJBalisan/msoaxon
cd msoaxon
uv sync                  # Python, all packages and the Rust part, in .venv
uvx pre-commit install   # checks the files of each commit
```

`uv sync` compiles the Rust part, a few minutes the first time. msoaxon cannot
be imported without it.

## Running the tests

Start with one file:

```bash
uv run pytest -n 2 tests/test_api.py
```

Then the normal set, which is what a pull request runs too:

```bash
uv run pytest -n 2 -m "not slow"
```

`-n 2` means two worker processes; without it pytest starts one per CPU. To save
memory, set the environment variable `OPENBLAS_NUM_THREADS=1` first (in
PowerShell: `$env:OPENBLAS_NUM_THREADS = 1`). If you changed a script in
`scripts/`, also run `uv run pytest -n 2 -m slow`.

## Changing Python

"Code that isn't a port of a MATLAB file" in [docs/port.md](docs/port.md) lists the
modules and what each one holds; the table above it shows which module came from
which MATLAB file. The MATLAB files are a record from 2019, kept unchanged at
the tag [v1.14.0](https://github.com/JJBalisan/msoaxon/tree/v1.14.0).

Every public function has a docstring in
[Google style](https://google.github.io/styleguide/pyguide.html), with the unit
of each quantity in square brackets:

```python
def input_resistance(dv: float, amp: float) -> float:
    """Returns the input resistance for a small current step.

    Args:
        dv: Change of the soma voltage [mV].
        amp: Step amplitude [pA], nonzero.

    Returns:
        The resistance [MOhm].
    """
    return 1000 * dv / amp
```

Fix a bug together with a test that fails without the fix. Then:

```bash
uvx ruff@0.16.10 format .
uvx ruff@0.16.10 check .
```

## Changing a workflow

The lint job also runs `uvx zizmor@1.33.1 .github` and
[actionlint](https://github.com/rhysd/actionlint) 1.7.12 (with shellcheck,
which GitHub's Ubuntu runners have). Run them before you push; their
exceptions are in `.github/zizmor.yml`, `.github/actionlint.yaml` and in
comments next to the line they excuse. An outside action is pinned by its full
commit, with its version in a comment after it
(`uses: owner/name@<40 hex> # v1.2.3`); `tests/test_checkout_pins.py` checks
that. Dependabot (`.github/dependabot.yml`) proposes new versions once a week.
`dependencies.yml` runs the suite every Monday with the newest and with the
oldest numpy, scipy and matplotlib that `pyproject.toml` allows, and with
their newest pre-releases, and on Windows a part of it with the newest
(the tests of NumPy's threads, worker processes, the import and the
golden traces); a red run opens an issue. If you raise a lowest
version, a run of the `oldest` job must have passed with it. `audit.yml`
checks both locks every Monday for security advisories, and the Rust crates
also for versions that their authors withdrew (`uv audit` does not report a
withdrawn Python package); a red scheduled run opens an issue too.

## Changing Rust

[Rust](https://rustup.rs) fetches the compiler version that
`rust/rust-toolchain.toml` names. `uv sync` builds the extension; run it again
after every change in `rust/`. The normal
tests then also compare Rust with Python. In the folder `rust/`, run:

```bash
cargo fmt --check
cargo clippy -- -D warnings
cargo test
cargo clippy -p msoaxon-engine --all-targets -- -D warnings
cargo test -p msoaxon-engine
```

The models are in `rust/msoaxon-engine`, which must not depend on Python: code
that talks to Python belongs in `rust/src`.

## Adding a setting of the model

Agree on it in an issue first. Its default must leave every result as it is.
These places need it:

1. Python: `msoaxon/multi.py` and `msoaxon/two.py`, and `msoaxon/constants.py`
   if both models share it.
2. Rust: `rust/msoaxon-engine/src/core.rs` and `two.rs`, and `msoaxon/_fast.py`,
   which hands the value over.
3. The NeuroML exporter, `scripts/export_neuroml.py`: either write the setting
   or refuse it. `tests/test_export_neuroml.py` fails until you choose.
4. Tests: the default changes nothing, the setting does what it says, and Rust
   and Python agree.
5. docs/models.md: what it does, its unit, and the paper its value comes from.

## Numbers

A published number never changes silently. If your change moves a number in
the pages of docs/, a golden trace or the expected value of a test, do not just update
it: give the old and the new value in the pull request, say why it moved, and
wait for JJ's answer. Don't widen a tolerance to make a test pass.

## The pull request

- One subject, and as small as it can be.
- A line for [CHANGELOG.md](CHANGELOG.md), if a user could notice the change.
  Between releases it goes under "Unreleased". A release has no such heading
  (`main` then has a version without `.dev0`): write the line in the pull
  request instead.
- What you ran to check it, and "Fixes #123" if it closes an issue.
- All checks green.

## Licence

msoaxon is under the [GNU General Public License, version 3 only](LICENSE)
(`GPL-3.0-only`), and so is what you contribute.

## Wheel build runners

The five native builds use their own hosted images by default. A maintainer
can route selected trusted builds by setting the repository variable
`CI_RUNNER_WHEELS` to a JSON object. For example,

```json
{"linux":{"linux-x86_64":"wheel-pc"}}
```

requires a runner labelled `self-hosted`, `Linux`, `X64` and `wheel-pc` for
that target alone. Ensure the runner is available and has the required
toolchain before enabling it. The other four builds stay on their native
hosted images. Delete the variable to restore all hosted defaults.

| OS group | Wheel keys |
| --- | --- |
| linux | linux-x86_64, linux-aarch64 |
| macos | macos-arm64, macos-x86_64 |
| windows | windows-x86_64 |

Each value is a custom label of 1 to 63 ASCII letters, digits, dots,
underscores or hyphens, starting with a letter or digit. Built-in OS,
architecture and self-hosted labels are reserved. The entire map must fit
in 2,048 UTF-8 bytes. A hosted Ubuntu job validates the whole map before
scheduling any native builds. Duplicate keys, unknown groups and mismatched
targets fail planning. Keep the caller matrices and the platform table in
`.github/wheel_runners.py` in sync when changing an image or target.

Only pushes, scheduled runs and manual runs on main or a v-prefixed tag
use the map. Pull requests and other branches ignore it. This setting
does not change repository runner access policies or other workflows.

## Hosted Ubuntu jobs

The following jobs default to GitHub's Ubuntu 24.04 image. To test a new
hosted image, set only the relevant repository variable to `ubuntu-latest`.
Any other value uses Ubuntu 24.04. Delete the variable to roll back.

| Variable | Job |
| --- | --- |
| `CI_RUNNER_CHANGES` | Main wheel change detection |
| `CI_RUNNER_NEUROML` | Nightly NeuroML inside pinned AlmaLinux 8 |
| `CI_RUNNER_NATIVE` | Nightly native Python 3.11 through 3.13, and random searches |
| `CI_RUNNER_PUBLISHED` | Nightly check of the published numbers in docs/ |

These settings cannot select a self-hosted runner. Check the runner image
in the job log and the results before keeping an override. The latest label
can move between Ubuntu releases.

### Parity fixtures

Keep `CI_RUNNER_PARITY` unset for the Ubuntu 24.04 reference. Pull requests
touching parity generation also run the other hosted label and compare all
four result groups exactly on the same commit and run. The separate
`parity-review-only` artifact retains the candidate and its provenance,
including on comparison failure. Never promote that artifact.

Before selecting `ubuntu-latest`, verify P1 through P4 and compare ImageOS
and ImageVersion in both job summaries. Matching images do not demonstrate
cross-image parity. An alternate reference must match fresh Ubuntu 24.04
results before upload. Clear the variable to restore the original reference job.
