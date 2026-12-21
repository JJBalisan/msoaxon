#!/bin/bash
#
# Local CI for msoaxon: what the Linux jobs in .github/workflows/test.yml
# check on Python 3.14, as one script (`bash tests/ci.sh`). GitHub does not
# run it: the workflows spread these checks over a Python 3.11-3.14 matrix,
# macOS, Windows and native mode (pytest-fast), which one script on one
# machine cannot stand in for (dev-toolchain#34). Keep the two in step.
# One thing more than a pull request gets: the tests marked exact_equivalence,
# which GitHub runs nightly (nightly.yml).

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Same ruff as .pre-commit-config.yaml and the lint job.
uvx ruff@0.16.10 format --check .
uvx ruff@0.16.10 check .
# The workflows, as the lint job checks them. zizmor offline here: its online
# checks need a GitHub token. actionlint only if it is installed.
uvx zizmor@1.33.1 --offline .github
if command -v actionlint > /dev/null; then actionlint; else echo "actionlint is not installed: skipped"; fi
# The 3.14 row of the pytest job and both pytest-slow jobs: the whole suite, in
# exact mode as there. `uv sync` builds the Rust extension (needs cargo).
uv sync --locked --python 3.14
MPLBACKEND=Agg MSOAXON_MODE=exact uv run --python 3.14 pytest -q
