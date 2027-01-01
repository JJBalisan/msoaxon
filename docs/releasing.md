# Releasing

This page is for the maintainer. A `v*` tag on `main` builds the wheels and
the source packages and attaches them to a draft release. After the
maintainer's approval it uploads them to PyPI. A tag that is a release, not a
release candidate, also publishes the website.
[The Rust engine](rust.md#the-rust-right-hand-sides) says how a user installs
the result, and [Contributing](contributing.md) has the rules for a pull
request.

## Source packages

`uv build --sdist` and `uv build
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

## Licences of the crates

A wheel's extension has some 85 Rust crates and
the Rust standard library compiled into it. `rust/THIRD-PARTY-LICENSES.txt`
lists them with their licences and texts, and goes into every wheel and into
the crate's source package. `.github/third_party.py` writes it from
`Cargo.lock` and the crates; CI fails when it does not fit `Cargo.lock` or is
missing from a wheel. After a change of `Cargo.lock` or of the compiler, run
`uv run --no-project python -I .github/third_party.py write` and read what
changed: a licence that does not fit the GPL, or a crate without a text, stops
the script.

## No paths of the build

The compiler writes `/cargo` and `/msoaxon` in
place of the builder's folders (`--remap-path-prefix` in `wheel-build.yml`),
and `.github/wheel_contents.py` does the same in the wheel's bill of materials
(SBOM). Only a wheel from `wheel-build.yml` is made like that: one that you
build yourself has your folders in it.

## On PyPI

Two jobs of `wheels.yml` upload after a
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

### Before the first upload

Once (no job of the repository can do this):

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

### When an upload stops half way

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

## The website

`docs.yml` publishes the pages on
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
