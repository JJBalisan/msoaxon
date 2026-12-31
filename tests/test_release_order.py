"""The order of the release workflow's steps (deep review D1 to D3, D7).

A program that a release job downloads must not be able to change a file of
the release without a later check seeing it.
"""

import hashlib
import pathlib
import re
import shutil

import pytest
from test_release_files import good, run

pytestmark = pytest.mark.repository(".github")

WORKFLOWS = pathlib.Path(__file__).resolve().parents[1] / ".github/workflows"


def steps(workflow: str, job: str) -> list[str]:
    """The steps of one job, as text without its comments, in order."""
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    text = re.sub(r"^ *#.*\n", "", text, flags=re.M)
    (body,) = re.findall(rf"^  {job}:\n((?:    .*\n|\n)+)", text, flags=re.M)
    return re.split(
        r"^      - ", body.partition("    steps:\n")[2], flags=re.M
    )[1:]


def place(found: list[str], *words: str) -> int:
    """Where the one step with all of these words is."""
    (at,) = [i for i, s in enumerate(found) if all(w in s for w in words)]
    return at


def digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tamper(checked: pathlib.Path) -> None:
    """Changes a wheel and writes the list of hashes to fit."""
    wheel = next((checked / "core").glob("*win_amd64.whl"))
    wheel.write_bytes(wheel.read_bytes() + b"not from the build")
    sums = checked / "SHA256SUMS"
    names = [line.split("  ")[1] for line in sums.read_text().splitlines()]
    sums.write_text(
        "".join(f"{digest(checked / n)}  {n}\n" for n in names), newline="\n"
    )


def intact(checked: pathlib.Path, wanted: str) -> bool:
    """What the upload jobs' step "The files are the preflight's" asks."""
    sums = checked / "SHA256SUMS"
    return digest(sums) == wanted and all(
        digest(checked / name) == line_digest
        for line_digest, name in (
            line.split("  ") for line in sums.read_text().splitlines()
        )
    )


def test_a_wheel_changed_beside_twine_is_not_uploaded(tmp_path):
    # the preflight's steps in the workflow's order, with a changed wheel
    # from the first downloaded program on
    checked, artifact = tmp_path / "checked", tmp_path / "artifact"
    files = good(tmp_path, "2.0.0rc1")
    wanted, stopped = "", False
    for step in steps("wheels.yml", "preflight"):
        if "release_files.py check" in step:
            done = run("check", files, "v2.0.0rc1", to=checked)
            assert done.returncode == 0, done.stderr
            honest = digest(checked / "SHA256SUMS")
        elif "sums=$(" in step:
            wanted = digest(checked / "SHA256SUMS")
        elif "upload-artifact" in step:
            shutil.copytree(checked, artifact)
        elif "setup-uv" in step:
            tamper(checked)
        elif "sha256sum -c" in step:
            stopped = not intact(checked, wanted)
    assert wanted == honest
    assert intact(artifact, wanted)
    assert stopped


def test_no_other_program_runs_in_an_upload_job():
    for job in ("pypi-core", "pypi"):
        found = steps("wheels.yml", job)
        assert not [s for s in found if re.search(r"setup-uv|uvx|pip ", s)]
        check = place(found, "sha256sum -c", "needs.preflight.outputs.sums")
        assert check < place(found, "gh-action-pypi-publish")


NO_TAG = "${{ !startsWith(github.ref, 'refs/tags/') }}"


def on_a_tag() -> set[str]:
    """The workflows a tag starts, and those that they call."""
    texts = {p.name: p.read_text("utf-8") for p in WORKFLOWS.glob("*.yml")}
    found = {n for n, t in texts.items() if re.search("^    tags:", t, re.M)}
    todo = list(found)
    while todo:
        called = re.findall(
            r"^ *uses: \./\.github/workflows/(\S+)", texts[todo.pop()], re.M
        )
        todo += set(called) - found
        found |= set(called)
    return found


def test_the_workflows_a_tag_starts():
    assert on_a_tag() == {
        "docs.yml",
        "wheel-build.yml",
        "wheels-macos.yml",
        "wheels.yml",
    }


@pytest.mark.parametrize(
    "workflow",
    ["docs.yml", "wheel-build.yml", "wheels-macos.yml", "wheels.yml"],
)
def test_a_run_on_a_tag_restores_no_cache(workflow):
    # every step that may restore one says so itself
    text = (WORKFLOWS / workflow).read_text(encoding="utf-8")
    found = re.split(r"^ *- (?=uses:|if:|id:|name:|run:)", text, flags=re.M)
    for step in found:
        assert "actions/cache" not in step
        if "uses: Swatinem/rust-cache" in step:
            assert f"if: {NO_TAG}" in step
        if "uses: astral-sh/setup-uv" in step:
            assert re.search(
                rf"(enable|restore)-cache: ({re.escape(NO_TAG)}|false)", step
            )


def test_a_release_file_is_kept_before_other_packages_come(tmp_path):
    found = steps("wheel-build.yml", "build")
    kept = place(found, "upload-artifact", "rust/dist/*.whl")
    assert place(found, "PyO3/maturin-action") < kept
    assert place(found, "wheel_contents.py check") < kept
    found = found[:kept] + ["KEPT"] + found[kept + 1 :]
    assert place(found, "KEPT") < place(found, "pip install")
    found = steps("wheels.yml", "sdist")
    kept = place(found, "upload-artifact", "name: packages")
    assert place(found, "uv build") < place(found, "--wheel") + 1 == kept
    assert kept < place(found, "pip install")


def test_the_programs_that_build_a_release_have_a_version():
    names = ("wheels.yml", "wheel-build.yml")
    text = "".join((WORKFLOWS / n).read_text("utf-8") for n in names)
    uv = re.split("uses: astral-sh/setup-uv", text)[1:]
    assert len(uv) == 3
    for step in uv:
        inputs = step.split("\n      - ")[0]
        assert re.search(r'version: "\d+\.\d+\.\d+"', inputs)
        assert "require-checksums: true" in inputs
    pinned = (WORKFLOWS.parent / "build-constraints.txt").read_text("utf-8")
    (maturin,) = re.findall(r"^maturin==(\S+) ", pinned, re.M)
    assert f"maturin-version: v{maturin}\n" in text
    assert re.search(r"^hatchling==\S+ ", pinned, re.M)
    assert len(re.findall(r"manylinux2014_\w+@sha256:[0-9a-f]{64}'", text)) == 2
    assert "uv build --sdist" not in text  # without the constraints


def test_a_tag_must_be_on_main():
    found = steps("wheels.yml", "release")
    check = place(found, "merge-base --is-ancestor", "origin/main")
    assert place(found, "actions/checkout", "fetch-depth: 0") < check
    assert check < place(found, "gh release upload")
    text = (WORKFLOWS / "wheels.yml").read_text(encoding="utf-8")
    assert "needs: [build, macos, sdist, release]" in text


def test_a_release_must_be_dated_the_day_of_its_tag():
    found = steps("wheels.yml", "release")
    check = place(found, "release_date.py")
    step = found[check]
    # the tag's own day, or its commit's, asked of GitHub with no write
    assert "git/ref/tags/$TAG" in step and "--method" not in step
    assert ".tagger.date // .committer.date" in step
    assert 'python3 -I .github/release_date.py "$TAG" "$day"\n' in step
    assert "set -euo pipefail" in step
    # before any file is fetched or attached, and the upload waits for it
    assert place(found, "merge-base --is-ancestor") < check
    first = min(i for i, s in enumerate(found) if "download-artifact" in s)
    assert check < first < place(found, "gh release upload")


def test_the_website_of_a_tag_must_be_on_main_too():
    found = steps("docs.yml", "build")
    check = place(found, "merge-base --is-ancestor", "origin/main", "exit 1")
    assert "if: startsWith(github.ref, 'refs/tags/')\n" in found[check]
    assert place(found, "actions/checkout", "fetch-depth: 0") < check
    assert check < place(found, "upload-pages-artifact")
    text = (WORKFLOWS / "docs.yml").read_text(encoding="utf-8")
    assert "  deploy:\n    needs: build\n" in text


def test_a_release_candidate_does_not_publish_the_website():
    text = (WORKFLOWS / "docs.yml").read_text(encoding="utf-8")
    for sign in ("a", "b", "rc"):
        # the step that packs the site, and the job that publishes it
        assert text.count(f"!contains(github.ref_name, '{sign}')") == 2


def test_docs_skip_development_tags_for_upload_and_deploy():
    text = (WORKFLOWS / "docs.yml").read_text(encoding="utf-8")
    assert text.count("!contains(github.ref_name, '.dev')") == 2


def test_docs_pin_uv_and_require_checksums():
    build = steps("docs.yml", "build")
    setup = build[place(build, "astral-sh/setup-uv@")]
    assert 'version: "0.13.12"' in setup
    assert "require-checksums: true" in setup
