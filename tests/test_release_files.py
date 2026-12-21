"""Exercise the check of a release's files, as wheels.yml runs it (#320)."""

import io
import os
import pathlib
import subprocess
import sys
import tarfile
import zipfile

import pytest

pytestmark = pytest.mark.repository(".github")
SCRIPT = (
    pathlib.Path(__file__).resolve().parents[1] / ".github/release_files.py"
)
PLATFORMS = [
    "linux_x86_64",
    "linux_aarch64",
    "win_amd64",
    "macos_arm64",
    "macos_x86_64",
]


def metadata(name, version, requires=()):
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}"]
    lines += [f"Requires-Dist: {r}" for r in requires]
    return "\n".join(lines) + "\n"


def wheel(folder, name, version, tag, requires=(), says=None):
    stem = f"{name}-{version}"
    with zipfile.ZipFile(folder / f"{stem}-{tag}.whl", "w") as z:
        z.writestr(
            f"{stem}.dist-info/METADATA",
            metadata(says or name.replace("_", "-"), version, requires),
        )


def sdist(folder, name, version, requires=(), says=None):
    top = f"{name}-{version}"
    data = metadata(says or name.replace("_", "-"), version, requires).encode()
    with tarfile.open(folder / f"{top}.tar.gz", "w:gz") as t:
        info = tarfile.TarInfo(f"{top}/PKG-INFO")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))


def release(tmp_path, crate="msoaxon_fast", version="2.0.0", **msoaxon):
    folder = tmp_path / "all"
    folder.mkdir()
    for platform in PLATFORMS:
        wheel(folder, crate, version, f"cp311-abi3-{platform}")
    sdist(folder, crate, version)
    wheel(folder, "msoaxon", version, "py3-none-any", **msoaxon)
    sdist(folder, "msoaxon", version, **msoaxon)
    return folder


def run(what, folder, tag, crate="msoaxon_fast", to=None):
    env = {**os.environ, "CRATE_PACKAGE": crate}
    args = [sys.executable, "-I", str(SCRIPT), what, str(folder), tag]
    args += [str(to)] if to else []
    return subprocess.run(
        args, env=env, capture_output=True, text=True, check=False
    )


def test_a_whole_release_passes(tmp_path):
    done = run("release", release(tmp_path), "v2.0.0")
    assert done.returncode == 0, done.stderr


def test_the_crate_goes_to_pypi_only_as_msoaxon_core(tmp_path):
    old = run("core", release(tmp_path), "v2.0.0", to=tmp_path / "up")
    assert old.returncode != 0
    assert "not uploaded under that name" in old.stderr
    assert not (tmp_path / "up").exists()


def test_after_the_rename_core_uploads_its_six_files(tmp_path):
    folder = release(tmp_path, crate="msoaxon_core")
    done = run("core", folder, "v2.0.0", "msoaxon_core", tmp_path / "up")
    assert done.returncode == 0, done.stderr
    names = sorted(p.name for p in (tmp_path / "up").iterdir())
    assert len(names) == 6
    assert all(n.startswith("msoaxon_core-2.0.0") for n in names)


def test_msoaxon_uploads_its_two_files_and_nothing_of_the_crate(tmp_path):
    folder = release(
        tmp_path, requires=["numpy>=2", "msoaxon-fast; extra == 'fast'"]
    )
    # an extra that names the old crate is a broken release
    bad = run("msoaxon", folder, "v2.0.0", to=tmp_path / "up")
    assert bad.returncode != 0
    assert "msoaxon-fast" in bad.stderr
    good = tmp_path / "good"
    good.mkdir()
    folder = release(
        good,
        crate="msoaxon_core",
        requires=["numpy>=2", "msoaxon-core; extra == 'fast'"],
    )
    done = run("msoaxon", folder, "v2.0.0", "msoaxon_core", good / "up")
    assert done.returncode == 0, done.stderr
    assert sorted(p.name for p in (good / "up").iterdir()) == [
        "msoaxon-2.0.0-py3-none-any.whl",
        "msoaxon-2.0.0.tar.gz",
    ]


@pytest.mark.parametrize(
    "tag", ["v2.0.0.dev0", "2.0.0", "v2.0.1", "v2.0", "main"]
)
def test_the_tag_must_be_this_release(tmp_path, tag):
    assert run("release", release(tmp_path), tag).returncode != 0


def test_a_missing_file_fails(tmp_path):
    folder = release(tmp_path)
    next(folder.glob("*macos_arm64.whl")).unlink()
    assert run("release", folder, "v2.0.0").returncode != 0


def test_an_extra_file_fails(tmp_path):
    folder = release(tmp_path)
    (folder / "notes.txt").write_text("x")
    assert run("release", folder, "v2.0.0").returncode != 0


def test_a_file_says_what_it_is_in_its_own_metadata(tmp_path):
    folder = release(tmp_path)
    wheel(folder, "msoaxon", "2.0.0", "py3-none-any", says="somebody-else")
    done = run("release", folder, "v2.0.0")
    assert done.returncode != 0
    assert "somebody-else" in done.stderr
