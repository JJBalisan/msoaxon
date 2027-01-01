"""Exercise the check of a release's files, as wheels.yml runs it (#320)."""

import hashlib
import importlib.util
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
LICENCES = ("LICENSE", "THIRD-PARTY-LICENSES.txt")
PLATFORMS = [
    "manylinux_2_17_x86_64.manylinux2014_x86_64",
    "manylinux_2_17_aarch64.manylinux2014_aarch64",
    "win_amd64",
    "macosx_11_0_arm64",
    "macosx_10_12_x86_64",
]


def metadata(name, version, requires=(), licences=LICENCES):
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}"]
    lines += [f"Requires-Dist: {r}" for r in requires]
    lines += [f"License-File: {f}" for f in licences]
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


def release(tmp_path, crate="msoaxon_core", version="2.0.0", **msoaxon):
    folder = tmp_path / "all"
    folder.mkdir()
    for platform in PLATFORMS:
        wheel(folder, crate, version, f"cp311-abi3-{platform}")
    sdist(folder, crate, version)
    wheel(folder, "msoaxon", version, "py3-none-any", **msoaxon)
    sdist(folder, "msoaxon", version, **msoaxon)
    return folder


def run(what, folder, tag, crate="msoaxon_core", to=None):
    env = {**os.environ, "CRATE_PACKAGE": crate}
    args = [sys.executable, "-I", str(SCRIPT), what, str(folder), tag]
    args += [str(to)] if to else []
    return subprocess.run(
        args, env=env, capture_output=True, text=True, check=False
    )


@pytest.mark.parametrize("version", ["2.0.0", "2.0.0rc1"])
def test_a_whole_release_passes(tmp_path, version):
    done = run("release", release(tmp_path, version=version), f"v{version}")
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize(
    ("version", "tag"), [("2.0.0rc1", "v2.0.0"), ("2.0.0", "v2.0.0rc1")]
)
def test_a_release_candidate_is_not_the_release(tmp_path, version, tag):
    assert run("release", release(tmp_path, version=version), tag).returncode


@pytest.mark.parametrize("kind", ["wheel", "sdist"])
def test_the_crate_names_the_third_party_licences(tmp_path, monkeypatch, kind):
    folder = release(tmp_path)
    monkeypatch.setattr(metadata, "__defaults__", ((), ("LICENSE",)))
    if kind == "wheel":
        wheel(folder, "msoaxon_core", "2.0.0", "cp311-abi3-win_amd64")
    else:
        sdist(folder, "msoaxon_core", "2.0.0")
    done = run("release", folder, "v2.0.0")
    assert done.returncode
    assert "has only ['LICENSE']" in done.stderr


def test_check_accepts_a_release_candidate(tmp_path):
    folder = good(tmp_path, "2.0.0rc1")
    done = check(folder, tmp_path / "up", "v2.0.0rc1")
    assert done.returncode == 0, done.stderr


def test_a_release_candidate_must_not_require_the_release(tmp_path):
    folder = release(
        tmp_path, version="2.0.0rc1", requires=["msoaxon-core==2.0.0"]
    )
    bad = check(folder, tmp_path / "up", "v2.0.0rc1")
    assert bad.returncode != 0
    assert "msoaxon-core==2.0.0rc1" in bad.stderr


def good(tmp_path, version="2.0.0"):
    """A release whose msoaxon has the pin: what `check` accepts."""
    req = [f"msoaxon-core=={version}", "numpy>=2"]
    return release(tmp_path, version=version, requires=req)


def check(folder, out, tag="v2.0.0", crate="msoaxon_core"):
    return run("check", folder, tag, crate, out)


def test_nothing_is_uploaded_under_the_old_name(tmp_path):
    folder = release(tmp_path, crate="msoaxon_fast")
    old = check(folder, tmp_path / "up", crate="msoaxon_fast")
    assert old.returncode != 0
    assert "not uploaded under that name" in old.stderr
    assert not (tmp_path / "up").exists()


def test_check_sorts_both_projects_and_hashes_the_files(tmp_path):
    done = check(good(tmp_path), tmp_path / "up")
    assert done.returncode == 0, done.stderr
    up = tmp_path / "up"
    assert len(list((up / "core").iterdir())) == 6
    assert sorted(p.name for p in (up / "msoaxon").iterdir()) == [
        "msoaxon-2.0.0-py3-none-any.whl",
        "msoaxon-2.0.0.tar.gz",
    ]
    sums = (up / "SHA256SUMS").read_text().splitlines()
    assert len(sums) == 8
    for line in sums:
        digest, name = line.split("  ")
        assert hashlib.sha256((up / name).read_bytes()).hexdigest() == digest


@pytest.mark.parametrize(
    "requires",
    [
        ["msoaxon-fast==2.0.0"],  # the old crate
        ["msoaxon-core"],  # any version
        ["msoaxon-core>=2.0.0"],
        ["msoaxon-core==1.9.0"],  # another version
        ["msoaxon-core==2.0.0; extra == 'fast'"],  # only for the extra (#321)
        ["msoaxon-core==2.0.0; os_name == 'nt'"],
        ["numpy>=2"],  # none
    ],
)
def test_msoaxon_must_require_the_crate_at_exactly_this_version(
    tmp_path, requires
):
    folder = release(tmp_path, requires=requires)
    bad = check(folder, tmp_path / "up")
    assert bad.returncode != 0
    assert "msoaxon-core==2.0.0" in bad.stderr
    assert not (tmp_path / "up" / "SHA256SUMS").exists()


def test_five_wheels_of_one_platform_are_not_a_release(tmp_path):
    folder = release(tmp_path)
    for path in folder.glob("msoaxon_core-*.whl"):
        path.unlink()
    for _ in range(5):
        wheel(folder, "msoaxon_core", "2.0.0", f"cp311-abi3-win_amd64{_}")
    assert run("release", folder, "v2.0.0").returncode != 0


def test_a_platform_twice_and_one_missing_is_not_a_release(tmp_path):
    folder = release(tmp_path)
    next(folder.glob("*macosx_11_0_arm64.whl")).unlink()
    wheel(folder, "msoaxon_core", "2.0.0", "cp311-abi3-win_amd64.win32")
    assert run("release", folder, "v2.0.0").returncode != 0


def test_a_wheel_must_be_abi3_for_python_3_11(tmp_path):
    folder = release(tmp_path)
    next(folder.glob("*win_amd64.whl")).unlink()
    wheel(folder, "msoaxon_core", "2.0.0", "cp312-cp312-win_amd64")
    assert run("release", folder, "v2.0.0").returncode != 0


def test_the_version_inside_a_file_is_the_tags(tmp_path):
    folder = release(tmp_path)
    old = next(folder.glob("*win_amd64.whl"))
    with zipfile.ZipFile(old, "w") as z:
        z.writestr(
            "msoaxon_core-2.0.0.dist-info/METADATA",
            metadata("msoaxon-core", "1.9.0"),
        )
    done = run("release", folder, "v2.0.0")
    assert done.returncode != 0
    assert "version 1.9.0" in done.stderr


def load():
    spec = importlib.util.spec_from_file_location("release_files", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def folder_of(tmp_path):
    folder = tmp_path / "core"
    folder.mkdir()
    (folder / "a.whl").write_bytes(b"a")
    (folder / "b.tar.gz").write_bytes(b"b")
    return folder


def test_a_retry_skips_only_the_files_pypi_has_with_the_same_hash(tmp_path):
    rf = load()
    folder = folder_of(tmp_path)
    same = hashlib.sha256(b"a").hexdigest()
    assert rf.prune(folder, {"a.whl": same}) == 1
    assert [p.name for p in folder.iterdir()] == ["b.tar.gz"]


def test_a_retry_with_a_different_hash_fails_and_removes_nothing(tmp_path):
    rf = load()
    folder = folder_of(tmp_path)
    with pytest.raises(ValueError, match="another hash"):
        rf.prune(folder, {"b.tar.gz": "0" * 64})
    assert len(list(folder.iterdir())) == 2


def test_a_retry_with_nothing_on_pypi_uploads_everything(tmp_path):
    rf = load()
    assert rf.prune(folder_of(tmp_path), {}) == 2


def test_pypi_that_cannot_be_asked_fails_closed(monkeypatch):
    rf = load()

    def refuse(url, timeout):
        raise rf.urllib.error.HTTPError(url, 503, "down", {}, None)

    monkeypatch.setattr(rf.urllib.request, "urlopen", refuse)
    with pytest.raises(rf.urllib.error.HTTPError):
        rf.on_pypi("msoaxon-core", "2.0.0")
    monkeypatch.setattr(
        rf.urllib.request,
        "urlopen",
        lambda url, timeout: (_ for _ in ()).throw(
            rf.urllib.error.HTTPError(url, 404, "none", {}, None)
        ),
    )
    assert rf.on_pypi("msoaxon-core", "2.0.0") == {}


@pytest.mark.parametrize(
    "tag", ["v2.0.0.dev0", "v2.0.0-rc.1", "2.0.0", "v2.0.1", "v2.0", "main"]
)
def test_the_tag_must_be_this_release(tmp_path, tag):
    assert run("release", release(tmp_path), tag).returncode != 0


def test_a_missing_file_fails(tmp_path):
    folder = release(tmp_path)
    next(folder.glob("*macosx_11_0_arm64.whl")).unlink()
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


def test_post_release_is_refused_even_with_matching_files(tmp_path):
    folder = release(tmp_path, version="2.0.0.post1")
    result = run("release", folder, "v2.0.0.post1")
    assert result.returncode
    assert "not a release" in result.stderr
