"""Check the files of a release before they are attached or uploaded (#320).

    python3 -I .github/release_files.py release DIR TAG
    python3 -I .github/release_files.py check DIR TAG OUT
    python3 -I .github/release_files.py prune DIR PROJECT VERSION

DIR must hold exactly the eight files of a release, named for TAG: the
crate's source package and one wheel for each of the five platforms, msoaxon's
source package and wheel. Each file's own metadata must give the name that its
file name does, and the version of TAG; the crate's must name its two licence
files, its own and that of the crates compiled into it. `check` is the
preflight of the PyPI upload: it also needs msoaxon to require msoaxon-core at
exactly TAG's version, and then copies the two projects' files to OUT/core and
OUT/msoaxon with a SHA256SUMS file, which are what both uploads use. `prune`
runs before an upload and removes the files that PyPI has already, if (and only
if) their hash is the same: a retry after a partial upload. A different hash
fails.

The crate's name is CRATE_PACKAGE in the environment. `check` fails for any but
msoaxon-core: nothing goes to PyPI under its old name, msoaxon-fast (up to
1.14.0). It also fails if msoaxon requires another package of the family, which
PyPI will not have.
"""

import email
import email.message
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import tarfile
import urllib.error
import urllib.request
import zipfile

CORE = "msoaxon_core"  # the crate as PyPI will know it
LICENCES = {"LICENSE", "THIRD-PARTY-LICENSES.txt"}  # the crate's files
# the crate's wheels: one for each of these, as maturin tags them
PLATFORMS = {
    "linux-x86_64": r"manylinux.*_x86_64",
    "linux-aarch64": r"manylinux.*_aarch64",
    "windows-x86_64": r"win_amd64",
    "macos-arm64": r"macosx_\d+_\d+_arm64",
    "macos-x86_64": r"macosx_\d+_\d+_x86_64",
}


def dashed(name: str) -> str:
    """Returns the name as PEP 503 normalizes it: msoaxon_core, msoaxon-core."""
    return re.sub(r"[-_.]+", "-", name).lower()


def metadata(path: pathlib.Path) -> email.message.Message:
    """Returns the METADATA of a wheel or the PKG-INFO of a source package."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            (name,) = [
                n for n in wheel.namelist() if n.endswith(".dist-info/METADATA")
            ]
            return email.message_from_bytes(wheel.read(name))
    with tarfile.open(path) as tar:
        top = path.name.removesuffix(".tar.gz")
        return email.message_from_bytes(
            tar.extractfile(f"{top}/PKG-INFO").read()
        )


def release(
    folder: pathlib.Path, tag: str, crate: str
) -> dict[str, list[pathlib.Path]]:
    """Returns the release's files by package; raises if one is not right."""
    if not re.fullmatch(r"v\d+(\.\d+)*((a|b|rc|\.post)\d+)?", tag):
        raise ValueError(
            f"{tag} is not a release (main's .dev versions are not)"
        )
    version = tag.removeprefix("v")
    names = sorted(p.name for p in folder.iterdir())
    found: dict[str, list[pathlib.Path]] = {}
    for package in (crate, "msoaxon"):
        mine = [n for n in names if n.startswith(f"{package}-")]
        sdist = f"{package}-{version}.tar.gz"
        wheels = [n for n in mine if n != sdist]
        if package == "msoaxon":
            ok = wheels == [f"msoaxon-{version}-py3-none-any.whl"]
        else:
            front = re.escape(f"{package}-{version}-cp311-abi3-")
            tags = [re.fullmatch(front + r"(.+)\.whl", n) for n in wheels]
            kinds = sorted(
                k
                for m in tags
                for k, pat in PLATFORMS.items()
                if m and re.fullmatch(pat, m[1])
            )
            ok = len(tags) == len(PLATFORMS) and kinds == sorted(PLATFORMS)
        if sdist not in mine or not ok:
            raise ValueError(
                f"{package}: not its sdist and wheels for {tag}: {mine}"
            )
        found[package] = [folder / n for n in mine]
    if sorted(p.name for ps in found.values() for p in ps) != names:
        raise ValueError(f"not only the files of a release: {names}")
    for package, paths in found.items():
        for path in paths:
            meta = metadata(path)
            if dashed(meta["Name"]) != dashed(package):
                raise ValueError(f"{path.name} is {meta['Name']}")
            if meta["Version"] != version:
                raise ValueError(f"{path.name} is version {meta['Version']}")
            named = set(meta.get_all("License-File") or [])
            if package == crate and not named >= LICENCES:
                raise ValueError(f"{path.name} has only {sorted(named)}")
    return found


def check_requirements(paths: list[pathlib.Path], version: str) -> None:
    """Raises unless msoaxon requires msoaxon-core at exactly this version.

    Without a marker: `pip install msoaxon` must never leave out the
    extension, as `import msoaxon` fails without it (#321).
    """
    pin = rf"msoaxon[-_.]core\s*==\s*{re.escape(version)}"
    for path in paths:
        reqs = metadata(path).get_all("Requires-Dist") or []
        ours = [r for r in reqs if re.match(r"msoaxon", r, re.I)]
        if not ours or not all(re.fullmatch(pin, r, re.I) for r in ours):
            raise ValueError(
                f"{path.name} must require msoaxon-core=={version}: {ours}"
            )


def sha256(path: pathlib.Path) -> str:
    """Returns the file's SHA-256."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def on_pypi(project: str, version: str) -> dict[str, str]:
    """Returns the file names of a release on PyPI, with their SHA-256."""
    url = f"https://pypi.org/pypi/{project}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=30) as reply:  # noqa: S310
            data = json.load(reply)
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return {}
        raise
    return {u["filename"]: u["digests"]["sha256"] for u in data["urls"]}


def prune(folder: pathlib.Path, existing: dict[str, str]) -> int:
    """Removes what PyPI has with the same hash; returns how many are left."""
    for path in sorted(folder.iterdir()):
        if path.name in existing:
            if existing[path.name] != sha256(path):
                raise ValueError(f"{path.name} is on PyPI with another hash")
            path.unlink()
    return len(list(folder.iterdir()))


def main(what: str, folder: str, *args: str) -> None:
    """Runs one of the three checks described above."""
    if what == "prune":
        project, version = args
        left = prune(pathlib.Path(folder), on_pypi(project, version))
        sys.stdout.write(f"{left} file(s) to upload\n")
        if out := os.environ.get("GITHUB_OUTPUT"):
            with open(out, "a", encoding="utf-8") as f:
                f.write(f"left={left}\n")
        return
    (tag, *to) = args
    crate = os.environ["CRATE_PACKAGE"]
    found = release(pathlib.Path(folder), tag, crate)
    if what == "release":
        return
    if crate != CORE:
        raise ValueError(f"the crate is {crate}: not uploaded under that name")
    check_requirements(found["msoaxon"], tag.removeprefix("v"))
    out = pathlib.Path(to[0])
    sums = []
    for name, package in (("core", crate), ("msoaxon", "msoaxon")):
        (out / name).mkdir(parents=True)
        for path in found[package]:
            shutil.copy2(path, out / name)
            sums.append(f"{sha256(path)}  {name}/{path.name}\n")
    (out / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")
    sys.stdout.write("".join(sums))


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (
        ValueError,
        KeyError,
        OSError,
        tarfile.TarError,
        zipfile.BadZipFile,
    ) as err:
        sys.exit(f"release files: {err}")
