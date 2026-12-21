"""Check the files of a release before they are attached or uploaded (#320).

    python3 -I .github/release_files.py release|core|msoaxon DIR TAG [TO]

DIR must hold exactly the eight files of a release, named for TAG. Each
file's own metadata must name the package that its file name does: the
crate's five wheels and source package, msoaxon's wheel and source package.
`core` and `msoaxon` then copy the files of one PyPI project to TO, the
folder that the upload reads, so that nothing else can go with them.

The crate's name is CRATE_PACKAGE in the environment, so that the rename to
msoaxon-core (2.0.0) changes one line of wheels.yml. Until then `core` fails:
nothing goes to PyPI under the old name. `msoaxon` fails if it requires a
package of the family other than msoaxon-core, which PyPI will not have.
"""

import email
import email.message
import os
import pathlib
import re
import shutil
import sys
import tarfile
import zipfile

CORE = "msoaxon_core"  # the crate as PyPI will know it
WHEELS = 5  # the crate's, one for each platform


def dashed(name: str) -> str:
    """Returns the name as PEP 503 normalizes it: msoaxon_fast, msoaxon-fast."""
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
    # each package: how its wheels are named, and how many there are
    specs = {
        crate: (rf"{crate}-{re.escape(version)}-.*\.whl", WHEELS),
        "msoaxon": (rf"msoaxon-{re.escape(version)}-py3-none-any\.whl", 1),
    }
    found: dict[str, list[pathlib.Path]] = {}
    for package, (wheel, count) in specs.items():
        mine = [n for n in names if n.startswith(f"{package}-")]
        wheels = [n for n in mine if re.fullmatch(wheel, n)]
        sdists = [n for n in mine if n == f"{package}-{version}.tar.gz"]
        if len(wheels) != count or len(sdists) != 1 or len(mine) != count + 1:
            raise ValueError(
                f"{package}: want {count} wheels and 1 source, got {mine}"
            )
        found[package] = [folder / n for n in mine]
    if sorted(p.name for ps in found.values() for p in ps) != names:
        raise ValueError(f"not only the files of a release: {names}")
    for package, paths in found.items():
        for path in paths:
            name = metadata(path)["Name"]
            if dashed(name) != dashed(package):
                raise ValueError(
                    f"{path.name} is {name}, not {dashed(package)}"
                )
    return found


def check_requirements(paths: list[pathlib.Path]) -> None:
    """Raises if a file requires a package of the family PyPI will not have."""
    for path in paths:
        for req in metadata(path).get_all("Requires-Dist") or []:
            name = dashed(re.match(r"[A-Za-z0-9._-]+", req).group())
            if name.startswith("msoaxon") and name != dashed(CORE):
                raise ValueError(f"{path.name} requires {name}, not on PyPI")


def main(what: str, folder: str, tag: str, to: str = "") -> None:
    """Checks DIR; `core` and `msoaxon` also copy their files to TO."""
    crate = os.environ["CRATE_PACKAGE"]
    found = release(pathlib.Path(folder), tag, crate)
    if what == "release":
        return
    if what == "core" and crate != CORE:
        raise ValueError(f"the crate is {crate}: not uploaded under that name")
    chosen = found[crate if what == "core" else "msoaxon"]
    if what == "msoaxon":
        check_requirements(chosen)
    pathlib.Path(to).mkdir(parents=True)
    for path in chosen:
        shutil.copy2(path, to)
        sys.stdout.write(f"{what}: {path.name}\n")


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
