"""Make a built msoaxon-core wheel neutral, and check what is in it.

    python -I .github/wheel_contents.py neutral WHEEL
    python -I .github/wheel_contents.py check WHEEL

maturin's bill of materials (the CycloneDX file in the wheel) names our two
crates by the folder they were built in. `neutral` replaces that folder by
/msoaxon in every such name and changes nothing else, so all links between the
entries and the credits of the crates' authors stay; it then writes the file's
new hash into RECORD. The paths in the extension itself are the compiler's
work: wheel-build.yml gives it --remap-path-prefix.

`check` fails unless the wheel holds the two licence files of rust/ as they
are there, no folder of the machine that built it, a bill of materials whose
links all lead somewhere, and a RECORD that fits every file.
"""

import base64
import csv
import hashlib
import io
import json
import pathlib
import re
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
LICENCES = ("LICENSE", "THIRD-PARTY-LICENSES.txt")
SBOM = re.compile(r"[^/]+\.dist-info/sboms/.+\.json")
# a crate in a local folder: path+file:///D:/a/msoaxon/msoaxon/rust#...
LOCAL = re.compile(r'path\+file://(/[^"#]*?)(?=/rust(?:/[^"#]*)?#)')
NEUTRAL = "/msoaxon"
# Folders of a build: a user's home, a runner's checkout, cargo's own.
# /cargo and /msoaxon are what the build puts in their place.
BUILD_PATH = re.compile(
    rb"/home/\w|/Users/\w|/root/|/__w/|\.cargo[/\\]"
    rb"|[A-Za-z]:[/\\]{1,2}(?:a|Users)[/\\]"
    rb"|(?<!/cargo)[/\\]registry[/\\]src[/\\]"
)


def record_hash(data: bytes) -> str:
    """Returns a file's hash as RECORD spells it."""
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def contents(wheel: pathlib.Path) -> dict[zipfile.ZipInfo, bytes]:
    """Returns the files of a wheel, in order."""
    with zipfile.ZipFile(wheel) as z:
        return {info: z.read(info) for info in z.infolist()}


def neutral(wheel: pathlib.Path) -> None:
    """Takes the build folder out of the wheel's bill of materials."""
    files = contents(wheel)
    names = {info.filename: info for info in files}
    (record,) = [n for n in names if n.endswith(".dist-info/RECORD")]
    rows = list(csv.reader(io.StringIO(files[names[record]].decode())))
    for name in filter(SBOM.fullmatch, names):
        text = files[names[name]].decode()
        data = LOCAL.sub(f"path+file://{NEUTRAL}", text).encode()
        files[names[name]] = data
        for row in rows:
            if row[0] == name:
                row[1:] = [record_hash(data), str(len(data))]
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    files[names[record]] = out.getvalue().encode()
    # each entry as maturin wrote it: name, order, date and permissions
    new = wheel.with_suffix(".tmp")
    with zipfile.ZipFile(new, "w") as z:
        for info, data in files.items():
            z.writestr(info, data, compress_type=info.compress_type)
    new.replace(wheel)


def check_record(files: dict[str, bytes]) -> list[str]:
    """Returns what RECORD says wrongly about the files."""
    (record,) = [n for n in files if n.endswith(".dist-info/RECORD")]
    rows = list(csv.reader(io.StringIO(files[record].decode())))
    want = {n: [record_hash(d), str(len(d))] for n, d in files.items()}
    want[record] = ["", ""]
    if sorted(row[0] for row in rows) != sorted(want):
        return ["RECORD does not list the wheel's files"]
    return [f"RECORD is wrong on {n}" for n, *row in rows if row != want[n]]


def check_sbom(name: str, data: bytes) -> list[str]:
    """Returns what is wrong in a bill of materials."""
    sbom = json.loads(data)
    known = {c["bom-ref"] for c in sbom["components"]}
    known.add(sbom["metadata"]["component"]["bom-ref"])
    used = set()
    for link in sbom["dependencies"]:
        used |= {link["ref"], *link.get("dependsOn", [])}
    wrong = [f"{name}: nothing is called {x}" for x in sorted(used - known)]
    local = {x for x in used | known if x.startswith("path+file:")}
    front = f"path+file://{NEUTRAL}/rust"
    if not local or not all(x.startswith(front) for x in local):
        wrong.append(f"{name}: our crates are called {sorted(local)}")
    return wrong


def check(wheel: pathlib.Path) -> None:
    """Raises unless the wheel is as the docstring above says."""
    files = {i.filename: data for i, data in contents(wheel).items()}
    wrong = check_record(files)
    for licence in LICENCES:
        inside = [
            data
            for name, data in files.items()
            if name.endswith(f".dist-info/licenses/{licence}")
        ]
        # git may give a Windows checkout other line ends
        want = (ROOT / "rust" / licence).read_bytes().splitlines()
        if [data.splitlines() for data in inside] != [want]:
            wrong.append(f"{licence} is missing, or not the one in rust/")
    sboms = [name for name in files if SBOM.fullmatch(name)]
    if not sboms:
        wrong.append("no bill of materials")
    for name in sboms:
        wrong += check_sbom(name, files[name])
    for name, data in files.items():
        if found := BUILD_PATH.search(data):
            around = data[found.start() : found.start() + 80]
            wrong.append(f"{name} holds a path of the build: {around!r}")
    if wrong:
        raise ValueError("\n  ".join([wheel.name, *wrong]))


def main(what: str, wheel: str) -> None:
    """Runs one of the two commands described above."""
    {"neutral": neutral, "check": check}[what](pathlib.Path(wheel))


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as err:
        sys.exit(f"wheel contents: {err}")
