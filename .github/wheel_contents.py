"""Check what is in a built msoaxon-core wheel.

    python -I .github/wheel_contents.py check WHEEL

It fails unless the wheel holds the two licence files of rust/ as they are
there, and a RECORD that fits every file.
"""

import base64
import csv
import hashlib
import io
import pathlib
import sys
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
LICENCES = ("LICENSE", "THIRD-PARTY-LICENSES.txt")


def record_hash(data: bytes) -> str:
    """Returns a file's hash as RECORD spells it."""
    digest = hashlib.sha256(data).digest()
    return "sha256=" + base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def contents(wheel: pathlib.Path) -> dict[zipfile.ZipInfo, bytes]:
    """Returns the files of a wheel, in order."""
    with zipfile.ZipFile(wheel) as z:
        return {info: z.read(info) for info in z.infolist()}


def check_record(files: dict[str, bytes]) -> list[str]:
    """Returns what RECORD says wrongly about the files."""
    (record,) = [n for n in files if n.endswith(".dist-info/RECORD")]
    rows = list(csv.reader(io.StringIO(files[record].decode())))
    want = {n: [record_hash(d), str(len(d))] for n, d in files.items()}
    want[record] = ["", ""]
    if sorted(row[0] for row in rows) != sorted(want):
        return ["RECORD does not list the wheel's files"]
    return [f"RECORD is wrong on {n}" for n, *row in rows if row != want[n]]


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
    if wrong:
        raise ValueError("\n  ".join([wheel.name, *wrong]))


def main(what: str, wheel: str) -> None:
    """Runs the command described above."""
    {"check": check}[what](pathlib.Path(wheel))


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (ValueError, KeyError, OSError, zipfile.BadZipFile) as err:
        sys.exit(f"wheel contents: {err}")
