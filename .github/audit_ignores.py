"""Prints the flags that ignore the listed findings of the weekly audit.

`.github/audit-ignores.toml` lists each ignored advisory with its package,
the locked version, a reason and a day to look again (#473). This prints
`--ignore ID` (or `--ignore-until-fixed ID`) for each, on one line, for
`uv audit`, and fails instead when the list is not what it must be:

- an entry's `look_again` day has passed, so an ignore cannot be forgotten;
- uv.lock no longer holds the entry's version, so an ignore does not outlive
  the version it was given for;
- the file is too long, has an unknown key, a doubled advisory, or a value
  of another kind than its key takes.

Run from the repository's root: `python -I .github/audit_ignores.py`.
Standard library only; Python 3.11 or newer (tomllib).
"""

import datetime
import pathlib
import re
import sys
import tomllib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
LIST = ROOT / ".github" / "audit-ignores.toml"
LOCK = ROOT / "uv.lock"

# bounds of the list: it is short, and a long one is a fault [bytes, entries]
MAX_BYTES = 20_000
MAX_ENTRIES = 20
# an ignore is looked at again within this many days of its writing
MAX_DAYS = 120
# the ids that `uv audit` prints: GitHub's, PyPA's and CVE's
ADVISORY = re.compile(
    r"GHSA(-[23456789cfghjmpqrvwx]{4}){3}"
    r"|PYSEC-\d{4}-\d{1,6}"
    r"|CVE-\d{4}-\d{4,7}"
)
NAME = re.compile(r"[a-z0-9]([a-z0-9._-]{0,62}[a-z0-9])?")
VERSION = re.compile(r"[0-9][0-9A-Za-z.!+_-]{0,39}")
REQUIRED = {
    "package": str,
    "version": str,
    "advisory": str,
    "reason": str,
    "look_again": datetime.date,
}
OPTIONAL = {"until_fixed": bool}


class ListError(ValueError):
    """The list of ignores, or one entry of it, is not valid."""


def read(text: str) -> list[dict[str, Any]]:
    """Returns the entries of the list's text, each checked.

    Args:
        text: The content of audit-ignores.toml.

    Returns:
        The entries, in the file's order.

    Raises:
        ListError: The text is too long, is no TOML, or an entry has a
            missing or unknown key, a value of the wrong kind or form, or
            an advisory that another entry has.
    """
    if len(text.encode("utf-8")) > MAX_BYTES:
        raise ListError(f"the list is over {MAX_BYTES} bytes")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as err:
        raise ListError(f"the list is no TOML: {err}") from err
    if set(data) - {"ignore"}:
        raise ListError(f"unknown keys: {sorted(set(data) - {'ignore'})}")
    entries = data.get("ignore", [])
    if not isinstance(entries, list) or len(entries) > MAX_ENTRIES:
        raise ListError(f"`ignore` must be at most {MAX_ENTRIES} tables")
    seen = set()
    for number, entry in enumerate(entries, 1):
        where = f"entry {number}"
        if not isinstance(entry, dict):
            raise ListError(f"{where} is no table")
        _check(entry, where)
        if entry["advisory"] in seen:
            raise ListError(f"{where}: {entry['advisory']} is listed twice")
        seen.add(entry["advisory"])
    return entries


def _check(entry: dict[str, Any], where: str) -> None:
    """Raises ListError unless the entry has the keys, kinds and forms."""
    keys = set(entry)
    if missing := set(REQUIRED) - keys:
        raise ListError(f"{where} lacks {sorted(missing)}")
    if unknown := keys - set(REQUIRED) - set(OPTIONAL):
        raise ListError(f"{where} has unknown keys {sorted(unknown)}")
    for key, kind in (REQUIRED | OPTIONAL).items():
        # a datetime is a date too, and True is no version: exact kinds
        if key in entry and type(entry[key]) is not kind:
            raise ListError(f"{where}: {key} must be a {kind.__name__}")
    for key, form in (
        ("package", NAME),
        ("version", VERSION),
        ("advisory", ADVISORY),
    ):
        if not form.fullmatch(entry[key]):
            raise ListError(f"{where}: {key} {entry[key]!r} is not one")
    if not 10 <= len(entry["reason"].strip()) <= 300:
        raise ListError(f"{where}: reason must be 10 to 300 characters")
    if entry.get("until_fixed") is False:
        raise ListError(f"{where}: leave until_fixed out, or true")


def locked(text: str) -> set[tuple[str, str]]:
    """Returns each (name, version) that the text of a uv.lock holds."""
    packages = tomllib.loads(text).get("package", [])
    return {(p["name"], p["version"]) for p in packages if "version" in p}


def flags(
    entries: list[dict[str, Any]],
    lock: set[tuple[str, str]],
    today: datetime.date,
) -> list[str]:
    """Returns the arguments for `uv audit` that ignore the entries.

    Args:
        entries: The checked entries (read()).
        lock: The packages of uv.lock (locked()).
        today: The day of the run, UTC.

    Returns:
        `--ignore` or `--ignore-until-fixed`, then the advisory, for each
        entry, in their order.

    Raises:
        ListError: An entry's day to look again has passed or is more than
            MAX_DAYS ahead, or uv.lock does not hold its version.
    """
    out = []
    for entry in entries:
        what = f"{entry['package']} {entry['version']} {entry['advisory']}"
        day = entry["look_again"]
        if day < today:
            raise ListError(
                f"{what}: the day to look again, {day}, has passed. Look "
                "at the advisory: take the entry out of "
                ".github/audit-ignores.toml, or give it a new reason and "
                "day"
            )
        if (day - today).days > MAX_DAYS:
            raise ListError(
                f"{what}: look_again {day} is more than {MAX_DAYS} days ahead"
            )
        if (entry["package"], entry["version"]) not in lock:
            raise ListError(
                f"{what}: uv.lock does not hold this version any more. "
                "Take the entry out of .github/audit-ignores.toml"
            )
        flag = "--ignore-until-fixed" if "until_fixed" in entry else "--ignore"
        out += [flag, entry["advisory"]]
    return out


def main() -> int:
    """Prints the flags on one line; on a fault, the reason to stderr."""
    today = datetime.datetime.now(datetime.UTC).date()
    try:
        entries = read(LIST.read_text(encoding="utf-8"))
        lock = locked(LOCK.read_text(encoding="utf-8"))
        sys.stdout.write(" ".join(flags(entries, lock, today)) + "\n")
    except ListError as err:
        sys.stderr.write(f"audit-ignores.toml: {err}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
