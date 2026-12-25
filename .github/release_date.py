"""Fail if a release's dates are not the day of its tag (#341).

    python3 -I .github/release_date.py TAG DAY

TAG is the release's tag, as in v2.0.0 or v2.0.0rc1, and DAY the day the tag
was made, as in 2027-01-31, or its time with a zone, as GitHub gives it:
2027-01-31T09:00:00Z. The day of a time is its day in UTC. Run in the
repository's directory. The newest release heading of CHANGELOG.md,
`## X.Y.Z (31 Jan 2027)`, must be TAG's version with DAY as its date. For a
final release, CITATION.cff must name that version and day too; it does not
name a pre-release (tests/test_citation.py).
"""

import datetime
import pathlib
import re
import sys

MAX_BYTES = 5_000_000  # of each file read; the changelog is far below it
HEADING = re.compile(r"^## (\d+\.\d+\.\d+\S*) \((.+)\)$", re.M)
FINAL = re.compile(r"\d+\.\d+\.\d+")
TAG = re.compile(r"v\d+\.\d+\.\d+((a|b|rc)\d+)?")
DAY = re.compile(r"\d{4}-\d\d-\d\d")
# a time without its zone has no known day in UTC
TIME = re.compile(DAY.pattern + r"T\d\d:\d\d:\d\d(Z|[+-]\d\d:\d\d)")


class DateError(ValueError):
    """A release whose dates do not agree, or that cannot be read."""


def _text(path: pathlib.Path) -> str:
    """Returns a file's text, if it is of a size a text file has."""
    if path.stat().st_size > MAX_BYTES:
        raise DateError(f"{path.name} is over {MAX_BYTES} bytes")
    return path.read_text(encoding="utf-8")


def heading(changelog: str) -> tuple[str, datetime.date]:
    """Returns the version and the day of the newest release heading."""
    found = HEADING.search(changelog)
    if not found:
        raise DateError("CHANGELOG.md has no heading `## X.Y.Z (day)`")
    version, day = found.groups()
    try:
        date = datetime.datetime.strptime(day, "%d %b %Y").date()
    except ValueError:
        raise DateError(
            f"CHANGELOG.md: `{day}` of {version} is no day as in 31 Jan 2027"
        ) from None
    return version, date


def utc_day(text: str) -> datetime.date:
    """Returns the day, in UTC, of a day or of a time with a zone."""
    try:
        if DAY.fullmatch(text):
            return datetime.date.fromisoformat(text)
        if TIME.fullmatch(text):
            time = datetime.datetime.fromisoformat(text)
            return time.astimezone(datetime.UTC).date()
    except (ValueError, OverflowError):
        pass  # the form of a day or time, and none that exists
    raise DateError(
        f"`{text}` is no day as in 2027-01-31, or 2027-01-31T09:00:00Z"
    )


def check(tag: str, day: str, changelog: str, citation: str) -> datetime.date:
    """Returns the tag's day; raises DateError if the files disagree."""
    if not TAG.fullmatch(tag):
        raise DateError(f"`{tag}` is no tag as in v2.0.0 or v2.0.0rc1")
    made = utc_day(day)
    version, date = heading(changelog)
    if version != tag[1:]:
        raise DateError(
            f"CHANGELOG.md's newest release is {version}, the tag is {tag}"
        )
    if date != made:
        raise DateError(
            f"CHANGELOG.md dates {version} {date}, the tag was made {made}"
        )
    if not FINAL.fullmatch(version):
        return made
    lines = citation.splitlines()
    for line in (f"version: {version}", f"date-released: {made}"):
        if line not in lines:
            raise DateError(f"CITATION.cff has no line `{line}`")
    return made


def main(argv: list[str] | None = None) -> int:
    """Checks the files of the current directory; returns 1 on a fault."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:  # noqa: PLR2004  (TAG and DAY)
        sys.stderr.write("usage: release_date.py TAG DAY\n")
        return 2
    tag, day = args
    try:
        made = check(
            tag,
            day,
            _text(pathlib.Path("CHANGELOG.md")),
            _text(pathlib.Path("CITATION.cff")),
        )
    except (DateError, OSError) as e:
        sys.stderr.write(f"release_date.py: {e}\n")
        return 1
    sys.stdout.write(f"{tag}: the changelog's date is the tag's day, {made}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
