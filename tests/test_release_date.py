"""A release's dates are the day of its tag, as wheels.yml asks (#341)."""

import datetime
import functools
import importlib.util
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.repository(".github")
ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github/release_date.py"

CHANGELOG = """# Changelog

## 2.0.0 (31 Jan 2027)

- A change.

## 2.0.0rc1 (28 Dec 2026)

## 1.14.0 (21 Dec 2026)
"""
CANDIDATE = CHANGELOG.partition("## 2.0.0 (31 Jan 2027)\n")[2]
CITATION = "cff-version: 1.2.0\nversion: 2.0.0\ndate-released: 2027-01-31\n"
OLD = "cff-version: 1.2.0\nversion: 1.14.0\ndate-released: 2026-12-21\n"


@functools.cache
def load():
    """The script as a module. The source package has no .github: there the
    marker skips the tests, but only after this file is imported."""
    spec = importlib.util.spec_from_file_location("release_date", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fault(tag, day, changelog=CHANGELOG, citation=CITATION):
    with pytest.raises(load().DateError) as e:
        load().check(tag, day, changelog, citation)
    return str(e.value)


def test_a_release_dated_the_day_of_its_tag_passes():
    load().check("v2.0.0", "2027-01-31", CHANGELOG, CITATION)
    # GitHub's time of the tag: its day counts
    load().check("v2.0.0", "2027-01-31T23:59:59Z", CHANGELOG, CITATION)


@pytest.mark.parametrize(
    ("time", "day"),
    [
        ("2027-01-31T00:30:00+02:00", "2027-01-30"),
        ("2027-01-31T23:30:00-05:00", "2027-02-01"),
        ("2027-02-01T00:30:00+02:00", None),
        ("2027-01-30T23:30:00-05:00", None),
    ],
)
def test_a_time_with_an_offset_counts_by_its_day_in_utc(time, day):
    if day is None:
        load().check("v2.0.0", time, CHANGELOG, CITATION)
    else:
        assert fault("v2.0.0", time).endswith(f"the tag was made {day}")


@pytest.mark.parametrize("day", ["2027-01-30", "2027-02-01", "2026-01-31"])
def test_a_heading_of_another_day_fails(day):
    assert fault("v2.0.0", day) == (
        f"CHANGELOG.md dates 2.0.0 2027-01-31, the tag was made {day}"
    )


def test_a_release_candidate_is_checked_and_needs_no_citation():
    # CITATION.cff still names the last final release
    load().check("v2.0.0rc1", "2026-12-28", CANDIDATE, OLD)
    # the fault of 2.0.0rc1: a heading dated before the tag
    assert fault("v2.0.0rc1", "2026-12-29", CANDIDATE, OLD) == (
        "CHANGELOG.md dates 2.0.0rc1 2026-12-28, the tag was made 2026-12-29"
    )


def test_the_newest_heading_must_be_the_tags():
    assert fault("v2.0.0rc1", "2026-12-28") == (
        "CHANGELOG.md's newest release is 2.0.0, the tag is v2.0.0rc1"
    )
    assert fault("v2.0.1", "2027-01-31") == (
        "CHANGELOG.md's newest release is 2.0.0, the tag is v2.0.1"
    )


@pytest.mark.parametrize(
    ("citation", "line"),
    [
        (OLD, "version: 2.0.0"),
        (CITATION.replace("01-31", "01-30"), "date-released: 2027-01-31"),
        (CITATION.replace("version: 2.0.0", "version: 2.0.0rc1"), "version"),
        ("", "version: 2.0.0"),
    ],
)
def test_a_final_release_needs_the_citation_to_agree(citation, line):
    assert line in fault("v2.0.0", "2027-01-31", citation=citation)


@pytest.mark.parametrize(
    ("tag", "day", "changelog", "says"),
    [
        ("2.0.0", "2027-01-31", CHANGELOG, "is no tag"),
        ("v2.0", "2027-01-31", CHANGELOG, "is no tag"),
        ("v2.0.0.dev1", "2027-01-31", CHANGELOG, "is no tag"),
        ("v2.0.0", "", CHANGELOG, "is no day"),
        ("v2.0.0", "null", CHANGELOG, "is no day"),
        ("v2.0.0", "31 Jan 2027", CHANGELOG, "is no day"),
        ("v2.0.0", "2027-01-31garbage", CHANGELOG, "is no day"),
        ("v2.0.0", "2027-01-31\n", CHANGELOG, "is no day"),
        ("v2.0.0", "2027-01-31T99:99:99Z", CHANGELOG, "is no day"),
        ("v2.0.0", "2027-01-31T09:00:00", CHANGELOG, "is no day"),  # no zone
        ("v2.0.0", "2027-02-30", CHANGELOG, "is no day"),
        ("v2.0.0", "20270131", CHANGELOG, "is no day"),
        ("v2.0.0", "0001-01-01T00:00:00+02:00", CHANGELOG, "is no day"),
        ("v2.0.0", "2027-01-31", "# Changelog\n", "has no heading"),
        ("v2.0.0", "2027-01-31", "## 2.0.0 (soon)\n", "is no day"),
        ("v2.0.0", "2027-01-31", "## 2.0.0 (31 January 2027)\n", "is no day"),
    ],
)
def test_what_cannot_be_read_fails(tag, day, changelog, says):
    assert says in fault(tag, day, changelog)


def run(folder, *args):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *args],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_script_reads_the_files_of_its_directory(tmp_path):
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    (tmp_path / "CITATION.cff").write_text(CITATION, encoding="utf-8")
    r = run(tmp_path, "v2.0.0", "2027-01-31T09:00:00Z")
    assert (r.returncode, r.stderr) == (0, "")
    r = run(tmp_path, "v2.0.0", "2027-02-01T00:00:01Z")
    assert r.returncode == 1 and r.stdout == ""
    assert r.stderr == (
        "release_date.py: CHANGELOG.md dates 2.0.0 2027-01-31, "
        "the tag was made 2027-02-01\n"
    )
    assert run(tmp_path, "v2.0.0").returncode == 2
    (tmp_path / "CITATION.cff").unlink()
    assert run(tmp_path, "v2.0.0", "2027-01-31").returncode == 1


def test_every_release_heading_of_the_changelog_can_be_read():
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    found = load().HEADING.findall(text)
    # the first releases were not tagged and have a month only
    dated = [(v, d) for v, d in found if "untagged" not in d]
    assert len(dated) > 10 and dated[0] == found[0]
    days = [datetime.datetime.strptime(d, "%d %b %Y").date() for _, d in dated]
    assert days == sorted(days, reverse=True)  # the newest first
    assert load().heading(text) == (found[0][0], days[0])


def test_post_release_is_not_a_release_tag():
    assert "is no tag" in fault("v2.0.0.post1", "2027-01-31")
