"""The ignored findings of the weekly audit end by themselves (#473).

`.github/audit_ignores.py` turns `.github/audit-ignores.toml` into the flags
for `uv audit`, and fails once an entry's day has passed or uv.lock has
another version.
"""

import datetime
import functools
import importlib.util
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.repository(".github/workflows")
ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".github" / "audit_ignores.py"

ONE = """
[[ignore]]
package = "pillow"
version = "13.0.0"
advisory = "GHSA-rr9w-vmjp-9cg9"
reason = "No repaired version exists."
look_again = 2027-01-31
"""
LOCK = {("pillow", "13.0.0"), ("numpy", "2.5.3")}
DAY = datetime.date(2027, 1, 31)


@functools.cache
def load():
    """The script as a module. The source package has no .github: there the
    marker skips the tests, but only after this file is imported."""
    spec = importlib.util.spec_from_file_location("audit_ignores", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_entry_gives_its_flag_up_to_its_day():
    entries = load().read(ONE)
    want = ["--ignore", "GHSA-rr9w-vmjp-9cg9"]
    assert load().flags(entries, LOCK, DAY) == want
    early = datetime.date(2026, 12, 25)
    assert load().flags(entries, LOCK, early) == want
    fixed = load().read(ONE + "until_fixed = true\n")
    assert load().flags(fixed, LOCK, DAY) == [
        "--ignore-until-fixed",
        "GHSA-rr9w-vmjp-9cg9",
    ]
    assert load().flags([], LOCK, DAY) == []


def test_the_day_after_it_fails():
    entries = load().read(ONE)
    late = DAY + datetime.timedelta(days=1)
    with pytest.raises(load().ListError, match="has passed") as e:
        load().flags(entries, LOCK, late)
    assert "pillow 13.0.0 GHSA-rr9w-vmjp-9cg9" in str(e.value)
    assert "2027-01-31" in str(e.value)


def test_a_day_far_ahead_fails():
    entries = load().read(ONE)
    today = DAY - datetime.timedelta(days=load().MAX_DAYS + 1)
    with pytest.raises(load().ListError, match="days ahead"):
        load().flags(entries, LOCK, today)
    near = DAY - datetime.timedelta(days=load().MAX_DAYS)
    assert load().flags(entries, LOCK, near)


def test_another_locked_version_fails():
    entries = load().read(ONE)
    with pytest.raises(load().ListError, match="does not hold"):
        load().flags(entries, {("pillow", "13.0.1")}, DAY)


@pytest.mark.parametrize(
    ("text", "says"),
    [
        (ONE.replace('advisory = "GHSA-rr9w-vmjp-9cg9"\n', ""), "lacks"),
        (ONE + 'because = "x"\n', "unknown keys"),
        (ONE + "until_fixed = false\n", "leave until_fixed out"),
        (ONE + 'until_fixed = "yes"\n', "must be a bool"),
        (ONE.replace("2027-01-31", '"2027-01-31"'), "must be a date"),
        (ONE.replace("2027-01-31", "2027-01-31T00:00:00"), "must be a date"),
        (ONE.replace("GHSA-rr9w-vmjp-9cg9", "pillow"), "is not one"),
        (ONE.replace("GHSA-rr9w-vmjp-9cg9", "GHSA-rr9w --no-dev"), "not one"),
        (ONE.replace('"13.0.0"', '"; rm"'), "is not one"),
        (ONE.replace('"pillow"', '"Pillow x"'), "is not one"),
        (ONE.replace("No repaired version exists.", "x"), "reason must be"),
        (ONE.replace("No repaired version exists.", " " * 10), "reason must"),
        (ONE.replace("No repaired version exists.", "x" + " " * 9), "reason"),
        (ONE + ONE, "listed twice"),
        (ONE + "\n[other]\na = 1\n", "unknown keys"),
        ("ignore = 3\n", "at most"),
        ("[[ignore]\n", "no TOML"),
    ],
)
def test_a_list_that_is_not_valid_is_refused(text, says):
    with pytest.raises(load().ListError, match=says):
        load().read(text)


def test_a_list_that_is_too_long_is_refused():
    with pytest.raises(load().ListError, match="bytes"):
        load().read(ONE + "#" * load().MAX_BYTES)


def test_too_many_entries_are_refused():
    many = "".join(
        ONE.replace("9cg9", f"{n:04d}".translate(str.maketrans("01", "cf")))
        for n in range(2222, 2222 + load().MAX_ENTRIES + 1)
    )
    with pytest.raises(load().ListError, match="at most"):
        load().read(many)


def test_the_lock_is_read():
    text = '[[package]]\nname = "a"\nversion = "1"\n[[package]]\nname = "b"\n'
    assert load().locked(text) == {("a", "1")}


def test_the_repositorys_list_is_valid_and_fits_the_lock():
    """Each entry names a version that uv.lock holds, and is dated."""
    entries = load().read(load().LIST.read_text("utf-8"))
    lock = load().locked(load().LOCK.read_text("utf-8"))
    first = min(e["look_again"] for e in entries)
    # on the earliest day to look again: every entry still holds
    found = load().flags(entries, lock, first)
    assert len(found) == 2 * len(entries)
    assert {e["package"] for e in entries} == {
        "docutils",
        "pillow",
        "soupsieve",
        "tables",
    }


def test_the_script_prints_one_line_or_fails(tmp_path):
    """As the workflow runs it; a passed day is exit 1 with the reason."""
    done = subprocess.run(
        [sys.executable, "-I", str(SCRIPT)],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    today = datetime.datetime.now(datetime.UTC).date()
    entries = load().read(load().LIST.read_text("utf-8"))
    if all(e["look_again"] >= today for e in entries):
        assert done.returncode == 0, done.stderr
        (line,) = done.stdout.splitlines()
        assert line.split() == load().flags(
            entries,
            load().locked(load().LOCK.read_text("utf-8")),
            today,
        )
    else:
        assert done.returncode == 1
        assert "has passed" in done.stderr
        assert done.stdout == ""
