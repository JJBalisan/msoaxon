"""A damaged manifest of a saved batch part (review f21b of next/2.1).

A manifest whose digest fits but whose fields are not as batch_part
writes them is damaged: the error is the ValueError that names the file,
never a raw KeyError or TypeError, and never a loop without an end.
"""

import json
import subprocess
import sys

import pytest

import msoaxon
from msoaxon import Two, _parts


def value(cell):
    return cell.v0


CELLS = [Two(v0=-60.0 - i) for i in range(5)]
ABSENT = object()


def saved(folder, change, parts=(0,)):
    """A finished batch of two parts, then the manifests of `parts` changed."""
    rows = [msoaxon.batch_part(value, CELLS, folder, j, 2) for j in (0, 1)]
    for k in parts:
        path = folder / f"{k}.json"
        body = change(path.read_bytes().partition(b"\n")[2])
        path.write_bytes(_parts._sha(body).encode() + b"\n" + body)
    return rows


def field(name, new):
    def change(body):
        says = json.loads(body)
        if new is ABSENT:
            del says[name]
        else:
            says[name] = new
        return _parts._json(says)

    return change


def whole(text):
    return lambda body: text


DAMAGE = {
    "no json": whole(b"{not json"),
    "a list": whole(b"[]"),
    "null": whole(b"null"),
    "a number": whole(b"1"),
    "not utf-8": whole(b'{"format": "\xff"}'),
    "too deep": whole(b"[" * 100_000),
    "no format": field("format", ABSENT),
    "format true": field("format", True),
    "format 1.0": field("format", 1.0),
    "format 2": field("format", 2),
    "no part": field("part", ABSENT),
    "part false": field("part", False),
    "part 0.0": field("part", 0.0),
    "part 1": field("part", 1),
    "no count": field("count", ABSENT),
    "count text": field("count", "2"),
    "count 2.0": field("count", 2.0),
    "count 0": field("count", 0),
    "count too large": field("count", 2**32 + 1),
    "no rows": field("rows", ABSENT),
    "rows text": field("rows", "5"),
    "rows 5.0": field("rows", 5.0),
    "rows true": field("rows", True),
    "rows null": field("rows", None),
    "rows -5": field("rows", -5),
    "no shapes": field("shapes", ABSENT),
    "shapes 123": field("shapes", 123),
    "shapes a list": field("shapes", []),
    "a shape that is none": field("shapes", {"a": ["Morphology", []]}),
    "a shape of no kind": field("shapes", {"a": ["nothing", 1]}),
    "a shape cut off": field("shapes", {"a": ["float", "00"]}),
    "a shape of a float": field("shapes", {"a": 1.5}),
    "no version": field("version", ABSENT),
    "no cells": field("cells", ABSENT),
    "no quantity": field("quantity", ABSENT),
    "no arguments": field("arguments", ABSENT),
    "no package": field("package", ABSENT),
    "no python": field("python", ABSENT),
    "version 2": field("version", 2),
    "version a list": field("version", ["2.1.0"]),
}


@pytest.mark.parametrize("damage", DAMAGE)
def test_join_batch_names_a_manifest_with_wrong_fields(tmp_path, damage):
    saved(tmp_path, DAMAGE[damage])
    with pytest.raises(ValueError, match="0.json is damaged"):
        msoaxon.join_batch(tmp_path)


@pytest.mark.parametrize("damage", DAMAGE)
def test_batch_part_names_a_manifest_with_wrong_fields(tmp_path, damage):
    saved(tmp_path, DAMAGE[damage])
    with pytest.raises(ValueError, match="0.json is damaged"):
        msoaxon.batch_part(value, CELLS, tmp_path, 0, 2)


def test_the_second_manifest_is_checked_as_the_first(tmp_path):
    saved(tmp_path, field("rows", -5), parts=[1])
    with pytest.raises(ValueError, match="1.json is damaged"):
        msoaxon.join_batch(tmp_path)


JOIN = (
    "import sys, msoaxon\n"
    "try:\n"
    "    msoaxon.join_batch(sys.argv[1])\n"
    "except ValueError as e:\n"
    "    print('ValueError:', e)\n"
)


def test_manifests_with_far_too_many_rows_end_the_join_at_once(tmp_path):
    # range(10**12) was walked row by row: hours. The fields are of the
    # right kind, so the answer is that rows are missing. The journals
    # are sealed with the old manifests, so they go: two parts just begun
    saved(tmp_path, field("rows", 10**12), parts=[0, 1])
    for journal in tmp_path.glob("*.rows"):
        journal.unlink()
    done = subprocess.run(
        [sys.executable, "-c", JOIN, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert "2 of 2 parts" in done.stdout, done.stderr
    assert "not finished: 0, 1." in done.stdout


def test_a_part_whose_last_row_was_cut_off_is_not_finished(tmp_path):
    saved(tmp_path, lambda body: body)
    (journal,) = tmp_path.glob("1-*.rows")
    journal.write_bytes(journal.read_bytes()[:-1])
    with pytest.raises(ValueError, match="1 of 2 parts .* not finished: 1. "):
        msoaxon.join_batch(tmp_path)


def test_a_good_folder_is_read_as_before(tmp_path):
    rows = saved(tmp_path, lambda body: body)
    assert msoaxon.join_batch(tmp_path) == msoaxon.batch(
        value, CELLS, workers=1
    )
    assert msoaxon.batch_part(value, CELLS, tmp_path, 0, 2) == rows[0]


@pytest.mark.parametrize("n", [1, 2, 3, 7])
@pytest.mark.parametrize("rows", [0, 1, 6, 7, 20, 50])
def test_the_share_of_a_part_is_the_number_of_its_rows(n, rows):
    for k in range(n):
        own = sum(_parts._part_of(i, n) == k for i in range(rows))
        assert _parts._share(k, n, rows) == own
