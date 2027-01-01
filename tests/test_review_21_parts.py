"""Saved parts of a batch: first runs at once (review f21b of next/2.1).

Several first runs of one part may start at once. Each writes the
manifest as a draft and gives it the manifest's name only if none is
there yet. The manifest is whole or not there, and no draft is left.
"""

import errno
import os
import sys
import threading

import pytest

import msoaxon
from msoaxon import Multi, Two, _parts, multi


def value(cell):
    return cell.v0


def large():
    """Cells with a large manifest: reading it takes long enough to meet."""
    morph = multi.with_dendrites()
    return [Multi(morph=morph, v0=-68.0 - 0.1 * i) for i in range(4)]


def drafts(folder):
    return [name for name in os.listdir(folder) if name.endswith(".tmp")]


def test_200_first_runs_of_a_part_at_once_all_succeed(tmp_path):
    # 25 rounds of 8 at once. On Windows 15 to 40 of 200 failed with
    # PermissionError before: one replaced the manifest that another read
    cells, failed = large(), []
    for round_ in range(25):
        folder = tmp_path / str(round_)
        gate, rows = threading.Barrier(8), []

        def run(folder=folder, gate=gate, rows=rows):
            gate.wait(60)
            try:
                rows.append(
                    msoaxon.batch_part(value, cells, folder, 0, 1, workers=1)
                )
            except Exception as e:  # noqa: BLE001  (counted below)
                failed.append(f"{type(e).__name__}: {e}")

        threads = [threading.Thread(target=run) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(300)
        assert not any(thread.is_alive() for thread in threads)
        assert failed == []
        assert len(rows) == 8
        assert all(r == rows[0] for r in rows)
        assert drafts(folder) == []
        assert msoaxon.join_batch(folder) == rows[0]


def test_a_manifest_that_is_there_is_not_written_again(tmp_path):
    cells = [Two(v0=-60.0), Two(v0=-61.0)]
    msoaxon.batch_part(value, cells, tmp_path, 0, 1, workers=1)
    path = tmp_path / "0.json"
    before = path.read_bytes(), path.stat().st_mtime_ns
    asked = _parts._asked(value, 0, {})
    part, _ = _parts._described(asked, cells, tmp_path, 0, 1)
    assert part.publish().body == part.body
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert drafts(tmp_path) == []


def _manifest(folder, cells):
    part, _ = _parts._described(
        _parts._asked(value, 0, {}), cells, folder, 0, 1
    )
    return part


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_a_draft_takes_the_name_only_if_none_is_there(
    platform, tmp_path, monkeypatch
):
    if sys.platform != "win32" and platform == "win32":
        pytest.skip("os.rename refuses a name that is there on Windows only")
    monkeypatch.setattr(_parts.sys, "platform", platform)
    path = tmp_path / "0.json"
    for text in (b"first", b"second"):
        draft = tmp_path / ".draft.tmp"
        draft.write_bytes(text)
        _parts._place(draft, path)
        draft.unlink(missing_ok=True)
        assert path.read_bytes() == b"first"


def test_a_disk_without_hard_links_still_gets_its_manifest(
    tmp_path, monkeypatch
):
    # where the draft is linked (not Windows) and the disk has no links,
    # the draft replaces what is there, as before this change
    def no_link(*_, **__):
        raise OSError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(_parts.sys, "platform", "linux")
    monkeypatch.setattr(_parts.os, "link", no_link)
    cells = [Two(v0=-60.0), Two(v0=-61.0)]
    rows = msoaxon.batch_part(value, cells, tmp_path, 0, 1, workers=1)
    assert [row["value"] for row in rows] == [-60.0, -61.0]
    assert _manifest(tmp_path, cells).publish().body  # a second first run
    assert drafts(tmp_path) == []
    assert msoaxon.join_batch(tmp_path) == rows


def test_a_draft_is_removed_when_it_cannot_be_written(tmp_path, monkeypatch):
    def full(*_, **__):
        raise OSError(errno.ENOSPC, "No space left on device")

    part = _manifest(tmp_path, [Two()])
    for name in ("rename", "link", "replace"):
        monkeypatch.setattr(_parts.os, name, full)
    with pytest.raises(OSError, match="No space left"):
        part.publish()
    assert os.listdir(tmp_path) == []


class Denied:
    """A pathlib.Path.open that Windows refuses the first `times` times."""

    def __init__(self, times, monkeypatch):
        self.left, self.real = times, _parts.pathlib.Path.open
        self.naps = []

        def opened(path, *args, **kw):  # a function: it is given the path
            return self.open(path, *args, **kw)

        monkeypatch.setattr(_parts.pathlib.Path, "open", opened)
        monkeypatch.setattr(_parts.time, "sleep", self.naps.append)
        monkeypatch.setattr(_parts.sys, "platform", "win32")

    def open(self, path, *args, **kw):
        if self.left:
            self.left -= 1
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return self.real(path, *args, **kw)


def test_a_file_that_another_run_names_just_now_is_read_a_moment_later(
    tmp_path, monkeypatch
):
    # On Windows a file cannot be opened while another process gives it
    # its name: 2 of 200 first runs at once failed so, also after _place
    path = tmp_path / "0.json"
    path.write_bytes(b"whole")
    denied = Denied(3, monkeypatch)
    with _parts._open(path) as f:
        assert f.read() == b"whole"
    assert len(denied.naps) == 3


def test_a_file_that_stays_denied_is_an_error_after_a_second(
    tmp_path, monkeypatch
):
    path = tmp_path / "0.json"
    path.write_bytes(b"whole")
    denied = Denied(10**6, monkeypatch)
    with pytest.raises(PermissionError):
        _parts._open(path)
    assert 0.5 <= sum(denied.naps) <= 2.0  # s
