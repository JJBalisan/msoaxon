"""A signal handler's error is no row of a batch (review f21b of next/2.1).

An error that a signal handler raises while a row runs is the caller's: it
stops the batch, and batch_part saves nothing for that row. An error that
the quantity itself raises is still the row's text: batch's contract.
"""

import os
import signal
import threading
from concurrent import futures

import pytest

import msoaxon
from msoaxon import Two

SIGNAL = "MSOAXON_TEST_RAISE_SIGINT"


class StopError(Exception):
    """What the test's handler raises: no KeyboardInterrupt."""


def _stop(signum, frame):  # noqa: ARG001
    raise StopError("time limit reached")


def interrupted(cell):
    """A quantity during which a signal arrives, while SIGNAL is set."""
    if os.environ.get(SIGNAL):
        signal.raise_signal(signal.SIGINT)
    return cell.v0


def fails(cell):
    """A quantity that raises an error of its own for one cell."""
    if cell.v0 == -60.0:
        raise RuntimeError("the quantity's own")
    return cell.v0


CELLS = [Two(v0=-60.0), Two(v0=-61.0), Two(v0=-62.0)]
OWN = "RuntimeError: the quantity's own"


@pytest.fixture
def handler(monkeypatch):
    """A SIGINT handler that raises StopError, and the signal in each row."""
    old = signal.signal(signal.SIGINT, _stop)
    monkeypatch.setenv(SIGNAL, "1")
    try:
        yield monkeypatch
    finally:
        signal.signal(signal.SIGINT, old)


@pytest.mark.parametrize(
    ("cells", "workers"), [(CELLS, 1), (CELLS[:1], 2), (CELLS[:1], None)]
)
def test_a_handlers_error_ends_batch(cells, workers, handler):
    # one cell runs in this thread whatever `workers` is
    with pytest.raises(StopError, match="time limit reached"):
        msoaxon.batch(interrupted, cells, workers=workers)


@pytest.mark.parametrize(("count", "workers"), [(3, 1), (1, 2), (1, None)])
def test_a_handlers_error_is_not_saved_as_a_row(
    count, workers, handler, tmp_path
):
    cells = CELLS[:count]
    with pytest.raises(StopError, match="time limit reached"):
        msoaxon.batch_part(interrupted, cells, tmp_path, 0, 1, workers=workers)
    handler.delenv(SIGNAL)
    rows = msoaxon.batch_part(
        interrupted, cells, tmp_path, 0, 1, workers=workers
    )
    assert [row["error"] for row in rows] == [None] * count
    assert [row["value"] for row in rows] == [cell.v0 for cell in cells]
    assert msoaxon.join_batch(tmp_path) == rows


def test_one_row_left_of_a_part_is_not_saved_with_a_handlers_error(
    handler, tmp_path
):
    # two rows are saved; the third is then alone, and runs in this thread
    handler.delenv(SIGNAL)
    msoaxon.batch_part(interrupted, CELLS, tmp_path, 0, 3, workers=2)
    msoaxon.batch_part(interrupted, CELLS, tmp_path, 1, 3, workers=2)
    handler.setenv(SIGNAL, "1")
    with pytest.raises(StopError):
        msoaxon.batch_part(interrupted, CELLS, tmp_path, 2, 3, workers=2)
    handler.delenv(SIGNAL)
    msoaxon.batch_part(interrupted, CELLS, tmp_path, 2, 3, workers=2)
    assert [row["error"] for row in msoaxon.join_batch(tmp_path)] == [None] * 3


def _errors(rows):
    return [row["error"] for row in rows]


@pytest.mark.parametrize("workers", [1, 2])
def test_the_quantitys_own_error_is_still_the_rows_text(workers):
    rows = msoaxon.batch(fails, CELLS, workers=workers)
    assert _errors(rows) == [OWN, None, None]
    assert "value" not in rows[0]
    assert [row["value"] for row in rows[1:]] == [-61.0, -62.0]


def test_the_quantitys_own_error_is_the_rows_text_with_a_handler_set(handler):
    handler.delenv(SIGNAL)  # a handler is there, and no signal comes
    assert _errors(msoaxon.batch(fails, CELLS, workers=1)) == [OWN, None, None]
    assert _errors(msoaxon.batch(fails, CELLS[:1], workers=2)) == [OWN]


def test_the_quantitys_own_error_is_the_rows_text_in_a_thread():
    found = []
    thread = threading.Thread(
        target=lambda: found.append(msoaxon.batch(fails, CELLS, workers=1))
    )
    thread.start()
    thread.join(120)
    assert not thread.is_alive()
    assert _errors(found[0]) == [OWN, None, None]
    with futures.ThreadPoolExecutor(2) as pool:
        rows = msoaxon.batch(fails, CELLS, executor=pool)
    assert _errors(rows) == [OWN, None, None]


@pytest.mark.parametrize("workers", [1, 2])
def test_the_quantitys_own_error_is_saved_as_the_rows_text(workers, tmp_path):
    rows = msoaxon.batch_part(fails, CELLS, tmp_path, 0, 1, workers=workers)
    assert _errors(rows) == [OWN, None, None]
    assert msoaxon.join_batch(tmp_path) == rows


def test_the_own_error_of_the_one_row_left_is_saved(tmp_path):
    msoaxon.batch_part(fails, CELLS, tmp_path, 1, 3, workers=2)
    msoaxon.batch_part(fails, CELLS, tmp_path, 2, 3, workers=2)
    (row,) = msoaxon.batch_part(fails, CELLS, tmp_path, 0, 3, workers=2)
    assert row["error"] == OWN
    assert _errors(msoaxon.join_batch(tmp_path)) == [OWN, None, None]
