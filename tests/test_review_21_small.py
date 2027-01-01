"""Small points of the review f21b of next/2.1.

The limit on the number of parts is in its error, a pattern in the cells
is spread over the parts, the Dask command of scripts/cluster_sweep.py
asks for tasks that are not pure, and its join says what it ignores.
"""

import sys
import types
from concurrent import futures

import pytest

import msoaxon
from msoaxon import Two, _parts

pytestmark = pytest.mark.repository("scripts/")


def value(cell):
    return cell.v0


def test_too_many_parts_are_refused_with_the_limit(tmp_path):
    cells = [Two()]
    with pytest.raises(ValueError, match=r"n <= 2\*\*32, got 0 of 4294967297"):
        msoaxon.batch_part(value, cells, tmp_path / "sweep", 0, 2**32 + 1)
    assert not (tmp_path / "sweep").exists()


def test_a_pattern_of_n_cells_in_turn_is_spread_over_the_parts(tmp_path):
    # cells that alternate, as the two KLT values of cluster_sweep.py do:
    # with row % n each part would get one kind only
    cells = [Two(v0=-60.0 if i % 2 else -70.0) for i in range(8)]
    for k in (0, 1):
        rows = msoaxon.batch_part(value, cells, tmp_path, k, 2, workers=1)
        assert sorted(row["value"] for row in rows) == [-70.0] * 2 + [-60.0] * 2


def test_the_parts_turn_by_one_after_each_n_rows():
    assert [_parts._part_of(i, 3) for i in range(9)] == [
        0,
        1,
        2,
        1,
        2,
        0,
        2,
        0,
        1,
    ]
    assert [_parts._part_of(i, 1) for i in range(3)] == [0, 0, 0]


class Client:
    """Stands for distributed.Client: threads, and what it was asked."""

    asked: list = []

    def __init__(self, **where):
        self.asked.append(("Client", where))

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.pool.shutdown()

    def get_executor(self, **how):
        self.asked.append(("get_executor", how))
        self.pool = futures.ThreadPoolExecutor(2)
        return self.pool


@pytest.fixture
def script(load_script, monkeypatch):
    """scripts/cluster_sweep.py with a quick sweep of two cells a length."""
    script = load_script("cluster_sweep")
    monkeypatch.setattr(script, "QUANTITY", value)
    monkeypatch.setattr(
        script,
        "cells",
        lambda lengths: [Two(v0=-60.0 - i) for i in range(2 * lengths)],
    )
    return script


def test_the_dask_command_asks_for_tasks_that_are_not_pure(
    script, tmp_path, monkeypatch, capsys
):
    # Dask computes equal pure calls once: equal cells with a random
    # quantity would share one draw. No Dask is needed to see the call
    dask = types.ModuleType("dask")
    dask.distributed = types.ModuleType("dask.distributed")
    dask.distributed.Client = Client
    monkeypatch.setitem(sys.modules, "dask", dask)
    monkeypatch.setitem(sys.modules, "dask.distributed", dask.distributed)
    monkeypatch.setattr(Client, "asked", [])
    script.main(["dask", "--folder", str(tmp_path / "sweep"), "--lengths", "3"])
    assert Client.asked[1] == ("get_executor", {"pure": False})
    assert capsys.readouterr().out == "6 rows, 0 with an error\n"


def test_join_reads_the_folder_and_says_that_it_ignores_the_rest(
    script, tmp_path, capsys
):
    folder = ["--folder", str(tmp_path / "sweep")]
    script.main(["part", "0", "1", *folder, "--lengths", "3", "--workers", "1"])
    capsys.readouterr()
    script.main(["join", *folder, "--lengths", "9", "--workers", "5"])
    assert capsys.readouterr().out == "6 rows, 0 with an error\n"
    assert "join ignores --lengths and --workers" in " ".join(
        script.__doc__.split()
    )
    with pytest.raises(SystemExit):
        script.main(["join", "--help"])
    assert "ignores --lengths and --workers" in " ".join(
        capsys.readouterr().out.split()
    )


def test_the_deposit_says_where_the_orcid_id_is(load_script):
    said = " ".join(load_script("neuroml_deposit").__doc__.split())
    assert "nowhere else" not in said
    assert "also in the package's own CITATION.cff" in said
