"""A worker blocked inside a task loses its parent (#504)."""

import multiprocessing
import os

import pytest

from msoaxon import process_pool


def _blocked(channel):
    channel.send("ready")
    try:
        channel.recv()
    except EOFError:
        # The test closed its end on failure. Leave no orphan behind.
        os._exit(1)


def _owner(method, channel, control):
    multiprocessing.set_start_method(method, force=True)
    with process_pool(1) as pool:
        pool.submit(_blocked, channel)
        control.recv()
        os._exit(0)


@pytest.mark.parametrize(
    "method",
    [
        m
        for m in ("spawn", "forkserver")
        if m in multiprocessing.get_all_start_methods()
    ],
)
def test_worker_exits_when_owner_dies(method):
    ctx = multiprocessing.get_context("spawn")
    with_parent, control = ctx.Pipe()
    reader, channel = ctx.Pipe()
    owner = ctx.Process(target=_owner, args=(method, channel, control))
    owner.start()
    channel.close()
    control.close()
    with reader, with_parent:
        assert reader.poll(30)
        assert reader.recv() == "ready"
        with_parent.send("exit")
        owner.join(30)
        assert owner.exitcode == 0
        # EOF proves the worker left without a result or a shutdown call.
        assert reader.poll(10)
        with pytest.raises(EOFError):
            reader.recv()
