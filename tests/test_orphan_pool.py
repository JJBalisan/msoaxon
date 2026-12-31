"""A worker blocked inside a task loses its parent (#504)."""

import multiprocessing
import os
import socket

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


def _connected(address):
    # The worker's own connection: no other process ever holds this end. A
    # pipe sent with the task is copied in the owner for a moment, and a
    # child forked just then would keep the copy.
    with socket.create_connection(address) as line:
        line.recv(1)  # until the test closes its end


def _forking_owner(method, address, control, held):
    multiprocessing.set_start_method(method, force=True)
    with process_pool(1) as pool:
        pool.submit(_connected, address)
        # The worker's process exists now, and with it the pipe whose end it
        # waits for. A forked child has a copy of the owner's end.
        if os.fork() == 0:
            try:
                held.recv()
            finally:
                os._exit(0)
        control.recv()
        os._exit(0)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork here")
@pytest.mark.parametrize("method", ["spawn", "forkserver"])
def test_worker_exits_when_a_forked_child_outlives_the_owner(method):
    ctx = multiprocessing.get_context("spawn")
    with_parent, control = ctx.Pipe()
    holder, held = ctx.Pipe()
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(30)
        owner = ctx.Process(
            target=_forking_owner,
            args=(method, server.getsockname(), control, held),
        )
        owner.start()
        control.close()
        held.close()
        with with_parent, holder:
            line, _ = server.accept()
            with line:
                line.settimeout(30)
                with_parent.send("exit")
                # Without a time limit: with one, join() waits for a pipe
                # that the forked child holds too, and the dead owner keeps
                # its process id.
                owner.join()
                assert owner.exitcode == 0
                assert line.recv(1) == b""  # the worker has ended
                # The forked child still runs: only its exit closes its end.
                assert not holder.poll(0)
