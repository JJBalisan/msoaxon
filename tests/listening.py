"""Lists where a process and all it started listen, for a test (#346).

    python listening.py  # the caller's addresses, as a JSON list

Needs psutil, which Dask installs.
"""

import contextlib
import json
import os

import psutil


def addresses(pid):
    """Returns the IP addresses with a listening TCP socket, sorted.

    Of the process `pid` and of every process below it.
    """
    top = psutil.Process(pid)
    found = set()
    for process in [top, *top.children(recursive=True)]:
        with contextlib.suppress(psutil.NoSuchProcess):  # it has just ended
            for socket in process.net_connections("tcp"):
                if socket.status == psutil.CONN_LISTEN:
                    found.add(socket.laddr.ip)
    return sorted(found)


if __name__ == "__main__":
    print(json.dumps(addresses(os.getppid())))
