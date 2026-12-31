"""Runs a script for a test, and ends all it started when time is up.

subprocess.run() ends only the script itself then: a child that it forked,
or a fork server and its workers, lived on (#490).
"""

import contextlib
import os
import signal
import subprocess
import sys


def run(args, timeout, **kw):
    """Returns subprocess.run(args), its output captured as text.

    The script gets a process group of its own, which is ended if the time
    is up or the test is interrupted. On Windows, where nothing forks, only
    the script is.

    Raises:
        subprocess.TimeoutExpired: After `timeout` seconds.
    """
    with subprocess.Popen(
        args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=sys.platform != "win32",
        **kw,
    ) as script:
        try:
            out, err = script.communicate(timeout=timeout)
        except BaseException:
            if sys.platform == "win32":
                script.kill()
            else:
                # refused if all of it has just ended (on macOS: not allowed)
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(script.pid, signal.SIGKILL)
            raise
    return subprocess.CompletedProcess(args, script.returncode, out, err)
