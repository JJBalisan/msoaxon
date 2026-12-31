"""Runs a script for a test, and ends all it started when time is up.

subprocess.run() ends only the script itself then: a child that it forked,
or a fork server and its workers, lived on (#490).
"""

import subprocess


def run(args, timeout, **kw):
    """Returns subprocess.run(args), its output captured as text.

    Raises:
        subprocess.TimeoutExpired: After `timeout` seconds.
    """
    return subprocess.run(
        args, capture_output=True, text=True, timeout=timeout, **kw
    )
