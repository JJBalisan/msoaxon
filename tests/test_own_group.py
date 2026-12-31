"""tests/own_group.py ends what a script started, too (#490)."""

import os
import select
import subprocess
import sys

import own_group
import pytest

# The child, not the script, tells its process id. Both hold the pipe open.
FORKS = """
import os
import sys
import time

if not os.fork():
    os.write(int(sys.argv[1]), b"%d" % os.getpid())
time.sleep(600)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot fork")
def test_a_forked_child_ends_with_the_script_when_time_is_up():
    for timeout in (1, 5, 60):  # s: more if the child had not started yet
        read, write = os.pipe()
        with open(read, "rb", buffering=0) as pipe:
            try:
                with pytest.raises(subprocess.TimeoutExpired):
                    own_group.run(
                        [sys.executable, "-c", FORKS, str(write)],
                        timeout=timeout,
                        pass_fds=[write],
                    )
            finally:
                os.close(write)
            if not select.select([pipe], [], [], 10)[0]:
                pytest.fail("a process lives on, and it is not the child")
            pid = pipe.read(100)
            if not pid:
                continue
            # the end of the pipe: no process holds it any more
            ended = select.select([pipe], [], [], 10)[0]
            if not ended:
                os.kill(int(pid), 9)
            assert ended, "the forked child lives on"
            assert pipe.read(100) == b""
            return
    pytest.fail("the child never started")


def test_what_ends_in_time_gives_its_output():
    code = "import sys; print('out'); print('err', file=sys.stderr); exit(3)"
    done = own_group.run([sys.executable, "-c", code], timeout=300)
    assert (done.returncode, done.stdout, done.stderr) == (3, "out\n", "err\n")
