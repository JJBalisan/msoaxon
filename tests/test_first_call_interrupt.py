"""Ctrl-C while the Rust part loads NumPy's C interface (#585).

numpy's crate loads the interface at its first use in a process. For that it
runs one function of Python's, `numpy.lib.NumpyVersion`, and it panicked if
that raised. Each test puts a stand-in there that sends this process a real
SIGINT, once: the interrupt always arrives in that moment, whatever the speed
of the machine. The stand-in waits until msoaxon_core is loaded, as SciPy may
call the function too, before that. Each test runs in a Python of its own, as
the load is done once.
"""

import subprocess
import sys

INTERRUPT = """
import signal, sys
import numpy as np
import numpy.lib

real = numpy.lib.NumpyVersion
multiarray = sys.modules["numpy._core.multiarray"]


def interrupted(version):
    if "msoaxon_core" not in sys.modules:  # SciPy's call, on Python 3.11
        return real(version)
    numpy.lib.NumpyVersion = real
    signal.raise_signal(signal.SIGINT)
    return real(version)


def outcome(call):
    try:
        return call()
    except BaseException as e:  # a panic is no Exception
        return type(e).__name__


def loaded():
    return "_RUST_NUMPY_BORROW_CHECKING_API" in vars(multiarray)


signal.signal(signal.SIGINT, signal.default_int_handler)
numpy.lib.NumpyVersion = interrupted
"""

FIRST_CALL = """
import msoaxon_core

x = np.arange(4.0)
for _ in range(2):
    print(outcome(lambda: msoaxon_core.interp(x, x, 1.5)), loaded())
"""

IMPORT = """
def load():
    import msoaxon

    return "imported"


for _ in range(2):
    print(outcome(load), loaded())

import msoaxon

r = msoaxon.run(msoaxon.Two(), "step", 1.0, 2.0, 10.0, t_end=3.0)
print("ran to", r[0][-1])
"""


def _lines(code: str) -> list[str]:
    """The output lines of `code`, run after INTERRUPT in a new Python."""
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", INTERRUPT + code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.splitlines()


def test_ctrl_c_in_the_first_call_is_a_keyboard_interrupt():
    """Before: PanicException. The next call loads the interface."""
    assert _lines(FIRST_CALL) == ["KeyboardInterrupt False", "1.5 True"]


def test_ctrl_c_in_the_import_is_one_too_and_a_second_import_works():
    """`import msoaxon` loads the interface, so that no later call does.

    Before: the import loaded nothing, and the first run panicked.
    """
    assert _lines(IMPORT) == [
        "KeyboardInterrupt False",
        "imported True",
        "ran to 3.0",
    ]
