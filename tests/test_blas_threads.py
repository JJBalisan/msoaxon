"""The noise table on one BLAS thread, as NumPy's own library counts (#604).

NumPy 2.6.0's Windows wheels name their OpenBLAS so that threadpoolctl 3.8.0
does not find it, and 3.1.0 finds that of no wheel of NumPy 2. The limit then
did nothing, without an error: a table took up to 50 times longer and had
other last digits. A test that sets and reads the count with threadpoolctl
cannot see that, so these ask the library itself.
"""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

CHILD = """
    import ctypes, hashlib, json, pathlib, sys, threading
    import numpy as np
    from threadpoolctl import threadpool_limits
    from msoaxon import synaptic

    home = pathlib.Path(np.__file__).parent
    getters = []
    for folder in (home.parent / "numpy.libs", home / ".dylibs"):
        for path in folder.glob("*openblas*"):
            library = ctypes.CDLL(str(path))
            getters += [
                getattr(library, name)
                for p in ("", "scipy_")
                for s in ("", "64_", "_64")
                if hasattr(library, name := f"{p}openblas_get_num_threads{s}")
            ][-1:]

    def counts():
        return [get() for get in getters]

    inside, real = [], np.convolve

    def convolve(*args):
        inside.append(counts())
        if sys.argv[1] == "fails":
            raise MemoryError
        return real(*args)

    def table():
        return synaptic._table.__wrapped__(150.0, 350.0, 1.0, 604)[1]

    np.convolve = convolve
    out = {"before": counts()}
    if sys.argv[1] == "fails":
        try:
            table()
        except MemoryError:
            pass
    elif sys.argv[1] == "in a thread":
        # a limit that this thread holds: threadpoolctl 3.8 then ignores
        # what any other thread asks for
        found = []
        with threadpool_limits(limits=2, user_api="blas"):
            out["before"] = counts()
            other = threading.Thread(target=lambda: found.append(table()))
            other.start()
            other.join()
            out["after"] = counts()
        out["table"] = hashlib.sha256(found[0].tobytes()).hexdigest()
    else:
        out["table"] = hashlib.sha256(table().tobytes()).hexdigest()
    out.setdefault("after", counts())
    print(json.dumps(out | {"inside": inside}))
"""


def child(how, threads):
    """What a process whose BLAS has this many threads found."""
    env = dict(os.environ)
    for name in ("OPENBLAS", "GOTO", "OMP"):
        env[f"{name}_NUM_THREADS"] = str(threads)
    done = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", textwrap.dedent(CHILD), how],
        check=True,
        timeout=300,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(done.stdout.splitlines()[-1])


@pytest.fixture(scope="module", autouse=True)
def _a_wheel_with_openblas():
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    if blas != "scipy-openblas":
        pytest.skip(f"not the OpenBLAS of a NumPy wheel: {blas}")


@pytest.mark.parametrize("how", ["alone", "in a thread", "fails"])
def test_a_table_runs_on_one_thread_of_numpys_library(how):
    out = child(how, 3)
    # none: a wheel keeps its library elsewhere, or named its functions anew,
    # and msoaxon.synaptic may not find it either
    assert len(out["before"]) == 1
    if out["before"][0] < 2:
        pytest.skip("one CPU only")
    assert out["inside"] and all(n == [1] for n in out["inside"])
    assert out["after"] == out["before"]


def test_a_table_has_the_same_bits_with_any_number_of_threads():
    one = child("alone", 1)["table"]
    assert child("alone", 3)["table"] == one
    assert child("in a thread", 3)["table"] == one
