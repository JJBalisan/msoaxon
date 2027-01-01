"""The environment in which the tests run the analysis scripts."""

import atexit
import functools
import os
import shutil
import tempfile

# Passed on from the caller when set: how many threads each process may start,
# and how many CPUs Python reports, which is the default size of a script's
# worker pool (read by Python 3.13 and later only). Without the first, every
# worker reserves memory for one BLAS thread per CPU.
LIMITS = (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "PYTHON_CPU_COUNT",
)


def _delete(folder: str, maker: int) -> None:
    """Deletes the folder, if this is the process that made it."""
    if os.getpid() == maker:
        shutil.rmtree(folder, ignore_errors=True)


@functools.cache
def _matplotlib_folder() -> str:
    """Returns this process's folder for matplotlib, deleted when it ends.

    Not a TemporaryDirectory: a forked child has a copy of that object, and
    deletes the folder when it drops the copy (#549).
    """
    folder = tempfile.mkdtemp(prefix="msoaxon-mpl-")
    atexit.register(_delete, folder, os.getpid())
    return folder


def script_env() -> dict[str, str]:
    """Returns the whole environment for a script's process.

    It is built from scratch, so that nothing set in the caller's shell (say
    MSOAXON_MODE or PYTHONPATH) changes what a script computes: figures go to
    files, and no other program is found on the PATH. Only LIMITS pass.

    MPLCONFIGDIR is an empty temporary folder: there is no home folder here,
    and matplotlib 3.9 on Windows stops without one (#549).
    """
    limits = {k: os.environ[k] for k in LIMITS if k in os.environ}
    return {
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": _matplotlib_folder(),
        "PATH": "",
        **limits,
    }
