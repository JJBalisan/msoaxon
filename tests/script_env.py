"""The environment in which the tests run the analysis scripts."""

import os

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


def script_env() -> dict[str, str]:
    """Returns the whole environment for a script's process.

    It is built from scratch, so that nothing set in the caller's shell (say
    MSOAXON_MODE or PYTHONPATH) changes what a script computes: figures go to
    files, and no other program is found on the PATH. Only LIMITS pass.
    """
    limits = {k: os.environ[k] for k in LIMITS if k in os.environ}
    return {"MPLBACKEND": "Agg", "PATH": "", **limits}
