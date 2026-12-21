"""No default code path imports scipy.integrate (#28, exit condition 4).

docs/design/rust-port.md, section 6. Only mode="exact" and "fast" need
scipy's solver, and _solve._segment imports it when one of them first runs.
Without the extension the default is "exact", so there only the import of
msoaxon can be checked.

Each check is a process of its own in which importing scipy.integrate fails,
so an import that comes back is named in the traceback.
"""

import subprocess
import sys

import pytest
import script_env

from msoaxon import _fast

IMPORTS = """
import importlib, pkgutil, sys
sys.modules["scipy.integrate"] = None  # importing it raises from here on
import msoaxon
for m in pkgutil.iter_modules(msoaxon.__path__):
    importlib.import_module(f"msoaxon.{m.name}")
"""

# every kind of run and search, in both models, as coarse as they go:
# a train of 5 ms, as its search takes about 35 runs (#305)
DEFAULT_PATHS = """
import numpy as np
from msoaxon import (
    Multi, SynParams, Two, coincidence as co, initiation, measure,
    resonance, somatic, synaptic, threshold,
)

PAIR = synaptic.PairSource()
EPSGS = SynParams(events=(synaptic.Event(5.0, 1, 100.0),))
SEARCH = {"rel_tol": 1e-2}
REBALANCED = Multi(v0=-58.0, membrane={"rebalance_rest": True})
for cell in (Multi(), Two(), REBALANCED):
    msoaxon.run(cell, "step", 5.0, 10.0, 4000.0, 12.0)
    msoaxon.run(cell, "Events", 0.0, 12.0, 1.0, 12.0, syn=EPSGS)
    co.coincident_threshold(cell, 0.1, **SEARCH)
    co.coincidence_window(cell, 0.1, delay_tol=1e-2, **SEARCH)
    co.axon_spike_height(cell)
    somatic.rheobase_current(cell, **SEARCH)
    somatic.ap_amplitude(cell, 8000.0)
    measure.passive_response(cell)
    resonance.soma_impedance(cell, 350.0)
    resonance.sine_threshold_current(cell, 350.0, dur=5.0, **SEARCH)
    resonance.epsg_train_threshold_conductance(cell, 400.0, dur=5.0, **SEARCH)
co.lowest_threshold(Two(), events=PAIR, delay_tol=0.05, **SEARCH)
co.coincidence_window_edges(Two(), 0.1, events=PAIR, delay_tol=0.05)
co.spike_probability(Two(), [0.0], 60.0, n_trials=4, workers=1)
co.calibrated_gna2(60.0, Two())
initiation.initiation_fractions(Multi(), t_end=30.0)
threshold.halving_threshold("EPSGpair", 1, 3, 10.0, 300.0, workers=1)
assert msoaxon._fast.effective(None) == "native"
"""


def run(code: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=script_env.script_env(),  # no MSOAXON_MODE: the default mode
        check=False,
    )


def test_importing_msoaxon_does_not_import_scipy_integrate():
    r = run(IMPORTS)
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(
    not _fast.available(), reason='without the extension the default is "exact"'
)
def test_no_default_path_imports_scipy_integrate():
    r = run(IMPORTS + DEFAULT_PATHS)
    assert r.returncode == 0, r.stderr


def test_the_check_sees_the_import():
    """The same process fails in exact mode, at the solver's import."""
    args = '"step", 5, 10, 100, 3, "active-full", 12, -68, 1, mode="exact"'
    r = run(IMPORTS + f"msoaxon.two_cpt({args})")
    assert r.returncode != 0
    assert "_segment" in r.stderr and "scipy.integrate" in r.stderr
