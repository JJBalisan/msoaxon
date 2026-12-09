"""Python port of the 2-compartment vs 45-compartment MSO axon comparison.

The models live in msoaxon.multi and msoaxon.two (named after the
model="multi" / "two" switch the analysis functions use); the package
re-exports their entry points, mso_axon and two_cpt, and DriftWarning, the
warning the models' Rust right-hand sides (mode="fast") issue on first use,
and UnstableRestWarning, the warning multi.membrane(rebalance_rest=True) and
two_cpt issue when the rest is unstable (silence either with
warnings.simplefilter("ignore", msoaxon.<name>)).
It also re-exports process_pool and map_tasks, the worker-pool helpers the
analysis scripts share, and the initiation-site readout (msoaxon.initiation):
find_spikes, group_fractions, sustained_input, their new names
(spike_sites, site_fractions, initiation_fractions) and their result types,
and the new API's model objects, Multi and Two (msoaxon.models), and run,
one model run (msoaxon._dispatch.run).
"""

import importlib.metadata

# the package's public API: re-exported names, so `msoaxon.mso_axon` works
from msoaxon._dispatch import run
from msoaxon._fast import DriftWarning
from msoaxon._parallel import map_tasks, process_pool
from msoaxon.initiation import (
    Fractions,
    Spike,
    find_spikes,
    group_fractions,
    initiation_fractions,
    site_fractions,
    spike_sites,
    sustained_input,
)
from msoaxon.models import Multi, Two
from msoaxon.multi import UnstableRestWarning, mso_axon
from msoaxon.synaptic import Event, SynParams
from msoaxon.two import two_cpt

__version__ = importlib.metadata.version("msoaxon")

__all__ = [
    "DriftWarning",
    "Event",
    "Fractions",
    "Multi",
    "Spike",
    "SynParams",
    "Two",
    "UnstableRestWarning",
    "__version__",
    "find_spikes",
    "group_fractions",
    "initiation_fractions",
    "map_tasks",
    "mso_axon",
    "process_pool",
    "run",
    "site_fractions",
    "spike_sites",
    "sustained_input",
    "two_cpt",
]
