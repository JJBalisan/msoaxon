"""Python port of the 2-compartment vs 45-compartment MSO axon comparison.

The models live in msoaxon.multi and msoaxon.two (named after the
model="multi" / "two" switch the analysis functions use); the package
re-exports their entry points, mso_axon and two_cpt,
and UnstableRestWarning, the warning multi.membrane(rebalance_rest=True) and
two_cpt issue when the rest is unstable, and ShortInputWarning, for a
synaptic input cut short by a left-out SynParams.t_end (silence any with
warnings.simplefilter("ignore", msoaxon.<name>)).
It also re-exports process_pool and map_tasks, the worker-pool helpers the
analysis scripts share, and the initiation-site readout (msoaxon.initiation):
find_spikes, group_fractions, sustained_input and their result types (their
new names stay in msoaxon.initiation), the new API's model objects, Multi
and Two (msoaxon.models), run, one model run (msoaxon._dispatch.run), and
batch, which computes one quantity over many cells.
"""

# the package's public API: re-exported names, so `msoaxon.mso_axon` works
from msoaxon._batch import batch
from msoaxon._common import ShortInputWarning
from msoaxon._dispatch import run
from msoaxon._parallel import map_tasks, process_pool
from msoaxon._version import __version__
from msoaxon.initiation import (
    Fractions,
    Spike,
    find_spikes,
    group_fractions,
    sustained_input,
)
from msoaxon.models import Multi, Two
from msoaxon.multi import UnstableRestWarning, mso_axon
from msoaxon.synaptic import Event, SynParams
from msoaxon.two import two_cpt

__all__ = [
    "Event",
    "Fractions",
    "Multi",
    "ShortInputWarning",
    "Spike",
    "SynParams",
    "Two",
    "UnstableRestWarning",
    "__version__",
    "batch",
    "find_spikes",
    "group_fractions",
    "map_tasks",
    "mso_axon",
    "process_pool",
    "run",
    "sustained_input",
    "two_cpt",
]


def __getattr__(name: str) -> object:
    """Says what became of DriftWarning, whose filter 1.x told users to add."""
    if name == "DriftWarning":
        raise AttributeError(
            "msoaxon.DriftWarning is gone: msoaxon 2.0.0 never issues it. "
            "Remove the warnings filter that names it"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
