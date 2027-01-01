"""Python port of the 2-compartment vs 45-compartment MSO axon comparison.

The models live in msoaxon.multi and msoaxon.two. The analysis functions take
one as a cell, Multi() (45 compartments) or Two(), as their first argument:
measure.passive_response(Two(v0=-60.0)), after "from msoaxon import Two,
measure". The package re-exports their entry points, mso_axon and two_cpt,
and UnstableRestWarning, the warning multi.membrane(rebalance_rest=True) and
two_cpt issue when the rest is unstable, and ShortInputWarning, for a
synaptic input cut short by a left-out SynParams.t_end, and NotAtRestWarning,
for a 45-compartment cell or a Cell started away from its rest, and
StimulusWarning, for
a stimulus that gives no input or another than its arguments say, and
SearchLimitWarning, for a threshold search with ceiling=inf that ended where
the solver failed, and ShortLeadWarning, for initiation.initiation_fractions
on an axon too slow for its look-back (silence any with
warnings.simplefilter("ignore", msoaxon.<name>)), and FiresWithoutInputError,
the ValueError of a search on a cell that fires before its input starts, for
a scan over many cells to catch.
It also re-exports process_pool and map_tasks, the worker-pool helpers the
analysis scripts share, and the initiation-site readout's result types, Spike
and Fractions (its functions are in msoaxon.initiation), the new API's model
objects, Multi and Two (msoaxon.models), and Cell, a cell of any shape
with its channels from files, run, one model run
(msoaxon._dispatch.run), and batch, which computes one quantity over many
cells, with batch_part and join_batch, which do it in saved parts, and
compare, which measures several models with the same inputs into one table
(msoaxon.comparison).

The pages that messages and docstrings name as docs/... are not in the
installed package. They are in the repository,
https://github.com/JJBalisan/msoaxon, in the folder docs: at the tag of a
released version, and on the branch main for a development version.
"""

from msoaxon import (
    _general_cell,  # noqa: F401  (the kind of a Cell)
    _watch,
)

# the package's public API: re-exported names, so `msoaxon.mso_axon` works
from msoaxon._batch import batch
from msoaxon._bisect import FiresWithoutInputError
from msoaxon._cell import Cell
from msoaxon._common import (
    NotAtRestWarning,
    SearchLimitWarning,
    ShortInputWarning,
    StimulusWarning,
)
from msoaxon._dispatch import run
from msoaxon._parallel import map_tasks, process_pool
from msoaxon._parts import batch_part, join_batch
from msoaxon._version import __version__
from msoaxon._warn import ShortLeadWarning
from msoaxon.cards import get_model
from msoaxon.comparison import compare
from msoaxon.initiation import Fractions, Spike
from msoaxon.models import Multi, Two
from msoaxon.multi import UnstableRestWarning, mso_axon
from msoaxon.synaptic import Event, SynParams
from msoaxon.two import two_cpt

_watch.seal()  # what is set on a watched module from here is a change

__all__ = [
    "Cell",
    "Event",
    "FiresWithoutInputError",
    "Fractions",
    "Multi",
    "NotAtRestWarning",
    "SearchLimitWarning",
    "ShortInputWarning",
    "ShortLeadWarning",
    "Spike",
    "StimulusWarning",
    "SynParams",
    "Two",
    "UnstableRestWarning",
    "__version__",
    "batch",
    "batch_part",
    "get_model",
    "compare",
    "join_batch",
    "map_tasks",
    "mso_axon",
    "process_pool",
    "run",
    "two_cpt",
]
