"""A field of a SynParams that the stimulus does not use may hold anything.

"Only the fields the chosen stimulus uses need to be meaningful"
(SynParams). The seventh review of #465: a run that was given its events
in a list made its syn again, which checked epsg_tau as an EPSG's, though
"Events" does not use it. Here is every stimulus with each field that it
does not use set, after the SynParams was made, to a plain number that
the field's own stimulus would refuse; with the events in a tuple and in
a list; on both cells.

Run as a script, it writes every outcome as JSON, for a comparison
between two checkouts: `python tests/unused_fields.py out.json`.
tests/test_unused_fields.py asserts that each run gives the trace of the
same run with the field at its default.
"""

import hashlib
import json
import math
import sys
import warnings

import msoaxon
from msoaxon import Event, Multi, Two
from msoaxon.synaptic import SynParams

# plain values that the stimulus of the field refuses, or that are no
# setting at all
UNUSED = {
    # not (0.3, 0.3): rise equal to decay divides by zero in every
    # stimulus, on `main` too (reported with #465, not changed there)
    "epsg_tau": [(0.1, 0.0), (-1.0, 0.2), (0.1, math.inf)],
    "f": [-1.0, math.inf, math.nan],
    "freq": [-1.0, math.nan],
    "gE": [math.nan, -math.inf],
    "VsynE": [math.nan],
    "diff": [math.nan, math.inf],
}
# the fields that each stimulus reads
USES = {
    "step": (),
    "ramp": (),
    "ramp2": (),
    "sine": ("f",),
    "EPSG": ("epsg_tau",),
    "EPSGpair": ("epsg_tau",),
    "Events": (),
}
CELLS = {"Two": Two, "Multi": Multi}
HOLDERS = {"tuple": tuple, "list": list}


def cases():
    """Every case: (id, cell, stim, holder, field, index of the value)."""
    out = []
    for cell in CELLS:
        for stim, uses in USES.items():
            for holder in HOLDERS if stim == "Events" else ("tuple",):
                for field, values in UNUSED.items():
                    if field in uses:
                        continue
                    for at in range(len(values)):
                        name = f"{cell} | {stim} | {holder} | {field} | {at}"
                        out.append((name, cell, stim, holder, field, at))
    return out


def outcome(cell, stim, holder, field, at):
    """The run's trace as a hash, or the error's class and text.

    `at` None is the run with every field at its default.
    """
    syn = SynParams(t_end=1.0)
    if stim == "Events":
        syn.events = HOLDERS[holder]([Event(0.1, 1, 30.0), Event(0.3, 1, 5.0)])
    if at is not None:
        setattr(syn, field, UNUSED[field][at])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            t, x = msoaxon.run(
                CELLS[cell](), stim, 0.2, 0.6, 50.0, 1.0, syn=syn
            )
        except Exception as error:  # noqa: BLE001  (an outcome to compare)
            return ["error", type(error).__name__, str(error)]
    return hashlib.sha256(t.tobytes() + x.tobytes()).hexdigest()


if __name__ == "__main__":
    found = {name: outcome(*rest) for name, *rest in cases()}
    for cell in CELLS:
        for stim in USES:
            for holder in HOLDERS if stim == "Events" else ("tuple",):
                key = f"{cell} | {stim} | {holder} | default"
                found[key] = outcome(cell, stim, holder, "", None)
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        json.dump(found, out, indent=1, sort_keys=True)
    print(len(found), "cases")
