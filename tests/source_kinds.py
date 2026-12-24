"""Every plain kind of number in what an event source returns (#431).

The sixth review of #465 found a search that failed when a source of the
caller's gave an onset as an int: the comparison with `main` had given
other kinds of number as arguments only, never inside the events that a
source returns. This table closes that: each field of an Event that a
source returns, of an Inhibition and of a PairSource, in each plain kind
(KINDS), in the searches that probe at zero and in one that does not.

Run as a script, it writes every outcome as JSON (floats as hex), for a
comparison between two checkouts: `python tests/source_kinds.py out.json`.
tests/test_source_kinds.py asserts that every kind gives what the Python
float gives, to the bit; the values are exact in every kind.
"""

import json
import sys
import warnings

import numpy as np

from msoaxon import Event, Multi, Two, coincidence, somatic
from msoaxon.synaptic import Inhibition, PairSource

# a number that is whole: every kind holds it exactly
KINDS = {
    "float": float,
    "int": int,
    "numpy.float64": np.float64,
    "numpy.float32": np.float32,
    "numpy.int64": np.int64,
    "0-d array": lambda number: np.array(float(number)),
}
WHOLE = ("int", "numpy.int64")  # the kinds that a compartment takes


def event_source(field, kind, cell="Multi"):
    """A source of three events, with one field of the first in this kind.

    The first is a fixed pulse (its peak does not follow the searched
    amplitude, so every kind holds it exactly); the pair follows it. For
    a Multi the source leaves every event out at amplitude 0, as one
    that scales them all may: the probe at zero must still know the
    protocol (#468). A Two refuses a list of no events, on `main` too.
    """
    make = KINDS[kind]
    whole = {"t": 4, "node": 1, "g": 2, "tau": (1, 2), "e_rev": 0}
    # the other fields as floats first: the one field keeps its kind
    values = {k: v if k == "node" else _floats(v) for k, v in whole.items()}
    values[field] = _made(make, whole[field])

    def source(delay, amp):
        if not amp and cell == "Multi":
            return ()
        return (
            Event(**values),
            Event(5.0, 1, amp),
            Event(5.0 + delay, 1, amp),
        )

    return source


def pair_source(field, kind, cell="Multi"):
    """A PairSource with one field of it, or of its Inhibition, in this kind."""
    make = KINDS[kind]
    inh = {"dt": 1, "g": 2, "tau": (1, 2), "e_rev": -80, "node": 1}
    own = {"start": 6, "node": 1, "tau": (1, 2), "pre": ((-1, 2),)}
    name = field.partition(".")[2]
    whole = inh if field.startswith("inh.") else own
    value = _made(make, whole[name])
    # the other fields as floats first: the one field keeps its kind
    inh = {k: v if k == "node" else _floats(v) for k, v in inh.items()}
    own = {k: v if k == "node" else _floats(v) for k, v in own.items()}
    (inh if field.startswith("inh.") else own)[name] = value
    return PairSource(inh=Inhibition(**inh), **own)


def _made(make, value):
    """A value, or each number of a tuple of them, in one kind."""
    if type(value) is tuple:
        return tuple(_made(make, v) for v in value)
    return make(value)


def _floats(value):
    """Python's ints as floats; a number of another kind as it is."""
    if type(value) is tuple:
        return tuple(_floats(v) for v in value)
    return float(value) if type(value) is int else value


EVENT_FIELDS = ("t", "node", "g", "tau", "e_rev")
PAIR_FIELDS = (
    "own.start",
    "own.node",
    "own.tau",
    "own.pre",
    "inh.dt",
    "inh.g",
    "inh.tau",
    "inh.e_rev",
    "inh.node",
)
CELLS = {"Two": Two, "Multi": Multi}
SEARCHES = {
    "coincident_threshold": lambda cell, source: (
        coincidence.coincident_threshold(cell, 0.25, events=source, guess=150.0)
    ),
    "rheobase_current": lambda cell, source: somatic.rheobase_current(
        cell, events=source, guess=150.0
    ),
    "step_fires": lambda cell, source: somatic.step_fires(
        cell, 100.0, events=source
    ),
}


def cases():
    """Every case: (id, cell, search, the source's maker, field, kind)."""
    out = []
    for cell in CELLS:
        for search in SEARCHES:
            for maker, fields in (
                (event_source, EVENT_FIELDS),
                (pair_source, PAIR_FIELDS),
            ):
                for field in fields:
                    for kind in KINDS:
                        if field.endswith("node") and kind not in WHOLE:
                            continue
                        name = f"{cell} | {search} | {field} | {kind}"
                        out.append((name, cell, search, maker, field, kind))
    return out


def outcome(cell, search, maker, field, kind):
    """What the call gives: a float as hex, or the error's class and text."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            got = SEARCHES[search](CELLS[cell](), maker(field, kind, cell))
        except Exception as error:  # noqa: BLE001  (an outcome to compare)
            return ["error", type(error).__name__, str(error)]
    return float(got).hex() if not isinstance(got, bool) else got


if __name__ == "__main__":
    found = {name: outcome(*rest) for name, *rest in cases()}
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        json.dump(found, out, indent=1, sort_keys=True)
    print(len(found), "cases")
