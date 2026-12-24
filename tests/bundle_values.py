"""Every kind of value in the fields of a Membrane and a Morphology (#487).

A table for a comparison between two checkouts, `main` and this one:
`python tests/bundle_values.py out.json` writes every outcome as JSON
(arrays as a digest of their bytes, floats as hex). It shows two things:
that a membrane or a morphology with plain values gives the same result,
to the bit, in every function that takes one; and which calls that ran
on `main` are refused now.

Each case is: an object (a Membrane or a Morphology itself, or one of a
class derived from it), one field of it given a value of some kind, by
one way of making it, in one function that takes it. And, for the
default: a value that is no membrane or morphology at all, as `mem` and
as `morph`.

`python tests/bundle_values.py --record main.json here.json out.json.gz`
reduces the two files to what is the same on every machine: for each
case, whether it ran or the class of its error, on `main` and here.
tests/bundle_values_record.json.gz is that file, made on one machine
from `main` at d469ade5 and this checkout, and
tests/test_bundle_values.py holds every case against it.
"""

import collections
import copy
import dataclasses
import decimal
import fractions
import gzip
import hashlib
import json
import pickle
import re
import sys
import warnings

import numpy as np
from scipy import sparse

import msoaxon
from msoaxon import (
    Event,
    Multi,
    _solve,
    initiation,
    models,
    multi,
    synaptic,
)

MODEL = "active-full"


def step(**kw):
    return multi.mso_axon(
        "step", 0.0, 1.0, 1000.0, 3, MODEL, 1.0, -68.0, 1, **kw
    )


# --- the values ---------------------------------------------------------------


class HasFloat:
    def __float__(self):
        return 2.0


class Falsy:
    def __bool__(self):
        return False


class Sub(np.ndarray):
    pass


class Equal:
    """Says that it equals anything: no number."""

    def __eq__(self, other):
        return True

    __hash__ = None


class Holder:
    """Holds a value for a for loop; no list and no tuple."""

    def __iter__(self):
        return iter((Equal(),))


# how often each field of an object of a class of the caller's was read
# in the call that runs: 1.x's readings, which 2.0 keeps
READS = collections.Counter()


class Proxy:
    """Forwards every attribute to an object of the class itself."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    def __getattr__(self, name):
        READS[name] += 1
        return getattr(self._inner, name)

    def __repr__(self):
        return "Proxy"  # no address: it is part of a membrane's contents


def masked(a, hidden=False):
    out = np.ma.masked_array(np.array(a, copy=True))
    out.mask = hidden
    return out


# one number: the plain kinds first (PLAIN_NUMBERS of them)
NUMBERS = {
    "float": float,
    "int": int,
    "numpy.float64": np.float64,
    "numpy.float32": np.float32,
    "numpy.int64": np.int64,
    "0-d array": lambda x: np.array(float(x)),
    "msoaxon's own float": lambda x: synaptic.DefaultTEnd(float(x)),
    "text": str,
    "a Fraction": fractions.Fraction,
    "a Decimal": decimal.Decimal,
    "True": lambda x: True,
    "numpy.True_": lambda x: np.True_,
    "an object with __float__": lambda x: HasFloat(),
    "None": lambda x: None,
    "a list of one": lambda x: [float(x)],
    "an array of one": lambda x: np.array([float(x)]),
    "a complex": complex,
    "a masked 0-d array": lambda x: masked(float(x)),
    "a 0-d array of a class": lambda x: np.array(float(x)).view(Sub),
}
PLAIN_NUMBERS = 7
# numbers: the plain forms first (PLAIN_ARRAYS of them)
ARRAYS = {
    "an array": lambda a: np.array(a, copy=True),
    "a list": lambda a: a.tolist(),
    "a tuple": lambda a: tuple(a.tolist()),
    "a masked array": masked,
    "a masked array, all hidden": lambda a: masked(a, True),
    "an array of a class": lambda a: np.array(a, copy=True).view(Sub),
    "a float32 array": lambda a: a.astype(np.float32),
    "an int32 array": lambda a: a.astype(np.int32),
    "a generator": lambda a: (x for x in a.tolist()),
    "a list with a Fraction": lambda a: [
        fractions.Fraction(a.flat[0]),
        *a.tolist()[1:],
    ],
    "a list with True": lambda a: [True, *a.tolist()[1:]],
    "text": lambda a: "abc",
    "None": lambda a: None,
}
PLAIN_ARRAYS = 3
MEM_NUMBERS = ("v0", "na_act_vhalf", "na_act_k", "ih_vhalf", "rate", "ih_rate")
MEM_ARRAYS = (
    *("cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk", "na_vhalf", "vlk"),
    *("v_rest", "g_m"),
)
MORPH_ARRAYS = (
    *("sa", "cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk"),
    *("parent", "child", "g_ax", "lateral", "medial"),
)


def others(own, base):
    """Values for the fields that are neither one number nor an array."""
    out = {}
    if own is multi.Morphology:
        out["n"] = {
            **NUMBERS,
            "a float that is not whole": lambda x: x + 0.5,
            "a whole number too big for a float": lambda x: 10**321,
        }
        out["chain"] = {
            "the int 1": lambda x: 1,
            "text": lambda x: "yes",
            "numpy.True_": lambda x: np.True_,
        }
        out["labels"] = {
            "a list": list,
            "an array": np.array,
            "a generator": lambda x: (a for a in x),
        }
        out["jac"] = {
            "a dense array": lambda x: x.toarray(),
            "a dense list": lambda x: x.toarray().tolist(),
            "a masked array": lambda x: masked(x.toarray()),
            "a csr_matrix": sparse.csr_matrix,
            "a coo_array": sparse.coo_array,
            "text": lambda x: "abc",
            "None": lambda x: None,
        }
        return out
    fits = multi.C.GateFits
    out["fits"] = {
        "a plain tuple": tuple,
        "a GateFits with a Fraction": lambda x: x._replace(
            **{x._fields[0]: fractions.Fraction(1)}
        ),
        "a GateFits with text": lambda x: x._replace(**{x._fields[0]: "1"}),
        "a GateFits with a list": lambda x: x._replace(ih_tau=list(x.ih_tau)),
        "a GateFits of a class": lambda x: type("Mine", (fits,), {})(*x),
        "None": lambda x: None,
        "a GateFits with None for a number": lambda x: x._replace(ih_k=None),
        "a GateFits with None in a tuple": lambda x: x._replace(
            ih_tau=(None, *x.ih_tau[1:])
        ),
    }
    out["morph"] = {
        "the int 0": lambda x: 0,
        "no text": lambda x: "",
        "False": lambda x: False,
        "a list": lambda x: [x],
        "None": lambda x: None,
    }
    out["reversals"] = {
        "a list": list,
        "with a Fraction": lambda x: (fractions.Fraction(50), *x[1:]),
        "with text": lambda x: ("50", *x[1:]),
        "with an int": lambda x: (int(multi.V_NA), *x[1:]),
        "with a numpy.float64": lambda x: (np.float64(multi.V_NA), *x[1:]),
        "an array": lambda x: np.array([multi.V_NA, multi.V_K, multi.V_H]),
        "an array of objects": lambda x: np.array([Equal()], dtype=object),
        "a deque": lambda x: collections.deque([Equal()]),
        "a holder": lambda x: Holder(),
        "a masked array": lambda x: masked(
            [multi.V_NA, multi.V_K, multi.V_H], True
        ),
        "a 0-d array": lambda x: np.array(multi.V_NA),
        "an array of one row": lambda x: np.array(
            [[multi.V_NA, multi.V_K, multi.V_H]]
        ),
        "an array of one column": lambda x: np.array(
            [multi.V_NA, multi.V_K, multi.V_H]
        )[:, None],
    }
    out["y0_gates"] = {
        "a list": list,
        "of lists": lambda x: tuple(a.tolist() for a in x),
        "of masked arrays": lambda x: tuple(masked(a) for a in x),
        "with a Fraction": lambda x: (
            [fractions.Fraction(1, 2)] * len(x[0]),
            *x[1:],
        ),
        "a generator": lambda x: (a for a in x),
    }
    return out


# --- the objects --------------------------------------------------------------


def derived(own):
    names = set(own.__dataclass_fields__)

    def counted(self, name):
        if name in names:
            READS[name] += 1
        return own.__getattribute__(self, name)

    return dataclasses.dataclass(frozen=True, eq=False)(
        type("Mine" + own.__name__, (own,), {"__getattribute__": counted})
    )


DERIVED = {own: derived(own) for own in (multi.Membrane, multi.Morphology)}


def as_derived(base):
    cls = DERIVED[type(base)]
    return cls(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
    )


def changed(base, field, value):
    out = copy.copy(base)
    object.__setattr__(out, field, value)
    return out


def known_then_changed(base, field, value):
    """Changed after its contents were worked out once (a run does that)."""
    out = copy.copy(base)
    multi._contents(out)
    object.__setattr__(out, field, value)
    return out


def with_property(base, field, value):
    """An object of a derived class whose field is a property."""
    cls = type(
        "Prop" + type(base).__name__,
        (DERIVED[type(base)],),
        {field: property(lambda self: value)},
    )
    out = object.__new__(cls)
    for f in dataclasses.fields(base):
        if f.name != field:
            object.__setattr__(out, f.name, getattr(base, f.name))
    return out


WAYS = {
    "replace": lambda base, f, v: dataclasses.replace(base, **{f: v}),
    "set later": changed,
    "set after a use": known_then_changed,
    "derived, replace": lambda base, f, v: dataclasses.replace(
        as_derived(base), **{f: v}
    ),
    "derived, set later": lambda base, f, v: changed(as_derived(base), f, v),
    "derived, a property": with_property,
}
EXACT = ("replace", "set later", "set after a use")

# --- the functions ------------------------------------------------------------

_T, _X = step()
_SPIKES = initiation.spike_sites(_T, _X)


def _rebalanced():
    return multi.membrane(-60.0, rebalance_rest=True)


MEM_CALLS = {
    "msoaxon.run": lambda mem: msoaxon.run(
        Multi(), "step", 0.0, 1.0, 1000.0, 1.0, mem=mem
    ),
    "mso_axon": lambda mem: step(mem=mem),
    "rest_jacobian": multi.rest_jacobian,
    "starts_at_rest": lambda mem: multi.starts_at_rest(-68.0, mem),
    "initial_state": lambda mem: multi.initial_state(multi.LUMPED, mem, -68.0),
    "jac_sparsity": lambda mem: multi.jac_sparsity(multi.LUMPED, mem),
    "check_built_now": multi.check_built_now,
    "_unstable_rest": multi._unstable_rest,
}
MORPH_CALLS = {
    "membrane": lambda morph: multi.membrane(-68.0, morph=morph),
    "msoaxon.run, the cell's": lambda morph: msoaxon.run(
        Multi(morph=morph), "step", 0.0, 1.0, 1000.0, 1.0
    ),
    "mso_axon": lambda morph: step(morph=morph),
    "mso_axon, in its mem": lambda morph: step(
        mem=multi.membrane(-68.0, morph=morph)
    ),
    "initial_state": lambda morph: multi.initial_state(
        morph, multi.membrane(-68.0), -68.0
    ),
    "jac_sparsity": lambda morph: multi.jac_sparsity(
        morph, multi.membrane(-68.0)
    ),
    "spike_sites": lambda morph: initiation.spike_sites(_T, _X, morph),
    "site_fractions": lambda morph: initiation.site_fractions(_SPIKES, morph),
}
# what is no membrane and no morphology, where one or None is expected
NOTHINGS = {
    "no text": lambda: "",
    "text": lambda: "LUMPED",
    "the int 0": lambda: 0,
    "the int 5": lambda: 5,
    "the float 0.0": lambda: 0.0,
    "False": lambda: False,
    "True": lambda: True,
    "an empty list": list,
    "a list": lambda: [1.0],
    "an empty tuple": tuple,
    "an empty dict": dict,
    "an empty array": lambda: np.array([]),
    "an array of one zero": lambda: np.zeros(1),
    "an object()": object,
    "a function": lambda: len,
    "an Event": lambda: Event(5.0, 1, 30.0),
    "a false object of the caller's": Falsy,
    "a class": lambda: multi.Morphology,
    "a module": lambda: multi,
}
NOTHING_CALLS = {
    **{f"{name}, mem": call for name, call in MEM_CALLS.items()},
    **{f"{name}, morph": call for name, call in MORPH_CALLS.items()},
    "membrane and mso_axon, morph": lambda v: step(
        mem=multi.membrane(-68.0), morph=v
    ),
}

# --- the cases ----------------------------------------------------------------


def _bases():
    return {
        "membrane(-68)": (multi.membrane(-68.0), MEM_CALLS),
        "LUMPED": (multi.LUMPED, MORPH_CALLS),
    }


def _fields(own, base):
    """(field, kind, make, plain) for every value of every field."""
    numbers = MEM_NUMBERS if own is multi.Membrane else ()
    arrays = MEM_ARRAYS if own is multi.Membrane else MORPH_ARRAYS
    for field in numbers:
        for at, (kind, make) in enumerate(NUMBERS.items()):
            yield field, kind, make, at < PLAIN_NUMBERS
    for field in arrays:
        if getattr(base, field) is None:
            continue
        for at, (kind, make) in enumerate(ARRAYS.items()):
            yield field, kind, make, at < PLAIN_ARRAYS
    for field, kinds in others(own, base).items():
        if getattr(base, field) is None:
            continue
        for kind, make in kinds.items():
            yield field, kind, make, False


def cases():
    """name -> a function of no argument that makes the call."""
    out = {}
    bases = _bases()
    bases["membrane(-60, rebalanced)"] = (_rebalanced(), MEM_CALLS)
    bases["with_dendrites()"] = (multi.with_dendrites(), MORPH_CALLS)
    for label, (base, calls) in bases.items():
        own = type(base)
        only = label in ("membrane(-68)", "LUMPED")
        for field, kind, make, _ in _fields(own, base):
            if not only and field not in (
                *("y0_gates", "v_rest", "lateral", "medial", "v0", "g_klt"),
            ):
                continue  # the second base: the fields the first has not
            for way, build in WAYS.items():
                for fn, call in calls.items():
                    name = f"{label} | {field} = {kind} | {way} | {fn}"
                    out[name] = _case(base, field, make, build, call)
    for kind, make in NOTHINGS.items():
        for fn, call in NOTHING_CALLS.items():
            out[f"nothing | {kind} | {fn}"] = lambda make=make, call=call: call(
                make()
            )
    for how, again in SHARED.items():
        out[f"membrane(-68) on the cell's morphology | {how} | msoaxon.run"] = (
            _shared(again)
        )
    for label, (base, calls) in _bases().items():
        for how, again in COPIES.items():
            for fn, call in calls.items():
                out[f"{label} | {how} | {fn}"] = (
                    lambda base=base, again=again, call=call: call(again(base))
                )
    return out


COPIES = {
    "as made": lambda base: base,
    "copy.copy": copy.copy,
    "copy.deepcopy": copy.deepcopy,
    "pickled": lambda base: pickle.loads(pickle.dumps(base)),  # noqa: S301
    "derived": as_derived,
    "derived, pickled": lambda base: pickle.loads(  # noqa: S301
        pickle.dumps(as_derived(base))
    ),
    "replace, nothing changed": dataclasses.replace,
    "a proxy": Proxy,
    "a proxy of a derived": lambda base: Proxy(as_derived(base)),
}


# a membrane whose morphology is the object that the cell holds too
SHARED = {
    "as made": lambda base: base,
    "derived": as_derived,
    "a proxy": Proxy,
    "a proxy of a derived": lambda base: Proxy(as_derived(base)),
}


def _shared(again):
    def run():
        morph = dataclasses.replace(multi.LUMPED)
        mem = again(multi.membrane(-68.0, morph=morph))
        return msoaxon.run(
            Multi(morph=morph), "step", 0.0, 1.0, 1000.0, 1.0, mem=mem
        )

    return run


def _case(base, field, make, build, call):
    def run():
        value = make(getattr(base, field))
        return call(build(base, field, value))

    return run


def is_plain(name):
    """Whether a case gives a value that its field takes, in a plain form.

    One of the first seven kinds of NUMBERS in a field that is one number
    (msoaxon's own float, synaptic.DefaultTEnd, is the seventh),
    or one of the first three forms of ARRAYS (an array of the field's
    own dtype, a list, a tuple) in an array field; and a copy. Not a
    plain numpy.ndarray of a dtype that the field does not take (a
    float32 or an int32 array: counted apart, under "the dtype"), and no
    value of the other fields (n, chain, labels, jac, fits, morph,
    reversals, y0_gates), whatever it is: for those, every case is
    compared with `main` one by one.
    """
    parts = name.split(" | ")
    if parts[0] == "nothing":
        return False
    if len(parts) == 3:
        return True  # a copy
    field, kind = parts[1].split(" = ", 1)
    if field in MEM_NUMBERS:
        return kind in list(NUMBERS)[:PLAIN_NUMBERS]
    if field in (*MEM_ARRAYS, *MORPH_ARRAYS):
        return kind in list(ARRAYS)[:PLAIN_ARRAYS]
    return False


def is_exact(name):
    """Whether the object is a Membrane or a Morphology itself."""
    parts = name.split(" | ")
    if parts[0] == "nothing":
        return False
    if len(parts) == 3:
        return "derived" not in parts[1] and "proxy" not in parts[1]
    return parts[2] in EXACT


# --- the outcomes -------------------------------------------------------------


def shown(value):
    """A value as JSON: exact, and short."""
    if isinstance(value, np.ndarray) and value.dtype == object:
        return ["array of objects", [shown(v) for v in value.ravel().tolist()]]
    if isinstance(value, np.ndarray):
        digest = hashlib.sha1(  # noqa: S324
            np.ascontiguousarray(value).tobytes()
        ).hexdigest()
        return ["array", list(value.shape), value.dtype.str, digest[:16]]
    if sparse.issparse(value):
        inner = sparse.csc_array(value)
        return [
            "sparse",
            shown(inner.indptr),
            shown(inner.indices),
            shown(inner.data),
        ]
    if isinstance(value, multi.Membrane | multi.Morphology):
        kind = "Membrane" if isinstance(value, multi.Membrane) else "Morphology"
        text, data = multi._contents(value)
        digest = hashlib.sha1(text.encode() + data).hexdigest()  # noqa: S324
        return [kind, type(value).__name__, digest[:16]]
    if isinstance(value, tuple | list):
        return [type(value).__name__, [shown(v) for v in value]]
    if isinstance(value, bool | np.bool_) or value is None:
        return [type(value).__name__, str(value)]
    if isinstance(value, float | np.floating):
        return [type(value).__name__, float(value).hex()]
    if isinstance(value, int | np.integer):
        return [type(value).__name__, int(value)]
    if isinstance(value, str):
        return ["str", value]
    text = re.sub(r" at 0x[0-9A-Fa-f]+", "", repr(value))
    return [type(value).__name__, text[:200]]


def outcome(run):
    """What a call gives: its result, or the class and text of its error."""
    # each case by itself: what an earlier one left in a cache (a
    # verdict on a rest, a cell's membrane, a quiet stretch) would decide
    # how often this one reads its object
    multi._STABILITY.clear()
    multi._M_JAC.clear()
    models._membrane.cache_clear()
    _solve.clear_quiet_cache()
    READS.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out = {"result": shown(run())}
        except Exception as error:  # noqa: BLE001
            text = re.sub(r" at 0x[0-9A-Fa-f]+", "", str(error))
            out = {"error": [type(error).__name__, text[:300]]}
    if READS:  # of an object of a class of the caller's, or a proxy
        out["reads"] = sorted(READS.items())
    return out


def ended(found):
    """How a case ended: "ran", or the name of its error's class."""
    return "ran" if "result" in found else found["error"][0]


def record(main_json, here_json, out_gz):
    """Writes how every case ended on `main` and here, from two outcomes."""
    tables = []
    for name in (main_json, here_json):
        with open(name, encoding="utf-8") as f:
            tables.append(json.load(f))
    names = sorted(tables[0])
    assert names == sorted(tables[1])
    read = [n for n in names if any("reads" in t[n] for t in tables)]
    kept = {
        "cases": names,
        "main": [ended(tables[0][n]) for n in names],
        "here": [ended(tables[1][n]) for n in names],
        # the readings of each field of a caller's object, both in one
        # order of the cases on one machine: how many cases have them,
        # and those where they are not the same
        "reads": [
            len(read),
            [
                n
                for n in read
                if tables[0][n].get("reads") != tables[1][n].get("reads")
            ],
        ],
    }
    data = json.dumps(kept, separators=(",", ":")).encode("utf-8")
    with (
        open(out_gz, "wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as out,
    ):
        out.write(data)


def main():
    """Writes every outcome to the file named on the command line."""
    if sys.argv[1] == "--record":
        record(*sys.argv[2:5])
        return
    table = {name: outcome(run) for name, run in cases().items()}
    with open(sys.argv[1], "w", encoding="utf-8", newline="\n") as out:
        json.dump(table, out, indent=0, sort_keys=True)
    failed = sum("error" in c for c in table.values())
    print(len(table), "cases;", failed, "fail")


if __name__ == "__main__":
    main()
