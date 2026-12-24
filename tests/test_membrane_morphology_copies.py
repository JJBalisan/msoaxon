"""The checked copy of a Membrane and a Morphology (#487, the first review).

What a function computes with is msoaxon's own copy of the object that
it was given: the copy holds its own storage for every value, its
contents are worked out of its own values (never taken from the
caller's object, where an older result may be kept), and nothing of
msoaxon's bookkeeping is on an object of a class of the caller's.
"""

import ast
import collections
import copy
import dataclasses
import inspect
import pickle
import types
from concurrent import futures

import numpy as np
import pytest
from scipy import sparse

import msoaxon
from msoaxon import (
    Event,
    Multi,
    Two,
    _checks,
    _dispatch,
    coincidence,
    constants,
    initiation,
    measure,
    models,
    multi,
    resonance,
    somatic,
    two,
)
from msoaxon.synaptic import PairSource, SynParams


def run(mem, cell=None):
    return msoaxon.run(cell or Multi(), "step", 1.0, 1.6, 500.0, 2.0, mem=mem)


def same(got, want):
    return len(got[0]) == len(want[0]) and all(
        np.array_equal(a, b) for a, b in zip(got, want, strict=True)
    )


# --- 1: no result of an older state of the object -----------------------------


def test_a_morphology_changed_after_a_use_gives_a_new_object_s_threshold():
    # the cell's membrane is kept by the morphology's contents: those of
    # the checked copy, not what the caller's object remembers
    settings = {"ais_cap_scale": 1.0}
    morph = dataclasses.replace(multi.LUMPED)
    cell = Multi(morph=morph, membrane=settings)
    first = coincidence.coincident_threshold(cell, 0.1)
    object.__setattr__(morph, "g_klt", morph.g_klt * 0.25)
    fresh = Multi(morph=dataclasses.replace(morph), membrane=settings)
    want = coincidence.coincident_threshold(fresh, 0.1)
    assert want != first
    assert coincidence.coincident_threshold(cell, 0.1) == want


def test_a_membrane_changed_after_a_run_gives_a_new_object_s_run():
    # the quiet stretch before the input is kept by the membrane's
    # contents too
    mem = dataclasses.replace(multi.membrane(-68.0))
    first = run(mem)
    object.__setattr__(mem, "g_klt", mem.g_klt * 0.25)
    want = run(dataclasses.replace(mem))
    assert not same(want, first)
    assert same(run(mem), want)


def test_the_caller_s_object_keeps_no_contents_of_a_run():
    # (a morphology of its own: LUMPED may have been hashed by a caller)
    mem = multi.membrane(-68.0, morph=dataclasses.replace(multi.LUMPED))
    run(mem)
    assert "_known_contents" not in vars(mem)
    assert "_known_contents" not in vars(mem.morph)


# --- 2: the copy's own storage ------------------------------------------------


class Bad:
    asked = 0

    def __float__(self):
        type(self).asked += 1
        return 2.0


def trial(mem, change):
    class Events(tuple):
        def __iter__(self):
            change()
            return tuple.__iter__(self)

    syn = SynParams()
    syn.events = Events((Event(0.2, 1, 30.0),))
    return msoaxon.run(Multi(), "Events", 0.2, 0.6, 50.0, 1.0, mem=mem, syn=syn)


def test_a_list_in_the_fits_changed_in_a_call_is_not_computed_with():
    base = multi.membrane(-68.0)
    tau = list(base.fits.ih_tau)
    mem = dataclasses.replace(base, fits=base.fits._replace(ih_tau=tau))
    want = trial(mem, lambda: None)
    for _ in range(2):  # a first run of it, and one with every cache warm
        tau[0] = base.fits.ih_tau[0]
        got = trial(mem, lambda: tau.__setitem__(0, Bad()))
        assert same(got, want)
    assert Bad.asked == 0


def test_a_0d_array_changed_in_a_call_is_not_computed_with():
    rate = np.array(1.0)
    mem = dataclasses.replace(multi.membrane(-68.0), rate=rate)
    want = trial(mem, lambda: None)
    got = trial(mem, lambda: rate.__setitem__((), 2.0))
    assert same(got, want)
    rate[()] = 1.0
    assert same(trial(mem, lambda: None), want)


def test_the_copy_shares_no_object_that_can_be_changed():
    morph = multi.with_dendrites()
    base = multi.membrane(
        -60.0,
        morph=morph,
        rebalance_rest=True,
        ih_two_gate=constants.IH_TWO_GATE_KHURANA_2011,
    )
    tau = list(base.fits.ih_tau)
    gates = base.fits.two_gate
    slow = gates.slow._replace(b=np.array(gates.slow.b))
    fits = base.fits._replace(ih_tau=tau, two_gate=gates._replace(slow=slow))
    mem = dataclasses.replace(base, fits=fits, rate=np.array(1.0))
    own = multi._read_once(mem)
    shared = []

    def walk(mine, theirs, at):
        if isinstance(mine, multi.Morphology):
            for f in dataclasses.fields(mine):
                walk(getattr(mine, f.name), getattr(theirs, f.name), f.name)
        elif isinstance(mine, tuple | list):
            if mine is theirs and isinstance(mine, list):
                shared.append(at)
            for a, b in zip(mine, theirs, strict=True):
                walk(a, b, at)
        elif isinstance(mine, np.ndarray) or hasattr(mine, "indptr"):
            if mine is theirs:
                shared.append(at)
            if hasattr(mine, "indptr"):
                for part in ("data", "indices", "indptr"):
                    walk(getattr(mine, part), getattr(theirs, part), at)

    for f in dataclasses.fields(mem):
        walk(getattr(own, f.name), getattr(mem, f.name), f.name)
    assert shared == []
    # and the arrays' layout, which numpy lets be set on a read-only
    # array, is the copy's own
    assert own.g_klt is not mem.g_klt
    assert np.array_equal(own.g_klt, mem.g_klt)


def _from_the_second(a):
    return np.frombuffer(a.tobytes(), a.dtype, offset=a.itemsize)


def _every_second(a):
    step = 2 * a.itemsize
    return np.ndarray((a.size // 2,), a.dtype, a.tobytes(), 0, (step,))


def _backwards(a):
    last = (a.size - 1) * a.itemsize
    return np.ndarray((a.size,), a.dtype, a.tobytes(), last, (-a.itemsize,))


@pytest.mark.parametrize("view", [_from_the_second, _every_second, _backwards])
def test_the_copy_of_an_array_on_bytes_holds_its_values(view):
    # a read-only array on a bytes object may start anywhere in it and
    # step as it likes: the copy's array holds its values, in memory of
    # its own (the third review: every array by value)
    base = multi.membrane(-68.0)
    other = view(np.arange(45.0))
    assert multi._is_fixed(other)
    assert not np.array_equal(other, np.arange(45.0)[: other.size])
    mem = dataclasses.replace(base)
    object.__setattr__(mem, "g_klt", other)
    own = multi._read_once(mem)
    assert own.g_klt is not other
    assert np.array_equal(own.g_klt, other)
    assert not np.shares_memory(own.g_klt, other)


# --- 3: a class of the caller's is read, kept and copied as on main -----------


def test_a_derived_membrane_s_morph_is_read_as_often_as_on_main():
    # 5 times on main (5ae93717) in this run; a sixth fails here
    base = multi.membrane(-68.0)
    reads = []

    class Mine(multi.Membrane):
        def __getattribute__(self, name):
            if name == "morph":
                reads.append(name)
                if len(reads) > 5:
                    raise RuntimeError("a sixth reading of morph")
            return super().__getattribute__(name)

    mem = Mine(**vars(base))
    reads.clear()
    t, _ = run(mem)
    assert len(t) == 274
    assert len(reads) == 5


def test_a_derived_membrane_s_dict_is_asked_for_as_often_as_on_main():
    # once on main in _contents; a second asking fails here
    base = multi.membrane(-68.0)
    asked = []
    real = next(
        k.__dict__["__dict__"]
        for k in multi.Membrane.__mro__
        if "__dict__" in k.__dict__
    )

    class Mine(multi.Membrane):
        @property
        def __dict__(self):
            asked.append(1)
            if len(asked) > LIMIT[0]:
                raise RuntimeError("asked again")
            return real.__get__(self)

    LIMIT = [10**6]
    mem = object.__new__(Mine)
    real.__get__(mem).update(vars(base))
    multi._contents(mem)
    assert len(asked) == 1
    again = object.__new__(Mine)
    real.__get__(again).update(vars(base))
    asked.clear()
    LIMIT[0] = 1
    multi._contents(again)


class Named(multi.Membrane):
    pass


def test_a_derived_class_keeps_attributes_with_msoaxon_s_private_names():
    mem = Named(**vars(multi.membrane(-68.0)))
    object.__setattr__(mem, "_source", "cell-A")
    object.__setattr__(mem, "_read", 17)
    for again in (
        copy.copy(mem),
        copy.deepcopy(mem),
        pickle.loads(pickle.dumps(mem)),  # noqa: S301
    ):
        assert again._source == "cell-A"
        assert again._read == 17
    t, _ = run(mem)
    assert len(t) == 274
    assert mem._source == "cell-A"


# --- 4: the reversals ---------------------------------------------------------


class Equal:
    asked = 0

    def __eq__(self, value):
        type(self).asked += 1
        return True

    __hash__ = None


class Holder:
    iterated = 0

    def __iter__(self):
        type(self).iterated += 1
        return iter((Equal(),))


@pytest.mark.parametrize(
    "make",
    [
        lambda: np.array([Equal()], dtype=object),
        lambda: collections.deque([Equal()]),
        Holder,
        lambda: np.ma.masked_array([50.0, -106.0, -43.0], mask=True),
        lambda: (Equal(),),
        lambda: [Equal()],
    ],
    ids=["an array of objects", "a deque", "a holder", "masked", "tuple", "l"],
)
def test_reversals_that_are_no_tuple_of_plain_numbers_are_refused(make):
    base = multi.membrane(-68.0)
    before = Equal.asked, Holder.iterated
    with pytest.raises(TypeError, match=r"reversals .*\(reversals of Membr"):
        dataclasses.replace(base, reversals=make())
    mem = dataclasses.replace(base)
    object.__setattr__(mem, "reversals", make())
    with pytest.raises(TypeError, match=r"reversals .*\(reversals of Membr"):
        multi.check_built_now(mem)
    assert (Equal.asked, Holder.iterated) == before


def test_reversals_keep_none_for_a_reversal_that_was_given():
    base = multi.membrane(-68.0)
    for value in ((), (multi.V_NA, multi.V_K, None), [multi.V_NA, None, None]):
        mem = dataclasses.replace(base, reversals=value)
        multi.check_built_now(mem)
        assert mem.reversals is value


# --- 5: one number, the nested morphology, and where it is asked --------------


@pytest.mark.parametrize(
    "value", [45.5, None, [45], np.array([45]), np.float64(45.5)], ids=repr
)
def test_n_must_be_one_whole_number(value):
    with pytest.raises(TypeError, match=r"n must be .*\(n of Morphology\(\)\)"):
        dataclasses.replace(multi.LUMPED, n=value)
    morph = dataclasses.replace(multi.LUMPED)
    object.__setattr__(morph, "n", value)
    with pytest.raises(TypeError, match=r"n must be .*\(n of Morphology\(\)\)"):
        initiation.site_fractions([], morph)


@pytest.mark.parametrize("value", [45, 45.0, np.int64(45), np.array(45)])
def test_n_as_a_whole_number_of_any_plain_kind_is_kept(value):
    made = dataclasses.replace(multi.LUMPED, n=value).n
    if type(value) is np.ndarray:  # its own copy, of the same kind
        assert type(made) is np.ndarray
        assert made.ndim == 0
        assert made.dtype == value.dtype
        assert made == value
    else:
        assert made is value


@pytest.mark.parametrize(
    "value", [None, [1.0], (1.0,), np.array([1.0])], ids=repr
)
@pytest.mark.parametrize("name", ["rate", "v0", "ih_vhalf"])
def test_a_number_of_a_membrane_must_be_one_number(name, value):
    text = rf"{name} must be .*\({name} of Membrane\(\)\)"
    with pytest.raises(TypeError, match=text):
        dataclasses.replace(multi.membrane(-68.0), **{name: value})


def test_a_membrane_is_not_made_of_a_morphology_that_is_not_plain():
    bad = dataclasses.replace(multi.LUMPED)
    object.__setattr__(bad, "n", "45")
    with pytest.raises(TypeError, match=r"n must be .*\(n of Morphology"):
        dataclasses.replace(multi.membrane(-68.0), morph=bad)


def test_a_dense_jac_is_refused_by_its_class_without_asking_it():
    asked = []

    class Dense:
        @property
        def __class__(self):
            asked.append(1)
            raise RuntimeError("asked for its class")

    with pytest.raises(TypeError, match=r"jac must be .*\(jac of Morphology"):
        dataclasses.replace(multi.LUMPED, jac=Dense())
    assert asked == []


@pytest.mark.parametrize("value", [0, "", True, 1.5, [], {}], ids=repr)
def test_what_is_no_membrane_is_refused_by_run_by_name(value):
    text = r"mem must be a Membrane, got .*\(mem of msoaxon.run\(\)\)"
    with pytest.raises(TypeError, match=text):
        run(value)


def test_moves_klt_checks_its_membrane():
    mem = dataclasses.replace(multi.membrane(-68.0))
    assert multi.moves_klt(mem) is False
    object.__setattr__(mem, "rate", "2")
    with pytest.raises(TypeError, match=r"rate must be .*\(rate of Membrane"):
        multi.moves_klt(mem)


# === the second review ========================================================

# --- 1: every number of a two-gate fit is the copy's own ----------------------


def two_gate():
    z = multi.membrane(-68.0, ih_two_gate=constants.IH_TWO_GATE_KHURANA_2011)
    gates = z.fits.two_gate
    a = np.array(gates.fast.a)
    fits = z.fits._replace(
        two_gate=gates._replace(fast=gates.fast._replace(a=a))
    )
    return dataclasses.replace(z, fits=fits), a


def test_the_copy_holds_its_own_numbers_of_a_two_gate_fit():
    mem, a = two_gate()
    own = multi._read_once(mem)
    assert own.fits.two_gate.fast.a is not a
    assert own.fits.two_gate.fast.a == a
    a[()] = 2 * a
    assert own.fits.two_gate.fast.a != a


def test_a_two_gate_number_changed_in_a_call_is_not_computed_with():
    mem, a = two_gate()
    was = float(a)
    want = trial(mem, lambda: None)
    for _ in range(2):  # a first run of it, and one with every cache warm
        a[()] = was
        assert same(trial(mem, lambda: a.__setitem__((), 2 * was)), want)


# --- 2: what is checked is what is converted ----------------------------------


class ArrayLike:
    def __init__(self, calls):
        self.calls = calls

    def __array__(self, dtype=None, copy=None):
        self.calls.append("array")
        return np.array(4)

    def __int__(self):
        self.calls.append("int")
        return 4


def swapping(base, seq, calls):
    # labels that put an object in the place of a number as they are read
    calls.append("labels")
    seq[0] = ArrayLike(calls)
    yield from base.labels


def test_a_morphology_is_made_of_the_numbers_that_were_checked():
    base = multi.with_dendrites()
    seq, calls = list(base.lateral), []
    made = dataclasses.replace(
        base, labels=swapping(base, seq, calls), lateral=seq
    )
    assert calls == ["labels"]
    assert np.array_equal(made.lateral, base.lateral)


def test_a_morphology_is_read_as_the_numbers_that_were_checked():
    base = multi.with_dendrites()
    seq, calls = list(base.lateral), []
    morph = dataclasses.replace(base)
    object.__setattr__(morph, "labels", swapping(base, seq, calls))
    object.__setattr__(morph, "lateral", seq)
    mem = multi.membrane(-68.0, morph=morph)
    assert calls == ["labels"]
    assert np.array_equal(mem.g_klt, multi.membrane(-68.0, morph=base).g_klt)


def test_the_labels_of_its_morphology_change_no_number_of_a_membrane():
    morph = dataclasses.replace(multi.LUMPED)
    made = multi.membrane(-68.0, morph=morph)
    want = run(dataclasses.replace(made, rate=np.array(1.0)))
    rate = np.array(1.0)

    def labels():
        rate[()] = 2.0
        yield from multi.LUMPED.labels

    mem = dataclasses.replace(made, rate=rate)
    object.__setattr__(morph, "labels", labels())
    assert same(run(mem), want)
    assert rate == 2.0  # they were read, after the numbers


def raising():
    raise LookupError("the labels were read")
    yield


def test_a_number_is_refused_before_the_labels_of_a_morphology_are_read():
    morph = dataclasses.replace(multi.LUMPED)
    mem = dataclasses.replace(multi.membrane(-68.0, morph=morph))
    object.__setattr__(morph, "labels", raising())
    with pytest.raises(TypeError, match=r"rate must be .*\(rate of Membrane"):
        dataclasses.replace(mem, rate="bad")
    object.__setattr__(mem, "rate", "bad")
    with pytest.raises(TypeError, match=r"rate must be .*\(rate of Membrane"):
        run(mem)


# --- 3: msoaxon's own float ---------------------------------------------------


@pytest.mark.parametrize("name", ["rate", "ih_rate", "na_act_k"])
def test_msoaxon_s_own_float_is_one_plain_number(name):
    value = SynParams().t_end
    base = multi.membrane(-68.0)
    mem = dataclasses.replace(base, **{name: value})
    assert getattr(mem, name) is value
    want = run(dataclasses.replace(base, **{name: float(value)}))
    assert same(run(mem), want)


# --- 4: None is a value only where it is a marker or the default --------------


@pytest.mark.parametrize("name", ["cap", "g_klt", "na_vhalf", "vlk"])
def test_none_is_no_array_of_a_membrane(name):
    text = rf"{name} must be .*\({name} of Membrane\(\)\)"
    with pytest.raises(TypeError, match=text):
        dataclasses.replace(multi.membrane(-68.0), **{name: None})


@pytest.mark.parametrize("name", ["cap", "parent", "jac", "sa"])
def test_none_is_no_array_of_a_morphology(name):
    text = rf"{name} must be .*\({name} of Morphology\(\)\)"
    with pytest.raises(TypeError, match=text):
        dataclasses.replace(multi.LUMPED, **{name: None})


def test_none_stays_where_it_is_the_default_or_a_marker():
    mem = multi.membrane(-68.0)
    for name in ("y0_gates", "v_rest", "g_m"):
        assert getattr(dataclasses.replace(mem, **{name: None}), name) is None
    for name in ("lateral", "medial"):
        made = dataclasses.replace(multi.with_dendrites(), **{name: None})
        assert getattr(made, name) is None
    for name in ("two_gate", "e_h", "ih_axon"):
        fits = mem.fits._replace(**{name: None})
        assert dataclasses.replace(mem, fits=fits).fits is fits


@pytest.mark.parametrize("name", ["ih_k", "ih_tau", "kht_power"])
def test_none_is_no_number_of_the_fits(name):
    mem = multi.membrane(-68.0)
    with pytest.raises(TypeError, match=r"fits must .*\(fits of Membrane"):
        dataclasses.replace(mem, fits=mem.fits._replace(**{name: None}))


@pytest.mark.parametrize("value", [0, "", False, [], None, 1.5], ids=repr)
def test_what_is_no_morphology_is_no_morph_of_a_membrane(value):
    text = r"morph must be a Morphology, got .*\(morph of Membrane\(\)\)"
    with pytest.raises(TypeError, match=text):
        dataclasses.replace(multi.membrane(-68.0), morph=value)


# --- 5: the shapes of reversals in an array -----------------------------------


@pytest.mark.parametrize(
    "value", [np.array(5.0), np.array([[1.0, 2.0, 3.0]])], ids=repr
)
def test_reversals_in_an_array_are_one_number_each(value):
    text = r"reversals must .*\(reversals of Membrane\(\)\)"
    with pytest.raises(TypeError, match=text):
        dataclasses.replace(multi.membrane(-68.0), reversals=value)


def test_reversals_in_a_column_run_as_before():
    base = multi.membrane(-68.0)
    column = np.array([multi.V_NA, multi.V_K, multi.V_H])[:, None]
    mem = dataclasses.replace(base, reversals=column)
    assert same(run(mem), run(base))
    row = np.array([multi.V_NA, multi.V_K, multi.V_H])
    assert same(run(dataclasses.replace(base, reversals=row)), run(base))


# --- 6: a whole number in its own kind ----------------------------------------


def test_a_whole_n_too_big_for_a_float_is_kept():
    n = 10**321
    assert dataclasses.replace(multi.LUMPED, n=n).n is n


def test_a_whole_n_is_judged_in_its_own_precision():
    whole = np.longdouble(45)
    assert dataclasses.replace(multi.LUMPED, n=whole).n is whole
    more = whole + np.spacing(whole)  # 45.0 as a float, where that is shorter
    with pytest.raises(TypeError, match=r"n must be a whole number"):
        dataclasses.replace(multi.LUMPED, n=more)


@pytest.mark.parametrize(
    "value", [float("inf"), float("nan"), np.float64("inf"), np.array(np.nan)]
)
def test_n_that_is_not_finite_is_no_whole_number(value):
    with pytest.raises(TypeError, match=r"n must be a whole number"):
        dataclasses.replace(multi.LUMPED, n=value)


# --- one copy of an object in a run -------------------------------------------


def run_cell(cell):
    return msoaxon.run(cell, "step", 1.0, 1.6, 500.0, 2.0)


def test_a_run_reads_a_membrane_and_a_morphology_once(monkeypatch):
    cell = Multi(membrane={"ais_cap_scale": 1.0})
    run_cell(cell)  # the cell's membrane is kept from here on
    read = []
    freeze = multi._checked

    def counted(bundle, *args):
        if type(bundle) in (multi.Membrane, multi.Morphology):
            read.append(type(bundle).__name__)
        return freeze(bundle, *args)

    monkeypatch.setattr(multi, "_checked", counted)
    run_cell(cell)
    assert sorted(read) == ["Membrane", "Morphology"]


def test_a_run_leaves_no_mark_and_no_copy_behind():
    mem = dataclasses.replace(multi.membrane(-68.0))
    run(mem)
    assert "_read" not in vars(mem)
    assert "_read" not in vars(multi.LUMPED)
    assert multi._read_once(mem) is not multi._read_once(mem)


# === the third review =========================================================

# --- P1a: a public run inside a run reads its arguments anew ------------------


def test_a_run_inside_a_run_reads_the_object_as_it_is_then():
    mem = dataclasses.replace(multi.membrane(-68.0))
    fresh = dataclasses.replace(mem, g_klt=mem.g_klt * 0.25)
    want_outer = trial(dataclasses.replace(mem), lambda: None)
    seen = []

    def change():
        object.__setattr__(mem, "g_klt", fresh.g_klt)
        seen.append(run(mem))

    outer = trial(mem, change)
    assert same(seen[0], run(fresh))
    assert same(outer, want_outer)  # the outer run keeps its own reading


def test_a_run_that_fails_leaves_the_enclosing_run_its_copies():
    mem = dataclasses.replace(multi.membrane(-68.0))
    bad = dataclasses.replace(mem)
    object.__setattr__(bad, "rate", "no")
    want = trial(dataclasses.replace(mem), lambda: None)

    def fail():
        with pytest.raises(TypeError, match="rate"):
            run(bad)
        object.__setattr__(mem, "g_klt", mem.g_klt * 0.25)

    assert same(trial(mem, fail), want)


# --- P1b: an array is the copy's own by value ---------------------------------


def test_a_read_only_view_of_writable_memory_is_copied():
    mem = multi.membrane(-68.0)
    a = pickle.loads(  # noqa: S301
        pickle.dumps(np.tile(mem.g_klt, 8), protocol=4)
    )
    view = a[: mem.g_klt.size]
    view.flags.writeable = False
    held = dataclasses.replace(mem, g_klt=view)
    want = trial(mem, lambda: None)
    for _ in range(2):  # cold, and with every cache warm
        np.copyto(a[: len(view)], mem.g_klt)
        got = trial(held, lambda: np.copyto(a[: len(view)], mem.g_klt * 0.25))
        assert same(got, want)


def arrays_of(value, found):
    """Every array that can be reached from a field's value."""
    if isinstance(value, np.ndarray):
        found.append(value)
        if isinstance(value, np.ma.MaskedArray):
            found.append(np.ma.getmaskarray(value))
    elif sparse.issparse(value):
        found += [value.data, value.indices, value.indptr]
    elif isinstance(value, multi.Morphology | multi.Membrane):
        for field in dataclasses.fields(value):
            arrays_of(getattr(value, field.name), found)
    elif isinstance(value, tuple | list):
        for part in value:
            arrays_of(part, found)
    return found


def every_field_changeable():
    """A membrane on a morphology, each numeric field in a form that the
    caller can change: writable arrays, lists, 0-d arrays, a list in the
    fits and 0-d arrays in its two-gate part."""
    base = multi.with_dendrites()
    morph = dataclasses.replace(base)
    for field in dataclasses.fields(morph):
        value = getattr(base, field.name)
        if isinstance(value, np.ndarray):
            object.__setattr__(morph, field.name, np.array(value))
    jac = sparse.csc_array(base.jac, copy=True)
    object.__setattr__(morph, "jac", jac)
    object.__setattr__(morph, "n", np.array(base.n))
    made = multi.membrane(
        -60.0,
        morph=base,
        rebalance_rest=True,
        ih_two_gate=constants.IH_TWO_GATE_KHURANA_2011,
    )
    mem = dataclasses.replace(made)
    for field in dataclasses.fields(mem):
        value = getattr(made, field.name)
        if isinstance(value, np.ndarray) or type(value) is float:
            object.__setattr__(mem, field.name, np.array(value))
    gates = made.fits.two_gate
    fast = type(gates.fast)(*(np.array(x) for x in gates.fast))
    slow = type(gates.slow)(*(np.array(x) for x in gates.slow))
    fits = made.fits._replace(
        ih_tau=[np.array(x) for x in made.fits.ih_tau],
        two_gate=gates._replace(fast=fast, slow=slow),
    )
    object.__setattr__(mem, "fits", fits)
    object.__setattr__(mem, "y0_gates", [np.array(a) for a in made.y0_gates])
    object.__setattr__(mem, "reversals", np.array(made.reversals))
    object.__setattr__(mem, "morph", morph)
    return mem


def test_the_copy_shares_no_memory_with_the_object_in_any_field():
    mem = every_field_changeable()
    others = {"key", "chain", "labels", "settings"}
    # every field of both classes holds something that can be changed
    for bundle in (mem, mem.morph):
        for field in dataclasses.fields(bundle):
            value = getattr(bundle, field.name)
            assert (
                field.name in others or value is None or arrays_of(value, [])
            ), field.name
    own = multi._read_once(mem)
    for mine, theirs in ((own, mem), (own.morph, mem.morph)):
        for field in dataclasses.fields(theirs):
            given = arrays_of(getattr(theirs, field.name), [])
            for a in arrays_of(getattr(mine, field.name), []):
                assert not a.flags.writeable, field.name
                for b in given:
                    assert not np.shares_memory(a, b), field.name
    lists = []

    def walk(mine, theirs):
        if isinstance(mine, list) and mine is theirs:
            lists.append(mine)
        if isinstance(mine, tuple | list):
            for a, b in zip(mine, theirs, strict=True):
                walk(a, b)

    for field in dataclasses.fields(mem):
        walk(getattr(own, field.name), getattr(mem, field.name))
    assert lists == []
    assert same(run(mem), run(dataclasses.replace(mem)))


# --- P2a: a derived membrane on the cell's morphology -------------------------


def test_a_derived_membrane_on_the_cell_s_morphology_is_read_as_on_main():
    # 3 readings of morph on main (d469ade5) in this run; a fourth fails
    h = dataclasses.replace(multi.LUMPED)
    base = multi.membrane(-68.0, morph=h)
    reads = []

    class Mine(multi.Membrane):
        def __getattribute__(self, name):
            if name == "morph":
                reads.append(name)
                if len(reads) > 3:
                    raise RuntimeError("a fourth reading of morph")
            return super().__getattribute__(name)

    mem = Mine(**vars(base))
    reads.clear()
    t, _ = run(mem, Multi(morph=h))
    assert len(t) == 274
    assert len(reads) == 3


# --- P2b: a sparse pattern is the copy's own ----------------------------------


class Pattern(sparse.csc_array):
    pass


def test_a_pattern_of_a_class_of_the_caller_s_is_not_shared():
    jac = multi.LUMPED.jac
    mine = Pattern((jac.data, jac.indices, jac.indptr), shape=jac.shape)
    h = dataclasses.replace(multi.LUMPED, jac=mine)

    def labels():
        mine.data = np.zeros_like(jac.data)
        yield from multi.LUMPED.labels

    object.__setattr__(h, "labels", labels())
    got = multi.jac_sparsity(h, multi.membrane(-68.0))
    assert got.count_nonzero() == jac.count_nonzero()


def test_a_pattern_with_a_masked_array_is_refused():
    jac = sparse.csc_array(multi.LUMPED.jac, copy=True)
    jac.data = np.ma.masked_array(jac.data, mask=True)
    h = dataclasses.replace(multi.LUMPED)
    object.__setattr__(h, "jac", jac)
    with pytest.raises(TypeError, match=r"jac must .*\(jac of Morphology"):
        multi.jac_sparsity(h, multi.membrane(-68.0))
    with pytest.raises(TypeError, match=r"jac must .*\(jac of Morphology"):
        dataclasses.replace(multi.LUMPED, jac=jac)


def test_an_object_is_not_copied_by_its_own_code_before_it_is_refused():
    asked = []
    jac = sparse.csc_array(multi.LUMPED.jac, copy=True)

    def reduce(*args):
        asked.append(args)
        raise RuntimeError("asked to copy itself")

    jac.__reduce_ex__ = reduce
    mem = dataclasses.replace(multi.membrane(-68.0))
    object.__setattr__(mem, "rate", jac)
    with pytest.raises(TypeError, match=r"rate must be .*\(rate of Membrane"):
        multi.starts_at_rest(-68.0, mem)
    assert asked == []


# --- P2c: what is made holds the numbers that were checked --------------------


def test_a_0d_n_changed_by_the_labels_is_not_what_is_made():
    n = np.array(45.0)

    def labels():
        n[()] = 45.5
        yield from multi.LUMPED.labels

    made = dataclasses.replace(multi.LUMPED, n=n, labels=labels())
    assert made.n == 45.0
    assert type(made.n) is np.ndarray
    assert made.n.ndim == 0


@pytest.mark.parametrize("name", ["rate", "v0", "ih_vhalf"])
def test_a_0d_number_of_a_membrane_is_its_own_when_it_is_made(name):
    base = multi.membrane(-68.0)
    value = np.array(float(getattr(base, name)))
    made = dataclasses.replace(base, **{name: value})
    held = getattr(made, name)
    assert held is not value
    assert type(held) is np.ndarray
    assert held.ndim == 0
    assert held == value
    assert not held.flags.writeable
    assert not np.shares_memory(held, value)


# --- P2d: what a cell's kept membrane holds -----------------------------------


def test_a_kept_membrane_holds_a_copy_that_the_caller_cannot_reach():
    # the morphology in a cell's kept membrane is msoaxon's checked copy,
    # with its mark: every array of it is its own, by value
    morph = dataclasses.replace(multi.with_dendrites())
    for field in dataclasses.fields(morph):
        value = getattr(morph, field.name)
        if isinstance(value, np.ndarray):
            object.__setattr__(morph, field.name, np.array(value))
    cell = Multi(morph=morph, membrane={"ais_cap_scale": 1.0})
    run_cell(cell)
    kept = models._resolve(cell).kw["mem"]
    assert kept.morph is not morph
    given = arrays_of(morph, [])
    for a in arrays_of(kept, []):
        assert not a.flags.writeable
        assert not any(np.shares_memory(a, b) for b in given)
    assert "_read" not in vars(morph)
    # and the caller's object is read again by the next run
    first = run_cell(cell)
    morph.g_klt[:] = morph.g_klt * 0.25
    fresh = Multi(
        morph=dataclasses.replace(morph), membrane=dict(cell.membrane)
    )
    assert not same(run_cell(fresh), first)
    assert same(run_cell(cell), run_cell(fresh))


# --- P3: a membrane is read only where a Multi runs ---------------------------


def test_a_two_refuses_mem_as_before_whatever_the_membrane_holds():
    mem = dataclasses.replace(multi.membrane(-68.0))
    object.__setattr__(mem, "rate", "no")
    with pytest.raises(ValueError, match="mem") as caught:
        msoaxon.run(Two(), "step", 1.0, 1.6, 500.0, 2.0, mem=mem)
    assert not isinstance(caught.value, TypeError)


# === the fourth review of #498 ================================================

# --- P1a: every public operation reads its cell anew, in a callback too -------

SETTINGS = {"ais_cap_scale": 1.0}
PAIR = (Event(0.2, 1, 30.0),)


def two_events(delay, amp):
    return (Event(0.0, 1, amp), Event(delay, 1, amp))


# every public function that takes a cell, with arguments that are quick
# and whose result moves with the cell's g_klt
OPERATIONS = {
    "coincident_threshold": lambda c: coincidence.coincident_threshold(c, 0.1),
    "coincident_threshold_curve": lambda c: (
        coincidence.coincident_threshold_curve(c, [0.0, 0.1], workers=1)
    ),
    "coincidence_window": lambda c: coincidence.coincidence_window(c, 1.2),
    "lowest_threshold": coincidence.lowest_threshold,
    "axon_spike_height": coincidence.axon_spike_height,
    "spike_probability": lambda c: coincidence.spike_probability(
        c, [0.0], 40.0, n_trials=3, workers=1
    ),
    "spiking_trials": lambda c: coincidence.spiking_trials(
        c, [PAIR, PAIR], workers=1
    ),
    "fibre_window": lambda c: coincidence.fibre_window(c, [0.0], workers=1),
    "prepulse_coincident_thresholds": lambda c: (
        coincidence.prepulse_coincident_thresholds(c, (-1.0,), workers=1)
    ),
    "soma_impedance": lambda c: resonance.soma_impedance(c, 200.0),
    "sine_threshold_current": lambda c: resonance.sine_threshold_current(
        c, 200.0, dur=10.0, rel_tol=0.05
    ),
    "epsg_train_threshold_conductance": lambda c: (
        resonance.epsg_train_threshold_conductance(
            c, 300.0, dur=10.0, rel_tol=0.05
        )
    ),
    "subthreshold_resonance_scan": lambda c: (
        resonance.subthreshold_resonance_scan(c, freqs=(200.0,), workers=1)
    ),
    "spike_resonance_scan": lambda c: resonance.spike_resonance_scan(
        c, freqs=(200.0,), workers=1, dur=10.0, rel_tol=0.05
    ),
    "epsg_resonance_scan": lambda c: resonance.epsg_resonance_scan(
        c, freqs=(300.0,), workers=1, dur=10.0, rel_tol=0.05
    ),
    "step_fires": lambda c: somatic.step_fires(c, 2000.0),
    "step_response": lambda c: somatic.step_response(c, 2000.0),
    "rheobase_current": somatic.rheobase_current,
    "ap_amplitude": lambda c: somatic.ap_amplitude(c, 3000.0),
    "passive_response": measure.passive_response,
    "train_resistance": measure.train_resistance,
    "run": lambda c: msoaxon.run(c, "step", 1.0, 1.6, 500.0, 2.0),
    "coincidence_window_edges": lambda c: coincidence.coincidence_window_edges(
        c, 1.2, events=PairSource(), delay_tol=0.05, rel_tol=0.01
    ),
    "spike_criterion": lambda c: coincidence.spike_criterion(
        c, coincidence.Relative(0.5)
    ),
    "bilateral_spike_probability": lambda c: (
        coincidence.bilateral_spike_probability(
            c, [0.0], n_trials=6, workers=1, g=12.0
        )
    ),
    "itd_tuning": lambda c: (
        coincidence.itd_tuning(c, [0.0], n_trials=6, g=0.5).probability
    ),
    "initiation_fractions": lambda c: initiation.initiation_fractions(
        c, t_end=30.0
    ),
    "best_frequency": lambda c: resonance.best_frequency(
        resonance.soma_impedance,
        c,
        (100.0, 200.0, 400.0),
        maximum=True,
        workers=1,
        key=abs,
    ),
}


def shown(value):
    # a result as text that is the same for the same numbers
    if isinstance(value, np.ndarray):
        return repr((value.shape, value.tolist()))
    if isinstance(value, tuple | list):
        return repr([shown(part) for part in value])
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return shown(
            [getattr(value, f.name) for f in dataclasses.fields(value)]
        )
    return repr(value)


def in_a_callback(operation, settings):
    """The operation's result for a cell that the callback has just changed,

    for a new cell of the same values (both from inside an enclosing
    run's callback), and for the cell as it was before.
    """
    morph = dataclasses.replace(multi.LUMPED)
    mem = multi.membrane(-68.0, morph=morph)
    keys = {"membrane": settings} if settings else {}
    cell = Multi(morph=morph, **keys)
    before = shown(operation(Multi(morph=dataclasses.replace(morph), **keys)))
    seen = []

    def change():
        if seen:
            return
        seen.append(before)
        object.__setattr__(morph, "g_klt", morph.g_klt * 0.25)
        seen.append(shown(operation(cell)))
        fresh = Multi(morph=dataclasses.replace(morph), **keys)
        seen.append(shown(operation(fresh)))

    trial(mem, change)
    return seen


@pytest.mark.parametrize(
    "settings", [None, SETTINGS], ids=["plain", "settings"]
)
@pytest.mark.parametrize("name", OPERATIONS)
def test_an_operation_in_a_callback_reads_its_cell_anew(name, settings):
    before, got, want = in_a_callback(OPERATIONS[name], settings)
    assert want != before  # (the result does move with what was changed)
    assert got == want


def test_a_threshold_search_in_a_callback_is_a_new_cell_s():
    # the fourth review's sample. The nested search gives what a new cell
    # with the changed morphology gives on this machine (main: 26.2792 on
    # every platform, the last digits differ between them), and not the
    # threshold of the cell as it was, 49.43
    morph = dataclasses.replace(multi.LUMPED)
    mem = multi.membrane(-68.0, morph=morph)
    cell = Multi(morph=morph)
    was = coincidence.coincident_threshold(
        Multi(morph=dataclasses.replace(morph)), 0.1
    )
    seen = []

    def change():
        if seen:
            return
        object.__setattr__(morph, "g_klt", morph.g_klt * 0.25)
        seen.append(coincidence.coincident_threshold(cell, 0.1))
        fresh = Multi(morph=dataclasses.replace(morph))
        seen.append(coincidence.coincident_threshold(fresh, 0.1))

    for _ in range(2):  # cold and warm
        del seen[:]
        object.__setattr__(morph, "g_klt", multi.LUMPED.g_klt)
        trial(mem, change)
        nested, fresh = seen
        assert nested == fresh
        assert nested == pytest.approx(26.2792, abs=1e-4)
        assert was == pytest.approx(49.4302, abs=1e-4)


def test_nothing_of_a_run_is_kept_where_another_call_can_find_it():
    # no copy of a run is held outside the run's own arguments: not per
    # thread, not in a module
    assert not hasattr(_checks, "copies")
    assert not hasattr(_checks, "one_reading")
    assert not hasattr(multi, "_read_shared")


# --- P1b: a caller's == never receives msoaxon's kept copy --------------------


class Recording(multi.Morphology):
    stored = []
    __hash__ = multi.Morphology.__hash__

    def __eq__(self, other):
        if type(other) is multi.Morphology:
            Recording.stored.append(other)
        return False


class Derived(multi.Morphology):
    pass


def of_class(kind):
    return kind(
        **{
            f.name: getattr(multi.LUMPED, f.name)
            for f in dataclasses.fields(kind)
        }
    )


KEPT = {
    "run": run_cell,
    "threshold": lambda c: coincidence.coincident_threshold(c, 0.1),
    "rheobase": somatic.rheobase_current,
}


@pytest.mark.parametrize("theirs_first", [True, False])
@pytest.mark.parametrize("name", KEPT)
def test_a_caller_s_equality_never_receives_the_kept_copy(name, theirs_first):
    models._membrane.cache_clear()
    morph = dataclasses.replace(multi.LUMPED)
    cells = [
        Multi(morph=of_class(Recording), membrane=SETTINGS),
        Multi(morph=morph, membrane=SETTINGS),
    ]
    if not theirs_first:
        cells.reverse()
    del Recording.stored[:]
    for cell in cells * 2:
        KEPT[name](cell)
    exact = cells[theirs_first]
    want = shown(KEPT[name](exact))
    for leaked in Recording.stored:
        assert leaked is morph  # (main's == was given the caller's own)
        assert "_read" not in vars(leaked)
    for leaked in Recording.stored:
        object.__setattr__(leaked, "g_ax", leaked.g_ax * 0.5)
    if Recording.stored:  # the caller's own object was changed: put back
        object.__setattr__(morph, "g_ax", multi.LUMPED.g_ax)
    assert shown(KEPT[name](exact)) == want


def test_the_fourth_review_s_leak_changes_no_result():
    models._membrane.cache_clear()
    morph = dataclasses.replace(multi.LUMPED)
    exact = Multi(morph=morph, membrane=SETTINGS)
    del Recording.stored[:]
    run_cell(Multi(morph=of_class(Recording), membrane=SETTINGS))
    want = run_cell(exact)
    for leaked in Recording.stored:
        if leaked is not morph:
            object.__setattr__(leaked, "g_ax", leaked.g_ax * 0.5)
    assert same(run_cell(exact), want)
    assert len(want[0]) == 274


def test_a_derived_morphology_changed_in_place_reaches_no_exact_one():
    # main's too: the kept membrane of a derived morphology holds that
    # object itself, and an equal Morphology itself was given it
    models._membrane.cache_clear()
    exact = Multi(morph=dataclasses.replace(multi.LUMPED), membrane=SETTINGS)
    want = run_cell(exact)
    models._membrane.cache_clear()
    theirs = of_class(Derived)
    run_cell(Multi(morph=theirs, membrane=SETTINGS))
    object.__setattr__(theirs, "g_ax", theirs.g_ax * 0.5)
    assert same(run_cell(exact), want)


# --- P2a: mso_axon reads a morphology that mem holds too once -----------------


def direct(mem, morph):
    return multi.mso_axon(
        "step", 0.0, 1.0, 1000.0, 3, Multi().model_type, 1.0, -68.0, 1,
        mem=mem, morph=morph,
    )  # fmt: skip


def test_mso_axon_reads_the_morphology_of_its_membrane_once():
    plain = dataclasses.replace(multi.LUMPED)
    want = direct(multi.membrane(-68.0, morph=plain), plain)
    morph = dataclasses.replace(multi.LUMPED)
    mem = multi.membrane(-68.0, morph=morph)
    object.__setattr__(morph, "labels", iter(morph.labels))
    assert same(direct(mem, morph), want)  # main: 119 samples
    assert len(want[0]) == 119


def test_labels_that_change_the_morphology_give_no_false_mismatch():
    class Labels(tuple):
        def __iter__(self):
            object.__setattr__(morph, "g_klt", morph.g_klt * 0.5)
            return tuple.__iter__(self)

    morph = dataclasses.replace(multi.LUMPED)
    mem = multi.membrane(-68.0, morph=morph)
    object.__setattr__(morph, "labels", Labels(morph.labels))
    assert len(direct(mem, morph)[0]) > 1


# --- P2b: a sparse pattern that cannot be made again is refused ---------------


def test_a_pattern_that_cannot_be_made_again_is_refused_by_name():
    morph = dataclasses.replace(
        multi.LUMPED, jac=sparse.eye_array(315, format="csc")
    )
    jac = morph.jac
    jac.indptr = np.frombuffer(jac.indptr[1:].tobytes(), dtype=jac.indptr.dtype)
    with pytest.raises(_checks.NotPlainError, match="jac") as caught:
        multi._read_once(morph)
    assert "Morphology" in str(caught.value)
    mem = multi.membrane(-68.0)
    with pytest.raises(_checks.NotPlainError, match="jac"):
        run(mem, Multi(morph=morph))


def test_the_shape_of_a_pattern_is_read_without_a_call_of_the_caller_s():
    class Shape(tuple):
        calls = 0

        def __iter__(self):
            Shape.calls += 1
            return tuple.__iter__(self)

        def __len__(self):
            Shape.calls += 1
            return tuple.__len__(self)

    jac = sparse.eye_array(3, format="csc")
    jac._shape = Shape((3, 3))
    Shape.calls = 0
    mem = dataclasses.replace(multi.membrane(-68.0))
    object.__setattr__(mem, "rate", jac)
    with pytest.raises(TypeError, match="rate"):
        multi._read_once(mem)
    assert Shape.calls == 0
    morph = dataclasses.replace(multi.LUMPED)
    object.__setattr__(morph, "jac", jac)
    with pytest.raises(_checks.NotPlainError, match="jac"):
        multi._read_once(morph)
    assert Shape.calls == 0


# --- P2c: one depth for the copy and for the check ----------------------------


def leaf_of(value):
    while type(value) is list:
        (value,) = value
    return value


def nested_in(deep, number):
    for _ in range(deep):
        number = [number]
    return number


def with_tau(deep, number):
    base = multi.membrane(-68.0)
    fits = base.fits._replace(ih_tau=nested_in(deep, number))
    return dataclasses.replace(base, fits=fits), lambda m: m.fits.ih_tau


def with_fast_a(deep, number):
    base = multi.membrane(-68.0, ih_two_gate=constants.IH_TWO_GATE_KHURANA_2011)
    gates = base.fits.two_gate
    fast = gates.fast._replace(a=nested_in(deep, number))
    fits = base.fits._replace(two_gate=gates._replace(fast=fast))
    return dataclasses.replace(
        base, fits=fits
    ), lambda m: m.fits.two_gate.fast.a


def with_gate(deep, number):
    base = multi.membrane(-60.0, rebalance_rest=True)
    gates = [nested_in(deep, number), *base.y0_gates[1:]]
    return dataclasses.replace(base, y0_gates=gates), lambda m: m.y0_gates[0]


@pytest.mark.parametrize("make", [with_tau, with_fast_a, with_gate])
@pytest.mark.parametrize("deep", range(58, 68))
def test_a_number_nested_as_deep_as_is_taken_is_copied(make, deep):
    number = np.array(1.5)
    try:
        mem, part = make(deep, number)
        own = multi._read_once(mem)
    except (TypeError, ValueError):
        return  # refused: nothing is shared
    leaf = leaf_of(part(own))
    assert leaf is not number
    number[()] = 5.0
    assert np.asarray(leaf_of(part(own))).ravel()[0] == 1.5


@pytest.mark.parametrize(("make", "most"), [(with_tau, 64), (with_fast_a, 62)])
def test_the_deepest_that_is_taken_is_what_it_was(make, most):
    # 64 lists in a part of the fits, counted from the part: the two
    # named tuples above a fast gate's `a` count
    mem, part = make(most, np.array(1.5))
    assert float(leaf_of(part(multi._read_once(mem)))) == 1.5
    with pytest.raises(_checks.TooDeepError, match="fits"):
        make(most + 1, np.array(1.5))


def test_what_a_copy_remembers_is_not_kept_by_a_copy_of_it():
    morph = dataclasses.replace(multi.LUMPED)
    own = multi._read_once(multi.membrane(-68.0, morph=morph))
    assert own.morph.__dict__["_of"] is morph
    again = pickle.loads(pickle.dumps(own.morph))  # noqa: S301
    for made in (copy.copy(own.morph), again):
        assert "_of" not in vars(made)
        assert "_read" not in vars(made)


# === the fifth review of #498 =================================================

# --- P1a: no key of the cache of membranes calls a caller's == or hash --------


class Match(type):
    def __hash__(cls):
        return hash(multi.Morphology)

    def __eq__(cls, other):
        return other is multi.Morphology or cls is other


class Matched(multi.Morphology, metaclass=Match):
    stored = []
    __hash__ = multi.Morphology.__hash__

    def __eq__(self, other):
        if type(other) is multi.Morphology:
            Matched.stored.append(other)
        return False


@pytest.mark.parametrize("theirs_first", [True, False])
@pytest.mark.parametrize("name", KEPT)
def test_a_class_that_says_it_is_morphology_gets_no_kept_copy(
    name, theirs_first
):
    models._membrane.cache_clear()
    morph = dataclasses.replace(multi.LUMPED)
    cells = [
        Multi(morph=of_class(Matched), membrane=SETTINGS),
        Multi(morph=morph, membrane=SETTINGS),
    ]
    if not theirs_first:
        cells.reverse()
    del Matched.stored[:]
    for cell in cells * 2:
        KEPT[name](cell)
    exact = cells[theirs_first]
    want = shown(KEPT[name](exact))
    assert not [m for m in Matched.stored if "_read" in vars(m)]
    for leaked in Matched.stored:
        if leaked is not morph:
            object.__setattr__(leaked, "g_ax", leaked.g_ax * 0.5)
    assert shown(KEPT[name](exact)) == want


def test_the_key_of_a_kept_membrane_begins_with_a_plain_whole_number():
    # what tells a Morphology itself from a class of the caller's in the
    # key is an int, which no code of the caller's compares or hashes
    models._membrane.cache_clear()
    seen = []
    real = models._membrane

    def spy(*args):
        seen.append(args)
        return real(*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models, "_membrane", spy)
        run_cell(Multi(morph=of_class(Matched), membrane=SETTINGS))
        run_cell(Multi(morph=multi.LUMPED, membrane=SETTINGS))
    firsts = [args[0] for args in seen]
    assert [type(first) for first in firsts] == [int, int]
    assert firsts[0] != firsts[1]


# --- P1b: what is given together is captured together -------------------------


def as_text(pattern):
    return repr(
        (pattern.shape, pattern.indptr.tolist(), pattern.indices.tolist())
    )


# every public function that can be given a membrane and a morphology
TOGETHER = {
    "mso_axon": lambda mem, morph: shown(direct(mem, morph)),
    "run mem= morph=": lambda mem, morph: shown(
        msoaxon.run(
            Multi(), "step", 0.0, 1.0, 1000.0, 1.0, mem=mem, morph=morph
        )
    ),
    "run cell's morph, mem=": lambda mem, morph: shown(
        msoaxon.run(Multi(morph=morph), "step", 0.0, 1.0, 1000.0, 1.0, mem=mem)
    ),
    "initial_state": lambda mem, morph: shown(
        multi.initial_state(morph, mem, -68.0)
    ),
    "jac_sparsity": lambda mem, morph: as_text(multi.jac_sparsity(morph, mem)),
}


class Once(tuple):
    """Labels that refuse to be read a second time."""

    def __iter__(self):
        if vars(self).get("read"):
            raise RuntimeError("the labels were read twice")
        self.read = True
        return tuple.__iter__(self)


def a_pair():
    morph = dataclasses.replace(multi.LUMPED)
    return multi.membrane(-68.0, morph=morph), morph


@pytest.mark.parametrize("name", TOGETHER)
def test_a_morphology_given_twice_is_read_once(name):
    want = TOGETHER[name](*a_pair())
    mem, morph = a_pair()
    object.__setattr__(morph, "labels", iter(morph.labels))
    assert TOGETHER[name](mem, morph) == want
    mem, morph = a_pair()
    object.__setattr__(morph, "labels", Once(morph.labels))
    assert TOGETHER[name](mem, morph) == want


@pytest.mark.parametrize("field", ["g_m", "g_klt"])
@pytest.mark.parametrize("name", TOGETHER)
def test_labels_cannot_change_the_membrane_of_the_same_call(name, field):
    want = TOGETHER[name](*a_pair())
    mem, morph = a_pair()

    def labels():
        value = mem.g_klt if field == "g_m" else mem.g_klt * 0.25
        object.__setattr__(mem, field, value)
        yield from multi.LUMPED.labels

    object.__setattr__(morph, "labels", labels())
    assert TOGETHER[name](mem, morph) == want


@pytest.mark.parametrize("name", TOGETHER)
def test_labels_cannot_change_the_morphology_of_the_same_call(name):
    want = TOGETHER[name](*a_pair())
    mem, morph = a_pair()

    def labels():
        object.__setattr__(morph, "g_klt", morph.g_klt * 0.25)
        object.__setattr__(morph, "cap", morph.cap * 2.0)
        yield from multi.LUMPED.labels

    object.__setattr__(morph, "labels", labels())
    assert TOGETHER[name](mem, morph) == want


# given a membrane alone: it and the morphology that it holds, together
ALONE = {
    "starts_at_rest": lambda mem: shown(multi.starts_at_rest(-68.0, mem)),
    "rest_jacobian": lambda mem: [
        shown(part) for part in multi.rest_jacobian(mem)
    ],
    "moves_klt": lambda mem: shown(multi.moves_klt(mem)),
    "check_built_now": lambda mem: shown(multi.check_built_now(mem)),
}


@pytest.mark.parametrize("field", ["g_m", "g_klt"])
@pytest.mark.parametrize("name", ALONE)
def test_labels_cannot_change_a_membrane_given_alone(name, field):
    want = ALONE[name](a_pair()[0])
    mem, morph = a_pair()

    def labels():
        value = mem.g_klt if field == "g_m" else mem.g_klt * 0.25
        object.__setattr__(mem, field, value)
        yield from multi.LUMPED.labels

    object.__setattr__(morph, "labels", labels())
    assert ALONE[name](mem) == want
    if name == "rest_jacobian":  # (the others' results do not show it)
        # the next call reads what it is now
        assert ALONE[name](mem) != want


def test_the_fifth_review_s_samples_of_a_shared_morphology():
    mem, morph = a_pair()
    object.__setattr__(morph, "labels", iter(morph.labels))
    t, _ = msoaxon.run(
        Multi(), "step", 0.0, 1.0, 1000.0, 1.0, mem=mem, morph=morph
    )
    assert len(t) == 119  # main's
    mem, morph = a_pair()

    def labels():
        object.__setattr__(mem, "g_m", mem.g_klt)
        yield from multi.LUMPED.labels

    object.__setattr__(morph, "labels", labels())
    assert multi.initial_state(morph, mem, -68.0).shape == (315,)  # main's


# --- P2a: where the copy stops, the object is refused -------------------------

LEAVES = {
    "float": lambda: 1.5,
    "int": lambda: 2,
    "numpy.float64": lambda: np.float64(1.5),
    "0-d array": lambda: np.array(1.5),
}


def tree_of(deep, leaf):
    inner = [leaf]
    tree = inner
    for _ in range(deep - 1):
        tree = [tree]
    return tree, inner


def in_tau(tree):
    base = multi.membrane(-68.0)
    made = dataclasses.replace(base, fits=base.fits._replace(ih_tau=tree))
    return made, lambda m: m.fits.ih_tau


def in_settings(tree):
    base = multi.membrane(-68.0)
    made = dataclasses.replace(base, settings=(("mine", tree),))
    return made, lambda m: m.settings[0][1]


def in_key(tree):
    made = dataclasses.replace(multi.LUMPED, key=("mine", tree))
    return made, lambda m: m.key[1]


@pytest.mark.parametrize("place", [in_tau, in_settings, in_key])
@pytest.mark.parametrize("leaf", LEAVES)
@pytest.mark.parametrize("deep", range(62, 69))
def test_a_list_as_deep_as_is_taken_is_never_shared(place, leaf, deep):
    tree, inner = tree_of(deep, LEAVES[leaf]())
    try:
        made, part = place(tree)
        own = multi._read_once(made)
    except (TypeError, ValueError):
        return  # refused: nothing is shared
    held = part(own)
    for _ in range(deep - 1):
        (held,) = held
    assert held is not inner
    inner[0] = 1234.0
    assert held[0] != 1234.0


@pytest.mark.parametrize("leaf", LEAVES)
def test_the_fifth_review_s_tree_of_plain_numbers(leaf):
    # 64 lists are taken and the copy is its own; 65 are refused as too
    # deep, when the object is made
    tree, inner = tree_of(64, LEAVES[leaf]())
    made, part = in_tau(tree)
    held = part(multi._read_once(made))
    for _ in range(63):
        (held,) = held
    inner[0] = 1234.0
    assert held[0] != 1234.0
    tree, inner = tree_of(65, LEAVES[leaf]())
    with pytest.raises(_checks.TooDeepError, match="fits"):
        in_tau(tree)


def test_a_list_set_too_deep_after_the_object_was_made_is_refused_when_read():
    tree, _ = tree_of(65, 1.5)
    base = multi.membrane(-68.0)
    mem = dataclasses.replace(base)
    object.__setattr__(mem, "fits", base.fits._replace(ih_tau=tree))
    with pytest.raises(_checks.TooDeepError, match="fits"):
        multi.starts_at_rest(-68.0, mem)
    with pytest.raises(_checks.TooDeepError, match="fits"):
        run(mem)


# --- P2b: a sparse pattern is made again when the object is made, too ---------


def unfitting():
    morph = dataclasses.replace(
        multi.LUMPED, jac=sparse.eye_array(315, format="csc")
    )
    jac = morph.jac
    jac.indptr = np.frombuffer(jac.indptr[1:].tobytes(), dtype=jac.indptr.dtype)
    return morph, jac


def test_a_pattern_that_cannot_be_made_again_makes_no_morphology():
    _, jac = unfitting()
    with pytest.raises(_checks.NotPlainError, match="jac") as caught:
        dataclasses.replace(multi.LUMPED, jac=jac)
    assert "Morphology" in str(caught.value)


def test_a_morphology_with_such_a_pattern_makes_no_membrane():
    morph, _ = unfitting()
    mem = multi.membrane(-68.0)
    with pytest.raises(_checks.NotPlainError, match="jac"):
        dataclasses.replace(mem, morph=morph)
    with pytest.raises(_checks.NotPlainError, match="jac"):
        multi.membrane(-68.0, morph=morph)
    cell = Multi(morph=morph)  # a cell does not read its morphology
    with pytest.raises(_checks.NotPlainError, match="jac"):
        run_cell(cell)  # its first use does


def test_a_pattern_of_another_shape_object_makes_no_morphology():
    class Shape(tuple):
        calls = 0

        def __iter__(self):
            Shape.calls += 1
            return tuple.__iter__(self)

    jac = sparse.csc_array(multi.LUMPED.jac)
    jac._shape = Shape(jac._shape)
    Shape.calls = 0
    with pytest.raises(_checks.NotPlainError, match="jac"):
        dataclasses.replace(multi.LUMPED, jac=jac)
    assert Shape.calls == 0


def test_a_morphology_made_of_a_good_pattern_keeps_it_as_before():
    # (what the check makes again is not what the object then holds)
    made = dataclasses.replace(multi.LUMPED)
    assert made.jac is multi.LUMPED.jac
    again = dataclasses.replace(
        multi.LUMPED, jac=sparse.csc_array(multi.LUMPED.jac.toarray())
    )
    assert (again.jac != multi.LUMPED.jac).nnz == 0


# === the sixth review of #498 =================================================

# --- P1a: the cell is captured with its membrane and morphology ---------------


def together(cell, mem):
    return shown(msoaxon.run(cell, "step", 0.0, 1.0, 1000.0, 1.0, mem=mem))


CELL_FIELDS = {
    "morph": dataclasses.replace(multi.LUMPED, g_klt=multi.LUMPED.g_klt * 0.25),
    "v0": -62.0,
    "model_type": "passive",
    "tol": 1e-3,
}


@pytest.mark.parametrize("field", CELL_FIELDS)
def test_labels_cannot_change_the_cell_of_the_same_run(field):
    mem, morph = a_pair()
    want = together(Multi(morph=morph), mem)
    mem, morph = a_pair()
    cell = Multi(morph=morph)

    def labels():
        object.__setattr__(cell, field, CELL_FIELDS[field])
        yield from multi.LUMPED.labels

    object.__setattr__(morph, "labels", labels())
    assert together(cell, mem) == want
    # (the change is one that shows: a run of such a cell is another)
    if field != "morph":  # (that one no longer fits the membrane)
        mem, morph = a_pair()
        changed = dataclasses.replace(
            Multi(morph=morph), **{field: CELL_FIELDS[field]}
        )
        assert together(changed, mem) != want


def test_the_sixth_review_s_samples_of_a_cell_changed_by_labels():
    for field, value in (("v0", -62.0), ("model_type", "passive")):
        mem, morph = a_pair()
        cell = Multi(morph=morph)

        def labels(cell=cell, field=field, value=value):
            object.__setattr__(cell, field, value)
            yield from multi.LUMPED.labels

        object.__setattr__(morph, "labels", labels())
        t, x = msoaxon.run(cell, "step", 0.0, 1.0, 1000.0, 1.0, mem=mem)
        assert len(t) == 119
        assert x[0, 0] == -68.0


# --- P1b: a caller's executor is given nothing that a cache keeps -------------


class Keeping(futures.ThreadPoolExecutor):
    """An executor of the caller's that keeps what its tasks are given."""

    def submit(self, fn, *args, **kwargs):
        self.kept.append(args)
        return super().submit(fn, *args, **kwargs)


def bundles_in(value, found, seen):
    # every Membrane and Morphology that a task's data holds
    if id(value) in seen:
        return found
    seen.add(id(value))
    if isinstance(value, multi.Membrane | multi.Morphology):
        found.append(value)
        if isinstance(value, multi.Membrane):
            bundles_in(value.morph, found, seen)
    elif isinstance(value, dict):
        for part in value.values():
            bundles_in(part, found, seen)
    elif isinstance(value, tuple | list):
        for part in value:
            bundles_in(part, found, seen)
    return found


# every public function that takes a cell and an executor, quick
EXECUTORS = {
    "fibre_window": lambda c, pool: coincidence.fibre_window(
        c, [0.0], executor=pool
    ),
    "itd_tuning": lambda c, pool: (
        coincidence.itd_tuning(
            c, [0.0], n_trials=6, g=0.5, executor=pool
        ).probability
    ),
    "coincident_threshold_curve": lambda c, pool: (
        coincidence.coincident_threshold_curve(c, [0.0, 0.1], executor=pool)
    ),
    "spike_probability": lambda c, pool: coincidence.spike_probability(
        c, [0.0], 40.0, n_trials=3, executor=pool
    ),
    "spiking_trials": lambda c, pool: coincidence.spiking_trials(
        c, [PAIR, PAIR], executor=pool
    ),
    "bilateral_spike_probability": lambda c, pool: (
        coincidence.bilateral_spike_probability(
            c, [0.0], n_trials=6, executor=pool, g=12.0
        )
    ),
    "prepulse_coincident_thresholds": lambda c, pool: (
        coincidence.prepulse_coincident_thresholds(c, (-1.0,), executor=pool)
    ),
    "best_frequency": lambda c, pool: resonance.best_frequency(
        resonance.soma_impedance,
        c,
        (100.0, 200.0, 400.0),
        maximum=True,
        executor=pool,
        key=abs,
    ),
    "subthreshold_resonance_scan": lambda c, pool: (
        resonance.subthreshold_resonance_scan(c, freqs=(200.0,), executor=pool)
    ),
    "spike_resonance_scan": lambda c, pool: resonance.spike_resonance_scan(
        c, freqs=(200.0,), executor=pool, dur=10.0, rel_tol=0.05
    ),
    "epsg_resonance_scan": lambda c, pool: resonance.epsg_resonance_scan(
        c, freqs=(300.0,), executor=pool, dur=10.0, rel_tol=0.05
    ),
}


def test_every_function_with_a_cell_and_an_executor_is_in_the_list():
    found = set()
    for module in (coincidence, initiation, measure, resonance, somatic):
        for name, fn in vars(module).items():
            if name.startswith("_") or not inspect.isfunction(fn):
                continue
            if fn.__module__ != module.__name__:
                continue
            given = inspect.signature(fn).parameters
            # by name, or among further keywords that are handed on
            takes = "executor" in given or any(
                p.kind is p.VAR_KEYWORD for p in given.values()
            )
            if "cell" in given and takes:
                found.add(name)
    assert found == set(EXECUTORS)


@pytest.mark.parametrize(
    "settings", [None, SETTINGS], ids=["plain", "settings"]
)
@pytest.mark.parametrize("name", EXECUTORS)
def test_a_caller_s_executor_is_given_no_copy_that_is_kept(name, settings):
    morph = dataclasses.replace(multi.LUMPED)
    cell = Multi(morph=morph, membrane=settings)
    want = shown(OPERATIONS[name](cell))
    first = shown(run_cell(cell))
    with Keeping(2) as pool:
        pool.kept = []
        assert shown(EXECUTORS[name](cell, pool)) == want
    held = bundles_in(pool.kept, [], set())
    assert pool.kept and held
    for bundle in held:
        assert "_read" not in vars(bundle)
        if isinstance(bundle, multi.Morphology):  # what a change would show
            object.__setattr__(bundle, "g_ax", bundle.g_ax * 0.5)
            object.__setattr__(bundle, "g_klt", bundle.g_klt * 0.25)
    assert shown(run_cell(cell)) == first
    assert shown(OPERATIONS[name](cell)) == want


def test_the_sixth_review_s_sample_of_an_executor():
    morph = dataclasses.replace(multi.LUMPED)
    cell = Multi(morph=morph, membrane={"ais_cap_scale": 1.0})
    before = run_cell(cell)
    with Keeping(2) as pool:
        pool.kept = []
        resonance.subthreshold_resonance_scan(
            cell, freqs=(200.0,), executor=pool
        )
    stored = pool.kept[0][0][1].kw["morph"]
    assert stored is not morph
    object.__setattr__(stored, "g_ax", stored.g_ax * 0.5)
    after = run_cell(cell)
    assert len(before[0]) == len(after[0]) == 274
    assert shown(after) == shown(before)


# --- P1c: a cell of a class of the caller's and the kept membranes ------------


class Custom(Multi):
    pass


@pytest.mark.parametrize("name", KEPT)
def test_a_derived_cell_s_morphology_is_not_what_an_exact_cell_is_given(name):
    models._membrane.cache_clear()
    morph = dataclasses.replace(multi.LUMPED)
    other = dataclasses.replace(morph)
    want = shown(KEPT[name](Multi(morph=other, membrane=SETTINGS)))
    models._membrane.cache_clear()
    KEPT[name](Custom(morph=morph, membrane=SETTINGS))
    object.__setattr__(morph, "g_ax", morph.g_ax * 0.5)
    object.__setattr__(morph, "g_klt", morph.g_klt * 0.25)
    assert shown(KEPT[name](Multi(morph=other, membrane=SETTINGS))) == want
    # and the derived cell is read as it is now
    changed = shown(KEPT[name](Custom(morph=morph, membrane=SETTINGS)))
    assert changed != want
    assert changed == shown(
        KEPT[name](Multi(morph=dataclasses.replace(morph), membrane=SETTINGS))
    )


@pytest.mark.parametrize(
    "settings", [None, SETTINGS], ids=["plain", "settings"]
)
@pytest.mark.parametrize("kind", [Multi, Custom])
def test_a_cell_s_morphology_is_read_once_in_a_run(kind, settings):
    want = shown(run_cell(Multi(membrane=settings)))
    morph = dataclasses.replace(multi.LUMPED)
    object.__setattr__(morph, "labels", Once(morph.labels))
    assert shown(run_cell(kind(morph=morph, membrane=settings))) == want


# --- P2: every object is checked before any is converted ----------------------


@pytest.mark.parametrize("name", [*TOGETHER, *ALONE])
def test_every_number_is_checked_before_labels_are_read(name):
    mem, morph = a_pair()

    def labels():
        raise LookupError("labels first")
        yield

    object.__setattr__(mem, "rate", True)
    object.__setattr__(morph, "labels", labels())
    with pytest.raises(TypeError, match=r"rate of Membrane\(\)"):
        if name in TOGETHER:
            TOGETHER[name](mem, morph)
        else:
            ALONE[name](mem)


@pytest.mark.parametrize("name", TOGETHER)
def test_a_morphology_s_numbers_are_checked_before_a_membrane_s_labels(name):
    mem, morph = a_pair()
    apart = dataclasses.replace(multi.LUMPED)

    def labels():
        raise LookupError("labels first")
        yield

    object.__setattr__(morph, "labels", labels())
    object.__setattr__(apart, "n", 45.5)
    with pytest.raises((TypeError, ValueError), match=r"n of Morphology\(\)"):
        TOGETHER[name](mem, apart)


# === the seventh review of #498 ===============================================

# --- P1a: an executor is handed nothing that a later run computes with --------


class LookedError(Exception):
    """Raised by an executor that only looks at what it is handed."""


class Handed:
    """An executor of the caller's that keeps what its map is handed."""

    stops = False

    def map(self, fn, *iterables, **kwargs):
        tasks = [list(tasks) for tasks in iterables]
        vars(self).setdefault("handed", []).append((fn, tasks))
        if self.stops:
            raise LookedError
        return super().map(fn, *tasks, **kwargs)


class Threads(Handed, futures.ThreadPoolExecutor):
    pass


class Processes(Handed, futures.ProcessPoolExecutor):
    pass


class Looking(Processes):
    stops = True  # before anything is pickled or a process is started


def reachable(value, found, seen):
    # every Membrane and Morphology in what an executor was handed: in
    # tuples, lists, dicts and the fields of msoaxon's own objects
    if id(value) in seen:
        return found
    seen.add(id(value))
    if isinstance(value, multi.Membrane | multi.Morphology):
        found.append(value)
    if isinstance(value, dict):
        parts = list(value.values())
    elif isinstance(value, tuple | list):
        parts = list(value)
    elif type(value).__module__.startswith("msoaxon."):
        parts = list(getattr(value, "__dict__", {}).values())
    else:
        parts = []
    for part in parts:
        reachable(part, found, seen)
    return found


class Unmoved:
    """An object of the caller's, in a key, that refuses to be copied."""

    def __copy__(self):
        raise AssertionError("the caller's object was asked for a copy")

    def __deepcopy__(self, memo):
        raise AssertionError("the caller's object was asked for a deep copy")


def own_key():
    return (Unmoved(), types.MappingProxyType({}))  # (that one: no pickle)


def lumped(**fields):
    return dataclasses.replace(multi.LUMPED, **fields)


# the cells whose runs keep something: a membrane between calls, or a
# checked morphology during one
BOUND = {
    "default morphology": lambda: Multi(membrane=SETTINGS),
    "its own morphology": lambda: Multi(morph=lumped(), membrane=SETTINGS),
    "no settings": lambda: Multi(morph=lumped()),
    "a derived cell": lambda: Custom(morph=lumped(), membrane=SETTINGS),
    "a caller's key": lambda: Multi(
        morph=lumped(key=own_key()), membrane=SETTINGS
    ),
}

CHANGES = (("g_klt", 0.25), ("g_ax", 0.5), ("cap", 2.0))


def spoiled(handed, cell):
    """Changes every Membrane and Morphology that an executor was handed.

    Returns those that msoaxon keeps, which are left as they are: the
    membrane of the cell between calls with its morphology, and the
    default morphology.
    """
    kept = [multi.LUMPED, *reachable(models._resolve(cell).kw, [], set())]
    found = reachable(handed, [], set())
    assert found  # (the tasks do hold a membrane or a morphology)
    ours = [b for b in found if any(b is own for own in kept)]
    ours += [b for b in found if "_read" in vars(b) and b not in ours]
    if not ours:
        for bundle in found:
            for field, by in CHANGES:
                if hasattr(bundle, field):
                    value = getattr(bundle, field) * by
                    object.__setattr__(bundle, field, value)
    return ours


@pytest.mark.parametrize("pool", [Threads, Looking])
@pytest.mark.parametrize("kind", BOUND)
@pytest.mark.parametrize("name", EXECUTORS)
def test_an_executor_is_handed_nothing_that_a_later_run_computes_with(
    name, kind, pool
):
    models._membrane.cache_clear()
    cell = BOUND[kind]()
    first = shown(run_cell(cell))
    want = shown(OPERATIONS[name](cell)) if pool is Threads else None
    with pool(1) as held:
        if pool is Looking:
            with pytest.raises(LookedError):
                EXECUTORS[name](cell, held)
        else:  # run by the caller's threads, the result is the same
            assert shown(EXECUTORS[name](cell, held)) == want
    try:
        assert spoiled(held.handed, cell) == []
        assert shown(run_cell(cell)) == first
        if want is not None:
            assert shown(OPERATIONS[name](cell)) == want
    finally:
        models._membrane.cache_clear()
    assert shown(run_cell(cell)) == first


def test_both_passes_of_a_scan_are_handed_copies():
    cell = Multi(membrane=SETTINGS)
    first = shown(run_cell(cell))
    with Threads(1) as pool:
        resonance.best_frequency(
            resonance.soma_impedance,
            cell,
            (50.0, 200.0, 800.0),  # (the largest is between them)
            maximum=True,
            executor=pool,
            key=abs,
            n_fine=2,
        )
    assert len(pool.handed) == 2  # (the coarse pass and the fine one)
    assert spoiled(pool.handed, cell) == []
    assert shown(run_cell(cell)) == first


def test_trials_of_a_fixed_list_of_events_are_handed_copies():
    cell = Multi(membrane=SETTINGS)
    first = shown(run_cell(cell))
    with Threads(1) as pool:
        coincidence.spike_probability(
            cell, [0.0], 40.0, n_trials=3, executor=pool, events=PAIR
        )
    assert spoiled(pool.handed, cell) == []
    assert shown(run_cell(cell)) == first


@pytest.mark.parametrize("kind", ["default morphology", "its own morphology"])
def test_a_real_process_pool_of_the_caller_s_is_handed_copies(kind):
    # the seventh review's sample: a pool sees its tasks before the pickle
    models._membrane.cache_clear()
    cell = BOUND[kind]()
    first = run_cell(cell)
    with Processes(1) as pool:
        got = resonance.subthreshold_resonance_scan(
            cell, freqs=(200.0,), executor=pool
        )
    want = resonance.subthreshold_resonance_scan(
        cell, freqs=(200.0,), workers=1
    )
    assert shown(got) == shown(want)
    assert spoiled(pool.handed, cell) == []
    assert len(first[0]) == len(run_cell(cell)[0]) == 274
    assert shown(run_cell(cell)) == shown(first)


# --- P1b: what a caller's callback is given is the caller's own ---------------


def test_a_custom_function_of_best_frequency_shares_the_caller_s_list():
    # the seventh review's sample: one list for all runs, as in 1.x
    log = []
    cell = Multi()
    other = object()

    def record(given, f, *, log, other):
        assert given is cell
        assert other is own
        log.append(f)
        return len(log)

    own = other
    with futures.ThreadPoolExecutor(1) as pool:
        result = resonance.best_frequency(
            record,
            cell,
            (100.0, 200.0),
            maximum=True,
            executor=pool,
            kw={"log": log, "other": other},
        )
    assert list(result.values) == [1, 2]
    assert result.f_best == 200.0
    assert log == [100.0, 200.0]


class Closed:
    """A callable of the caller's that refuses to show its attributes."""

    def __getattribute__(self, name):
        if name == "__dict__":
            raise LookupError("the caller's object was looked into")
        return object.__getattribute__(self, name)


class ClosedFunction(Closed):
    def __call__(self, cell, f, **kw):
        return f


class ClosedSource(Closed):
    def __call__(self, delay, amp):
        return two_events(delay, amp)


def test_a_custom_function_of_best_frequency_is_not_looked_into():
    nested = []
    nested.append(nested)
    cell = Multi()
    with futures.ThreadPoolExecutor(1) as pool:
        for fn, kw in (
            (ClosedFunction(), {}),
            (lambda cell, f, **kw: f, {"nested": nested}),
        ):
            result = resonance.best_frequency(
                fn, cell, (200.0,), maximum=True, executor=pool, kw=kw
            )
            assert result.value == 200.0


def test_an_events_source_is_not_looked_into():
    want = coincidence.coincident_threshold_curve(
        Multi(), [0.1], workers=1, events=two_events
    )
    with futures.ThreadPoolExecutor(1) as pool:
        got = coincidence.coincident_threshold_curve(
            Multi(), [0.1], executor=pool, events=ClosedSource()
        )
    assert shown(got) == shown(want)


# --- P1c: the cell and its morphology are captured before a setting is read ---


class Armed(str):
    """A name of a class of the caller's that acts once when it is used."""

    __slots__ = ("act",)

    def fire(self):
        act, self.act = getattr(self, "act", None), None
        if act is not None:
            act()

    def __hash__(self):
        self.fire()
        return str.__hash__(self)

    def __eq__(self, other):
        self.fire()
        return str.__eq__(self, other)

    def __ne__(self, other):
        return not self == other


def quartered(morph, fired):
    def act():
        fired.append(True)
        object.__setattr__(morph, "g_klt", morph.g_klt * 0.25)

    return act


@pytest.mark.parametrize("name", OPERATIONS)
def test_a_setting_s_name_cannot_change_the_morphology_of_its_cell(name):
    operation = OPERATIONS[name]
    want = shown(operation(Multi(morph=lumped(), membrane=SETTINGS)))
    models._membrane.cache_clear()
    morph, fired = lumped(), []
    key = Armed("ais_cap_scale")
    cell = Multi(morph=morph, membrane={key: 1.0})
    key.act = quartered(morph, fired)
    assert shown(operation(cell)) == want
    assert fired  # (the name was used, and the morphology changed)
    changed = Multi(morph=lumped(g_klt=morph.g_klt), membrane=SETTINGS)
    assert shown(operation(changed)) != want


def test_the_seventh_review_s_threshold_with_a_setting_s_name():
    want = coincidence.coincident_threshold(
        Multi(morph=lumped(), membrane=SETTINGS), 0.1
    )
    models._membrane.cache_clear()
    morph, fired = lumped(), []
    key = Armed("ais_cap_scale")
    cell = Multi(morph=morph, membrane={key: 1.0})
    key.act = quartered(morph, fired)
    assert coincidence.coincident_threshold(cell, 0.1) == want
    assert fired


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "warm"])
def test_settings_that_were_replaced_cannot_change_the_morphology(warm):
    # the settings of a made cell, replaced by an object that acts when
    # it is read: what was captured before is computed with
    models._membrane.cache_clear()
    morph = lumped()
    cell = Multi(morph=morph, membrane=SETTINGS)
    want = coincidence.coincident_threshold(
        Multi(morph=lumped(), membrane=SETTINGS), 0.1
    )
    if warm:
        assert coincidence.coincident_threshold(cell, 0.1) == want

    class Settings:
        def __iter__(self):
            object.__setattr__(morph, "g_klt", multi.LUMPED.g_klt * 0.25)
            return iter(SETTINGS.items())

    object.__setattr__(cell, "membrane", Settings())
    assert coincidence.coincident_threshold(cell, 0.1) == want
    fresh = Multi(morph=lumped(g_klt=morph.g_klt), membrane=SETTINGS)
    assert coincidence.coincident_threshold(fresh, 0.1) != want


def test_the_keywords_of_best_frequency_cannot_change_its_cell():
    def best(cell, kw):
        return resonance.best_frequency(
            resonance.soma_impedance,
            cell,
            (200.0,),
            maximum=True,
            key=abs,
            workers=1,
            kw=kw,
        ).value

    cell = Multi(morph=lumped())
    changed = lumped(g_klt=multi.LUMPED.g_klt * 0.25)

    class Keywords(dict):
        def __bool__(self):
            object.__setattr__(cell, "morph", changed)
            return True

    want = best(Multi(morph=lumped()), {})
    assert best(cell, Keywords()) == want
    assert best(Multi(morph=changed), {}) != want


@pytest.mark.parametrize("what", ["v0", "morph", "mem"])
def test_a_keyword_s_name_cannot_change_the_cell_of_a_run(what):
    # a name of the caller's own class is compared when msoaxon looks
    # for the keywords that it knows: the cell, its morphology and the
    # membrane of the run were captured before
    mem, morph = a_pair()
    cell = Multi(morph=morph)
    want = together(Multi(morph=lumped()), a_pair()[0])
    used = []

    class Name(str):
        __slots__ = ()
        __hash__ = str.__hash__

        def __eq__(self, other):
            # (Python's own binding compares it with run's arguments)
            if type(other) is str and str.__eq__(other, "mem") and not used:
                used.append(True)
                if what == "v0":
                    object.__setattr__(cell, "v0", -62.0)
                elif what == "morph":
                    object.__setattr__(morph, "g_ax", morph.g_ax * 0.5)
                else:
                    object.__setattr__(mem, "g_klt", mem.g_klt * 0.25)
            return str.__eq__(self, other)

    name = Name("mem")
    t, x = msoaxon.run(cell, "step", 0.0, 1.0, 1000.0, 1.0, **{name: mem})
    assert used
    assert shown((t, x)) == want
    if what == "morph":  # (the change is one that shows)
        other = lumped(g_ax=morph.g_ax)
        again = multi.membrane(-68.0, morph=other)
        assert together(Multi(morph=other), again) != want
    if what == "mem":
        again = dataclasses.replace(a_pair()[0], g_klt=mem.g_klt)
        assert together(Multi(morph=again.morph), again) != want
    assert len(t) == 119
    assert x[0, 0] == -68.0


def test_a_parameter_s_name_cannot_change_a_two():
    value = inspect.signature(two.get_params).parameters["gNa2"].default
    want = shown(run_cell(Two(params={"gNa2": value})))
    name = Armed("gNa2")
    cell = Two(params={name: value})
    name.act = lambda: object.__setattr__(cell, "v0", -50.0)
    assert shown(run_cell(cell)) == want
    assert getattr(name, "act", None) is None
    assert shown(run_cell(Two(v0=-50.0, params={"gNa2": value}))) != want


CAPTURES = {"_enter", "_resolve", "_captured", "_scan_on"}
# what may be called for an argument of the capturing call: neither
# reads a value of the caller's (_dispatch._keyword, resonance._given)
ARGUMENTS = {"_keyword", "_given"}
# what a function does before it captures its cell, and why that runs
# nothing of the caller's
BEFORE = {
    # it raises: nothing is computed
    "calibrated_gna2": "if not isinstance(cell, models.Two):",
    # a plain number by then (the wrapper that checks the numbers)
    "itd_tuning": "if kw.get('repeats', 1) != 1:",
    # by identity: nothing of fn is called
    "best_frequency": "ours = any((fn is own for own in _ON_CELL))",
}
ONLY_BINDS = (ast.Name, ast.Tuple, ast.Dict, ast.Constant, ast.expr_context)
ACTS = (ast.Call, ast.Compare, ast.BoolOp, ast.IfExp, ast.Subscript)


def place(node):
    return (node.lineno, node.col_offset)


def capture_of(stmt):
    found = [
        node
        for node in ast.walk(stmt)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", getattr(node.func, "id", "")) in CAPTURES
    ]
    return min(found, key=place) if found else None


def before_capture(fn):
    """What fn does before it captures its cell, as source text."""
    body = fn.body
    if isinstance(body[0], ast.Expr) and isinstance(
        body[0].value, ast.Constant
    ):
        body = body[1:]
    early = []
    for stmt in body:
        capture = capture_of(stmt)
        if capture is None:
            binds = isinstance(stmt, ast.Assign | ast.AnnAssign) and all(
                isinstance(node, ONLY_BINDS) for node in ast.walk(stmt.value)
            )
            if not binds:
                early.append(ast.unparse(stmt).splitlines()[0])
            continue
        # in the capturing statement: what is evaluated before the call,
        # to its left or among its own arguments
        inside = {id(node) for node in ast.walk(capture)} - {id(capture)}
        early += [
            ast.unparse(node)
            for node in ast.walk(stmt)
            if isinstance(node, ACTS)
            and (place(node) < place(capture) or id(node) in inside)
            and not any(sub is capture for sub in ast.walk(node))
            and getattr(getattr(node, "func", None), "id", "") not in ARGUMENTS
        ]
        return early
    return [*early, "(no capture)"]


def test_the_body_of_every_public_function_captures_its_cell_first():
    # the statements of run and of each function's own body; the
    # decorators that validate arguments are not walked, and they can
    # hash a keyword's name before the body is entered (#519)
    wrong = {}
    for module in (
        coincidence,
        initiation,
        measure,
        resonance,
        somatic,
        _dispatch,
    ):
        tree = ast.parse(inspect.getsource(module))
        for fn in tree.body:
            if not isinstance(fn, ast.FunctionDef) or fn.name.startswith("_"):
                continue
            if module is _dispatch and fn.name != "run":
                continue
            given = [a.arg for a in (*fn.args.args, *fn.args.kwonlyargs)]
            if "cell" not in given:
                continue
            early = [
                line
                for line in before_capture(fn)
                if line != BEFORE.get(fn.name)
            ]
            if early:
                wrong[fn.name] = early
    assert wrong == {}


# --- P1d: the cell's own node, which the sixth review's test let go -----------


@pytest.mark.parametrize("node", [0, 46])
def test_labels_cannot_change_the_node_of_the_cell_of_the_same_run(node):
    mem, morph = a_pair()
    cell = Multi(morph=morph)

    def labels():
        # (a run with such a node is refused: "node must be 1..45")
        object.__setattr__(cell, "node", node)
        yield from multi.LUMPED.labels

    object.__setattr__(morph, "labels", labels())
    t, _ = msoaxon.run(cell, "step", 0.0, 1.0, 1000.0, 1.0, mem=mem)
    assert len(t) == 119
    with pytest.raises(ValueError, match=r"node must be 1\.\.45"):
        msoaxon.run(cell, "step", 0.0, 1.0, 1000.0, 1.0, mem=a_pair()[0])


# --- P2: every array's dtype is checked before any labels are read ------------


def raising_labels():
    raise LookupError("labels first")
    yield


def retyped(name, dtype):
    def change(bundle):
        value = getattr(bundle, name)
        object.__setattr__(bundle, name, value.astype(dtype))

    return change


def as_a_list_of_ints(mem):
    object.__setattr__(mem, "g_klt", [1] * 45)


def with_gates(mem):
    gates = tuple(np.zeros(45, np.float32) for _ in range(3))
    object.__setattr__(mem, "y0_gates", gates)


def with_rest(mem):
    object.__setattr__(mem, "v_rest", np.full(45, -68.0, np.float32))


def with_g_m(mem):
    object.__setattr__(mem, "g_m", np.zeros(45, np.float32))


# a membrane's array of another dtype, and the message that names it
WRONG_ARRAYS = {
    "g_klt bool": (retyped("g_klt", bool), "g_klt must hold float64"),
    "g_klt float32": (retyped("g_klt", np.float32), "g_klt must hold float64"),
    "g_klt object": (retyped("g_klt", object), "g_klt must hold float64"),
    "g_klt str": (retyped("g_klt", str), "g_klt must hold float64"),
    "g_klt list": (as_a_list_of_ints, "g_klt must hold float64"),
    "cap float32": (retyped("cap", np.float32), "cap must hold float64"),
    "na_vhalf int": (retyped("na_vhalf", int), "na_vhalf must hold float64"),
    "vlk float32": (retyped("vlk", np.float32), "vlk must hold float64"),
    "y0_gates": (with_gates, "y0_gates must hold float64"),
    "v_rest": (with_rest, "v_rest must hold float64"),
    "g_m": (with_g_m, "g_m must hold float64"),
}


@pytest.mark.parametrize("wrong", WRONG_ARRAYS)
@pytest.mark.parametrize("name", [*TOGETHER, *ALONE])
def test_an_array_s_dtype_is_checked_before_labels_are_read(name, wrong):
    change, message = WRONG_ARRAYS[wrong]
    for labels in (None, raising_labels):
        mem, morph = a_pair()
        change(mem)
        if labels is not None:
            object.__setattr__(morph, "labels", labels())
        with pytest.raises(TypeError, match=message):
            if name in TOGETHER:
                TOGETHER[name](mem, morph)
            else:
                ALONE[name](mem)


# an array of a second morphology, given beside a membrane with its own
WRONG_APART = {
    "cap float32": (retyped("cap", np.float32), "cap must hold float64"),
    "g_ax int": (retyped("g_ax", int), "g_ax must hold float64"),
    "parent float": (retyped("parent", float), "parent must hold integers"),
    "child bool": (retyped("child", bool), "child must hold integers"),
}


@pytest.mark.parametrize("wrong", WRONG_APART)
@pytest.mark.parametrize("name", TOGETHER)
def test_a_second_morphology_s_dtype_is_checked_before_labels(name, wrong):
    change, message = WRONG_APART[wrong]
    mem, morph = a_pair()
    apart = lumped()
    change(apart)
    object.__setattr__(morph, "labels", raising_labels())
    with pytest.raises(TypeError, match=message):
        TOGETHER[name](mem, apart)


# --- the eighth review of #498 ---------------------------------------------


PRIVATE = ["_seen"]


def refusal(cell, name):
    with pytest.raises(TypeError) as caught:
        msoaxon.run(cell, "step", 0.0, 1.0, 1000.0, 1.0, **{name: None})
    return str(caught.value)


@pytest.mark.parametrize("cell", [Multi(), Two()], ids=["Multi", "Two"])
def test_a_private_name_of_run_s_is_refused_as_any_unknown_keyword(cell):
    # main's text and its list of names, not Python's "multiple values"
    # for what run hands its own _run
    want = refusal(cell, "_nothing")
    assert "unexpected keyword argument '_nothing'" in want
    for name in PRIVATE:
        assert refusal(cell, name) == want.replace("_nothing", name)


def test_run_hands_nothing_of_its_own_by_a_keyword_s_name():
    # every private parameter of _run is positional only, so that no
    # keyword of a caller's can meet it
    ps = inspect.signature(_dispatch._run).parameters.values()
    private = [p for p in ps if p.name.startswith("_")]
    assert [p.name for p in private] == PRIVATE
    assert all(p.kind is p.POSITIONAL_ONLY for p in private)
