"""The checked copy of a Membrane and a Morphology (#487, the first review).

What a function computes with is msoaxon's own copy of the object that
it was given: the copy holds its own storage for every value, its
contents are worked out of its own values (never taken from the
caller's object, where an older result may be kept), and nothing of
msoaxon's bookkeeping is on an object of a class of the caller's.
"""

import collections
import copy
import dataclasses
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import Event, Multi, coincidence, initiation, multi
from msoaxon.synaptic import SynParams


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
    base = multi.membrane(-60.0, morph=morph, rebalance_rest=True)
    tau = list(base.fits.ih_tau)
    mem = dataclasses.replace(
        base, fits=base.fits._replace(ih_tau=tau), rate=np.array(1.0)
    )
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
    # step as it likes: the copy's array has the same start and step
    base = multi.membrane(-68.0)
    other = view(np.arange(45.0))
    assert multi._is_fixed(other)
    assert not np.array_equal(other, np.arange(45.0)[: other.size])
    mem = dataclasses.replace(base)
    object.__setattr__(mem, "g_klt", other)
    own = multi._read_once(mem)
    assert own.g_klt is not other
    assert np.array_equal(own.g_klt, other)
    assert own.g_klt.strides == other.strides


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
    assert dataclasses.replace(multi.LUMPED, n=value).n is value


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
