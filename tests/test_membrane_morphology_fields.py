"""The fields of a Membrane and of a Morphology are checked as plain (#487).

The rule of #431 for these two classes. An object of multi.Membrane or
multi.Morphology itself is checked when it is made and again by every
function that is given one: each function reads it once, into a copy of
msoaxon's own, checks the copy and computes with the copy. An object of
a class of the caller's (derived from one of them) is used as in 1.x.
Only None is the default membrane and the default morphology.
"""

import collections
import copy
import dataclasses
import fractions
import pickle
import warnings

import bundle_values as table
import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, _checks, _dispatch, _fast, initiation, multi


def run(mem=None, cell=None):
    kw = {} if mem is None else {"mem": mem}
    return msoaxon.run(cell or Multi(), "step", 0.0, 1.0, 1000.0, 1.0, **kw)


def step(**kw):
    return multi.mso_axon(
        "step", 0.0, 1.0, 1000.0, 3, "active-full", 1.0, -68.0, 1, **kw
    )


def same(got, want):
    return all(np.array_equal(a, b) for a, b in zip(got, want, strict=True))


class HasFloat:
    asked = 0

    def __float__(self):
        type(self).asked += 1
        return 2.0


def masked(a):
    out = np.ma.masked_array(np.array(a, copy=True))
    out.mask = True
    return out


NOT_PLAIN = {
    "text": "2",
    "a Fraction": fractions.Fraction(2),
    "an object with __float__": HasFloat(),
    "a masked number": masked(2.0),
}
NUMBERS = ("v0", "na_act_vhalf", "na_act_k", "ih_vhalf", "rate", "ih_rate")

# --- when the object is made --------------------------------------------------


@pytest.mark.parametrize("name", NUMBERS)
@pytest.mark.parametrize("kind", NOT_PLAIN)
def test_a_number_of_a_membrane_is_refused_when_it_is_made(name, kind):
    base = multi.membrane(-68.0)
    with pytest.raises(_checks.NotPlainError, match=f"{name} of Membrane"):
        dataclasses.replace(base, **{name: NOT_PLAIN[kind]})
    assert HasFloat.asked == 0


def test_true_as_a_number_of_a_membrane_is_a_typeerror_for_a_bool():
    with pytest.raises(TypeError, match="rate") as caught:
        dataclasses.replace(multi.membrane(-68.0), rate=True)
    assert _checks.is_bool(caught.value)


@pytest.mark.parametrize("name", ["g_klt", "sa", "cap", "g_ax"])
def test_a_masked_array_in_a_morphology_is_refused_not_unmasked(name):
    hidden = masked(getattr(multi.LUMPED, name))
    with pytest.raises(_checks.NotPlainError, match=f"{name} of Morphology"):
        dataclasses.replace(multi.LUMPED, **{name: hidden})


def test_an_array_of_a_class_and_a_generator_are_refused():
    class Mine(np.ndarray):
        pass

    base = multi.membrane(-68.0)
    with pytest.raises(_checks.NotPlainError, match="g_klt of Membrane"):
        dataclasses.replace(base, g_klt=np.array(base.g_klt).view(Mine))
    with pytest.raises(_checks.NotPlainError, match="g_klt of Membrane"):
        dataclasses.replace(base, g_klt=(x for x in base.g_klt.tolist()))


def test_n_that_is_no_plain_number_is_refused_by_name():
    with pytest.raises(_checks.NotPlainError, match="n of Morphology"):
        dataclasses.replace(multi.LUMPED, n=fractions.Fraction(45))


def test_a_number_in_the_fits_and_the_reversals_is_refused():
    base = multi.membrane(-68.0)
    fits = base.fits._replace(**{base.fits._fields[0]: "1"})
    with pytest.raises(_checks.NotPlainError, match="fits"):
        dataclasses.replace(base, fits=fits)
    with pytest.raises(_checks.NotPlainError, match="reversals"):
        dataclasses.replace(base, reversals=("50", *base.reversals[1:]))


def test_a_plain_number_of_another_kind_is_kept_as_it_was_given():
    base = multi.membrane(-68.0)
    for value in (2, np.float32(2), np.int64(2)):
        made = dataclasses.replace(base, rate=value)
        assert made.rate is value
        assert same(run(made), run(dataclasses.replace(base, rate=2.0)))
    # a 0-d array stays one, as a copy of the membrane's own (the third
    # review: its value cannot be changed while the object is made)
    value = np.array(2.0)
    made = dataclasses.replace(base, rate=value)
    assert type(made.rate) is np.ndarray
    assert made.rate.ndim == 0
    assert made.rate == value
    assert same(run(made), run(dataclasses.replace(base, rate=2.0)))


def test_a_list_of_plain_numbers_is_taken_as_before():
    morph = dataclasses.replace(multi.LUMPED, g_klt=multi.LUMPED.g_klt.tolist())
    assert morph == multi.LUMPED


# --- when a function is given the object --------------------------------------


@pytest.mark.parametrize("name", NUMBERS)
def test_a_number_set_later_is_refused_by_the_run(name):
    mem = multi.membrane(-68.0)
    object.__setattr__(mem, name, HasFloat())
    with pytest.raises(_checks.NotPlainError, match=name):
        run(mem)
    with pytest.raises(_checks.NotPlainError, match=name):
        step(mem=mem)
    assert HasFloat.asked == 0


@pytest.mark.parametrize(
    "call",
    [
        multi.rest_jacobian,
        lambda mem: multi.starts_at_rest(-68.0, mem),
        lambda mem: multi.initial_state(multi.LUMPED, mem, -68.0),
        lambda mem: multi.jac_sparsity(multi.LUMPED, mem),
        multi.check_built_now,
    ],
    ids=["rest_jacobian", "starts_at_rest", "initial_state", "jac", "built"],
)
def test_every_function_that_takes_a_membrane_checks_it(call):
    mem = multi.membrane(-68.0)
    object.__setattr__(mem, "rate", "2")
    with pytest.raises(_checks.NotPlainError, match="rate"):
        call(mem)


def test_a_morphology_changed_later_is_refused_where_it_is_given():
    def changed():
        morph = copy.copy(multi.LUMPED)
        object.__setattr__(morph, "g_klt", masked(morph.g_klt))
        return morph

    t, x = step()
    spikes = initiation.spike_sites(t, x)
    calls = [
        lambda m: multi.membrane(-68.0, morph=m),
        lambda m: step(morph=m),
        lambda m: initiation.spike_sites(t, x, m),
        lambda m: initiation.site_fractions(spikes, m),
        lambda m: multi.initial_state(m, multi.membrane(-68.0), -68.0),
        lambda m: multi.jac_sparsity(m, multi.membrane(-68.0)),
    ]
    for call in calls:
        with pytest.raises(_checks.NotPlainError, match="g_klt"):
            call(changed())
    cell = Multi()
    object.__setattr__(cell, "morph", changed())
    with pytest.raises(_checks.NotPlainError, match="g_klt"):
        run(cell=cell)


def test_the_morphology_inside_a_membrane_is_checked_too():
    mem = multi.membrane(-68.0, morph=copy.copy(multi.LUMPED))
    object.__setattr__(mem.morph, "n", fractions.Fraction(45))
    with pytest.raises(_checks.NotPlainError, match="n of Morphology"):
        step(mem=mem)


def test_a_field_that_cannot_be_hashed_is_refused_before_any_cache():
    class NoHash:
        def __hash__(self):
            raise RuntimeError("hashed")

        def __eq__(self, other):
            raise RuntimeError("compared")

    morph = copy.copy(multi.LUMPED)
    object.__setattr__(morph, "n", NoHash())
    cell = Multi(membrane={"ais_cap_scale": 1.0})
    object.__setattr__(cell, "morph", morph)
    with pytest.raises(_checks.NotPlainError, match="n of Morphology"):
        run(cell=cell)


# --- read once ----------------------------------------------------------------


def test_the_object_is_read_into_a_copy_of_msoaxon_s_own():
    mem = multi.membrane(-68.0)
    own = multi._read_once(mem)
    assert own is not mem and type(own) is multi.Membrane
    assert own.morph is not mem.morph and own.morph == mem.morph
    assert multi._read_once(own) is own  # known as checked
    assert "_read" not in vars(pickle.loads(pickle.dumps(own)))  # noqa: S301
    assert "_read" not in vars(mem) and "_read" not in vars(mem.morph)


def test_what_membrane_returns_holds_the_caller_s_morphology():
    # the copy that membrane() computes with is not handed out
    morph = dataclasses.replace(multi.LUMPED)
    mem = multi.membrane(-68.0, morph=morph)
    assert mem.morph is morph
    assert "_read" not in vars(mem) and "_read" not in vars(morph)
    assert "_source" not in vars(mem) and "_source" not in vars(morph)


def test_the_caller_s_object_is_not_changed_by_a_run():
    mem = multi.membrane(-68.0)
    as_list = mem.g_klt.tolist()
    object.__setattr__(mem, "g_klt", as_list)
    assert same(run(mem), run(multi.membrane(-68.0)))
    assert mem.g_klt is as_list


def test_a_change_made_in_the_middle_of_a_call_is_not_computed_with():
    from msoaxon import Event  # noqa: PLC0415
    from msoaxon.synaptic import SynParams  # noqa: PLC0415

    mem = multi.membrane(-68.0)

    class Events(tuple):
        __slots__ = ()

        def __iter__(self):  # the run reads the events after the membrane
            object.__setattr__(mem, "rate", "2")
            return tuple.__iter__(self)

    def events(mem, holder):
        syn = SynParams(events=holder((Event(0.2, 1, 30.0),)))
        return msoaxon.run(
            Multi(), "Events", 0.2, 0.6, 50.0, 1.0, mem=mem, syn=syn
        )

    got = events(mem, Events)
    assert mem.rate == "2"
    assert same(got, events(multi.membrane(-68.0), tuple))


# --- a class of the caller's: as in 1.x ---------------------------------------


def derived(base):
    cls = dataclasses.dataclass(frozen=True, eq=False)(
        type("Mine", (type(base),), {})
    )
    return cls(
        **{f.name: getattr(base, f.name) for f in dataclasses.fields(base)}
    )


def test_a_membrane_of_a_class_of_the_caller_s_is_used_as_in_1x():
    base = multi.membrane(-68.0)
    mine = dataclasses.replace(derived(base), rate="2")
    assert same(run(mine), run(dataclasses.replace(base, rate=2.0)))
    assert multi._read_once(mine) is mine


def test_a_morphology_of_a_class_of_the_caller_s_is_used_as_in_1x():
    mine = dataclasses.replace(
        derived(multi.LUMPED), g_klt=masked(multi.LUMPED.g_klt)
    )
    assert type(mine.g_klt) is np.ndarray  # as in 1.x: the mask is dropped
    assert same(step(morph=mine), step())


# --- only None is the default -------------------------------------------------

NOTHING = {
    "no text": "",
    "0": 0,
    "0.0": 0.0,
    "False": False,
    "[]": [],
    "{}": {},
}


@pytest.mark.parametrize("kind", NOTHING)
def test_only_none_is_the_default_morphology(kind):
    value = NOTHING[kind]
    t, x = step()
    spikes = initiation.spike_sites(t, x)
    for call in (
        lambda: step(morph=value),
        lambda: multi.membrane(-68.0, morph=value),
        lambda: initiation.spike_sites(t, x, value),
        lambda: initiation.site_fractions(spikes, value),
    ):
        with pytest.raises(TypeError, match="morph must be a Morphology"):
            call()


@pytest.mark.parametrize("kind", NOTHING)
def test_what_is_no_membrane_is_refused_by_name(kind):
    with pytest.raises(TypeError, match="mem must be a Membrane"):
        step(mem=NOTHING[kind])


def test_a_false_object_of_the_caller_s_is_the_default_as_in_1x():
    class Falsy:
        def __bool__(self):
            return False

    assert same(step(morph=Falsy()), step())


# The functions below the public ones that read a field of a membrane or
# a morphology (tests/test_field_reads.py, reason BUNDLE), by module.
# All but initiation._at_start, which only a run with a spike reaches:
# spike_sites and site_fractions give it the morphology that they give
# _sites
BELOW = {
    multi: (
        *("_check_channel_knobs", "_contents", "_densities", "_evolving"),
        *("_instability", "_solve_rest", "_warn_not_at_rest"),
    ),
    _fast: ("_build", "_gating", "_set_fits"),
    initiation: ("_check_columns", "_sites"),
    _dispatch: ("_warn_if_proximal_ais",),
}


def test_the_functions_below_are_given_the_copy(monkeypatch):
    # what the table of tests/test_field_reads.py cannot see: an object of
    # one of the two classes itself, where a function below a public one
    # reads its fields, is msoaxon's own checked copy, or a membrane
    # that msoaxon made itself of the copy (mso_axon's default one, a
    # cell's), and never the caller's object
    mem = dataclasses.replace(multi.membrane(-68.0), rate=2.0)
    morph = dataclasses.replace(multi.LUMPED, labels=multi.LUMPED.labels)
    rebalanced = dataclasses.replace(
        multi.membrane(-60.0, rebalance_rest=True), rate=2.0
    )
    seen = collections.Counter()
    callers = []

    def watched(module, name):
        inner = getattr(module, name)

        def outer(*args, **kw):
            for value in (*args, *kw.values()):
                if type(value) in (multi.Membrane, multi.Morphology):
                    read = vars(value).get("_read") is _checks.BUNDLE_READ
                    seen[name, read] += 1
                    if any(value is g for g in (mem, morph, rebalanced)):
                        callers.append(name)
            return inner(*args, **kw)

        return outer

    for module, names in BELOW.items():
        for name in names:
            monkeypatch.setattr(module, name, watched(module, name))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for call in table.MEM_CALLS.values():
            call(mem)
        for call in table.MORPH_CALLS.values():
            call(morph)
        multi.membrane(-60.0, morph=morph, rebalance_rest=True)
        multi._unstable_rest(rebalanced, (True, False) * 3)
        multi.mso_axon(  # not at rest: the warning's text
            *("step", 0.0, 1.0, 1000.0, 3, table.MODEL, 1.0, -60.0, 1), mem=mem
        )
        cell = Multi(v0=-60.0, morph=morph, membrane={"rebalance_rest": True})
        msoaxon.run(cell, "step", 0.0, 1.0, 1000.0, 1.0)
        initiation.initiation_fractions(cell, t_end=6.0)
    assert callers == []
    below = {name for names in BELOW.values() for name in names}
    assert {name for name, read in seen if read} == below
    # a membrane that msoaxon made itself, before it is read once
    assert {name for name, read in seen if not read} == {"_contents"}
