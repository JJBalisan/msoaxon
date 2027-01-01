"""One scheme for the names of a frequency (#550).

2.0.0 renames SynParams.freq to syn_freq and SynParams.f to sine_freq, and
the argument rate of the functions of a regular train to freq. Every old
name is an error, as any unknown name is: as a keyword, as an attribute that
is read or set, in dataclasses.replace and in batch. An object of a class of
the caller's that has a field only under its old name is refused, since the
field would be the default in silence. No result changes.
"""

import copy
import dataclasses
import inspect
import pickle
import re
import types
from concurrent import futures

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    SynParams,
    Two,
    measure,
    resonance,
    synaptic,
)

FIELDS = pytest.mark.parametrize(
    ("old", "new"), [("freq", "syn_freq"), ("f", "sine_freq")]
)
# function, the arguments before the renamed one, and those after it
RATES = [
    (synaptic.epsc_train, (3,), {"amp": 20.0}),
    (measure.train_resistance, (Two(),), {"n": 3}),
    (resonance.epsg_train_events, (), {}),
    (
        resonance.epsg_train_threshold_conductance,
        (Two(),),
        {"dur": 5.0, "rel_tol": 0.1},
    ),
]
RATE = pytest.mark.parametrize(
    ("fn", "before", "after"), RATES, ids=[row[0].__name__ for row in RATES]
)
# the stimulus that reads each field
READS = {"syn_freq": "Synaptic", "sine_freq": "sine"}


class Pool(futures.Executor):
    """A pool of one's own that must get no work."""

    def map(self, *args, **kw):
        raise AssertionError("the pool got work")


def only_old(old, new):
    return re.escape(
        f"has the field {old!r}, which nothing reads, and no {new!r}"
    )


def no_attribute(old):
    return re.escape(f"SynParams' object has no attribute {old!r}")


def keyword(old):
    return re.escape(f"got an unexpected keyword argument {old!r}")


def run(cell, stim, syn):
    return msoaxon.run(
        cell, stim, start=1.0, stop=4.0, amp=100.0, t_end=5.0, syn=syn
    )


# --- SynParams itself --------------------------------------------------------


def test_the_fields_keep_their_order():
    assert [f.name for f in dataclasses.fields(SynParams)] == [
        *("t_end", "syn_freq", "gE", "VsynE", "random_in", "diff"),
        *("sine_freq", "epsg_tau", "events"),
    ]
    by_position = SynParams(9.0, 300.0, 1e7, 1.0, 7, 0.5, 450.0)
    assert by_position.syn_freq == 300.0
    assert by_position.sine_freq == 450.0
    assert "syn_freq" in inspect.signature(SynParams).parameters


@FIELDS
def test_the_constructor_refuses_an_old_name(old, new):
    with pytest.raises(TypeError, match=keyword(old)):
        SynParams(**{old: 300.0})
    with pytest.raises(TypeError, match="unexpected keyword argument 'typo'"):
        SynParams(typo=1)


@FIELDS
def test_replace_refuses_an_old_name(old, new):
    with pytest.raises(TypeError, match=keyword(old)):
        dataclasses.replace(SynParams(), **{old: 300.0})
    changed = dataclasses.replace(SynParams(), **{new: 300.0})
    assert getattr(changed, new) == 300.0


@FIELDS
def test_an_old_name_is_no_attribute(old, new):
    for owner in (SynParams(), SynParams):
        with pytest.raises(AttributeError, match=f"has no attribute {old!r}"):
            getattr(owner, old)
        assert not hasattr(owner, old)


@FIELDS
def test_setting_an_old_name_makes_no_attribute(old, new):
    syn = SynParams()
    with pytest.raises(AttributeError, match=no_attribute(old)):
        setattr(syn, old, 500.0)
    assert syn == SynParams()
    assert old not in vars(syn)
    setattr(syn, new, 500.0)
    assert getattr(syn, new) == 500.0


def test_a_pickle_of_before_keeps_its_frequencies():
    # what 1.x wrote: the same class, with the old names in its state
    old = {**vars(SynParams(t_end=9.0))}
    del old["syn_freq"], old["sine_freq"]
    syn = object.__new__(SynParams)
    syn.__setstate__({**old, "freq": 300.0, "f": 450.0})
    assert syn == SynParams(t_end=9.0, syn_freq=300.0, sine_freq=450.0)
    assert set(vars(syn)) == {f.name for f in dataclasses.fields(syn)}
    again = pickle.loads(pickle.dumps(syn))  # noqa: S301
    assert again == syn
    assert copy.deepcopy(syn) == copy.copy(syn) == syn


class Slotted(SynParams):
    __slots__ = ("mine",)


def test_a_copy_of_a_derived_class_keeps_its_slots():
    syn = Slotted(sine_freq=450.0)
    syn.mine = 3
    again = pickle.loads(pickle.dumps(syn))  # noqa: S301
    for made in (copy.copy(syn), again):
        assert (made.mine, made.sine_freq) == (3, 450.0)


# --- an object of a class of the caller's ------------------------------------


def namespace(**fields):
    return types.SimpleNamespace(
        **{"t_end": 5.0, "epsg_tau": (0.1, 0.18), "gE": 1e7, "VsynE": 0.0},
        **{"random_in": 7, "diff": 0.5, "events": ()},
        **fields,
    )


def derived(old):
    """A derived class that still has the field under its old name."""
    made = dataclasses.make_dataclass(
        "Mine", [(old, float, 300.0)], bases=(SynParams,)
    )
    return made(t_end=5.0)


@FIELDS
@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["two", "multi"])
def test_a_run_refuses_an_object_with_only_an_old_name(cell, old, new):
    for syn in (namespace(**{old: 300.0}), derived(old)):
        with pytest.raises(TypeError, match=only_old(old, new)):
            run(cell, READS[new], syn)
        run(cell, "step", syn)  # reads neither, as before


@FIELDS
def test_of_refuses_an_object_with_only_an_old_name(old, new):
    alone = types.SimpleNamespace(**{old: 300.0})
    for obj in (alone, namespace(**{old: 300.0}), derived(old)):
        with pytest.raises(TypeError, match=only_old(old, new)):
            SynParams.of(obj)


def test_synaptic_refuses_an_object_with_only_the_old_name():
    with pytest.raises(TypeError, match=only_old("freq", "syn_freq")):
        synaptic.synaptic(namespace(freq=300.0))


def test_an_object_with_the_new_names_runs():
    both = namespace(syn_freq=300.0, sine_freq=450.0, f=1.0, freq=2.0)
    own = SynParams(
        t_end=5.0,
        syn_freq=300.0,
        gE=1e7,
        random_in=7,
        diff=0.5,
        sine_freq=450.0,
    )
    assert SynParams.of(both) == own
    for stim in READS.values():
        got, want = run(Two(), stim, both), run(Two(), stim, own)
        assert np.array_equal(got[1], want[1])


# --- the trains --------------------------------------------------------------


@RATE
def test_a_train_s_frequency_is_freq(fn, before, after):
    names = inspect.signature(fn).parameters
    assert "freq" in names
    assert "rate" not in names
    text = f"^{fn.__name__}\\(\\) " + keyword("rate")
    with pytest.raises(TypeError, match=text):
        fn(*before, rate=300.0, **after)
    with pytest.raises(ValueError, match="^freq must be > 0"):
        fn(*before, freq=-1.0, **after)


@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize(
    "fn",
    [measure.train_resistance, resonance.epsg_train_threshold_conductance],
)
def test_batch_refuses_rate(fn, workers):
    # (the second has no default for freq, which Python misses first)
    text = keyword("rate") + "|missing a required argument: 'freq'"
    with pytest.raises(TypeError, match=text):
        msoaxon.batch(fn, [Two()], workers=workers, rate=300.0)


def test_best_frequency_supplies_the_train_frequency():
    with pytest.raises(TypeError, match=r"leave freq out of kw.*freqs"):
        resonance.best_frequency(
            resonance.epsg_train_threshold_conductance,
            Two(),
            (280.0, 350.0),
            maximum=False,
            kw={"freq": 300.0},
            executor=Pool(),
        )


def test_a_rate_that_is_no_train_s_frequency_keeps_its_name():
    # a temperature factor, and the mean rate of a Poisson process
    assert msoaxon.multi.membrane(-68.0).rate == 1.0
    assert "rate" in inspect.signature(synaptic.fibre_events).parameters


@FIELDS
def test_deleting_an_old_field_is_an_error(old, new):
    with pytest.raises(AttributeError, match=old):
        delattr(SynParams(), old)


@dataclasses.dataclass
class Child(SynParams):
    extra: int = 7


def test_the_scan_of_trains_refuses_rate_before_any_work():
    with pytest.raises(TypeError, match=keyword("rate")):
        resonance.epsg_resonance_scan(Two(), rate=300.0, executor=Pool())


@FIELDS
def test_a_child_with_the_old_name_as_its_own_field_is_refused(old, new):
    # its class holds the name, so the object can be made; no run takes it
    own = dataclasses.make_dataclass(
        "Own", [(old, float, dataclasses.field(default=100.0))], bases=(Child,)
    )
    syn = own(**{old: 300.0, "t_end": 5.0})
    with pytest.raises(TypeError, match=only_old(old, new)):
        SynParams.of(syn)
    with pytest.raises(TypeError, match=only_old(old, new)):
        run(Two(), "sine" if old == "f" else "Synaptic", syn)


@FIELDS
def test_a_child_cannot_be_given_the_old_name(old, new):
    with pytest.raises(AttributeError, match=f"no attribute {old!r}"):
        setattr(Child(), old, 300.0)
    with pytest.raises(TypeError, match=keyword(old)):
        Child(**{old: 300.0})


@FIELDS
@pytest.mark.parametrize(
    "make",
    [
        Child,
        lambda **kw: dataclasses.replace(Child(), **kw),
        *(
            [lambda **kw: copy.replace(Child(), **kw)]
            if hasattr(copy, "replace")
            else []
        ),
    ],
)
def test_a_dataclass_child_refuses_old_keywords(make, old, new):
    with pytest.raises(TypeError, match=keyword(old)):
        make(**{old: 300.0})


@FIELDS
def test_an_old_pickle_keeps_only_one_copy_of_a_frequency(old, new):
    syn = SynParams(**{new: 300.0})
    vars(syn)[old] = 300.0
    again = pickle.loads(pickle.dumps(syn))  # noqa: S301
    assert old not in vars(again)
    assert getattr(again, new) == 300.0


@FIELDS
def test_an_old_pickle_with_conflicting_frequencies_is_refused(old, new):
    syn = SynParams(**{new: 300.0})
    vars(syn)[old] = 475.0
    with pytest.raises(ValueError, match=rf"'{old}'.*'{new}'"):
        pickle.loads(pickle.dumps(syn))  # noqa: S301


class Tone(SynParams):
    def __init__(self, f):
        super().__init__()
        self.hz = f


def test_a_child_can_take_its_own_frequency_by_name_or_position():
    assert Tone(300.0).hz == Tone(f=300.0).hz == 300.0
    assert list(inspect.signature(Tone).parameters) == ["f"]


def test_a_child_can_take_its_own_frequency_from_keywords():
    class FromKeywords(SynParams):
        def __init__(self, **kw):
            self.hz = kw.pop("f")
            super().__init__(**kw)

    tone = FromKeywords(f=300.0, sine_freq=475.0)
    assert (tone.hz, tone.sine_freq) == (300.0, 475.0)


def test_the_base_constructor_refuses_an_old_name_from_a_child():
    class Noise(SynParams):
        def __init__(self, hz):
            super().__init__(freq=hz)

    with pytest.raises(TypeError, match=keyword("freq")):
        Noise(300.0)


def test_forwarded_keywords_reach_the_base_constructor():
    received = []

    class Forward(SynParams):
        def __init__(self, **kw):
            received.append(kw)
            super().__init__(**kw)

    with pytest.raises(TypeError, match=keyword("f")):
        Forward(f=300.0)
    assert received == [{"f": 300.0}]


def test_copies_of_a_child_keep_its_own_frequency():
    tone = Tone(300.0)
    again = pickle.loads(pickle.dumps(tone))  # noqa: S301
    for made in (copy.copy(tone), copy.deepcopy(tone), again):
        assert vars(made) == vars(tone)
