"""What is no number stays as it is, and its own numbers are checked (#431).

tests/holder_values.py lists, in FORMS, every documented form that is no
number (a NumPy seed, an event source, a Relative criterion, an
Inhibition, a SynParams, a marker, None as a default, a flag, a dict of
settings) at every argument that takes it; tests/test_holder_values.py
holds each against what main gave. Here:

- that table has every public argument of those kinds, so one that is
  added cannot be left out;
- an Event, an Inhibition, a Relative, a PairSource or a SynParams whose
  field was set after it was made is refused by every function that
  reads it, before anything is computed;
- None among numbers, what a function hands on to another, and what the
  refusals advise.
"""

import dataclasses
import fractions
import inspect
import re

import holder_values
import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Event,
    Two,
    _checks,
    coincidence,
    initiation,
    measure,
    multi,
    resonance,
    somatic,
    spiking,
    synaptic,
    threshold,
    two,
)
from msoaxon.synaptic import Inhibition, PairSource, SynParams

FORMS = holder_values.FORMS
MODULES = (
    msoaxon,
    coincidence,
    initiation,
    measure,
    multi,
    resonance,
    somatic,
    spiking,
    synaptic,
    threshold,
    two,
)
# the arguments that take something that is no number, by their names
KINDS = {
    "seed": holder_values.SEEDS,
    "rng": holder_values.SEEDS,
    "random_in": holder_values.SEEDS,
    "events": holder_values.EVENTS,
    "criterion": holder_values.CRITERIA,
    "inh": holder_values.INHIBITIONS,
    "syn": holder_values.SYNS,
}


def public():
    """Every public function and class of the package, by its name."""
    found = {}
    for module in MODULES:
        for name, obj in vars(module).items():
            if (
                not name.startswith("_")
                and callable(obj)
                and getattr(obj, "__module__", "").startswith("msoaxon")
            ):
                found[obj.__name__] = obj
    return found


def test_every_argument_that_takes_a_form_is_in_the_comparison():
    wanted = set()
    for name, obj in public().items():
        try:
            parameters = inspect.signature(obj).parameters
        except (TypeError, ValueError):
            continue
        wanted.update(f"{name} {arg}" for arg in parameters if arg in KINDS)
    assert len(wanted) > 40
    for case in sorted(wanted):
        assert case in FORMS, case
        assert FORMS[case][0] is KINDS[case.split()[-1]], case


SEEDED = [
    "spike_probability seed",
    "bilateral_spike_probability seed",
    "fibre_window seed",
    "itd_tuning seed",
    "fibre_events rng",
    "fibre_events rng by name",
    "bilateral_events rng",
    "bilateral_events rng by name",
]


@pytest.mark.parametrize("call", SEEDED)
@pytest.mark.parametrize("kind", holder_values.SEEDS)
def test_every_kind_of_seed_is_taken_and_gives_the_same_each_time(call, kind):
    forms, fn = FORMS[call]
    first = holder_values.encode(fn(forms[kind]()))
    assert holder_values.encode(fn(forms[kind]())) == first
    if kind in ("Generator", "PCG64"):
        # default_rng(9) and PCG64(9) are the stream of the seed 9
        assert first == holder_values.encode(fn(9))


def test_a_seed_of_none_is_taken():
    assert holder_values.worked(
        holder_values.outcome("form | a seed of None | None")
    )


@pytest.mark.parametrize(
    "seed",
    [np.random.default_rng(9), np.random.SeedSequence(9), np.random.PCG64(9)],
    ids=["Generator", "SeedSequence", "PCG64"],
)
def test_a_batch_and_a_table_take_a_whole_seed_only(seed):
    # as before: a batch derives one seed for each cell from it
    with pytest.raises(
        TypeError, match=r"^seed must be .* \(seed of batch\(\)\)$"
    ):
        msoaxon.batch(measure.passive_response, [Two()], workers=1, seed=seed)
    with pytest.raises(TypeError, match="^random_in must be .* of SynParams"):
        SynParams(random_in=seed)


# --- a field set after the object was made ------------------------------------

BAD = {
    "Fraction": fractions.Fraction(1, 2),
    "text": "0.5",
    "bool": True,
    "complex": 0.5 + 0j,
    "0-d object array": np.array(0.5, dtype=object),
}


def changed(obj, field, bad):
    """obj with one of its fields set to bad, as object.__setattr__ can."""
    value = (0.1, bad) if field in ("tau", "epsg_tau") else bad
    if field == "pre":
        value = ((-0.5, bad),)
    object.__setattr__(obj, field, value)
    return obj


def refused(call, name):
    """call() is refused for the field `name`, in the caller's function."""
    with pytest.raises(TypeError) as e:
        call()
    text = str(e.value)
    assert isinstance(e.value, _checks.NotPlainError) or _checks.is_bool(
        e.value
    )
    assert re.search(rf"(^|[.\]]){re.escape(name)}(\[\d\])? must be ", text), (
        text
    )
    assert re.search(r" \([^()]+ of [\w.]+\(\)\)$", text), text


def fields(cls):
    return [
        f.name
        for f in dataclasses.fields(cls)
        if f.name not in ("inh", "events")
    ]


EVENT_READERS = [
    name for name, (forms, _) in FORMS.items() if forms is KINDS["events"]
]
SOURCE_READERS = [
    name
    for name in EVENT_READERS
    if name.split()[0]
    not in ("check_events", "event_arrays", "Fixed", "SynParams")
]
EVENT_FIELDS = fields(Event)
HOLD = {
    "list": lambda e: [e],
    "tuple": lambda e: (e,),
    "Fixed": lambda e: synaptic.Fixed((e,)),
}


@pytest.mark.parametrize("reader", [*EVENT_READERS, "event_syn source"])
@pytest.mark.parametrize("field", EVENT_FIELDS)
@pytest.mark.parametrize("kind", BAD)
@pytest.mark.parametrize("hold", HOLD)
def test_an_event_changed_later_is_refused_by_every_reader(
    reader, field, kind, hold
):
    fixed_only = reader.split()[0] == "event_syn"
    no_source = reader not in SOURCE_READERS and not fixed_only
    if (hold == "Fixed") is no_source or (fixed_only and hold != "Fixed"):
        pytest.skip("the reader does not take this holder")
    event = changed(Event(5.0, 1, 30.0), field, BAD[kind])
    refused(lambda: FORMS[reader][1](HOLD[hold](event)), field)


@pytest.mark.parametrize("field", EVENT_FIELDS)
@pytest.mark.parametrize("kind", BAD)
def test_an_event_changed_later_is_refused_in_a_trial_and_a_source(field, kind):
    event = changed(Event(5.0, 1, 30.0), field, BAD[kind])
    refused(
        lambda: coincidence.spiking_trials(Two(), [[event]], workers=1), field
    )
    refused(lambda: synaptic.Fixed((event,))(0.0, 2.0), field)
    refused(lambda: synaptic.as_source([event])(0.0, 2.0), field)


@pytest.mark.parametrize("reader", [*SOURCE_READERS, "event_syn source"])
@pytest.mark.parametrize("field", fields(PairSource))
@pytest.mark.parametrize("kind", BAD)
def test_a_pair_source_changed_later_is_refused_by_every_reader(
    reader, field, kind
):
    if field == "node2" and kind == "bool":
        pytest.skip("covered by node")
    source = changed(PairSource(), field, BAD[kind])
    refused(lambda: FORMS[reader][1](source), field)


@pytest.mark.parametrize("field", fields(PairSource))
@pytest.mark.parametrize("kind", BAD)
def test_a_pair_source_changed_later_refuses_its_own_call(field, kind):
    source = changed(PairSource(), field, BAD[kind])
    refused(lambda: source(0.1, 10.0), field)


INH_READERS = [
    name for name, (forms, _) in FORMS.items() if forms is KINDS["inh"]
]


@pytest.mark.parametrize("reader", [*INH_READERS, *SOURCE_READERS])
@pytest.mark.parametrize("field", fields(Inhibition))
@pytest.mark.parametrize("kind", BAD)
def test_an_inhibition_changed_later_is_refused_by_every_reader(
    reader, field, kind
):
    inh = Inhibition(-0.3, 5.0)
    if reader in INH_READERS:
        # PairSource(inh=...) itself reads it when it is made: change it after
        source = (
            PairSource(inh=inh) if reader.startswith("PairSource") else None
        )
        changed(inh, field, BAD[kind])
        if reader == "PairSource inh":
            refused(lambda: source(0.1, 10.0), field)
        elif source is not None:
            refused(
                lambda: coincidence.coincident_threshold(Two(), events=source),
                field,
            )
        else:
            refused(lambda: FORMS[reader][1](inh), field)
    else:
        source = PairSource(inh=inh)
        changed(inh, field, BAD[kind])
        refused(lambda: FORMS[reader][1](source), field)


CRITERION_READERS = [
    name for name, (forms, _) in FORMS.items() if forms is KINDS["criterion"]
]


@pytest.mark.parametrize("reader", CRITERION_READERS)
@pytest.mark.parametrize("kind", BAD)
def test_a_relative_changed_later_is_refused_by_every_reader(reader, kind):
    criterion = changed(coincidence.Relative(0.5), "fraction", BAD[kind])
    refused(lambda: FORMS[reader][1](criterion), "fraction")


SYN_READERS = [
    name for name, (forms, _) in FORMS.items() if forms is KINDS["syn"]
]
SYN_FIELDS = [
    f.name
    for f in dataclasses.fields(SynParams)
    if f.name in {name for name, _, _ in _checks._fields(SynParams)[0]}
]


@pytest.mark.parametrize("reader", SYN_READERS)
@pytest.mark.parametrize("field", SYN_FIELDS)
@pytest.mark.parametrize("kind", BAD)
def test_a_synparams_changed_later_is_refused_by_every_reader(
    reader, field, kind
):
    syn = changed(SynParams(t_end=6.0), field, BAD[kind])
    refused(lambda: FORMS[reader][1](syn), field)


@pytest.mark.parametrize("reader", SYN_READERS)
@pytest.mark.parametrize("field", EVENT_FIELDS)
def test_an_event_changed_later_in_a_synparams_is_refused(reader, field):
    event = Event(5.0, 1, 30.0)
    syn = SynParams(t_end=6.0, events=(event,))
    changed(event, field, BAD["Fraction"])
    refused(lambda: FORMS[reader][1](syn), field)


def test_the_three_calls_of_the_review_are_refused():
    rel = changed(
        coincidence.Relative(0.5), "fraction", fractions.Fraction(1, 2)
    )
    with pytest.raises(
        TypeError, match=r"^criterion\.fraction must be a number"
    ):
        coincidence.spike_criterion(Two(), rel)
    event = changed(Event(5.0, 1, 30.0), "g", fractions.Fraction(30))
    told = r"^events\[0\]\.g must be .*\(events\[0\]\.g of coincident_threshold"
    with pytest.raises(TypeError, match=told):
        coincidence.coincident_threshold(Two(), events=[event])
    inh = Inhibition(-0.3, 5.0)
    source = PairSource(inh=inh)
    changed(inh, "dt", fractions.Fraction(-1, 3))
    with pytest.raises(TypeError, match=r"^events\.inh\.dt must be a number"):
        coincidence.coincident_threshold(Two(), events=source)
    with pytest.raises(TypeError, match=r"^inh\.dt must be .* of PairSource"):
        PairSource(inh=inh)


def test_an_event_source_is_not_used_up_by_the_look_at_it():
    # an iterator of events is read once, by the run
    events = iter([Event(5.0, 1, 300.0)])
    assert somatic.step_fires(Two(), 0.0, events=events) in (True, False)
    assert list(events) == []


# --- None among numbers -------------------------------------------------------


@pytest.mark.parametrize(
    "call",
    [
        lambda: coincidence.threshold_curve_width([0, 1, 2], [1, 2, None], 0.2),
        lambda: coincidence.threshold_curve_width([0, None, 2], [1, 2, 3], 0.2),
        lambda: coincidence.threshold_curve_width(
            [0, 1, 2], (1, (2, None)), 0.2
        ),
        lambda: coincidence.coincident_threshold_curve(Two(), [0.0, None]),
        lambda: coincidence.coincident_threshold(Two(), epsg_tau=(0.1, None)),
        lambda: synaptic.ipsg(1.0, tau=[None, 1.5]),
        lambda: Event(5.0, tau=(0.1, None)),
        lambda: synaptic.interp_g([0.0, 1.0], [None, 1.0], 0.5),
        lambda: multi.membrane(-68.0, ih_tau_fit=[70.0, 400.0, None, 700.0]),
        lambda: spiking.count_rising_edges([0.0, None, 1.0]),
        lambda: measure.soma_voltage(
            [0.0, None], np.zeros((2, 45)), 0, 0, 1, 0.1
        ),
    ],
)
def test_none_among_numbers_is_refused(call):
    with pytest.raises(TypeError) as e:
        call()
    assert isinstance(e.value, _checks.NotPlainError)
    text = str(e.value)
    assert " must hold numbers only, got None among them" in text, text
    assert "float('nan')" in text
    assert re.search(r" \([^()]+ of [\w.]+\(\)\)$", text), text


def test_a_nan_marker_is_written_as_a_nan():
    nan = float("nan")
    assert coincidence.threshold_curve_width(
        [0.0, 0.1, 0.2, 0.3], [80.0, 90.0, 120.0, nan], 0.3
    ) == coincidence.threshold_curve_width(
        [0.0, 0.1, 0.2, 0.3], np.array([80.0, 90.0, 120.0, nan]), 0.3
    )
    with pytest.raises(TypeError, match="^thresholds must hold numbers only"):
        coincidence.threshold_curve_width(
            [0.0, 0.1, 0.2, 0.3], [80.0, 90.0, 120.0, None], 0.3
        )


def test_none_as_a_whole_argument_is_still_the_default():
    _checks.only_plain("x", None)
    assert Two(tol=None) is not None
    with pytest.raises(TypeError, match="^x must hold numbers only"):
        _checks.only_plain("x", [None], "f")
    with pytest.raises(TypeError, match="^x must hold numbers only"):
        _checks.only_plain("x", (1.0, [2.0, (None,)]), "f")


# --- what a function hands on to another --------------------------------------

DRIVE = {
    "g": "2",
    "g_sd": "2",
    "tau": "2",
    "release_p": fractions.Fraction(1, 2),
    "nodes": "2",
    "t0": "5",
    "rate": "100",
    "duration": fractions.Fraction(1),
}
FIBRES = {
    "bilateral_spike_probability": lambda delays, **kw: (
        coincidence.bilateral_spike_probability(
            Two(), delays, n_trials=1, workers=1, **kw
        )
    ),
    "fibre_window": lambda delays, **kw: coincidence.fibre_window(
        Two(), delays, n_trials=1, repeats=1, workers=1, **kw
    ),
    "itd_tuning": lambda delays, **kw: coincidence.itd_tuning(
        Two(), delays, n_trials=1, repeats=1, workers=1, **kw
    ),
}


@pytest.mark.parametrize("fn", FIBRES)
@pytest.mark.parametrize("name", DRIVE)
@pytest.mark.parametrize("delays", [[], [0.0]], ids=["no delay", "one delay"])
def test_what_is_handed_on_is_checked_when_the_function_is_entered(
    fn, name, delays
):
    # with no delay nothing is computed, and nothing was checked either
    with pytest.raises(TypeError) as e:
        FIBRES[fn](delays, **{name: DRIVE[name]})
    assert isinstance(e.value, _checks.NotPlainError), repr(e.value)
    text = str(e.value)
    assert text.startswith(f"{name} must be "), text
    assert text.endswith(f" ({name} of {fn}())"), text


@pytest.mark.parametrize(
    "scan",
    [
        resonance.subthreshold_resonance_scan,
        resonance.spike_resonance_scan,
        resonance.epsg_resonance_scan,
    ],
)
@pytest.mark.parametrize(
    ("name", "value"),
    [("cycles", "2"), ("settle", "2"), ("amp", fractions.Fraction(1))],
)
def test_a_scan_names_itself_for_what_it_hands_on(scan, name, value):
    with pytest.raises(TypeError) as e:
        scan(Two(), workers=1, **{name: value})
    text = str(e.value)
    if isinstance(e.value, _checks.NotPlainError):
        assert text.endswith(f" ({name} of {scan.__name__}())"), text
    else:  # a keyword that this scan does not take
        assert "unexpected keyword" in text or "keyword" in text, text


def test_a_plain_keyword_is_still_handed_on():
    got = coincidence.bilateral_spike_probability(
        Two(), [], workers=1, g=np.float64(2.0), nodes=(1, 1), tau=[0.1, 0.18]
    )
    assert got.shape == (1, 0)


# --- what the refusals advise -------------------------------------------------


class Whole:
    def __index__(self):
        return 7


ADVICE = [
    # (the call, what its message must hold, what it must not)
    (lambda: Two(v0="-68"), "Pass float(...) of it", "int("),
    (lambda: Two(node="3"), "Pass int(...) of it", "float("),
    (lambda: Two(node=fractions.Fraction(3)), "Pass int(...) of it", "float("),
    (lambda: Two(v0=fractions.Fraction(-68)), "Pass float(...) of it", "int("),
    (lambda: Two(v0=Whole()), "Pass int(...) of it", "float("),
    (lambda: Two(v0=np.complex128(1 + 2j)), "is not taken", "Pass"),
    (lambda: Two(v0=1 + 2j), "is not taken", "Pass"),
    (
        lambda: Two(v0=np.complex128(-68)),
        "Pass its real part (.real)",
        "float(",
    ),
    (lambda: Two(v0=complex(-68)), "Pass its real part (.real)", "float("),
    (lambda: Two(v0=np.timedelta64(1, "ms")), "is not taken", "Pass"),
    (lambda: Two(v0=np.datetime64(1, "ms")), "is not taken", "Pass"),
    (lambda: Two(v0=object()), "is not taken", "Pass"),
    (
        lambda: coincidence.spike_probability(
            Two(), [0.0], 100.0, n_trials=1, workers=1, seed="7"
        ),
        "Pass int(...) of it",
        "float(",
    ),
    (
        lambda: synaptic.fibre_events(3, "7"),
        "Pass int(...) of it",
        "float(",
    ),
    (
        lambda: msoaxon.batch(
            measure.passive_response, [Two()], workers=1, seed="7"
        ),
        "Pass int(...) of it",
        "float(",
    ),
    (lambda: SynParams(random_in="7"), "Pass int(...) of it", "float("),
    (lambda: synaptic.fibre_events("3", 1), "Pass int(...) of it", "float("),
    (
        lambda: coincidence.spike_probability(
            Two(), [0.0], 100.0, n_trials="2", workers=1
        ),
        "Pass int(...) of it",
        "float(",
    ),
    (lambda: Two(v0=range(3)), "Pass list(...) of it", "float("),
    # no advice that would not be taken, or that would lose something
    (lambda: Two(node=fractions.Fraction(7, 2)), "is not taken", "Pass"),
    (lambda: Two(node="3.0"), "text is not taken", "Pass"),
    (lambda: Two(v0="resting"), "text is not taken", "Pass"),
    (lambda: Two(v0=b"-68"), "Pass float(...) of it", "int("),
    (
        lambda: coincidence.spike_probability(
            Two(), [0.0], 100.0, n_trials=1, workers=1, seed="7.0"
        ),
        "text is not taken",
        "Pass",
    ),
    (
        lambda: coincidence.coincident_threshold_curve(Two(), {0.0: 1, 0.2: 2}),
        "Pass a list of its numbers (list(...) of it is its keys)",
        "Pass list(",
    ),
    (
        lambda: coincidence.coincident_threshold_curve(Two(), {0.0, 0.2}),
        "Pass a list of its numbers, in their order (a set has none)",
        "Pass list(",
    ),
    (
        lambda: coincidence.coincident_threshold_curve(
            Two(), {0.0: 1, 0.2: 2}.values()
        ),
        "Pass list(...) of it",
        "float(",
    ),
]


@pytest.mark.parametrize(("call", "holds", "lacks"), ADVICE)
def test_a_refusal_advises_what_would_then_be_taken(call, holds, lacks):
    with pytest.raises(TypeError) as e:
        call()
    assert isinstance(e.value, _checks.NotPlainError), repr(e.value)
    text = str(e.value)
    assert holds in text, text
    assert lacks not in text.split(": ", 1)[1], text
    assert re.search(r" \([^()]+ of [\w.]+\(\)\)$", text), text


def test_a_long_list_is_made_an_array_once_and_gives_the_same():
    rng = np.random.default_rng(3)
    t = np.cumsum(rng.uniform(0.01, 1.0, 400))
    g = rng.normal(size=400)
    for at in (
        t[0],
        t[-1],
        0.5 * (t[0] + t[-1]),
        t[7],
        t[0] - 1.0,
        t[-1] + 1.0,
    ):
        want = float(np.interp(at, t, g, left=0.0, right=0.0))
        for make in (list, tuple, np.asarray, lambda a: a.astype(np.float32)):
            got = synaptic.interp_g(make(t), make(g), at)
            if make(t).__class__ is np.ndarray and make(t).dtype == np.float32:
                want32 = np.interp(at, make(t), make(g), left=0.0, right=0.0)
                assert got == float(want32)
            else:
                assert got.hex() == want.hex()
    whole = synaptic.interp_g([0, 1, 2], [0, 10, 20], 1.5)
    assert type(whole) is float and whole == 15.0
    mixed = synaptic.interp_g(
        [0, np.float32(1.5), 2], (0, np.int64(3), 4.0), 1.0
    )
    assert mixed == float(np.interp(1.0, [0, np.float32(1.5), 2], [0, 3, 4.0]))
    # a wrong table is told in the words for what was given, a list as a list
    for t_bad, g_bad, told in [
        ([0.0, 2.0, 1.0], [1.0, 2.0, 3.0], "^t_syn must be "),
        ([0.0, 1.0], [1.0, 2.0, 3.0], "^g_syn must be one value for each"),
        ([0.0, 1.0], [1.0, float("nan")], "^g_syn must be finite, got nan"),
    ]:
        with pytest.raises(ValueError, match=told) as e:
            synaptic.interp_g(t_bad, g_bad, 0.5)
        assert "array(" not in str(e.value), str(e.value)
        assert str(e.value).endswith("of interp_g())"), str(e.value)


def test_the_advice_for_a_seed_is_taken():
    # the review: a seed of "7" was told float(...), and 7.0 is refused
    def seeded(seed):
        return coincidence.spike_probability(
            Two(), [0.0], 100.0, n_trials=1, workers=1, seed=seed
        )

    assert seeded(int("7")).shape == (1,)
    with pytest.raises(TypeError, match="a float is not an integer"):
        seeded(float("7"))
