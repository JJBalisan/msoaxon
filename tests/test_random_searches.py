"""Random cells and inputs: every search against whole runs (#342, T3).

A draw is a cell, a criterion and one question to a search. Its answer has to
hold in complete runs, which stop on nothing: just above a threshold the cell
fires, just below it does not, and a trial's yes or no is the run's. Part of
the draws is repeated on the scipy reference in tests/reference, so that the
answer does not rest on the crate's solver alone.

A pull request always gets the same few draws. MSOAXON_RANDOM_SEED=<n> gives
the night's number of them from seed n, which nightly.yml sets to its run's
number; a failure prints the seed, so the same variable repeats it.

coincident_threshold alone may answer with an error instead of inf: the
search found no spike at the cell's node, but the axon met the criterion at
other compartments (#506). Its text is an answer like any other: a complete
run has to show both, at the amplitude it names. These draws are counted.

Cells with an unstable rest are skipped and counted: they can leave it at any
time, so whether they fire is up to the solver's rounding.
"""

import collections
import dataclasses
import functools
import os
import re
import warnings

import numpy as np
import pytest
from reference import cases, solve

from msoaxon import (
    Event,
    Multi,
    SynParams,
    Two,
    UnstableRestWarning,
    coincidence,
    resonance,
    run,
    somatic,
    synaptic,
)
from msoaxon._bisect import FiresWithoutInputError

# 346: every kind of question has a finite answer at least three times
SEED = int(os.environ.get("MSOAXON_RANDOM_SEED") or 346)
NIGHT = bool(os.environ.get("MSOAXON_RANDOM_SEED"))
DRAWS, PARTS = (900, 6) if NIGHT else (60, 2)  # parts: tests, for pytest-xdist
OFF = 3e-4  # how far either side of a threshold, found to 1e-4
OFF_MS = 3e-4  # and of a window's edge [ms], found to 1e-4
# A run's peak is read at the solver's steps, which differ between a search's
# run and a complete one, by up to 0.002 mV where there is no real spike.
SLACK = 0.01  # [mV]
ON_REFERENCE = 0.15  # share of the draws of events
MOST_SKIPPED = 0.3  # share of the draws
T_END = coincidence.T_END
REST = {"rebalance_rest": True}


# --- inputs: (stimulus, start, stop, amplitude, end, SynParams) --------------


def step(amp):
    return "step", 5.0, 105.0, amp, 110.0, None


def events(them, t_end=T_END):
    return "Events", 0.0, 0.0, 1.0, t_end, SynParams(t_end=t_end, events=them)


def pair(delay, amp, **kw):
    return events(synaptic.PairSource(**kw)(delay, amp))


def train(rate, dur, amp):
    them = resonance.epsg_train_events(rate, dur=dur)
    them = tuple(dataclasses.replace(e, g=amp) for e in them)
    return events(them, them[-1].t + resonance.TAIL)


def sine(f, dur, amp):
    t_end = 5.0 + dur + resonance.TAIL
    return "sine", 5.0, 5.0 + dur, amp, t_end, SynParams(t_end=t_end, f=f)


def fires(cell, stimulus, criterion):
    *stimulus, syn = stimulus
    t, x = run(cell, *stimulus, syn=syn)
    site = cell.node - 1 if isinstance(cell, Multi) else 1
    return bool((x[:, site] - x[:, 0]).max() >= criterion)


def reference_fires(cell, stimulus, criterion):
    """The same on the small reference in tests, for events."""
    two = isinstance(cell, Two)
    knobs = dict((cell.params if two else cell.membrane) or ())
    case = cases.Case(
        "two" if two else "multi",
        cases.EVENTS,
        knobs,
        syn={"events": stimulus[-1].events},
        v0=cell.v0,
        node=cell.node,
        model_type=cell.model_type,
    )
    rhs = case.rhs()
    x0 = rhs.start() if two else rhs.start(case.v0)
    site = 1 if two else cell.node - 1
    t, _ = solve.run(rhs, x0, case.max_step, stop=(site, criterion))
    return bool(t[-1] < T_END)


# --- questions ---------------------------------------------------------------


@dataclasses.dataclass
class Question:
    """What a search is asked, and what its answer claims of whole runs.

    `claims` turns the answer into (fires or not, input) pairs; `nothing` is
    the input at amplitude 0, which fires where the search says so. `at`
    gives the input of an amplitude, for coincident_threshold's error.
    """

    ask: collections.abc.Callable
    claims: collections.abc.Callable
    nothing: tuple
    at: collections.abc.Callable | None = None


def around(at, ceiling):
    """The claims of a threshold: `at` gives the input of an amplitude."""

    def claims(found):
        if np.isinf(found):
            return [(False, at(ceiling))]
        return [(True, at(found * (1 + OFF))), (False, at(found * (1 - OFF)))]

    return claims


def lowest(at, others):
    """The claims of a best delay and its threshold: at(delay, amplitude).

    No other delay needs less, but for a dip between two that are tried;
    one right beside the best delay needs no less at all.
    """

    def claims(delay, threshold):
        if np.isinf(threshold):
            return [(False, at(d, 2000.0)) for d in (0.0, *others)]
        there = around(functools.partial(at, delay), 2000.0)(threshold)
        beside = [delay - 0.03, delay + 0.03]
        less = [(d, threshold * (1 - OFF)) for d in beside if abs(d) <= 0.5]
        less += [(d, threshold * (1 - 2e-3)) for d in others]
        return there + [(False, at(d, amp)) for d, amp in less]

    return claims


def ask_step(rng, cell, by):
    amp = 10 ** rng.uniform(2.5, 4.5)
    ask = functools.partial(somatic.step_fires, cell, amp, **by)
    return Question(ask, lambda found: [(found, step(amp))], step(0.0))


def ask_rheobase(_rng, cell, by):
    ask = functools.partial(somatic.rheobase_current, cell, **by)
    return Question(ask, around(step, 1e6), step(0.0))


def ask_pair(rng, cell, by):
    delay = rng.uniform(0, 1)
    ask = functools.partial(coincidence.coincident_threshold, cell, delay, **by)
    at = functools.partial(pair, delay)
    return Question(ask, around(at, 2000.0), at(0.0), at)


def inhibition(rng):
    return synaptic.Inhibition(rng.uniform(-1, 0.5), g=rng.uniform(5, 60))


def ask_held(rng, cell, by):
    """A pre-pulse, and at times an IPSG, that the search may not scale."""
    delay = rng.uniform(-0.5, 0.5)
    held = {"pre": ((rng.uniform(-1.5, -0.3), rng.uniform(5, 45)),)}
    if rng.random() < 0.5:
        held["inh"] = inhibition(rng)
    source = synaptic.PairSource(**held)
    ask = functools.partial(
        coincidence.coincident_threshold, cell, delay, events=source, **by
    )
    at = functools.partial(pair, delay, **held)
    return Question(ask, around(at, 2000.0), at(0.0), at)


def ask_window(rng, cell, by):
    margin = 10 ** rng.uniform(-2, -0.3)
    ask = functools.partial(coincidence.coincidence_window, cell, margin, **by)

    def claims(found):
        reference = around(functools.partial(pair, 0.0), 2000.0)(
            found.threshold
        )
        if np.isinf(found.threshold):
            return reference
        amp, edge = (1 + margin) * found.threshold, found.width / 2
        if np.isnan(edge):
            return [*reference, (True, pair(1.0, amp))]
        return [
            *reference,
            (True, pair(edge - OFF_MS, amp)),
            (False, pair(edge + OFF_MS, amp)),
        ]

    return Question(ask, claims, pair(0.0, 0.0))


def ask_inhibited_window(rng, cell, by):
    margin, inh = 10 ** rng.uniform(-2, -0.3), inhibition(rng)
    source = synaptic.PairSource(inh=inh)
    at = functools.partial(pair, inh=inh)
    best = lowest(at, rng.uniform(-0.5, 0.5, 3))
    ask = functools.partial(
        coincidence.coincidence_window_edges, cell, margin, events=source, **by
    )

    def claims(found):
        out = best(found.delay, found.threshold)
        if np.isinf(found.threshold):
            return out
        amp = (1 + margin) * found.threshold
        for edge, side in ((found.lo, -1), (found.hi, 1)):
            if np.isnan(edge):
                out.append((True, at(found.delay + side, amp)))
                continue
            for wanted, off in ((True, -OFF_MS), (False, OFF_MS)):
                out.append((wanted, at(edge + side * off, amp)))
        return out

    return Question(ask, claims, pair(0.0, 0.0, inh=inh))


def ask_best_delay(rng, cell, by):
    inh = inhibition(rng)
    at, others = functools.partial(pair, inh=inh), rng.uniform(-0.5, 0.5, 3)
    source, best = synaptic.PairSource(inh=inh), lowest(at, others)
    ask = functools.partial(
        coincidence.lowest_threshold, cell, events=source, **by
    )
    return Question(ask, lambda found: best(*found), at(0.0, 0.0))


def ask_trials(rng, cell, by):
    lists = []
    for _ in range(6):
        them = []
        for _ in range(rng.integers(1, 5)):
            tau = (
                (0.3, rng.uniform(1, 4)) if rng.random() < 0.2 else (0.1, 0.18)
            )
            at, node = rng.uniform(0, 8), int(rng.choice([1, 1, 3]))
            them.append(Event(at, node, rng.uniform(8, 60), tau))
        if rng.random() < 0.3:
            them.append(synaptic.ipsg(rng.uniform(1, 8), g=30.0))
        lists.append(tuple(them))
    ask = functools.partial(
        coincidence.spiking_trials, cell, lists, workers=1, **by
    )
    nothing = events((Event(5.0, 1, 0.0),))
    return Question(
        ask,
        lambda found: list(zip(found, map(events, lists), strict=True)),
        nothing,
    )


def ask_signed_pairs(rng, cell, by):
    amp, delays = rng.uniform(45, 90), rng.uniform(-0.6, 0.6, 6)
    ask = functools.partial(
        *(coincidence.spike_probability, cell, delays, amp),
        **{"n_trials": 1, "amp_cv": 0.0, "jitter": 0.0, "workers": 1, **by},
    )

    def claims(found):
        return [
            (p == 1, pair(abs(d), amp))
            for p, d in zip(found, delays, strict=True)
        ]

    return Question(ask, claims, pair(0.0, 0.0))


def ask_train(rng, cell, _by):
    rate, dur = rng.uniform(100, 800), rng.uniform(5, 30)
    if rng.random() < 0.5:
        ask, at, ceiling = resonance.sine_threshold_current, sine, 2e4
    else:
        ask, ceiling = resonance.epsg_train_threshold_conductance, 2e3
        at = train
    ask = functools.partial(ask, cell, rate, dur=dur, rel_tol=1e-4)
    at = functools.partial(at, rate, dur)
    return Question(ask, around(at, ceiling), at(0.0))


QUESTIONS = (
    ask_step,
    ask_rheobase,
    ask_pair,
    ask_held,
    ask_window,
    ask_inhibited_window,
    ask_best_delay,
    ask_trials,
    ask_signed_pairs,
    ask_train,
)


def draw_cell(rng):
    v0, node = float(rng.choice([-68, -63, -58])), int(rng.integers(2, 12))
    some = "active-sodium", "active-KLT", "active-H", "active-KLT+H"
    kind = str(rng.choice(some)) if rng.random() < 0.2 else "active-full"
    if rng.random() < 0.6:
        params = {"r1": 8.5, "tau_est": 0.34} if rng.random() < 0.3 else None
        if node not in (3, 5):  # a Two asks for its axonal Na there (#438)
            params = {"gNa2": 140.0, **(params or {})}
        return Two(v0, node, kind, params)
    knobs = dict(REST)
    if rng.random() < 0.4:
        scale = rng.uniform(0, 1)
        knobs |= {"soma_klt_scale": scale, "ais_klt_scale": scale}
    for name, low, high, share in (
        ("temperature", 28.0, 38.0, 0.3),
        ("soma_na_vhalf", -77.0, -60.0, 0.3),
        ("ais_m_density", 0.0, 0.005, 0.2),
    ):
        if rng.random() < share:
            knobs[name] = float(rng.uniform(low, high))
    return Multi(v0, node, kind, membrane=knobs)


# --- the checks --------------------------------------------------------------


# coincident_threshold's whole error (#506), and nothing else
ELSEWHERE = re.compile(
    r"the search found no spike at the cell's node, compartment (?P<node>\d+), "
    r"but the axon met the spike criterion at another compartment: at "
    r"(?P<amp>\S+) nS, the largest amplitude that ran, compartments? "
    r"(?P<others>[\d, to]+) rose (?P<criterion>\S+) mV or more above the soma, "
    r"while compartment (?P=node) rose -?[\d.]+ mV\. A threshold of inf would "
    r"read as no spike anywhere\. Give the cell a node that met the criterion, "
    r"Multi\(node=\.\.\.\) with one of those compartments, or give a lower "
    r"criterion"
)


def elsewhere(cell, criterion, question, error):
    """(input, other compartments) of the error of #506; None for another.

    Only coincident_threshold may raise it, and only of this cell's node and
    of this criterion.
    """
    found = ELSEWHERE.fullmatch(str(error))
    if (
        type(error) is not ValueError
        or found is None
        or question.ask.func is not coincidence.coincident_threshold
        or not isinstance(cell, Multi)
        or int(found["node"]) != cell.node
        or found["criterion"] != f"{criterion:g}"
    ):
        return None
    others = []
    for part in found["others"].split(", "):
        first, _, last = part.partition(" to ")
        others += range(int(first), int(last or first) + 1)
    return question.at(float(found["amp"])), others


def met_at(cell, stimulus, criterion, compartments):
    """The compartments that met the criterion in a complete run.

    As the search counts them: at one moment that far above the soma and
    above their own start.
    """
    *stimulus, syn = stimulus
    _, x = run(cell, *stimulus, syn=syn)
    v = x[:, [c - 1 for c in compartments]]
    met = (v - x[:, :1] >= criterion) & (v - v[0] >= criterion)
    return [c for c, m in zip(compartments, met.any(axis=0), strict=True) if m]


def wrong_claims(cell, criterion, question, on_reference=False, counts=None):
    """The claims of the search's answer that a whole run contradicts.

    `counts`, if given, counts the answers that are #506's error.
    """
    wrong = []
    try:
        claims = question.claims(question.ask())
    except FiresWithoutInputError:
        claims = [(True, question.nothing)]
    except ValueError as error:
        found = elsewhere(cell, criterion, question, error)
        if found is None:
            raise
        stimulus, others = found
        claims = [(False, stimulus)]
        axon = [c for c in others if c not in (1, cell.node)]
        if axon != others or not met_at(
            cell, stimulus, criterion - SLACK, axon
        ):
            wrong.append(("met_at", others, stimulus))
        if counts is not None:
            counts["fired elsewhere"] += 1
    judges = [(fires, claims)]
    if on_reference:
        judges.append((reference_fires, claims[:2]))
    return wrong + [
        (judge.__name__, wanted, stimulus)
        for judge, them in judges
        for wanted, stimulus in them
        if wanted
        != judge(cell, stimulus, criterion + (-SLACK if wanted else SLACK))
    ]


def rests(cell):
    """False if the model warns that the cell's rest is unstable."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(cell, "step", 5.0, 6.0, 0.0, 6.0)
    return not any(issubclass(w.category, UnstableRestWarning) for w in caught)


@pytest.fixture(autouse=True)
def _same_length(monkeypatch):
    # the reference's cases end at 15 ms, and a late spike comes after that
    monkeypatch.setattr(cases, "T_END", T_END)


@pytest.mark.parametrize("part", range(PARTS))
def test_random_searches_agree_with_whole_runs(part):
    draws, counts, bad = range(part, DRAWS, PARTS), collections.Counter(), []
    for i in draws:
        rng = np.random.default_rng([SEED, i])
        cell, criterion = draw_cell(rng), float(rng.choice([5, 10, 10, 20]))
        if not rests(cell):
            counts["skipped"] += 1
            continue
        ask = QUESTIONS[i % len(QUESTIONS)]
        if ask is ask_train:  # which has no criterion to set
            criterion = resonance.FACTOR
        question = ask(rng, cell, {"criterion": criterion})
        events = question.nothing[0] == "Events" and ask is not ask_train
        check = events and rng.random() < ON_REFERENCE
        wrong = wrong_claims(cell, criterion, question, check, counts)
        counts["checked"] += 1
        if wrong:
            print(f"draw {i}: {ask.__name__}", cell, criterion, wrong)
            bad.append(i)
    print(f"MSOAXON_RANDOM_SEED={SEED}, part {part}:", dict(counts))
    assert not bad, f"seed {SEED}, draws {bad}"
    assert counts["skipped"] <= MOST_SKIPPED * len(draws)


# --- cells and inputs that a search once got wrong ---------------------------


def asked(cell, search, at, top=2000.0, **kw):
    ask = functools.partial(search, cell, **kw)
    return cell, 10.0, Question(ask, around(at, top), at(0.0), at)


def two_dips(cell, inh):
    """The delay of the lower dip is -0.5 ms: nothing less fires there."""
    source, at = synaptic.PairSource(inh=inh), functools.partial(pair, inh=inh)
    ask = functools.partial(coincidence.lowest_threshold, cell, events=source)

    def claims(found):
        there = functools.partial(at, found.delay)
        less = found.threshold * (1 - 2e-3)
        return [
            *around(there, 2000.0)(found.threshold),
            (False, at(-0.5, less)),
        ]

    return cell, 10.0, Question(ask, claims, at(0.0, 0.0))


def late_spike(f=390.9620769881752, dur=21.480811890016696):
    ask = functools.partial(resonance.sine_threshold_current, freq=f, dur=dur)
    at = functools.partial(sine, f, dur)
    return asked(
        Two(v0=-63.0, node=6, params={"gNa2": 140.0}), ask, at, rel_tol=1e-4
    )


# Draw 503 of seed 51726857018, the first that got #506's error: a pre-pulse
# and a pair of up to 2000 nS at the soma raise compartment 2 by 6.24 mV above
# it, while the axon fires from compartment 4 on.
DRAW_503 = Multi(
    -58.0,
    2,
    membrane={
        "ais_klt_scale": 0.9815964860793609,
        "ais_m_density": 0.0033908289473603154,
        "rebalance_rest": True,
        "soma_klt_scale": 0.9815964860793609,
        "temperature": 30.907608579536106,
    },
)
HELD_503 = {"pre": ((-0.6574568370419758, 22.052982242007445),)}


def question_503(search=None):
    """The draw's own question, or the same of another function."""
    delay = -0.43585983812325657
    ask = functools.partial(
        *(search or coincidence.coincident_threshold, DRAW_503, delay),
        events=synaptic.PairSource(**HELD_503),
        criterion=20.0,
    )
    at = functools.partial(pair, delay, **HELD_503)
    return Question(ask, around(at, 2000.0), at(0.0), at)


together = functools.partial(pair, 0.0)
THRESHOLD = coincidence.coincident_threshold
FIXED = {
    # the threshold is 47.756 nS, and one step up from 40 passes the ceiling
    "#299": asked(Two(), THRESHOLD, together, 47.8, guess=40.0, ceiling=47.8),
    "#300, strong inhibition": two_dips(
        Two(v0=-58.0, params={"r1": 8.5, "tau_est": 0.34, "gKHT": 0}),
        synaptic.Inhibition(-0.2, g=150.0),
    ),
    "#300, inhibited axon": two_dips(Two(), synaptic.Inhibition(-0.2, node=3)),
    "#337": asked(Multi(membrane=REST), THRESHOLD, together, rel_tol=1e-300),
    # fires at 1 ms, before the input
    "#280": asked(Multi(-63.0, 10, "active-sodium"), THRESHOLD, together),
    # the cell fires 4 ms after the sine's end
    "#363": late_spike(),
    # inf: the solver used to give up at currents that no cell sees
    "#339": asked(
        Two(node=9, model_type="active-H", params={"gNa2": 140.0}),
        somatic.rheobase_current,
        step,
    ),
    # an error: the axon fires, but not at the cell's node
    "#506": (DRAW_503, 20.0, question_503()),
}


@pytest.mark.parametrize("name", FIXED)
def test_an_old_fault_stays_fixed(name):
    assert not wrong_claims(*FIXED[name])


def error_503():
    with pytest.raises(ValueError, match="A threshold of inf would") as caught:
        question_503().ask()
    return str(caught.value)


def test_a_spike_elsewhere_is_an_answer_that_whole_runs_check():
    counts = collections.Counter()
    question = question_503()
    assert not wrong_claims(DRAW_503, 20.0, question, True, counts)
    assert counts == {"fired elsewhere": 1}
    stimulus, others = elsewhere(
        DRAW_503, 20.0, question, ValueError(error_503())
    )
    assert stimulus == question.at(2000.0)
    assert others == list(range(4, 46))
    assert met_at(DRAW_503, stimulus, 20.0, others) == others


def raising(text, kind=ValueError):
    def search(*_a, **_kw):
        raise kind(text)

    return search


def test_the_error_where_the_node_fired_is_wrong(monkeypatch):
    # at a criterion of 5 mV the node itself meets it, by the same run
    text = error_503().replace(" rose 20 mV", " rose 5 mV")
    search = raising(text)
    monkeypatch.setattr(coincidence, "coincident_threshold", search)
    question = question_503()
    assert wrong_claims(DRAW_503, 5.0, question, True) == [
        ("fires", False, question.at(2000.0)),
        ("reference_fires", False, question.at(2000.0)),
    ]


@pytest.mark.parametrize(
    ("old", "new", "others", "amp"),
    [
        # 1 nS fires nothing
        ("at 2000 nS", "at 1 nS", [*range(4, 46)], 1.0),
        # compartment 3 is the one between, which does not reach 20 mV
        ("compartments 4 to 45", "compartment 3", [3], 2000.0),
        # neither the soma nor the node is another compartment of the axon
        ("compartments 4 to 45", "compartments 1, 4 to 45", None, 2000.0),
        ("compartments 4 to 45", "compartments 2, 4 to 45", None, 2000.0),
    ],
)
def test_the_error_where_no_other_compartment_fired_is_wrong(
    old, new, others, amp, monkeypatch
):
    text = error_503()
    assert text.count(old) == 1
    search = raising(text.replace(old, new))
    monkeypatch.setattr(coincidence, "coincident_threshold", search)
    question = question_503()
    ((judge, named, stimulus),) = wrong_claims(DRAW_503, 20.0, question)
    assert judge == "met_at"
    assert others is None or named == others
    assert stimulus == question.at(amp)


def test_any_other_error_still_fails(monkeypatch):
    text = error_503()
    # the same text from another search
    with pytest.raises(ValueError, match="the search found no spike"):
        wrong_claims(DRAW_503, 20.0, question_503(raising(text)))
    others = [
        "ceiling must be > 0",
        text + ".",
        text.replace("compartment 2", "compartment 3"),
        text.replace("rose 20 mV", "rose 10 mV"),
    ]
    for other in others:
        search = raising(other)
        monkeypatch.setattr(coincidence, "coincident_threshold", search)
        with pytest.raises(ValueError, match=f"^{re.escape(other)}$"):
            wrong_claims(DRAW_503, 20.0, question_503())
    search = raising(text, kind=type("Another", (ValueError,), {}))
    monkeypatch.setattr(coincidence, "coincident_threshold", search)
    with pytest.raises(ValueError, match="the search found no spike"):
        wrong_claims(DRAW_503, 20.0, question_503())


def test_the_other_searches_give_inf_where_a_spike_is_elsewhere():
    by = {"criterion": 20.0}
    source = synaptic.PairSource()
    with pytest.raises(ValueError, match=ELSEWHERE):
        coincidence.coincident_threshold(DRAW_503, 0.0, **by)
    found = [
        *coincidence.coincident_threshold_curve(
            DRAW_503, [0.0], workers=1, **by
        ),
        coincidence.lowest_threshold(DRAW_503, events=source, **by).threshold,
        coincidence.coincidence_window(DRAW_503, 0.1, **by).threshold,
        coincidence.coincidence_window_edges(
            DRAW_503, 0.1, events=source, **by
        ).threshold,
    ]
    assert found == [np.inf] * 4


# Draw 782 of seed 51072790285. Its rebalanced rest is stable with every
# channel (-0.002/ms) but a saddle with active-sodium's alone (+0.370/ms),
# so the cell fires from nothing given time: the smallest pair "found" was
# the one whose runaway reaches the criterion at the end of the run, and
# neither solver could tell at its tolerance whether 1.0003 times it fires.
# The rest is judged with the run's own channels (A23), so the draw warns
# and is skipped.
SADDLE_KLT = 0.061529317039591414
DRAW_782 = Multi(
    -58.0,
    9,
    "active-sodium",
    membrane={
        "ais_klt_scale": SADDLE_KLT,
        "rebalance_rest": True,
        "soma_klt_scale": SADDLE_KLT,
        "temperature": 31.98592694861022,
    },
)


def test_a_rest_unstable_with_the_runs_own_channels_is_skipped():
    with pytest.warns(UnstableRestWarning, match=r"active-sodium: .* \+0\.370"):
        run(DRAW_782, "step", 5.0, 6.0, 0.0, 6.0)
    assert not rests(DRAW_782)
    assert rests(dataclasses.replace(DRAW_782, model_type="active-full"))
