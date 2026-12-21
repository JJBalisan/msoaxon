"""Random cells and inputs: every search against whole runs (#342, T3).

A draw is a cell, a criterion and one question to a search. Its answer has to
hold in complete runs, which stop on nothing: just above a threshold the cell
fires, just below it does not, and a trial's yes or no is the run's. Part of
the draws is repeated on the scipy reference in tests/reference, so that the
answer does not rest on the crate's solver alone.

A pull request always gets the same few draws. MSOAXON_RANDOM_SEED=<n> gives
the night's number of them from seed n, which nightly.yml sets to its run's
number; a failure prints the seed, so the same variable repeats it.

Cells with an unstable rest are skipped and counted: they can leave it at any
time, so whether they fire is up to the solver's rounding. Two known faults
(in fault) are counted too, so that the night fails on new ones only.
"""

import collections
import dataclasses
import functools
import os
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
    _dispatch,
    coincidence,
    resonance,
    run,
    somatic,
    synaptic,
)
from msoaxon._bisect import FiresWithoutInputError

pytest.importorskip("msoaxon_fast")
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
MOST_SKIPPED, MOST_FAULTS = 0.3, 0.03  # shares of the draws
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


LATE = Two(v0=-63.0, node=6)  # the cell of #363
SILENT = np.geomspace(1e3, 1e5, 9)  # see fault()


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
    the input at amplitude 0, which fires where the search says so.
    """

    ask: collections.abc.Callable
    claims: collections.abc.Callable
    nothing: tuple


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
    return Question(ask, around(at, 2000.0), at(0.0))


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
    return Question(ask, around(at, 2000.0), at(0.0))


def ask_window(rng, cell, by):
    margin = 10 ** rng.uniform(-2, -0.3)
    ask = functools.partial(coincidence.coincidence_window, cell, margin, **by)

    def claims(found):
        reference = around(functools.partial(pair, 0.0), 2000.0)(found.th0)
        if np.isinf(found.th0):
            return reference
        amp, edge = (1 + margin) * found.th0, found.width / 2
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
        out = best(found.best, found.th0)
        if np.isinf(found.th0):
            return out
        amp = (1 + margin) * found.th0
        for edge, side in ((found.lo, -1), (found.hi, 1)):
            if np.isnan(edge):
                out.append((True, at(found.best + side, amp)))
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


def wrong_claims(cell, criterion, question, on_reference=False):
    """The claims of the search's answer that a whole run contradicts."""
    try:
        claims = question.claims(question.ask())
    except FiresWithoutInputError:
        claims = [(True, question.nothing)]
    judges = [(fires, claims)]
    if on_reference:
        judges.append((reference_fires, claims[:2]))
    return [
        (judge.__name__, wanted, stimulus)
        for judge, them in judges
        for wanted, stimulus in them
        if wanted
        != judge(cell, stimulus, criterion + (-SLACK if wanted else SLACK))
    ]


def fault(monkeypatch, ask, cell, criterion, question, on_reference):
    """The wrong claims, and the known fault that explains them, if any.

    #363, the search ends a run before a late spike: only the threshold of a
    sine in the one cell where it was found, and only if the search is right
    without its early stop. #339, the solver gives up at currents no cell
    sees: only the rheobase of a Two with h alone, and only if complete runs
    find it silent from 1e3 to 1e5 pA.
    """
    case = cell, criterion, question, on_reference
    two = isinstance(cell, Two)
    try:
        wrong = wrong_claims(*case)
    except RuntimeError as error:
        if (
            not (two and ask is ask_rheobase and cell.model_type == "active-H")
            or "Step size is too small" not in str(error)
            or any(fires(cell, step(a), criterion) for a in SILENT)
        ):
            raise
        return [str(error)], "#339"
    if wrong and question.nothing[0] == "sine" and cell == LATE:
        with monkeypatch.context() as patch:
            patch.setattr(_dispatch, "STOP_WHEN_SETTLED", False)
            if not wrong_claims(*case):
                return wrong, "#363"
    return wrong, None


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
def test_random_searches_agree_with_whole_runs(part, monkeypatch):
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
        wrong, known = fault(monkeypatch, ask, cell, criterion, question, check)
        counts[known or "checked"] += 1
        if wrong:
            print(f"draw {i}: {ask.__name__}, {known=}", cell, criterion, wrong)
        if wrong and not known:
            bad.append(i)
    print(f"MSOAXON_RANDOM_SEED={SEED}, part {part}:", dict(counts))
    assert not bad, f"seed {SEED}, draws {bad}"
    assert counts["skipped"] <= MOST_SKIPPED * len(draws)
    assert counts["#363"] + counts["#339"] <= MOST_FAULTS * len(draws)


# --- cells and inputs that a search once got wrong ---------------------------


def asked(cell, search, at, top=2000.0, **kw):
    ask = functools.partial(search, cell, **kw)
    return cell, 10.0, Question(ask, around(at, top), at(0.0))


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
    ask = functools.partial(resonance.sine_threshold_current, f=f, dur=dur)
    at = functools.partial(sine, f, dur)
    return asked(LATE, ask, at, rel_tol=1e-4)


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
}
# Wrong today. A run is stopped once all voltages fall after the input's end,
# but this cell fires 4 ms later: the threshold comes out 0.03% too high.
SETTLED = late_spike()
SOLVER = asked(
    Two(node=9, model_type="active-H"), somatic.rheobase_current, step
)
OPEN = {
    "#363": (SETTLED, AssertionError),
    "#339": (SOLVER, RuntimeError),
}


@pytest.mark.parametrize("name", FIXED)
def test_an_old_fault_stays_fixed(name):
    assert not wrong_claims(*FIXED[name])


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            case, id=name, marks=pytest.mark.xfail(raises=error, strict=True)
        )
        for name, (case, error) in OPEN.items()
    ],
)
def test_an_open_fault(case):
    """Fixed? Then move the case to FIXED and drop its name from fault()."""
    assert not wrong_claims(*case)
