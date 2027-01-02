"""Short-term depression as an option of a chain's Link (#636).

A link with `u` and `recovery_ms` tires: its events are those of
trains.depressing_events for the times at which its spikes arrive, with
the link's strength as the rested peak. Each link tires by itself.
"""

import dataclasses
import math

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, Two, chains, populations, synaptic, trains

T_END = 70.0
U, RECOVERY = 0.15, 25.0  # Brughera et al 2021, Table 1
TIMES = (5.0, 7.5, 10.0, 12.5, 15.0, 65.0)
FIBRE = trains.Train("fibre", "input", TIMES)


def link(source="fibre", target="cell", delay=0.5, strength=120.0, **more):
    return chains.Link(source, target, delay, strength, **more)


def tiring(source="fibre", target="cell", delay=0.5, strength=120.0, **more):
    more = {"u": U, "recovery_ms": RECOVERY} | more
    return chains.Link(source, target, delay, strength, **more)


def by_hand(cell, events, t_end=T_END):
    syn = msoaxon.SynParams(t_end=t_end, events=events)
    return msoaxon.run(cell, "Events", 0.0, 0.0, 1.0, t_end, syn=syn)


def same_bits(run, cell, events):
    t, x = by_hand(cell, events)
    return (
        run.events == tuple(events)
        and np.array_equal(run.t, t)
        and np.array_equal(run.x, x)
    )


@pytest.mark.parametrize("cell", [Two(), Multi()], ids=["Two", "Multi"])
def test_a_tiring_link_gives_the_bits_of_depressing_events_by_hand(cell):
    made = tiring(delay=0.5, strength=150.0, tau=(0.3, 2.0), e_rev=-5.0)
    (run,) = (
        chains.Chain({"fibre": FIBRE, "cell": cell}, [made]).run(T_END).values()
    )
    events = trains.depressing_events(
        [t + 0.5 for t in TIMES], 150.0, U, RECOVERY, tau=(0.3, 2.0), e_rev=-5.0
    )
    assert [e.g for e in events][0] == 150.0
    assert len({e.g for e in events}) == len(TIMES)  # it tires
    assert same_bits(run, cell, events)


def test_a_tiring_link_from_a_cell_uses_that_cells_spikes():
    chain = chains.Chain(
        {"fibre": FIBRE, "first": Two(), "cell": Two()},
        [
            link("fibre", "first", strength=200.0),
            tiring("first", "cell", 1.0, 300.0, site=2, hypothesis=True),
        ],
    )
    runs = chain.run(T_END)
    spikes = runs["first"].train.times_ms
    assert len(spikes) >= 3
    events = trains.depressing_events(
        [t + 1.0 for t in spikes], 300.0, U, RECOVERY, node=2
    )
    assert same_bits(runs["cell"], Two(), events)


def test_the_strength_is_the_rested_peak_and_the_docs_numbers_come_back():
    made = tiring(delay=0.0, strength=120.0)
    (run,) = (
        chains.Chain({"fibre": FIBRE, "cell": Two()}, [made])
        .run(T_END)
        .values()
    )
    peaks = [round(e.g, 1) for e in run.events]
    assert peaks == [120.0, 103.7, 91.2, 81.6, 74.1, 112.3]  # docs/networks.md


def test_the_steady_level_is_that_of_the_formula():
    step = 2.5  # ms
    times = [5.0 + step * i for i in range(400)]
    cells = {"fibre": trains.Train("fibre", "input", times), "cell": Two()}
    (run,) = chains.Chain(cells, [tiring(strength=36.0)]).run(1100.0).values()
    e = math.exp(-step / RECOVERY)
    steady = 36.0 * (1.0 - e) / (1.0 - (1.0 - U) * e)  # docs/networks.md
    assert len(run.events) == 400
    assert run.events[-1].g == pytest.approx(steady, rel=1e-12)
    assert run.events[0].g == 36.0
    assert 0.3 * 36.0 < steady < 0.5 * 36.0


def test_u_of_0_is_a_link_that_does_not_tire_to_the_bit():
    cells = {"fibre": FIBRE, "cell": Two()}
    plain = chains.Chain(cells, [link()]).run(T_END)["cell"]
    never = chains.Chain(cells, [tiring(u=0.0)]).run(T_END)["cell"]
    assert never.events == plain.events
    assert np.array_equal(never.x, plain.x)


def test_each_link_tires_by_itself_also_from_one_source():
    both = [tiring(strength=100.0), tiring(strength=100.0, site=2)]
    alone = chains.Chain({"fibre": FIBRE, "cell": Two()}, both[:1])
    pair = chains.Chain({"fibre": FIBRE, "cell": Two()}, both)
    first = alone.run(T_END)["cell"].events
    events = pair.run(T_END)["cell"].events
    assert events[: len(TIMES)] == first
    assert [e.g for e in events[len(TIMES) :]] == [e.g for e in first]
    assert {e.node for e in events[len(TIMES) :]} == {2}


def test_a_plain_link_beside_a_tiring_one_keeps_its_strength():
    links = [tiring(strength=100.0), link(strength=40.0, delay=1.0)]
    events = (
        chains.Chain({"fibre": FIBRE, "cell": Two()}, links)
        .run(T_END)["cell"]
        .events
    )
    assert [e.g for e in events[len(TIMES) :]] == [40.0] * len(TIMES)


def test_every_run_starts_rested():
    chain = chains.Chain({"fibre": FIBRE, "cell": Two()}, [tiring()])
    first, again = chain.run(T_END)["cell"], chain.run(T_END)["cell"]
    assert first.events == again.events
    assert first.events[0].g == 120.0
    assert np.array_equal(first.x, again.x)


def test_a_spike_whose_event_comes_after_the_run_is_left_out():
    chain = chains.Chain({"fibre": FIBRE, "cell": Two()}, [tiring()])
    short, whole = chain.run(20.0)["cell"], chain.run(T_END)["cell"]
    assert short.events == whole.events[:5]


def test_a_tiring_link_keeps_its_numbers_as_floats():
    made = chains.Link("a", "b", 1, 2, u=1, recovery_ms=25)
    assert (made.u, made.recovery_ms) == (1.0, 25.0)
    assert type(made.u) is float and type(made.recovery_ms) is float
    plain = link()
    assert plain.u is None and plain.recovery_ms is None
    names = [f.name for f in dataclasses.fields(chains.Link)]
    assert names[-2:] == ["u", "recovery_ms"]


@pytest.mark.parametrize(
    "more", [{"u": 0.2}, {"recovery_ms": 25.0}], ids=["u", "recovery_ms"]
)
def test_one_of_the_two_alone_is_refused(more):
    with pytest.raises(ValueError, match="both u and recovery_ms, or neither"):
        link(**more)


@pytest.mark.parametrize(
    ("more", "said"),
    [
        ({"u": -0.1}, "u must be from 0 to 1"),
        ({"u": 1.5}, "u must be from 0 to 1"),
        ({"u": math.nan}, "u"),
        ({"recovery_ms": 0.0}, "recovery_ms must be above 0"),
        ({"recovery_ms": -25.0}, "recovery_ms must be above 0"),
        ({"recovery_ms": math.inf}, "recovery_ms"),
    ],
)
def test_numbers_that_depressing_events_refuses_are_refused(more, said):
    with pytest.raises(ValueError, match=said):
        tiring(**more)


@pytest.mark.parametrize(
    "more", [{"u": True}, {"u": "0.2"}, {"recovery_ms": False}, {"u": [0.2]}]
)
def test_what_is_no_number_is_refused(more):
    with pytest.raises(TypeError):
        tiring(**more)


def test_a_population_does_not_take_a_tiring_link_yet():
    cells, sides = {"cell": Two()}, {"cell": "left"}
    with pytest.raises(ValueError, match="tiring link"):
        populations.Population(cells, sides, [FIBRE], [tiring()])
    populations.Population(cells, sides, [FIBRE], [link()])


def test_an_inhibitory_link_can_tire():
    made = tiring(
        strength=80.0, tau=synaptic.IPSG_TAU, e_rev=synaptic.IPSG_E_REV
    )
    (run,) = (
        chains.Chain({"fibre": FIBRE, "cell": Two()}, [made])
        .run(T_END)
        .values()
    )
    assert {e.e_rev for e in run.events} == {synaptic.IPSG_E_REV}
    assert run.events[1].g < run.events[0].g == 80.0


def test_a_tiring_link_is_saved_and_read_as_it_is():
    from msoaxon import _parts  # noqa: PLC0415  (only here)

    for made in (tiring(), link()):
        assert _parts._unpack(_parts._pack(made)) == made
