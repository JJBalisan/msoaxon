"""A one-way chain of cells, linked by their spikes (#611)."""

import warnings

import numpy as np
import pytest
import test_trains

import msoaxon
from msoaxon import Event, Multi, Two, chains, multi, synaptic, trains

T_END = 30.0
# strong test inputs: one EPSG of about 96 nS fires these cells
OWN = (Event(t=5.0, g=120.0), Event(t=12.0, g=120.0))


def link(source, target, delay=1.0, strength=120.0, **more):
    return chains.Link(source, target, delay, strength, **more)


def by_hand(cell, events):
    syn = msoaxon.SynParams(t_end=T_END, events=events)
    return msoaxon.run(cell, "Events", 0.0, 0.0, 1.0, T_END, syn=syn)


def test_a_chain_gives_the_bits_of_runs_with_hand_made_events():
    fibre = trains.Train("fibre", "input", [2.0, 20.5])
    chain = chains.Chain(
        {"c": Two(), "b": Multi(), "a": Two(), "f": fibre},
        [
            link("a", "b", hypothesis=True),
            link("f", "b", 0.25, 80.0, site=2),
            link("b", "c", 0.5, 150.0, hypothesis=True),
            link("a", "c", 2.0, 60.0, site=2, hypothesis=True),
        ],
        {"a": OWN, "c": (Event(t=25.0, g=120.0),)},
    )
    assert chain.order == ("a", "b", "c")
    runs = chain.run(T_END)
    assert list(runs) == ["a", "b", "c"]

    t_a, x_a = by_hand(Two(), OWN)
    spikes_a = trains.crossing_times(t_a, x_a, 2)
    assert len(spikes_a) == 2
    events_b = (
        *(Event(t=s + 1.0, node=1, g=120.0) for s in spikes_a),
        Event(t=2.25, node=2, g=80.0),
        Event(t=20.75, node=2, g=80.0),
    )
    t_b, x_b = by_hand(Multi(), events_b)
    spikes_b = trains.crossing_times(t_b, x_b, 3)
    assert len(spikes_b) >= 3  # it fires for a, and for the fibre
    events_c = (
        Event(t=25.0, g=120.0),
        *(Event(t=s + 0.5, node=1, g=150.0) for s in spikes_b),
        *(Event(t=s + 2.0, node=2, g=60.0) for s in spikes_a),
    )
    t_c, x_c = by_hand(Two(), events_c)

    for name, t, x, events in (
        ("a", t_a, x_a, OWN),
        ("b", t_b, x_b, events_b),
        ("c", t_c, x_c, events_c),
    ):
        assert runs[name].events == events
        assert runs[name].t.tobytes() == t.tobytes()
        assert runs[name].x.tobytes() == x.tobytes()
    assert runs["b"].train == trains.Train("b", "chain", spikes_b)
    assert runs["c"].train.times_ms == trains.crossing_times(t_c, x_c, 2)


def test_a_second_run_gives_the_same_bits():
    chain = chains.Chain(
        {"a": Two(), "b": Two()}, [link("a", "b", hypothesis=True)], {"a": OWN}
    )
    one, two = chain.run(T_END), chain.run(T_END)
    assert one["b"].x.tobytes() == two["b"].x.tobytes()
    assert one["b"].train == two["b"].train
    assert len(one["b"].train.times_ms) == 2


def test_a_cell_without_events_is_run_with_no_input():
    chain = chains.Chain(
        {"a": Two(), "b": Two()}, [link("a", "b", hypothesis=True)]
    )
    runs = chain.run(10.0)
    assert runs["a"].events == runs["b"].events == ()
    assert runs["b"].train == trains.Train("b", "chain")
    t, x = msoaxon.run(
        Two(),
        "Events",
        0.0,
        0.0,
        1.0,
        10.0,
        syn=msoaxon.SynParams(t_end=10.0, events=(chains.NO_INPUT,)),
    )
    assert runs["b"].x.tobytes() == x.tobytes()
    assert np.ptp(x[:, 0]) < 1e-6  # 0 nS moves nothing: a Two starts at rest


def test_an_event_after_the_end_of_the_run_is_left_out():
    fibre = trains.Train("f", "input", [1.0, 9.5, 9.9])
    events = chains._link_events([link("f", "a", 0.5, 3.0)], {"f": fibre}, 10.0)
    assert events == (Event(t=1.5, node=1, g=3.0),)  # 10.0 is not in the run


@pytest.mark.parametrize(
    "links",
    [
        [("a", "a")],
        [("a", "b"), ("b", "a")],
        [("a", "b"), ("b", "c"), ("c", "b")],
    ],
)
def test_a_loop_is_refused(links):
    cells = {"a": Two(), "b": Two(), "c": Two()}
    links = [link(*pair, hypothesis=True) for pair in links]
    with pytest.raises(ValueError, match="loop"):
        chains.Chain(cells, links)


def test_a_link_between_two_cells_must_be_marked_as_a_hypothesis():
    cells = {"a": Two(), "b": Multi(), "f": trains.Train("f", "input")}
    with pytest.raises(ValueError, match="hypothesis=True"):
        chains.Chain(cells, [link("a", "b")])
    marked = link("a", "b", hypothesis=True)
    chain = chains.Chain(cells, [link("f", "a"), marked, link("f", "b")])
    assert chain.hypotheses == (marked,)


def test_an_inhibitory_link_gives_the_bits_of_an_ipsg_by_hand():
    """And it keeps the cell from firing, which it does without it."""
    fibres = {
        "left": trains.Train("left", "input", [5.0]),
        "right": trains.Train("right", "input", [4.5]),
    }
    excitatory = chains.Link("left", "a", 0.5, 105.0)
    kinetics = {"tau": synaptic.IPSG_TAU, "e_rev": synaptic.IPSG_E_REV}

    def run(*links):
        return chains.Chain({"a": Two(), **fibres}, links).run(T_END)["a"]

    alone = run(excitatory)
    held = run(excitatory, chains.Link("right", "a", 0.5, 40.0, **kinetics))
    events = (Event(t=5.5, g=105.0), synaptic.ipsg(5.0, g=40.0))
    assert held.events == events
    t, x = by_hand(Two(), events)
    assert held.t.tobytes() == t.tobytes()
    assert held.x.tobytes() == x.tobytes()
    assert len(alone.train.times_ms) == 1
    assert held.train.times_ms == ()


def test_a_link_has_no_default_delay_or_strength():
    with pytest.raises(TypeError, match="strength"):
        chains.Link("a", "b", 1.0)
    with pytest.raises(TypeError, match="delay"):
        chains.Link("a", "b", strength=1.0)
    with pytest.raises(TypeError, match="delay"):
        chains.Link("a", "b", hypothesis=True)


@pytest.mark.parametrize(
    ("fields", "error"),
    [
        ({"delay": -0.1}, ValueError),
        ({"delay": float("nan")}, ValueError),
        ({"strength": -1.0}, ValueError),
        ({"strength": float("inf")}, ValueError),
        ({"strength": True}, TypeError),
        ({"site": 0}, ValueError),
        ({"site": 1.5}, ValueError),
        ({"hypothesis": 1}, TypeError),
        ({"source": ""}, ValueError),
        ({"target": 3}, TypeError),
        ({"tau": (1.5, 0.28)}, ValueError),
        ({"tau": (0.0, 1.5)}, ValueError),
        ({"tau": (0.28, float("nan"))}, ValueError),
        ({"tau": (0.28, True)}, TypeError),
        ({"e_rev": float("inf")}, ValueError),
        ({"e_rev": True}, TypeError),
    ],
)
def test_a_link_checks_what_it_holds(fields, error):
    with pytest.raises(error):
        chains.Link(
            **{"source": "a", "target": "b", "delay": 1.0, "strength": 1.0}
            | fields
        )


@pytest.mark.parametrize(
    "tau",
    [
        None,
        1.5,
        np.array(0.28),
        (),
        (0.28,),
        (0.1, 0.2, 0.3),
        np.array([[0.1, 0.2], [0.3, 0.4]]),
        np.array([[0.1], [0.2]]),
        ([0.1], [0.2]),
        (np.array([0.1]), np.array([0.2])),
    ],
)
def test_a_link_says_that_tau_is_two_numbers(tau):
    with pytest.raises(TypeError, match=r"^tau must be two numbers \(rise, "):
        link("a", "b", tau=tau)


def test_a_link_says_which_time_constants_it_refuses():
    with pytest.raises(ValueError, match="^tau must be 0 < rise < decay, got"):
        link("a", "b", tau=(1.5, 0.28))


@pytest.mark.parametrize(
    "tau", [[0.28, 1.5], np.array([0.28, 1.5]), (np.float64(0.28), 1.5)]
)
def test_an_inhibitory_link_keeps_plain_numbers(tau):
    made = link("a", "b", tau=tau, e_rev=np.float64(-80.0))
    assert type(made.tau) is tuple
    assert [type(x) for x in (*made.tau, made.e_rev)] == [float] * 3
    plain = link("a", "b", tau=(0.28, 1.5), e_rev=-80.0)
    assert made == plain
    assert hash(made) == hash(plain)


def test_a_link_keeps_plain_numbers():
    made = chains.Link("a", "b", 1, np.float64(2.0), site=2.0)
    assert (type(made.delay), type(made.strength), type(made.site)) == (
        float,
        float,
        int,
    )


@pytest.mark.parametrize(
    ("cells", "links", "inputs", "error", "why"),
    [
        ({"a": Two()}, [link("a", "b")], None, ValueError, "no member"),
        ({"a": Two()}, [link("f", "a")], None, ValueError, "no member"),
        (
            {"a": Two(), "f": trains.Train("f", "input")},
            [link("a", "f")],
            None,
            ValueError,
            "fibre",
        ),
        ({"a": Two()}, [("a", "a")], None, TypeError, "Link"),
        ({"a": 3}, [], None, TypeError, "Multi, a Two, a Cell or a Train"),
        ({"a": Multi(node=1)}, [], None, ValueError, "no spike test"),
        ({"a": Two()}, [], {"b": OWN}, ValueError, "no cell"),
        ({"a": Two()}, [], {"a": [5.0]}, TypeError, "Events"),
    ],
)
def test_a_chain_checks_its_members(cells, links, inputs, error, why):
    with pytest.raises(error, match=why):
        chains.Chain(cells, links, inputs)


@pytest.mark.parametrize("spikes", [[1.0], []])
@pytest.mark.parametrize(
    ("cell", "site"),
    [
        (Multi(), 46),
        (Two(), 46),
        (Multi(node=4, morph=multi.with_axon(ais_start=10.0)), 47),
    ],
)
def test_a_site_the_cell_lacks_is_refused_when_the_chain_is_made(
    cell, site, spikes
):
    # also when the source is silent, and no event would show the fault
    members = {"f": trains.Train("f", "input", spikes), "a": cell}
    with pytest.raises(ValueError, match="site"):
        chains.Chain(members, [link("f", "a", site=site)])
    chain = chains.Chain(members, [link("f", "a", site=site - 1)])
    assert chain.run(5.0)["a"].train.source == "a"


@pytest.mark.parametrize("t_end", [0.0, -5.0, float("inf"), float("nan")])
def test_a_run_needs_a_length(t_end):
    for chain in (chains.Chain({}, []), chains.Chain({"a": Two()}, [])):
        with pytest.raises(ValueError, match="t_end"):
            chain.run(t_end)


def test_the_criterion_of_a_run_is_the_one_given():
    chain = chains.Chain(
        {"a": Two(), "b": Two()}, [link("a", "b", hypothesis=True)], {"a": OWN}
    )
    usual, higher = chain.run(T_END), chain.run(T_END, criterion=30.0)
    t, x = by_hand(Two(), OWN)
    times = trains.crossing_times(t, x, 2, criterion=30.0)
    assert higher["a"].train.times_ms == times
    assert len(times) == 2
    # the axon passes 30 mV later than 10 mV, so b's events are later too
    assert all(
        late > early
        for late, early in zip(times, usual["a"].train.times_ms, strict=True)
    )
    assert higher["b"].events == tuple(
        Event(t=s + 1.0, node=1, g=120.0) for s in times
    )
    assert higher["b"].events != usual["b"].events


def test_the_trains_have_the_chain_s_population():
    chain = chains.Chain({"a": Two()}, [], {"a": OWN}, population="MSO left")
    assert chain.run(T_END)["a"].train.population == "MSO left"
    assert chains.Chain({"a": Two()}, []).run(5.0)["a"].train.population == (
        "chain"
    )


def given(cell, value=None):
    return value


def test_a_link_and_a_run_are_saved_in_a_batch_part(tmp_path):
    made = link("a", "b", site=2, hypothesis=True, tau=(0.3, 2.0), e_rev=-75.0)
    run = chains.Chain({"a": Two()}, [], {"a": OWN}).run(T_END)["a"]
    value = {"link": made, "run": run}
    msoaxon.batch_part(given, [Two()], tmp_path, 0, 1, workers=1, value=value)
    (row,) = msoaxon.join_batch(tmp_path)
    assert row["value"]["link"] == made
    back = row["value"]["run"]
    assert type(back) is chains.Run
    assert back.t.tobytes() == run.t.tobytes()
    assert back.x.tobytes() == run.x.tobytes()
    assert (back.train, back.events) == (run.train, run.events)


def test_a_link_whose_events_all_come_after_the_run_warns():
    # a delay in microseconds, say: 500 for 0.5 ms
    fibre = trains.Train("f", "input", [1.0, 2.0])
    chain = chains.Chain({"f": fibre, "a": Two()}, [link("f", "a", 500.0)])
    with pytest.warns(msoaxon.StimulusWarning, match="after the end"):
        runs = chain.run(10.0)
    assert runs["a"].events == ()


@pytest.mark.filterwarnings("error")
def test_a_link_with_an_event_in_the_run_or_a_silent_source_does_not_warn():
    members = {
        "f": trains.Train("f", "input", [1.0, 9.9]),
        "quiet": trains.Train("quiet", "input"),
        "a": Two(),
    }
    chain = chains.Chain(members, [link("f", "a", 0.5), link("quiet", "a")])
    assert len(chain.run(10.0)["a"].events) == 1


@pytest.mark.repository("docs/")
def test_the_page_s_example_prints_what_the_page_shows(tmp_path, monkeypatch):
    test_trains.check_examples("A chain of cells", tmp_path, monkeypatch)


# The second review: one warning, through the route of the other warnings.


def stimulus_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = call()
    kept = [w for w in caught if w.category is msoaxon.StimulusWarning]
    return result, [str(w.message) for w in kept]


def late_chain(strength=120.0):
    fibres = {name: trains.Train(name, "input", [15.0, 40.0]) for name in "fgh"}
    links = [
        link(name, cell, 0.5, strength) for name in fibres for cell in "ab"
    ]
    return chains.Chain(fibres | {"a": Two(), "b": Two()}, links)


def test_links_that_give_no_input_warn_once_in_a_run():
    _, texts = stimulus_warnings(lambda: late_chain().run(10.0))
    assert len(texts) == 1  # six links give no input
    assert "at or after the end" in texts[0]
    assert "certain" not in texts[0]


def test_a_link_of_strength_zero_does_not_warn():
    _, texts = stimulus_warnings(lambda: late_chain(0.0).run(10.0))
    assert texts == []


def test_a_cell_that_fires_late_does_not_warn():
    # the spike of a cell is a result, not an input with a unit to mistake
    fibre = trains.Train("f", "input", [9.0])
    chain = chains.Chain(
        {"f": fibre, "a": Two(), "b": Two()},
        [link("f", "a", 0.1), link("a", "b", hypothesis=True)],
    )
    runs, texts = stimulus_warnings(lambda: chain.run(10.0))
    assert len(runs["a"].train.times_ms) == 1
    assert runs["b"].events == ()
    assert texts == []


def warned_in_a_row(cell):
    return len(late_chain().run(10.0))


def test_the_warning_reaches_the_caller_of_a_batch_with_a_pool():
    rows, texts = stimulus_warnings(
        lambda: msoaxon.batch(warned_in_a_row, [Two(), Two()], workers=2)
    )
    assert [row["error"] for row in rows] == [None, None]
    assert len(texts) >= 1
    assert "at or after the end" in texts[0]


class WithAxon(Multi):
    """A Multi whose morphology is an attribute of the class."""

    morph = multi.with_axon(ais_start=10.0)
    node = 4

    def __init__(self):
        """Sets nothing: every setting is the class's."""


def test_a_morphology_of_the_class_sets_the_sites():
    fibre = trains.Train("f", "input", [5.0])
    cell = WithAxon()
    assert "morph" not in vars(cell)
    chain = chains.Chain({"f": fibre, "s": cell}, [link("f", "s", site=46)])
    assert chain.run(10.0)["s"].events[0].node == 46
    with pytest.raises(ValueError, match="site"):
        chains.Chain({"f": fibre, "s": cell}, [link("f", "s", site=47)])
