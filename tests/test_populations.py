"""A population of cells with shared input fibres (#633)."""

import pickle
import warnings

import pytest
import test_trains

import msoaxon
from msoaxon import (
    Event,
    Multi,
    Two,
    _parallel,
    chains,
    populations,
    synaptic,
    trains,
)

T_END = 30.0
# Test inputs, not measured values. One input of about 96 nS fires these
# cells. Two fibres of 60 nS that fire together give 120 nS, above that;
# one alone at 30 nS is far below.
LEFT = trains.Train("left 1", "fibres", [5.0, 13.0, 21.0])
LEFT_2 = trains.Train("left 2", "fibres", [5.0, 13.0])
RIGHT = trains.Train("right 1", "fibres", [9.0, 21.0])


def link(source, target, strength=60.0, delay=0.5, **more):
    return chains.Link(source, target, delay, strength, **more)


def eight_cells():
    """Eight cells with settings of their own, four on each side."""
    cells = {
        "a": Two(),
        "b": Two(v0=-66.0),
        "c": Multi(),
        "d": Two(tol=1e-9),
        "e": Two(),
        "f": Multi(node=5),
        "g": Two(model_type="passive"),
        "h": Two(),
    }
    sides = {name: "left" if name < "e" else "right" for name in cells}
    links = []
    for name in cells:
        near, far = (LEFT, RIGHT) if name < "e" else (RIGHT, LEFT)
        links += [link(near.source, name), link(far.source, name, delay=0.7)]
        links += [link("left 2", name, site=2)] * (name in "ae")
    return populations.Population(cells, sides, [LEFT, LEFT_2, RIGHT], links)


def test_one_cell_equals_a_single_run():
    population = populations.Population(
        {"a": Multi()},
        {"a": "left"},
        [LEFT, LEFT_2],
        [link("left 1", "a"), link("left 2", "a", delay=0.75, site=2)],
    )
    events = (
        *(Event(t=s + 0.5, node=1, g=60.0) for s in (5.0, 13.0, 21.0)),
        *(Event(t=s + 0.75, node=2, g=60.0) for s in (5.0, 13.0)),
    )
    assert population.inputs(T_END) == {"a": events}
    syn = msoaxon.SynParams(t_end=T_END, events=events)
    t, x = msoaxon.run(Multi(), "Events", 0.0, 0.0, 1.0, T_END, syn=syn)
    single = trains.crossing_times(t, x, 3)
    assert len(single) == 2  # the two volleys of both fibres
    result = population.run(T_END, workers=1)
    assert result.spikes == (trains.Train("a", "left", single),)
    assert result.summed == {"left": 1000.0 * 2 / T_END}


@pytest.mark.parametrize("workers", [1, 2])
def test_an_inhibitory_link_holds_its_cell(workers):
    """Two fibres fire a cell; an IPSG 0.5 ms before them holds it."""
    early = trains.Train("early", "fibres", [4.5])
    fibres = [trains.Train(n, "fibres", [5.0]) for n in ("one", "two")]
    ipsp = {"tau": synaptic.IPSG_TAU, "e_rev": synaptic.IPSG_E_REV}
    links = [link(n, cell, 52.0) for cell in "ab" for n in ("one", "two")]
    population = populations.Population(
        {"a": Two(), "b": Two()},
        {"a": "left", "b": "left"},
        [early, *fibres],
        [*links, link("early", "b", 40.0, **ipsp)],
    )
    assert population.inputs(T_END)["b"][-1] == synaptic.ipsg(5.0, g=40.0)
    fired, held = population.run(T_END, workers=workers).spikes
    assert (len(fired.times_ms), len(held.times_ms)) == (1, 0)


def test_one_and_eight_workers_give_the_same_bits():
    population = eight_cells()
    one = population.run(T_END, workers=1)
    eight = population.run(T_END, workers=8)
    assert one == eight  # floats: equal is the same bits here, none is nan
    assert [train.source for train in one.spikes] == list("abcdefgh")
    counts = [len(train.times_ms) for train in one.spikes]
    assert sum(counts) > 8  # the cells fire, so the times are compared
    assert one.summed == {
        "left": 1000.0 * sum(counts[:4]) / T_END,
        "right": 1000.0 * sum(counts[4:]) / T_END,
    }
    with msoaxon.process_pool(2) as pool:
        assert population.run(T_END, executor=pool) == one


def test_shared_fibres_give_identical_input():
    population = eight_cells()
    inputs = population.inputs(T_END)
    assert inputs["b"] == inputs["c"] == inputs["d"]  # the same links
    assert inputs["f"] == inputs["g"] == inputs["h"]
    assert inputs["a"][: len(inputs["b"])] == inputs["b"]
    assert len(inputs["a"]) == len(inputs["b"]) + 2  # and "left 2"
    result = population.run(T_END, workers=1)
    spikes = {train.source: train.times_ms for train in result.spikes}
    assert spikes["e"] != spikes["a"]
    assert spikes["h"] != spikes["e"]  # "e" has one fibre more
    # equal cells with equal input fire at the same times, to the bit
    two = populations.Population(
        {"x": Two(), "y": Two()},
        {"x": "left", "y": "right"},
        [LEFT, LEFT_2],
        [link(f, c) for c in "xy" for f in ("left 1", "left 2")],
    )
    x, y = two.run(T_END, workers=1).spikes
    assert x.times_ms == y.times_ms
    assert len(x.times_ms) == 2
    assert (x.population, y.population) == ("left", "right")


def test_a_silent_side_has_a_rate_of_zero():
    population = populations.Population(
        {"a": Two(), "b": Two()},
        {"a": "left", "b": "right"},
        [LEFT],
        [link("left 1", "a", strength=30.0)],
    )
    result = population.run(10.0, workers=1)
    assert result.summed == {"left": 0.0, "right": 0.0}
    assert result.spikes[1] == trains.Train("b", "right")


def test_a_run_that_fails_names_its_cell(monkeypatch):
    population = populations.Population(
        {"a": Two(), "b": Multi()},
        {"a": "left", "b": "left"},
        [LEFT],
        [link("left 1", "a"), link("left 1", "b")],
    )
    drive = chains._drive

    def fails_for_a_multi(cell, *more):
        if isinstance(cell, Multi):
            raise ValueError("no run")
        return drive(cell, *more)

    monkeypatch.setattr(chains, "_drive", fails_for_a_multi)
    with pytest.raises(RuntimeError, match="cell 'b' failed: ValueError"):
        population.run(T_END, workers=1)


@pytest.mark.parametrize(
    ("cells", "sides", "fibres", "links", "error", "why"),
    [
        ({"a": Two()}, {}, [], [], ValueError, "side"),
        ({"a": Two()}, {"a": "left", "b": "left"}, [], [], ValueError, "side"),
        ({"a": Two()}, {"a": 1}, [], [], TypeError, "a side"),
        ({"a": 3}, {"a": "left"}, [], [], TypeError, "Multi"),
        ({"a": Two()}, {"a": "left"}, [("f", "x", ())], [], TypeError, "Train"),
        (
            {"a": Two()},
            {"a": "left"},
            [LEFT, LEFT],
            [],
            ValueError,
            "more than",
        ),
        (
            {"left 1": Two()},
            {"left 1": "left"},
            [LEFT],
            [],
            ValueError,
            "more than",
        ),
        (
            {"a": Two(), "b": Two()},
            {"a": "left", "b": "left"},
            [LEFT],
            [link("a", "b", hypothesis=True)],
            ValueError,
            "do not act on each other",
        ),
        (
            {"a": Two()},
            {"a": "left"},
            [LEFT],
            [link("left 1", "b")],
            ValueError,
            "no member",
        ),
        (
            {"a": Two()},
            {"a": "left"},
            [LEFT],
            [("left 1", "a")],
            TypeError,
            "Link",
        ),
    ],
)
def test_a_population_checks_its_members(
    cells, sides, fibres, links, error, why
):
    with pytest.raises(error, match=why):
        populations.Population(cells, sides, fibres, links)


@pytest.mark.parametrize("t_end", [0.0, -1.0, float("inf")])
def test_a_run_needs_a_length(t_end):
    population = populations.Population({"a": Two()}, {"a": "left"}, [], [])
    with pytest.raises(ValueError, match="t_end"):
        population.run(t_end, workers=1)


@pytest.mark.repository("docs/")
def test_the_page_s_example_prints_what_the_page_shows(tmp_path, monkeypatch):
    test_trains.check_examples("A population of cells", tmp_path, monkeypatch)


# The findings of the review of #633.


def test_a_train_among_the_cells_is_refused_at_once():
    with pytest.raises(TypeError, match="Multi, Two or Cell"):
        populations.Population(
            {"a": Two(), "x": trains.Train("x", "y", [1.0])},
            {"a": "left", "x": "left"},
            [],
            [],
        )


def given(cell, value=None):
    return value


def test_rates_are_saved_in_a_batch_part(tmp_path):
    rates = populations.Population(
        {"a": Two()}, {"a": "left"}, [LEFT], [link("left 1", "a", 120.0)]
    ).run(10.0, workers=1)
    assert rates.summed == {"left": 100.0}
    msoaxon.batch_part(given, [Two()], tmp_path, 0, 1, workers=1, value=rates)
    (row,) = msoaxon.join_batch(tmp_path)
    assert type(row["value"]) is populations.Rates
    assert row["value"] == rates


def sent(population, monkeypatch, t_end=T_END):
    """The tasks that a run of the population sends to its workers."""
    seen = []

    def keep(fn, tasks, workers=None, executor=None):
        seen.extend(tasks)
        return [fn(task) for task in seen]

    monkeypatch.setattr(_parallel, "map_tasks", keep)
    return population.run(t_end), seen


def test_a_task_carries_the_events_of_its_own_cell_only(monkeypatch):
    population = eight_cells()
    before = population.run(T_END, workers=1)
    result, tasks = sent(population, monkeypatch)
    assert result == before
    own = population.inputs(T_END)
    assert len(tasks) == 8
    for (name, events), task in zip(own.items(), tasks, strict=True):
        assert task[1] is population.cells[name]
        held = [
            v
            for v in task[3].values()
            if isinstance(v, tuple | list | dict) and len(v)
        ]
        assert held == [events]


def test_what_is_sent_grows_with_the_cells_and_not_with_their_square(
    monkeypatch,
):
    def size(n):
        cells = {f"c{i}": Two(model_type="passive") for i in range(n)}
        fibres = [trains.Train(f"f{i}", "in", [1.0, 2.0]) for i in range(n)]
        links = [link(f"f{i}", f"c{i}", 1.0) for i in range(n)]
        population = populations.Population(
            cells, dict.fromkeys(cells, "left"), fibres, links
        )
        return sum(
            len(pickle.dumps(t)) for t in sent(population, monkeypatch)[1]
        )

    small, large = size(4), size(40)
    assert large < 12 * small  # ten times the cells; their square is 100


def test_a_very_short_run_has_a_rate_and_no_error():
    population = populations.Population({"a": Two()}, {"a": "left"}, [], [])
    assert population.run(1e-322, workers=1).summed == {"left": 0.0}


def test_a_link_from_an_unknown_source_is_not_called_a_link_between_cells():
    with pytest.raises(ValueError, match="'left 9'") as caught:
        populations.Population(
            {"a": Two()}, {"a": "left"}, [LEFT], [link("left 9", "a")]
        )
    assert "act on each other" not in str(caught.value)
    assert "no fibre" in str(caught.value)


def test_a_site_that_a_cell_does_not_have_is_refused_at_once():
    silent = trains.Train("s", "fibres")
    with pytest.raises(ValueError, match="site"):
        populations.Population(
            {"a": Two()}, {"a": "left"}, [silent], [link("s", "a", site=46)]
        )


def test_the_criterion_of_a_run_is_the_one_given():
    population = populations.Population(
        {"a": Multi()}, {"a": "left"}, [LEFT], [link("left 1", "a", 120.0)]
    )
    events = population.inputs(T_END)["a"]
    syn = msoaxon.SynParams(t_end=T_END, events=events)
    t, x = msoaxon.run(Multi(), "Events", 0.0, 0.0, 1.0, T_END, syn=syn)
    usual = trains.crossing_times(t, x, 3)
    high = trains.crossing_times(t, x, 3, criterion=25.0)
    assert len(usual) == 3
    assert high != usual  # the crossings of 25 mV come later, or not at all
    result = population.run(T_END, criterion=25.0, workers=1)
    assert result.spikes == (trains.Train("a", "left", high),)
    assert population.run(T_END, workers=1).spikes[0].times_ms == usual


def test_fibres_that_all_fire_after_the_run_warn():
    late = trains.Train("late", "fibres", [5000.0])  # 5 ms, given in µs
    population = populations.Population(
        {"a": Two()}, {"a": "left"}, [late], [link("late", "a")]
    )
    with pytest.warns(msoaxon.StimulusWarning, match="after the end"):
        result = population.run(10.0, workers=1)
    assert result.summed == {"left": 0.0}


# The second review.


def late_population():
    late = [trains.Train(f"late {i}", "fibres", [50.0]) for i in range(3)]
    links = [link(fibre.source, name) for fibre in late for name in "ab"]
    cells = {"a": Two(), "b": Two()}
    return populations.Population(
        cells, dict.fromkeys(cells, "left"), late, links
    )


def stimulus_warnings(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = call()
        except ValueError as error:
            result = error
    kept = [w for w in caught if w.category is msoaxon.StimulusWarning]
    return result, [str(w.message) for w in kept]


def test_late_fibres_warn_once_in_a_run():
    population = late_population()
    result, texts = stimulus_warnings(lambda: population.run(10.0, workers=1))
    assert result.summed == {"left": 0.0}
    assert len(texts) == 1
    assert "at or after the end" in texts[0]
    events, texts = stimulus_warnings(lambda: population.inputs(10.0))
    assert events == {"a": (), "b": ()}
    assert len(texts) == 1


@pytest.mark.parametrize("t_end", [0.0, -5.0, float("nan")])
def test_inputs_need_a_length(t_end):
    error, texts = stimulus_warnings(lambda: late_population().inputs(t_end))
    assert isinstance(error, ValueError)
    assert "t_end" in str(error)
    assert texts == []


@pytest.mark.parametrize("workers", [0, -1, 1.5])
def test_a_run_checks_its_workers_before_it_warns(workers):
    error, texts = stimulus_warnings(
        lambda: late_population().run(10.0, workers=workers)
    )
    assert isinstance(error, ValueError)
    assert "workers" in str(error)
    assert texts == []


def test_a_run_checks_the_mode_before_it_warns(monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    error, texts = stimulus_warnings(
        lambda: late_population().run(10.0, workers=1)
    )
    assert isinstance(error, ValueError)
    assert "MSOAXON_MODE" in str(error)
    assert texts == []
