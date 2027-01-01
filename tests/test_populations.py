"""A population of cells with shared input fibres (#633)."""

import pytest
import test_trains

import msoaxon
from msoaxon import Event, Multi, Two, chains, populations, trains

T_END = 30.0
# Test inputs, not measured values. Two fibres of 60 nS that fire together
# give 120 nS, far above the cells' thresholds of about 48 nS; one alone at
# 30 nS is far below.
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
    assert result.summed == {"left": 2 / 0.030}


def test_one_and_eight_workers_give_the_same_bits():
    population = eight_cells()
    one = population.run(T_END, workers=1)
    eight = population.run(T_END, workers=8)
    assert one == eight  # floats: equal is the same bits here, none is nan
    assert [train.source for train in one.spikes] == list("abcdefgh")
    counts = [len(train.times_ms) for train in one.spikes]
    assert sum(counts) > 8  # the cells fire, so the times are compared
    assert one.summed == {
        "left": sum(counts[:4]) / 0.030,
        "right": sum(counts[4:]) / 0.030,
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


def test_the_row_seeds_are_batch_s_own_and_differ():
    base, seeds = populations._row_seeds(8)
    rows = msoaxon.batch(seed_of, [Two()] * 8, seed=base, workers=1)
    assert [row["value"] for row in rows] == seeds
    assert len(set(seeds)) == 8


def seed_of(cell, seed):
    return seed


@pytest.mark.repository("docs/")
def test_the_page_s_example_prints_what_the_page_shows(tmp_path, monkeypatch):
    test_trains.check_examples("A population of cells", tmp_path, monkeypatch)
