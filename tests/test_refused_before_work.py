"""A keyword or a field that nothing takes is refused before any work.

Whatever the name is: a typing mistake, or a name of another version. A
scan, best_frequency, batch and batch_part check the keywords they were
given against what the function takes before a pool, a run or a file
is made. A class derived from SynParams cannot hold a frequency under a
name that no run reads.
"""

import dataclasses
import functools
from concurrent import futures

import pytest

import msoaxon
from msoaxon import (
    Multi,
    SynParams,
    Two,
    _dispatch,
    _parallel,
    coincidence,
    resonance,
    synaptic,
)

SCANS = [
    resonance.subthreshold_resonance_scan,
    resonance.spike_resonance_scan,
    resonance.epsg_resonance_scan,
]
ON_CELL = [
    resonance.soma_impedance,
    resonance.sine_threshold_current,
    resonance.epsg_train_threshold_conductance,
]
DRIVEN = {
    coincidence.bilateral_spike_probability: {"delays": [0.0]},
    coincidence.fibre_window: {"delays": [0.0]},
    coincidence.itd_tuning: {"itds": [0.0]},
}
# wrong for every function here: a slip, and names of other versions
WRONG = ["bogus", "mode", "f", "rate", "rates", "stop_on_spike"]


class Pool(futures.Executor):
    """A pool of one's own that must get no work."""

    def map(self, *args, **kw):
        raise AssertionError("the pool got work")

    def submit(self, *args, **kw):
        raise AssertionError("the pool got work")


@pytest.fixture
def no_work(monkeypatch):
    def refuse(*args, **kw):
        raise AssertionError("work was started")

    monkeypatch.setattr(_parallel, "process_pool", refuse)
    monkeypatch.setattr(_dispatch, "_run", refuse)


def unexpected(fn, name):
    return f"^{fn.__name__}\\(\\) got an unexpected keyword argument '{name}'"


@pytest.mark.parametrize("name", WRONG)
@pytest.mark.parametrize("scan", SCANS, ids=lambda f: f.__name__)
def test_a_scan_refuses_an_unknown_keyword_before_any_work(scan, name, no_work):
    with pytest.raises(TypeError, match=unexpected(scan, name)) as caught:
        scan(Two(), freqs=(280.0, 350.0), workers=2, **{name: 1.0})
    assert " The keywords are: " in str(caught.value)
    with pytest.raises(TypeError, match=unexpected(scan, name)):
        scan(Two(), executor=Pool(), **{name: 1.0})
    # before the frequencies are looked at
    with pytest.raises(TypeError, match=unexpected(scan, name)):
        scan(Two(), freqs=(3.0, 1.0), **{name: 1.0})


@pytest.mark.parametrize("name", WRONG)
@pytest.mark.parametrize("fn", ON_CELL, ids=lambda f: f.__name__)
def test_best_frequency_refuses_an_unknown_keyword_before_any_work(
    fn, name, no_work
):
    for pool in ({"workers": 2}, {"executor": Pool()}):
        with pytest.raises(TypeError, match=unexpected(fn, name)) as caught:
            resonance.best_frequency(
                fn,
                Two(),
                (280.0, 350.0),
                maximum=False,
                kw={name: 1.0},
                **pool,
            )
        assert " The keywords are: " in str(caught.value)


def test_a_function_of_the_callers_gets_its_kw_as_it_is():
    def mine(cell, freq, **kw):
        return freq * kw["bogus"]

    got = resonance.best_frequency(
        mine, Two(), (1.0, 2.0, 3.0), maximum=True, kw={"bogus": 2.0}, workers=1
    )
    assert got.value == 6.0


@pytest.mark.parametrize("name", ["bogus", "mode", "stop_on_spike"])
@pytest.mark.parametrize("fn", DRIVEN, ids=lambda f: f.__name__)
def test_a_function_of_fibres_refuses_an_unknown_keyword_before_any_work(
    fn, name, no_work
):
    with pytest.raises(TypeError, match=unexpected(fn, name)):
        fn(Two(), **DRIVEN[fn], executor=Pool(), **{name: 1.0})
    (grid,) = DRIVEN[fn]
    with pytest.raises(TypeError, match=unexpected(fn, name)):
        fn(Two(), **{grid: []}, **{name: 1.0})  # nothing to run


QUANTITIES = [*SCANS, *DRIVEN]


@pytest.mark.parametrize("name", ["bogus", "mode", "stop_on_spike"])
@pytest.mark.parametrize("quantity", QUANTITIES, ids=lambda f: f.__name__)
@pytest.mark.parametrize("cells", [[Two(), Two()], []], ids=["two", "none"])
def test_batch_refuses_an_unknown_keyword_of_a_quantity_with_stars(
    quantity, name, cells, no_work, tmp_path
):
    own = DRIVEN.get(quantity, {})
    with pytest.raises(TypeError) as direct:
        quantity(Two(), **own, **{name: 1.0})
    for given in (
        (quantity, {**own, name: 1.0}),
        (functools.partial(quantity, **{name: 1.0}), own),
        (
            functools.partial(
                functools.partial(quantity, **own), **{name: 1.0}
            ),
            {},
        ),
    ):
        with pytest.raises(TypeError) as caught:
            msoaxon.batch(given[0], cells, workers=2, **given[1])
        assert str(caught.value) == str(direct.value)
    with pytest.raises(TypeError) as caught:
        msoaxon.batch_part(
            quantity, cells, tmp_path, 0, 1, workers=1, **own, **{name: 1.0}
        )
    assert str(caught.value) == str(direct.value)
    assert not list(tmp_path.iterdir())


STEP = {"stim": "step", "start": 1.0, "stop": 2.0, "amp": 100.0, "t_end": 3.0}


def test_batch_gives_the_row_the_error_where_the_cell_decides():
    # r1 is the two-compartment model's: only the cell says who takes it
    rows = msoaxon.batch(
        msoaxon.run, [Two(), Multi()], workers=1, **STEP, r1=8.5
    )
    assert rows[0]["error"] is None
    assert rows[1]["error"].startswith(
        "TypeError: msoaxon.run() got an unexpected keyword argument 'r1'"
    )


@pytest.fixture
def no_run(monkeypatch):
    def refuse(*args, **kw):
        raise AssertionError("a run started")

    monkeypatch.setattr(_dispatch, "_run", refuse)


@pytest.mark.parametrize("name", ["bogus", "mode", "model_kw", "model"])
@pytest.mark.parametrize("cells", [[Two(), Multi()], []], ids=["cells", "none"])
def test_batch_refuses_what_no_run_takes_before_any_row(
    name, cells, no_run, no_work, tmp_path
):
    text = f"msoaxon.run() got an unexpected keyword argument {name!r}. "
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(msoaxon.run, cells, workers=2, **STEP, **{name: 1.0})
    assert str(caught.value).startswith(text + "The keywords are: ")
    with pytest.raises(TypeError) as caught:
        msoaxon.batch_part(
            msoaxon.run, cells, tmp_path, 0, 1, **STEP, **{name: 1.0}
        )
    assert str(caught.value).startswith(text)
    assert not list(tmp_path.iterdir())


# --- msoaxon.run names itself, also for a cell of a derived class ----------


class MyTwo(Two):
    pass


class MyMulti(Multi):
    pass


RUN = ("step", 1.0, 2.0, 100.0, 3.0)


@pytest.mark.parametrize("cell", [Two(), Multi(), MyTwo(), MyMulti()])
@pytest.mark.parametrize("kw", [{"v0": -60.0}, {"node": 5}, {"model": "two"}])
def test_run_names_itself_for_what_the_cell_sets(cell, kw):
    (name,) = kw
    with pytest.raises(TypeError) as caught:
        msoaxon.run(cell, *RUN, **kw)
    text = str(caught.value)
    assert text.startswith("msoaxon.run() got ")
    assert repr(name) in text and "_simulate" not in text
    if name == "model":
        assert "unexpected keyword argument 'model'. The keywords are: " in text


@pytest.mark.parametrize("cell", [Two(), Multi(), MyTwo(), MyMulti()])
@pytest.mark.parametrize("name", ["bogus", "mode", "model_kw", "model"])
def test_run_refuses_what_no_model_takes_before_the_run(cell, name, no_run):
    with pytest.raises(TypeError) as caught:
        msoaxon.run(cell, *RUN, **{name: 1.0})
    assert str(caught.value).startswith(
        f"msoaxon.run() got an unexpected keyword argument {name!r}. "
        "The keywords are: "
    )


def test_run_names_the_wrong_cell_before_a_wrong_keyword():
    with pytest.raises(
        TypeError, match="^cell must be a Multi, a Two or a Cell"
    ):
        msoaxon.run("two", *RUN, mode="exact")


def test_run_names_itself_for_a_private_keyword(no_run):
    with pytest.raises(TypeError, match=r"^msoaxon\.run\(\) got .*'_bogus'$"):
        msoaxon.run(Two(), *RUN, _bogus=1)


# --- a derived SynParams cannot hold a frequency that nothing reads ---------


class PlainSub(SynParams):
    pass


@dataclasses.dataclass
class MoreSub(SynParams):
    gain: float = 2.0


class InitSub(SynParams):
    def __init__(self, name, value):
        super().__init__()
        setattr(self, name, value)


@pytest.mark.parametrize("old", ["freq", "f"])
@pytest.mark.parametrize("cls", [PlainSub, MoreSub])
def test_a_derived_synapse_cannot_be_given_a_name_nothing_reads(cls, old):
    syn = cls()
    with pytest.raises(AttributeError, match=f"no attribute '{old}'"):
        setattr(syn, old, 500.0)
    with pytest.raises(AttributeError, match=f"no attribute '{old}'"):
        getattr(syn, old)
    assert old not in vars(syn)


@pytest.mark.parametrize("old", ["freq", "f"])
def test_a_derived_synapse_cannot_set_it_in_its_init(old):
    with pytest.raises(AttributeError, match=f"no attribute '{old}'"):
        InitSub(old, 500.0)


@pytest.mark.parametrize("old", ["freq", "f"])
@pytest.mark.parametrize(
    "spec",
    [
        {"kw_only": True},
        {"default_factory": lambda: 250.0},
        {"default": 250.0},
    ],
    ids=["kw_only", "factory", "default"],
)
def test_a_derived_dataclass_cannot_hold_it_as_a_field(old, spec):
    def make():
        sub = dataclasses.make_dataclass(
            "Sub", [(old, float, dataclasses.field(**spec))], bases=(SynParams,)
        )
        syn = sub(**{old: 500.0})
        synaptic.synaptic(syn)
        msoaxon.run(Two(), "sine", 1.0, 2.0, 100.0, 3.0, syn=syn)

    with pytest.raises((AttributeError, TypeError), match=repr(old)):
        make()


def test_a_derived_synapse_with_fields_of_its_own_still_runs():
    syn = MoreSub(syn_freq=500.0, gain=3.0)
    syn.note = "mine"
    assert syn.gain == 3.0 and syn.note == "mine"
    same = synaptic.synaptic(SynParams(syn_freq=500.0))
    got = synaptic.synaptic(syn)
    assert all((a == b).all() for a, b in zip(got, same, strict=True))
    assert SynParams.of(syn).syn_freq == 500.0


def test_a_synapse_itself_takes_another_attribute_as_before():
    syn = SynParams()
    syn.note = "mine"
    assert syn.note == "mine"
