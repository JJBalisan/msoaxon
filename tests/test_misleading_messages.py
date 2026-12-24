"""Messages that misled, and settings taken in silence (#446).

The error of a cell that fires alone can be caught by its public name; a
Multi whose node is the soma has no spike test, and the searches say so; a
flag of a membrane that is not True or False is refused; NotAtRestWarning
names no voltage that a klt_to_leak membrane does not go to; the error for
constants.SA agrees with the migration guide; msoaxon.run names what
replaces a 1.x keyword.
"""

import importlib.util
import pathlib
import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import (
    Multi,
    Two,
    _bisect,
    coincidence,
    constants,
    measure,
    multi,
    resonance,
    somatic,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]

# --- FiresWithoutInputError is public ----------------------------------------


def test_the_error_of_a_cell_that_fires_alone_is_exported():
    assert msoaxon.FiresWithoutInputError is _bisect.FiresWithoutInputError
    assert "FiresWithoutInputError" in msoaxon.__all__
    assert issubclass(msoaxon.FiresWithoutInputError, ValueError)


def test_a_scan_can_catch_exactly_that_error():
    cell = Multi(v0=-55.0)  # 6.5 mV of axon - soma before the input
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", msoaxon.NotAtRestWarning)
        with pytest.raises(msoaxon.FiresWithoutInputError, match="reached 6.5"):
            coincidence.coincident_threshold(cell, criterion=6.0)


@pytest.mark.repository("docs/")
def test_the_reference_lists_it():
    spec = importlib.util.spec_from_file_location(
        "public_api", ROOT / "docs" / "_ext" / "public_api.py"
    )
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    assert "FiresWithoutInputError" in api.names("msoaxon")
    assert api.kind("msoaxon", "FiresWithoutInputError") == "autoclass"


# --- Multi(node=1): the spike test would compare the soma with itself --------

SOMA = Multi(node=1)
NEED_A_SPIKE_TEST = {
    "step_fires": lambda c: somatic.step_fires(c, 3000.0),
    "step_response": lambda c: somatic.step_response(c, 3000.0),
    "rheobase": somatic.rheobase_current,
    "ap_amplitude": lambda c: somatic.ap_amplitude(c, 3000.0),
    "threshold": lambda c: coincidence.coincident_threshold(c, 0.0),
    "curve": lambda c: coincidence.coincident_threshold_curve(
        c, [0.0, 0.1], workers=1
    ),
    "window": lambda c: coincidence.coincidence_window(c, 40.0),
    "spike height": coincidence.axon_spike_height,
    "trials": lambda c: coincidence.spiking_trials(
        c, [[msoaxon.Event(5.0, 1, 40.0)]], workers=1
    ),
    "sine": lambda c: resonance.sine_threshold_current(c, 300.0),
    "EPSG train": lambda c: resonance.epsg_train_threshold_conductance(
        c, 300.0
    ),
}


@pytest.mark.parametrize("name", NEED_A_SPIKE_TEST)
def test_a_search_on_a_multi_with_node_1_says_why_it_cannot(name):
    with pytest.raises(ValueError, match=r"Multi\(node=1\) has no spike test"):
        NEED_A_SPIKE_TEST[name](SOMA)


def test_the_error_names_a_node_that_works():
    with pytest.raises(ValueError, match="node 1 is the soma") as e:
        somatic.rheobase_current(SOMA)
    assert "Give the cell a node from 2 up" in str(e.value)
    # another morphology has its distal AIS elsewhere (review of #452)
    assert "is the distal AIS of the default morphology" in str(e.value)
    assert np.isfinite(somatic.rheobase_current(Multi(node=2), rel_tol=0.05))


def test_a_plain_run_and_a_measure_take_node_1():
    """They test no spike, so the node changes nothing."""
    t1, x1 = msoaxon.run(SOMA, "step", 1.0, 3.0, 500.0, 5.0)
    t3, x3 = msoaxon.run(Multi(), "step", 1.0, 3.0, 500.0, 5.0)
    assert np.array_equal(t1, t3)
    assert np.array_equal(x1, x3)
    assert measure.passive_response(SOMA) == measure.passive_response(Multi())


def test_a_two_with_node_1_is_refused_as_before():
    with pytest.raises(ValueError, match="node"):
        msoaxon.run(Two(node=1), "step", 1.0, 3.0, 500.0, 5.0)


# --- a flag of a membrane is True or False -----------------------------------


@pytest.mark.parametrize("flag", ["False", "True", 0, 1, None, float("nan")])
def test_a_membrane_flag_that_is_no_bool_is_refused(flag):
    says = "rebalance_rest must be True or False"
    with pytest.raises(ValueError, match=says):
        multi.membrane(-60.0, rebalance_rest=flag)
    cell = Multi(v0=-60.0, membrane={"rebalance_rest": flag})
    with pytest.raises(ValueError, match=says):
        msoaxon.run(cell, "step", 1.0, 2.0, 0.0, 3.0)


def test_the_text_false_no_longer_rebalances():
    """Before, "False" was true to Python: the cell came out rebalanced."""
    with pytest.raises(ValueError, match="got 'False'"):
        multi.membrane(-60.0, rebalance_rest="False")
    assert multi.membrane(-60.0, rebalance_rest=False).y0_gates is None


@pytest.mark.parametrize("flag", [np.True_, np.array(True)])
def test_numpys_bools_are_flags(flag):
    built = multi.membrane(-60.0, rebalance_rest=flag)
    assert np.array_equal(
        built.vlk, multi.membrane(-60.0, rebalance_rest=True).vlk
    )


# --- NotAtRestWarning names no voltage a klt_to_leak cell does not go to -----


def not_at_rest(fn):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("ignore")
        warnings.simplefilter("always", msoaxon.NotAtRestWarning)
        out = fn()
    (w,) = record
    return str(w.message), out


@pytest.mark.parametrize("how", ["chord", "slope"])
def test_a_klt_to_leak_cell_is_not_told_it_goes_to_minus_68(how):
    cell = Multi(v0=-60.0, membrane={"klt_to_leak": how})
    text, _ = not_at_rest(lambda: msoaxon.run(cell, "step", 1, 2, 0.0, 3.0))
    assert "starts at -60 mV" in text
    assert "-68 mV, where" not in text
    assert "goes back toward" not in text
    assert "only its leak reversal is v0" not in text  # it is not v0 either
    assert "klt_to_leak has put the leak reversal" in text
    assert f"{{'klt_to_leak': '{how}', 'rebalance_rest': True}}" in text


def test_the_chord_cell_goes_far_below_minus_68():
    """Why the old text was wrong: about -81.7 mV at 5 ms, and not at rest."""
    cell = Multi(v0=-60.0, membrane={"klt_to_leak": "chord"})
    _, (t, x) = not_at_rest(lambda: msoaxon.run(cell, "step", 1, 2, 0.0, 5.0))
    assert x[-1, 0] == pytest.approx(-81.7, abs=0.1)
    assert not np.allclose(multi.membrane(-60.0, klt_to_leak="chord").vlk, -60)


def test_mso_axon_called_directly_says_the_same():
    mem = multi.membrane(-60.0, klt_to_leak="chord")
    text, _ = not_at_rest(
        lambda: multi.mso_axon(
            "step", 1.0, 2.0, 0.0, 3, "active-full", 3.0, -60.0, 1, mem=mem
        )
    )
    assert "goes back toward" not in text
    assert "klt_to_leak='chord', rebalance_rest=True" in text


def test_a_cell_without_klt_to_leak_keeps_its_text():
    text, _ = not_at_rest(
        lambda: msoaxon.run(Multi(v0=-60.0), "step", 1, 2, 0.0, 3.0)
    )
    assert "it goes back toward about -68 mV, where its gates start" in text
    assert "fires a spike in the far axon" in text


# --- constants.SA: the error and the migration guide agree -------------------


@pytest.mark.parametrize("name", ["SA", "SA_CM"])
def test_the_soma_area_has_no_replacement(name):
    with pytest.raises(AttributeError, match="cannot be rebound") as e:
        setattr(constants, name, getattr(constants, name) * 1.2)
    text = str(e.value)
    assert "No argument replaces it" in text
    assert "Instead: " not in text
    assert "changes the membrane area only" in text
    assert (
        "not the same model (docs/migration-2.0.md, online at "
        "https://github.com/JJBalisan/msoaxon/blob/"
        f"v{msoaxon.__version__}/docs/migration-2.0.md)"
    ) in text


@pytest.mark.repository("docs/")
def test_the_guide_says_so_too():
    guide = (ROOT / "docs" / "migration-2.0.md").read_text(encoding="utf-8")
    guide = " ".join(guide.split())
    assert "the soma's area, length and cross-section (`constants.SA`" in guide
    assert (
        "`dataclasses.replace(m, sa=...)` changes the membrane area only"
        in (guide)
    )
    assert "so it is not the same model" in guide


# --- msoaxon.run names what replaces a 1.x keyword ---------------------------

RUN = ("step", 1.0, 2.0, 100.0, 3.0)


@pytest.mark.parametrize("cell", [Multi(), Two()], ids=["multi", "two"])
@pytest.mark.parametrize(
    ("kw", "says"),
    [
        ({"model_kw": {"max_step": 0.1}}, "give its settings to the cell"),
        ({"v0": -60.0}, "set it on the cell you pass"),
        ({"node": 5}, "set it on the cell you pass"),
        ({"model": "two"}, "the cell you pass says which model"),
    ],
)
def test_run_says_what_replaces_a_1x_keyword(cell, kw, says):
    (name,) = kw
    with pytest.raises(TypeError) as e:
        msoaxon.run(cell, *RUN, **kw)
    text = str(e.value)
    assert text.startswith(
        f"msoaxon.run() got an unexpected keyword argument {name!r}. "
        f"{name}= was removed in msoaxon 2.0; "
    )
    assert says in text
    assert "docs/migration-2.0.md" in text
    assert " The keywords are: " in text
    assert "max_step" in text.split(" The keywords are: ")[1]


def test_run_still_takes_mem_for_a_multi():
    mem = multi.membrane(-68.0, soma_klt_scale=0.5)
    t, x = msoaxon.run(Multi(), *RUN, mem=mem)
    tc, xc = msoaxon.run(Multi(membrane={"soma_klt_scale": 0.5}), *RUN)
    assert np.array_equal(t, tc)
    assert np.array_equal(x, xc)


def test_an_unknown_keyword_of_run_keeps_its_text():
    with pytest.raises(TypeError) as e:
        msoaxon.run(Multi(), *RUN, bogus=1)
    assert str(e.value) == (
        "msoaxon.run() got an unexpected keyword argument 'bogus'. The "
        "keywords are: input_node, syn, max_step, stop_on_spike, input_node2, "
        "stop_when_settled."
    )


# --- found in review of #452 --------------------------------------------------


@pytest.mark.parametrize(
    ("first", "then"), [(True, 1), (False, 0), (True, 1.0)]
)
def test_a_flag_is_checked_before_the_membrane_cache(first, then):
    """1 == True, so the cache gave the membrane built for True."""
    step = "step", 1, 2, 0.0, 3.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        msoaxon.run(Multi(membrane={"rebalance_rest": first}), *step)
        with pytest.raises(ValueError, match="rebalance_rest must be True"):
            msoaxon.run(Multi(membrane={"rebalance_rest": then}), *step)


def test_run_with_mem_warns_for_that_membrane():
    mem = multi.membrane(-60.0, klt_to_leak="chord")
    text, _ = not_at_rest(
        lambda: msoaxon.run(Multi(v0=-60.0), "step", 1, 2, 0.0, 5.0, mem=mem)
    )
    assert "goes back toward" not in text
    assert "klt_to_leak='chord', rebalance_rest=True" in text


def test_run_with_a_rebalanced_mem_does_not_warn():
    mem = multi.membrane(-60.0, klt_to_leak="chord", rebalance_rest=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error", msoaxon.NotAtRestWarning)
        _, x = msoaxon.run(Multi(v0=-60.0), "step", 1, 2, 0.0, 5.0, mem=mem)
    assert x[-1, 0] == pytest.approx(-60.0, abs=0.05)
