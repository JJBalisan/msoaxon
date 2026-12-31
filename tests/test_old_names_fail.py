"""A name or keyword that msoaxon does not have fails as Python's own does.

msoaxon 2.1.0 took out the hints for the names of version 1.x. A sample of
those names: each one still raises, with the plain error of any unknown name
and no word about a rename, and is never accepted silently. A mistyped
keyword of today still gets its guess among the current ones.
"""

import pytest

import msoaxon
from msoaxon import (
    Multi,
    SynParams,
    Two,
    coincidence,
    multi,
    resonance,
    somatic,
    spiking,
    synaptic,
    threshold,
)

HISTORY = ("msoaxon 2.0", "1.x", "renamed", "removed", "migration")
RUN = ("step", 1.0, 2.0, 100.0, 3.0)
SWEEP = ("step", 1, 3, 10.0, 5000.0)
WINDOW = coincidence.Window(0.2, 48.0)


def plain(caught):
    text = str(caught.value)
    assert not any(word in text for word in HISTORY), text
    return text


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (msoaxon, "run_model"),
        (msoaxon, "find_spikes"),
        (resonance, "scan"),
        (somatic, "fires"),
        (threshold, "binary_search"),
        (multi, "axial_current"),
        (synaptic, "event_currents"),
    ],
)
def test_an_old_name_is_no_attribute_and_no_import(module, name):
    with pytest.raises(AttributeError) as caught:
        getattr(module, name)
    assert plain(caught) == (
        f"module {module.__name__!r} has no attribute {name!r}"
    )
    with pytest.raises(ImportError) as caught:
        exec(f"from {module.__name__} import {name}", {})  # noqa: S102
    assert f"cannot import name {name!r}" in plain(caught)


@pytest.mark.parametrize(
    ("call", "keyword"),
    [
        (lambda: msoaxon.run(Two(), *RUN, mode="native"), "mode"),
        (lambda: msoaxon.run(Two(), *RUN, model_kw={}), "model_kw"),
        (lambda: msoaxon.run(Multi(), *RUN, model="multi"), "model"),
        (lambda: msoaxon.run(Two(), *RUN, v0=-60.0), "v0"),
        (lambda: msoaxon.run(Multi(), *RUN, node=5), "node"),
        (lambda: somatic.step_fires(Two(), 100.0, model="two"), "model"),
        (lambda: threshold.halving_threshold(*SWEEP, mode="exact"), "mode"),
        (
            lambda: threshold.halving_threshold(
                *SWEEP, model_kw={"stim_type": "step"}
            ),
            "stim_type",
        ),
        (
            lambda: coincidence.coincident_threshold(Two(), 0.0, stim="EPSG"),
            "stim",
        ),
        (
            lambda: coincidence.coincidence_window(Two(), threshold0=48.0),
            "threshold0",
        ),
        (lambda: resonance.impedance_times(100.0, f=200.0), "f"),
        (lambda: synaptic.epsc_train(rate=200.0), "rate"),
        (lambda: spiking.count_spikes([0.0], [0.0], factor=1.5), "factor"),
        (lambda: SynParams(freq=200.0), "freq"),
        (lambda: WINDOW._replace(th0=1.0), "th0"),
    ],
)
def test_an_old_keyword_is_a_plain_type_error(call, keyword):
    with pytest.raises((TypeError, ValueError)) as caught:
        call()
    assert caught.type is not ValueError or keyword == "th0"
    assert repr(keyword) in plain(caught)


@pytest.mark.parametrize(
    ("thing", "name"),
    [
        (WINDOW, "th0"),
        (coincidence.WindowEdges(-0.1, 0.3, 0.05, 30.0), "best"),
        (SynParams(), "freq"),
        (SynParams(), "f"),
        (multi.membrane(-68.0), "key"),
        (multi.LUMPED, "applied"),
    ],
)
def test_an_old_field_is_no_attribute(thing, name):
    with pytest.raises(AttributeError) as caught:
        getattr(thing, name)
    assert f"has no attribute {name!r}" in plain(caught)


@pytest.mark.parametrize("name", ["freq", "f"])
def test_an_old_field_cannot_be_set_on_the_synapse(name):
    # it would be a field that nothing reads: the run would use syn_freq
    syn = SynParams()
    with pytest.raises(AttributeError) as caught:
        setattr(syn, name, 200.0)
    assert f"has no attribute {name!r}" in plain(caught)


def test_an_object_with_only_the_old_field_is_refused():
    class Old:
        freq = 200.0

    with pytest.raises(TypeError, match="'freq', which nothing reads") as e:
        SynParams.of(Old())
    plain(e)


def test_an_old_keyword_in_batch_is_an_error_and_no_result():
    with pytest.raises(TypeError) as caught:
        msoaxon.batch(
            somatic.step_fires, [Two()], workers=1, amp=100.0, model="two"
        )
    assert "'model'" in plain(caught)
    scan = resonance.subthreshold_resonance_scan
    (row,) = msoaxon.batch(scan, [Two()], workers=1, mode="exact")
    assert row["error"].startswith("TypeError: ") and "'mode'" in row["error"]
    assert not any(word in row["error"] for word in HISTORY)


def test_a_mistyped_keyword_keeps_its_guess():
    with pytest.raises(TypeError) as caught:
        coincidence.coincident_threshold(Two(), 0.0, criterio=5.0)
    assert "Did you mean 'criterion'? The keywords are: criterion, " in str(
        caught.value
    )
