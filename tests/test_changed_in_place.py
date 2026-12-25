"""An object of a caller's class changed in place after a use (#503).

What msoaxon keeps between calls is kept by the contents of a morphology
and a membrane. A checked copy stands in for an object of msoaxon's own
classes; an object of a class derived from them is used itself, and so
what it remembers of its own contents must be of the values it has now.
Each test asks for the result of a new, equal object, made with every
cache empty.
"""

import copy
import dataclasses
import pickle

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, _solve, coincidence, models, multi, somatic

SETTINGS = {"ais_cap_scale": 1.0}


class Morph(multi.Morphology):
    pass


class Membrane(multi.Membrane):
    pass


class Cell(Multi):
    pass


def of(kind, obj):
    """Returns a new object of a class with the fields that obj has."""
    names = [field.name for field in dataclasses.fields(obj)]
    return kind(**{name: getattr(obj, name) for name in names})


def scale(obj, field, by):
    object.__setattr__(obj, field, getattr(obj, field) * by)


def with_empty_caches(function):
    models._membrane.cache_clear()
    coincidence._HEIGHTS.clear()
    multi._M_JAC.clear()
    multi._STABILITY.clear()
    _solve.clear_quiet_cache()
    return function()


def trace(cell, mem=None):
    kw = {} if mem is None else {"mem": mem}
    t, y = msoaxon.run(cell, "step", 1.0, 1.6, 500.0, 2.0, **kw)
    return t.tolist(), y.tolist()


CALLS = {
    "run": trace,
    "threshold": lambda c: coincidence.coincident_threshold(c, 0.1),
    "height": coincidence.axon_spike_height,
    "rheobase": somatic.rheobase_current,
}


@pytest.mark.parametrize("field, by", [("g_klt", 0.25), ("cap", 1.3)])
@pytest.mark.parametrize(
    "kind, held, settings, call",
    [
        *((Multi, Morph, SETTINGS, call) for call in CALLS),
        (Multi, Morph, None, "height"),
        (Cell, Morph, SETTINGS, "threshold"),
        (Cell, multi.Morphology, None, "height"),
    ],
)
def test_a_morphology_changed_after_a_use(
    kind, held, settings, call, field, by
):
    use = CALLS[call]
    morph = of(held, multi.LUMPED)
    cell = kind(morph=morph, membrane=settings)
    first = with_empty_caches(lambda: use(cell))
    scale(morph, field, by)
    got = use(cell)
    new = kind(morph=of(held, morph), membrane=settings)
    want = with_empty_caches(lambda: use(new))
    assert want != first
    assert got == want


@pytest.mark.parametrize("field, by", [("g_klt", 0.25), ("rate", 1.2)])
def test_a_membrane_changed_after_a_run(field, by):
    mem = of(Membrane, multi.membrane(-68.0))
    first = with_empty_caches(lambda: trace(Multi(), mem))
    scale(mem, field, by)
    got = trace(Multi(), mem)
    want = with_empty_caches(lambda: trace(Multi(), of(Membrane, mem)))
    assert want != first
    assert got == want


def test_the_morphology_of_a_membrane_changed_after_a_run():
    morph = of(Morph, multi.LUMPED)
    mem = dataclasses.replace(multi.membrane(-68.0, morph=morph))
    mem = of(Membrane, mem)
    assert mem.morph is morph
    cell = Multi(morph=morph)
    first = with_empty_caches(lambda: trace(cell, mem))
    scale(morph, "g_ax", 0.5)
    got = trace(cell, mem)
    new = of(Morph, morph)
    other = dataclasses.replace(mem, morph=new)
    want = with_empty_caches(lambda: trace(Multi(morph=new), other))
    assert want != first
    assert got == want


@pytest.mark.parametrize("kind", [multi.Morphology, Morph])
def test_equality_and_hash_are_of_the_values_now(kind):
    morph, same = of(kind, multi.LUMPED), of(kind, multi.LUMPED)
    assert morph == same and hash(morph) == hash(same)
    before = morph.g_klt
    scale(morph, "g_klt", 0.25)
    assert morph != same
    assert morph == of(kind, morph) and hash(morph) == hash(of(kind, morph))
    object.__setattr__(morph, "g_klt", before)
    assert morph == same and hash(morph) == hash(same)


def test_a_field_set_to_a_list_or_a_writable_array_is_copied_again():
    morph, same = of(Morph, multi.LUMPED), of(Morph, multi.LUMPED)
    assert morph == same
    given = np.array(morph.g_klt)
    object.__setattr__(morph, "g_klt", given)
    assert morph == same
    given[:] = 0.0  # the caller's own array: the morphology has a copy
    assert morph == same


@pytest.mark.parametrize(
    "way",
    [
        copy.copy,
        copy.deepcopy,
        lambda m: pickle.loads(pickle.dumps(m)),  # noqa: S301 - own data
    ],
)
def test_a_copy_of_a_changed_one_has_its_values_now(way):
    morph = of(Morph, multi.LUMPED)
    hash(morph)
    scale(morph, "g_klt", 0.25)
    assert way(morph) == of(Morph, morph) != of(Morph, multi.LUMPED)


def test_contents_are_worked_out_once_for_an_unchanged_object():
    for obj in (of(Morph, multi.LUMPED), of(Membrane, multi.membrane(-68.0))):
        assert multi._contents(obj) is multi._contents(obj)
