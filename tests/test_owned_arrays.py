"""A cell owns its arrays and settings: what reaches a run is fixed (#322).

What the 2.0 review found: numpy still lets the strides of a read-only
array be set, a float32 or integer density was computed in its own type
in 1.x, a list was kept as a list, a setting kept what it was given, and
equal labels could pickle differently.
"""

import dataclasses
import pickle
import warnings

import numpy as np
import pytest

from msoaxon import _solve, constants as C, multi

ARGS = ("EPSGpair", 5, 5, 40, 3, "active-full", 8, -68.0, 1)


def restrided(a):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        a.strides = (0,)


def test_an_array_given_other_strides_is_another_cell():
    _solve.clear_quiet_cache()
    mem = multi.membrane(-68.0)
    before = multi._contents(mem)
    multi.mso_axon(*ARGS, mem=mem)
    restrided(mem.g_na)
    like = dataclasses.replace(
        multi.membrane(-68.0), g_na=np.full(mem.morph.n, mem.g_na[0])
    )
    assert multi._contents(mem) != before
    assert multi._contents(mem) == multi._contents(like)
    got = multi.mso_axon(*ARGS, mem=mem)
    _solve.clear_quiet_cache()
    np.testing.assert_array_equal(got[1], multi.mso_axon(*ARGS, mem=like)[1])


@pytest.mark.parametrize(
    ("name", "dtype"),
    [("g_h", np.float32), ("g_kht", np.int64), ("cap", np.float16)],
)
def test_a_density_of_another_type_is_refused(name, dtype):
    value = getattr(multi.LUMPED, name).astype(dtype)
    with pytest.raises(TypeError, match=f"{name} must hold float64"):
        dataclasses.replace(multi.LUMPED, **{name: value})
    mem = multi.membrane(-68.0)
    with pytest.raises(TypeError, match=f"{name} must hold float64"):
        dataclasses.replace(mem, **{name: getattr(mem, name).astype(dtype)})


def test_indices_of_any_integer_type_are_taken():
    cell = dataclasses.replace(
        multi.LUMPED, parent=multi.LUMPED.parent.astype(np.int32)
    )
    assert cell.parent.dtype == np.int64
    with pytest.raises(TypeError, match="parent must hold integers"):
        dataclasses.replace(multi.LUMPED, parent=multi.LUMPED.parent * 1.0)


def owned(a):
    return type(a) is np.ndarray and multi._is_fixed(a)


def test_lists_and_numpy_labels_are_taken_as_arrays():
    lumped = multi.LUMPED
    cell = dataclasses.replace(
        lumped, g_h=lumped.g_h.tolist(), labels=np.array(lumped.labels)
    )
    assert owned(cell.g_h) and cell.labels == lumped.labels
    assert multi._contents(cell) == multi._contents(lumped)
    mem = multi.membrane(-68.0)
    copy = dataclasses.replace(
        mem, g_na=mem.g_na.tolist(), y0_gates=None, v_rest=[-68.0] * 45
    )
    assert owned(copy.g_na) and owned(copy.v_rest)
    hash(multi._contents(copy))


def test_a_setting_is_a_value_of_its_own():
    curve = np.array([-80.0, 10.0])
    mem = multi.membrane(-68.0, ih_axon_curve=[-80.0, 10.0])
    assert dict(mem.settings)["ih_axon_curve"] == (-80.0, 10.0)
    assert mem.fits.ih_axon == (-80.0, 10.0)
    pickle.dumps(mem.settings)
    mem = multi.membrane(-68.0, ih_axon_curve=curve)
    curve[0] = -70.0
    assert dict(mem.settings)["ih_axon_curve"][0] == -80.0


def test_equal_contents_pickle_alike():
    labels = tuple(s.encode().decode() for s in multi.LUMPED.labels)
    cell = dataclasses.replace(multi.LUMPED, labels=labels)
    assert pickle.dumps(multi._contents(cell)) == pickle.dumps(
        multi._contents(multi.LUMPED)
    )


def test_a_list_at_any_depth_is_kept_as_a_tuple():
    """An iterator there was read once before #431. Now it is refused."""
    pair = C.IH_TWO_GATE_KHURANA_2011
    lazy = (pair[0], (x for x in pair[1]), list(pair[2]))
    with pytest.raises(
        TypeError, match="^ih_two_gate.* generator is not taken"
    ):
        multi.membrane(-68.0, ih_two_gate=lazy)
    mem = multi.membrane(
        -68.0, ih_two_gate=(pair[0], list(pair[1]), list(pair[2]))
    )
    want = multi.membrane(-68.0, ih_two_gate=pair)
    assert mem.fits == want.fits
    kept = dict(mem.settings)["ih_two_gate"]
    assert kept == (pair[0], tuple(pair[1]), tuple(pair[2]))
    pickle.dumps(mem.settings)


def test_a_setting_s_array_is_a_copy_of_its_own():
    raw = bytes(np.array([-80.0, 10.0]))
    curve = np.frombuffer(raw)
    mem = multi.membrane(-68.0, ih_axon_curve=curve)
    kept = dict(mem.settings)["ih_axon_curve"]
    assert kept.base is not raw and not kept.flags.writeable


def test_an_array_of_objects_is_refused():
    """It was taken as a tuple before #431."""
    pair = C.IH_TWO_GATE_KHURANA_2011
    given = np.array([pair[0], (x for x in pair[1]), pair[2]], dtype=object)
    told = "^ih_two_gate must be a plain array.*dtype object is not taken"
    with pytest.raises(TypeError, match=told):
        multi.membrane(-68.0, ih_two_gate=given)


def test_a_0d_array_of_objects_is_refused():
    """It was one value before #431."""
    told = "^soma_klt_scale must be a plain array.*object is not taken"
    with pytest.raises(TypeError, match=told):
        multi.membrane(-68.0, soma_klt_scale=np.array(0.8, dtype=object))


def test_a_0d_array_is_one_value():
    mem = multi.membrane(-68.0, soma_klt_scale=np.array(0.8))
    want = multi.membrane(-68.0, soma_klt_scale=0.8)
    assert multi._contents(mem) == multi._contents(want)
    assert dict(mem.settings)["soma_klt_scale"] == 0.8
