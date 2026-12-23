"""The Jacobian patterns are scipy's sparse arrays, not sparse matrices (#445).

scipy 2.0 deprecates the sparse matrix classes (csc_matrix, coo_matrix, ...)
and the functions that return them (eye, diags), and will remove them. With
them, `python -W error -c "import msoaxon"` failed on scipy 2.0. The sparse
array classes have been in scipy since before 1.13, the lowest version
allowed. Nothing a run or a search returns depends on the class.
"""

import dataclasses
import pathlib
import pickle
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy import sparse

from msoaxon import _watch, multi

M = {"ais_m_density": 1.5, "node_m_density": 0.3}

PATTERNS = {
    "chain": lambda: multi.LUMPED.jac,
    "dendrites": lambda: multi.with_dendrites().jac,
    "axon": lambda: multi.with_axon(ais_start=4.0).jac,
    "copy": lambda: multi.jac_sparsity(multi.LUMPED, multi.membrane(-68.0)),
    "m": lambda: multi.jac_sparsity(multi.LUMPED, multi.membrane(-68.0, **M)),
    "tree": lambda: multi._tree_jac_sparsity(3, np.r_[0, 1], np.r_[1, 2]),
}


@pytest.mark.parametrize("name", PATTERNS)
def test_a_pattern_is_a_sparse_array_with_the_old_index_type(name):
    jac = PATTERNS[name]()
    assert type(jac) is sparse.csc_array
    # as csc_matrix chose them: _contents reads the types
    assert (jac.indices.dtype, jac.indptr.dtype) == (np.int32, np.int32)
    assert jac.data.dtype == np.float64 and (jac.data == 1.0).all()
    assert jac.has_canonical_format


def test_the_tree_pattern_of_a_chain_is_the_chains():
    tree = multi._tree_jac_sparsity(
        multi.N, multi.LUMPED.parent, multi.LUMPED.child
    )
    for name in ("indptr", "indices", "data"):
        a, b = getattr(tree, name), getattr(multi.LUMPED.jac, name)
        assert a.dtype == b.dtype
        np.testing.assert_array_equal(a, b)


def legacy(name):
    """A case for one of scipy's sparse matrix classes, while it exists.

    scipy 2.0 deprecates them and will remove them: the name is looked up
    here, so that this module still imports then, and only that case is
    skipped.
    """
    made = getattr(sparse, name, None)
    gone = pytest.mark.skipif(made is None, reason=f"scipy has no {name}")
    return pytest.param(made, id=name, marks=gone)


def given(make):
    """multi.LUMPED with its pattern in another form.

    Only making a sparse matrix may warn (scipy 2.0); taking the pattern
    into a Morphology must not, so a deprecation is an error there.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        jac = make(multi.LUMPED.jac)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return dataclasses.replace(multi.LUMPED, jac=jac)


FORMATS = ("bsr", "coo", "csc", "csr", "dia", "dok", "lil")


@pytest.mark.parametrize(
    "make",
    [
        *(legacy(f"{form}_matrix") for form in FORMATS),
        *(
            pytest.param(getattr(sparse, f"{form}_array"), id=f"{form}_array")
            for form in FORMATS
        ),
        pytest.param(lambda jac: jac.toarray(), id="dense"),
        pytest.param(
            lambda jac: sparse.csc_array(
                (
                    jac.data,
                    jac.indices.astype(np.int64),
                    jac.indptr.astype(np.int64),
                )
            ),
            id="int64 csc",
        ),
        pytest.param(
            lambda jac: sparse.coo_array(
                (jac.data, tuple(i.astype(np.int64) for i in jac.nonzero()))
            ),
            id="int64 coo",
        ),
    ],
)
def test_a_users_pattern_in_any_form_is_the_same_cell(make):
    cell = given(make)
    assert type(cell.jac) is sparse.csc_array
    assert cell.jac.indices.dtype == cell.jac.indptr.dtype == np.int32
    assert cell.jac.has_canonical_format
    assert multi._contents(cell) == multi._contents(multi.LUMPED)
    assert cell == multi.LUMPED


def read_only(jac, kind=np.int32):
    """A csc_array of the pattern on arrays that cannot be written."""
    parts = [
        np.frombuffer(a.astype(dtype).tobytes(), dtype)
        for a, dtype in (
            (jac.data, np.float64),
            (jac.indices, kind),
            (jac.indptr, kind),
        )
    ]
    assert not any(a.flags.writeable for a in parts)
    return sparse.csc_array(tuple(parts), shape=jac.shape)


def unsorted(jac):
    """The pattern with the first two row numbers swapped, on fixed arrays."""
    rows = jac.indices.copy()
    assert jac.indptr[1] >= 2 and rows[0] < rows[1]
    rows[:2] = rows[1::-1]
    swapped = sparse.csc_array((jac.data, rows, jac.indptr), shape=jac.shape)
    return read_only(swapped)


def unsorted_and_said_so(jac):
    out = unsorted(jac)
    out.has_sorted_indices = False
    return out


def unsorted_and_denied(jac):
    """Its flags say sorted and canonical: they are not believed."""
    out = unsorted(jac)
    out.has_sorted_indices = True
    out.has_canonical_format = True
    return out


def twice(jac):
    """The first entry twice, each with half the value: still in CSC."""
    rows = np.concatenate([jac.indices[:1], jac.indices])
    data = np.concatenate([jac.data[:1] / 2, jac.data])
    data[1] /= 2
    ends = jac.indptr + 1
    ends[0] = 0
    return read_only(sparse.csc_array((data, rows, ends), shape=jac.shape))


@pytest.mark.parametrize(
    "make",
    [
        unsorted,
        unsorted_and_said_so,
        unsorted_and_denied,
        twice,
        lambda jac: read_only(jac, np.int64),
    ],
    ids=["unsorted", "unsorted flag", "false flags", "twice", "int64"],
)
def test_a_read_only_pattern_is_reused_only_if_it_is_in_the_one_form(make):
    """Both were kept as given: unequal to the same cell, pickled or not."""
    cell = given(make)
    assert multi._in_order(cell.jac)
    assert cell.jac.indices.dtype == cell.jac.indptr.dtype == np.int32
    np.testing.assert_array_equal(cell.jac.indices, multi.LUMPED.jac.indices)
    assert cell == multi.LUMPED
    assert multi._contents(cell) == multi._contents(multi.LUMPED)
    again = pickle.loads(pickle.dumps(cell))  # noqa: S301  (our own bytes)
    assert again == multi.LUMPED == cell


def test_a_pattern_in_the_one_form_is_kept_as_it_is():
    cell = dataclasses.replace(multi.LUMPED, jac=multi.LUMPED.jac)
    assert cell.jac is multi.LUMPED.jac
    same = given(read_only)  # read-only, sorted, int32: but numpy's arrays
    assert same == multi.LUMPED


def test_watch_reads_a_sparse_matrix_without_a_deprecation():
    made = getattr(sparse, "coo_matrix", None)
    if made is None:
        pytest.skip("scipy has no coo_matrix")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        old = made(multi.LUMPED.jac)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _watch._plain(old) == _watch._plain(multi.LUMPED.jac)


CODE = """
import importlib, pkgutil
import msoaxon
for m in pkgutil.iter_modules(msoaxon.__path__):
    if m.name != "plotting":  # matplotlib's own warnings are not ours
        importlib.import_module(f"msoaxon.{m.name}")
from msoaxon import Multi, multi
mem = multi.membrane(-68.0, ais_m_density=1.5, rebalance_rest=True)
multi.jac_sparsity(mem.morph, mem)
multi.rest_jacobian(mem)
msoaxon.run(Multi(morph=multi.with_dendrites()), "step", 5.0, 6.0, 1.0, 7.0)
"""


def test_importing_and_building_the_patterns_warns_of_nothing():
    """With scipy 2.0 the sparse matrix classes warn, and -W error raises."""
    done = subprocess.run(
        [sys.executable, "-W", "error", "-c", CODE],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


def test_the_package_names_no_sparse_matrix_class():
    """A use that only a rare path reaches would warn there, on scipy 2.0."""
    old = ("_matrix", "sparse.eye(", "sparse.diags(", "sparse.bmat(")
    old += ("sparse.identity(", "sparse.kron(", "sparse.hstack(")
    found = [
        f"{path.name}: {word}"
        for path in sorted(pathlib.Path(multi.__file__).parent.glob("*.py"))
        for word in old
        if word in path.read_text(encoding="utf-8")
    ]
    assert found == []
