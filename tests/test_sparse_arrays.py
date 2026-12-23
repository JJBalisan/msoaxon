"""The Jacobian patterns are scipy's sparse arrays, not sparse matrices (#445).

scipy 2.0 deprecates the sparse matrix classes (csc_matrix, coo_matrix, ...)
and the functions that return them (eye, diags), and will remove them. With
them, `python -W error -c "import msoaxon"` failed on scipy 2.0. The sparse
array classes have been in scipy since before 1.13, the lowest version
allowed. Nothing a run or a search returns depends on the class.
"""

import dataclasses
import pathlib
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy import sparse

from msoaxon import multi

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


def given(make):
    """multi.LUMPED with its pattern in another form."""
    with warnings.catch_warnings():  # scipy 2.0: the matrix classes
        warnings.simplefilter("ignore", DeprecationWarning)
        jac = make(multi.LUMPED.jac)
    return dataclasses.replace(multi.LUMPED, jac=jac)


@pytest.mark.parametrize(
    "make",
    [
        sparse.csc_matrix,
        sparse.coo_matrix,
        lambda jac: jac.toarray(),
        lambda jac: sparse.csc_array(
            (
                jac.data,
                jac.indices.astype(np.int64),
                jac.indptr.astype(np.int64),
            )
        ),
        lambda jac: sparse.coo_array(
            (jac.data, tuple(i.astype(np.int64) for i in jac.nonzero()))
        ),
    ],
    ids=["csc_matrix", "coo_matrix", "dense", "int64 csc", "int64 coo"],
)
def test_a_users_pattern_in_any_form_is_the_same_cell(make):
    cell = given(make)
    assert type(cell.jac) is sparse.csc_array
    assert cell.jac.indices.dtype == cell.jac.indptr.dtype == np.int32
    assert multi._contents(cell) == multi._contents(multi.LUMPED)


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
