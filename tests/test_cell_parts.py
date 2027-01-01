"""The roles of a cell's compartments, and a tree built in public (#609).

Code found the parts of a cell by the default chain's numbers. A cell now
says which compartments are its soma, its axon and its dendrites, and
where it can be read; multi.tree() builds a Morphology from parts that
name their parents, and checks that they form a tree.
"""

import dataclasses
import importlib.util
import pathlib

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, constants as C, multi

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")
STEP = ("step", 1.0, 2.0, 4000.0, 3.0)
FIELDS = ("sa", "cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk")


def by_hand(idx):
    """An unbranched cell of the default chain's compartments `idx`."""
    idx = np.asarray(idx)
    n = len(idx)
    parent, child = np.arange(n - 1), np.arange(1, n)
    l_cm, xa_cm = C.L_CM[idx], C.XA_CM[idx]
    return multi.Morphology(
        key=("chain", n),
        n=n,
        **{name: getattr(multi.LUMPED, name)[idx] for name in FIELDS},
        parent=parent,
        child=child,
        g_ax=(2 / multi.R_AXIAL)
        / (l_cm[:-1] / xa_cm[:-1] + l_cm[1:] / xa_cm[1:]),
        chain=True,
        jac=multi._tree_jac_sparsity(n, parent, child),
        labels=tuple(multi.LUMPED.labels[i] for i in idx),
    )


FIVE = by_hand(np.arange(5))


def parts_of(morph, **changes):
    """multi.tree()'s arguments for the cell that `morph` is."""
    n = morph.n
    dendrites = set()
    for numbers in (morph.lateral, morph.medial):
        dendrites.update([] if numbers is None else numbers.tolist())
    roles = ["soma"] + [
        "dendrite" if number in dendrites else "axon"
        for number in range(2, n + 1)
    ]
    assert np.array_equal(morph.child, np.arange(1, n))
    given = {
        "roles": roles,
        "parents": (morph.parent + 1).tolist(),
        "g_ax": morph.g_ax,
        "labels": morph.labels,
        **{name: getattr(morph, name) for name in FIELDS},
    }
    return given | changes


def raw(morph):
    """Every array of a Morphology, as bytes."""
    values = [getattr(morph, f.name) for f in dataclasses.fields(morph)]
    arrays = [v for v in values if isinstance(v, np.ndarray)]
    jac = morph.jac
    return [a.tobytes() for a in (*arrays, jac.indices, jac.indptr, jac.data)]


def refusal(call, kind=ValueError):
    with pytest.raises(kind) as caught:
        call()
    return str(caught.value)


# --- the roles ---------------------------------------------------------------


def test_the_default_cell_is_a_soma_and_an_axon():
    assert multi.ROLES == ("soma", "readout", "axon", "dendrite")
    for morph in (None, multi.LUMPED, multi.with_axon()):
        assert multi.compartments(morph, "soma").tolist() == [1]
        assert np.array_equal(
            multi.compartments(morph, "axon"), np.arange(2, 46)
        )
        assert multi.compartments(morph, "dendrite").size == 0
        assert np.array_equal(
            multi.compartments(morph, "readout"), np.arange(1, 46)
        )


def test_a_hillock_is_part_of_the_axon():
    morph = multi.with_axon(ais_start=4.0)
    assert np.array_equal(multi.compartments(morph, "axon"), np.arange(2, 47))
    assert np.array_equal(
        multi.compartments(morph, "readout"), np.arange(1, 47)
    )


def test_dendrites_are_the_cell_s_own_lateral_and_medial():
    morph = multi.with_dendrites(n_seg=3)
    assert np.array_equal(multi.compartments(morph, "axon"), np.arange(2, 46))
    assert np.array_equal(
        multi.compartments(morph, "dendrite"), np.arange(46, 52)
    )
    assert np.array_equal(
        multi.compartments(morph, "readout"), np.arange(1, 46)
    )


def test_a_dendrite_can_have_any_number():
    morph = dataclasses.replace(FIVE, lateral=np.array([4]))
    assert multi.compartments(morph, "dendrite").tolist() == [4]
    assert multi.compartments(morph, "axon").tolist() == [2, 3, 5]
    # a cell is read up to its first dendrite, the rule of #606
    assert multi.compartments(morph, "readout").tolist() == [1, 2, 3]


@pytest.mark.parametrize(
    "morph",
    [
        multi.LUMPED,
        multi.with_axon(ais_start=4.0),
        multi.with_dendrites(),
        dataclasses.replace(FIVE, lateral=np.array([4]), medial=np.array([2])),
    ],
)
def test_each_compartment_has_one_role_and_the_readout_is_the_node_range(
    morph,
):
    shared = np.concatenate(
        [
            multi.compartments(morph, role)
            for role in ("soma", "axon", "dendrite")
        ]
    )
    assert sorted(shared.tolist()) == list(range(1, morph.n + 1))
    last = multi._last_node(morph.n, morph.lateral, morph.medial)
    assert np.array_equal(
        multi.compartments(morph, "readout"), np.arange(1, last + 1)
    )


def test_the_numbers_are_the_caller_s_to_change():
    numbers = multi.compartments(multi.with_dendrites(), "dendrite")
    numbers[0] = 0
    again = multi.compartments(multi.with_dendrites(), "dendrite")
    assert again[0] == 46


def test_an_unknown_role_is_refused():
    assert refusal(lambda: multi.compartments(multi.LUMPED, "node")) == (
        "role must be one of 'soma', 'readout', 'axon', 'dendrite', "
        "got 'node' (role of compartments())"
    )


def test_what_is_no_morphology_has_no_roles():
    class Own(multi.Morphology):
        """A Morphology of a class of the caller's."""

    fields = dataclasses.fields(FIVE)
    own = Own(**{f.name: getattr(FIVE, f.name) for f in fields})
    text = refusal(lambda: multi.compartments(own, "axon"), TypeError)
    assert text.startswith("morph must be a Morphology itself")
    with pytest.raises(TypeError, match="morph must be a Morphology"):
        multi.compartments(45, "axon")


# --- the builder -------------------------------------------------------------


def test_five_parts_from_the_builder_are_the_cell_built_by_hand():
    built = multi.tree(**parts_of(FIVE))
    assert built == FIVE
    assert hash(built) == hash(FIVE)
    assert raw(built) == raw(FIVE)
    assert (built.n, built.chain, built.labels) == (5, True, FIVE.labels)
    assert built.lateral is None
    assert built.medial is None


def test_a_run_of_the_built_cell_has_the_bits_of_the_one_built_by_hand():
    built = multi.tree(**parts_of(FIVE))
    t_hand, x_hand = msoaxon.run(Multi(node=3, morph=FIVE), *STEP)
    t_built, x_built = msoaxon.run(Multi(node=3, morph=built), *STEP)
    assert x_hand[:, 2].max() > -30.0  # the axon rose by 40 mV
    assert t_built.tobytes() == t_hand.tobytes()
    assert x_built.tobytes() == x_hand.tobytes()


@pytest.mark.parametrize(
    "morph",
    [
        multi.LUMPED,
        multi.with_axon(ais_start=4.0, internode_length=150.0),
        multi.with_dendrites(),
        multi.with_dendrites(n_seg=1, dendrite_ra=200.0),
    ],
)
def test_the_builder_makes_the_cells_that_msoaxon_builds(morph):
    built = multi.tree(**parts_of(morph))
    assert built == morph
    assert raw(built) == raw(morph)
    assert built.chain is morph.chain
    for name in ("lateral", "medial"):
        mine, theirs = getattr(built, name), getattr(morph, name)
        assert (mine is None) == (theirs is None)
        assert mine is None or np.array_equal(mine, theirs)


def test_labels_default_to_the_roles_and_the_key_is_kept():
    given = parts_of(FIVE, key=("mine", 5))
    del given["labels"]
    built = multi.tree(**given)
    assert built.labels == ("soma", "axon", "axon", "axon", "axon")
    assert built.key == ("mine", 5)
    assert multi.tree(**parts_of(FIVE)).key == "tree"


def test_a_dendrite_goes_by_its_role_and_to_the_side_its_label_names():
    built = multi.tree(
        **parts_of(
            FIVE,
            roles=["soma", "axon", "dendrite", "axon", "dendrite"],
            parents=[1, 1, 2, 1],
            labels=["soma", "AIS", "medial dendrite", "node", "tuft"],
        )
    )
    assert built.chain is False
    assert built.lateral.tolist() == [5]
    assert built.medial.tolist() == [3]
    assert multi.compartments(built, "dendrite").tolist() == [3, 5]
    assert multi.compartments(built, "axon").tolist() == [2, 4]
    assert built.parent.tolist() == [0, 0, 1, 0]
    assert built.child.tolist() == [1, 2, 3, 4]


def test_a_part_can_come_before_its_parent():
    # the chain 1-2-3-4-5 with its third and fourth compartments swapped
    order = np.array([0, 1, 3, 2, 4])
    swapped = multi.tree(
        roles=["soma"] + ["axon"] * 4,
        parents=[1, 4, 2, 3],
        g_ax=FIVE.g_ax[[0, 2, 1, 3]],
        labels=[FIVE.labels[i] for i in order],
        **{name: getattr(FIVE, name)[order] for name in FIELDS},
    )
    assert swapped.chain is False
    t, x = msoaxon.run(Multi(node=3, morph=FIVE), *STEP)
    t2, x2 = msoaxon.run(Multi(node=4, morph=swapped), *STEP)
    assert x[:, 2].max() > -30.0
    volts = np.array([np.interp(t, t2, x2[:, k]) for k in np.argsort(order)])
    assert np.abs(volts.T - x[:, :5]).max() < 1e-3  # [mV], of a 100 mV spike


# --- what is no tree ---------------------------------------------------------


def test_a_loop_is_refused():
    assert refusal(
        lambda: multi.tree(**parts_of(FIVE, parents=[1, 4, 3, 4]))
    ) == (
        "parents must lead every part to the soma, part 1: parts 3 -> 4 -> "
        "3 hang on each other (a loop) (parents of tree())"
    )


def test_a_part_that_hangs_on_itself_is_a_loop():
    text = refusal(lambda: multi.tree(**parts_of(FIVE, parents=[1, 2, 4, 2])))
    assert "parts 4 -> 4 hang on each other (a loop)" in text


def test_a_part_that_hangs_on_a_loop_names_the_loop():
    text = refusal(lambda: multi.tree(**parts_of(FIVE, parents=[5, 2, 3, 4])))
    assert "parts 2 -> 5 -> 4 -> 3 -> 2 hang on each other" in text


@pytest.mark.parametrize("parent", [0, 6, -1])
def test_an_orphan_part_is_refused(parent):
    assert refusal(
        lambda: multi.tree(**parts_of(FIVE, parents=[1, 2, parent, 4]))
    ) == (
        "parents must name parts of the cell, 1..5: part 4 hangs on part "
        f"{parent}, which the cell does not have (an orphan) "
        "(parents of tree())"
    )


@pytest.mark.parametrize("parent", [None, True, "2"])
def test_a_parent_is_a_plain_number(parent):
    with pytest.raises(TypeError, match="^parents must "):
        multi.tree(**parts_of(FIVE, parents=[1, 2, parent, 4]))


@pytest.mark.parametrize("parent", [2.5, float("nan"), float("inf")])
def test_a_parent_is_a_whole_number(parent):
    assert (
        refusal(lambda: multi.tree(**parts_of(FIVE, parents=[1, 2, parent, 4])))
        == f"parents must be whole numbers, got {parent!r} (parents of tree())"
    )


def test_a_whole_parent_of_any_plain_kind_is_taken():
    parents = [1, np.int32(2), 3.0, np.float64(4.0)]
    assert multi.tree(**parts_of(FIVE, parents=parents)) == FIVE


def test_the_first_part_is_the_one_soma():
    for roles in (
        ["axon", "soma", "axon", "axon", "axon"],
        ["soma", "soma", "axon", "axon", "axon"],
        [],
    ):
        text = refusal(
            lambda roles=roles: multi.tree(**parts_of(FIVE, roles=roles))
        )
        assert text.startswith('roles must start with the one "soma"')


def test_the_readout_is_no_role_of_a_part():
    roles = ["soma", "readout", "axon", "axon", "axon"]
    assert refusal(lambda: multi.tree(**parts_of(FIVE, roles=roles))) == (
        'roles[1] must be "soma", "axon" or "dendrite", got \'readout\': '
        "where a cell is read is its node, Multi(node=...) (roles of tree())"
    )
    roles[1] = "node"
    text = refusal(lambda: multi.tree(**parts_of(FIVE, roles=roles)))
    assert text == (
        'roles[1] must be "soma", "axon" or "dendrite", got \'node\' '
        "(roles of tree())"
    )


@pytest.mark.parametrize("name", [*FIELDS, "g_ax", "parents", "labels"])
def test_each_part_has_one_value(name):
    values = parts_of(FIVE)[name]
    text = refusal(lambda: multi.tree(**parts_of(FIVE, **{name: values[:-1]})))
    count = 4 if name in ("g_ax", "parents") else 5
    assert f"{name} must have " in text
    assert f", {count}, got " in text


def test_a_value_that_is_no_plain_number_is_refused():
    with pytest.raises(TypeError, match="^sa must be a number, got '1'"):
        multi.tree(**parts_of(FIVE, sa=["1", "2", "3", "4", "5"]))


@pytest.mark.parametrize("name", [*FIELDS, "g_ax"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_value_that_is_not_finite_is_refused(name, bad):
    values = np.array(parts_of(FIVE)[name])
    values[1] = bad
    assert (
        refusal(lambda: multi.tree(**parts_of(FIVE, **{name: values})))
        == f"{name} must be finite, got {bad!r} ({name} of tree())"
    )


# docs/ is not in the source package, where this test is skipped
@pytest.mark.repository("docs/")
def test_the_reference_lists_tree_and_compartments():
    # the owner approved the names (#609): they are stable, in docs/api.md
    ext = pathlib.Path(__file__).parents[1] / "docs" / "_ext" / "public_api.py"
    spec = importlib.util.spec_from_file_location("public_api", ext)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    assert {"tree", "compartments"} <= set(api.names("msoaxon.multi"))
    assert multi.ROLES == ("soma", "readout", "axon", "dendrite")


# --- review p609: what a run cannot work with is refused ---------------------


def with_one(name, value, at=1):
    """tree()'s arguments for FIVE with one number of one array changed."""
    values = np.array(parts_of(FIVE)[name], dtype=float)
    values[at] = value
    return parts_of(FIVE, **{name: values})


@pytest.mark.parametrize("name", ["sa", "cap", "g_ax", "g_lk"])
@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_an_area_a_capacitance_and_two_conductances_are_above_zero(name, bad):
    # the equations divide by the area and the capacitance; a part without
    # axial conductance is not joined to the cell; the rest needs a leak
    assert refusal(lambda: multi.tree(**with_one(name, bad))) == (
        f"{name} must be > 0, got {bad!r} ({name} of tree())"
    )


@pytest.mark.parametrize("name", ["g_na", "g_kht", "g_klt", "g_h"])
def test_a_channel_density_is_not_below_zero(name):
    assert refusal(lambda: multi.tree(**with_one(name, -1.0))) == (
        f"{name} must be >= 0, got -1.0 ({name} of tree())"
    )
    # 0 is a part without that channel
    assert getattr(multi.tree(**with_one(name, 0.0)), name)[1] == 0.0


def test_a_morphology_by_hand_is_no_stricter_than_before():
    # only the builder checks: a cell that ran before still is one
    cell = dataclasses.replace(FIVE, g_lk=np.zeros(5))
    assert np.array_equal(cell.g_lk, np.zeros(5))


def test_a_huge_whole_number_is_refused_in_words():
    parents = [1, 2, 3, 2**64]
    text = refusal(lambda: multi.tree(**parts_of(FIVE, parents=parents)))
    assert "part 5 hangs on part 18446744073709551616" in text
    assert text.endswith("(an orphan) (parents of tree())")
    for name, huge in (("parents", [1, 2, 3, 10**400]), ("sa", [10**400] * 5)):
        text = refusal(lambda: multi.tree(**parts_of(FIVE, **{name: huge})))  # noqa: B023
        assert text.startswith(f"{name} must be finite, got a whole number")
        assert text.endswith(f"({name} of tree())")


@pytest.mark.parametrize("name", ["labels", "roles"])
def test_one_text_is_not_a_name_for_each_part(name):
    text = refusal(
        lambda: multi.tree(**parts_of(FIVE, **{name: "abcde"})), TypeError
    )
    assert text == (
        f"{name} must be a list of words, one for each part, got the one "
        f"text 'abcde' ({name} of tree())"
    )


# --- review p609b ------------------------------------------------------------


def test_rows_of_different_lengths_are_refused_in_words():
    ragged = [[1.0], [2.0, 3.0], [4.0], [5.0], [6.0]]
    assert refusal(lambda: multi.tree(**parts_of(FIVE, sa=ragged))) == (
        "sa must be numbers in one row, got rows of different lengths "
        "(sa of tree())"
    )


def test_the_docstring_of_tree_names_the_labels_that_membrane_reads():
    text = " ".join(multi.tree.__doc__.split())
    assert '"internode"' in text and "axon_rest" in text
