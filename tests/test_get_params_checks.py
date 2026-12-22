"""two.get_params refuses what two_cpt refuses (deep review A4).

numpy's negative indexing gave node 1 (and 0, and -1) node 45's coupling
with the soma's area, and a typo in model_type switched every channel off:
TwoCpt.m's passive result, with no error.
"""

import pytest

from msoaxon import two

RUN = ("step", 5.0, 6.0, 100.0)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((1, 1, "active-full"), r"^node must be 2\.\.45 \(1-indexed\), got 1$"),
        ((0, 1, "active-full"), r"^node must be 2\.\.45 \(1-indexed\), got 0$"),
        (
            (-1, 1, "active-full"),
            r"^node must be 2\.\.45 \(1-indexed\), got -1$",
        ),
        (
            (46, 1, "active-full"),
            r"^node must be 2\.\.45 \(1-indexed\), got 46$",
        ),
        (
            (3, 0, "active-full"),
            r"^input_node must be 1\.\.45 \(1-indexed\), got 0$",
        ),
        (
            (3, 46, "active-full"),
            r"^input_node must be 1\.\.45 \(1-indexed\), got 46$",
        ),
        ((3, 1, "active-ful"), r"^unknown model type 'active-ful'"),
    ],
)
def test_the_builder_refuses_what_a_run_refuses(args, message):
    node, input_node, model_type = args
    with pytest.raises(ValueError, match=message):
        two.get_params(-68.0, node, input_node, model_type)
    with pytest.raises(ValueError, match=message):
        two.two_cpt(*RUN, node, model_type, 8.0, -68.0, input_node)


def test_the_cell_types_and_both_spellings_of_sodium_still_build():
    for model_type in two._common.MODEL_TYPES:
        two.get_params(-68.0, 3, 1, model_type)
    # TwoCpt.m's spelling: only the capital A turns sodium on
    assert two.get_params(-68.0, 3, 1, "Active-sodium").gNa2 == 119.0
    assert two.get_params(-68.0, 3, 1, "active-sodium").gNa2 == 0.0
    assert two.get_params(-68.0, 45, 45, "active-full").gNa2 == 140.0
