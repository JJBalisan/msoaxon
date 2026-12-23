"""A plain number of any kind inside a source's events is that number.

See tests/source_kinds.py. Each case gives one field of what a source
returns in one plain kind; the search must give, to the bit, what it
gives for the Python float (or int) of the same value. The sixth review
of #465: an onset given as 5 for 5.0 made a search on a Multi fail.
"""

import functools

import pytest
import source_kinds

outcome = functools.cache(source_kinds.outcome)
CASES = source_kinds.cases()


@pytest.mark.parametrize(
    ("cell", "search", "maker", "field", "kind"),
    [pytest.param(*rest, id=name) for name, *rest in CASES],
)
def test_a_plain_kind_in_a_source_s_events_gives_the_float_s_result(
    cell, search, maker, field, kind
):
    base = "int" if field.endswith("node") else "float"
    want = outcome(cell, search, maker, field, base)
    assert type(want) is not list, want  # the plain call works
    assert outcome(cell, search, maker, field, kind) == want


def test_the_calls_of_the_sixth_review_give_what_main_gave():
    # measured on main (991b64e) by the reviewer, and here
    def source(delay, g):
        if not g:
            return ()
        return (
            source_kinds.Event(5, 1, g),
            source_kinds.Event(5.0 + delay, 1, g),
        )

    cell = source_kinds.Multi()
    assert source_kinds.coincidence.coincident_threshold(
        cell, events=source, guess=150.0
    ) == pytest.approx(48.0059921256646, rel=1e-12)
    assert source_kinds.somatic.rheobase_current(
        cell, events=source, guess=150.0
    ) == pytest.approx(48.00598041849306, rel=1e-12)
