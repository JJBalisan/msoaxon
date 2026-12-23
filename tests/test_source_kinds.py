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


def test_an_int_onset_in_a_source_gives_what_the_float_onset_gives():
    # the calls of the sixth review. Compared on this machine: the
    # thresholds differ in their last digits between platforms
    def source(five):
        def events(delay, g):
            if not g:
                return ()
            return (
                source_kinds.Event(five, 1, g),
                source_kinds.Event(5.0 + delay, 1, g),
            )

        return events

    cell = source_kinds.Multi()
    for search in (
        source_kinds.coincidence.coincident_threshold,
        source_kinds.somatic.rheobase_current,
    ):
        want = search(cell, events=source(5.0), guess=150.0)
        assert 40 < want < 60
        assert search(cell, events=source(5), guess=150.0) == want
