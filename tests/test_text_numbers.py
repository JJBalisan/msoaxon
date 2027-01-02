"""scripts/text_numbers.py: its quotes are on the page, and it compares (#28).

No workflow computes every section: run the script for that. Here only the
cheapest one is computed.
"""

import importlib.util
import inspect
import json
import os
import pathlib
import re
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

import msoaxon
from msoaxon import resonance

REPO = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.repository("docs/")


@pytest.fixture(scope="module")
def tn():
    spec = importlib.util.spec_from_file_location(
        "text_numbers", REPO / "scripts" / "text_numbers.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_quote_is_on_the_page_once(tn):
    """An edit to the text must be followed here, not found out by night."""
    page = tn.pages()
    for name, (_, quotes) in tn.SECTIONS.items():
        numbers = [x for q in quotes for x in tn.printed(page, q)]
        assert numbers
        assert {kind for kind, _ in numbers} <= set(tn.KINDS), name


def test_printed_reads_numbers_across_line_breaks(tn):
    page = "It rests at\n  \N{MINUS SIGN}68.13 mV (about 5%),\nnot 7 mV."
    quote = "rests at {mV} mV (about {=}%), not"
    assert tn.printed(page, quote) == [("mV", "-68.13"), ("=", "5")]
    for other in (page + page, "nothing"):
        with pytest.raises(ValueError, match="times on the page"):
            tn.printed(other, quote)


@pytest.mark.parametrize(
    ("kind", "old", "new", "same", "within"),
    [
        ("nS", "48.01", 48.0078, True, True),
        ("nS", "48.01", 48.0246, False, True),  # 2e-4 and half a digit
        ("nS", "48.01", 48.0247, False, False),
        ("us", "167.2", 167.74, False, True),  # P3d's 0.5 us, half a digit
        ("us", "167.2", 167.76, False, False),
        ("=", "0.08", 0.0832, True, True),
        ("=", "0.08", 0.0851, False, False),
        ("<", "0.3", 0.22, True, True),
        ("<", "0.3", 0.3, False, False),  # bounds are literal
        ("<", "0.3", 0.34, False, False),
        ("<=", "0.75", 0.75, True, True),
        ("<=", "0.75", 0.7501, False, False),
        ("mV", "-206.5", -206.6, False, True),
        ("nS", "48.01", float("nan"), False, False),
        ("<", "0.3", float("nan"), False, False),
        ("<", "0.3", float("-inf"), False, False),
    ],
)
def test_compare(tn, kind, old, new, same, within):
    assert tn.compare(kind, old, new) == (same, within)


# what a number is not: {} is the one that the page has
MALFORMED = (
    "{}e3",
    "{}e-3",
    "1e{}",
    "1.2e{}",
    "1.2e+{}",
    "1,{}",
    "{},100",
    "{}.1.2",
    "{}*10**3",
    "{} * 10**3",
    "{} × 10^3",
    "{} x 10^3",
    "{} X 10^3",
    "{}x10^3",
    "{}·10³",
    "{}³",
)


@pytest.mark.parametrize("form", MALFORMED)
def test_a_slot_takes_whole_numbers_only(tn, form):
    """In every sentence of the page that a section quotes."""
    page = " ".join(tn.pages().split())
    for _, quotes in tn.SECTIONS.values():
        for quote in quotes:
            found = re.search(tn.pattern(quote), page)
            text = page[found.start() - 40 : found.end() + 40]
            first = found.start() - 40
            for k, number in enumerate(found.groups(), 1):
                a, b = (x - first for x in found.span(k))
                broken = text[:a] + form.format(number) + text[b:]
                with pytest.raises(ValueError, match="0 times on the page"):
                    tn.printed(broken, quote)


@pytest.mark.parametrize(
    "quote",
    [
        "gives {nS}",
        "{=}% for 0.4 ms",
        "+{=}% for 0.4 ms",
        "({nS})",
        "gives 2.{nS} nS",
        "gives {nS}.5 nS",
        "gives {nS}{nS} nS",
    ],
)
def test_a_quote_has_the_page_s_words_beside_its_numbers(tn, quote):
    with pytest.raises(ValueError, match="words beside it"):
        tn.printed("gives 38% for 0.4 ms", quote)


@pytest.fixture
def run(tn, tmp_path, monkeypatch, capsys):
    """Runs main() on a page with one number; (exit status, printed)."""

    def go(old, new, kind="nS", known=None, args=(), sections=None):
        monkeypatch.setattr(tn, "pages", lambda: f"It is {old} nS.")
        monkeypatch.setattr(tn, "REPO", tmp_path)
        section = {"one": (lambda: [new], (f"is {{{kind}}} nS",))}
        monkeypatch.setattr(tn, "SECTIONS", sections or section)
        monkeypatch.setattr(tn, "KNOWN", known or {})
        status = 0
        try:
            tn.main(["--workers", "1", "--out-dir", str(tmp_path), *args])
        except SystemExit as e:
            status = e.code
        return status, capsys.readouterr().out

    return go


def test_a_number_outside_its_tolerance_fails_the_run(run, tmp_path):
    assert run("48.01", 48.0078)[0] == 0
    for new in (48.1, float("nan"), float("inf"), (48.01, 48.1)):
        status, out = run("48.01", new)
        assert status == 1
        assert "OUTSIDE" in out
    record = json.loads((tmp_path / "text_numbers.json").read_text())["one"]
    assert [x["computed"] for x in record] == [48.01, 48.1]
    assert {x["printed"] for x in record} == {"48.01"}


def test_notes_are_not_numbers(tn, run):
    note = tn.Implied("a sentence without a number")
    one = ("one", (lambda: [78.91, note]), ("is {nS} nS",))
    section = {"one": (one[1], one[2])}
    # a note is counted apart: 1 comparison and 1 note, not 2 numbers
    assert run("78.91", 78.91, sections=section) == (
        0,
        "1 numbers, 1 notes, 0 outside\n",
    )


def test_a_section_of_notes_alone_fails(tn, run):
    # old code: "1 numbers, 0 outside", exit 0, with nothing compared
    note = tn.Implied("a sentence without a number")
    status, out = run("78.91", 0.0, sections={"one": (lambda: [note], ())})
    assert status == 1
    assert "one: no number was compared: OUTSIDE" in out
    assert "nothing was compared" in out  # no section compared one
    # and an empty section fails as well
    status, out = run("78.91", 0.0, sections={"one": (lambda: [], ())})
    assert status == 1
    assert "one: no number was compared: OUTSIDE" in out


def test_a_known_number_passes_with_its_own_values_only(tn, run):
    known = {("one", 1): tn.Known("78.91", 78.932, 0.016, "waits")}
    assert run("78.91", 78.94, known=known) == (
        0,
        "one 1 [nS]: 78.91 -> 78.94: waits\n1 numbers, 0 notes, 0 outside\n",
    )
    for old, new in (
        ("78.91", 99999.0),
        ("78.91", 78.95),
        ("78.91", float("nan")),
        ("78.91", float("inf")),
        ("99999", 78.932),
        ("78.90", 78.932),
    ):
        status, out = run(old, new, known=known)
        assert (status, "OUTSIDE" in out) == (1, True), (old, new)


def test_a_known_point_does_not_excuse_its_neighbours(tn, run):
    """One number for several computed ones: each exception names its own."""
    known = {("one", 1, "b"): tn.Known("48.01", 50.0, 0.01, "waits")}
    ok = 48.01
    for values, expected in (
        ({"a": ok, "b": 50.0}, 0),
        ({"a": 50.0, "b": ok}, 1),
        ({"a": 50.0, "b": 50.0}, 1),
    ):
        assert run("48.01", values, known=known)[0] == expected
    # an entry without a point excuses none of several
    known = {("one", 1): tn.Known("48.01", 50.0, 0.01, "waits")}
    assert run("48.01", (ok, 50.0), known=known)[0] == 1


def test_every_known_entry_is_needed_and_names_the_page(tn):
    """An entry goes when its number is corrected on the page."""
    page = tn.pages()
    for (name, i, *_), known in tn.KNOWN.items():
        numbers = [x for q in tn.SECTIONS[name][1] for x in tn.printed(page, q)]
        if i > len(numbers):  # implied, or a range of two numbers
            assert known.printed in ("0", "2\N{EN DASH}6")
            if known.printed != "0":
                assert numbers[:2] == [("=", "2"), ("=", "6")]
                assert not tn.compare("range", known.printed, known.computed)[1]
            continue
        kind, old = numbers[i - 1]
        assert old == known.printed
        assert not tn.compare(kind, old, known.computed)[1]


def test_a_section_compares_its_count(tn, run, monkeypatch):
    assert set(tn.COUNTS) == set(tn.SECTIONS)
    for count, expected in ((2, 0), (1, 1), (3, 1)):
        monkeypatch.setattr(tn, "COUNTS", {"one": count})
        status, out = run("48.01", (48.01, 48.01))
        assert status == expected
        assert ("one: 2 values compared, not" in out) == bool(expected)


def test_a_number_without_a_value_fails_the_run(run):
    for nothing in ({}, ()):
        status, out = run("48.01", nothing)
        assert status == 1
        assert "one 1: nothing computed: OUTSIDE" in out


def test_extremes_refuse_a_missing_value(tn):
    """min() and max() pass over a nan that is not the first."""
    assert (tn.smallest([2, 1, 3]), tn.largest(x for x in (2, 1, 3))) == (1, 3)
    for values in ([], [1.0, float("nan")], [float("inf"), 1.0]):
        for fn in (tn.finite, tn.smallest, tn.largest):
            with pytest.raises(ValueError, match="missing"):
                fn(values)


def test_crossing_needs_a_curve_through_the_value(tn):
    assert tn.crossing(1.5, [1, 2], [10, 20], [3, 5]) == [15, 4]
    for x in ([1, 1.4], [2, 1], [1, 3, 2]):
        with pytest.raises(ValueError, match="no single crossing"):
            tn.crossing(1.5, x, x)
    with pytest.raises(ValueError, match="missing"):
        tn.crossing(1.5, [1, 2], [1, float("nan")])


def test_a_rest_that_could_not_be_computed_stops_the_section(tn, monkeypatch):
    """A nan is neither above 0 nor at most 0, so it was in no list."""
    monkeypatch.setattr(tn, "params", lambda v0=-68.0, node=3, **_: (v0, node))
    values = {(-62.0, 30): float("nan")}
    monkeypatch.setattr(
        tn.two, "_leading_eigenvalue", lambda p: values.get(p, p[1] - 20.0)
    )
    with pytest.raises(ValueError, match="missing"):
        tn.unstable_rests()


def test_the_quick_run_agrees_with_the_page(tn, tmp_path):
    tn.main(["--quick", "--workers", "1", "--out-dir", str(tmp_path)])
    record = json.loads((tmp_path / "text_numbers.json").read_text())
    assert all(x["same"] for x in record["two_parameters"])


def test_what_the_text_implies_is_compared_too(tn, run):
    """KNOWN excuses the point it names, and no other that falls as much."""
    known = {("one", 2, "sine 150"): tn.Known("0", 3.2, 0.05, "waits")}
    for sine, epsg, excuse, expected in (
        (0.0, 0.04, None, 0),
        (3.2, 0.0, None, 1),
        (3.2, 0.0, known, 0),
        (3.2, 1.0, known, 1),
        (3.3, 0.0, known, 1),
        (3.2, 3.2, known, 1),
        (0.0, 3.2, known, 1),
    ):
        values = {"sine 150": np.float64(sine), "EPSG 200": epsg}
        values["count"] = np.int64(0)  # as numpy sums; saved as JSON
        implied = tn.Implied("do not move", "0", values)
        numbers = [48.01, implied, tn.Implied("a note")]
        section = {"one": (lambda numbers=numbers: numbers, ("is {nS} nS",))}
        status, _ = run("48.01", None, known=excuse, sections=section)
        assert status == expected, values


def test_what_the_text_says_at_most_is_a_bound(tn):
    """1.7% passed for "at most 0.75%" when this was a tolerance."""
    page = tn.pages()
    for name, (_, quotes) in tn.SECTIONS.items():
        for q in quotes:
            for before, kind in re.findall(r"(at most|within) \{(.+?)\}", q):
                assert kind == "<=", (name, before)
    quote = "narrows their 3% windows by at most {<=}%: about"
    ((kind, old),) = tn.printed(page, quote)
    assert tn.compare(kind, old, 0.74)[1]
    assert not tn.compare(kind, old, 1.7)[1]


def _trains(tn, monkeypatch, falls):
    """Replaces the scans: falls has (cell, stimulus, rate) -> fall [%]."""

    freqs = (100.0, 150.0, 200.0, 650.0)
    monkeypatch.setattr(tn.resonance, "SINE_FREQS", freqs)
    monkeypatch.setattr(tn.resonance, "EPSG_RATES", freqs)

    def scan(name):
        def fn(cell, workers, dur):
            i = tn.CELLS.index(cell)
            fall = [falls.get((i, name, f), 0.0) for f in freqs]
            thresholds = [1 - x / 100 * (dur > 50) for x in fall]
            return SimpleNamespace(
                freqs=freqs, thresholds=thresholds, f_best=200.0
            )

        return fn

    monkeypatch.setattr(tn.resonance, "spike_resonance_scan", scan("sine"))
    monkeypatch.setattr(tn.resonance, "epsg_resonance_scan", scan("EPSG"))


def test_train_length_reads_the_100_hz_sine(tn, monkeypatch):
    """Another point's fall must not stand for it, nor go unnoticed."""
    falls = {(1, "sine", 100.0): 0.1, (1, "sine", 150.0): 0.2}
    falls |= {(1, "EPSG", 200.0): 5.4, (0, "EPSG", 200.0): 3.0}
    _trains(tn, monkeypatch, {**falls, (0, "sine", 100.0): 6.0})
    found = tn.train_length()
    assert found[:4] == [
        {"multi sine 150 Hz": 0.0},
        {"multi sine 100 Hz": pytest.approx(6.0)},
        {"multi EPSG 100 Hz": 0.0},
        {"multi EPSG 200 Hz": pytest.approx(3.0)},
    ]
    assert found[4:6] == [pytest.approx(0.1), pytest.approx(0.2)]
    most, others, sines, epsgs = found[10:]
    assert most.values == {"other sines above it": False}
    assert others.values["two EPSG 200 Hz"] == pytest.approx(5.4)
    assert not {"two sine 100 Hz", "two sine 150 Hz"} & set(others.values)
    assert (sines.first, len(sines.values)) == (1, 4)
    assert (epsgs.first, len(epsgs.values)) == (3, 4)


@pytest.mark.parametrize(
    ("moved", "expected"),
    [
        ({}, 0),
        ({(1, "EPSG", 200.0): 3.2}, 1),  # beside the 150 Hz sine's 3%
        ({(1, "sine", 150.0): 0.0}, 1),
        ({(0, "EPSG", 200.0): 11.85}, 1),  # within the sines' range only
        ({(0, "EPSG", 200.0): 4.6}, 1),
        ({(0, "EPSG", 200.0): 1.3}, 0),
        ({(0, "EPSG", 650.0): 1.3}, 1),  # none is at 0 any more
        ({(0, "sine", 200.0): 12.6}, 1),
        ({(0, "sine", 200.0): 11.9}, 1),  # 12%, but not at 100 Hz
        ({(0, "sine", 200.0): 11.8}, 0),
        ({(0, "sine", 650.0): 1.3}, 1),
    ],
)
def test_a_second_train_that_falls_fails_the_run(
    tn, tmp_path, monkeypatch, moved, expected
):
    falls = dict.fromkeys(
        [(0, n, f) for n in ("sine", "EPSG") for f in (150.0, 200.0)], 4.0
    )
    falls |= {(0, "EPSG", 100.0): 4.0}
    falls |= {(0, "sine", 100.0): 11.85, (1, "sine", 100.0): 5.4}
    falls |= {(1, "sine", 150.0): 3.2, **moved}
    _trains(tn, monkeypatch, falls)
    # the minima are the 7th to 10th numbers; only the falls are faked here
    real = tn.train_length

    def section():
        found = list(real())
        return [*found[:6], 428.0, 424.0, 427.0, 424.0, *found[10:]]

    quotes = tn.SECTIONS["train_length"][1]
    monkeypatch.setitem(tn.SECTIONS, "train_length", (section, quotes))
    monkeypatch.setitem(tn.COUNTS, "train_length", 25)
    args = ["--only", "train_length", "--workers", "1"]
    if expected:
        with pytest.raises(SystemExit, match="1"):
            tn.main([*args, "--out-dir", str(tmp_path)])
    else:
        tn.main([*args, "--out-dir", str(tmp_path)])


@pytest.mark.parametrize(
    ("words", "other"),
    [
        ("none at 40 or 80 mV", "5 points at 40 or 80 mV"),
        ("none with the first or", "2 points with the first or"),
        ("none: no spike here", "0.6 points: one spike here"),
        ("none with the floor", "3 points with the floor"),
        ("is there in every noise seed", "is there in two noise seeds"),
    ],
)
def test_what_the_page_says_in_words_is_read_from_it(tn, words, other):
    page = " ".join(tn.pages().split())
    (quote,) = [q for q in tn.SECTIONS["detector_choices"][1] if words in q]
    assert tn.printed(page, quote) == []
    for broken in (page.replace(words, other), page + quote):
        with pytest.raises(ValueError, match="times on the page"):
            tn.printed(broken, quote)


def test_every_coarse_rate_is_compared(tn):
    """A rate that one scan lacked was left out, and nothing said so."""
    nan = float("nan")

    def scan(freqs, thresholds=None):
        return SimpleNamespace(
            freqs=freqs, thresholds=thresholds or [2.0] * len(freqs)
        )

    coarse = (100.0, 150.0)
    good = scan([100.0, 110.0, 150.0])
    half = scan([100.0, 120.0, 150.0], [1.0, 2.0, 2.0])
    assert tn.falls(good, half, coarse) == {100.0: 50.0, 150.0: 0.0}
    for bad in (
        scan([100.0, 110.0]),
        scan([100.0, 100.0, 150.0]),
        scan([100.0, 150.0], [2.0, nan]),
        scan([100.0, 110.0, 150.0], [2.0, nan, 2.0]),
    ):
        for pair in ((good, bad), (bad, good)):
            with pytest.raises(ValueError, match=r"coarse rate|missing"):
                tn.falls(*pair, coarse)


def test_a_statement_without_a_value_fails_the_run(tn, run):
    for extra, expected in (
        (tn.Implied("a note"), 0),
        (tn.Implied("none moves", "0", {}), 1),
        (tn.Between(1, {}), 1),
    ):
        numbers = [48.01, 48.01, extra]
        quote = "a {nS}\u2013{nS} nS"
        section = {"one": (lambda numbers=numbers: numbers, (quote,))}
        status, out = run("a 48.01\u201348.01", None, sections=section)
        assert status == expected
        assert ("one 3: nothing computed: OUTSIDE" in out) == bool(expected)


@pytest.mark.parametrize("factor", [1.04, 2.0])
def test_a_missing_ais_rise_stops_the_section(tn, monkeypatch, factor):
    """At 1.04x and at 2x min() and max() passed over it."""
    cell = tn.CELLS[0]
    pair, rises, threshold = tn.pair, tn.ais_rises, tn.threshold
    wanted = threshold(cell)  # one search; the guard below asks again
    monkeypatch.setattr(tn, "threshold", lambda *args, **kw: wanted)
    amps = []

    def noted(which, amp):
        amps.append(amp)
        return pair(which, amp)

    def without(t, x, spikes):
        found = rises(t, x, spikes)
        missing = amps[-1] == pytest.approx(factor * wanted)
        return [float("nan")] * len(found) if missing else found

    monkeypatch.setattr(tn, "pair", noted)
    monkeypatch.setattr(tn, "ais_rises", without)
    with pytest.raises(ValueError, match="a value is missing"):
        tn.initiation_sites()
    assert amps[-1] == pytest.approx(factor * wanted)  # and it stopped there


def test_the_words_belong_to_their_row(tn):
    """Two rows of the table that swap their last cells."""
    page = " ".join(tn.pages().split())
    cells = [
        "none at 40 or 80 mV |",
        "none with the first or the nearest |",
        "none: no spike here meets it |",
        "none with the floor on the sampled height |",
    ]
    quotes = tn.SECTIONS["detector_choices"][1]
    for a, b in zip(cells, cells[1:] + cells[:1], strict=True):
        assert page.count(a) == 1
        broken = page.replace(a, "#").replace(b, a).replace("#", b)
        for cell in (a, b):
            (quote,) = [q for q in quotes if cell in q]
            assert tn.printed(page, quote) == []
            with pytest.raises(ValueError, match="0 times on the page"):
                tn.printed(broken, quote)


def test_a_range_holds_each_value_by_itself(tn, run):
    section = {
        "one": (lambda: [2, 6, tn.Between(1, at)], ("a {=}\u2013{=} nS",))
    }
    for x, expected in ((2, 0), (6.4, 0), (1.6, 0), (6.6, 1), (1.4, 1)):
        at = {"a": 2.0, "b": x, "c": 6.0}
        status, out = run("a 2\u20136", None, sections=section)
        assert status == expected
        assert ("one 3 b [range]: 2\u20136 -> " in out) == bool(expected)
    at = {"a": float("nan")}
    assert run("a 2\u20136", None, sections=section)[0] == 1


@pytest.mark.parametrize(
    ("widths", "expected"),
    [
        ({}, {"multi": False, "two": False}),
        ({1: 1.1}, {"multi": False, "two": True}),  # 10% wider
        ({0: 1.1}, {"multi": True, "two": False}),
    ],
)
def test_one_models_window_does_not_hide_the_others(
    tn, monkeypatch, widths, expected
):
    """At 50% of the height both windows narrow; only the larger fall was
    compared."""

    def window(cell, margin=0.03, criterion=10.0, **_):
        half = criterion == tn.HALF
        i = tn.CELLS.index(cell) if cell in tn.CELLS else 2
        return 200.0 * (widths.get(i, 0.995) if half else 1.0)

    monkeypatch.setattr(tn, "window", window)
    monkeypatch.setattr(tn, "threshold", lambda *_, **kw: 48.0)
    monkeypatch.setattr(tn.somatic, "rheobase_current", lambda *_, **kw: 3800.0)
    *numbers, implied = tn.relative_criteria()
    assert implied.values == expected
    (narrowing,) = [x for x in numbers if isinstance(x, dict)]
    assert set(narrowing) == {"multi", "two"}


def test_a_rise_no_faster_than_the_somas_is_not_the_ais_s(tn):
    """The page's rule: at 1.02x the AIS follows the soma, and at 1.05x only
    its second compartment fires."""
    cell = tn.CELLS[0]
    amp = tn.threshold(cell)  # one search, not four
    late = []
    for factor in (1.02, 1.05):
        run = tn.pair(cell, factor * amp)
        spikes = tn.initiation.spike_sites(*run)
        (ais,) = tn.ais_rises(*run, spikes)
        late.append(1e3 * (ais - spikes[0].times[4]))
        assert np.isfinite(spikes[0].times[2])
    assert np.isnan(late[0])
    assert late[1] == pytest.approx(2.65, abs=0.05)


def test_a_share_that_moves_by_less_than_a_percent_moves(tn):
    assert not tn.moved((165, 6, 0), (165, 6, 0))
    assert not tn.moved((165, 6, 3), (330, 12, 6))
    for other in ((164, 6, 0), (165, 7, 0), (165, 6, 1)):
        assert tn.moved((165, 6, 0), other)
    with pytest.raises(ValueError, match="no spikes"):
        tn.moved((165, 6, 0), (0, 0, 0))


def test_a_reading_that_moves_one_share_fails_the_run(tn, run):
    share = {"a": False, "b": tn.moved((165, 6, 0), (164, 6, 0))}
    implied = tn.Implied("no share moves", "0", share)
    section = {"one": (lambda: [48.01, implied], ("is {nS} nS",))}
    status, out = run("48.01", None, sections=section)
    assert status == 1
    assert "one 2 b [=]: 0 -> 1: OUTSIDE" in out


def test_the_soma_voltage_is_read_where_the_step_starts(tn, monkeypatch):
    """The default membrane is at -68.13 mV at 5 ms, -68.08 at 200, -68.04."""
    asked = []

    def run(cell, kind, start, length, amp, end):
        asked.append((start, end))
        t = np.array([0.0, 4.0, 6.0, 100.0, end])
        x = np.zeros((5, 45))
        x[:, 0] = [-68.2, -68.14, -68.12, -68.08, -68.04]
        return t, x

    fake = SimpleNamespace(rin_steady=1.0, rin_peak=2.0)
    monkeypatch.setattr(tn.checked, "run", run)
    monkeypatch.setattr(tn.measure, "passive_response", lambda *a, **k: fake)
    monkeypatch.setattr(tn.somatic, "rheobase_current", lambda cell: 0.0)
    values = tn.cell_values()
    assert asked == [(5.0, 200.0)]
    assert values[6] == pytest.approx(-68.13)
    assert tn.compare("=", "-68.13", values[6])[1]
    assert not tn.compare("=", "-68.08", values[6])[1]


def test_the_goldwyn_window_at_rtol_1e_10_is_searched_finely(tn, monkeypatch):
    """167.42 µs at the default search tolerance, 167.22 at 1e-6 (#28)."""
    calls = []

    def window(cell, *_, **kw):
        calls.append((cell.tol, kw))
        return 1.0

    fake = SimpleNamespace(rin_peak=1.0, tau=1.0)
    monkeypatch.setattr(tn, "window", window)
    monkeypatch.setattr(tn.measure, "passive_response", lambda *a, **k: fake)
    monkeypatch.setattr(tn.somatic, "rheobase_current", lambda cell: 0.0)
    tn.native_digits()
    assert tn.FINE_SEARCH == {"rel_tol": 1e-6, "delay_tol": 1e-6}
    assert [kw for tol, kw in calls if tol == 1e-10] == [tn.FINE_SEARCH]
    assert all("rel_tol" not in kw for tol, kw in calls if tol != 1e-10)


# A printed number changed by 3 units of its last digit must fail, unless a
# tolerance that P3 documents is wider. Then it must fail beyond that tolerance,
# and the number is named here with its row. P3 is in
# https://github.com/JJBalisan/msoaxon/blob/v2.0.0rc1/docs/design/rust-port.md
P3 = {
    "nS": "P3c: coincident thresholds, relative 2e-4",
    "pA": "P3a, P3b: rheobases, relative 2e-4",
    "us": "P3d: 3% windows, absolute 0.5 us",
    "MOhm": "P3f: passive_step, relative 1e-3",
    "mV": "P3e: somatic spike amplitudes, absolute 0.06 mV",
    "Hz": "P9: resonance frequencies, absolute 2 Hz",
    "train Hz": "P9: the EPSG-train minimum, absolute 6 Hz (JJ, 9 Dec)",
}
EXCEPTIONS: dict[tuple[str, int], str] = {
    ("train_length", 9): P3["train Hz"] + " (minimum of the EPSG train, 50 ms)",
    ("train_length", 10): P3["train Hz"]
    + " (minimum of the EPSG train, 500 ms)",
    ("cell_values", 2): P3["MOhm"] + " (passive_step at rtol 1e-11)",
    **{
        ("native_digits", i): P3["us"] + " (window, printed to 0.01-0.1)"
        for i in (1, 2, 3, 4)
    },
    ("native_digits", 5): P3["pA"] + " (GOLDWYN_2019's rheobase)",
    ("native_digits", 6): P3["MOhm"] + " (passive_step's peak, 1e-8)",
    ("native_digits", 7): P3["MOhm"] + " (passive_step's peak, 1e-10)",
    **{
        ("axonal_na", i): P3["nS"]
        + " (a threshold, or the gNa2 calibrated to one)"
        for i in (1, 3, 5, 7, 21, 23)
    },
    ("axonal_na", 22): P3["pA"] + " (GOLDWYN_2019's rheobase)",
    ("axonal_na", 24): P3["pA"] + " (the rheobase with gKHT)",
    **{
        ("relative_criteria", i): P3["us"] + " (a window, to 0.01-0.1)"
        for i in (2, 3, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15)
    },
}
FIXTURE = REPO / "tests" / "text_numbers_computed.json"
STORE = (
    "uv run python scripts/text_numbers.py "
    "--store tests/text_numbers_computed.json"
)
# the cheap sections (about 12 s together) are computed again in every run;
# these take longer (4 s to 3 minutes each) and are slow tests
SLOW_TO_COMPUTE = {
    "deprived_ais",
    "rest_at_58",
    "hillock",
    "initiation_sites",
    "somatic_range",
    "resonance_text",
    "impedance_settings",
    "detectors",
    "pair_spikes",
    "detector_choices",
    "myoga_60",
}
# these take minutes (`--only` in the script): their numbers are stored and
# changed in the page here like the others', but computed again only with this
# variable set: by hand, or by nightly.yml's text-numbers-full job
BY_HAND = {"train_length", "random_sweep"}
FULL = "MSOAXON_TEXT_NUMBERS_FULL"


def _stored(tn):
    """The values the sections computed, stored by a run of the script."""
    stored = json.loads(FIXTURE.read_text())
    out = {}
    for name, rows in stored.items():
        values = {}
        for row in rows:
            values.setdefault(row["number"], {})[row["point"]] = row
        out[name] = [values[k] for k in sorted(values)]
    return out


def _results(tn, page):
    """name -> what compute() has: the values of the printed numbers, then
    the extras (what the text implies, and the ranges), as the run had them."""
    out = {}
    for name, numbers in _stored(tn).items():
        slots = len(tn.shown_numbers(page, name))
        new = [
            {p: r["computed"] for p, r in v.items()} for v in numbers[:slots]
        ]
        extra = []
        for rows in numbers[slots:]:
            found = {p: r["computed"] for p, r in rows.items()}
            row = next(iter(rows.values()))
            if row["kind"] == "range":
                extra.append(tn.Between(row["first"], found))
            else:
                extra.append(tn.Implied("", row["printed"], found))
        out[name] = new, extra
    return out


def _slots(tn, page, name):
    """(number from 1, kind, printed, start, end) of a section's numbers."""
    i, found = 0, []
    for quote in tn.SECTIONS[name][1]:
        match = re.search(tn.pattern(quote), page)
        for slot, kind in enumerate(tn.SLOT.findall(quote), 1):
            i += 1
            old = match.group(slot).replace("\N{MINUS SIGN}", "-")
            found.append((i, kind, old, *match.span(slot)))
    return found


def _outside(tn, page, name, results):
    """The numbers of a section that the comparison finds outside."""
    shown = {name: tn.shown_numbers(page, name)}
    record, bad = tn.judge(shown, {name: results[name]})
    numbers = {x["number"] for x in record[name] if x.get("outside")}
    return numbers, bad


def _with(page, slot, text):
    """The page with `text` where the slot's number is."""
    return page[: slot[3]] + text + page[slot[4] :]


# a window moves by up to 0.3 us between platforms ("The BDF integrator in
# Rust"), which is 0.2 points of the 0.5% windows' change against another
PLATFORM = {"% us": 0.3}
# (section, number) of the numbers that are a solver's own error, each the
# largest difference between two solvers over a set of runs. Number 4 is the
# largest over the 364 of the 400 runs that start from a stable rest. Another
# computer's rounding moves the steps, and the error with them. The page's
# bound is still checked.
SOLVER_ERRORS = {("random_sweep", 4)}
# the same, where the error is so small that it is mostly rounding: number 6
# is the largest over the 2 runs that went past the tolerance and were run
# again at 1e-12. It is 0.036 on Windows and 0.019 on GitHub's Linux
# machines, so only the page's "under 0.1" can be checked.
ONLY_BELOW = {("random_sweep", 6)}


def _close(tn, row, new, name=""):
    """Whether a value computed again is the stored one, as far as a platform
    and a solver can move it: the kind's tolerance, or half a percent; for a
    number in % or points (a difference of two computed quantities), also
    tn.DIFFERENCE_ALLOWANCE points; for the unstable rest, either outcome."""
    kind, old = row["kind"], row["computed"]
    if (name, row.get("number")) in ONLY_BELOW:
        return 0 < new < float(row["printed"])
    if kind == "unstable" and abs(new - tn.UNSTABLE_REST) <= tn.ON_THE_REST:
        return True  # the other outcome: still on the rest; else as "="
    relative, absolute = tn.KINDS.get(kind, (0.0, 0.0))
    absolute = max(absolute, PLATFORM.get(kind, 0.0))
    if row.get("difference"):
        absolute = max(absolute, tn.DIFFERENCE_ALLOWANCE)
    share = 5e-2 if (name, row.get("number")) in SOLVER_ERRORS else 5e-3
    limit = max(relative * abs(old), absolute, share * abs(old)) + 1e-9
    return abs(new - old) <= limit


def test_the_stored_values_are_those_of_the_sections(tn):
    """A section added, taken out or changed in its count needs a new file."""
    page = tn.pages()
    stored = _stored(tn)
    assert set(stored) == set(tn.SECTIONS), STORE
    for name, numbers in stored.items():
        shown = tn.shown_numbers(page, name)
        assert len(numbers) >= len(shown), (name, STORE)
        assert sum(map(len, numbers)) == tn.COUNTS[name], (name, STORE)
        for row, (kind, _) in zip(numbers, shown, strict=False):
            assert {r["kind"] for r in row.values()} == {kind}, (name, STORE)


def _recompute(tn, name):
    """Compares a section, computed now, with the stored values."""
    stored = _stored(tn)[name]
    computed = tn.compute(name)
    new, extra = computed
    every = new + [tn.by_point(x.values) for x in extra if x.values is not None]
    assert len(every) == len(stored), (name, STORE)
    wrong = []
    for i, (now, rows) in enumerate(zip(every, stored, strict=True), 1):
        if set(now) != set(rows):
            wrong.append((name, i, "points", sorted(now), sorted(rows)))
            continue
        for point, row in rows.items():
            if not _close(tn, row, now[point], name):
                wrong.append((name, i, point, row["computed"], now[point]))
    assert not wrong, f"stored values are stale; run {STORE}: {wrong}"
    # and what was computed now must be what the page prints: a stored value
    # that moves with the code is not a pass
    page = tn.pages()
    shown = {name: tn.shown_numbers(page, name)}
    record, bad = tn.judge(shown, {name: computed})
    outside = [x for x in record[name] if x.get("outside")]
    assert not bad, f"outside the page's numbers: {outside}"


LIVE = (
    "cell_values",
    "deprived_ais",
    "native_digits",
    "unstable_rests",
    "two_parameters",
    "axonal_na",
    "coupling",
    "spike_criterion",
    "relative_criteria",
    "rest_at_58",
    "initiation_sites",
    "epsp_half_width",
    "somatic_range",
    "resonance_text",
    "impedance_settings",
    "jing",
    "hillock",
    "detectors",
    "pair_spikes",
    "detector_choices",
    "train_length",
    "random_sweep",
    "franken_protocol",
    "myoga_60",
    "event_start",
)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            n,
            marks=[
                *([pytest.mark.slow] if n in SLOW_TO_COMPUTE | BY_HAND else []),
                *(
                    [
                        pytest.mark.skipif(
                            os.environ.get(FULL) != "1",
                            reason=f"minutes: by hand, with {FULL}=1",
                        )
                    ]
                    if n in BY_HAND
                    else []
                ),
            ],
        )
        for n in LIVE
    ],
)
def test_the_stored_values_are_what_the_code_computes(tn, name):
    """So that a change to a section cannot leave the file behind."""
    _recompute(tn, name)


def test_every_section_has_a_live_comparison(tn):
    assert set(LIVE) == set(tn.SECTIONS)


def test_a_wrong_number_on_the_page_fails_the_comparison(tn, capsys):
    """Each checked number is changed alone; the stored values are kept.

    The failure must be at the number that was changed, and nothing may be
    outside before. So this shows that the script notices a wrong number, for
    every one of them, and not that something else already fails.
    """
    page = " ".join(tn.pages().split())
    results = _results(tn, page)
    survived, excused = [], {}
    for name in results:
        before, _ = _outside(tn, page, name, results)
        assert not before, (name, before)  # nothing is outside to begin with
        for listed in _slots(tn, page, name):
            slot = listed
            i, kind, old, *_ = slot
            base = page
            digits = len(old.partition(".")[2])
            unit = 10.0**-digits
            if kind in ("<", "<="):  # tighter: a looser one is not noticed
                value = min(results[name][0][i - 1].values()) - 3 * unit
            else:
                value = float(old) + 3 * unit
            text = f"{value:.{digits}f}"
            if i in _outside(tn, _with(base, slot, text), name, results)[0]:
                continue
            limit = max(tn.KINDS[kind][0] * abs(float(old)), tn.KINDS[kind][1])
            beyond = f"{float(old) + limit + 3 * unit:.{digits}f}"
            excused[name, i] = P3.get(kind)
            if (
                i
                not in _outside(tn, _with(base, slot, beyond), name, results)[0]
            ):
                survived.append((name, i, kind, old, beyond))
    capsys.readouterr()
    assert not survived, survived
    assert set(excused) == set(EXCEPTIONS)
    assert all(EXCEPTIONS[k].startswith(v) for k, v in excused.items())


def test_a_doubled_tauw_reaches_the_numpy_and_the_native_gates(tn):
    """The page's 260 Hz: tau_w x2, in exact mode and in the extension."""
    v = np.array([-70.0, -60.0, -40.0])
    plain = tn.constants.tauw(v)
    gating = tn._fast._gating()
    with tn.doubled_tauw():
        assert np.array_equal(tn.constants.tauw(v), 2 * plain)
        doubled = tn._fast._gating()
        assert doubled["tauw_num"] == 2 * gating["tauw_num"]
        assert doubled["tauw_c"] == 2 * gating["tauw_c"]
        assert doubled["tauz_num"] == gating["tauz_num"]
    assert np.array_equal(tn.constants.tauw(v), plain)
    assert tn._fast._gating() == gating
    with pytest.raises(RuntimeError), tn.doubled_tauw():
        raise RuntimeError
    assert np.array_equal(tn.constants.tauw(v), plain)


def test_a_percent_change_of_windows_is_compared_to_its_digits(tn):
    """0.7-0.8% printed passed 0.2-0.3% when 0.5 points were allowed."""
    assert tn.KINDS["% us"] == (0.0, 0.0)
    assert tn.compare("% us", "0.8", 0.78)[1]
    for new in (0.2, 0.3, 0.5, 1.0):
        assert not tn.compare("% us", "0.8", new)[1]


def test_the_ties_row_of_the_detector_table_is_checked(tn, run):
    """ "no tie in time occurred" has quotes and values: a tie fails the run."""
    quotes = tn.SECTIONS["detector_choices"][1]
    assert any(q.startswith("| Ties | the earliest peak") for q in quotes)
    for tied, expected in ((0, 0), (1, 1)):
        implied = tn.Implied("no tie", "0", {"a, gE 1": tied})
        section = {"one": (lambda i=implied: [48.01, i], ("is {nS} nS",))}
        status, out = run("48.01", None, sections=section)
        assert status == expected
        assert ("one 2 a, gE 1 [=]: 0 -> 1: OUTSIDE" in out) == bool(expected)


def _row(kind, computed, **more):
    return {"kind": kind, "computed": computed, **more}


def test_the_unstable_rest_has_exactly_two_outcomes(tn):
    """-58 mV (the rest, which a platform may not leave) or the page's value."""
    printed = tn.UNSTABLE_PRINTED
    for new in (-58.0, -58.009, -57.991, -71.667, -71.7, -71.74):
        assert tn.compare("unstable", printed, new)[1], new
    for new in (-57.9, -58.02, -71.9, -71.4, -99.99, -45.0):  # page: strict
        assert not tn.compare("unstable", printed, new)[1], new
    row = _row("unstable", -71.667)
    for new in (-58.0, -58.005, -71.667, -71.68, -71.74):  # prints -71.7
        assert _close(tn, row, new), new
    for new in (-57.9, -65.0, -72.1, -71.2, -99.99):  # beyond half a percent
        assert not _close(tn, row, new), new


def test_a_changed_unstable_value_fails_whatever_the_run_does(tn):
    """No printed value but the page's passes: not with the run on the rest
    (-58.0 printed would be the run's own), nor with the fallen one."""
    for printed in ("-58.0", "-71.4", "-72.0", "-58.5", "-70.0", "-71.6"):
        for computed in (-71.667, -58.0, -58.005):
            assert tn.compare("unstable", printed, computed) == (
                False,
                False,
            ), (
                printed,
                computed,
            )
    assert tn.compare("unstable", tn.UNSTABLE_PRINTED, -71.667)[1]
    assert tn.compare("unstable", tn.UNSTABLE_PRINTED, -58.0)[1]


def test_the_differences_are_listed_by_section_and_each_exists(tn):
    """Each listed number is in the section, which computes it by percent();
    the counts, ratios and bounds that merely look like percentages are not."""
    page = tn.pages()
    for name, numbers in tn.DIFFERENCES.items():
        assert name in tn.SECTIONS, name
        shown = tn.shown_numbers(page, name)
        assert max(numbers) <= len(shown), (name, numbers, len(shown))
        assert len(set(numbers)) == len(numbers), name
        function = tn.SECTIONS[name][0]
        source = inspect.getsource(
            function
        )  # falls() is percent() of two scans
        assert "percent(" in source or "falls(" in source, name
    for name, number in (
        ("two_parameters", 1),  # 100 * KHT_FRAC: a share, not a difference
        ("initiation_sites", 10),  # 30 of 80
        ("detector_choices", 5),  # points between two counts
        ("axonal_na", 10),  # a bound 50 times smaller than the allowance
        ("rest_at_58", 2),  # 10 * (the rest's offset)
    ):
        assert number not in tn.DIFFERENCES.get(name, ()), (name, number)
    # and the stored file flags exactly these (and the extras that are)
    for name, rows in _stored(tn).items():
        slots = len(tn.shown_numbers(page, name))
        for number, group in rows_by_number(rows):
            flagged = {bool(r.get("difference")) for r in group.values()}
            if number <= slots:
                assert flagged == {number in tn.DIFFERENCES.get(name, ())}, (
                    name,
                    number,
                )
            assert len(flagged) == 1, (name, number)


def rows_by_number(stored):
    """The stored rows of a section, as (number, [rows]) from 1."""
    return list(enumerate(stored, 1))


def test_a_difference_has_an_absolute_allowance_and_one_percent_is_caught(tn):
    """A difference of two computed quantities moves by the solver's noise
    in absolute terms; an error of 1% in what it is made of moves it by
    about a point, and fails."""
    row = _row("=", 0.85389, difference=True)
    for new in (0.89635, 0.85389 + 0.04, 0.85389 - 0.04):
        assert _close(tn, row, new), new
    for new in (0.85389 + 0.11, 0.85389 - 0.11, 0.85389 + 1.0):
        assert not _close(tn, row, new), new
    # without the flag the same noise is not allowed (the present rule)
    assert not _close(tn, _row("=", 0.85389), 0.89635)
    # 1% of a 100 -> 101 quantity: the percent change moves by 1 point
    assert abs(tn.percent(101.0 * 1.01, 100.0) - tn.percent(101.0, 100.0)) > 0.9
    assert not _close(tn, row, 0.85389 + 1.0)


def test_a_number_that_is_no_difference_has_no_allowance(tn):
    """two_parameters 1 (a share: 0.459207 -> 0.463799 is a 1% error) fails."""
    row = _stored(tn)["two_parameters"][0][""]
    assert not row.get("difference")
    assert not _close(tn, row, row["computed"] * 1.01)


def test_a_one_percent_error_in_a_compared_quantity_fails_the_recompute(
    tn, monkeypatch
):
    """The allowance on a difference is 0.1 points; 1% of what it is made of
    moves the difference by about a point, and the stored values catch it."""
    real = tn.percent
    monkeypatch.setattr(tn, "percent", lambda new, old: real(new * 1.01, old))
    with pytest.raises(AssertionError, match="stale|outside"):
        _recompute(tn, "relative_criteria")


@pytest.mark.slow
def test_a_tau_w_off_by_5_percent_fails_the_resonance_text(tn):
    """With tau_w 5% off, 250 and 260 Hz (determined to 0.3 Hz) move out."""
    with tn.doubled_tauw(1.05), pytest.raises(AssertionError, match="stale"):
        _recompute(tn, "resonance_text")


def test_without_the_pages_it_says_what_it_needs(tn, monkeypatch, tmp_path):
    """The source package has the script, and no docs/."""

    def runs(*_):
        raise AssertionError("computed the sections first")

    folder = tmp_path / "scripts"
    folder.mkdir()
    shutil.copy(tn.REPO / "scripts" / "manual.py", folder)
    monkeypatch.setattr(tn, "REPO", tmp_path)
    monkeypatch.setattr(tn.msoaxon, "map_tasks", runs)
    with pytest.raises(SystemExit, match="needs a checkout of the repository"):
        tn.main(["--quick", "--out-dir", str(tmp_path / "out")])


def test_only_a_solvers_own_error_may_move_by_more_than_half_a_percent(tn):
    rows = {
        r["number"]: r for (r,) in map(dict.values, _stored(tn)["random_sweep"])
    }
    row = rows[4]
    assert _close(tn, row, row["computed"] * 1.04, "random_sweep")
    assert not _close(tn, row, row["computed"] * 1.06, "random_sweep")
    for row in (rows[4], rows[6]):
        assert not _close(tn, row, row["computed"] * 1.04, "another section")
    for new, well in ((0.019, True), (0.0999, True), (0.1, False), (0, False)):
        assert _close(tn, rows[6], new, "random_sweep") is well  # 0.019: Linux
    assert not _close(tn, rows[3], 363.0 - 2, "random_sweep")  # a count


# --- the comparisons of #436 -------------------------------------------------


def test_a_rise_has_the_published_tables_tolerance(tn, load_script):
    """A threshold less another: 0.01 nS, as check_published.py holds it."""
    check = load_script("check_published")
    assert tn.KINDS["rise nS"] == check.TOLERANCES["rise"] == (0.0, 0.01)
    # +15.8 holds from 15.74 to 15.86: the 0.01 and half a digit
    assert tn.compare("rise nS", "15.8", 15.859) == (False, True)
    assert tn.compare("rise nS", "15.8", 15.861) == (False, False)
    assert tn.compare("rise nS", "15.8", 15.739) == (False, False)
    # as "nS" it would hold to 2e-4 of 15.8 only, tighter than its terms
    assert tn.compare("nS", "15.8", 15.855) == (False, False)


# What a computer may move, and what the page leaves for it. A threshold is
# searched to 1e-6 here, and "The BDF integrator in Rust" gives 4e-4 of a
# quantity between platforms at most (ARM Linux, in the fourth digit: see
# DIFFERENCE_ALLOWANCE in the script), so 0.04 nS near 96 nS would be the
# worst case for a rise if its two thresholds moved apart, and they move
# together; a window moves by up to 0.3 us.
ROOM_436 = {"rise nS": 0.015, "nS": 0.004, "us": 0.4, "=": 0.0}


@pytest.mark.parametrize("name", ["franken_protocol", "myoga_60"])
def test_the_436_numbers_leave_room_for_another_platform(tn, name):
    """Each stored value is further inside its tolerance than ROOM_436.

    For "=" (a ratio or a share that must print the same) the room is to
    the next rounding step instead: 1% of the value at least.
    """
    for row in _stored(tn)[name]:
        ((_, x),) = row.items()
        kind, old, new = x["kind"], x["printed"], x["computed"]
        digits = len(old.partition(".")[2])
        half = 0.5 * 10**-digits
        if kind == "=":
            room = half - abs(new - float(old))
            assert room >= 0.01 * abs(new), (name, x)
            continue
        relative, absolute = tn.KINDS[kind]
        limit = max(relative * abs(float(old)), absolute) + half
        room = limit - abs(new - float(old))
        assert room >= ROOM_436[kind], (name, x["number"], room)


def test_the_436_sections_run_the_scripts_own_code(tn, monkeypatch):
    """The stored numbers come from the functions that make the tables."""
    calls = []
    real = tn.script

    def script(name):
        calls.append(name)
        return real(name)

    monkeypatch.setattr(tn, "script", script)
    new, extra = tn.compute("franken_protocol")
    assert calls == ["franken_prepulse"] and not extra
    assert len(new) == tn.COUNTS["franken_protocol"] == 17
    rises = [x[""] for x in new[:4]]
    # about twice Franken et al's 7.2 and 6.6 nS, in both models
    assert all(15 < x < 16.5 for x in rises)
    assert new[4][""] == pytest.approx(rises[0] / 7.2)
    assert new[5][""] == pytest.approx(rises[1] / 6.6)


def test_the_threshold_beside_the_fitted_frequency_is_run_there():
    # The page gives the fitted frequency to one decimal, 437.5 Hz, and the
    # current a run at it needs. A run at 437.5 Hz itself needs 0.1 pA less,
    # so the sentence has to say which of the two it ran: this computes the
    # one at the fit, with the unrounded r.f_best. A printed digit may differ
    # by one on another platform, as the page says, so each number is held to
    # one unit of its last digit. The run at the fit is given in whole pA: it
    # is 3469.24 pA on Windows and 3469.10 on Linux, as far apart as the runs
    # at 437.5 Hz and at the fit are on Windows. So the numbers alone cannot
    # tell those two runs apart: the sentence must name r.f_best, and the run
    # is made there.
    page = (REPO / "docs" / "spike-and-resonance.md").read_text("utf-8")
    said = re.search(
        r"the sine scan gives ([\d.]+) Hz and ([\d.]+) pA, the run at "
        r"([\d.]+) Hz; a run at the unrounded fitted frequency "
        r"\(`r\.f_best`\) needs about (\d+) pA\.",
        " ".join(page.split()),
    )
    assert said, "the sentence on the sine scan of Two() has changed"
    f_page, best_page, at_page, needs_page = map(float, said.groups())
    cell = msoaxon.Two()
    kw = {"dur": 20, "rel_tol": 1e-2}
    r = resonance.spike_resonance_scan(
        cell, freqs=(300, 400, 500), n_fine=3, workers=1, **kw
    )
    assert r.f_best == pytest.approx(f_page, abs=0.1)
    assert f"{r.f_best:.1f}" == f"{f_page:.1f}"
    assert r.f_best != f_page  # the fit is no round number
    assert r.threshold == pytest.approx(best_page, abs=0.1)
    assert r.freqs[r.thresholds.index(r.threshold)] == at_page
    needs = resonance.sine_threshold_current(cell, r.f_best, **kw)
    assert needs == pytest.approx(needs_page, abs=1)
    assert f"{needs:.1f}" != f"{best_page:.1f}"
