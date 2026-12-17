"""scripts/text_numbers.py: its quotes are on the page, and it compares (#28).

No workflow computes every section: run the script for that. Here only the
cheapest one is computed.
"""

import importlib.util
import json
import pathlib
import re
from types import SimpleNamespace

import numpy as np
import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]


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
    page = (REPO / "PYTHON.md").read_text(encoding="utf-8")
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
    page = " ".join((REPO / "PYTHON.md").read_text(encoding="utf-8").split())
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

    def go(old, new, kind="nS", known=None, args=(), native=(), sections=None):
        (tmp_path / "PYTHON.md").write_text(f"It is {old} nS.", "utf-8")
        monkeypatch.setattr(tn, "REPO", tmp_path)
        section = {"one": (lambda: [new], (f"is {{{kind}}} nS",))}
        monkeypatch.setattr(tn, "SECTIONS", sections or section)
        monkeypatch.setattr(tn, "KNOWN", known or {})
        monkeypatch.setattr(tn, "NATIVE_ONLY", set(native))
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


def test_a_known_number_passes_with_its_own_values_only(tn, run):
    known = {("one", 1): tn.Known("78.91", 78.932, 0.016, "waits")}
    assert run("78.91", 78.94, known=known) == (
        0,
        "one 1 [nS]: 78.91 -> 78.94: waits\n"
        f"1 numbers, 0 outside (mode={tn._fast.effective(None)})\n",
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
    page = (REPO / "PYTHON.md").read_text(encoding="utf-8")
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


def test_native_only_sections_are_skipped_by_name_in_exact_mode(
    run, monkeypatch
):
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    quote = ("is {nS} nS",)
    both = {"one": (lambda: [99.0], quote), "two": (lambda: [48.01], quote)}
    exact = ["--mode", "exact"]
    status, out = run("48.01", None, args=exact, native=["one"], sections=both)
    assert status == 0
    assert "skipped, about native mode only: one" in out
    assert "1 numbers, 0 outside" in out
    assert run("48.01", 99.0, args=exact)[0] == 1
    # a run that skips all it has compared nothing
    status, out = run("48.01", 48.01, args=exact, native=["one"])
    assert status == 1
    assert "nothing was compared" in out


@pytest.mark.parametrize("mode", ["exact", "fast"])
def test_a_section_the_mode_cannot_run_is_refused_by_name(tn, mode, capsys):
    """It was skipped, and the run ended with 0 numbers and exit 0."""
    for names in (["native_digits"], ["cell_values", "unstable_rests"]):
        with pytest.raises(SystemExit, match="2"):
            tn.main(["--mode", mode, "--only", *names])
        assert "native mode only" in capsys.readouterr().err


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
        tn.two, "_leading_eigenvalue", lambda p, _: values.get(p, p[1] - 20.0)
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
    page = (REPO / "PYTHON.md").read_text(encoding="utf-8")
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
    falls = {(1, "sine", 100.0): 0.1, (1, "EPSG", 200.0): 5.4}
    _trains(tn, monkeypatch, {**falls, (0, "sine", 100.0): 6.0})
    least, most, at_100, *_, others, _ = tn.train_length()
    assert least == {"multi sine 150 Hz": 0.0}
    assert most == {"multi sine 100 Hz": pytest.approx(6.0)}
    assert at_100 == pytest.approx(0.1)
    assert others.values["two EPSG 200 Hz"] == pytest.approx(5.4)
    assert "two sine 100 Hz" not in others.values


@pytest.mark.parametrize(
    ("moved", "expected"),
    [
        ({}, 0),
        ({(1, "EPSG", 200.0): 3.2}, 1),  # beside the known 150 Hz sine
        ({(0, "EPSG", 200.0): 11.86}, 1),  # the largest is another's
        ({(0, "EPSG", 200.0): 11.85}, 1),  # beside the known 100 Hz sine
        ({(0, "EPSG", 200.0): 11.84}, 1),
        ({(0, "EPSG", 200.0): 6.6}, 1),
        ({(0, "EPSG", 200.0): 0.0}, 1),  # beside the known 650 Hz sine
        ({(0, "EPSG", 200.0): 1.3}, 0),  # its own exception
    ],
)
def test_a_second_train_that_falls_fails_the_run(
    tn, tmp_path, monkeypatch, moved, expected
):
    falls = dict.fromkeys(
        [(0, n, f) for n in ("sine", "EPSG") for f in (150.0, 200.0)], 4.0
    )
    falls |= {(0, "EPSG", f): 4.0 for f in (100.0, 650.0)}
    falls |= {(0, "sine", 100.0): 11.85, (1, "sine", 100.0): 5.4}
    falls |= {(1, "sine", 150.0): 3.2, **moved}
    _trains(tn, monkeypatch, falls)
    # the minima are the 4th to 7th numbers; only the falls are faked here
    real = tn.train_length

    def section():
        found = list(real())
        return [*found[:3], 428.0, 424.0, 430.0, 424.0, *found[7:]]

    quotes = tn.SECTIONS["train_length"][1]
    monkeypatch.setitem(tn.SECTIONS, "train_length", (section, quotes))
    monkeypatch.setitem(tn.COUNTS, "train_length", 22)
    monkeypatch.setattr(tn, "NATIVE_ONLY", set())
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
    page = " ".join((REPO / "PYTHON.md").read_text(encoding="utf-8").split())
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
    pair, rises = tn.pair, tn.ais_rises
    amps = []

    def noted(which, amp):
        amps.append(amp)
        return pair(which, amp)

    def without(t, x, spikes):
        found = rises(t, x, spikes)
        missing = amps[-1] == pytest.approx(factor * tn.threshold(cell))
        return [float("nan")] * len(found) if missing else found

    monkeypatch.setattr(tn, "pair", noted)
    monkeypatch.setattr(tn, "ais_rises", without)
    with pytest.raises(ValueError, match="a value is missing"):
        tn.initiation_sites()
    assert amps[-1] == pytest.approx(factor * tn.threshold(cell))


def test_the_words_belong_to_their_row(tn):
    """Two rows of the table that swap their last cells."""
    page = " ".join((REPO / "PYTHON.md").read_text(encoding="utf-8").split())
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
    late = []
    for factor in (1.02, 1.05):
        run = tn.pair(cell, factor * tn.threshold(cell))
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
