"""scripts/text_numbers.py: its quotes are on the page, and it compares (#28).

No workflow computes every section: run the script for that. Here only the
cheapest one is computed.
"""

import importlib.util
import json
import pathlib
import re
import types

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
    # main() sets the mode in the environment; leave none of it behind
    monkeypatch.setenv(tn._fast.MODE_ENV, "")
    monkeypatch.delenv(tn._fast.MODE_ENV)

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


def test_an_asked_for_mode_that_cannot_run_fails_the_run(tn, run, monkeypatch):
    """--mode native without the extension used to run exact mode, exit 0."""
    monkeypatch.setenv(tn._fast.MODE_ENV, "")
    monkeypatch.setattr(tn._fast, "_ext", None)
    for mode in ("native", "fast"):
        status, out = run("48.01", 48.01, args=("--mode", mode))
        assert status == 2
        assert "numbers," not in out
    # no mode asked for: the native-only sections are skipped, as before
    monkeypatch.setenv(tn._fast.MODE_ENV, "")
    assert run("48.01", 48.01, native=("one",))[0] == 1  # nothing compared
    assert run("48.01", 48.01, args=("--mode", "exact"))[0] == 0


def test_the_settled_voltage_is_read_after_it_has_settled(tn, monkeypatch):
    """The default membrane is at -68.13 mV at 5 ms, -68.08 at 200, -68.04."""
    asked = []

    def run(cell, kind, start, length, amp, end):
        asked.append(end)
        t = np.linspace(0, end, 5)
        x = np.zeros((5, 45))
        x[:, 0] = [-68.13, -68.1, -68.08, -68.05, -68.04]
        return t, x

    fake = types.SimpleNamespace(rin_steady=1.0, rin_peak=2.0)
    monkeypatch.setattr(tn.msoaxon, "run", run)
    monkeypatch.setattr(tn.measure, "passive_response", lambda *a, **k: fake)
    monkeypatch.setattr(tn.somatic, "rheobase_current", lambda cell: 0.0)
    values = tn.cell_values()
    assert asked == [tn.SETTLE_MS] and tn.SETTLE_MS >= 10000
    assert values[6] == -68.04
    assert tn.compare("=", "-68.04", values[6])[1]
    assert not tn.compare("=", "-68.13", values[6])[1]


def test_the_goldwyn_window_at_rtol_1e_10_is_searched_finely(tn, monkeypatch):
    """167.42 µs at the default search tolerance, 167.22 at 1e-6 (#28)."""
    calls = []

    def window(cell, *_, **kw):
        calls.append((cell.tol, kw))
        return 1.0

    fake = types.SimpleNamespace(rin_peak=1.0, tau=1.0)
    monkeypatch.setattr(tn, "window", window)
    monkeypatch.setattr(tn.measure, "passive_response", lambda *a, **k: fake)
    monkeypatch.setattr(tn.somatic, "rheobase_current", lambda cell: 0.0)
    tn.native_digits()
    assert tn.FINE_SEARCH == {"rel_tol": 1e-6, "delay_tol": 1e-6}
    assert [kw for tol, kw in calls if tol == 1e-10] == [tn.FINE_SEARCH]
    assert all("rel_tol" not in kw for tol, kw in calls if tol != 1e-10)


# A printed number changed by 3 units of its last digit must fail, unless a
# tolerance that P3 of docs/design/rust-port.md documents is wider. Then it
# must fail beyond that tolerance, and the number is named here with its row.
P3 = {
    "nS": "P3c: coincident thresholds, relative 2e-4",
    "pA": "P3a, P3b: rheobases, relative 2e-4",
    "us": "P3d: 3% windows, absolute 0.5 us",
    "MOhm": "P3f: passive_step, relative 1e-3",
    "mV": "P3e: somatic spike amplitudes, absolute 0.06 mV",
}
EXCEPTIONS: dict[tuple[str, int], str] = {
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
}
FIXTURE = REPO / "tests" / "text_numbers_computed.json"
STORE = (
    "uv run python scripts/text_numbers.py "
    "--store tests/text_numbers_computed.json"
)
# a number that the page prints and the code does not compute: named, so that
# no other one passes as this one does. Taking one out is JJ's decision.
KNOWN_OUTSIDE = {
    ("cell_values", 7): "PYTHON.md says -68.13 mV (the value at 5 ms); the "
    "default membrane settles at -68.04 mV",
}
# sections that take longer than a second or two to compute: their live
# comparison is a slow test (nightly, or by hand with -m slow)
SLOW_TO_COMPUTE: set[str] = set()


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


def _results(tn):
    """name -> the computed values of each number, as compute() has them."""
    return {
        name: [{p: r["computed"] for p, r in v.items()} for v in numbers]
        for name, numbers in _stored(tn).items()
    }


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
    numbers = {x["number"] for x in record[name] if x["outside"]}
    return numbers, bad


def _with(page, slot, text):
    """The page with `text` where the slot's number is."""
    return page[: slot[3]] + text + page[slot[4] :]


def _close(tn, kind, old, new):
    """Whether a value computed again is the stored one, as far as a platform
    and a solver can move it: the kind's tolerance, or half a percent."""
    relative, absolute = tn.KINDS.get(kind, (0.0, 0.0))
    limit = max(relative * abs(old), absolute, 5e-3 * abs(old)) + 1e-9
    return abs(new - old) <= limit


def test_the_stored_values_are_those_of_the_sections(tn):
    """A section added, taken out or changed in its count needs a new file."""
    page = (REPO / "PYTHON.md").read_text(encoding="utf-8")
    stored = _stored(tn)
    assert set(stored) == set(tn.SECTIONS), STORE
    for name, numbers in stored.items():
        shown = tn.shown_numbers(page, name)
        assert len(numbers) == len(shown), (name, STORE)
        assert sum(map(len, numbers)) == tn.COUNTS[name], (name, STORE)
        for row, (kind, _) in zip(numbers, shown, strict=True):
            assert {r["kind"] for r in row.values()} == {kind}, (name, STORE)


@pytest.fixture
def native(tn, monkeypatch):
    """The mode as the stored values were computed: none asked for."""
    monkeypatch.setenv(tn._fast.MODE_ENV, "")
    monkeypatch.delenv(tn._fast.MODE_ENV)


def _recompute(tn, name):
    """Compares a section, computed now, with the stored values."""
    if name in tn.NATIVE_ONLY and tn._fast.effective(None) != "native":
        pytest.skip("the stored values are native mode's")
    stored = _stored(tn)[name]
    new = tn.compute(name)
    assert len(new) == len(stored), (name, STORE)
    wrong = []
    for i, (now, rows) in enumerate(zip(new, stored, strict=True), 1):
        if set(now) != set(rows):
            wrong.append((name, i, "points", sorted(now), sorted(rows)))
            continue
        for point, row in rows.items():
            if not _close(tn, row["kind"], row["computed"], now[point]):
                wrong.append((name, i, point, row["computed"], now[point]))
    assert not wrong, f"stored values are stale; run {STORE}: {wrong}"


LIVE = (
    "cell_values",
    "deprived_ais",
    "native_digits",
    "unstable_rests",
    "two_parameters",
    "axonal_na",
    "coupling",
)


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(n, marks=pytest.mark.slow if n in SLOW_TO_COMPUTE else ())
        for n in LIVE
    ],
)
def test_the_stored_values_are_what_the_code_computes(tn, native, name):
    """So that a change to a section cannot leave the file behind."""
    _recompute(tn, name)


def test_every_section_has_a_live_comparison(tn):
    assert set(LIVE) == set(tn.SECTIONS)


def test_a_wrong_number_on_the_page_fails_the_comparison(tn, capsys):
    """Each checked number is changed alone; the stored values are kept.

    The failure must be at the number that was changed, and the number must
    pass before. So this shows that the script notices a wrong number, for
    every one of them, and not that something else already fails.
    """
    results = _results(tn)
    page = " ".join((REPO / "PYTHON.md").read_text("utf-8").split())
    survived, excused = [], {}
    for name in results:
        before, _ = _outside(tn, page, name, results)
        assert before <= {i for n, i in KNOWN_OUTSIDE if n == name}, before
        for listed in _slots(tn, page, name):
            slot = listed
            i, kind, old, *_ = slot
            base = page
            if i in before:
                # the page's number is known to be wrong: print the computed
                # one first, which must pass, and change that
                digits = len(old.partition(".")[2])
                old = f"{min(results[name][i - 1].values()):.{digits}f}"
                base = _with(page, slot, old)
                slot = (i, kind, old, slot[3], slot[3] + len(old))
                assert i not in _outside(tn, base, name, results)[0]
            digits = len(old.partition(".")[2])
            unit = 10.0**-digits
            if kind in ("<", "<="):  # tighter: a looser one is not noticed
                value = min(results[name][i - 1].values()) - 3 * unit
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
