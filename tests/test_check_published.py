"""scripts/check_published.py's reading and comparing; no model runs here.

The comparison with real runs is nightly.yml's `published` job.
"""

import json
import math
import pathlib
import re
import shutil

import pytest

pytestmark = pytest.mark.repository("docs/")

PAGE = """
| Model | Threshold | Spike at 1.5 / 2x |
|---|---|---|
| Others 2010 | 12 nS | none |
| A 45 | 48.01 → 48.81 nS (+1.7%) | −7.4 / 13.3 mV |
| B | 47.8 nS | none (low-pass, 1 Hz) |

After it.
"""


@pytest.fixture
def check(load_script):
    return load_script("check_published")


def table(check, rows, **kw):
    return check.Table("t", "| Model | Threshold", lambda _: iter(rows), **kw)


def test_numbers_are_read_with_their_sign_and_digits(check):
    def values(cell):
        return [x and tuple(x) for x in check.printed(cell)]

    assert values("48.01 → 48.81 nS (−0.7%)") == [
        (48.01, 2),
        (48.81, 2),
        (-0.7, 1),
    ]
    assert values("752 ± 153 (464–976)") == [
        (752, 0),
        (153, 0),
        (464, 0),
        (976, 0),
    ]
    assert values("+0.21") == [(0.21, 2)]
    assert values("no inflection (peak 23.8 / 30.1)") == [(23.8, 1), (30.1, 1)]
    assert values("none (falls to 800 Hz)") == [None, (800, 0)]
    assert values("no spikes") == [None]
    assert values("—") == values("") == []


def rows_now(th=48.01, spike=-7.4, b=47.8):
    """What a run gives, with the page's values by default."""
    return [
        [
            (th, "threshold"),
            (48.81, "threshold"),
            (1.7, "change"),
            (spike, "mV"),
            (13.3, "mV"),
        ],
        [(b, "threshold"), (None, "Hz"), (1.0, "count")],
    ]


def compare(check, rows):
    return check.compare(table(check, rows, skip=1), PAGE, {})


def test_equal_numbers_give_no_finding(check):
    assert compare(check, rows_now()) == (8, [])


@pytest.mark.parametrize(
    "now,where,outside",
    [
        # 48.01 +- (2e-4 relative, 0.0096, and 0.005 for the last digit)
        ({"th": 48.0244}, 1, False),
        ({"th": 48.0248}, 1, True),
        ({"th": 47.9956}, 1, False),
        ({"th": 47.9952}, 1, True),
        # -7.4 +- (0.06 mV and 0.05)
        ({"spike": -7.5099}, 4, False),
        ({"spike": -7.5101}, 4, True),
    ],
)
def test_a_changed_number_is_found(check, now, where, outside):
    _, (finding,) = compare(check, rows_now(**now))
    assert finding.where == ("t", 1, where)
    assert finding.outside == outside


@pytest.mark.parametrize("b", [None, math.nan, math.inf, -math.inf])
def test_a_number_that_became_none_is_outside(check, b):
    _, (finding,) = compare(check, rows_now(b=b))
    assert finding.where == ("t", 2, 1) and finding.outside


def test_a_different_shape_is_an_error(check):
    with pytest.raises(ValueError, match="2 rows printed, 1 computed"):
        compare(check, rows_now()[:1])
    _, (finding,) = compare(check, [rows_now()[0], [(47.8, "threshold")]])
    assert finding.where == ("t", 2, 0) and finding.outside
    assert finding.text == "3 numbers printed, 1 computed"


def test_every_table_is_found_on_the_page(check):
    page = check.pages()
    for t in check.TABLES:
        body = check.table_rows(page, t.header, t.nth)[t.skip :]
        for cells in body:
            assert any(check.printed(c) for c in cells[t.columns]), t.name
    with pytest.raises(ValueError, match="0 tables"):
        check.table_rows(page, "| no such table")
    with pytest.raises(ValueError, match="2 tables"):
        check.table_rows(page, "| Geometry | AIS threshold")


def test_the_second_of_two_tables(check):
    page = PAGE + PAGE.replace("47.8", "46.9")
    first, second = (
        check.table_rows(page, "| Model | Threshold", n) for n in (0, 1)
    )
    assert (first[2][1], second[2][1]) == ("47.8 nS", "46.9 nS")


def exits(check, args):
    """main()'s exit status."""
    try:
        check.main(args)
    except SystemExit as e:
        return e.code
    return 0


@pytest.fixture
def run(check, monkeypatch, tmp_path):
    """Returns a function that runs main() on made-up results."""

    def call(
        tables, saved, page=None, flips=0, counts=None, exact=None, decisions=9
    ):
        if page is not None:
            monkeypatch.setattr(check, "REPO", tmp_path)
            monkeypatch.setattr(check, "pages", lambda: page)
        reference = tmp_path / "counts.json"
        reference.write_text(json.dumps({"counts": exact or counts or {}}))
        total = {"mismatches": flips, "decisions": decisions}
        saved = saved | {"benchmark_search": {"total": total}}
        monkeypatch.setattr(
            check, "read_provenance", lambda *_: {"result_sha256": "x"}
        )
        monkeypatch.setattr(check, "digest", lambda _: "x")
        monkeypatch.setattr(check, "COUNTS", reference)
        monkeypatch.setattr(check, "load", lambda _: saved)
        monkeypatch.setattr(check, "counts", lambda _: counts or {})
        monkeypatch.setattr(check, "TABLES", tables)
        return exits(check, ["--reuse", "--out-dir", str(tmp_path)])

    return call


def test_the_exit_status(check, run, capsys):
    def status(now, **kw):
        return run([table(check, rows_now(**now), skip=1)], {}, PAGE, **kw)

    assert status({"th": 48.02}) == 0
    assert "48.01 printed, 48.02 now" in capsys.readouterr().out
    assert status({}, flips=1) == 1
    assert status({"th": 49.0}) == 1
    assert status({"th": math.inf}) == 1


def test_a_known_number_is_bound_to_its_values(check, run, monkeypatch):
    def status(now, page=PAGE):
        return run([table(check, rows_now(th=now), skip=1)], {}, page)

    known = check.Known(48.01, 48.9, 49.1, "understood")
    monkeypatch.setattr(check, "KNOWN", {("t", 1, 1): known})
    assert status(49.0) == 0
    assert status(49.2) == 1  # the crate moved on
    for wrong in (99_999.0, math.inf, -math.inf, math.nan):
        assert status(wrong) == 1
    assert status(49.0, PAGE.replace("48.01", "999.1")) == 1


def test_a_change_must_follow_from_its_terms(check, run):
    tables = [table(check, rows_now(), skip=1)]
    assert run(tables, {}, PAGE) == 0
    for wrong in ("+1.8%", "+1.5%", "−1.7%", "+2.7%"):
        assert run(tables, {}, PAGE.replace("+1.7%", wrong)) == 1


def test_the_known_numbers_are_on_the_page(check):
    page = check.pages()
    tables = {t.name: t for t in check.TABLES}
    for (name, row, number), known in check.KNOWN.items():
        t = tables[name]
        cells = check.table_rows(page, t.header, t.nth)[t.skip :][row - 1]
        shown = [x for c in cells[t.columns] for x in check.printed(c)]
        assert shown[number - 1].value == known.printed


def test_one_changed_trial_fails(run):
    exact = {"fibres": [[4, 3, 8]], "sites": [[80, 29, 1]]}
    assert run([], {}, counts=exact) == 0
    for now in (
        {**exact, "fibres": [[4, 3, 9]]},
        {"fibres": exact["fibres"]},
        {**exact, "new": [1]},
    ):
        assert run([], {}, counts=now, exact=exact) == 1


def test_a_share_that_is_no_count_is_an_error(check):
    assert check.whole(30 * (7 / 30)) == 7
    for bad in (7.4, math.nan, math.inf):
        with pytest.raises(ValueError, match="not a count"):
            check.whole(bad)


def only(check, *names):
    return [t for t in check.TABLES if t.name in names]


def jing_rows():
    return [
        {
            "single_pA": single,
            "repetitive_pA": None,
            "counts": [0] * 7,
            "counts_above": [1, 1, 1],
            "type": "phasic",
        }
        for single in (5091.0, 5226.0, 4263.0)
    ]


@pytest.mark.parametrize(
    "fault",
    [
        {"counts": [0] * 6 + [1]},
        {"counts": [1] * 7},
        {"counts_above": [1, 2, 1]},
        {"type": "tonic"},
        {"repetitive_pA": 1250.0},
    ],
)
def test_jings_spike_counts_are_checked(check, run, fault):
    rows = jing_rows()
    tables = only(check, "Jing et al.")
    saved = {"jing_deprivation": {"rows": rows}}
    assert run(tables, saved) == 0
    rows[1] |= fault
    assert run(tables, saved) == 1


def resonance_arms():
    """Results that print as the page's five rows do."""

    def arm(rin, sub, spike, epsg):
        def scan(x, f_low, f_high):
            f, dip, at_edge, resonant = x
            return {
                "f_best": f,
                "dip": dip,
                "at_edge": at_edge,
                "resonant": resonant,
                "freqs": [f_low, f_high],
                "thresholds": [dip, 1.0],
            }

        f_res, q = sub
        return {
            "rin": {"rin_steady": rin},
            "subthreshold": {
                "f_res": f_res,
                "q": q,
                "resonant": f_res is not None,
            },
            "spike": scan(spike, 100.0, 800.0),
            "epsg": scan(epsg, 100.0, 800.0),
        }

    def peak(f):
        return (f, 2.0, False, True)

    return {
        "a": arm(2.48, (363.0, 2.79), peak(428.0), peak(427.0)),
        "b": arm(2.43, (367.0, 2.82), peak(439.0), peak(430.0)),
        "c": arm(
            *(9.12, (None, 1.0), (100.0, 1.0, True, False)),
            (800.0, 1.28, True, False),
        ),
        "d": arm(
            *(2.64, (None, 1.0012), (154.0, 1.0227, False, False)),
            (100.0, 1.0, True, False),
        ),
        "e": arm(2.42, (355.0, 2.76), peak(429.0), peak(420.0)),
    }


@pytest.mark.parametrize(
    "arm,scan,fault",
    [
        ("d", "subthreshold", {"q": 1.2}),
        ("d", "spike", {"dip": 1.06}),
        ("d", "spike", {"f_best": 200.0}),
        ("d", "spike", {"at_edge": True}),
        ("d", "epsg", {"thresholds": [1.0, 1.3]}),
        ("c", "subthreshold", {"q": 1.1}),
        ("c", "spike", {"f_best": 800.0}),
        ("c", "epsg", {"f_best": 700.0}),
        ("a", "spike", {"resonant": False}),
        ("c", "epsg", {"resonant": True}),
    ],
)
def test_resonances_notes_are_checked(check, run, arm, scan, fault):
    arms = resonance_arms()
    tables = only(check, "resonance")
    assert run(tables, {"resonance": {"results": arms}}) == 0
    arms[arm][scan] |= fault
    assert run(tables, {"resonance": {"results": arms}}) == 1


def na_cells():
    """Results that print as the 45-compartment table does."""
    shown = [
        (0.33, 3793, 2.43, 572, 200, (7.2, 13.1, 17.8), True),
        (0.76, 4405, 2.39, 561, 193, (23.8, 30.1, 38.9), False),
        (0.64, 5602, 0.57, 328, 132, (15.8, 21.0, 29.2), False),
        (0.92, 6835, 0.56, 317, 127, (15.0, 19.1, 26.2), False),
    ]
    keys = ("inactivated", "rheobase_pA", "rin_steady_MOhm")
    keys += ("epsp_half_width_us", "window_3pct_us")
    return [
        dict(zip(keys, row[:5], strict=True))
        | {
            "spike_amplitude_mV": {
                k: v if row[6] else None
                for k, v in zip("123", row[5], strict=True)
            },
            "spike_peak_above_rest_mV": dict(zip("123", row[5], strict=True)),
        }
        for row in shown
    ]


@pytest.mark.parametrize(
    "row,fault", [(1, {"1": 8.0}), (0, {"2": None}), (3, {"3": 1.0})]
)
def test_the_inflection_of_each_stimulus_is_checked(check, run, row, fault):
    cells = na_cells()
    tables = only(check, "Na availability, 45-compartment")
    saved = {"na_availability": {"45-compartment": cells}}
    assert run(tables, saved) == 0
    cells[row]["spike_amplitude_mV"] |= fault
    assert run(tables, saved) == 1


def test_a_failed_script_fails_the_check(check, monkeypatch, tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "bad.py").write_text("raise SystemExit(3)")
    (tmp_path / "scripts" / "good.py").write_text("print('fine')")
    monkeypatch.setattr(check, "REPO", tmp_path)
    monkeypatch.setattr(
        check, "SCRIPTS", {"bad": ["bad.py"], "good": ["good.py"]}
    )
    assert check.run_scripts(tmp_path, ["good", "bad"]) == ["bad"]
    assert "fine" in (tmp_path / "good.txt").read_text()


def save_run(check, out, name, **kw):
    """What run_scripts saves beside a run, with these fields changed."""
    result = check.result_file(out, name)
    result.parent.mkdir(exist_ok=True)
    result.write_text("{}", encoding="utf-8")
    found = {
        "result_sha256": check.digest(result),
        "commit": "c" * 40,
        "main": "d" * 40,
        "dirty": False,
        "platform": "p",
        "python": "3",
        "versions": {},
    } | kw
    (out / name / "provenance.json").write_text(
        json.dumps(found), encoding="utf-8"
    )


def test_results_that_are_not_their_runs_are_refused(
    check, monkeypatch, tmp_path
):
    for name in check.SCRIPTS:
        save_run(check, tmp_path, name)
    save_run(check, tmp_path, "resonance", result_sha256="0")
    reference = tmp_path / "counts.json"
    reference.write_text(json.dumps({"counts": {}}))
    saved = {"benchmark_search": {"total": {"mismatches": 0, "decisions": 1}}}
    monkeypatch.setattr(check, "COUNTS", reference)
    monkeypatch.setattr(check, "load", lambda _: saved)
    monkeypatch.setattr(check, "counts", lambda _: {})
    monkeypatch.setattr(check, "TABLES", [])
    monkeypatch.setattr(check, "REPO", tmp_path)
    monkeypatch.setattr(check, "pages", lambda: "")
    args = ["--reuse", "--out-dir", str(tmp_path)]
    assert exits(check, args) == (
        "not the runs their provenance describes: "
        "resonance (result changed since its provenance)"
    )


def test_an_old_mode_in_the_environment_is_an_error(check, monkeypatch):
    monkeypatch.setenv("MSOAXON_MODE", "exact")
    with pytest.raises(ValueError, match="native is the only mode"):
        check.main([])


def test_a_run_saved_without_a_digest_is_not_trusted(check, tmp_path):
    assert check.unvouched(tmp_path, ["none"]) == ["none (no provenance.json)"]
    save_run(check, tmp_path, "event_protocols", result_sha256=None)
    assert check.unvouched(tmp_path, ["event_protocols"]) == [
        "event_protocols (result changed since its provenance)"
    ]


QUICK = {"jing_deprivation": []}  # it has no --quick, and takes 1 s


@pytest.mark.slow
def test_the_counts_are_read_from_what_the_scripts_save(
    check, monkeypatch, tmp_path
):
    # the scripts themselves, shortened: a field that one of them no longer
    # saves (#321: "mode") must fail here, not at night
    runs = {
        name: [*check.SCRIPTS[name], *QUICK.get(name, ["--quick"])]
        for name in check.COUNTED
    }
    monkeypatch.setattr(check, "SCRIPTS", runs)
    assert check.run_scripts(tmp_path, runs) == []
    assert check.unvouched(tmp_path, runs) == []
    now = check.counts(check.load(tmp_path, runs))
    saved = json.loads(check.COUNTS.read_text(encoding="utf-8"))["counts"]
    assert set(now) <= set(saved)
    # each kind of count is there, though a quick run has fewer of some
    kinds = {k.split(",")[0] for k in saved}
    assert {k.split(",")[0] for k in now} == kinds


def test_the_inhibition_check_counts_every_delay(check):
    x = {"n_trials": 30, "width": 0.1, "centre": 0.0, "centroid": 0.0}
    one = check.inhibition_counts(x | {"probability": [0.0, 0.5, 1.0, 0.1]})
    two = check.inhibition_counts(x | {"probability": [0.0, 0.5, 1.0, 0.0]})
    assert one[0] == [0, 15, 30, 3]
    assert one != two  # a count in the tail, where peak and width do not move


def test_a_decision_check_that_compared_nothing_fails(check, run):
    assert run([], {}, decisions=5) == 0
    assert run([], {}, decisions=0) == (
        "benchmark_search.py --check compared no decisions"
    )


def test_run_scripts_saves_the_digest_of_the_result(
    check, monkeypatch, tmp_path
):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "good.py").write_text(
        "import sys, pathlib\n"
        "out = pathlib.Path(sys.argv[-1])\n"
        "out.mkdir(exist_ok=True)\n"
        "(out / 'good.json').write_text('{}')\n"
    )
    monkeypatch.setattr(check, "REPO", tmp_path)
    monkeypatch.setattr(check, "SCRIPTS", {"good": ["good.py"]})
    assert check.run_scripts(tmp_path, ["good"]) == []
    assert check.unvouched(tmp_path, ["good"]) == []
    (tmp_path / "good" / "good.json").write_text('{"again": 1}')
    assert check.unvouched(tmp_path, ["good"]) == [
        "good (result changed since its provenance)"
    ]


def test_a_failing_git_leaves_the_provenance_unknown(check, monkeypatch):
    monkeypatch.setattr(check, "git", lambda *_: None)
    saved = check.run_provenance()
    assert (saved["commit"], saved["dirty"]) == ("unknown", "unknown")


@pytest.mark.repository(".github")
def test_the_published_job_writes_where_git_ignores():
    root = pathlib.Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/nightly.yml").read_text("utf-8")
    out = re.search(r"check_published\.py --out-dir (\S+)", workflow)[1]
    ignored = (root / ".gitignore").read_text("utf-8").split()
    assert out.split("/")[0] + "/" in ignored  # else the checkout is dirty


# --- the one spike that some computers place elsewhere (#318) ---

DATA = pathlib.Path(__file__).parent / "data" / "one_edge_spike"
SPIKE_TABLES = (
    "axon geometry, Lehnert, sites",
    "axon diameter",
    "detector margin",
)
RERUNS = ("axon_geometry", "axon_geometry_0.5", "axon_geometry_0.7")


def saved_runs(side):
    """The axon geometry runs of the nightly job that printed (green: GitHub's
    run 50968408704) or did not print (red: 50985255948) the tables' numbers."""
    return json.loads((DATA / f"{side}.json").read_text(encoding="utf-8"))


def judged(check, results, page=None):
    """Findings of the three tables, and the side, for a run's results."""
    page = page or check.pages()
    findings = []
    for t in check.TABLES:
        if t.name in SPIKE_TABLES:
            findings += check.compare(t, page, results)[1]
    now = check.site_counts(results)
    exact = check.site_counts(saved_runs("green"))
    return findings, check.one_spike_side(findings, now, exact)


def test_the_green_runs_values_are_the_printed_set(check):
    findings, side = judged(check, saved_runs("green"))
    assert findings == []
    assert side == "printed"


def test_the_red_runs_values_are_the_alternative_set(check):
    findings, side = judged(check, saved_runs("red"))
    assert {f.where for f in findings} == set(check.ONE_SPIKE.numbers)
    assert all(f.outside for f in findings)
    assert side == "alternative"
    # what the page would print for each: the alternative's own numbers
    assert {f.where: f.values for f in findings} == check.ONE_SPIKE.numbers


def test_the_alternative_is_written_out_once_with_its_reason(check):
    spike = check.ONE_SPIKE
    assert len(spike.numbers) + 1 == 5
    assert spike.why and "0.8 um" in spike.what
    assert spike.count_key == "axon_geometry, lehnert, diameter 0.8 um, sites"
    assert spike.counts[0] == [[79, 19, 9], [164, 15, 1]]
    assert spike.counts[1] == [[79, 20, 9], [164, 15, 1]]


@pytest.fixture
def published(check, run, capsys):
    """Returns a function: main()'s status on results and a page."""
    page = check.pages()
    tables = [t for t in check.TABLES if t.name in SPIKE_TABLES]

    def call(results, page=page, counts=None, exact=None):
        if exact is None:
            exact = check.site_counts(saved_runs("green"))
        now = counts if counts is not None else check.site_counts(results)
        status = run(tables, results, page, counts=now, exact=exact)
        return status, capsys.readouterr().out

    return call


def test_the_printed_set_passes_and_says_nothing(published):
    status, out = published(saved_runs("green"))
    assert status == 0
    assert "alternative" not in out


def test_the_alternative_set_passes_and_is_reported(published):
    status, out = published(saved_runs("red"))
    assert status == 0
    assert "the one-spike alternative was met" in out
    assert "diameter 0.8 um, gE 6.5e6, seed 2, t = 52.789 ms" in out
    assert "OUTSIDE" not in out
    assert "a spike count changed" not in out
    assert "35 printed, 37 now" in out  # still shown, as the alternative


def test_a_mix_of_the_two_sets_fails(check, published):
    red = saved_runs("red")
    # the page prints one of the five as the alternative has it: that number
    # is on the other side from the four that move
    page = check.pages()
    row = "| 0.8 | 29% | 28% | 1% | 7% | 7% | 0% | 35% | 10% |"
    assert row in page
    status, out = published(red, page.replace(row, row.replace("35%", "37%")))
    assert status == 1
    assert "only as a whole" in out
    # the count on the printed side, the numbers on the other
    status, out = published(red, counts=check.site_counts(saved_runs("green")))
    assert status == 1
    assert "OUTSIDE" in out


def test_the_alternative_needs_the_printed_page_and_the_recorded_count(
    check, published
):
    red = saved_runs("red")
    page = check.pages()
    row = "| 0.8 | 29% | 28% | 1% | 7% | 7% | 0% | 35% | 10% |"
    status, out = published(red, page.replace(row, row.replace("35%", "99%")))
    assert status == 1
    assert "99 printed, 37 now" in out
    assert "the one-spike alternative was met" not in out

    key = check.ONE_SPIKE.count_key
    recorded = check.site_counts(saved_runs("green"))
    for wrong in (
        {k: v for k, v in recorded.items() if k != key},
        recorded | {key: [[79, 18, 9], [164, 15, 1]]},
        recorded | {key + ": extra": [1]},  # another count, not in the run
    ):
        status, out = published(red, exact=wrong)
        assert status == 1
        assert "a spike count changed" in out


def test_another_value_fails_even_where_the_alternative_would_not(
    check, published
):
    red = saved_runs("red")
    row = next(
        x
        for x in red["axon_geometry"]["lehnert"]
        if x["label"] == "diameter 0.8 um"
    )
    row["sites"][0]["distal"] = 21 / 79  # 21 of 79: neither side's 19 or 20
    row["sites"][0]["other"] = 9 / 79
    status, out = published(red)
    assert status == 1
    assert "the one-spike alternative was met" not in out


def test_the_same_shift_in_another_row_fails(check, published):
    page = check.pages()
    row = "| diameter 0.6 µm | 0.62 | 80 | 38% |"
    assert row in page
    shifted = page.replace(row, row.replace("38%", "36%"))  # 2 points
    for side in ("green", "red"):
        status, out = published(saved_runs(side), shifted)
        assert status == 1, side
        assert "row 10, number 3" in out


def test_without_the_pages_it_stops_before_the_long_runs(
    check, monkeypatch, tmp_path
):
    """The source package has the script, and no docs/."""

    def runs(*_):
        raise AssertionError("ran the scripts first")

    folder = tmp_path / "scripts"
    folder.mkdir()
    shutil.copy(check.REPO / "scripts" / "manual.py", folder)
    monkeypatch.setattr(check, "REPO", tmp_path)
    monkeypatch.setattr(check, "run_scripts", runs)
    with pytest.raises(SystemExit, match="needs a checkout of the repository"):
        check.main(["--out-dir", str(tmp_path / "out")])


# --- the proposed tables of #436 --------------------------------------------


def window(th0, lo, hi):
    return {"th0": th0, "lo": lo, "hi": hi, "best": 0.0}


def inhibition_60_results(check, shift=0.0):
    """A 60 nS run: the cells with KLT, and one that the table leaves out."""
    cell = {
        "none": window(42.66, -0.1093, 0.1093),
        "-0.6": window(53.74, -0.0804 + shift, 0.1436 + shift),
        "-0.4": window(56.53, -0.0915, 0.1295),
        "+0.1": window(50.49, -0.1779, 0.0377),
    }
    other = {dt: window(1.0, -1.0, 1.0) for dt in cell}
    return {
        "g_inh": 60.0,
        "margin": 0.03,
        **dict.fromkeys(check.KLT_CELLS, cell),
        "2-cpt, KLT replaced by equal leak": other,
        "noisy_check": {},
    }


def test_the_60_ns_rows_are_the_cells_with_klt(check):
    r = {"run": inhibition_60_results(check)}
    rows = list(check.inhibition_60("run")(r))
    assert len(rows) == 4 and all(len(row) == 6 for row in rows)
    assert [kind for _, kind in rows[0]] == [
        "threshold",
        "window",
        "window",
    ] * 2
    th0, width, shift = (x for x, _ in rows[1][:3])
    assert (th0, round(width, 1), round(shift, 1)) == (53.74, 224.0, 31.6)
    assert rows[0][2][0] == 0.0  # the shift is from the run without inhibition
    # Myoga et al's three timings only, for the run at their reversal
    few = list(check.inhibition_60("run", check.MYOGA_DTS)(r))
    assert [row[0][0] for row in few] == [42.66, 53.74, 50.49]


PAGE_60 = """
| 60 nS IPSG: dt_inh [ms] | A: lowest threshold | A: width / shift | B: lowest threshold | B: width / shift | Myoga 2014: threshold [nS] | Myoga 2014: best delay |
|---|---|---|---|---|---|---|
| none | 42.66 | 219 / 0 | 42.66 | 219 / 0 | 43 ± 2 | 7 ± 3 |
| −0.6 | 53.74 | 224 / +32 | 53.74 | 224 / +32 | 48 ± 1 | 41 ± 2 |
| −0.4 | 56.53 | 221 / +19 | 56.53 | 221 / +19 | | |
| +0.1 | 50.49 | 216 / −70 | 50.49 | 216 / −70 | 50 ± 1 | −73 ± 2 |
"""  # noqa: E501


@pytest.mark.parametrize(
    ("shift", "outside"), [(0.0, 0), (0.001, 0), (0.002, 2)]
)
def test_the_60_ns_table_holds_the_models_and_not_myogas_numbers(
    check, shift, outside
):
    """A shift of 2 us is beyond a window's 1 us and half a digit."""
    (t,) = (t for t in check.TABLES if t.name == "inhibition window, 60 nS")
    r = {"inhibition_window_60": inhibition_60_results(check, shift)}
    n, findings = check.compare(t, PAGE_60, r)
    assert n == 24  # 6 in each row: none of the paper's own
    assert sum(f.outside for f in findings) == outside
    assert {f.where[1] for f in findings} <= {2}


def franken_results(rise=15.8):
    model = {
        "g_pre": 16.13,
        "th0": 96.02,
        "rise": [rise, 15.3],
        "half, amplitude": {"th0": 95.88, "rise": [15.7, 15.3]},
        "half, amplitude and onsets": {"th0": 95.88, "rise": [15.7, 15.4]},
        "at_onset": [
            {"depolarisation": -0.12, "klt": 1.26, "na": 0.963},
            {"depolarisation": 1.27, "klt": 1.30, "na": 0.960},
        ],
    }
    changed = {"g_pre": 13.98, "th0": 55.94, "rise": [-3.7, -6.0]}
    return {
        "franken_prepulse": {
            "models": {"45-compartment": model, "2-cpt, TwoCpt.m": model},
            "sensitivity": {"as above": model, "no KLT": changed},
        }
    }


PAGE_FRANKEN = """
| Pre-pulse before the main EPSG | A: rise | A: rise at 50% | B: rise | B: rise at 50% | Franken 2015 [nS] |
|---|---|---|---|---|---|
| 1.0 ms | +15.8 | +15.7 / +15.7 | +15.8 | +15.7 / +15.7 | +7.2 ± 1.0 |
| 0.75 ms | +15.3 | +15.3 / +15.4 | +15.3 | +15.3 / +15.4 | +6.6 ± 1.3 |

| Model, Franken's protocol | pre-pulse | threshold | at 50% | soma [mV] | KLT [%] | Na [%] |
|---|---|---|---|---|---|---|
| A | 16.13 | 96.02 | 95.88 | −0.12 / +1.27 | +26 / +30 | −3.7 / −4.0 |
| B | 16.13 | 96.02 | 95.88 | −0.12 / +1.27 | +26 / +30 | −3.7 / −4.0 |

| Changed, Franken's protocol | pre-pulse | threshold | rise at 1.0 ms | rise at 0.75 ms |
|---|---|---|---|---|
| as above | 16.13 | 96.02 | +15.8 | +15.3 |
| no KLT | 13.98 | 55.94 | −3.7 | −6.0 |
"""  # noqa: E501


def franken_tables(check):
    return [t for t in check.TABLES if t.name.startswith("Franken's")]


def test_frankens_tables_are_compared_number_by_number(check):
    counts = {
        t.name: check.compare(t, PAGE_FRANKEN, franken_results())
        for t in franken_tables(check)
    }
    assert counts == {
        "Franken's protocol": (12, []),  # the paper's column is not one
        "Franken's protocol, cells": (18, []),
        "Franken's protocol, sensitivity": (8, []),
    }


@pytest.mark.parametrize(("rise", "outside"), [(15.865, False), (15.88, True)])
def test_a_rise_that_moves_is_found_in_both_of_its_tables(check, rise, outside):
    """A rise may move by 0.02 nS and half a digit: 15.8 holds to 15.87.

    15.865 prints as 15.9: listed, but within the tolerance.
    """
    found = {}
    for t in franken_tables(check):
        _, findings = check.compare(t, PAGE_FRANKEN, franken_results(rise))
        found[t.name] = [(f.where[1:], f.outside) for f in findings]
    assert found["Franken's protocol"] == [((1, 1), outside), ((1, 4), outside)]
    assert found["Franken's protocol, sensitivity"] == [((1, 3), outside)]
    assert found["Franken's protocol, cells"] == []


def test_the_new_runs_are_the_documented_commands(check):
    """#436: what the pages say reproduces each table."""
    assert check.SCRIPTS["franken_prepulse"] == [
        "franken_prepulse.py",
        "--sensitivity",
    ]
    assert check.SCRIPTS["inhibition_window_60"] == [
        *("inhibition_window.py", "--g-inh", "60"),
    ]
    assert check.SCRIPTS["inhibition_window_60_90"] == [
        *("inhibition_window.py", "--g-inh", "60", "--inh-reversal", "-90"),
    ]
    page = " ".join(check.pages().split())
    for name in ("franken_prepulse", "inhibition_window_60_90"):
        script, *args = check.SCRIPTS[name]
        assert f"scripts/{script}" in page
        assert " ".join(args) in page, name
    # the published 40 nS run is as it was
    assert check.SCRIPTS["inhibition_window"] == ["inhibition_window.py"]


STORED_436 = pathlib.Path(__file__).parent / "data" / "published_436.json"
# What each number of the #436 tables must keep of its tolerance, as the
# stored run computed it (check_published.py --values; the nightly job
# computes them again and is the check itself). The floors are those of
# the text's numbers (ROOM_436 in test_text_numbers.py): between computers
# only the rounding of floats differs, 1e-12 nS in the runs made, so a floor
# is not a forecast. It is there so that no number is published at the very
# edge of what it may be.
FLOORS_436 = {
    "threshold": 0.004,  # nS
    "rise, one EPSG": 0.015,  # nS
    "pre-pulse": 0.01,  # nS
    "window": 0.4,  # us
    "mV": 0.03,
    "±0.5": 0.25,  # % of the conductance at the main EPSG's onset
    "±0.05": 0.025,  # the same, of the Na availability
}


def test_one_main_epsg_has_twice_a_pairs_play(check):
    """#436: the kinds that only Franken's tables use, and why they differ.

    A threshold is held to 2e-4 of itself: 0.0096 nS for a pair's 48 nS and
    0.019 nS for the 96 nS of one main EPSG. A rise there gets 0.02 nS, a
    pair's rise 0.01 nS as before, and the pre-pulse's size 0.01 nS.
    """
    assert check.TOLERANCES["rise"] == (0.0, 0.01)
    assert check.TOLERANCES["rise, one EPSG"] == (0.0, 0.02)
    assert check.TOLERANCES["pre-pulse"] == (0.0, 0.01)
    assert (
        2e-4 * 96.02 < check.allowed("rise, one EPSG", 15.8) < 2 * 2e-4 * 96.02
    )
    for t in franken_tables(check):
        kinds = {kind for row in t.rows(franken_results()) for _, kind in row}
        assert "rise" not in kinds, t.name
        assert kinds & {"rise, one EPSG", "pre-pulse"}, t.name
    stored = json.loads(STORED_436.read_text(encoding="utf-8"))
    for name, rows in stored.items():  # and the tables of Myoga's 60 nS not
        kinds = {kind for row in rows for _, kind in row}
        new = kinds & {"rise, one EPSG", "pre-pulse"}
        assert bool(new) == name.startswith("Franken's"), name


def stored_436(check):
    """Yields the tables of #436 with the stored run's rows in them."""
    stored = json.loads(STORED_436.read_text(encoding="utf-8"))
    for t in check.TABLES:
        if t.name in stored:
            rows = [[tuple(term) for term in row] for row in stored[t.name]]
            yield t._replace(rows=lambda _, rows=rows: iter(rows))


def test_the_stored_run_is_what_the_tables_of_436_print(check):
    """All 174 numbers, the same as printed: the stored run is the tables'."""
    page = check.pages()
    counts = {t.name: check.compare(t, page, {}) for t in stored_436(check)}
    assert counts == {
        "inhibition window, 60 nS": (60, []),
        "inhibition window, 60 nS at -90 mV": (24, []),
        "Franken's protocol": (18, []),
        "Franken's protocol, cells": (24, []),
        "Franken's protocol, sensitivity": (48, []),
    }


def test_no_number_of_the_436_tables_is_at_the_edge_of_its_tolerance(check):
    """Each keeps at least FLOORS_436 of the play that judge() gives it."""
    page, kinds, thin = check.pages(), set(), []
    for t in stored_436(check):
        body = check.table_rows(page, t.header, t.nth)[t.skip :]
        for i, (cells, row) in enumerate(zip(body, t.rows({}), strict=True), 1):
            shown = [x for c in cells[t.columns] for x in check.printed(c)]
            for j, (old, (new, kind)) in enumerate(
                zip(shown, row, strict=True), 1
            ):
                if old is None:
                    assert new is None
                    continue
                half = 0.5 * 10**-old.digits
                room = (
                    check.allowed(kind, old.value) + half - abs(new - old.value)
                )
                kinds.add(kind)
                if room < FLOORS_436[kind]:
                    thin.append((t.name, i, j, old.value, new, room))
    assert kinds == set(FLOORS_436)
    assert not thin


def test_the_values_of_a_run_are_stored_and_nothing_is_compared(
    check, tmp_path, monkeypatch, capsys
):
    """--values with --runs: only those scripts, and only their tables."""
    ran = []

    def run_scripts(out, names):
        ran.extend(names)
        return []

    monkeypatch.setattr(check, "run_scripts", run_scripts)
    monkeypatch.setattr(check, "unvouched", lambda out, names: [])
    monkeypatch.setattr(check, "load", lambda out, names: franken_results())
    monkeypatch.setattr(check._checks, "check_environment", lambda: None)
    target = tmp_path / "values.json"
    check.main(
        [
            *("--out-dir", str(tmp_path / "out")),
            *("--runs", "franken_prepulse"),
            *("--values", str(target)),
        ]
    )
    assert ran == ["franken_prepulse"]
    found = json.loads(target.read_text(encoding="utf-8"))
    assert sorted(found) == sorted(t.name for t in franken_tables(check))
    assert found["Franken's protocol"][0][0] == [15.8, "rise, one EPSG"]
    assert "saved the numbers of 3 tables" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        check.main(["--runs", "franken_prepulse"])
