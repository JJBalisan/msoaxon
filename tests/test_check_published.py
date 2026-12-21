"""scripts/check_published.py's reading and comparing; no model runs here.

The comparison with real runs is nightly.yml's `published` job.
"""

import json
import math
import pathlib
import re

import pytest

pytestmark = pytest.mark.repository("PYTHON.md")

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
    page = (check.REPO / "PYTHON.md").read_text(encoding="utf-8")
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
            (tmp_path / "PYTHON.md").write_text(page, encoding="utf-8")
        reference = tmp_path / "counts.json"
        reference.write_text(json.dumps({"counts": exact or counts or {}}))
        total = {"mismatches": flips, "decisions": decisions}
        saved = saved | {"benchmark_search": {"total": total}}
        saved_run = {
            "mode": "native",
            "effective": "native",
            "result_sha256": "x",
        }
        monkeypatch.setattr(check, "read_provenance", lambda *_: saved_run)
        monkeypatch.setattr(check, "digest", lambda _: "x")
        monkeypatch.setenv("MSOAXON_MODE", "native")  # main sets it: undo that
        monkeypatch.setattr(check, "COUNTS", reference)
        monkeypatch.setattr(check._fast, "effective", lambda mode: mode)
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
    page = (check.REPO / "PYTHON.md").read_text(encoding="utf-8")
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
    saved = {"jing_deprivation": {"mode_requested": "native", "rows": rows}}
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


def test_it_refuses_to_run_without_native_mode(check, monkeypatch):
    monkeypatch.setattr(check._fast, "effective", lambda _: "exact")
    with pytest.raises(SystemExit, match="2"):
        check.main([])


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


def test_results_of_another_mode_are_refused(check, run):
    saved = {"axon_geometry": {"meta": {"mode": "native"}}}
    assert run([], saved) == 0
    saved["axon_geometry"]["meta"]["mode"] = "exact"
    assert run([], saved) == "not from native mode: axon_geometry (exact)"


def save_run(check, out, name, **kw):
    """What run_scripts saves beside a run, with these fields changed."""
    result = check.result_file(out, name)
    result.parent.mkdir(exist_ok=True)
    result.write_text("{}", encoding="utf-8")
    found = {
        "result_sha256": check.digest(result),
        "mode": "exact",
        "effective": "exact",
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


def test_counts_are_only_recorded_from_exact_mode(check, monkeypatch, tmp_path):
    results = {"event_protocols": {"mode": "native"}, "initiation_site": {}}
    for name in check.COUNTED:
        save_run(check, tmp_path, name)
    monkeypatch.setattr(check, "COUNTS", tmp_path / "counts.json")
    monkeypatch.setattr(check, "load", lambda *_: results)
    monkeypatch.setattr(check, "counts", lambda _: {"a": [1]})
    args = ["--record-counts", "--reuse", "--out-dir", str(tmp_path)]
    assert exits(check, args) == "not from exact mode: event_protocols (native)"
    assert not check.COUNTS.exists()
    results["event_protocols"]["mode"] = "exact"
    assert exits(check, args) == 0
    saved = json.loads(check.COUNTS.read_text(encoding="utf-8"))
    assert saved["counts"] == {"a": [1]}
    assert saved["provenance"]["mode"] == "exact"


def record(check, monkeypatch, tmp_path):
    """The exit of --record-counts --reuse on what tmp_path holds."""
    results = {"event_protocols": {"mode": "exact"}, "initiation_site": {}}
    monkeypatch.setattr(check, "COUNTS", tmp_path / "counts.json")
    monkeypatch.setattr(check, "load", lambda *_: results)
    monkeypatch.setattr(check, "counts", lambda _: {"a": [1]})
    args = ["--record-counts", "--reuse", "--out-dir", str(tmp_path)]
    return exits(check, args)


def test_a_native_initiation_site_is_not_a_baseline(
    check, monkeypatch, tmp_path
):
    # initiation_site.py saves no mode of its own
    for name in check.COUNTED:
        save_run(check, tmp_path, name)
    save_run(
        check, tmp_path, "initiation_site", mode="native", effective="native"
    )
    message = record(check, monkeypatch, tmp_path)
    assert message == "not from exact mode: initiation_site (native)"
    assert not check.COUNTS.exists()


def test_a_run_without_provenance_is_not_recorded(check, monkeypatch, tmp_path):
    for name in check.COUNTED:
        save_run(check, tmp_path, name)
    (tmp_path / "coincidence_window" / "provenance.json").unlink()
    message = record(check, monkeypatch, tmp_path)
    assert "coincidence_window (no provenance.json)" in message
    assert not check.COUNTS.exists()


def test_a_run_that_fell_back_is_not_recorded(check, monkeypatch, tmp_path):
    for name in check.COUNTED:
        save_run(check, tmp_path, name)
    save_run(check, tmp_path, "inhibition_window", effective="native")
    assert "inhibition_window (native)" in record(check, monkeypatch, tmp_path)


def test_a_run_outside_counted_is_checked_for_its_mode(
    check, monkeypatch, tmp_path
):
    # resonance.py saves no mode of its own
    for name in check.SCRIPTS:
        save_run(check, tmp_path, name, mode="native", effective="native")
    save_run(check, tmp_path, "resonance", mode="native", effective="exact")
    reference = tmp_path / "counts.json"
    reference.write_text(json.dumps({"counts": {}}))
    saved = {"benchmark_search": {"total": {"mismatches": 0, "decisions": 1}}}
    monkeypatch.setenv("MSOAXON_MODE", "native")
    monkeypatch.setattr(check, "COUNTS", reference)
    monkeypatch.setattr(check._fast, "effective", lambda mode: mode)
    monkeypatch.setattr(check, "load", lambda _: saved)
    monkeypatch.setattr(check, "counts", lambda _: {})
    monkeypatch.setattr(check, "TABLES", [])
    monkeypatch.setattr(check, "REPO", tmp_path)
    (tmp_path / "PYTHON.md").write_text("", encoding="utf-8")
    args = ["--reuse", "--out-dir", str(tmp_path)]
    assert exits(check, args) == "not from native mode: resonance (exact)"


def test_the_counts_keep_the_provenance_of_each_run(
    check, monkeypatch, tmp_path
):
    for name in check.COUNTED:
        save_run(check, tmp_path, name)
    save_run(check, tmp_path, "inhibition_window", commit="e" * 40, basis="why")
    assert record(check, monkeypatch, tmp_path) == 0
    saved = json.loads(check.COUNTS.read_text(encoding="utf-8"))
    runs = saved["provenance"]["runs"]
    assert set(runs) == set(check.COUNTED)
    assert runs["inhibition_window"]["commit"] == "e" * 40
    assert runs["inhibition_window"]["basis"] == "why"
    assert runs["jing_deprivation"]["commit"] == "c" * 40
    assert runs["jing_deprivation"]["main"] == "d" * 40


def test_a_run_from_a_dirty_checkout_is_not_recorded(
    check, monkeypatch, tmp_path
):
    for name in check.COUNTED:
        save_run(check, tmp_path, name)
    save_run(check, tmp_path, "event_protocols", dirty=True)
    assert "event_protocols" in record(check, monkeypatch, tmp_path)


def test_run_scripts_saves_the_mode_each_run_got(check, monkeypatch, tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "good.py").write_text("print('fine')")
    monkeypatch.setattr(check, "REPO", tmp_path)
    monkeypatch.setattr(check, "SCRIPTS", {"good": ["good.py"]})
    monkeypatch.setattr(check._fast, "effective", lambda _: "exact")
    assert check.run_scripts(tmp_path, ["good"], "native") == []
    saved = check.read_provenance(tmp_path, "good")
    assert (saved["mode"], saved["effective"]) == ("native", "exact")
    assert check.wrong_modes(tmp_path, ["good"], "native") == ["good (exact)"]
    assert check.wrong_modes(tmp_path, ["none"], "native") == [
        "none (no provenance.json)"
    ]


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


def test_a_result_written_again_is_not_the_run_that_was_saved(
    check, monkeypatch, tmp_path
):
    # initiation_site.py --json over an exact run's path, in native mode
    for name in check.COUNTED:
        save_run(check, tmp_path, name)
    path = check.result_file(tmp_path, "initiation_site")
    path.write_text('{"native": true}', encoding="utf-8")
    message = record(check, monkeypatch, tmp_path)
    assert message == (
        "not from exact mode: "
        "initiation_site (result changed since its provenance)"
    )
    assert not check.COUNTS.exists()


def test_a_run_saved_without_a_digest_is_not_trusted(
    check, monkeypatch, tmp_path
):
    for name in check.COUNTED:
        save_run(check, tmp_path, name)
    save_run(check, tmp_path, "event_protocols", result_sha256=None)
    assert "event_protocols (result" in record(check, monkeypatch, tmp_path)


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
    monkeypatch.setattr(check._fast, "effective", lambda mode: mode)
    assert check.run_scripts(tmp_path, ["good"]) == []
    assert check.wrong_modes(tmp_path, ["good"], "native") == []
    (tmp_path / "good" / "good.json").write_text('{"again": 1}')
    assert check.wrong_modes(tmp_path, ["good"], "native") == [
        "good (result changed since its provenance)"
    ]


def test_a_failing_git_leaves_the_provenance_unknown(check, monkeypatch):
    monkeypatch.setattr(check, "git", lambda *_: None)
    saved = check.run_provenance("native")
    assert (saved["commit"], saved["dirty"]) == ("unknown", "unknown")


@pytest.mark.parametrize(
    "fault", [{"commit": "unknown"}, {"dirty": "unknown"}, {"commit": "abc"}]
)
def test_only_a_known_clean_commit_is_recorded(
    check, monkeypatch, tmp_path, fault
):
    for name in check.COUNTED:
        save_run(check, tmp_path, name)
    save_run(check, tmp_path, "jing_deprivation", **fault)
    message = record(check, monkeypatch, tmp_path)
    assert message == "not from a known, clean commit: jing_deprivation"
    assert not check.COUNTS.exists()


@pytest.mark.repository(".github")
def test_the_published_job_writes_where_git_ignores():
    root = pathlib.Path(__file__).resolve().parents[1]
    workflow = (root / ".github/workflows/nightly.yml").read_text("utf-8")
    out = re.search(r"check_published\.py --out-dir (\S+)", workflow)[1]
    ignored = (root / ".gitignore").read_text("utf-8").split()
    assert out.split("/")[0] + "/" in ignored  # else the checkout is dirty
