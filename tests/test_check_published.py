"""scripts/check_published.py's reading and comparing; no model runs here.

The comparison with real runs is nightly.yml's `published` job.
"""

import math

import pytest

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
    assert values("none (falls to 800 Hz)") == [None]
    assert values("no spikes") == [None]
    assert values("—") == values("") == []


def rows_now(th=48.01, spike=-7.4, b=47.8):
    """What a run gives, with the page's values by default."""
    return [
        [
            (th, "threshold"),
            (48.81, "threshold"),
            (1.7, "±0.04"),
            (spike, "mV"),
            (13.3, "mV"),
        ],
        [(b, "threshold"), (None, "Hz")],
    ]


def compare(check, rows):
    return check.compare(table(check, rows, skip=1), PAGE, {})


def test_equal_numbers_give_no_finding(check):
    assert compare(check, rows_now()) == (7, [])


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


@pytest.mark.parametrize("b", [None, math.nan])
def test_a_number_that_became_none_is_outside(check, b):
    _, (finding,) = compare(check, rows_now(b=b))
    assert finding.where == ("t", 2, 1) and finding.outside


def test_a_different_shape_is_an_error(check):
    with pytest.raises(ValueError, match="2 rows printed, 1 computed"):
        compare(check, rows_now()[:1])
    with pytest.raises(ValueError, match="row 2: 2 numbers printed, 1"):
        compare(check, [rows_now()[0], [(47.8, "threshold")]])


def test_every_table_is_found_on_the_page(check):
    page = (check.REPO / "PYTHON.md").read_text(encoding="utf-8")
    for t in check.TABLES:
        body = check.table_rows(page, t.header, t.nth)[t.skip :]
        for cells in body:
            assert any(check.printed(c) for c in cells[t.columns]), t.name
    sizes = {
        t.name: len(check.table_rows(page, t.header, t.nth))
        for t in check.TABLES
    }
    for name, row, _ in check.KNOWN:
        assert row <= sizes[name]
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


def results(check, monkeypatch, tmp_path, flips, now):
    """Makes main() compare one made-up table."""
    page = tmp_path / "PYTHON.md"
    page.write_text(PAGE, encoding="utf-8")
    saved = {"benchmark_search": {"total": {"mismatches": flips}}}
    monkeypatch.setenv("MSOAXON_MODE", "native")  # main sets it: undo that
    monkeypatch.setattr(check, "REPO", tmp_path)
    monkeypatch.setattr(check._fast, "effective", lambda mode: mode)
    monkeypatch.setattr(check, "load", lambda _: saved)
    monkeypatch.setattr(
        check, "TABLES", [table(check, rows_now(**now), skip=1)]
    )
    return ["--reuse", "--out-dir", str(tmp_path)]


def test_the_exit_status(check, monkeypatch, tmp_path, capsys):
    args = results(check, monkeypatch, tmp_path, 0, {"th": 48.02})
    check.main(args)
    assert "48.01 printed, 48.02 now" in capsys.readouterr().out
    args = results(check, monkeypatch, tmp_path, 1, {})
    with pytest.raises(SystemExit, match="1"):
        check.main(args)
    args = results(check, monkeypatch, tmp_path, 0, {"th": 49.0})
    with pytest.raises(SystemExit, match="1"):
        check.main(args)
    monkeypatch.setattr(check, "KNOWN", {("t", 1, 1): "understood"})
    check.main(args)
    assert "understood" in capsys.readouterr().out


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
