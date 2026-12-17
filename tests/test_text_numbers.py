"""scripts/text_numbers.py: its quotes are on the page, and it compares (#28).

The nightly run computes every section; here only the cheapest one is.
"""

import importlib.util
import json
import pathlib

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
        ("us", "167.2", 168.24, False, True),
        ("us", "167.2", 168.26, False, False),
        ("=", "0.08", 0.0832, True, True),
        ("=", "0.08", 0.0851, False, False),
        ("<", "0.3", 0.22, True, True),
        ("<", "0.3", 0.36, False, False),
        ("mV", "-206.5", -206.6, False, True),
        ("nS", "48.01", float("nan"), False, False),
    ],
)
def test_compare(tn, kind, old, new, same, within):
    assert tn.compare(kind, old, new) == (same, within)


def test_a_number_outside_its_tolerance_fails_the_run(
    tn, tmp_path, monkeypatch, capsys
):
    quote = "(compartment 45) settles about {=} mV away"
    args = ["--workers", "1", "--out-dir", str(tmp_path)]
    for value, known, fails in ((0.92, {}, False), (1.2, {}, True)):
        sections = {"drift": (lambda value=value: [value], (quote,))}
        monkeypatch.setattr(tn, "SECTIONS", sections)
        monkeypatch.setattr(tn, "KNOWN", known)
        if fails:
            with pytest.raises(SystemExit, match="1"):
                tn.main(args)
            assert "OUTSIDE" in capsys.readouterr().out
        else:
            tn.main(args)
        (row,) = json.loads((tmp_path / "text_numbers.json").read_text())[
            "drift"
        ]
        assert (row["printed"], row["computed"]) == ("0.9", value)
    monkeypatch.setattr(tn, "KNOWN", {("drift", 1): "waits"})
    tn.main(args)
    assert "waits" in capsys.readouterr().out


def test_the_quick_run_agrees_with_the_page(tn, tmp_path):
    tn.main(["--quick", "--workers", "1", "--out-dir", str(tmp_path)])
    record = json.loads((tmp_path / "text_numbers.json").read_text())
    assert all(x["same"] for x in record["two_parameters"])
