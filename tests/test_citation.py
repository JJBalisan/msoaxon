"""CITATION.cff names the latest release in the changelog."""

import datetime
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.repository("CITATION.cff")
def test_citation_names_the_latest_release():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    version, day = re.search(
        r"^## (\d+\.\d+\.\d+) \((.+)\)$", changelog, re.M
    ).groups()
    date = datetime.datetime.strptime(day, "%d %b %Y").date()
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8").splitlines()
    assert f"version: {version}" in citation
    assert f"date-released: {date}" in citation
