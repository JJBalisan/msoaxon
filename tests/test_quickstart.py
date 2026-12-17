"""docs/quickstart and README's example run and print what the pages show."""

import pathlib
import re

import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[1]


def blocks(page, language):
    text = (ROOT / page).read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```$", text, re.M | re.S)


def printed_by(code, capsys):
    exec(compile(code, "example", "exec"), {})  # noqa: S102 -- our own page
    return capsys.readouterr().out


def test_the_quickstart_prints_what_its_page_shows(
    capsys, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    drawn = []
    monkeypatch.setattr(plt, "savefig", drawn.append)
    code = (ROOT / "docs" / "quickstart.py").read_text(encoding="utf-8")
    shown = "".join(blocks("docs/quickstart.md", "text"))
    assert printed_by(code, capsys) == shown
    assert drawn == ["first_spike.png"]
    plt.close()


def test_the_quickstarts_page_and_file_have_the_same_code():
    file = (ROOT / "docs" / "quickstart.py").read_text(encoding="utf-8")
    page = "".join(blocks("docs/quickstart.md", "python"))
    lines = [line for line in file.splitlines() if line]
    assert lines[1:] == [line for line in page.splitlines() if line]


def test_readmes_example_prints_what_it_shows(capsys):
    (code,) = blocks("README.md", "python")
    (shown,) = blocks("README.md", "text")
    assert printed_by(code, capsys) == shown
