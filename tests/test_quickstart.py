"""docs/quickstart and README's example run and print what the pages show."""

import ast
import pathlib
import re
import subprocess
import sys
import textwrap

import matplotlib.pyplot as plt
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


def blocks(page, language):
    text = (ROOT / page).read_text(encoding="utf-8")
    return re.findall(rf"^```{language}\n(.*?)^```$", text, re.M | re.S)


def quickstart():
    """The file's code, and the output the page shows for each print.

    The code as the page has it: the imports, then what is in main().
    """
    text = (ROOT / "docs" / "quickstart.py").read_text(encoding="utf-8")
    imports, main = text.split("\n\n\ndef main():\n")
    main, start = main.split("\n\n\n")
    assert start == 'if __name__ == "__main__":\n    main()\n'
    code = f"{imports}\n\n{textwrap.dedent(main)}\n"
    return code, blocks("docs/quickstart.md", "text")[:-1]


def readme():
    (code,) = blocks("README.md", "python")
    (shown,) = blocks("README.md", "text")
    return code, shown.splitlines(keepends=True)


def prints(node):
    calls = (n.func for n in ast.walk(node) if isinstance(n, ast.Call))
    return any(isinstance(f, ast.Name) and f.id == "print" for f in calls)


# One result per test: without Rust a whole example takes 20 s or more, and a
# test may take 30 (check_durations.py).
@pytest.mark.repository("docs/")
@pytest.mark.parametrize("number", range(4))
@pytest.mark.parametrize("example", [quickstart, readme])
def test_an_example_prints_what_its_page_shows(
    example, number, capsys, monkeypatch
):
    code, shown = example()
    tree = ast.parse(code)
    results = [node for node in tree.body if prints(node)]
    assert len(results) == len(shown) == 4
    results.remove(results[number])  # leave out the others
    tree.body = [node for node in tree.body if node not in results]
    drawn = []
    monkeypatch.setattr(plt, "savefig", drawn.append)
    plt.switch_backend("agg")  # no window
    exec(compile(tree, "example", "exec"), {})  # noqa: S102 -- our own page
    plt.close("all")
    assert capsys.readouterr().out == shown[number]
    assert drawn == (["first_spike.png"] if example is quickstart else [])


@pytest.mark.repository("docs/")
def test_the_quickstarts_page_and_file_have_the_same_code():
    code, _ = quickstart()
    page = "".join(blocks("docs/quickstart.md", "python")[:-1])
    lines = [line for line in code.splitlines() if line]
    assert lines[1:] == [line for line in page.splitlines() if line]


def many_runs(tmp_path, code):
    """Runs a script as a user does, on two cores."""
    script = tmp_path / "mine.py"
    script.write_text(code.replace("0.2])", "0.2], workers=2)"), "utf-8")
    return subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.repository("docs/")
def test_the_example_with_many_runs_prints_what_the_page_shows(tmp_path):
    code = blocks("docs/quickstart.md", "python")[-1]
    done = many_runs(tmp_path, code)
    assert done.returncode == 0, done.stderr
    assert done.stdout == blocks("docs/quickstart.md", "text")[-1]


@pytest.mark.repository("docs/")
def test_a_script_without_the_guard_is_told_so_at_the_end(tmp_path):
    code = blocks("docs/quickstart.md", "python")[-1]
    code = code.replace('if __name__ == "__main__":\n    main()', "main()")
    done = many_runs(tmp_path, code)
    assert done.returncode == 1
    last = done.stderr.splitlines()[-1]
    assert "BrokenProcessPool: no worker process could start" in last
    assert 'under `if __name__ == "__main__":`' in last
