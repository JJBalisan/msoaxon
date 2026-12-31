"""docs/quickstart and README's example run and print what the pages show."""

import ast
import multiprocessing
import pathlib
import re
import subprocess
import sys
import textwrap

import matplotlib.pyplot as plt
import pytest

from msoaxon import _pages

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
PRINTS = {quickstart: 5, readme: 4}  # the results that each one prints


@pytest.mark.repository("docs/")
@pytest.mark.parametrize(
    ("example", "number"),
    [(example, n) for example, count in PRINTS.items() for n in range(count)],
)
def test_an_example_prints_what_its_page_shows(
    example, number, capsys, monkeypatch
):
    code, shown = example()
    tree = ast.parse(code)
    results = [node for node in tree.body if prints(node)]
    assert len(results) == len(shown) == PRINTS[example]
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
    code = code.replace("0.2])", "0.2], workers=2)")
    assert ", cells)" in code  # msoaxon.batch, which has workers too
    code = code.replace(", cells)", ", cells, workers=2)")
    script.write_text(code, "utf-8")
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
@pytest.mark.parametrize("method", multiprocessing.get_all_start_methods())
def test_a_script_without_the_guard_is_told_so(tmp_path, method):
    code = blocks("docs/quickstart.md", "python")[-1]
    code = code.replace('if __name__ == "__main__":\n    main()', "main()")
    # forkserver's server loads the script itself on newer Pythons, and dies
    choose = f"multiprocessing.set_start_method({method!r}, force=True)"
    done = many_runs(tmp_path, f"import multiprocessing\n\n{choose}\n{code}")
    assert done.returncode == 1
    said = "BrokenProcessPool: no worker process could start"
    assert done.stderr.count(said) == 1, done.stderr
    assert 'has no `if __name__ == "__main__":` guard' in done.stderr
    assert (
        f'("Many runs at once" shows how, in {_pages.named("quickstart.md")})'
    ) in done.stderr
    assert _pages.url("quickstart.md") in done.stderr
