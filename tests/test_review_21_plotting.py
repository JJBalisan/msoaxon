"""plotting.load finds and reads what plotting.save wrote (review f21b).

Older than 2.1: a name with a dot in it, such as plot.v1.2, lost its
last part in load, and the JSON was read in the computer's own encoding.
"""

import json
import os
import subprocess
import sys

import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")  # no window: Tk fails now and then

from msoaxon import plotting  # noqa: E402  (after the skip)

DATA = {"x": [1, 2], "unit": "µm", "name": "Ω and é"}


def figure():
    return plotting.plt.figure()


@pytest.mark.parametrize("name", ["plot.v1.2", "plot", "a.b.c", "run.5"])
@pytest.mark.parametrize("asked", ["", ".json", ".png", ".pdf", ".PNG"])
def test_load_reads_the_file_that_save_wrote(tmp_path, name, asked):
    paths = plotting.save(figure(), tmp_path / name, data=DATA)
    assert paths[-1] == tmp_path / f"{name}.json"
    found = plotting.load(tmp_path / f"{name}{asked}")
    assert {k: found[k] for k in DATA} == DATA


def test_a_figures_name_is_as_good_as_the_json(tmp_path):
    plotting.save(figure(), tmp_path / "plot.v1.2.png", data=DATA)
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "plot.v1.2.json",
        "plot.v1.2.pdf",
        "plot.v1.2.png",
    ]
    assert plotting.load(str(tmp_path / "plot.v1.2.pdf"))["unit"] == "µm"


READ = (
    "import sys, json\n"
    "from msoaxon import plotting\n"
    "found = plotting.load(sys.argv[1])\n"
    "print(json.dumps([found['unit'], found['name']]))\n"
)


def test_json_in_utf8_is_read_as_utf8_whatever_the_computer_uses(tmp_path):
    # as another program writes it; save itself writes ASCII only
    path = tmp_path / "plot.json"
    path.write_text(json.dumps(DATA, ensure_ascii=False), encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
    env |= {"LC_ALL": "C", "LANG": "C", "PYTHONCOERCECLOCALE": "0"}
    done = subprocess.run(
        [sys.executable, "-X", "utf8=0", "-c", READ, str(path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=env,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [DATA["unit"], DATA["name"]]


def test_save_writes_json_that_any_encoding_reads(tmp_path):
    path = plotting.save(figure(), tmp_path / "plot", data=DATA)[-1]
    assert path.read_bytes().isascii()
