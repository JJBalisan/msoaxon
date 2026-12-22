"""The third-party licences in msoaxon-core's wheels, and their two checks.

test.yml runs `third_party.py check`, which needs cargo and the crates; here
is what can be checked without them.
"""

import base64
import hashlib
import importlib.util
import pathlib
import re
import tomllib
import zipfile

import pytest

pytestmark = pytest.mark.repository(".github")
ROOT = pathlib.Path(__file__).resolve().parents[1]
RUST = ROOT / "rust"
DIST = "msoaxon_core-2.0.0.dist-info"


def load(name):
    path = ROOT / ".github" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


third_party = load("third_party")
wheel_contents = load("wheel_contents")


def test_the_notice_lists_crates_of_the_lock_file():
    notice = (RUST / "THIRD-PARTY-LICENSES.txt").read_text(encoding="utf-8")
    crates = notice.split("The Rust standard library")[0]
    listed = re.findall(r"^(\S+ \d\S*): .+ \(texts? \d", crates, re.M)
    lock = tomllib.loads((RUST / "Cargo.lock").read_text(encoding="utf-8"))
    locked = {f"{p['name']} {p['version']}" for p in lock["package"]}
    assert len(listed) > 80
    assert set(listed) <= locked
    # the one whose licence asks for its text beside a binary
    assert "numpy 0.25.0" in listed
    text = " ".join(notice.split())
    assert "Copyright (c) 2017, Toshiki Teramura" in text
    assert "Redistributions in binary form must reproduce" in text


def test_the_standard_library_s_list_is_for_our_compiler():
    toolchain = (RUST / "rust-toolchain.toml").read_text(encoding="utf-8")
    sources = (RUST / "third-party/sources.toml").read_text(encoding="utf-8")
    channel = tomllib.loads(toolchain)["toolchain"]["channel"]
    assert tomllib.loads(sources)["std"]["rust"] == channel


@pytest.mark.parametrize(
    ("expression", "licence"),
    [
        ("Zlib OR Apache-2.0 OR MIT", "MIT"),
        ("MIT/Apache-2.0", "MIT"),
        ("Unlicense OR MIT", "MIT"),
        ("BSD-2-Clause", "BSD-2-Clause"),
        ("LGPL-2.1-or-later OR Apache-2.0", "Apache-2.0"),
    ],
)
def test_the_permissive_side_of_a_choice(expression, licence):
    assert third_party.choose(expression) == licence


@pytest.mark.parametrize(
    "expression", ["", "GPL-2.0-only", "MIT AND CC-BY-3.0"]
)
def test_an_unknown_licence_stops_it(expression):
    with pytest.raises(ValueError, match="no licence to take"):
        third_party.choose(expression)


def test_a_part_that_does_not_fit_the_gpl_stops_it():
    assert third_party.compatible("MPL-2.0 AND BSD-3-Clause")
    with pytest.raises(ValueError, match="CC-BY-3.0"):
        third_party.compatible("MIT AND CC-BY-3.0")


def test_a_licence_file_nobody_accounts_for_is_found(tmp_path):
    for name in ("LICENSE-MIT", "LICENSE-APACHE", "COPYING.LAPACK.BSD"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    left = third_party.unaccounted(
        tmp_path, "MIT OR Apache-2.0", {"LICENSE-MIT"}
    )
    assert left == ["COPYING.LAPACK.BSD"]


def record(files):
    lines = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        lines.append(f"{name},sha256={digest.decode().rstrip('=')},{len(data)}")
    return "\n".join([*lines, f"{DIST}/RECORD,,", ""]).encode()


def files():
    """The files of a good wheel, but for RECORD."""
    return {
        "msoaxon_core/msoaxon_core.pyd": b"\0/cargo/registry/src/x/y.rs\0",
        f"{DIST}/licenses/LICENSE": (RUST / "LICENSE").read_bytes(),
        f"{DIST}/licenses/THIRD-PARTY-LICENSES.txt": (
            RUST / "THIRD-PARTY-LICENSES.txt"
        ).read_bytes(),
    }


def wheel(tmp_path, inside, listed=None):
    path = tmp_path / "msoaxon_core-2.0.0-cp311-abi3-win_amd64.whl"
    with zipfile.ZipFile(path, "w") as z:
        for name, data in inside.items():
            z.writestr(name, data)
        z.writestr(f"{DIST}/RECORD", record(listed or inside))
    return path


def test_a_good_wheel_passes(tmp_path):
    wheel_contents.check(wheel(tmp_path, files()))


@pytest.mark.parametrize("change", ["missing", "older"])
def test_a_wheel_without_the_notice_fails(tmp_path, change):
    inside = files()
    name = f"{DIST}/licenses/THIRD-PARTY-LICENSES.txt"
    data = inside.pop(name)
    if change == "older":
        inside[name] = data.replace(b"numpy 0.25.0", b"numpy 0.24.0")
    with pytest.raises(ValueError, match="THIRD-PARTY-LICENSES.txt is missing"):
        wheel_contents.check(wheel(tmp_path, inside))


def test_a_record_that_does_not_fit_fails(tmp_path):
    inside = files()
    listed = {**inside, "msoaxon_core/msoaxon_core.pyd": b"another"}
    with pytest.raises(ValueError, match="RECORD is wrong on"):
        wheel_contents.check(wheel(tmp_path, inside, listed))
