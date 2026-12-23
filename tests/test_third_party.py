"""The third-party licences in msoaxon-core's wheels, and their two checks.

test.yml runs `third_party.py check`, which needs cargo and the crates; here
is what can be checked without them.
"""

import base64
import hashlib
import importlib.util
import json
import pathlib
import re
import tomllib
import zipfile

import pytest

pytestmark = pytest.mark.repository(".github")
ROOT = pathlib.Path(__file__).resolve().parents[1]
if (ROOT / "PKG-INFO").exists():  # the scripts are loaded below, before marks
    pytest.skip("needs the repository: .github", allow_module_level=True)
RUST = ROOT / "rust"
DIST = "msoaxon_core-2.0.0.dist-info"
SBOM = f"{DIST}/sboms/msoaxon-core.cyclonedx.json"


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
    assert "numpy 0.30.0" in listed
    text = " ".join(notice.split())
    assert "Copyright (c) 2017, Toshiki Teramura" in text
    assert "Redistributions in binary form must reproduce" in text


def test_the_parts_under_a_licence_of_their_own_are_listed():
    """No file name in the crates gives these away: found by reading them."""
    sources = (RUST / "third-party/sources.toml").read_text(encoding="utf-8")
    parts = [part["name"] for part in tomllib.loads(sources)["parts"]]
    assert parts == ["faer", "pyo3", "wide"]
    notice = (RUST / "THIRD-PARTY-LICENSES.txt").read_text(encoding="utf-8")
    for note in (
        "with algorithms ported from Eigen, LAPACK, AMD and COLAMD:",
        "with the buffer module, by Daniel Grunwald:",
        "with functions from Agner Fog's vector class library:",
        "Copyright (c) 2017 Daniel Grunwald",
    ):
        assert note in notice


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


MIT_BLOCK = """\
// Copyright (c) 2017 Daniel Grunwald
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software, to deal in the Software without restriction.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND.
"""
MIT_TEXT = MIT_BLOCK.replace("// ", "").replace("//", "").strip("\n")


CLAIM = "// Copyright 2025 Example\n"


@pytest.mark.parametrize(
    "above",
    [
        "// Check permission before continuing\n",
        "// TODO https://github.com/PyO3/pyo3/issues/5487\n",
        "// The license of this crate is in LICENSE-MIT\n",
        "// copyright holders are named below\n",
        "// Copyright (c) 2020 A Person\n",  # a claim without a grant
        "// Permission is hereby granted to nobody yet\n",  # and the reverse
        "// see the copyright\n// and the licence, below\n",
        # 482: a claim with words that look like a grant and are none
        CLAIM + "// Redistribution and use are prohibited.\n",
        CLAIM + "// TODO: is this file licensed under MIT?\n",
        CLAIM + "// Licensed under nothing we know of.\n",
        CLAIM + "// Redistribution and use in source and"
        " binary forms are not permitted.\n",
        CLAIM + "// Not subject to the terms of use.\n",
    ],
)
def test_a_comment_above_the_licence_of_a_source_file_is_passed_by(
    tmp_path, above
):
    # 463: the first comment with "copyright", "license" or "permission" in
    # it was taken, and the real block below it missed
    source = tmp_path / "buffer.rs"
    source.write_text(
        f"{above}#![allow(dead_code)]\n{MIT_BLOCK}\n//! Docs\nfn f() {{}}\n",
        encoding="utf-8",
    )
    assert third_party.read(source) == MIT_TEXT


@pytest.mark.parametrize(
    "body",
    [
        "// Check permission before continuing\nfn f() {}\n",
        "// Copyright (c) 2020 A Person\nfn f() {}\n",
        # the two halves apart are not one notice
        "// Copyright (c) 2020 A Person\nfn f() {}\n"
        "// Permission is hereby granted, free of charge\n",
        "fn f() {}\n",
        CLAIM + "// Redistribution and use are prohibited.\n",
        CLAIM + "// TODO: is this file licensed under MIT?\n",
    ],
)
def test_a_source_file_without_a_whole_notice_stops_it(tmp_path, body):
    source = tmp_path / "lib.rs"
    source.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match="copyright line and a licence grant"):
        third_party.read(source)


@pytest.mark.parametrize(
    "block",
    [
        "// Copyright 2019 The Authors\n// Licensed under the Apache License,"
        " Version 2.0\n",
        "// Copyright \u00a9 2021 A Person\n//\n// Redistribution and use in "
        "source and binary forms are permitted.\n",
        "//   copyright (C) 2001 Someone\n// This Source Code Form is subject "
        "to the terms of the Mozilla Public License\n",
        "// Copyright 2018 A Person\n// Licensed under the MIT license\n",
        "// Copyright 2018 The Authors\n// Licensed under either of Apache "
        "License, Version 2.0\n// or MIT license, at your option.\n",
        "// Copyright (c) 2020 A Person\n// Redistribution and use in source "
        "and binary forms, with or without\n// modification, are permitted "
        "provided that the conditions are met.\n",
    ],
)
def test_the_notices_of_other_licences_are_taken(tmp_path, block):
    source = tmp_path / "lib.rs"
    source.write_text(f"// a note\n\n{block}fn f() {{}}\n", encoding="utf-8")
    assert (
        third_party.read(source)
        .splitlines()[0]
        .lower()
        .lstrip()
        .startswith("copyright")
    )


def test_a_licence_file_is_read_whole(tmp_path):
    text = tmp_path / "LICENSE-MIT"
    text.write_text("Permission is hereby granted  \n\fto all\n\n")
    assert third_party.read(text) == "Permission is hereby granted\n\nto all"
    (tmp_path / "NOTES").write_text("nothing of the kind\n")
    with pytest.raises(ValueError, match="no licence in"):
        third_party.read(tmp_path / "NOTES")


def test_a_licence_file_nobody_accounts_for_is_found(tmp_path):
    for name in ("LICENSE-MIT", "LICENSE-APACHE", "COPYING.LAPACK.BSD"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    left = third_party.unaccounted(
        tmp_path, "MIT OR Apache-2.0", {"LICENSE-MIT"}
    )
    assert left == ["COPYING.LAPACK.BSD"]


def test_a_crate_that_cargo_prints_twice_is_in_a_wheel_once(monkeypatch):
    tree = "sysctl v0.6.0\nsysctl v0.6.0 (again)\nmsoaxon-core v2 (rust)\n"
    monkeypatch.setattr(third_party, "cargo", lambda *args: tree)
    assert third_party.linked() == {
        ("sysctl", "0.6.0"): list(third_party.TARGETS)
    }


def record(files):
    lines = []
    for name, data in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        lines.append(f"{name},sha256={digest.decode().rstrip('=')},{len(data)}")
    return "\n".join([*lines, f"{DIST}/RECORD,,", ""]).encode()


def sbom(folder):
    """A bill of materials as maturin writes it, for a build in `folder`."""
    core = f"path+file://{folder}/rust#msoaxon-core@2.0.0"
    engine = f"path+file://{folder}/rust/msoaxon-engine#0.0.0"
    numpy = "registry+https://github.com/rust-lang/crates.io-index#numpy@0.30.0"
    parts = [{"bom-ref": f"{core} bin-target-0"}]
    return json.dumps(
        {
            "metadata": {"component": {"bom-ref": core, "components": parts}},
            "components": [
                {"bom-ref": engine},
                {"bom-ref": numpy, "author": "Toshiki <t@example.org>"},
            ],
            "dependencies": [
                {"ref": core, "dependsOn": [engine, numpy]},
                {"ref": engine},
            ],
        },
        indent=2,
    ).encode()


def files():
    """The files of a good wheel, but for RECORD."""
    return {
        "msoaxon_core/msoaxon_core.pyd": b"\0/cargo/registry/src/x/y.rs\0",
        f"{DIST}/licenses/LICENSE": (RUST / "LICENSE").read_bytes(),
        f"{DIST}/licenses/THIRD-PARTY-LICENSES.txt": (
            RUST / "THIRD-PARTY-LICENSES.txt"
        ).read_bytes(),
        SBOM: sbom("/msoaxon"),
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
        inside[name] = data.replace(b"numpy 0.30.0", b"numpy 0.29.0")
    with pytest.raises(ValueError, match="THIRD-PARTY-LICENSES.txt is missing"):
        wheel_contents.check(wheel(tmp_path, inside))


def test_a_record_that_does_not_fit_fails(tmp_path):
    inside = files()
    listed = {**inside, "msoaxon_core/msoaxon_core.pyd": b"another"}
    with pytest.raises(ValueError, match="RECORD is wrong on"):
        wheel_contents.check(wheel(tmp_path, inside, listed))


@pytest.mark.parametrize(
    "folder",
    [
        "/D:/a/msoaxon/msoaxon",
        "/home/runner/work/msoaxon/msoaxon",
        "/Users/runner/work/msoaxon/msoaxon",
    ],
)
def test_neutral_changes_the_bill_of_materials_only(tmp_path, folder):
    inside = {**files(), SBOM: sbom(folder)}
    path = wheel(tmp_path, inside)
    with zipfile.ZipFile(path) as z:
        before = [
            (i.filename, i.date_time, i.external_attr) for i in z.filelist
        ]
    with pytest.raises(ValueError, match="our crates are called"):
        wheel_contents.check(path)
    wheel_contents.neutral(path)
    wheel_contents.check(path)
    with zipfile.ZipFile(path) as z:
        after = [(i.filename, i.date_time, i.external_attr) for i in z.filelist]
        now = {n: z.read(n) for n in inside}
    assert after == before
    assert now == {**inside, SBOM: sbom("/msoaxon")}  # the author stays


@pytest.mark.parametrize(
    "path",
    [
        rb"C:\Users\runneradmin\.cargo\registry\src\faer",
        rb"D:\dev\cargo\registry\src\faer",
        b"/Users/runner/.cargo/registry/src/faer",
        b"/root/.cargo/registry/src/faer",
        b"/home/runner/work/msoaxon/msoaxon/rust/src/lib.rs",
        b"D:/a/msoaxon/msoaxon/rust/src/lib.rs",
    ],
)
def test_a_path_of_the_build_fails(tmp_path, path):
    inside = files()
    inside["msoaxon_core/msoaxon_core.pyd"] += path
    with pytest.raises(ValueError, match="holds a path of the build"):
        wheel_contents.check(wheel(tmp_path, inside))


def test_a_link_to_nothing_in_the_bill_of_materials_fails(tmp_path):
    inside = files()
    inside[SBOM] = inside[SBOM].replace(b'"ref": "path', b'"ref": "other')
    with pytest.raises(ValueError, match="nothing is called other"):
        wheel_contents.check(wheel(tmp_path, inside))
