"""Write or check the notice of the third-party code in msoaxon-core's wheels.

    python -I .github/third_party.py write
    python -I .github/third_party.py check

The extension is one file with the crates of rust/Cargo.lock compiled into it,
and their licences ask for their texts to go with it. The notice,
rust/THIRD-PARTY-LICENSES.txt, holds them for the five wheels; maturin puts it
into each wheel and into the crate's source package. `check` fails when the
notice is not the one that Cargo.lock and the crates give now: run `write`,
and read what changed.

The list is what `cargo tree` says is linked for each target: no build tools,
no procedural macros, no other platforms. The texts come from the crates, as
cargo unpacked them (`cargo fetch` first, if it is offline). Where a crate
offers a choice, the first of PREFERRED is taken. Everything else, such as a
crate without a text and the Rust standard library, is in
rust/third-party/sources.toml. A licence that is not in COMPATIBLE, a crate
without a text and a licence file that nothing accounts for are errors.
"""

import difflib
import json
import pathlib
import re
import subprocess
import sys
import tomllib

RUST = pathlib.Path(__file__).resolve().parents[1] / "rust"
NOTICE = RUST / "THIRD-PARTY-LICENSES.txt"
EXTRA = RUST / "third-party"
# the wheels' targets (wheels.yml, wheels-macos.yml), as rustc names them
TARGETS = {
    "linux-x86_64": "x86_64-unknown-linux-gnu",
    "linux-aarch64": "aarch64-unknown-linux-gnu",
    "windows-x86_64": "x86_64-pc-windows-msvc",
    "macos-arm64": "aarch64-apple-darwin",
    "macos-x86_64": "x86_64-apple-darwin",
}
# what to take where a crate offers a choice
PREFERRED = ("MIT", "BSD-2-Clause", "BSD-3-Clause", "Zlib", "Apache-2.0")
# May be part of a work under the GPL, version 3 (this project's licence):
# https://www.gnu.org/licenses/license-list.html. MPL-2.0 by its section 3.3,
# unless a file says "Incompatible With Secondary Licenses".
COMPATIBLE = {
    *PREFERRED,
    "Apache-2.0 WITH LLVM-exception",
    "MPL-2.0",
    "Unicode-3.0",
}
LICENCE_FILE = re.compile(
    r"(un)?licen[cs]e|copying|copyright|notice|patents", re.I
)

HEAD = """\
Third-party software in msoaxon-core
====================================

msoaxon-core is under the GNU General Public License, version 3 only:
see LICENSE.
Its compiled extension also contains the software listed here, which others
wrote and which keeps its own licence. Each entry gives the licence it is used
under and the number of its text below. Where a crate offers a choice of
licences, the one it is used under is given. The address is where its source
code is.

The list covers the wheels for Linux (x86_64, aarch64), Windows (x86_64) and
macOS (arm64, x86_64). An entry that is not in all five names those it is in.

Written by .github/third_party.py from rust/Cargo.lock: do not edit.
"""


def cargo(*args: str) -> str:
    """Returns what a cargo command prints, run in rust/."""
    return subprocess.run(  # noqa: S603
        ["cargo", *args, "--locked"],  # noqa: S607
        cwd=RUST,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        check=True,
    ).stdout


def linked() -> dict[tuple[str, str], list[str]]:
    """Returns the linked crates (name, version) with the wheels of each."""
    found: dict[tuple[str, str], list[str]] = {}
    for wheel, target in TARGETS.items():
        tree = cargo(
            *("tree", "--package", "msoaxon-core", "--target", target),
            *("--edges", "normal,no-proc-macro", "--prefix", "none"),
        )
        lines = {line.removesuffix(" (*)") for line in tree.splitlines()}
        for line in sorted(lines - {""}):
            name, version, *rest = line.split()
            # ours have a folder after the version
            if not (rest and name.startswith("msoaxon-")):
                key = (name, version.removeprefix("v"))
                wheels = found.setdefault(key, [])
                # cargo can print a crate's line in two forms
                if wheel not in wheels:
                    wheels.append(wheel)
    return found


def choose(expression: str) -> str:
    """Returns the licence to use a crate under, from its own expression."""
    options = re.split(r"\s+OR\s+|/", expression.strip("() "))
    for licence in PREFERRED:
        if licence in options:
            return licence
    raise ValueError(f"no licence to take from {expression!r}")


def compatible(expression: str) -> str:
    """Returns the expression if all its parts may go into a GPLv3 work."""
    if unknown := set(expression.split(" AND ")) - COMPATIBLE:
        raise ValueError(f"not known to fit the GPL: {sorted(unknown)}")
    return expression


# a source comment is a licence when it has both of these: a line that
# starts with a copyright claim, and the words that give the licence. Only
# the whole phrases of the usual notices count (MIT, Apache, BSD, MPL), so
# "Redistribution and use are prohibited" or a question whether a file is
# "licensed under MIT" is no grant. Any other wording is an error in read(),
# for a person to look at.
COPYRIGHT_LINE = re.compile(
    r"^\s*copyright\s*(\(c\)|\u00a9|\d{4})", re.I | re.M
)
GRANT = re.compile(
    r"permission\s+is\s+hereby\s+granted"
    # at the start of a line, and up to the word "License"
    r"|^\s*licensed\s+under\s+(?:[\w.+-]+,?\s+){1,8}?licen[cs]e\b"
    r"|redistribution\s+and\s+use\s+in\s+source\s+and\s+binary\s+forms"
    r"(?:,\s+with\s+or\s+without\s+modification,)?\s+are\s+permitted"
    r"|subject\s+to\s+the\s+terms\s+of\s+the\s+(?:[\w.+-]+\s+){1,6}?"
    r"licen[cs]e\b",
    re.I | re.M,
)


def read(path: pathlib.Path) -> str:
    """Returns a licence file, or a source file's first comment with one.

    That is the first block of `//` lines with a copyright line and a
    licence grant together: pyo3 0.30 has a line of its own above the one
    in src/buffer.rs. A comment with only a word like "permission" or
    "license" in it is not one, and a file without such a block is an
    error.
    """
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".rs":
        blocks, comment = [], []
        for line in [*text.splitlines(), ""]:
            if re.match(r"//(\s|$)", line):
                comment.append(line[2:].removeprefix(" "))
            elif comment:
                blocks.append("\n".join(comment))
                comment = []
        text = next(
            (b for b in blocks if COPYRIGHT_LINE.search(b) and GRANT.search(b)),
            "",
        )
        if not text:
            raise ValueError(
                f"no comment with a copyright line and a licence grant "
                f"in {path}"
            )
    elif not re.search("copyright|licen[cs]e|permission", text, re.I):
        raise ValueError(f"no licence in {path}")
    # form feeds and spaces at the ends of lines, which only make noise
    lines = [x.rstrip() for x in text.replace("\f", "\n").splitlines()]
    return "\n".join(lines).strip("\n")


def own_text(folder: pathlib.Path, licence: str) -> pathlib.Path | None:
    """Returns a crate's file with the text of the chosen licence, if any."""
    # by name: Windows sorts paths without their case, Linux with it
    files = sorted(folder.iterdir(), key=lambda p: p.name)
    files = [p for p in files if LICENCE_FILE.match(p.name)]
    word = licence.split("-", maxsplit=1)[0].lower()
    named = [p for p in files if re.search(rf"[-_.]{word}\b", p.name.lower())]
    whole = [p for p in files if re.fullmatch(r"licen[cs]e", p.stem.lower())]
    return next(iter(named or whole), None)


def unaccounted(
    folder: pathlib.Path, expression: str, used: set[str]
) -> list[str]:
    """Returns the licence files that are neither used nor an alternative."""
    words = {x.split("-")[0].lower() for x in re.split(r"\W*\s+|/", expression)}
    left = []
    for path in folder.iterdir():
        name = path.name.lower()
        if not LICENCE_FILE.match(name) or path.name in used:
            continue
        other = re.fullmatch(r"licen[cs]e[-_.](\w+)[-\w.]*", name)
        if other and other[1] in words - {"or", "and", "with"}:
            continue
        if "unlicense" in words and name in {"unlicense", "copying"}:
            continue
        left.append(path.name)
    return sorted(left)


class Texts:
    """The numbered texts; the same words get the same number."""

    def __init__(self) -> None:
        self.numbers: dict[str, int] = {}
        self.texts: list[str] = []
        self.users: list[list[str]] = []

    def add(self, text: str, user: str) -> int:
        """Returns the number of the text, which `user` is under."""
        words = " ".join(text.split())
        if words not in self.numbers:
            self.numbers[words] = len(self.texts) + 1
            self.texts.append(text)
            self.users.append([])
        number = self.numbers[words]
        if user not in self.users[number - 1]:
            self.users[number - 1].append(user)
        return number


def entry(name: str, licence: str, *numbers: int) -> str:
    """Returns a name with its licence and where to find the texts."""
    texts = "text" if len(numbers) == 1 else "texts"
    return f"{name}: {licence} ({texts} {', '.join(map(str, numbers))})"


def crate_entries(sources: dict, texts: Texts) -> list[str]:
    """Returns the list's entries for the crates of Cargo.lock."""
    metadata = json.loads(cargo("metadata", "--format-version", "1"))
    packages = {(p["name"], p["version"]): p for p in metadata["packages"]}
    given = {n: c for c in sources["crates"] for n in c["names"]}
    parts = {p["name"]: p for p in sources["parts"]}
    left_out = {(x["name"], x["file"]) for x in sources["left_out"]}
    entries = []
    for (name, version), wheels in sorted(linked().items()):
        package = packages[name, version]
        folder = pathlib.Path(package["manifest_path"]).parent
        full = f"{name} {version}"
        expression = package["license"] or ""
        licence = compatible(choose(expression))
        path = own_text(folder, licence)
        source = given.pop(full, None)
        if (path is None) == (source is None):
            raise ValueError(
                f"{full}: a text in the crate or in sources.toml, not "
                + ("both" if source else "neither")
            )
        number = texts.add(read(path or EXTRA / source["file"]), full)
        lines = [
            entry(full, licence, number),
            f"https://crates.io/crates/{name}/{version}",
        ]
        used = {path.name} if path else set()
        if part := parts.pop(name, None):
            licences = compatible(part["licence"])
            others = [texts.add(read(folder / f), full) for f in part["files"]]
            used.update(part["files"])
            lines.append(entry(f"with {part['note']}", licences, *others))
        used |= {file for crate, file in left_out if crate == name}
        if left := unaccounted(folder, expression, used):
            raise ValueError(f"{full}: say in sources.toml what {left} are")
        if len(wheels) < len(TARGETS):
            lines.append(f"only in: {', '.join(wheels)}")
        entries.append("\n    ".join(lines))
    if given or parts:
        raise ValueError(f"not linked any more: {[*given, *parts]}")
    return entries


def std_entries(sources: dict, texts: Texts) -> list[str]:
    """Returns the list's entries for the Rust standard library."""
    toolchain = (RUST / "rust-toolchain.toml").read_text(encoding="utf-8")
    channel = tomllib.loads(toolchain)["toolchain"]["channel"]
    if sources["std"]["rust"] != channel:
        raise ValueError(
            f"[std] in sources.toml is for Rust {sources['std']['rust']}, not "
            f"{channel}: compare its list and texts with the new library"
        )
    return [
        entry(
            part["name"],
            compatible(part["licence"]),
            texts.add(read(EXTRA / part["file"]), part["name"]),
        )
        + f"\n    {part['url']}"
        for part in sources["std"]["parts"]
    ]


def notice() -> str:
    """Returns the notice for the crates as they are now."""
    sources = tomllib.loads(
        (EXTRA / "sources.toml").read_text(encoding="utf-8")
    )
    texts = Texts()
    crates = crate_entries(sources, texts)
    std = std_entries(sources, texts)
    rust = sources["std"]["rust"]
    lines = [HEAD, "Crates\n------\n", *crates, ""]
    title = f"The Rust standard library, {rust}"
    lines += [title, "-" * len(title), "", *std]
    for number, (text, users) in enumerate(
        zip(texts.texts, texts.users, strict=True), 1
    ):
        title = f"Text {number}: {', '.join(users)}"
        lines += ["", "=" * 78, title, "=" * 78, "", text]
    return "\n".join(lines) + "\n"


def main(what: str) -> None:
    """Writes the notice, or compares it with the one in the repository."""
    new = notice()
    if what == "write":
        NOTICE.write_text(new, encoding="utf-8", newline="\n")
    elif what != "check":
        raise ValueError(f"write or check, not {what!r}")
    old = NOTICE.read_text(encoding="utf-8") if NOTICE.exists() else ""
    if old != new:
        lines = (old.splitlines(), new.splitlines(), NOTICE.name, "now")
        diff = "\n".join([*difflib.unified_diff(*lines, lineterm="")][:60])
        raise ValueError(
            f"{NOTICE.name} does not fit Cargo.lock: run "
            "`python -I .github/third_party.py write` and read the "
            f"difference, which starts\n{diff}"
        )


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (ValueError, OSError, subprocess.CalledProcessError) as err:
        sys.exit(f"third party: {err}")
