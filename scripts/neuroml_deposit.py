"""Builds the folder of NeuroML files that is published (#86).

Every variant of scripts/export_neuroml.py, with a README, the licence, the
metadata that Zenodo and GitHub read, and a list of checksums; and the same
files as one zip, since Zenodo takes at most 100 files in an upload.
docs/design/neuroml-deposit.md has the steps of publishing.

    uv run scripts/neuroml_deposit.py --doi 10.5281/zenodo.1234567

Names, affiliation, ORCID iD, licence and the papers' DOIs are read from
CITATION.cff, the agreement with msoaxon from docs/models.md. Without
--preview nothing is written unless the folder can be published as it is. It
needs a checkout: the source package has neither of the two files.

The same version gives the same bytes: no file holds a date, a path or the
name of a computer.
"""

import argparse
import hashlib
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import textwrap
import zipfile
from typing import Any, NamedTuple

import msoaxon

REPO = pathlib.Path(__file__).resolve().parents[1]
CHECKSUMS = "SHA256SUMS"
GAP = "TO FILL IN"
OPTIONAL = ("affiliation", "orcid", "doi")  # what --without can leave out
ZIP_TIME = (1980, 1, 1, 0, 0, 0)  # the earliest a zip can hold
# For NEURON's variable step: goes into <Simulation> of a LEMS file. The test in
# NEURON uses this very text.
CVODE = (
    '<Meta for="neuron" method="cvode" abs_tolerance="1e-9" '
    'rel_tolerance="1e-9"/>'
)
FAMILIES = {
    "two": "Two compartments: soma and axon node {node}",
    "multi": "45 compartments",
    "dendrites": "45 compartments and two dendrites",
}
SETTINGS = {  # the end of a variant's name: what it changes
    "goldwyn": "the settings of Goldwyn et al. 2019 (`GOLDWYN_2019`)",
    "scott_na": "Na inactivation after Scott et al. 2010 (`SCOTT_2010_NA`)",
    "klt_to_m": "the axon's KLT channel replaced by M (Kv7)",
    "kv7_deprivation_klt_density": (
        "Kv7 deprivation, M at the density of the KLT it replaces"
    ),
    "kv7_deprivation_jing_21.9nS": "Kv7 deprivation, 21.9 nS of M in total",
}


class Author(NamedTuple):
    """An author of CITATION.cff; "" for what the file does not give."""

    family: str
    given: str
    affiliation: str
    orcid: str  # without https://orcid.org/


class Citation(NamedTuple):
    """What the deposit takes from CITATION.cff."""

    blocks: dict[str, str]  # top-level key -> its lines
    authors: list[Author]
    dois: list[str]  # of the papers, in the file's order

    def value(self, key: str) -> str:
        """Returns a top-level value that is a single line, or folded."""
        text = self.blocks[key].partition(":")[2]
        return " ".join(text.replace(">-", "", 1).split()).strip("\"'")


def read_citation(text: str) -> Citation:
    """Reads CITATION.cff, which has only the plain YAML that this knows.

    Raises:
        ValueError: If there is no author with both names.
    """
    blocks = {
        m[1]: m[0]
        for m in re.finditer(r"^([\w-]+):.*\n(?:[ -].*\n)*", text, re.M)
    }
    authors = []
    for entry in re.split(r"^  - ", blocks["authors"], flags=re.M)[1:]:
        found = dict(re.findall(r"^ *([\w-]+): *(.+?) *$", entry, re.M))
        found = {key: value.strip("\"'") for key, value in found.items()}
        if not {"family-names", "given-names"} <= set(found):
            raise ValueError("CITATION.cff has an author without both names")
        authors.append(
            Author(
                found["family-names"],
                found["given-names"],
                found.get("affiliation", ""),
                found.get("orcid", "").removeprefix("https://orcid.org/"),
            )
        )
    if not authors:
        raise ValueError("CITATION.cff has no author")
    dois = re.findall(r"^ +doi: *(\S+)$", blocks["references"], re.M)
    return Citation(blocks, authors, dois)


def exporter() -> Any:
    """Loads scripts/export_neuroml.py."""
    path = REPO / "scripts" / "export_neuroml.py"
    spec = importlib.util.spec_from_file_location("export_neuroml", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up
    spec.loader.exec_module(module)
    return module


def _git(*args: str) -> str:
    """Returns the output of a git command in the checkout."""
    return subprocess.run(  # noqa: S603
        ["git", "-C", str(REPO), *args],  # noqa: S607
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def not_the_release(version: str, citation: Citation) -> list[str]:
    """Returns why the files would not be those of the release `version`."""
    out = []
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        out.append(f"the installed msoaxon {version} is not a release")
    if pathlib.Path(msoaxon.__file__).resolve().parents[1] != REPO:
        out.append("the installed msoaxon is not the one of this checkout")
    if f"v{version}" not in _git("tag", "--points-at", "HEAD").split():
        out.append(f"the checkout is not at the tag v{version}")
    if _git("status", "--porcelain", "--untracked-files=no").strip():
        out.append("files of the checkout are changed")
    if citation.value("version") != version:
        out.append(
            f"CITATION.cff names version {citation.value('version')}, "
            f"not {version}"
        )
    return out


def missing(
    citation: Citation, doi: str, without: tuple[str, ...]
) -> list[str]:
    """Returns the gaps: what is not known and not left out on purpose."""
    known = {
        "affiliation": all(a.affiliation for a in citation.authors),
        "orcid": all(a.orcid for a in citation.authors),
        "doi": bool(doi),
    }
    return [key for key in OPTIONAL if not known[key] and key not in without]


def agreement(models: str) -> str:
    """Returns the measured agreement from the text of docs/models.md.

    Raises:
        ValueError: If the table or the paragraph on NEURON is not there.
    """
    section = models.partition("### NeuroML export")[2].partition("\n### ")[0]
    table = re.search(r"^\| Protocol \|.*\n(?:\|.*\n)+", section, re.M)
    neuron = re.search(r"^NEURON [\d.]+ \(.*\n(?:.+\n)*", section, re.M)
    if not (table and neuron):
        raise ValueError("docs/models.md: no table of EDEN or no NEURON text")
    return f"""Largest difference from msoaxon's voltage in EDEN 0.2.3 [mV],
over all variants and saved compartments, at a time step of 1 and 0.5 us:

{table[0]}
EDEN uses a first-order method, so with synaptic inputs the difference halves
with the time step. The large ones are on the steep rise of the axon's spike.

{neuron[0]}
The table was measured against the `"exact"` mode of msoaxon 1.x, a solver
that version 2 no longer has. msoaxon's tests repeat the EDEN runs with the
solver of version 2, and pass within limits of about twice the table's
numbers. The runs in NEURON are made by hand."""


def readme(
    ex: Any,
    version: str,
    citation: Citation,
    doi: str,
    gaps: list[str],
    problems: list[str],
) -> str:
    """Returns the deposit's README."""
    rows = []
    for name, variant in ex.VARIANTS.items():
        ending = next((s for s in SETTINGS if name.endswith(s)), None)
        model = FAMILIES[variant.family].format(node=variant.node)
        setting = SETTINGS[ending] if ending else "default"
        rows.append(f"| `{name}` | {model} | {setting} |")
    repository = citation.value("repository-code")
    tag = f"{repository}/tree/v{version}"
    if doi:
        where = f" https://doi.org/{doi}"
    else:
        where = f" {GAP}: doi" if "doi" in gaps else ""
    who = "; ".join(f"{a.family}, {a.given}" for a in citation.authors)
    draft = ""
    if problems or gaps:
        lines = [*problems, *(f"no {gap} is given" for gap in gaps)]
        draft = (
            "**PREVIEW, NOT FOR PUBLICATION:**\n\n"
            + "\n".join(f"- {line}" for line in lines)
            + "\n\n"
        )
    papers = "\n".join(f"- https://doi.org/{d}" for d in citation.dois)
    return f"""# {title(citation)}

{draft}{textwrap.fill(abstract(version), 80)}

- NeuroML: version 2.3.1
- Tag of msoaxon: `v{version}`, {tag}
- Made with its script `scripts/neuroml_deposit.py`

## The models

Each folder is one variant and is complete in itself.

| Folder | Model | Settings |
|---|---|---|
{chr(10).join(rows)}

In a folder:

- `*.cell.nml` is the cell. Read its notes: they say what the variant changes
  and which values are not measured ones.
- `{ex.CHANNEL_FILE}` has the ion channels, at 35 C.
- `*.net.nml` are the inputs: none (`rest`), a current step of 1000 pA
  (`step`), and pairs of synaptic inputs just below and just above the
  threshold (`pair_below`, `pair_above`). With dendrites, also one input in each
  dendrite (`bilateral_below`, `bilateral_above`).
- `LEMS_*.xml` runs one of them and saves voltages, in V against s.

With [jNeuroML](https://github.com/NeuroML/jNeuroML) and NEURON:

    jnml LEMS_step.xml -neuron -nogui -run

The files ask for a fixed time step of {1000 * ex.TIME_STEP:g} us. For the close
agreement with msoaxon that is given below, NEURON needs its variable step: add
this line after the opening `<Simulation ...>` tag of the LEMS file.

    {CVODE}

A spike of the axon is read from its voltage minus the soma's, at least 10 mV,
not from a fixed voltage.

## Agreement with msoaxon

{agreement((REPO / "docs/models.md").read_text(encoding="utf-8"))}

## How to cite

{who}. {title(citation)}, version {version}.{where}

`CITATION.cff` has the same reference. Please also cite the papers that the
models come from:

{papers}

## Licence

{citation.value("license")}, as msoaxon: see `LICENSE`. The two-compartment
model started from the TwoCompartmentModel code of Goldwyn, Remme and Rinzel,
which is under the same licence. The copyright notices are in the README of
msoaxon: {repository}/blob/v{version}/README.md#licence

## Checksums

    shasum -a 256 -c {CHECKSUMS}
"""


def title(citation: Citation) -> str:
    """Returns the deposit's title."""
    return f"{citation.value('title')}: the models as NeuroML 2 files"


def abstract(version: str) -> str:
    """Returns the description, one paragraph."""
    return (
        "Two models of the axon of a medial superior olive (MSO) neuron as "
        "NeuroML 2 files: one with 45 compartments (after Lehnert et al. "
        "2014), also with dendrites, and one with two (after Goldwyn et al. "
        f"2019), each with several settings. Made by msoaxon {version}."
    )


def citation_file(
    version: str, citation: Citation, doi: str, gaps: list[str]
) -> str:
    """Returns the deposit's own CITATION.cff.

    A gap is a comment, so that the file of a preview is valid too.
    """
    blocks = citation.blocks
    references = blocks["references"].partition("\n")[2]
    return "".join(
        [
            blocks["cff-version"],
            "message: If you use these files, please cite them as below.\n",
            blocks["type"],
            f'title: "{title(citation)}"\n',
            f"abstract: >-\n  {abstract(version)}\n",
            blocks["authors"],
            *(f"# {GAP}: {gap}\n" for gap in gaps),
            f"doi: {doi}\n" if doi else "",
            blocks["license"],
            f"version: {version}\n",
            "references:\n",
            f"  - type: software\n    title: {citation.value('title')}\n",
            re.sub("^", "    ", blocks["authors"].rstrip(), flags=re.M),
            f"\n    {blocks['repository-code']}    version: {version}\n",
            "    notes: The package that made these files\n",
            references,
        ]
    )


def zenodo_file(version: str, citation: Citation, gaps: list[str]) -> str:
    """Returns .zenodo.json: the record's fields as Zenodo names them.

    Zenodo reads it when it archives a GitHub release, and then ignores
    CITATION.cff. For an upload by hand it is the text to copy.
    """
    creators = []
    for a in citation.authors:
        creator = {"name": f"{a.family}, {a.given}"}
        for key in ("affiliation", "orcid"):
            if value := getattr(a, key):
                creator[key] = value
            elif key in gaps:
                creator[key] = f"{GAP}: {key}"
        creators.append(creator)
    made_from = [f"{citation.value('repository-code')}/tree/v{version}"]
    made_from += re.findall(
        r"^ +repository-code: *(\S+)$", citation.blocks["references"], re.M
    )
    related = [
        {
            "identifier": url,
            "relation": "isDerivedFrom",
            "resource_type": "software",
        }
        for url in made_from
    ] + [
        {
            "identifier": doi,
            "relation": "references",
            "resource_type": "publication-article",
        }
        for doi in citation.dois
    ]
    record = {
        "title": title(citation),
        "upload_type": "software",
        "description": abstract(version),
        "creators": creators,
        "version": version,
        "access_right": "open",
        "license": citation.value("license").lower(),  # Zenodo's ids are
        "related_identifiers": related,
    }
    return json.dumps(record, indent=2, ensure_ascii=False) + "\n"


def write_checksums(folder: pathlib.Path) -> None:
    """Writes SHA256SUMS over every other file of the folder."""
    lines = [
        f"{hashlib.sha256((folder / name).read_bytes()).hexdigest()}  {name}\n"
        for name in names(folder)
        if name != CHECKSUMS
    ]
    (folder / CHECKSUMS).write_text(
        "".join(lines), encoding="utf-8", newline="\n"
    )


def names(folder: pathlib.Path) -> list[str]:
    """Returns the paths of a folder's files, sorted alike on any system."""
    return sorted(
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file()
    )


def write_zip(folder: pathlib.Path, target: pathlib.Path, top: str) -> None:
    """Packs the folder as `top`, whatever its own name is.

    Uncompressed: zlib's versions differ in the bytes they make.
    """
    with zipfile.ZipFile(target, "x", zipfile.ZIP_STORED) as z:
        for name in names(folder):
            info = zipfile.ZipInfo(f"{top}/{name}", ZIP_TIME)
            info.create_system = 3  # Unix, also when made on Windows
            info.external_attr = 0o100644 << 16
            z.writestr(info, (folder / name).read_bytes())


def build(
    folder: pathlib.Path,
    citation: Citation,
    doi: str,
    gaps: list[str],
    problems: list[str],
) -> pathlib.Path:
    """Writes the folder and, next to it, its zip; returns the zip's path.

    Raises:
        FileExistsError: If either is there already.
    """
    archive = folder.with_name(folder.name + ".zip")
    if archive.exists():
        raise FileExistsError(archive)
    version = msoaxon.__version__
    ex = exporter()
    # LICENSE is read as text: a checkout on Windows may have other line ends
    texts = {
        "README.md": readme(ex, version, citation, doi, gaps, problems),
        "LICENSE": (REPO / "LICENSE").read_text(encoding="utf-8"),
        "CITATION.cff": citation_file(version, citation, doi, gaps),
        ".zenodo.json": zenodo_file(version, citation, gaps),
        ".gitattributes": "* -text\n",  # git keeps the bytes, and the sums
    }
    folder.mkdir(parents=True)
    for name, variant in ex.VARIANTS.items():
        ex.export(folder / name, variant)
    for name, text in texts.items():
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    write_checksums(folder)
    write_zip(folder, archive, f"msoaxon-neuroml-{version}")
    return archive


def _doi(text: str) -> str:
    """Returns a DOI as 10.x/y, also from its address."""
    doi = text.removeprefix("https://doi.org/")
    if not re.fullmatch(r"10\.\d{4,9}/[\w.()/-]+", doi):
        raise argparse.ArgumentTypeError(f"not a DOI: {text}")
    return doi


def run(argv: list[str] | None = None) -> None:
    """Runs the command line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        help="a new folder (default: msoaxon-neuroml-VERSION)",
    )
    ap.add_argument("--doi", type=_doi, help="the DOI reserved on Zenodo")
    ap.add_argument(
        "--without",
        nargs="+",
        choices=OPTIONAL,
        default=[],
        help="publish without these",
    )
    ap.add_argument(
        "--preview",
        action="store_true",
        help="build it also if it cannot be published, and mark it so",
    )
    args = ap.parse_args(argv)
    version = msoaxon.__version__
    folder = args.out_dir or pathlib.Path(f"msoaxon-neuroml-{version}")
    try:
        text = (REPO / "CITATION.cff").read_text(encoding="utf-8")
    except FileNotFoundError:
        ap.error("needs a checkout of the repository (no CITATION.cff)")
    citation, doi = read_citation(text), args.doi or ""
    problems = not_the_release(version, citation)
    gaps = missing(citation, doi, tuple(args.without))
    if (problems or gaps) and not args.preview:
        ap.error(
            "not ready to publish (--preview builds it anyway):\n"
            + "\n".join(
                [f"  {p}" for p in problems] + [f"  no {g} given" for g in gaps]
            )
        )
    try:
        archive = build(folder, citation, doi, gaps, problems)
    except FileExistsError as err:
        ap.error(f"{err.filename or err} is there already")
    print(f"{len(names(folder))} files in {folder}, and {archive}")
    print(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}")


if __name__ == "__main__":
    run()
