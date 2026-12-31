"""Builds the folder of NeuroML files that is published (#86).

Every variant of scripts/export_neuroml.py, with a README, the licence, the
metadata that Zenodo and GitHub read, and a list of checksums; and the same
files as one zip, since Zenodo takes at most 100 files in an upload.

    uv run scripts/neuroml_deposit.py --doi 10.5281/zenodo.1234567

The names, the papers' DOIs and the package's address are read from
CITATION.cff, the agreement with msoaxon from docs/models.md. The author's
ORCID iD and affiliation are ORCID and AFFILIATION below and nowhere else:
they go into the folder's files, once in each, and not into the package's
own CITATION.cff. The licence is LICENCE, whatever another file of the
repository says. Without --preview nothing is written unless the folder can be
published as it is. It needs a checkout: the source package has neither of
the two files.

The same version gives the same bytes on the same computer: no file holds a
date, a path or the name of a computer. msoaxon's own curves are computed, so
their last digits can differ between processors.

Publishing is done by the owner, by hand; nothing here uploads anything.

 1. In a clean clone, `git checkout vX.Y.Z` of a release, then
    `uv sync --locked --group neuroml` and
    `uv run --no-sync pytest -n 2 -rs tests/test_export_neuroml.py
    tests/test_neuroml_deposit.py`. Only the runs in NEURON may be skipped.
 2. Run the comparison in NEURON (below): no test may be skipped.
 3. On Zenodo, start a new upload, answer that you have no DOI, and press
    "Get a DOI now!". Build the folder and the zip with that DOI.
 4. Copy the folder and run `omv all` in the copy (below): the limits of its
    checks were measured with 2.0.0rc2, not with the release. If one fails,
    do not publish: measure again and set the limits anew.
 5. Create a new, empty, public repository on your GitHub account and push the
    contents of the folder to it, with the hidden files. Clone it afresh and
    run `shasum -a 256 -c SHA256SUMS` in the clone.
 6. Upload the zip to the draft on Zenodo, copy the fields from .zenodo.json
    and choose the licence: it starts as CC BY 4.0. Read the draft and
    publish. Zenodo lets files be corrected for 30 days; after that a change
    is a new version with a new DOI.
 7. Log in to https://v2.opensourcebrain.org/repositories, press "Add new
    repository", give the GitHub address, and run one LEMS file there.
 8. Add the DOI and both addresses to README.md and docs/models.md of
    msoaxon in a pull request, and close #86.

Do not switch on Zenodo's archiving of GitHub releases for the new repository
as well: it would make a second record with another DOI.

The comparison in NEURON needs Java, and NEURON and jNeuroML in an
environment of their own:

    uv venv --python 3.13 nrn
    uv pip install --python nrn neuron==9.0.2 pyneuroml==1.3.25
    export PATH="$PWD/nrn/bin:$PATH" NEURON_HOME="$PWD/nrn"
    export JNEUROML_JAR="$(find "$PWD/nrn" -name 'jNeuroML-*.jar')"
    .venv/bin/python -m pytest -n 2 -rs tests/test_neuroml_deposit.py -k neuron

With `OSBModelValidation==0.4.3` in the same environment, `omv all` in a copy
of the built folder runs the folder's own checks (its README says what they
are): 32 runs. A copy, since the runs leave their files behind.
"""

import argparse
import dataclasses
import functools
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

import numpy as np

import msoaxon
from msoaxon import multi, two

REPO = pathlib.Path(__file__).resolve().parents[1]
CHECKSUMS = "SHA256SUMS"
GAP = "TO FILL IN"
REQUIRED = ("affiliation", "orcid")  # never left out
# The author's, as the owner gave them on 31 Dec 2026, for the deposit only.
# The affiliation may change before publication: change it here, or give
# --affiliation for one build.
ORCID = "0000-0002-9423-9244"
AFFILIATION = "Independent researcher"
OPTIONAL = ("doi",)  # what --without can leave out
# The owner's decision: version 3 only. An SPDX id, which CITATION.cff takes;
# Zenodo's id is the same in lower case (its table has no "gpl-3.0").
LICENCE = "GPL-3.0-only"
LICENCE_NAME = "GNU General Public License, version 3 only"
ZIP_TIME = (1980, 1, 1, 0, 0, 0)  # the earliest a zip can hold
# For NEURON's variable step: goes into <Simulation> of a LEMS file. The test in
# NEURON uses this very text.
CVODE = (
    '<Meta for="neuron" method="cvode" abs_tolerance="1e-9" '
    'rel_tolerance="1e-9"/>'
)
# OMV's engine. Its plain "jNeuroML" refuses a cell of several compartments;
# its engines for EDEN were not tried.
OMV_ENGINE = "jNeuroML_NEURON"
# The limits of the checks for OMV, relative to msoaxon's value, as OMV takes
# them. OMV runs the LEMS files as they are: NEURON at a fixed step of 0.5 us,
# and so to first order. Measured on 31 Dec 2026 with OMV 0.4.3, jNeuroML
# 0.14.0 and NEURON 9.0.2 against msoaxon 2.0.0rc2, over all 16 variants:
# - the voltage at the end of `rest` agrees in every digit that NEURON writes,
#   0.00001 mV. The limit is 0.00001 of the voltage, 0.0007 mV, which leaves
#   room for another version of NEURON and another processor;
# - the axon's spike is 2.2 to 7.9 us later than msoaxon's, at most 0.00144
#   of its time (two_node5_goldwyn; the others at most 0.0008). The limit is
#   twice that, 0.003 of the time: 16 us.
REST_TOLERANCE = "0.00001"  # text: PyYAML reads 1e-05 as a string
SPIKE_TOLERANCE = "0.003"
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
    """An author of CITATION.cff; the rest is "" until the script gives it."""

    family: str
    given: str
    affiliation: str = ""
    orcid: str = ""  # without https://orcid.org/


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
        authors.append(Author(found["family-names"], found["given-names"]))
    if not authors:
        raise ValueError("CITATION.cff has no author")
    dois = re.findall(r"^ +doi: *(\S+)$", blocks["references"], re.M)
    return Citation(blocks, authors, dois)


@functools.cache
def exporter() -> Any:
    """Loads scripts/export_neuroml.py, once."""
    path = REPO / "scripts" / "export_neuroml.py"
    spec = importlib.util.spec_from_file_location("export_neuroml", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look themselves up
    spec.loader.exec_module(module)
    return module


@functools.cache
def own_run(name: str, protocol: str) -> tuple[np.ndarray, np.ndarray]:
    """Returns msoaxon's own run of one protocol of a variant.

    It starts where the NeuroML files start: the 45-compartment model with
    its gates at their steady state, not at the package's rounded ones. Kept
    for the process, since the curves and the checks for OMV both need it.

    Returns:
        The times [ms] and the membrane voltages [mV], one column for each
        compartment that the LEMS file saves.
    """
    ex = exporter()
    variant = ex.VARIANTS[name]
    p = variant.protocols()[protocol]
    drive = (p.stim, p.start, p.stop, p.amp)
    saved = np.array(ex.recorded(variant)) - 1
    if variant.family == "two":
        t, x = two.two_cpt(
            *(*drive, variant.node, "active-full", p.t_end, variant.v0, 1),
            **variant.knobs,
        )
        return t, x[:, saved]
    mem = variant.membrane()
    if mem.y0_gates is None:
        at_rest = np.full(mem.morph.n, variant.v0)
        gates = multi._gates_at(at_rest, mem.na_vhalf)
        mem = dataclasses.replace(mem, y0_gates=gates)
    first, second = p.nodes
    t, x = multi.mso_axon(
        *(*drive, 3, "active-full", p.t_end, variant.v0, first),
        mem=mem,
        input_node2=second if p.stim == "EPSGbilateral" else None,
    )
    return t, x[:, saved]


def curve_table(version: str, name: str, protocol: str) -> str:
    """Returns msoaxon's own curves of one run as a table.

    Tab-separated, one row for each point of the solver, which steps as
    finely as the voltages change: the time [ms] with 9 decimals and one
    voltage [mV] with 3 for each saved compartment. The solver's smallest
    steps are about 5e-8 ms, so with 7 decimals two rows could get the same
    time. The first lines, with "#", give the version and the units.
    """
    saved = exporter().recorded(exporter().VARIANTS[name])
    t, v = own_run(name, protocol)
    lines = [
        f"# msoaxon {version}: its own run of {protocol} for {name}",
        "# time [ms], then the membrane voltage [mV] of compartment "
        + ", ".join(map(str, saved)),
        "\t".join(["# t_ms", *(f"v{k}_mV" for k in saved)]),
    ]
    lines += [
        "\t".join([f"{time:.9f}", *(f"{x:.3f}" for x in row)])
        for time, row in zip(t, np.round(v, 3) + 0.0, strict=True)
    ]
    return "\n".join(lines) + "\n"


def spike_time(t: np.ndarray, v: np.ndarray, threshold: float) -> float:
    """Returns when v rises through threshold [ms], between two samples.

    OMV's "threshold" detection gives the first sample above it; at the LEMS
    files' step that is at most 0.5 us later.

    Raises:
        ValueError: Unless v rises through the threshold exactly once.
    """
    rises = np.flatnonzero((v[:-1] <= threshold) & (v[1:] > threshold))
    if len(rises) != 1:
        raise ValueError(f"{len(rises)} rises through {threshold} mV")
    i = rises[0]
    part = (threshold - v[i]) / (v[i + 1] - v[i])
    return float(t[i] + part * (t[i + 1] - t[i]))


def omv_files(version: str, name: str) -> dict[str, str]:
    """Returns a variant's files for OMV, name -> text.

    One .mep with msoaxon's own values and two .omt, each a run of a LEMS
    file in NEURON: the voltage at the end of `rest` in the soma and in the
    last saved compartment of the axon, and the time of the axon's spike in
    `pair_above` there. OMV finds a spike in one voltage by a fixed
    threshold, so the threshold is halfway between that voltage's largest
    values in `pair_below` and `pair_above`: only the higher pair passes it.
    """
    saved = exporter().recorded(exporter().VARIANTS[name])
    axon = 1 if len(saved) == 2 else saved.index(45)
    _, rest = own_run(name, "rest")
    _, below = own_run(name, "pair_below")
    t, above = own_run(name, "pair_above")
    low, high = below[:, axon].max(), above[:, axon].max()
    threshold = round(float(low + high) / 2, 1)
    spike = spike_time(t, above[:, axon], threshold)

    def observed(file: str, column: int) -> str:
        return (
            "        file:\n"
            f"          path: {file}.dat\n"
            f"          columns: [0, {column + 1}]\n"
            "          scaling: [1000, 1000]\n"  # from s and V
        )

    def omt(protocol: str, experiments: str) -> str:
        return (
            f"# A check of {name} for OMV; README.md says what it checks.\n"
            f"target: LEMS_{protocol}.xml\n"
            f"engine: {OMV_ENGINE}\n"
            "mep: .test.mep\n"
            f"experiments:\n{experiments}"
        )

    mep = (
        f"# msoaxon {version}'s own values for {name}, in ms and mV.\n"
        f"system: msoaxon {name}\n"
        "experiments:\n"
    )
    resting = ""
    for column in (0, axon):
        title = f"rest, compartment {saved[column]}"
        value = float(rest[-1, column])
        mep += f"  {title}:\n    expected:\n      resting: {value:.5f}\n"
        resting += (
            f"  {title}:\n    observables:\n      resting:\n"
            + observed("rest", column)
            + f"        tolerance: {REST_TOLERANCE}\n"
        )
    title = f"pair_above, compartment {saved[axon]}"
    mep += f"  {title}:\n    expected:\n      spike times: [{spike:.4f}]\n"
    spiking = (
        f"  {title}:\n    observables:\n      spike times:\n"
        + observed("pair_above", axon)
        + "        spike detection:\n"
        "          method: threshold\n"
        f"          threshold: {threshold}\n"
        f"        tolerance: {SPIKE_TOLERANCE}\n"
    )
    return {
        ".test.mep": mep,
        ".test.rest.jnmlnrn.omt": omt("rest", resting),
        ".test.pair_above.jnmlnrn.omt": omt("pair_above", spiking),
    }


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
    return [
        key
        for key in (*REQUIRED, *OPTIONAL)
        if not known[key] and key not in without
    ]


def authors_block(authors: list[Author]) -> str:
    """Returns the authors as the `authors:` block of a CITATION.cff."""
    lines = ["authors:\n"]
    for a in authors:
        lines.append(f"  - given-names: {a.given}\n")
        lines.append(f"    family-names: {a.family}\n")
        if a.affiliation:
            quoted = json.dumps(a.affiliation, ensure_ascii=False)
            lines.append(f"    affiliation: {quoted}\n")
        if a.orcid:
            lines.append(f'    orcid: "https://orcid.org/{a.orcid}"\n')
    return "".join(lines)


def licence_differences(texts: dict[str, str]) -> list[str]:
    """Returns where the deposit's own files do not say LICENCE.

    Args:
        texts: The files that the script writes itself, name -> text.
    """
    out = []
    if "Version 3, 29 June 2007" not in texts["LICENSE"][:200]:
        out.append("LICENSE is not the text of the GPL, version 3")
    for name in ("README.md", "CITATION.cff", ".zenodo.json"):
        # indented in CITATION.cff: the licence of a work that is referred to
        lines = [x for x in texts[name].splitlines() if x[:4].strip()]
        said = re.findall(r"GPL-3\.0[\w-]*", "\n".join(lines), re.I)
        if not said or {x.lower() for x in said} != {LICENCE.lower()}:
            out.append(f"{name} says {sorted(set(said)) or 'nothing'}")
    return out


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
The table was measured against the numpy equations under scipy's BDF, which
msoaxon held while its solver was ported and version 2 no longer has.
msoaxon's tests repeat the EDEN runs with the solver of version 2, and pass
within limits of about twice the table's numbers. The runs in NEURON are made
by hand."""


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
    owner = " and ".join(f"{a.given} {a.family}" for a in citation.authors)
    draft = ""
    if problems or gaps:
        lines = [*problems, *(f"no {gap} is given" for gap in gaps)]
        draft = (
            "**PREVIEW, NOT FOR PUBLICATION:**\n\n"
            + "\n".join(f"- {line}" for line in lines)
            + "\n\n"
        )
    papers = "\n".join(f"- https://doi.org/{d}" for d in citation.dois)
    matlab = textwrap.fill(
        "- The MATLAB code of the 45-compartment model, which follows Lehnert "
        f"et al. 2014, was built by {owner} and Madison Shoraka during a "
        "summer research internship supervised by Joshua H. Goldwyn.",
        80,
        subsequent_indent="  ",
    )
    package = textwrap.fill(
        f"- msoaxon, the Python package that made these files, is by {owner}.",
        80,
        subsequent_indent="  ",
    )
    # the years of the package's own notice, which is in its README
    own = (REPO / "README.md").read_text(encoding="utf-8")
    years = re.search(r"^Copyright \(C\) (\d{4}-\d{4}) ", own, re.M)[1]
    notice = textwrap.fill(
        f"Copyright (C) {years} {owner} and the msoaxon contributors. Parts "
        "of the two-compartment model: copyright (C) 2018 Joshua H. Goldwyn, "
        "Michiel W. H. Remme and John Rinzel.",
        80,
    )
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
- `msoaxon_*.tsv` are msoaxon's own voltages for the same runs, and
  `.test.mep` and `.test.*.omt` are checks for OMV: see below.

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

## msoaxon's own curves

`msoaxon_NAME.tsv` in a folder is what msoaxon {version} itself computes for
the run of `LEMS_NAME.xml`: the time in ms and the membrane voltage in mV of
the compartments that the LEMS file saves, separated by tabs. A row is a point
of msoaxon's solver, which steps as finely as the voltages change, so the rows
are not evenly spaced. The lines that start with `#` give the version, the
units and the columns. The 45-compartment model starts as the NeuroML files
do, with its gates at their steady state.

## Checks for OMV

`.test.mep` and `.test.*.omt` in a folder are for
[OMV](https://github.com/OpenSourceBrain/osb-model-validation), the checker of
Open Source Brain. With OMV, jNeuroML and NEURON installed, in this folder:

    omv all

Each model has two runs in NEURON, compared with msoaxon's own values:

- `rest`: the voltage at the end, in the soma and at the end of the axon,
  within {REST_TOLERANCE} of the value (0.0007 mV);
- `pair_above`: the time at which the voltage at the end of the axon rises
  through a threshold, within {SPIKE_TOLERANCE} of the value (16 us). The
  threshold is halfway between that voltage's largest values in `pair_below`
  and `pair_above`, so that only the higher pair passes it.

OMV runs the LEMS files as they are, at the fixed step, where NEURON uses a
first-order method. Measured with OMV 0.4.3, jNeuroML 0.14.0 and NEURON 9.0.2
against msoaxon 2.0.0rc2, for every model: the voltage at the end of `rest`
agreed in every digit that NEURON writes (0.00001 mV), and the axon's spike
came 2.2 to 7.9 us later than msoaxon's, at most 0.0015 of its time. The limit
of the time is twice that. The height of the spike is not checked: at this
step it is up to 11 mV off (see above).

## How to cite

{who}. {title(citation)}, version {version}.{where}

`CITATION.cff` has the same reference. Please also cite the papers that the
models come from:

{papers}

## Credits

- The two-compartment model started from the MATLAB code of Joshua H. Goldwyn,
  Michiel W. H. Remme and John Rinzel for their paper of 2019,
  https://github.com/jhgoldwyn/TwoCompartmentModel, which is under the GNU
  General Public License, version 3.
{matlab}
{package}

## Licence

{notice}

{LICENCE_NAME} (`{LICENCE}`): see `LICENSE`.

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
    authors = authors_block(citation.authors)
    # the package's entry has the names alone: one place for the rest
    names = authors_block([Author(a.family, a.given) for a in citation.authors])
    references = blocks["references"].partition("\n")[2]
    return "".join(
        [
            blocks["cff-version"],
            "message: If you use these files, please cite them as below.\n",
            blocks["type"],
            f'title: "{title(citation)}"\n',
            f"abstract: >-\n  {abstract(version)}\n",
            authors,
            *(f"# {GAP}: {gap}\n" for gap in gaps),
            f"doi: {doi}\n" if doi else "",
            f"license: {LICENCE}\n",
            f"version: {version}\n",
            "references:\n",
            f"  - type: software\n    title: {citation.value('title')}\n",
            re.sub("^", "    ", names.rstrip(), flags=re.M),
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
        "license": LICENCE.lower(),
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
        ValueError: If a file would name another licence than LICENCE, or
            a text that the files need is not found.
    """
    folder = folder.resolve()  # "." has no name to add ".zip" to
    archive = folder.parent / (folder.name + ".zip")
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
    if differences := licence_differences(texts):
        raise ValueError(
            f"not one licence, {LICENCE}: " + "; ".join(differences)
        )
    folder.mkdir(parents=True)
    for name, variant in ex.VARIANTS.items():
        ex.export(folder / name, variant)
        for protocol in variant.protocols():
            texts[f"{name}/msoaxon_{protocol}.tsv"] = curve_table(
                version, name, protocol
            )
        for file, text in omv_files(version, name).items():
            texts[f"{name}/{file}"] = text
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


def _orcid(text: str) -> str:
    """Returns an ORCID iD as 0000-0000-0000-0000, also from its address.

    The last character is a check digit, ISO 7064 MOD 11-2, as ORCID's
    "Structure of the ORCID Identifier" gives it.
    """
    orcid = text.removeprefix("https://orcid.org/")
    if not re.fullmatch(r"(\d{4}-){3}\d{3}[\dX]", orcid):
        raise argparse.ArgumentTypeError(f"not an ORCID iD: {text}")
    total = 0
    for digit in orcid.replace("-", "")[:-1]:
        total = (total + int(digit)) * 2
    check = (12 - total % 11) % 11
    if orcid[-1] != ("X" if check == 10 else str(check)):
        raise argparse.ArgumentTypeError(
            f"the check digit of the ORCID iD {text} is wrong: mistyped?"
        )
    return orcid


def _affiliation(text: str) -> str:
    """Returns an affiliation, which is one line with something in it."""
    if not text.strip() or "\n" in text:
        raise argparse.ArgumentTypeError("the affiliation is one line of text")
    return text.strip()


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
        "--affiliation",
        type=_affiliation,
        help=f"the author's affiliation, if no longer {AFFILIATION!r}",
    )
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
    try:
        orcid = _orcid(ORCID)
    except argparse.ArgumentTypeError as err:
        ap.error(str(err))
    owner, *others = citation.authors  # both are the first one's
    owner = owner._replace(
        affiliation=args.affiliation or AFFILIATION, orcid=orcid
    )
    citation = citation._replace(authors=[owner, *others])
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
    except ValueError as err:
        ap.error(str(err))
    print(f"{len(names(folder))} files in {folder}, and {archive}")
    print(f"{hashlib.sha256(archive.read_bytes()).hexdigest()}  {archive.name}")


if __name__ == "__main__":
    run()
