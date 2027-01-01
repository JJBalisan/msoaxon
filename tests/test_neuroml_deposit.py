"""The folder of NeuroML files that is published (#86).

The files of the models themselves are tested in test_export_neuroml.py. The
run in NEURON at the end needs NEURON, Java and jNeuroML's jar, and is skipped
unless JNEUROML_JAR names the jar; the script's docstring says how.
"""

import argparse
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import zipfile

import numpy as np
import pytest
import test_export_neuroml
import yaml

import msoaxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.repository(
    "CITATION.cff, README.md, docs/models.md, .git"
)
OWN = {
    ".gitattributes",
    ".zenodo.json",
    "CITATION.cff",
    "LICENSE",
    "README.md",
    "SHA256SUMS",
}
# ORCID's own example number, for the check digit; the author's is the script's
EXAMPLE = "0000-0002-1825-0097"
# what a variant's folder has besides its NeuroML files
ADDED = r"[\w.]+/(msoaxon_\w+\.tsv|\.test\.mep|\.test\.\w+\.jnmlnrn\.omt)"


@pytest.fixture
def deposit(load_script):
    return load_script("neuroml_deposit")


@pytest.fixture
def ready(deposit, monkeypatch):
    """The script at a release."""
    monkeypatch.setattr(deposit, "not_the_release", lambda *_: [])
    return deposit


def files(folder):
    return {
        p.relative_to(folder).as_posix(): p.read_bytes()
        for p in folder.rglob("*")
        if p.is_file()
    }


DOI = "10.5281/zenodo.1234567"


def test_the_folder_is_complete(ready, load_script, tmp_path):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    found = files(tmp_path / "d")
    ex = load_script("export_neuroml")
    ex.run(["--out-dir", str(tmp_path / "models")])
    models = files(tmp_path / "models")
    assert {n: found[n] for n in models} == models
    added = set(found) - OWN - set(models)
    assert added
    assert not [n for n in added if not re.fullmatch(ADDED, n)]
    sums = dict(
        reversed(line.split("  "))
        for line in found["SHA256SUMS"].decode().splitlines()
    )
    assert sums == {
        name: hashlib.sha256(data).hexdigest()
        for name, data in found.items()
        if name != "SHA256SUMS"
    }
    assert found["LICENSE"] == (ROOT / "LICENSE").read_bytes().replace(
        b"\r\n", b"\n"
    )
    texts = {name: data.decode() for name, data in found.items()}
    for name, text in texts.items():
        assert "\r" not in text, name
        assert ready.GAP not in text, name
        for private in (str(tmp_path), str(ROOT), str(pathlib.Path.home())):
            assert private not in text, name
    readme = texts["README.md"]
    assert "PREVIEW" not in readme
    for name in ex.VARIANTS:
        assert f"| `{name}` |" in readme
    for text in (
        f"`v{msoaxon.__version__}`",
        f"https://doi.org/{DOI}",
        "GPL-3.0-only",
        ready.CVODE,
        "https://doi.org/10.1371/journal.pcbi.1006476",
        "https://doi.org/10.1523/JNEUROSCI.4038-13.2014",
    ):
        assert text in readme


def test_the_readme_says_what_a_variant_changes(deposit, load_script):
    ex = load_script("export_neuroml")
    for name, variant in ex.VARIANTS.items():
        endings = [s for s in deposit.SETTINGS if name.endswith(s)]
        # a new variant needs its line: only the defaults have none
        assert len(endings) == bool(variant.knobs), name


def test_the_same_version_gives_the_same_bytes(ready, tmp_path):
    for folder in ("one", "two/other"):
        ready.run(["--out-dir", str(tmp_path / folder), "--doi", DOI])
    assert files(tmp_path / "one") == files(tmp_path / "two/other")
    one = (tmp_path / "one.zip").read_bytes()
    assert one == (tmp_path / "two/other.zip").read_bytes()


def test_the_zip_holds_the_folder(ready, tmp_path):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    top = f"msoaxon-neuroml-{msoaxon.__version__}/"
    with zipfile.ZipFile(tmp_path / "d.zip") as z:
        packed = {i.filename: z.read(i) for i in z.infolist()}
        assert {i.date_time[0] for i in z.infolist()} == {1980}
    assert packed == {
        top + name: data for name, data in files(tmp_path / "d").items()
    }


def test_zenodos_metadata(ready, tmp_path):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    record = json.loads((tmp_path / "d/.zenodo.json").read_text("utf-8"))
    assert record["creators"] == [
        {
            "name": "Balisanyuka-Smith, Julius John",
            "affiliation": "Independent researcher",
            "orcid": "0000-0002-9423-9244",  # bare, as Zenodo's examples
        }
    ]
    assert record["version"] == msoaxon.__version__
    # an id of Zenodo's table of licences, which has no "gpl-3.0":
    # https://zenodo.org/api/vocabularies/licenses/gpl-3.0-only (31 Dec 2026)
    assert record["license"] == "gpl-3.0-only"
    assert "contributors" not in record
    assert record["upload_type"] == "software"
    assert record["access_right"] == "open"
    for related in record["related_identifiers"]:
        assert related["relation"] in {"isDerivedFrom", "references"}


def test_the_deposits_citation_file(ready, tmp_path):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    own = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))
    new = yaml.safe_load((tmp_path / "d/CITATION.cff").read_text("utf-8"))
    assert new["doi"] == DOI
    assert new["version"] == msoaxon.__version__
    assert new["license"] == "GPL-3.0-only"
    assert [a["given-names"] for a in new["authors"]] == ["Julius John"]
    assert new["authors"][0]["affiliation"] == "Independent researcher"
    # a URL, as the format's schema asks; the package's own file has the same
    assert new["authors"][0]["orcid"] == f"https://orcid.org/{ready.ORCID}"
    assert own["authors"][0]["orcid"] == new["authors"][0]["orcid"]
    package, *papers = new["references"]
    # once in a file: the package's own entry has the names alone
    assert package["authors"] == [
        {"given-names": "Julius John", "family-names": "Balisanyuka-Smith"}
    ]
    assert package["repository-code"] == own["repository-code"]
    # the package's own, then the deposit's (tested below)
    assert papers[: len(own["references"])] == own["references"]


# Read on 1 Jan 2027 from PubMed (PMID 20147532 and 40244473) and from
# Crossref's record of each DOI, which agree; the titles as PubMed writes them.
SCOTT_2010 = {
    "type": "article",
    "title": (
        "Perisomatic voltage-gated sodium channels actively maintain linear "
        "synaptic integration in principal neurons of the medial superior "
        "olive"
    ),
    "authors": [
        {"given-names": "Luisa L.", "family-names": "Scott"},
        {"given-names": "Paul J.", "family-names": "Mathews"},
        {"given-names": "Nace L.", "family-names": "Golding"},
    ],
    "journal": "The Journal of Neuroscience",
    "volume": 30,
    "issue": 6,
    "start": 2039,
    "end": 2050,
    "year": 2010,
    "doi": "10.1523/JNEUROSCI.2385-09.2010",
}
JING_2025 = {
    "type": "article",
    "title": (
        "Axon initial segment plasticity caused by auditory deprivation "
        "degrades time difference sensitivity in a model of neural responses "
        "to cochlear implants"
    ),
    "authors": [
        {"given-names": "Anna", "family-names": "Jing"},
        {"given-names": "Sylvia", "family-names": "Xi"},
        {"given-names": "Ivan", "family-names": "Fransazov"},
        {"given-names": "Joshua H.", "family-names": "Goldwyn"},
    ],
    "journal": "Journal of Computational Neuroscience",
    "volume": 53,
    "issue": 2,
    "start": 267,
    "end": 288,
    "year": 2025,
    "doi": "10.1007/s10827-025-00902-9",
}


def test_the_papers_that_some_models_take_values_from(
    ready, load_script, tmp_path
):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    own = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))
    new = yaml.safe_load((tmp_path / "d/CITATION.cff").read_text("utf-8"))
    # the deposit's own two, after the package's; the package's file has
    # the sources of the two models only
    added = new["references"][1 + len(own["references"]) :]
    assert len(added) == 2
    for entry, paper in zip(added, (SCOTT_2010, JING_2025), strict=True):
        assert entry.pop("notes")
        assert entry == paper
    dois = [r["doi"] for r in new["references"] if "doi" in r]
    assert len(dois) == len(set(dois)) == 4
    record = json.loads((tmp_path / "d/.zenodo.json").read_text("utf-8"))
    cited = [
        r["identifier"]
        for r in record["related_identifiers"]
        if r["relation"] == "references"
    ]
    assert cited == dois
    for related in record["related_identifiers"]:
        if related["relation"] == "references":
            assert related["resource_type"] == "publication-article"
    readme = (tmp_path / "d/README.md").read_text("utf-8")
    for doi in dois:
        assert f"https://doi.org/{doi}" in readme
    # beside the models that use them, and no others
    uses = {
        "Scott et al. 2010": ("scott_na",),
        "Jing et al. 2025": ("klt_to_m", "kv7_deprivation"),
    }
    rows = {
        name: re.search(rf"^\| `{re.escape(name)}` \|.*$", readme, re.M)[0]
        for name in load_script("export_neuroml").VARIANTS
    }
    assert len(rows) == 16
    for paper, parts in uses.items():
        named = {name for name, row in rows.items() if paper in row}
        assert named == {n for n in rows if any(p in n for p in parts)}
        assert named


def test_the_deposit_names_its_own_repository(ready, tmp_path):
    """JJBalisan/msoaxon-neuroml, which is made when the files are published."""
    address = "https://github.com/JJBalisan/msoaxon-neuroml"
    assert address == ready.REPOSITORY
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    own = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))
    new = yaml.safe_load((tmp_path / "d/CITATION.cff").read_text("utf-8"))
    assert new["repository-code"] == address
    assert own["repository-code"] == address.removesuffix("-neuroml")
    assert new["references"][0]["repository-code"] == own["repository-code"]
    readme = (tmp_path / "d/README.md").read_text("utf-8")
    assert f"{address}\n" in readme
    assert f"{own['repository-code']}/tree/v{msoaxon.__version__}\n" in readme


def test_zenodos_title_and_description(ready, tmp_path):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    record = json.loads((tmp_path / "d/.zenodo.json").read_text("utf-8"))
    assert record["title"] == "msoaxon: the models as NeuroML 2 files"
    assert record["upload_type"] == "software"
    # the first sentence of the README, which follows the title
    readme = (tmp_path / "d/README.md").read_text("utf-8")
    head, _, rest = readme.partition("\n\n")
    assert head == f"# {record['title']}"
    first = " ".join(rest.partition("\n\n")[0].split())
    assert first.startswith(record["description"] + " Made by msoaxon ")
    assert record["description"].endswith("each with several settings.")
    assert "msoaxon " not in record["description"]  # no second sentence
    # the notice of the years is the README's, not Zenodo's
    assert "Copyright (C) 2019-2026 Julius John Balisanyuka-Smith" in readme
    assert "opyright" not in json.dumps(record)


def test_the_readme_is_for_a_reader_not_a_history(ready, tmp_path):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    readme = (tmp_path / "d/README.md").read_text("utf-8")
    sections = re.findall(r"^## (.+)$", readme, re.M)
    assert sections == [
        "The models",
        "Agreement with msoaxon",
        "msoaxon's own curves",
        "Checks for OMV",
        "How to cite",
        "Credits",
        "Licence",
        "Checksums",
    ]
    # what msoaxon held while its solver was ported is the documentation's
    for gone in ("scipy", "BDF", "ported", "numpy", "| Protocol |"):
        assert gone not in readme, gone
    assert f"/blob/v{msoaxon.__version__}/docs/models.md" in readme
    # how close the files are, and when: the documentation's own paragraph
    said = readme.partition("## Agreement with msoaxon")[2].partition("\n## ")[
        0
    ]
    models = (ROOT / "docs/models.md").read_text("utf-8")
    paragraph = said.strip().partition("\n\n")[0]
    assert paragraph.startswith("NEURON 9.0.2 (through jNeuroML 0.14.0")
    assert f"\n\n{paragraph}\n\n" in models
    flat = " ".join(paragraph.split())  # it wraps where it likes
    for number in (
        "within 0.0007 mV of msoaxon's own voltages",
        "0.007 mV for `multi`",
        "0.02 mV for every other variant",
        "0.106 (`klt_density`) and 0.095 mV (`jing_21.9nS`)",
        "fixed step of 0.5 µs",
        "1.5 mV (`two_node3`) and 11 mV (`multi`, node 45)",
        "everything else up to 0.17 mV",
    ):
        assert number in flat, number
    # and no other number on the agreement than that paragraph's
    rest = said.replace(paragraph, "").replace(msoaxon.__version__, "")
    assert re.findall(r"\d+\.\d+", rest) == ["0.2"]  # of EDEN 0.2.3


def test_what_is_not_ready_is_refused(deposit, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        deposit, "not_the_release", lambda *_: ["not the release"]
    )
    folder = tmp_path / "d"
    with pytest.raises(SystemExit):
        deposit.run(["--out-dir", str(folder)])
    said = capsys.readouterr().err
    assert "not the release" in said
    assert "no doi is given" in said
    assert not list(tmp_path.iterdir())
    deposit.run(["--out-dir", str(folder), "--preview"])
    readme = (folder / "README.md").read_text("utf-8")
    assert "PREVIEW, NOT FOR PUBLICATION" in readme
    assert "- not the release\n- no doi is given" in readme
    assert "TO FILL IN: doi" in readme
    record = (folder / ".zenodo.json").read_text("utf-8")
    citation = (folder / "CITATION.cff").read_text("utf-8")
    assert "# TO FILL IN: doi" in citation
    # the ORCID iD and the affiliation are known: a preview has them, once
    assert f'"orcid": "{deposit.ORCID}"' in record
    assert f'orcid: "https://orcid.org/{deposit.ORCID}"' in citation
    for text in (record, citation):
        assert text.count(deposit.ORCID) == 1
        assert text.count("Independent researcher") == 1
        assert deposit.GAP not in text.replace("TO FILL IN: doi", "")
    assert readme.count(deposit.GAP) == 1
    # nor is a folder overwritten: a file of an older version would stay
    before = files(tmp_path)
    with pytest.raises(SystemExit):
        deposit.run(["--out-dir", str(folder), "--preview"])
    assert files(tmp_path) == before


def test_what_is_there_already_is_left_alone(
    ready, monkeypatch, tmp_path, capsys
):
    """A folder with a file of the user's, and no zip beside it."""
    folder = tmp_path / "mine"
    folder.mkdir()
    (folder / "notes.txt").write_text("keep me", encoding="utf-8")
    (tmp_path / "a_file").write_text("and me", encoding="utf-8")
    before = files(tmp_path)
    monkeypatch.chdir(folder)
    # "." and "" are the folder that the command runs in
    for out_dir in (str(folder), ".", "", str(tmp_path / "a_file")):
        with pytest.raises(SystemExit):
            ready.run(["--out-dir", out_dir, "--doi", DOI])
        said = capsys.readouterr().err
        assert "is there already" in said, out_dir
        assert "licence" not in said, out_dir
        assert files(tmp_path) == before, out_dir


def test_no_final_deposit_without_a_doi(ready, tmp_path, capsys):
    folder = ["--out-dir", str(tmp_path / "d")]
    with pytest.raises(SystemExit):
        ready.run(folder)
    assert "no doi is given" in capsys.readouterr().err
    with pytest.raises(SystemExit):  # nor can it be left out on purpose
        ready.run([*folder, "--without", "doi"])
    assert not list(tmp_path.iterdir())


def test_the_orcid_id_is_checked(deposit):
    example = EXAMPLE
    assert deposit._orcid(example) == example
    assert deposit._orcid(deposit.ORCID) == "0000-0002-9423-9244"
    assert deposit._orcid(f"https://orcid.org/{example}") == example
    wrong = ["", example[:-1], example.replace("-", ""), example.lower() + "x"]
    # a check digit of MOD 11-2 finds every single mistyped character
    for at, digit in enumerate(example):
        wrong += [
            example[:at] + other + example[at + 1 :]
            for other in "0123456789X"
            if digit not in ("-", other)
        ]
    assert len(wrong) == 4 + 16 * 10
    for text in wrong:
        with pytest.raises(argparse.ArgumentTypeError):
            deposit._orcid(text)


def test_no_final_deposit_with_a_wrong_orcid_id_or_no_affiliation(
    ready, monkeypatch, tmp_path, capsys
):
    assert ready.AFFILIATION == "Independent researcher"
    folder = ["--out-dir", str(tmp_path / "d"), "--doi", DOI]
    with pytest.raises(SystemExit):
        ready.run([*folder, "--affiliation", " "])
    with pytest.raises(SystemExit):  # the iD is the script's, not an argument
        ready.run([*folder, "--orcid", EXAMPLE])
    capsys.readouterr()
    with monkeypatch.context() as patch:
        patch.setattr(ready, "ORCID", ready.ORCID[:-1] + "5")
        with pytest.raises(SystemExit):
            ready.run(folder)
        assert "check digit" in capsys.readouterr().err
    with monkeypatch.context() as patch:
        patch.setattr(ready, "AFFILIATION", "")
        with pytest.raises(SystemExit):
            ready.run(folder)
        assert "the affiliation is one line" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())
    # it may change before publication: for one build, by the argument
    ready.run([*folder, "--affiliation", "Another Place"])
    for name in (".zenodo.json", "CITATION.cff"):
        text = (tmp_path / "d" / name).read_text("utf-8")
        assert text.count("Another Place") == 1
        assert "Independent researcher" not in text


def test_one_licence_one_name_and_the_credits(ready, tmp_path):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    texts = {n: d.decode() for n, d in files(tmp_path / "d").items()}
    for name, text in texts.items():
        assert "JJ Balisanyuka" not in text, name
        if name == "LICENSE":
            continue
        # indented in CITATION.cff: the licence of another work
        own = re.sub(r"^    .*$", "", text, flags=re.M)
        said = set(re.findall(r"GPL-3\.0[\w-]*", own, re.I))
        assert said <= {"GPL-3.0-only", "gpl-3.0-only"}, name
        assert not re.search(r"or[- ]later|any later version", own), name
    assert texts["LICENSE"].lstrip().startswith("GNU GENERAL PUBLIC LICENSE")
    assert "Version 3, 29 June 2007" in texts["LICENSE"][:200]
    readme = texts["README.md"]
    assert "version 3 only (`GPL-3.0-only`)" in readme
    assert "Balisanyuka-Smith, Julius John. " in readme
    # the years of the package's own notice
    own = (ROOT / "README.md").read_text("utf-8")
    years = re.search(r"^Copyright \(C\) (\d{4}-\d{4}) Julius ", own, re.M)[1]
    assert f"Copyright (C) {years} Julius John Balisanyuka-Smith" in readme
    credited = readme.partition("## Credits")[2].partition("\n## ")[0]
    for person in ("Goldwyn", "Remme", "Rinzel", "Madison Shoraka"):
        assert person in credited


def test_a_build_that_fails_says_why_and_writes_nothing(
    ready, monkeypatch, tmp_path, capsys
):
    def no_table(_):
        raise ValueError("docs/models.md: no table")

    with monkeypatch.context() as patch:
        patch.setattr(ready, "agreement", no_table)
        with pytest.raises(SystemExit):
            ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    said = capsys.readouterr().err
    assert "docs/models.md: no table" in said
    assert "licence" not in said.lower()
    assert not list(tmp_path.iterdir())
    # the licence's text is the repository's, and must be the GPL's
    assert ready.licence_text() == (ROOT / "LICENSE").read_text("utf-8")
    (tmp_path / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    monkeypatch.setattr(ready, "REPO", tmp_path)
    with pytest.raises(ValueError, match=r"LICENSE is not .*GPL-3\.0-only"):
        ready.licence_text()


@pytest.mark.parametrize(
    ("name", "protocol"),
    [
        ("two_node5_goldwyn", "step"),
        ("multi_scott_na", "pair_above"),
        ("dendrites", "bilateral_above"),
    ],
)
def test_msoaxons_own_curves(deposit, load_script, name, protocol):
    ex = load_script("export_neuroml")
    variant = ex.VARIANTS[name]
    saved = ex.recorded(variant)
    text = deposit.curve_table("9.9.9", name, protocol)
    head = text.splitlines()[:3]
    assert head[0] == f"# msoaxon 9.9.9: its own run of {protocol} for {name}"
    assert "time [ms]" in head[1]
    assert "voltage [mV]" in head[1]
    assert head[2].split("\t") == ["# t_ms", *(f"v{k}_mV" for k in saved)]
    times, *curves = np.loadtxt(io.StringIO(text), unpack=True)
    p = variant.protocols()[protocol]
    assert (times[0], times[-1]) == (0.0, p.t_end)
    assert np.diff(times).min() > 0
    assert 100 < len(times) < 2000  # the solver's points: a small table
    # the models as the tests of the export build them, apart from the script
    t, x = test_export_neuroml.own_run(name, p)
    assert np.abs(times - t).max() < 5.1e-10  # 9 decimals [ms]
    assert len(curves) == len(saved)
    for k, curve in zip(saved, curves, strict=True):
        own = x[:, k - 1]
        assert np.ptp(own) > 1  # a curve, not a line: [mV]
        assert np.abs(curve - own).max() < 0.00051  # 3 decimals [mV]


def test_every_run_has_its_curve_and_every_model_its_checks(
    ready, load_script, tmp_path
):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI])
    ex = load_script("export_neuroml")
    for name, variant in ex.VARIANTS.items():
        folder = tmp_path / "d" / name
        curves = {}
        for protocol in variant.protocols():
            file = folder / f"msoaxon_{protocol}.tsv"
            version = file.read_text("utf-8").split(":")[0]
            assert version == f"# msoaxon {msoaxon.__version__}"
            curves[protocol] = np.loadtxt(file)
            # no two rows at one time: a curve can be interpolated
            assert np.diff(curves[protocol][:, 0]).min() > 0, file
        mep = yaml.safe_load((folder / ".test.mep").read_text("utf-8"))
        omts = {
            f.name.split(".")[2]: yaml.safe_load(f.read_text("utf-8"))
            for f in folder.glob(".test.*.jnmlnrn.omt")
        }
        assert set(omts) == {"rest", "pair_above"}
        saved = ex.recorded(variant)
        checked = []
        for protocol, omt in omts.items():
            assert omt["engine"] == "jNeuroML_NEURON"
            assert omt["mep"] == ".test.mep"
            lems = (folder / omt["target"]).read_text("utf-8")
            assert omt["target"] == f"LEMS_{protocol}.xml"
            for title, experiment in omt["experiments"].items():
                expected = mep["experiments"][title]["expected"]
                ((kind, seen),) = experiment["observables"].items()
                # OMV's `tolerance` is relative. The numbers, not the
                # script's names: a looser limit must fail here
                limits = {"resting": 0.00001, "spike times": 0.003}
                assert seen["tolerance"] == limits[kind]
                assert f'fileName="{seen["file"]["path"]}"' in lems
                assert seen["file"]["scaling"] == [1000, 1000]  # s, V
                first, column = seen["file"]["columns"]
                assert first == 0
                assert title == f"{protocol}, compartment {saved[column - 1]}"
                times, v = curves[protocol][:, [0, column]].T
                checked.append((protocol, kind, saved[column - 1]))
                if kind == "resting":
                    assert abs(expected[kind] - v[-1]) < 0.0011, name
                    continue
                # OMV's own rule, on the rows of the table
                assert seen["spike detection"]["method"] == "threshold"
                level = seen["spike detection"]["threshold"]
                (row,) = 1 + np.flatnonzero((v[:-1] <= level) & (v[1:] > level))
                (when,) = expected[kind]
                # the .mep gives it with 4 decimals, the table's times
                # with more: half a unit of the last digit is 0.05 us
                slack = 5.1e-5  # [ms]
                assert times[row - 1] - slack <= when, name
                assert when <= times[row] + slack, name
                assert when > variant.protocols()[protocol].start
                assert curves["pair_below"][:, column].max() < level - 1, name
                assert v.max() > level + 1, name
        axon = 2 if variant.family == "two" else 45  # its last compartment
        assert sorted(checked) == [
            ("pair_above", "spike times", axon),
            ("rest", "resting", 1),
            ("rest", "resting", axon),
        ]
        assert len(mep["experiments"]) == 3


def test_only_a_clean_checkout_of_the_tag_is_the_release(deposit, monkeypatch):
    text = (ROOT / "CITATION.cff").read_text("utf-8")
    text = re.sub(r"^version: .*$", "version: 2.1.0", text, flags=re.M)
    citation = deposit.read_citation(text)
    git = {"tag": "v2.1.0\n", "status": ""}
    monkeypatch.setattr(deposit, "_git", lambda *args: git[args[0]])
    monkeypatch.setattr(deposit.msoaxon, "__file__", ROOT / "msoaxon/x.py")
    assert deposit.not_the_release("2.1.0", citation) == []
    (dev,) = (
        p
        for p in deposit.not_the_release("2.2.0.dev0", citation)
        if "is not a release" in p
    )
    assert "2.2.0.dev0" in dev
    git["tag"] = "v2.1.0rc1\n"
    assert "tag v2.1.0" in deposit.not_the_release("2.1.0", citation)[0]
    git |= {"tag": "v2.1.0\n", "status": " M msoaxon/multi.py\n"}
    assert "changed" in deposit.not_the_release("2.1.0", citation)[0]
    git["status"] = ""
    (other,) = deposit.not_the_release(
        "2.1.0", deposit.read_citation(text.replace("2.1.0", "2.0.0"))
    )
    assert "names version 2.0.0" in other


def test_a_checkout_behind_a_link_is_this_one(deposit, monkeypatch, tmp_path):
    link = tmp_path / "link"
    try:
        link.symlink_to(ROOT, target_is_directory=True)
    except OSError:
        pytest.skip("no right to make a link (Windows)")
    citation = deposit.read_citation((ROOT / "CITATION.cff").read_text("utf-8"))
    for root, same in ((link, True), (tmp_path, False)):
        file = str(root / "msoaxon/__init__.py")
        monkeypatch.setattr(deposit.msoaxon, "__file__", file)
        said = " ".join(deposit.not_the_release("2.1.0", citation))
        assert ("not the one of this checkout" not in said) == same


def test_the_agreement_is_the_documentations(deposit):
    models = (ROOT / "docs/models.md").read_text("utf-8")
    text = deposit.agreement(models)
    # one paragraph, as it stands there: NEURON against msoaxon itself
    assert text.startswith("NEURON 9.0.2 (through jNeuroML 0.14.0")
    assert f"\n\n{text}\n" in models
    assert "\n\n" not in text
    assert "msoaxon's own voltages" in text
    assert "|" not in text  # the table of EDEN is not the README's
    with pytest.raises(ValueError, match=r"docs/models\.md"):
        deposit.agreement(models.replace("\nNEURON 9.0.2 (", "\nNEURON ("))
    # nor is a paragraph against the solver that version 2 no longer has
    other = models.replace("msoaxon's own voltages", "the same scipy runs")
    with pytest.raises(ValueError, match=r"docs/models\.md"):
        deposit.agreement(other)


@pytest.mark.parametrize(
    ("name", "protocol"),
    [
        (name, protocol)
        for name in ("two_node3", "multi")
        for protocol in ("rest", "step", "pair_below", "pair_above")
    ],
)
def test_neuron_agrees_with_msoaxon(
    deposit, load_script, tmp_path, name, protocol
):
    """With the line for NEURON's variable step that the README gives."""
    jar = os.environ.get("JNEUROML_JAR")
    if not jar:
        pytest.skip("needs NEURON, Java and JNEUROML_JAR")
    ex = load_script("export_neuroml")
    variant = ex.VARIANTS[name]
    ex.export(tmp_path, variant)
    lems = tmp_path / f"LEMS_{protocol}.xml"
    target = f'target="net_{protocol}">'
    text = lems.read_text("utf-8")
    assert text.count(target) == 1
    lems.write_text(
        text.replace(target, target + deposit.CVODE), encoding="utf-8"
    )
    r = subprocess.run(
        [shutil.which("java"), "-Djava.awt.headless=true", "-jar", jar]
        + [lems.name, "-neuron", "-nogui", "-run"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    saved = tmp_path / f"{protocol}.dat"
    assert saved.exists(), r.stdout + r.stderr
    te, *v = np.loadtxt(saved, unpack=True) * 1e3  # from s and V
    p = variant.protocols()[protocol]
    assert te[-1] > p.t_end - 0.1
    t, x = test_export_neuroml.own_run(name, p)
    x = x[:, np.array(ex.recorded(variant)) - 1]
    y = np.transpose([np.interp(t, te, one) for one in v])
    print(f"{name} {protocol}: {np.abs(y - x).max():.2g} mV")
    assert np.abs(y - x).max() < 0.02  # [mV], as docs/models.md says
