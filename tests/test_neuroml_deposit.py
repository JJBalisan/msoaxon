"""The folder of NeuroML files that is published (#86).

The files of the models themselves are tested in test_export_neuroml.py. The
run in NEURON at the end needs NEURON, Java and jNeuroML's jar, and is skipped
unless JNEUROML_JAR names the jar; the script's docstring says how.
"""

import hashlib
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

import msoaxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.repository("CITATION.cff, docs/models.md, .git")
OWN = {
    ".gitattributes",
    ".zenodo.json",
    "CITATION.cff",
    "LICENSE",
    "README.md",
    "SHA256SUMS",
}
# ORCID's own example number, https://orcid.org/0000-0002-1825-0097
WHO = ["--orcid", "0000-0002-1825-0097", "--affiliation", "A University"]
# what a variant's folder has besides its NeuroML files
ADDED = r"[\w.]+/(msoaxon_\w+\.tsv|\.test\.mep|\.test\.\w+\.jnmlnrn\.omt)"


@pytest.fixture
def deposit(load_script):
    return load_script("neuroml_deposit")


@pytest.fixture
def ready(deposit, monkeypatch):
    """The script at a release; WHO fills what CITATION.cff lacks."""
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
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI, *WHO])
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
        ready.run(["--out-dir", str(tmp_path / folder), "--doi", DOI, *WHO])
    assert files(tmp_path / "one") == files(tmp_path / "two/other")
    one = (tmp_path / "one.zip").read_bytes()
    assert one == (tmp_path / "two/other.zip").read_bytes()


def test_the_zip_holds_the_folder(ready, tmp_path):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI, *WHO])
    top = f"msoaxon-neuroml-{msoaxon.__version__}/"
    with zipfile.ZipFile(tmp_path / "d.zip") as z:
        packed = {i.filename: z.read(i) for i in z.infolist()}
        assert {i.date_time[0] for i in z.infolist()} == {1980}
    assert packed == {
        top + name: data for name, data in files(tmp_path / "d").items()
    }


def test_zenodos_metadata(ready, tmp_path):
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI, *WHO])
    record = json.loads((tmp_path / "d/.zenodo.json").read_text("utf-8"))
    assert record["creators"] == [
        {
            "name": "Balisanyuka-Smith, Julius John",
            "affiliation": "A University",
            "orcid": "0000-0002-1825-0097",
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
    yaml = pytest.importorskip("yaml")
    ready.run(["--out-dir", str(tmp_path / "d"), "--doi", DOI, *WHO])
    own = yaml.safe_load((ROOT / "CITATION.cff").read_text("utf-8"))
    new = yaml.safe_load((tmp_path / "d/CITATION.cff").read_text("utf-8"))
    assert new["doi"] == DOI
    assert new["version"] == msoaxon.__version__
    assert new["license"] == "GPL-3.0-only"
    assert [a["given-names"] for a in new["authors"]] == ["Julius John"]
    assert new["authors"][0]["affiliation"] == "A University"
    assert new["authors"][0]["orcid"].endswith("0000-0002-1825-0097")
    package, *papers = new["references"]
    assert package["repository-code"] == own["repository-code"]
    assert papers == own["references"]


def test_what_is_not_ready_is_refused(deposit, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        deposit, "not_the_release", lambda *_: ["not the release"]
    )
    monkeypatch.setattr(deposit, "missing", lambda *_: ["orcid", "doi"])
    folder = tmp_path / "d"
    with pytest.raises(SystemExit):
        deposit.run(["--out-dir", str(folder)])
    said = capsys.readouterr().err
    assert "not the release" in said
    assert "no orcid given" in said
    assert not list(tmp_path.iterdir())
    deposit.run(["--out-dir", str(folder), "--preview"])
    readme = (folder / "README.md").read_text("utf-8")
    assert "PREVIEW, NOT FOR PUBLICATION" in readme
    assert "- not the release\n- no orcid is given" in readme
    assert "TO FILL IN: doi" in readme
    assert "TO FILL IN: orcid" in (folder / ".zenodo.json").read_text("utf-8")
    assert "# TO FILL IN: orcid" in (folder / "CITATION.cff").read_text("utf-8")
    # nor is a folder overwritten: a file of an older version would stay
    before = files(tmp_path)
    with pytest.raises(SystemExit):
        deposit.run(["--out-dir", str(folder), "--preview"])
    assert files(tmp_path) == before


def test_a_gap_can_be_left_on_purpose(ready, tmp_path):
    text = (ROOT / "CITATION.cff").read_text("utf-8")
    bare = ready.read_citation(text)
    bare = bare._replace(
        authors=[a._replace(affiliation="", orcid="") for a in bare.authors]
    )
    assert ready.missing(bare, "", ()) == ["affiliation", "orcid", "doi"]
    # only the DOI: the ORCID iD and the affiliation are never left out
    assert ready.OPTIONAL == ("doi",)
    assert ready.missing(bare, "", ("doi",)) == ["affiliation", "orcid"]
    ready.run(["--out-dir", str(tmp_path / "d"), "--without", "doi", *WHO])
    for name, data in files(tmp_path / "d").items():
        assert ready.GAP.encode() not in data, name
    # the deposit's own: the papers keep theirs
    assert "\ndoi:" not in (tmp_path / "d/CITATION.cff").read_text("utf-8")
    with pytest.raises(SystemExit):
        ready.run(["--out-dir", str(tmp_path / "e"), "--without", "orcid"])
    assert not (tmp_path / "e").exists()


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
    rows = [line for line in text.splitlines() if line.startswith("| EPSG")]
    assert len(rows) == 4
    assert all(row in models for row in rows)
    assert "\nNEURON 9.0.2 (through jNeuroML 0.14.0" in text
    with pytest.raises(ValueError, match=r"docs/models\.md"):
        deposit.agreement(models.replace("| Protocol |", "| Run |"))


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
