"""Model cards (#624): the reader's refusals, and the two cards of today.

The cards of Multi and Two hold the models' numbers. multi_cell() and
two_cell() make the same data from the code, and the tests compare: a
number that changes in the code and not in the card fails here.
"""

import copy
import dataclasses
import functools
import json
import math
import pathlib

import numpy as np
import pytest

from msoaxon import (
    _cable,
    _card,
    _channel_file,
    constants as C,
    models,
    multi,
    two,
)

CHANNELS = pathlib.Path(_card.__file__).parent / "data" / "channels"
S_CM2 = 10.0  # 1 S/cm^2 in nS/um^2
UF_CM2 = 0.01  # 1 uF/cm^2 in the unit of multi.CAP
# the channel files and versions that are the Multi's own curves
MULTI_CHANNELS = (
    ("na", "code", C.G_NA),
    ("kht", "code", C.G_KHT),
    ("klt", "code", C.G_KLT),
    ("ih", "paper", C.G_H),
)


def multi_cell():
    """The default Multi as the keywords of the general cell."""
    cell = models.Multi()
    mem = multi.membrane(cell.v0)
    sections = [
        {
            "L": float(length),
            "diam": float(area / (math.pi * length)),
            "nseg": 1,
            "role": "soma" if i == 0 else "axon",
            **({"parent": i} if i else {}),
        }
        for i, (length, area) in enumerate(zip(C.L, C.SA, strict=True))
    ]
    return {
        "sections": sections,
        "Ra": multi.R_AXIAL,
        "cm": (multi.CAP / UF_CM2).tolist(),
        "g_pas": (C.G_LK / S_CM2).tolist(),
        "e_pas": np.asarray(mem.vlk, dtype=float).tolist(),
        "channels": [
            {
                "channel": name,
                "version": version,
                "gbar": (density / S_CM2).tolist(),
            }
            for name, version, density in MULTI_CHANNELS
        ],
        "ena": multi.V_NA,
        "ek": multi.V_K,
        "celsius": float(dict(mem.settings).get("temperature", 35.0)),
        "v0": cell.v0,
        "node": cell.node,
    }


def _plain(x):
    if isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, str):
        return x if not isinstance(x, np.bool_) else bool(x)
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x) if isinstance(x, (float, np.floating)) else int(x)
    if isinstance(x, (tuple, list, np.ndarray)):
        return [_plain(y) for y in x]
    return None


def two_cell():
    """The default Two: its class, its keywords, its numbers by name."""
    cell = models.Two()
    P = two.get_params(cell.v0, cell.node, 1, cell.model_type)  # noqa: N806
    values = {}
    for field in dataclasses.fields(P):
        x = getattr(P, field.name)
        if not isinstance(x, (bool, np.bool_)) and isinstance(
            x, (int, float, np.integer, np.floating)
        ):
            values[field.name] = _plain(x)
    return {
        "model": "Two",
        "settings": {
            "v0": cell.v0,
            "node": cell.node,
            "model_type": cell.model_type,
        },
        "values": values,
    }


def same(found, wanted, where="cell"):
    """Asserts that two pieces of plain data are the same numbers."""
    if isinstance(wanted, dict):
        assert isinstance(found, dict), where
        assert sorted(found) == sorted(wanted), where
        for key in wanted:
            same(found[key], wanted[key], f"{where}.{key}")
    elif isinstance(wanted, list):
        assert isinstance(found, list) and len(found) == len(wanted), where
        for i, (a, b) in enumerate(zip(found, wanted, strict=True)):
            same(a, b, f"{where}.{i}")
    elif isinstance(wanted, float):
        assert type(found) is float, where
        assert found == pytest.approx(wanted, rel=1e-12, abs=1e-300), where
    else:
        assert type(found) is type(wanted), where
        assert found == wanted, where


def minimal():
    return {
        "format": "msoaxon-model-card",
        "version": 1,
        "name": "small",
        "title": "One compartment",
        "paper": {"citation": "A and B (2020) J 1:1", "doi": "10.1000/x.1"},
        "sources": [
            {
                "what": "Table 1 of the journal's version",
                "licence": "CC BY 4.0",
                "read": "yes",
            }
        ],
        "level": "values",
        "default": "only",
        "versions": {
            "only": {
                "changed": [],
                "cell": {
                    "sections": [{"L": 20.0, "diam": 20.0, "nseg": 1}],
                    "Ra": 200.0,
                    "cm": 1.0,
                    "g_pas": 0.0003,
                    "e_pas": -60.0,
                    "v0": -60.0,
                },
            }
        },
    }


def only(data):
    """The one version of minimal()."""
    return data["versions"]["only"]


def cell(data):
    return only(data)["cell"]


def test_the_cards_of_today():
    assert _card.names() == ("multi", "two")
    for name in _card.names():
        card = _card.get(name)
        assert card.name == name
        assert card.level == "parity" and card.parity
        assert card.at_least("runs")
    with pytest.raises(ValueError, match="no model card 'three'"):
        _card.get("three")


def test_the_card_of_multi_has_the_numbers_of_the_code():
    same(_card.get("multi").cell, multi_cell())


def test_the_card_of_two_has_the_numbers_of_the_code():
    card = _card.get("two")
    same(card.cell, two_cell())
    values = card.cell["values"]
    tight = {"rel": 1e-12}
    # what TwoCpt.m and TwoCptODE.m of v1.14.0 have: gKHT = 0.1 / SA(1) *
    # 1000; a leak without KHT's share; no KHT current taken away at rest
    p_rest = 1.0 / (1.0 + math.exp(-(values["Vrest"] + 23.0) / 6.0))
    was = {
        "gKHT": 0.1 / C.SA[0] * 1000,
        "glk1": values["glk1"] + values["gKHT"] * p_rest,
        "IKHT0": 0.0,
    }
    assert was["glk1"] == pytest.approx(4.56775456452091, rel=1e-9)
    by_name = {row["value"].split(",")[0]: row for row in card.changed}
    assert sorted(by_name) == sorted(was)
    for name, row in by_name.items():
        assert row["to"] == pytest.approx(values[name], **tight), name
        assert row["from"] == pytest.approx(was[name], **tight, abs=0), name
    assert "axon" in card.parity and "TwoCptODE.m" in card.parity


@pytest.mark.parametrize("name", ["multi", "two"])
def test_the_cards_name_the_matlab_files_as_the_docs_do(name):
    card = _card.get(name)
    text = " ".join((*(s.what for s in card.sources), card.parity))
    assert {s.read for s in card.sources} <= set(_card.READ)
    assert all("GPL-3.0" in s.licence for s in card.sources[:1])
    assert "2019" not in text and "v1.14.0" in text


def test_same_tells_a_whole_number_from_a_real_and_from_a_bool():
    for found, wanted in ((True, 1), (1.0, 1), (1, 1.0), (1, True)):
        with pytest.raises(AssertionError):
            same(found, wanted)


def test_a_number_that_drifts_is_seen():
    for make in (multi_cell, two_cell):
        wanted = make()
        moved = copy.deepcopy(wanted)
        numbers = moved.get("values") or moved
        key = "gNa2" if "values" in moved else "Ra"
        numbers[key] *= 1.0 + 1e-9
        with pytest.raises(AssertionError):
            same(moved, wanted)


def test_the_sections_of_multi_are_the_cell_of_the_code():
    cell = _card.get("multi").cell
    parts = _cable.split(cell["sections"])
    made = _cable.cylinders(
        parts, Ra=cell["Ra"], cm=1.0, gbar_lk=np.asarray(cell["g_pas"])
    )
    assert np.allclose(made["sa"], C.SA, rtol=1e-12)
    assert np.allclose(made["g_ax"], multi.LUMPED.g_ax, rtol=1e-12)
    assert list(made["parents"]) == list(np.asarray(multi.LUMPED.parent) + 1)
    assert len(cell["sections"]) == multi.LUMPED.n
    for channel in cell["channels"]:
        file = _channel_file.load(CHANNELS / f"{channel['channel']}.json")
        assert channel["version"] in file.versions


@pytest.mark.parametrize(
    ("drop", "field"),
    [
        (lambda d: d.pop("paper"), "paper"),
        (lambda d: d.pop("sources"), "sources"),
        (lambda d: d["sources"][0].pop("licence"), "sources.0.licence"),
    ],
)
def test_a_card_without_paper_licence_or_sources_is_refused(drop, field):
    data = minimal()
    drop(data)
    with pytest.raises(
        _card.CardError, match=rf"^small\.json: {field}: missing"
    ):
        _card.parse(data, "small.json")


CHANGE = {"value": "g", "from": 1, "to": 2, "why": "w"}
TARGET = {"what": "R [MOhm]", "accepted": "10.8 to 12", "value": "13.4"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(sources=[]), "sources: must be a list of 1 to"),
        (lambda d: d["sources"][0].update(licence=""), "licence: must be text"),
        (lambda d: d["sources"][0].update(read="all"), "read: must be one of"),
        (lambda d: d["sources"][0].update(url="x"), "sources.0.url: unknown"),
        (lambda d: d.update(licence="CC0"), "licence: unknown field"),
        (
            lambda d: d["paper"].update(doi="https://doi.org/10.1/x"),
            "paper.doi",
        ),
        (lambda d: d["paper"].pop("citation"), "paper.citation: missing"),
        (lambda d: d.update(level="perfect"), "level: must be one of values"),
        (lambda d: d.update(colour="red"), "colour: unknown field"),
        (lambda d: d.update(version=2), "format: must be"),
        (lambda d: d.update(name="Small"), "name: must be a name"),
        (lambda d: only(d).pop("changed"), "versions.only.changed: missing"),
        (lambda d: only(d).pop("cell"), "versions.only.cell: missing"),
        (
            lambda d: only(d).update(level="runs"),
            "versions.only.level: unknown",
        ),
        (
            lambda d: only(d).update(
                changed=[{"value": "g", "from": 1, "to": 2}]
            ),
            "changed.0.why: missing",
        ),
        (lambda d: d.pop("versions"), "versions: missing"),
        (lambda d: d.pop("default"), "default: missing"),
        (lambda d: d.update(default="b"), "default: must be one of only"),
        (lambda d: d.update(level="targets"), "needs at least one target"),
        (lambda d: d.update(level="parity"), "parity: missing"),
        (lambda d: cell(d).pop("Ra"), "cell.Ra: missing"),
        (lambda d: cell(d).update(sections=[]), "cell.sections: must be"),
        (
            lambda d: cell(d).update(model="Two"),
            "sections, compartments or model",
        ),
        (lambda d: cell(d).update(gbar_na=1.0), "cell.gbar_na: unknown"),
        (
            lambda d: only(d).update(targets=[{**TARGET, "met": "yes"}]),
            "targets.0.met: must be true or false",
        ),
        (
            lambda d: only(d).update(targets=[{**TARGET, "met": True, "n": 1}]),
            "targets.0.n: unknown field",
        ),
        # no TypeError for a value of the wrong kind
        (lambda d: d.update(default=[]), "default: must be one of only"),
        (lambda d: d.update(default={}), "default: must be one of only"),
        (lambda d: cell(d).update(channels=123), "cell.channels: must be"),
        (lambda d: cell(d).update(channels="na"), "cell.channels: must be"),
        (
            lambda d: cell(d).update(channels={"a": 1}),
            "cell.channels: must be a list",
        ),
        (lambda d: cell(d).update(channels=None), "cell.channels: must not"),
        (
            lambda d: cell(d).update(
                channels=[{"channel": "na", "gbar": 0.1}] * 300
            ),
            "cell.channels: must have at most 256 entries",
        ),
        (lambda d: only(d).update(changed={"a": 1}), "changed: must be a list"),
        (lambda d: only(d).update(readings="x"), "readings: must be a list"),
        (lambda d: d.update(measured=[1]), "measured.0: must be an object"),
        # one rule for every value
        (lambda d: d.update(version=True), "version: must not be true"),
        (lambda d: d.update(version=1.0), "version: must be a whole number"),
        (
            lambda d: cell(d)["sections"][0].update(nseg=1.5),
            "cell.sections.0.nseg: must be a whole number",
        ),
        (lambda d: cell(d).update(node=3.0), "cell.node: must be a whole"),
        (lambda d: cell(d).update(Ra=True), "cell.Ra: must not be true"),
        (lambda d: cell(d).update(Ra=None), "cell.Ra: must not be null"),
        (lambda d: cell(d).update(Ra=math.inf), "cell.Ra: must be a finite"),
        (lambda d: cell(d).update(cm=math.nan), "cell.cm: must be a finite"),
        (lambda d: cell(d).update(v0=10**5000), "cell.v0: must be a finite"),
        (lambda d: cell(d).update(v0=1e16), "cell.v0: must be a finite"),
        (
            lambda d: cell(d).update(g_pas=[0.1, [0.2, math.inf]]),
            "cell.g_pas.1.1: must be a finite",
        ),
        (
            lambda d: cell(d)["sections"][0].update(role=""),
            "cell.sections.0.role: must be text of 1 to 2,000",
        ),
        (
            lambda d: only(d).update(changed=[{**CHANGE, "from": ""}]),
            "changed.0.from: must be text of 1 to 2,000",
        ),
        (
            lambda d: only(d).update(changed=[{**CHANGE, "to": "x" * 5000}]),
            "changed.0.to: must be text of 1 to 2,000",
        ),
        (
            lambda d: only(d).update(changed=[{**CHANGE, "to": math.inf}]),
            "changed.0.to: must be a finite",
        ),
        (
            lambda d: only(d).update(changed=[{**CHANGE, "to": [1]}]),
            "changed.0.to: must be text or a number",
        ),
        (lambda d: d.update(notes={"": "x"}), "notes: the key '' must be"),
        (
            lambda d: cell(d).update(
                e_pas=functools.reduce(lambda x, _: [x], range(20), -60.0)
            ),
            "is nested deeper than 10",
        ),
        # one rule for every name that can become a path
        (
            lambda d: cell(d).update(
                channels=[{"channel": "../../etc/passwd", "gbar": 0.1}]
            ),
            "cell.channels.0.channel: must be a name",
        ),
        (
            lambda d: cell(d).update(
                channels=[{"channel": "na", "version": "../x", "gbar": 0.1}]
            ),
            "cell.channels.0.version: must be a name",
        ),
        (
            lambda d: d.update(versions={"../escape": only(d)}),
            "versions.../escape: must be a name",
        ),
        (lambda d: d.update(versions={}), "versions: must have 1 to 8"),
        (
            lambda d: d.update(versions={f"v{i}": only(d) for i in range(9)}),
            "versions: must have 1 to 8",
        ),
    ],
)
def test_what_else_is_refused(change, message):
    data = minimal()
    change(data)
    with pytest.raises(_card.CardError) as caught:
        _card.parse(data, "small.json")
    assert str(caught.value).startswith("small.json: ")
    assert message in str(caught.value)


def test_an_unmet_target_of_the_default_keeps_the_level_at_runs():
    data = minimal()
    data["level"] = "targets"
    only(data)["targets"] = [{**TARGET, "met": False}]
    with pytest.raises(_card.CardError, match="target 0 .* is not met"):
        _card.parse(data)
    data["level"] = "runs"
    card = _card.parse(data)
    assert card.targets[0].met is False and card.targets[0].protocol == ""
    assert not card.at_least("targets")
    only(data)["targets"] = [{**TARGET, "met": True, "protocol": "a step"}]
    data["level"] = "targets"
    card = _card.parse(data)
    assert card.at_least("targets") and card.targets[0].protocol == "a step"
    # another version may miss its targets: the level is the default's
    other = copy.deepcopy(only(data))
    other["targets"][0]["met"] = False
    data["versions"]["second"] = other
    card = _card.parse(data)
    assert card.level == "targets"
    assert card.versions["second"].targets[0].met is False
    data["default"] = "second"
    with pytest.raises(_card.CardError, match="is not met"):
        _card.parse(data)


def test_each_version_has_its_own_cell_and_the_default_is_the_cards():
    data = minimal()
    second = copy.deepcopy(only(data))
    second["cell"]["Ra"] = 100.0
    second.update(about="half the resistivity", changed=[CHANGE])
    second["readings"] = ["the soma's area is without its ends"]
    data["versions"]["second"] = second
    card = _card.parse(data)
    assert card.default == "only" and card.cell["Ra"] == 200.0
    assert card.changed == ()
    found = card.versions["second"]
    assert found.cell["Ra"] == 100.0 and found.changed == (CHANGE,)
    assert found.about == "half the resistivity"
    assert found.readings == ("the soma's area is without its ends",)


def test_the_optional_fields_are_kept():
    data = minimal()
    data.update(
        erratum="none found on 1 January 2027",
        measured=[{"what": "R", "how": "end of a -10 pA step of 1 s"}],
        not_built=["the version with spikes"],
        notes="a trial",
    )
    data["sources"].append(
        {"what": "the supplement", "licence": "none printed", "read": "no"}
    )
    cell(data)["sections"][0]["name"] = "soma"
    card = _card.parse(data)
    assert card.measured[0]["how"].startswith("end of")
    assert card.not_built == ("the version with spikes",)
    assert card.erratum.startswith("none") and card.notes == "a trial"
    assert [s.read for s in card.sources] == ["yes", "no"]
    assert card.sources[1].licence == "none printed"
    assert card.cell["sections"][0]["name"] == "soma"


def test_a_file_is_read_as_a_channel_file_is(tmp_path):
    path = tmp_path / "small.json"
    path.write_text(json.dumps(minimal()), encoding="utf-8")
    assert _card.load(path).doi == "10.1000/x.1"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(minimal()), encoding="utf-8")
    with pytest.raises(_card.CardError, match="other.json: name: must be"):
        _card.load(other)
    path.write_text('{"name": 1, "name": 2}', encoding="utf-8")
    with pytest.raises(_card.CardError, match='small.json: "name" is there'):
        _card.load(path)
    for number in ("1e400", "1" + "0" * 400):
        text = json.dumps(minimal()).replace("200.0", number)
        path.write_text(text, encoding="utf-8")
        with pytest.raises(_card.CardError, match="cell.Ra: must be a finite"):
            _card.load(path)
    path.write_text("{", encoding="utf-8")
    with pytest.raises(_card.CardError, match="small.json: is not JSON"):
        _card.load(path)


def test_a_two_card_with_a_bool_for_a_number_is_refused():
    data = json.loads((_card.FOLDER / "two.json").read_text(encoding="utf-8"))
    version = data["versions"][data["default"]]
    version["cell"]["values"]["IappLoc"] = True
    with pytest.raises(_card.CardError, match="cell.values.IappLoc: must not"):
        _card.parse(data, "two.json")


def test_what_the_general_cell_checks_is_not_the_cards():
    # sizes, densities and rules of the cell: text and numbers pass here
    data = minimal()
    cell(data)["sections"][0].update(L=0)
    cell(data).update(channels=[{"channel": "na"}], Ra="as the paper")
    assert _card.parse(data).cell["Ra"] == "as the paper"


@pytest.mark.parametrize("name", [12345, {"a": [1]}, "", ["soma"]])
def test_a_section_s_name_is_text(name):
    data = minimal()
    cell(data)["sections"][0]["name"] = name
    with pytest.raises(_card.CardError, match=r"sections\.0\.name: "):
        _card.parse(data)
    cell(data)["sections"][0]["name"] = "the soma"
    assert _card.parse(data).cell["sections"][0]["name"] == "the soma"


class Named(str):
    """A text that is not exactly a str."""

    __slots__ = ()


class Any:
    """Equal to everything, and a path when it is written out."""

    def __init__(self, text):
        self.text = text

    def __eq__(self, other):
        return True

    def __hash__(self):
        return hash("multi")

    def __str__(self):
        return self.text

    __format__ = lambda self, spec: self.text  # noqa: E731


@pytest.mark.parametrize(
    "name", [Named("multi"), Any("multi"), Any("../other"), None, 1, b"two"]
)
def test_get_takes_only_a_plain_str(name):
    with pytest.raises(ValueError, match="multi, two") as caught:
        _card.get(name)
    assert not isinstance(caught.value, _card.CardError)


def test_a_file_outside_the_folder_is_never_read(tmp_path, monkeypatch):
    data = json.loads((_card.FOLDER / "two.json").read_text("utf-8"))
    folder = tmp_path / "cards"
    folder.mkdir()
    (folder / "two.json").write_text(json.dumps(data), encoding="utf-8")
    data["name"] = "other"
    (tmp_path / "other.json").write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(_card, "FOLDER", folder)
    assert _card.get("two").name == "two"
    with pytest.raises(ValueError, match="there are two"):
        _card.get(Any("../other"))


@pytest.mark.parametrize("level", ["bogus", "", "Runs", None, 2, ["runs"]])
def test_at_least_names_the_levels_for_another_word(level):
    card = _card.parse(minimal())
    with pytest.raises(ValueError, match="values, runs, targets, parity"):
        card.at_least(level)
    assert card.at_least("values") and not card.at_least("runs")
