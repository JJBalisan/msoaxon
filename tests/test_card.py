"""Model cards (#624): the reader's refusals, and the two cards of today.

The cards of Multi and Two hold the models' numbers. multi_cell() and
two_cell() make the same data from the code, and the tests compare: a
number that changes in the code and not in the card fails here.
"""

import copy
import dataclasses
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

CHANNELS = pathlib.Path(__file__).parent / "data" / "channels"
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
        "celsius": 35.0,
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
        assert found == pytest.approx(wanted, rel=1e-12, abs=1e-300), where
    else:
        assert found == wanted, where


def minimal():
    return {
        "format": "msoaxon-model-card",
        "version": 1,
        "name": "small",
        "title": "One compartment",
        "paper": {"citation": "A and B (2020) J 1:1", "doi": "10.1000/x.1"},
        "licence": "CC BY 4.0",
        "sources": ["Table 1 of the journal's version"],
        "level": "values",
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
    (changed,) = card.changed
    assert changed["to"] == pytest.approx(card.cell["values"]["gKHT"])
    assert changed["from"] == pytest.approx(0.1 / C.SA[0] * 1000)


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


@pytest.mark.parametrize("field", ["paper", "licence", "sources"])
def test_a_card_without_paper_licence_or_sources_is_refused(field):
    data = minimal()
    del data[field]
    with pytest.raises(
        _card.CardError, match=rf"^small\.json: {field}: missing"
    ):
        _card.parse(data, "small.json")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(sources=[]), "sources: must be a list of 1 to"),
        (lambda d: d.update(licence=""), "licence: must be text"),
        (
            lambda d: d["paper"].update(doi="https://doi.org/10.1/x"),
            "paper.doi",
        ),
        (lambda d: d["paper"].pop("citation"), "paper.citation: missing"),
        (lambda d: d.update(level="perfect"), "level: must be one of values"),
        (lambda d: d.update(colour="red"), "colour: unknown field"),
        (lambda d: d.update(version=2), "format: must be"),
        (lambda d: d.update(name="Small"), "name: must be a lower-case"),
        (lambda d: d.pop("changed"), "changed: missing"),
        (
            lambda d: d.update(changed=[{"value": "g", "from": 1, "to": 2}]),
            "changed.0.why: missing",
        ),
        (lambda d: d.update(default="a"), "default: needs versions"),
        (
            lambda d: d.update(versions={"a": "as printed"}, default="b"),
            "default: must be one of the versions",
        ),
        (lambda d: d.update(level="targets"), "needs at least one target"),
        (lambda d: d.update(level="parity"), "parity: missing"),
        (lambda d: d["cell"].pop("Ra"), "cell.Ra: missing"),
        (lambda d: d["cell"].update(model="Two"), "sections or model"),
        (lambda d: d["cell"].update(gbar_na=1.0), "cell.gbar_na: unknown"),
        (
            lambda d: d["cell"]["sections"][0].update(L=0),
            "cell.sections.0.L: must be between",
        ),
        (
            lambda d: d["cell"].update(channels=[{"channel": "na"}]),
            "cell.channels.0: must have gbar or g",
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


def test_an_unmet_target_keeps_the_level_at_runs():
    data = minimal()
    target = {"what": "R [MOhm]", "accepted": "10.8 to 12", "value": "13.4"}
    data.update(level="targets", targets=[{**target, "met": False}])
    with pytest.raises(_card.CardError, match="targets.0 .* is not met"):
        _card.parse(data)
    data["level"] = "runs"
    card = _card.parse(data)
    assert card.targets[0].met is False
    assert not card.at_least("targets")
    data.update(level="targets", targets=[{**target, "met": True}])
    assert _card.parse(data).at_least("targets")


def test_the_optional_fields_are_kept():
    data = minimal()
    data.update(
        erratum="none found on 1 January 2027",
        versions={"step": "as printed", "uniform": "the soma's values"},
        default="step",
        readings=["the soma's area is without its ends"],
        measured=[{"what": "R", "how": "end of a -10 pA step of 1 s"}],
        not_built=["the version with spikes"],
        notes="a trial",
    )
    card = _card.parse(data)
    assert card.default == "step" and len(card.versions) == 2
    assert card.readings == ("the soma's area is without its ends",)
    assert card.measured[0]["how"].startswith("end of")
    assert card.not_built == ("the version with spikes",)
    assert card.erratum.startswith("none") and card.notes == "a trial"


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
    path.write_text("{", encoding="utf-8")
    with pytest.raises(_card.CardError, match="small.json: is not JSON"):
        _card.load(path)
