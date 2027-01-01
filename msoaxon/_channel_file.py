"""Channel files: one ion channel's gates and open fraction, as data (#612).

Private: no name here is public before the general cell is (#622), and the
models do not read these files yet. A file is strict JSON, one channel:

    format, version   "msoaxon-channel" and 1
    name, ion         ion is na or k (the cell has the reversal potential),
                      or nonspecific, which needs reversal_mv
    source, notes     where the numbers are from; notes may be left out
    versions          one or more, by name: where a paper and its code
                      disagree, both are kept; `default` names the one a
                      cell takes and `why` says why (needed with several)

A version has `gates` (by name) and `open`, the open fraction as a sum of
products: a list of {weight, powers}, powers a whole number per gate. A gate
has one of three modes:

    inf_tau      inf and tau_ms, each a function
    inf_rates    inf, and tau = numerator_ms / (sum of terms) + base_ms,
                 `terms` a list of functions without a unit
    alpha_beta   alpha_per_ms and beta_per_ms: inf = alpha / (alpha +
                 beta), tau = 1 / (alpha + beta)

and may have tau_scale: {kind: times, value}, {kind: over, value} (tau
divided by it) or {kind: q10, q10, measured_c, target_c} (tau times q10 **
((measured_c - target_c) / 10)). A function of the voltage V [mV] is one of
five, with d = V - mid_mv:

    constant      value
    sigmoid       base + scale / (1 + exp(d / slope_mv)) ** power
    exponential   scale * exp(d / slope_mv)
    linoid        scale_per_mv * d / (1 - exp(-d / slope_mv))
    gaussian      base + scale * exp(-d * d / width_mv2)

Every parameter is needed but `power` (1). Voltages, slopes and widths have
their unit in the name; base, scale and value have the unit of the field the
function is in (none for inf and terms, ms for tau_ms, 1 / ms for the two
rates). Midpoints have their own sign and slopes either sign, so (V + 46) /
-11 is mid_mv -46, slope_mv -11. An unknown or missing field, a number
outside its bounds, a steady state outside 0 to 1 or a time constant outside
1e-9 to 1e12 ms at any whole mV from -200 to +100 is refused, by name.

Names are NEURON's only for the same quantity in the same unit (the
owner's decision, #608): `ion` is na or k as in a mod file's USEION. `q10`
is no name of NEURON's: it is what mod files commonly call the factor per
10 degrees C, and means that here. No other field has a NEURON name, and
none has one with another meaning: a nonspecific channel's reversal
potential has no one name there (each mod file declares its own, `e` in
pas), so it is reversal_mv; measured_c and target_c are two temperatures of
a fit, fixed in the file, where NEURON's `celsius` is the temperature of a
run; a function's parameters are this format's own. gbar, diam, Ra and cm
are the cell's (#622) and not in a file.

Not in a file: the conductance density, which gates are held, the rate
factor of a temperature and the shifts of membrane(): they are the cell's.

Left out, each for the reason given:
- Python or other expressions in a file: nothing in a file is ever run.
- An expression tree of + - * / exp: any curve, but no bounds to check and
  no fixed set of slopes for the Jacobian (#615).
- alpha and beta only, as NEURON's oldest files: today's gates are fits of a
  steady state and a time constant, and rewriting them would move digits.
- A table of values: its step and its interpolation would be part of every
  result, and no paper of the list prints one.
- TOML: the standard library reads it but does not write it, and five
  levels of tables read worse than JSON's braces.
- NeuroML's own gate types: not compared type by type. The export of
  scripts/export_neuroml.py reads a gate's midpoint and slope back from
  its curve, so its files are no source of today's numbers.
"""

import dataclasses
import json
import pathlib
import re
from collections.abc import Mapping
from typing import Any

import numpy as np

FORMAT = "msoaxon-channel"
VERSION = 1
MAX_BYTES = 65536  # of a file: today's largest is under 4,000
MAX_ITEMS = 8  # versions, gates, terms of a sum, terms and powers of open
IONS = ("na", "k", "nonspecific")
_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
_LONG = 15  # digits: a longer whole number is read as a float
_MAX_EXP = 650.0  # where exponents stop growing, as constants._MAX_EXP
# where a gate's curves are checked [mV], and what a time constant may be
# [ms]: the range and the limits of constants.two_gate_h
_V_CHECK = np.arange(-200.0, 101.0)
_TAU_MS = (1e-9, 1e12)

# Bounds, both included. A slope's are of its size: it has either sign.
_MV = (-200.0, 200.0)
_SLOPE_MV = (0.5, 1000.0)
_ANY = (-1e9, 1e9)
_ABOVE_0 = (1e-9, 1e9)
_FACTOR = (1e-6, 1e6)
_CELSIUS = (0.0, 50.0)
# function: its parameters' bounds; a third number is the default
_FUNCTIONS = {
    "constant": {"value": _ANY},
    "sigmoid": {
        "base": _ANY,
        "scale": _ANY,
        "mid_mv": _MV,
        "slope_mv": _SLOPE_MV,
        "power": (1e-3, 8.0, 1.0),
    },
    "exponential": {"scale": _ANY, "mid_mv": _MV, "slope_mv": _SLOPE_MV},
    "linoid": {"scale_per_mv": _ANY, "mid_mv": _MV, "slope_mv": _SLOPE_MV},
    "gaussian": {
        "base": _ANY,
        "scale": _ANY,
        "mid_mv": _MV,
        "width_mv2": (1e-6, 1e6),
    },
}
_SCALES = {
    "times": {"value": _FACTOR},
    "over": {"value": _FACTOR},
    "q10": {"q10": (1.0, 10.0), "measured_c": _CELSIUS, "target_c": _CELSIUS},
}
# mode: its fields, each a function ("f"), a list of them, or bounds
_MODES = {
    "inf_tau": {"inf": "f", "tau_ms": "f"},
    "inf_rates": {
        "inf": "f",
        "numerator_ms": _ABOVE_0,
        "base_ms": (0.0, 1e9),
        "terms": "list",
    },
    "alpha_beta": {"alpha_per_ms": "f", "beta_per_ms": "f"},
}


class ChannelFileError(ValueError):
    """A channel file is refused: the file, the field, then what is wrong."""


def _show(x: Any) -> str:
    """Returns x for a message: short, whatever it is."""
    if isinstance(x, int) and abs(x) >= 10**_LONG:
        return f"a whole number of more than {_LONG} digits"
    text = repr(x)
    return text if len(text) <= 60 else f"{text[:57]}..."


def _fields(
    obj: Any, where: str, needed: tuple, allowed: tuple | None = ()
) -> dict:
    """Returns the object `obj`: it has `needed`, and no more than `allowed`.

    With allowed None, any other field may be there: the caller checks them.
    """
    if not isinstance(obj, dict):
        raise ChannelFileError(f"{where}: must be an object, got {_show(obj)}")
    for key in obj if allowed is not None else ():
        if key not in needed and key not in allowed:
            units = [k for k in (*needed, *allowed) if k.startswith(f"{key}_")]
            hint = f"; with its unit it is {units[0]!r}" if units else ""
            raise ChannelFileError(f"{where}.{key}: unknown field{hint}")
    for key in needed:
        if key not in obj:
            raise ChannelFileError(f"{where}.{key}: missing")
    return obj


def _number(x: Any, where: str, bounds: tuple, size: bool = False) -> float:
    """Returns x as a float within bounds; with size, its size is."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ChannelFileError(f"{where}: must be a number, got {_show(x)}")
    low, high = bounds[:2]
    # a whole number too large for a float is beyond every bound
    if not low <= (abs(x) if size else x) <= high:
        raise ChannelFileError(
            f"{where}: must be between {low:g} and {high:g}"
            f"{' in size, of either sign' * size}, got {_show(x)}"
        )
    return float(x)


def _text(obj: dict, key: str, where: str) -> str:
    """Returns the text obj[key]: not empty, at most 2,000 characters."""
    x = obj[key]
    if not isinstance(x, str) or not 0 < len(x) <= 2000:
        raise ChannelFileError(
            f"{where}{key}: must be text of 1 to 2,000 characters, got "
            f"{_show(x)}"
        )
    return x


def _named(obj: Any, where: str, least: int = 1) -> dict:
    """Returns the object `obj` of `least` to MAX_ITEMS named entries."""
    _fields(obj, where, (), None)
    _counted(obj, where, least)
    for name in obj:
        if not _NAME.fullmatch(name):
            raise ChannelFileError(
                f"{where}.{name}: must be a name: a lower-case letter, "
                "then up to 31 letters, digits or _"
            )
    return obj


def _counted(obj: Any, where: str, least: int = 1) -> None:
    if not least <= len(obj) <= MAX_ITEMS:
        raise ChannelFileError(
            f"{where}: must have {least} to {MAX_ITEMS} entries, got {len(obj)}"
        )


def _choice(obj: dict, key: str, where: str, table: Any) -> Any:
    """Returns obj[key], which is one of `table`'s."""
    _fields(obj, where, (key,), None)
    kind = obj[key]
    if not isinstance(kind, str) or kind not in table:
        raise ChannelFileError(
            f"{where}.{key}: must be one of {', '.join(table)}, got "
            f"{_show(kind)}"
        )
    return kind


def _tagged(obj: Any, where: str, tag: str, table: dict) -> dict[str, Any]:
    """Returns the checked numbers of an object whose `tag` names its kind."""
    kind = _choice(_fields(obj, where, (tag,), None), tag, where, table)
    spec = table[kind]
    needed = tuple(k for k, bounds in spec.items() if len(bounds) == 2)
    _fields(obj, where, (tag, *needed), tuple(spec))
    out = {tag: kind}
    for key, bounds in spec.items():
        out[key] = (
            _number(obj[key], f"{where}.{key}", bounds, key == "slope_mv")
            if key in obj
            else bounds[2]
        )
    return out


def _linoid(x: np.ndarray | float) -> np.ndarray | float:
    """Returns x / (1 - exp(-x)): 1 at x = 0 (as constants._linoid)."""
    y = np.abs(x)
    with np.errstate(invalid="ignore"):
        r = (
            y
            * np.exp(np.maximum(np.minimum(x, 0.0), -_MAX_EXP))
            / -np.expm1(-y)
        )
    return np.where(y == 0.0, 1.0, r)[()]


def value(f: Mapping[str, Any], v: np.ndarray | float) -> np.ndarray | float:
    """Evaluates one checked function of a file at the voltages v [mV].

    The order of the operations is the one of msoaxon.constants, so that
    today's gates come out to the last bit where the form is the same.

    Args:
        f: The function, as a gate holds it.
        v: Membrane potential [mV].

    Returns:
        Its value, in the unit of the field it is in.
    """
    kind = f["function"]
    if kind == "constant":
        return (f["value"] + np.zeros_like(v, dtype=float))[()]
    d = v - f["mid_mv"]
    if kind == "sigmoid":
        with np.errstate(over="ignore"):  # 1 / inf is the limit, 0
            e = 1.0 + np.exp(d / f["slope_mv"])
        if f["power"] == 1.0:
            return f["scale"] / e + f["base"]
        return f["scale"] * e ** -f["power"] + f["base"]
    if kind == "exponential":
        return f["scale"] * np.exp(np.minimum(d / f["slope_mv"], _MAX_EXP))
    if kind == "linoid":
        return f["scale_per_mv"] * f["slope_mv"] * _linoid(d / f["slope_mv"])
    return f["base"] + f["scale"] * np.exp(-(d * d) / f["width_mv2"])


@dataclasses.dataclass(frozen=True)
class Gate:
    """One gate: its mode, that mode's checked fields and its tau_scale."""

    mode: str
    parts: Mapping[str, Any]
    scale: Mapping[str, Any] | None

    def _rates(self, v: np.ndarray | float) -> tuple:
        p = self.parts
        return value(p["alpha_per_ms"], v), value(p["beta_per_ms"], v)

    def inf(self, v: np.ndarray | float) -> np.ndarray | float:
        """Returns the steady state at the voltages v [mV]."""
        if self.mode != "alpha_beta":
            return value(self.parts["inf"], v)
        alpha, beta = self._rates(v)
        return alpha / (alpha + beta)

    def tau_ms(self, v: np.ndarray | float) -> np.ndarray | float:
        """Returns the time constant [ms] at the voltages v [mV]."""
        p = self.parts
        if self.mode == "inf_tau":
            tau = value(p["tau_ms"], v)
        elif self.mode == "inf_rates":
            first, *rest = (value(term, v) for term in p["terms"])
            for term in rest:
                first = first + term
            tau = p["numerator_ms"] / first + p["base_ms"]
        else:
            alpha, beta = self._rates(v)
            tau = 1.0 / (alpha + beta)
        s = self.scale
        if s is None:
            return tau
        if s["kind"] == "over":
            return tau / s["value"]
        if s["kind"] == "times":
            return s["value"] * tau
        return s["q10"] ** ((s["measured_c"] - s["target_c"]) / 10.0) * tau


@dataclasses.dataclass(frozen=True)
class Version:
    """One version of a channel: its gates and its open fraction."""

    gates: Mapping[str, Gate]
    terms: tuple[tuple[float, tuple[tuple[str, int], ...]], ...]
    note: str

    def open(self, gates: Mapping[str, Any]) -> np.ndarray | float:
        """Returns the open fraction for the gates' values, by name."""
        total = None
        for weight, powers in self.terms:
            term = weight
            for name, power in powers:
                term = term * gates[name] ** power
            total = term if total is None else total + term
        return total


@dataclasses.dataclass(frozen=True)
class Channel:
    """A channel file's content, checked."""

    name: str
    ion: str
    reversal_mv: float | None
    source: str
    notes: str
    default: str
    why: str
    versions: Mapping[str, Version]

    def version(self, name: str | None = None) -> Version:
        """Returns the named version, or the default one."""
        return self.versions[self.default if name is None else name]


def _gate(obj: Any, where: str) -> Gate:
    mode = _choice(_fields(obj, where, (), None), "mode", where, _MODES)
    spec = _MODES[mode]
    _fields(obj, where, ("mode", *spec), ("tau_scale",))
    parts = {}
    for key, kind in spec.items():
        at = f"{where}.{key}"
        if kind == "f":
            parts[key] = _tagged(obj[key], at, "function", _FUNCTIONS)
        elif kind == "list":
            if not isinstance(obj[key], list):
                raise ChannelFileError(f"{at}: must be a list")
            _counted(obj[key], at)
            parts[key] = tuple(
                _tagged(term, f"{at}[{i}]", "function", _FUNCTIONS)
                for i, term in enumerate(obj[key])
            )
        else:
            parts[key] = _number(obj[key], at, kind)
    scale = None
    if "tau_scale" in obj:
        scale = _tagged(obj["tau_scale"], f"{where}.tau_scale", "kind", _SCALES)
    gate = Gate(mode, parts, scale)
    with np.errstate(all="ignore"):
        curves = (("inf", gate.inf(_V_CHECK), (0.0, 1.0), ""),) + (
            ("tau_ms", gate.tau_ms(_V_CHECK), _TAU_MS, " ms"),
        )
    for name, y, (low, high), unit in curves:
        bad = ~((y >= low) & (y <= high))
        if bad.any():
            raise ChannelFileError(
                f"{where}.{name}: must stay between {low:g} and {high:g}{unit}"
                f" from -200 to 100 mV, got {float(y[bad][0])!r} at "
                f"{_V_CHECK[bad][0]:g} mV"
            )
    return gate


def _version(obj: Any, where: str) -> Version:
    _fields(obj, where, ("gates", "open"), ("note",))
    gates = {
        name: _gate(gate, f"{where}.gates.{name}")
        for name, gate in _named(obj["gates"], f"{where}.gates", 0).items()
    }
    at = f"{where}.open"
    if not isinstance(obj["open"], list):
        raise ChannelFileError(f"{at}: must be a list")
    _counted(obj["open"], at)
    terms = []
    for i, term in enumerate(obj["open"]):
        _fields(term, f"{at}[{i}]", ("weight", "powers"))
        weight = _number(term["weight"], f"{at}[{i}].weight", (1e-9, 1.0))
        powers = _fields(term["powers"], f"{at}[{i}].powers", (), None)
        for name, power in powers.items():
            if name not in gates:
                raise ChannelFileError(
                    f"{at}[{i}].powers.{name}: is not one of the gates"
                )
            if type(power) is not int or not 1 <= power <= MAX_ITEMS:
                raise ChannelFileError(
                    f"{at}[{i}].powers.{name}: must be a whole number from 1 "
                    f"to {MAX_ITEMS}, got {_show(power)}"
                )
        terms.append((weight, tuple(powers.items())))
    if sum(weight for weight, _ in terms) > 1.0 + 1e-9:
        raise ChannelFileError(f"{at}: the weights must not sum to more than 1")
    for name in gates:
        if not any(name in dict(powers) for _, powers in terms):
            raise ChannelFileError(
                f"{where}.gates.{name}: is in no term of open"
            )
    note = _text(obj, "note", f"{where}.") if "note" in obj else ""
    return Version(gates, tuple(terms), note)


def _channel(data: Any) -> Channel:
    needed = ("format", "version", "name", "ion", "source", "default")
    _fields(data, "", (*needed, "versions"), ("notes", "why", "reversal_mv"))
    if data["format"] != FORMAT:
        raise ChannelFileError(
            f"format: must be {FORMAT!r}, got {_show(data['format'])}"
        )
    if type(data["version"]) is not int or data["version"] != VERSION:
        raise ChannelFileError(
            f"version: this reader knows version {VERSION}, got "
            f"{_show(data['version'])}"
        )
    name = _text(data, "name", "")
    if not _NAME.fullmatch(name):
        raise ChannelFileError(f"name: must be a name, got {_show(name)}")
    ion = _choice(data, "ion", "", IONS)
    own = ion == "nonspecific"
    if own != ("reversal_mv" in data):
        raise ChannelFileError(
            "reversal_mv: missing"
            if own
            else f"reversal_mv: the cell has the reversal potential of {ion}"
        )
    versions = _named(data["versions"], "versions")
    default = _choice(data, "default", "", versions)
    if len(versions) > 1 and "why" not in data:
        raise ChannelFileError(
            f"why: missing: say why {default!r} is the default"
        )
    return Channel(
        name=name,
        ion=ion,
        reversal_mv=_number(data["reversal_mv"], "reversal_mv", _MV)
        if own
        else None,
        source=_text(data, "source", ""),
        notes=_text(data, "notes", "") if "notes" in data else "",
        default=default,
        why=_text(data, "why", "") if "why" in data else "",
        versions={
            key: _version(version, f"versions.{key}")
            for key, version in versions.items()
        },
    )


def parse(data: Any, name: str = "channel") -> Channel:
    """Checks the content of a channel file.

    Args:
        data: What json.load returned.
        name: The file's name, for the messages.

    Returns:
        The channel.

    Raises:
        ChannelFileError: If anything in it is not as the format says; the
            message names the file, the field and the limit.
    """
    try:
        return _channel(data)
    except ChannelFileError as error:
        text = str(error)
        raise ChannelFileError(
            f"{name}: {text.removeprefix(': ').removeprefix('.')}"
        ) from None


def _constant(text: str) -> None:
    raise ChannelFileError(f": {text} is not a number of JSON")


def _whole(text: str) -> int | float:
    # int() refuses more than 4300 digits with a ValueError of its own. No
    # field needs more than _LONG: a longer one is read as a float, which
    # its field then refuses by name.
    return int(text) if len(text) <= _LONG else float(text)


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out = dict(pairs)
    if len(out) != len(pairs):
        keys = [key for key, _ in pairs]
        twice = next(key for key in keys if keys.count(key) > 1)
        raise ChannelFileError(f': "{twice}" is there twice')
    return out


def load(path: str | pathlib.Path) -> Channel:
    """Reads and checks a channel file.

    Args:
        path: The file: JSON in UTF-8 of at most MAX_BYTES, in which no key
            is there twice, no number is NaN or infinite and nothing is
            nested deeper than Python's decoder goes. A whole number of
            more than 15 digits is read as a float.

    Returns:
        The channel.

    Raises:
        ChannelFileError: If it is not such a file, or as parse.
    """
    path = pathlib.Path(path)
    with path.open("rb") as file:
        raw = file.read(MAX_BYTES + 1)
    try:
        if len(raw) > MAX_BYTES:
            raise ChannelFileError(f": larger than {MAX_BYTES} bytes")
        data = json.loads(
            raw.decode("utf-8"),
            parse_constant=_constant,
            parse_int=_whole,
            object_pairs_hook=_pairs,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ChannelFileError(
            f"{path.name}: is not JSON in UTF-8: {error}"
        ) from None
    except RecursionError:  # of the decoder, at about a thousand levels
        raise ChannelFileError(f"{path.name}: is nested too deeply") from None
    except ChannelFileError as error:
        raise ChannelFileError(f"{path.name}{error}") from None
    return parse(data, path.name)
