"""A general cell in NEURON, for the nightly comparison (#635).

Test code: NEURON is a tool of the nightly job on Linux, never needed by
a user, and is imported only inside build() and run(). Nothing here
imports msoaxon, so the kinetics that NEURON runs come from the channel
files alone, by a second way: mod_text() writes a file's gates as NMODL.

How a cell of _general (its docstring has the units) becomes NEURON's:

- A compartment is a section of one segment, as long as it is thick, with
  the compartment's area: L = diam = sqrt(sa / pi) [um].
- An edge joins the child's 0 end to the middle of its parent. The child's
  half is then the whole resistance between the two, and its Ra is set so
  that this is 1 / g_ax.
- 1 nS/um^2 is 0.1 S/cm^2 and 1 ms nS/um^2 (pF/um^2) is 100 uF/cm^2. The
  leak is NEURON's pas. A step of pA is an IClamp of pA / 1000 [nA].
- A channel's current is nonspecific with the reversal potential that the
  cell gives its ion. No mod file reads celsius: the rate of the cell's
  temperature is written into the time constants once, as _general does.
- The run starts as a general cell does: at rest_mv, each gate at its
  steady state there (INITIAL). NEURON's variable step (CVode) is used
  with an absolute tolerance of ATOL.
"""

import math
import pathlib
import shutil
import subprocess
import sys
import zlib
from collections.abc import Mapping
from typing import Any

import numpy as np

FILES_C = 35.0  # [C]: what a file's curves hold at, as _general.FILES_C
Q10 = 3.0  # as _general.Q10
ATOL = 1e-9  # of CVode: mV for a voltage, a share of 1 for a gate
S_PER_CM2 = 0.1  # of 1 nS/um^2
UF_PER_CM2 = 100.0  # of 1 ms nS/um^2
_LINOID = """FUNCTION linoid(x) {
    if (fabs(x) < 1e-6) {
        linoid = 1 + x / 2
    } else {
        linoid = x / (1 - exp(-x))
    }
}
"""


def _n(x: float) -> str:
    """A number as NMODL reads it, with every digit."""
    return repr(float(x))


def _function(f: Mapping[str, Any]) -> str:
    """One function of a file as an NMODL expression of v."""
    kind = f["function"]
    if kind == "constant":
        return f"({_n(f['value'])})"
    d = f"(v - ({_n(f['mid_mv'])}))"
    if kind == "sigmoid":
        e = f"(1 + exp({d} / ({_n(f['slope_mv'])})))"
        if f["power"] != 1.0:
            e = f"{e}^({_n(f['power'])})"
        return f"(({_n(f['base'])}) + ({_n(f['scale'])}) / {e})"
    if kind == "exponential":
        return f"(({_n(f['scale'])}) * exp({d} / ({_n(f['slope_mv'])})))"
    if kind == "linoid":
        slope = f"({_n(f['slope_mv'])})"
        scale = f"(({_n(f['scale_per_mv'])}) * {slope})"
        return f"({scale} * linoid({d} / {slope}))"
    width = f"({_n(f['width_mv2'])})"
    return (
        f"(({_n(f['base'])}) + ({_n(f['scale'])}) * exp(-{d} * {d} / {width}))"
    )


def gate_text(gate: Any, rate: float) -> tuple[str, str]:
    """Returns a gate's steady state and time constant [ms] in NMODL.

    Args:
        gate: A _channel_file.Gate.
        rate: The rate factor of the run's temperature: the time constant
            is divided by it.
    """
    p = gate.parts
    if gate.mode == "alpha_beta":
        a, b = _function(p["alpha_per_ms"]), _function(p["beta_per_ms"])
        inf, tau = f"({a} / ({a} + {b}))", f"(1 / ({a} + {b}))"
    else:
        inf = _function(p["inf"])
        if gate.mode == "inf_tau":
            tau = _function(p["tau_ms"])
        else:
            total = " + ".join(_function(term) for term in p["terms"])
            top, base = _n(p["numerator_ms"]), _n(p["base_ms"])
            tau = f"(({top}) / ({total}) + ({base}))"
    s = gate.scale
    if s is not None and s["kind"] == "q10":
        degrees = (s["measured_c"] - s["target_c"]) / 10.0
        tau = f"({tau} * ({_n(s['q10'] ** degrees)}))"
    elif s is not None:
        sign = "*" if s["kind"] == "times" else "/"
        tau = f"({tau} {sign} ({_n(s['value'])}))"
    return inf, f"({tau} / ({_n(rate)}))"


def mod_text(version: Any, rate: float, suffix: str = "SUFFIX") -> str:
    """Returns one version of a channel as a mod file.

    Args:
        version: A _channel_file.Version.
        rate: The rate factor of the run's temperature.
        suffix: The mechanism's name.
    """
    gates = {name: gate_text(g, rate) for name, g in version.gates.items()}
    terms = [
        " * ".join([_n(w), *(f"g_{name}^{n}" for name, n in powers)])
        for w, powers in version.terms
    ]
    states = " ".join(f"g_{name}" for name in gates)
    start = "\n".join(f"    g_{n} = {n}_inf(v)" for n in gates)
    rates = "\n".join(
        f"    g_{n}' = ({n}_inf(v) - g_{n}) / {n}_tau(v)" for n in gates
    )
    curves = "\n".join(
        f"FUNCTION {n}_inf(v (mV)) {{\n    {n}_inf = {inf}\n}}\n"
        f"FUNCTION {n}_tau(v (mV)) (ms) {{\n    {n}_tau = {tau}\n}}"
        for n, (inf, tau) in gates.items()
    )
    return f"""NEURON {{
    SUFFIX {suffix}
    NONSPECIFIC_CURRENT i
    RANGE gbar, e
}}
UNITS {{
    (mV) = (millivolt)
    (mA) = (milliamp)
    (S) = (siemens)
}}
PARAMETER {{
    gbar = 0 (S/cm2)
    e = 0 (mV)
}}
ASSIGNED {{
    v (mV)
    i (mA/cm2)
}}
STATE {{ {states} }}
INITIAL {{
{start}
}}
BREAKPOINT {{
    SOLVE states METHOD cnexp
    i = gbar * ({" + ".join(terms)}) * (v - e)
}}
DERIVATIVE states {{
{rates}
}}
{curves}
{_LINOID}"""


def _placed(data: Mapping[str, Any], files: Mapping[str, Any]) -> list[tuple]:
    """For each entry of the cell's channels: suffix, mod text, e, density."""
    celsius = data.get("temperature_c", FILES_C)
    rate = data.get("q10", Q10) ** ((celsius - FILES_C) / 10.0)
    out = []
    for entry in data["channels"]:
        channel = files[entry["channel"]]
        body = mod_text(channel.version(entry.get("version")), rate)
        # by content: two cells' files of one name may differ
        suffix = f"{channel.name}_{zlib.crc32(body.encode()):08x}"
        e_mv = channel.reversal_mv
        if channel.ion != "nonspecific":
            e_mv = data[f"e_{channel.ion}_mv"]
        text = body.replace("SUFFIX SUFFIX", f"SUFFIX {suffix}")
        out.append((suffix, text, e_mv, entry["density"]))
    return out


def build(cells: list[tuple], folder: pathlib.Path) -> None:
    """Writes and compiles the mod files of the cells, and loads them.

    Once per process: NEURON cannot load a mechanism twice.

    Args:
        cells: Each cell as (data, files), as _general.General takes them.
        folder: An empty folder for the files.
    """
    import neuron  # noqa: PLC0415 (only the nightly job has it)

    for data, files in cells:
        for suffix, text, _, _ in _placed(data, files):
            (folder / f"{suffix}.mod").write_text(text, encoding="utf-8")
    tool = shutil.which("nrnivmodl") or (
        pathlib.Path(sys.executable).parent / "nrnivmodl"
    )
    done = subprocess.run(
        [str(tool), "."],
        cwd=folder,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        raise RuntimeError(f"nrnivmodl failed:\n{done.stdout}\n{done.stderr}")
    neuron.load_mechanisms(str(folder))


def run(
    data: Mapping[str, Any],
    files: Mapping[str, Any],
    step: tuple[float, float, float],
    t_end: float,
    every_ms: float,
) -> np.ndarray:
    """Runs the cell in NEURON with a current step at compartment 0.

    Args:
        data: The cell, as _general.General takes it.
        files: Its channel files by name; build() has had them.
        step: The step's start [ms], stop [ms] and current [pA].
        t_end: The end of the run [ms].
        every_ms: The grid of the result [ms].

    Returns:
        The voltages [mV]: a row per time of the grid from 0, a column
        per compartment.
    """
    from neuron import h  # noqa: PLC0415 (as build())

    h.load_file("stdrun.hoc")
    sa = np.asarray(data["sa"], dtype=float)
    rest = np.broadcast_to(np.asarray(data["rest_mv"], dtype=float), len(sa))
    sections = []
    for i, area in enumerate(sa):
        sec = h.Section(name=f"c{i}")
        sec.nseg = 1
        sec.L = sec.diam = math.sqrt(area / math.pi)
        sec.cm = data["cap"][i] * UF_PER_CM2
        sec.insert("pas")
        sec.g_pas = data["g_lk"][i] * S_PER_CM2
        sec.e_pas = data["vlk"][i]
        sections.append(sec)
    edges = zip(data["parent"], data["child"], data["g_ax"], strict=True)
    for parent, child, g_ax in edges:
        sec = sections[int(child)]
        sec.connect(sections[int(parent)](0.5), 0)
        # half the child is 1 / g_ax [ohm]: Ra [ohm cm] of L / 2 [um] over
        # pi diam^2 / 4 [um^2], and 1 cm is 1e4 um; L is diam
        sec.Ra = math.pi * sec.diam / 2.0 * 1e-4 / g_ax
    for suffix, _, e_mv, density in _placed(data, files):
        for i, g in density.items():
            sec = sections[int(i)]
            if sec.has_membrane(suffix):
                raise ValueError(f"compartment {i} has {suffix} twice")
            sec.insert(suffix)
            setattr(sec, f"gbar_{suffix}", g * S_PER_CM2)
            setattr(sec, f"e_{suffix}", e_mv)
    clamp = h.IClamp(sections[0](0.5))
    clamp.delay, clamp.dur = step[0], step[1] - step[0]
    clamp.amp = step[2] / 1000.0
    solver = h.CVode()
    solver.active(True)
    solver.rtol(0.0)
    solver.atol(ATOL)
    seen = [h.Vector().record(sec(0.5)._ref_v, every_ms) for sec in sections]
    for sec, v in zip(sections, rest, strict=True):
        # the middle alone: sec.v sets the section's ends too, and the 0
        # end of a child is the middle of its parent
        sec(0.5).v = v
    h.finitialize()  # without a voltage: every section keeps its own
    # a few steps more: the last rows of the grid come after their time
    h.continuerun(t_end + 5.0 * every_ms)
    rows = round(t_end / every_ms) + 1
    return np.array([np.array(v)[:rows] for v in seen]).T
