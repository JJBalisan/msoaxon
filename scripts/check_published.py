"""Checks PYTHON.md's tables against a fresh run of the crate.

    uv run scripts/check_published.py                       # run, then compare
    uv run scripts/check_published.py --reuse --out-dir DIR  # compare only

Part of #28, exit conditions 2 and 3: checks P3g and P9 of
docs/design/rust-port.md, and P2's "no flipped decision". It runs the scripts
behind the tables in native mode, reads the numbers PYTHON.md prints, and holds
each to the value just computed: they may differ by the tolerance approved for
that quantity (TOLERANCES) plus half a unit of the last digit printed. It also
fails if benchmark_search.py --check finds a decision that the settled stop
changes. nightly.yml runs it.

It lists as well every number within tolerance that would print differently
now. KNOWN holds the numbers outside their tolerance that are understood.

Not checked: the numbers in running text, and the tables that only sort other
tables' rows or hold timings.
"""

import argparse
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

from msoaxon import Multi, Two, _fast, coincidence, models, somatic, two

REPO = pathlib.Path(__file__).resolve().parents[1]

# (relative, absolute) tolerance by quantity, native against the published
# value: P3 (rust-port.md, section 3) and P9 (rust-port-decisions.md, N3a)
TOLERANCES = {
    "count": (0.0, 0.0),  # trials and spikes at fixed seeds, and shares of them
    "threshold": (2e-4, 0.0),  # nS and pA
    "rise": (0.0, 0.01),  # nS, a threshold less another
    "window": (0.0, 1.0),  # us: widths, edges, centres, half-widths
    "window, P3g": (0.0, 0.5),  # us: the Na tables'
    "ms": (0.0, 1e-3),  # conduction times: as the windows
    "mV": (0.0, 0.06),
    "rin": (1e-3, 0.0),
    "resonance": (5e-3, 0.0),  # the input resistance and Q of resonance.py
    "Hz": (0.0, 2.0),
    "train Hz": (0.0, 6.0),  # the flat minimum of the EPSG-train threshold
    "none": (0.0, 0.0),  # no tolerance was approved: must print the same
}

# (table, row, number), counted from 1 -> why it is outside its tolerance
_TIE = (
    "a tie on ap_amplitude's 1 us grid, one point being 0.31 mV: exact mode "
    "gives 26.09 at rtol 1e-8 and 1e-10 but 25.78 at 1e-9, as native always"
)
KNOWN = {
    ("dendrites", 9, 8): _TIE,
    ("dendrites, 200 ohm cm", 9, 8): _TIE,
    ("dendrites, 200 ohm cm", 6, 4): "a ratio: 1.01495 native, 1.01502 exact",
}

SCRIPTS = {
    "na_availability": ["na_availability.py"],
    "inhibition_window": ["inhibition_window.py"],
    "event_protocols": ["event_protocols.py"],
    "coupling_plane_ref": ["coupling_plane_ref.py"],
    "jing_deprivation": ["jing_deprivation.py"],
    "axon_geometry": ["axon_geometry.py"],
    "axon_geometry_0.5": [
        *("axon_geometry.py", "--rows", "lehnert", "ld"),
        *("--lead", "0.5"),
    ],
    "axon_geometry_0.7": [
        *("axon_geometry.py", "--rows", "lehnert", "ld"),
        *("--lead", "0.7"),
    ],
    "coincidence_window": ["coincidence_window.py"],
    "somatic_spike": ["somatic_spike.py"],
    "initiation_site": ["initiation_site.py"],
    "resonance": ["resonance.py"],
    "dendrites": ["dendrites.py"],
    "dendrites_200": ["dendrites.py", "--dendrite-ra", "200"],
    "dendrites_soma": ["dendrites.py", "--klt-from-soma"],
    "dendrites_soma_200": [
        *("dendrites.py", "--klt-from-soma", "--dendrite-ra", "200"),
    ],
    "benchmark_search": ["benchmark_search.py", "--check"],
}

Value = tuple[float | None, str]  # the number, or None for "none"; its kind
Row = list[Value]
Results = dict[str, Any]  # a run's name -> its JSON


def run_scripts(out: pathlib.Path, names: list[str]) -> list[str]:
    """Runs the scripts in native mode; returns the names of those that fail.

    A fall-back to another mode is an error in the scripts and their workers.
    """
    env = dict(os.environ, MSOAXON_MODE="native")
    fallback = 'error:mode="native" asked for:UserWarning'
    env["PYTHONWARNINGS"] = ",".join(
        w for w in (env.get("PYTHONWARNINGS"), fallback) if w
    )
    failed = []
    for name in names:
        script, *args = SCRIPTS[name]
        option = {"initiation_site": "--json", "benchmark_search": "--out"}
        target = out / name
        if name == "initiation_site":
            target.mkdir(exist_ok=True)
            target /= "initiation_site.json"
        cmd = [sys.executable, str(REPO / "scripts" / script), *args]
        cmd += [option.get(name, "--out-dir"), str(target)]
        start = time.perf_counter()
        with open(out / f"{name}.txt", "w", encoding="utf-8") as log:
            # this interpreter on the repo's own scripts
            status = subprocess.run(  # noqa: S603
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
            ).returncode
        wall = time.perf_counter() - start
        print(f"ran {name}: exit {status}, {wall:.0f} s", flush=True)
        if status != 0:
            failed.append(name)
    return failed


def load(out: pathlib.Path) -> Results:
    """Reads the JSON each script saved."""
    files = {name: f"{args[0][:-3]}.json" for name, args in SCRIPTS.items()}
    files["benchmark_search"] = "settled-stop_tol0.0001.json"
    return {
        name: json.loads((out / name / file).read_text(encoding="utf-8"))
        for name, file in files.items()
    }


# --- the rows of each table, in the order PYTHON.md prints them ------------


def coupling(r: Results) -> Iterator[Row]:
    """The Na conductance and the window over the coupling plane."""
    # without the model's own constants, which lie between the grid's points
    points = [
        p
        for p in r["coupling_plane_ref"]["points"]
        if round(p["couple12"], 1) == p["couple12"]
    ]
    for c12 in sorted({p["couple12"] for p in points}):
        row: Row = []
        for p in points:
            if p["couple12"] != c12:
                continue
            if p["gna_ref"] is None:
                row.append((None, "count"))
            else:
                row += [(p["gna_ref"], "threshold"), (p["window_us"], "window")]
        yield row


def windows(r: Results) -> Iterator[Row]:
    """The 3% windows by model and EPSG."""
    cells = r["coincidence_window"]["half_widths_us"]
    for a, b in zip(cells[::2], cells[1::2], strict=True):
        yield [(a["margin_0.03"], "window"), (b["margin_0.03"], "window")]


def criterion(_: Results) -> Iterator[Row]:
    """The one table no script writes: the 10 mV criterion against 50%."""
    goldwyn = {k: v for k, v in two.GOLDWYN_2019.items() if k != "v0"}
    cells: list[models.Cell] = [Multi(), Two(), Two(v0=-58.0, params=goldwyn)]
    for cell in cells:
        height = coincidence.axon_spike_height(cell)
        row: Row = [(height, "mV"), (height / 2, "mV")]
        for kind, percent, measure in (
            (
                *("threshold", 0.04),
                lambda crit, c=cell: coincidence.coincident_threshold(
                    c, 0.0, criterion=crit
                ),
            ),
            (
                *("window", 1.0),
                lambda crit, c=cell: (
                    1e3
                    * coincidence.coincidence_window(
                        c, 0.03, criterion=crit
                    ).width
                ),
            ),
            (
                *("threshold", 0.04),
                lambda crit, c=cell: somatic.rheobase_current(
                    c, criterion=crit
                ),
            ),
        ):
            a, b = (
                measure(x)
                for x in (coincidence.FACTOR, coincidence.Relative(0.5))
            )
            row += [(a, kind), (b, kind), (100 * (b / a - 1), f"±{percent}")]
        yield row


def initiation(r: Results) -> Iterator[Row]:
    """The share of spikes from node 1 or 2, and their number."""
    runs = r["initiation_site"]["sustained"]
    for g_e in sorted({x["gE"] for x in runs}):
        row: Row = []
        for x in (x for x in runs if x["gE"] == g_e):
            n = x["n_spikes"]
            if n == 0:
                row.append((None, "count"))
            elif n == 1:
                row.append((1, "count"))
            else:
                share = 100 * (x["node1"] + x["node2"])
                row += [(share, "count"), (n, "count")]
        yield row


def somatic_spike(r: Results) -> Iterator[Row]:
    """The spike's amplitude at each step size."""
    cells = [v for k, v in r["somatic_spike"].items() if k != "meta"]
    for i in (0, 1, 2):
        yield [(s["amplitude"], "mV") for s in cells[i]["spikes"]]


def resonance(r: Results) -> Iterator[Row]:
    """The published five of resonance.py's seven arms."""
    for arm in list(r["resonance"]["results"].values())[:5]:
        row: Row = [(arm["rin"]["rin_steady"], "resonance")]
        sub = arm["subthreshold"]
        if sub["resonant"]:
            row += [(sub["f_res"], "Hz"), (sub["q"], "resonance")]
        else:
            row.append((None, "count"))
        for key, kind in (("spike", "Hz"), ("epsg", "train Hz")):
            best = arm[key]["f_best"] if arm[key]["resonant"] else None
            row.append((best, kind))
        yield row


def na_availability(model: str) -> Callable[[Results], Iterator[Row]]:
    """The rows of one model's table."""

    def rows(r: Results) -> Iterator[Row]:
        for c in r["na_availability"][model]:
            spikes = c["spike_amplitude_mV"]
            if None in spikes.values():  # no inflection: the peaks instead
                spikes = c["spike_peak_above_rest_mV"]
            yield [
                (100 * c["inactivated"], "count"),
                (c["rheobase_pA"], "threshold"),
                (c["rin_steady_MOhm"], "rin"),
                (c["epsp_half_width_us"], "window"),
                (c["window_3pct_us"], "window, P3g"),
                *((x, "mV") for x in spikes.values()),
            ]

    return rows


def fibres(r: Results) -> Iterator[Row]:
    """The fibre drive: probabilities, then the half-widths' spread."""
    for key in ("multi_2", "multi_3", "two_2", "two_3"):
        cell = r["event_protocols"]["fibres"][key]
        prob, w = cell["probability"], cell["half_widths_us"]
        mean = sum(w) / len(w)
        sd = math.sqrt(sum((x - mean) ** 2 for x in w) / len(w))
        centre = sum(p[len(p) // 2] for p in prob) / len(prob)
        ends = sum(p[0] + p[-1] for p in prob) / (2 * len(prob))
        row = (centre, ends, mean, sd, min(w), max(w))
        yield [(x, "count") for x in row]


def prepulse(r: Results) -> Iterator[Row]:
    """The pair threshold, and its rise after each pre-pulse."""
    for cell in r["event_protocols"]["prepulse"].values():
        yield [(cell["th0"], "threshold"), *((x, "rise") for x in cell["rise"])]


def trains(r: Results) -> Iterator[Row]:
    """The input resistance during EPSC trains."""
    for cell in r["event_protocols"]["trains"].values():
        yield [
            (cell["rin_rest"], "rin"),
            (cell["rin_train"], "rin"),
            (100 * cell["change"], "±0.1"),
            (cell["depolarisation"], "mV"),
        ]


def itd(r: Results) -> Iterator[Row]:
    """The ITD sweep's summary."""
    for model in ("multi", "two"):
        c = r["event_protocols"]["itd"][model]
        times = [1e3 * c[k] for k in ("width", "centre", "centroid")]
        yield [(c["peak"], "count"), *((x, "count") for x in times)]


def inhibition(r: Results) -> Iterator[Row]:
    """Width and shift of the window, by dt_inh."""
    cells = [v for k, v in r["inhibition_window"].items() if k[0] in "42"]
    for dt in cells[0]:
        row: Row = []
        for cell in cells:
            x, none = cell[dt], cell["none"]
            shift = (x["lo"] + x["hi"] - none["lo"] - none["hi"]) / 2
            row += [
                (1e3 * (x["hi"] - x["lo"]), "window"),
                (1e3 * shift, "window"),
            ]
        yield row


def jing(r: Results) -> Iterator[Row]:
    """The single-spike and repetitive thresholds."""
    for x in r["jing_deprivation"]["rows"]:
        yield [
            (x["single_pA"], "threshold"),
            (x["repetitive_pA"], "threshold"),
        ]


def dendrites(r: Results) -> Iterator[Row]:
    """The rows as (lumped), default and soma-density columns."""
    d, s = r["dendrites"], r["dendrites_soma"]
    lumped = d["A_rin_tau"]["lumped"]
    multi = list(r["coincidence_window"]["half_widths_us"])[:2]
    first: list[Row] = [
        [(lumped["rin_steady"], "rin"), (lumped["rin_peak"], "rin")],
        [(d["B_epsp"]["lumped, EPSG at soma"]["half_width_us"], "window")],
        *([] for _ in range(4)),
        [(x["margin_0.03"], "window") for x in multi],
        [],
        [
            (x["amplitude"], "mV")
            for x in next(iter(r["somatic_spike"].values()))["spikes"]
        ],
    ]
    for a, b, c in zip(first, dendrite_rows(d), dendrite_rows(s), strict=True):
        yield a + b + c


def dendrite_rows(d: dict[str, Any]) -> list[Row]:
    """One variant's column of the dendrites table."""
    epsp, th = d["B_epsp"], list(d["C_threshold"].values())
    mid = epsp["dendritic, EPSG mid-dendrite (100 um)"]
    return [
        [
            (d["A_rin_tau"]["dendritic"][k], "rin")
            for k in ("rin_steady", "rin_peak")
        ],
        [(epsp["dendritic, EPSG at soma"]["half_width_us"], "window")],
        [
            (mid["amp"], "mV"),
            (mid["rise_us"], "window"),
            (mid["half_width_us"], "window"),
        ],
        [
            (
                epsp["mid-dendrite, dendritic KLT removed"]["half_width_us"],
                "window",
            )
        ],
        [(x, "threshold") for x in th[:2]],
        [(d["D_summation"]["ratio"], "none")],
        [
            (x["margin_0.03"], "window")
            for x in d["E_window_bilateral_dendritic_us"].values()
        ],
        [(100 * d["F_soma_pair_curve"]["max_rel_diff"], "±0.1")],
        [(x, "mV") for x in d["G_somatic_spike"]["amplitudes_mV"].values()],
    ]


def resistivity(r: Results) -> Iterator[Row]:
    """Each row as default 100 -> 200 ohm cm, then soma density 100 -> 200."""
    names = ("", "_200", "_soma", "_soma_200")
    runs = [r[f"dendrites{x}"] for x in names]
    cols = [dendrite_rows(d) for d in runs]
    for d, col in zip(runs, cols, strict=True):
        soma = d["B_epsp"]["dendritic, EPSG at soma"]
        mid = d["B_epsp"]["dendritic, EPSG mid-dendrite (100 um)"]
        col[1].insert(0, (soma["amp"], "mV"))
        del col[2][1]  # the rise is not in this table
        col[3] = [(mid["amp"] / soma["amp"], "none")]
    for row in zip(*cols, strict=True):
        yield [x for cell in row for x in cell]


def geometry(section: str) -> Callable[[Results], Iterator[Row]]:
    """The thresholds, spikes and conduction of axon_geometry.py's rows."""

    def rows(r: Results) -> Iterator[Row]:
        for x in r["axon_geometry"][section]:
            yield [
                (x["threshold"], "threshold"),
                (x["conducted"], "threshold"),
                (x["spike_height"], "mV"),
                (x["rheobase"], "threshold"),
                *((v, "mV") for v in x["somatic_spike"]),
                (x["window_us"], "window"),
                (x["conduction_ms"], "ms"),
                (x["speed_m_s"], "none"),
            ]

    return rows


def shares(drive: dict[str, Any]) -> Row:
    """The share of spikes from any node, node 1 or 2, and beyond."""
    near, far = drive["distal"], drive["other"]
    return [(100 * x, "count") for x in (near + far, near, far)]


def sites(section: str, detector: str) -> Callable[[Results], Iterator[Row]]:
    """Where spikes start by one detector, at the weak and default drives."""

    def rows(r: Results) -> Iterator[Row]:
        for x in r["axon_geometry"][section]:
            if detector == "sites":
                row: Row = [(x["lead"], "none")]
            else:
                row = [(1e3 * x["node_step_ms"], "window")]
            for drive in x[detector]:
                row += [(drive["n"], "count"), *shares(drive)]
            yield row

    return rows


def diameters(r: Results) -> Iterator[Row]:
    """The shares by axon diameter, from the rows that change only that."""
    d = r["axon_geometry"]
    at = {x["label"]: x for x in d["lehnert"] + d["ld"]}
    for label in (
        "diameter 0.5 um",
        "diameter 0.6 um",
        "default",
        "diameter 0.8 um",
        "L/d 120 by diameter",
        "diameter 1.5 um",
        "L/d 60 by diameter",
    ):
        x = at[label]
        weak, default = x["peak_sites"]
        ours = [shares(drive)[0] for drive in x["sites"]]
        yield [*shares(weak), *shares(default), *ours]


def margins(r: Results) -> Iterator[Row]:
    """The weak drive's share at node 1 or 2, by the detector's margin."""
    runs = [
        r[name]["lehnert"] + r[name]["ld"][1:]  # both start with the default
        for name in ("axon_geometry_0.5", "axon_geometry", "axon_geometry_0.7")
    ]
    for row in zip(*runs, strict=True):
        yield [(100 * x["sites"][0]["distal"], "count") for x in row]


def voltage(r: Results) -> Iterator[Row]:
    """The somatic voltage thresholds."""
    for x in r["axon_geometry"]["goethals"]["points"]:
        yield [
            (x["axial_MOhm"], "none"),
            (x["g_na_nS"], "none"),
            (x["AIS"], "mV"),
            (x["conducted"], "mV"),
        ]


def slopes(r: Results) -> Iterator[Row]:
    """The voltage threshold's fall per e-fold."""
    for x in r["axon_geometry"]["goethals"]["slopes"]:
        yield [(x[k], "none") for k in ("length", "position", "axial")]


def myelin(r: Results) -> Iterator[Row]:
    """Thresholds and conduction by the myelin's capacitance."""
    for x in r["axon_geometry"]["myelin"]["points"]:
        yield [
            (x["threshold"], "threshold"),
            (x["conducted"], "threshold"),
            (x["last_peak"], "mV"),
            (x["conduction_ms"], "ms"),
            (x["sustained"], "count"),
        ]


def failure_edge(r: Results) -> Iterator[Row]:
    """The capacitance at which a pair's spike stops, and x the default."""
    for x in r["axon_geometry"]["myelin"]["edges"]:
        yield [(x["edge"], "none"), (x["edge"] / 0.01, "none")]


class Table(NamedTuple):
    """One of PYTHON.md's tables."""

    name: str
    header: str  # how its header row starts
    rows: Callable[[Results], Iterator[Row]]
    columns: slice = slice(1, None)  # the cells that hold results
    skip: int = 0  # rows of other people's numbers at the top
    nth: int | None = None  # which of two with this header, from 0


TABLES = [
    Table("coupling plane", "| couple12 \\ couple21", coupling),
    Table("coincidence windows", "| Model | Model EPSG (decay", windows),
    Table("spike criterion", "| Model | Spike height", criterion),
    Table("initiation site", "| `gE` | 200 Hz", initiation),
    Table("somatic spike", "| Somatic spike amplitude", somatic_spike),
    Table("resonance", "| | R_in (steady)", resonance, skip=1),
    Table(
        "Na availability, 45-compartment",
        "| 45-compartment: rest",
        na_availability("45-compartment"),
    ),
    Table(
        "Na availability, 2-compartment",
        "| 2-compartment: rest",
        na_availability("2-compartment"),
    ),
    Table("fibre drive", "| model | fibres/side", fibres, slice(2, None)),
    Table("pre-pulse", "| model | pre-pulse", prepulse, slice(2, None)),
    Table("EPSC trains", "| model | rate", trains, slice(2, None)),
    Table("ITD sweep", "| model | peak", itd),
    Table("inhibition window", "| dt_inh", inhibition),
    Table("Jing et al.", "| Cell | gKHT2", jing, slice(2, 4)),
    Table("dendrites", "| | Lumped | Dendrites", dendrites, slice(1, 4)),
    Table("dendrites, 200 ohm cm", "| | Totals conserved, 100", resistivity),
    *(
        Table(f"axon geometry, {name}", header, rows, nth=nth)
        for nth, (name, section) in enumerate(
            {"Lehnert": "lehnert", "L/d": "ld"}.items()
        )
        for name, header, rows in (
            (name, "| Geometry | AIS threshold", geometry(section)),
            (
                f"{name}, sites",
                "| Geometry | `lead`",
                sites(section, "sites"),
            ),
            (
                f"{name}, sites by the peak",
                "| Geometry | Node to node",
                sites(section, "peak_sites"),
            ),
        )
    ),
    Table("axon diameter", "| Diameter", diameters),
    Table("detector margin", "| Geometry | margin", margins),
    Table("voltage threshold", "| AIS length", voltage, slice(3, None)),
    Table("voltage threshold, slopes", "| Hillock KLT", slopes, slice(2, None)),
    Table("myelin", "| Myelin", myelin, slice(2, None)),
    Table("myelin, failure edge", "| Pair, ", failure_edge),
]


# --- comparing -------------------------------------------------------------

NUMBER = re.compile(r"(?<![\w.])[-+\N{MINUS SIGN}]?\d+(?:\.\d+)?")


class Printed(NamedTuple):
    """A number as PYTHON.md prints it."""

    value: float
    digits: int  # after the decimal point


def printed(cell: str) -> list[Printed | None]:
    """The numbers in a cell; [None] if it says that there is none."""
    if cell.startswith(("none", "no spikes")):
        return [None]
    found = [
        m.group().replace("\N{MINUS SIGN}", "-") for m in NUMBER.finditer(cell)
    ]
    return [Printed(float(x), len(x.partition(".")[2])) for x in found]


def table_rows(
    page: str, header: str, nth: int | None = None
) -> list[list[str]]:
    """The cells of each body row of the table whose header starts so.

    Raises:
        ValueError: If there is not one such table, or two with nth given.
    """
    lines = [line.strip() for line in page.splitlines()]
    at = [i for i, line in enumerate(lines) if line.startswith(header)]
    if len(at) != (1 if nth is None else 2):
        raise ValueError(f"{len(at)} tables in PYTHON.md start {header!r}")
    rows = []
    for line in lines[at[nth or 0] + 2 :]:
        if not line.startswith("|"):
            break
        cells = re.split(r"(?<!\\)\|", line)[1:-1]
        rows.append([c.strip() for c in cells])
    return rows


def allowed(kind: str, value: float) -> float:
    """The approved difference from value for a quantity of this kind."""
    if kind.startswith("±"):  # a percentage: what its terms' tolerances allow
        return float(kind[1:])
    relative, absolute = TOLERANCES[kind]
    return max(relative * abs(value), absolute)


class Finding(NamedTuple):
    """A printed number that the crate no longer prints."""

    where: tuple[str, int, int]  # table, row and number, from 1
    text: str
    outside: bool  # beyond the tolerance


def compare(
    table: Table, page: str, results: Results
) -> tuple[int, list[Finding]]:
    """Compares one table; returns how many numbers it has, and the findings.

    Raises:
        ValueError: If the table and the results do not have the same shape.
    """
    body = table_rows(page, table.header, table.nth)[table.skip :]
    computed = list(table.rows(results))
    if len(body) != len(computed):
        raise ValueError(
            f"{table.name}: {len(body)} rows printed, {len(computed)} computed"
        )
    count, findings = 0, []
    for i, (cells, row) in enumerate(zip(body, computed, strict=True), 1):
        shown = [x for c in cells[table.columns] for x in printed(c)]
        if len(shown) != len(row):
            raise ValueError(
                f"{table.name}, row {i}: {len(shown)} numbers printed, "
                f"{len(row)} computed"
            )
        for j, (old, (new, kind)) in enumerate(zip(shown, row, strict=True), 1):
            count += 1
            where = (table.name, i, j)
            if old is None or new is None or math.isnan(new):
                if not (old is None and new is None):
                    text = f"{old and old.value} printed, {new} computed"
                    findings.append(Finding(where, text, True))
                continue
            now = f"{new:.{old.digits}f}"
            if float(now) == old.value:
                continue
            limit = allowed(kind, old.value)
            # the last term: the rounding of the sum itself
            margin = limit + 0.5 * 10**-old.digits + 1e-9 * abs(new)
            text = (
                f"{old.value:.{old.digits}f} printed, {now} now ({new:.6g}; "
                f"{kind}, tolerance {limit:.3g})"
            )
            findings.append(Finding(where, text, abs(new - old.value) > margin))
    return count, findings


def flipped(results: Results) -> int:
    """The decisions that benchmark_search.py --check found changed."""
    return int(results["benchmark_search"]["total"]["mismatches"])


def main(argv: list[str] | None = None) -> None:
    """Parses the command line, runs the scripts and compares the tables.

    Raises:
        SystemExit: 2 if native mode cannot run here; 1 if a script fails, a
            number is outside its tolerance or a decision changes.
    """
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--out-dir", default="figures/check_published")
    ap.add_argument(
        "--reuse", action="store_true", help="compare what --out-dir holds"
    )
    a = ap.parse_args(argv)
    if _fast.effective("native") != "native":
        print("native mode cannot run here: uv sync --extra fast")
        sys.exit(2)
    os.environ["MSOAXON_MODE"] = "native"  # for the table computed here
    out = pathlib.Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.reuse and (failed := run_scripts(out, list(SCRIPTS))):
        sys.exit(f"failed: {', '.join(failed)}; see the logs in {out}")
    results = load(out)
    page = (REPO / "PYTHON.md").read_text(encoding="utf-8")
    total, bad = 0, 0
    for table in TABLES:
        n, findings = compare(table, page, results)
        total += n
        outside = [f for f in findings if f.outside and f.where not in KNOWN]
        bad += len(outside)
        print(f"{table.name}: {n} numbers, {len(outside)} outside")
        for f in findings:
            label = "within tolerance"
            if f.outside:
                label = KNOWN.get(f.where, "OUTSIDE")
            _, i, j = f.where
            print(f"  row {i}, number {j}: {f.text}: {label}")
    flips = flipped(results)
    print(f"{total} numbers, {bad} outside; {flips} decisions changed")
    if bad or flips:
        sys.exit(1)


if __name__ == "__main__":
    main()
