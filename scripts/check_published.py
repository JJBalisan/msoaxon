"""Checks PYTHON.md's tables against a fresh run of the crate.

    uv run scripts/check_published.py                       # run, then compare
    uv run scripts/check_published.py --reuse --out-dir DIR  # compare only
    uv run scripts/check_published.py --record-counts        # once; see below

Part of #28, exit conditions 2 and 3: checks P3g and P9 of
docs/design/rust-port.md, and P2's "no flipped decision". It runs the scripts
behind the tables in native mode and reads the numbers PYTHON.md prints. It
fails if
- a number differs from the value just computed by more than the tolerance
  approved for that quantity (TOLERANCES) plus half a unit of the last digit
  printed, where a quantity without a tolerance has none but that half;
- a value is not finite, or a "none" or a note beside it no longer holds;
- a spike count at a fixed seed is not the one exact mode gave (COUNTS);
- benchmark_search.py --check finds a decision that the settled stop changes.
nightly.yml runs it.

It lists as well every number within tolerance that would print differently
now. KNOWN holds the numbers outside their tolerance that are understood, each
for one printed value and a narrow band of computed ones.

tests/published_counts.json, the counts, comes from exact mode alone
(--record-counts, hours). Never record it from native mode: a count that
differs is for JJ to decide (rust-port-decisions.md, N3a).

Not checked: the numbers in running text, the row and column labels, other
people's numbers, and the tables that only sort other tables' rows or hold
timings.
"""

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import pathlib
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Iterator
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
    "mV": (0.0, 0.06),
    "rin": (1e-3, 0.0),
    "resonance": (5e-3, 0.0),  # the input resistance and Q of resonance.py
    "Hz": (0.0, 2.0),
    "train Hz": (0.0, 6.0),  # the flat minimum of the EPSG-train threshold
    "none": (0.0, 0.0),  # no tolerance was approved: must print the same
}


class Known(NamedTuple):
    """A number outside its tolerance that is understood."""

    printed: float  # what PYTHON.md prints, exactly
    low: float  # what the crate may give: a narrow band around its value
    high: float
    why: str


# (table, row, number), counted from 1; none now
KNOWN: dict[tuple[str, int, int], Known] = {}

# The spike counts at fixed seeds that exact mode gave (--record-counts).
# They must be equal: "the rule is not loosened" (N3a, JJ's first ruling).
COUNTS = REPO / "tests" / "published_counts.json"
COUNTED = (
    "jing_deprivation",
    "initiation_site",
    "event_protocols",
    "coincidence_window",
    "inhibition_window",
    "axon_geometry",
    "axon_geometry_0.5",
    "axon_geometry_0.7",
)
TRIALS = (
    30  # per delay and ITD: event_protocols.py's and inhibition_window.py's
)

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

# Beside TOLERANCES, a kind can be "±x", x being the percentage points that the
# tolerances of its terms allow, or "change": the change in % between the two
# numbers printed before it, which must follow from them.
Value = tuple[float | None, str]  # the number, or None for "none"; its kind
Row = list[Value]
Results = dict[str, Any]  # a run's name -> its JSON


PROVENANCE = "provenance.json"  # beside each run's results


def git(*args: str) -> str | None:
    """What a git command in the repository prints, or None if it fails."""
    try:
        return subprocess.run(  # noqa: S603
            ["git", *args],  # noqa: S607
            cwd=REPO,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_provenance(mode: str) -> dict[str, Any]:
    """Where a run is from; written beside the results of each run.

    That is the mode asked for and the one it got, the commit (and the commit
    of main that it contains), a dirty tree, the platform and the versions.
    """
    status = git("status", "--porcelain")
    return {
        "mode": mode,
        "effective": _fast.effective(mode),
        # "unknown" where git fails; recording takes nothing of the kind
        "commit": git("rev-parse", "HEAD") or "unknown",
        "main": git("merge-base", "HEAD", "origin/main") or "unknown",
        "dirty": "unknown" if status is None else bool(status),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            p: importlib.metadata.version(p)
            for p in ("msoaxon", "numpy", "scipy")
        },
    }


def read_provenance(out: pathlib.Path, name: str) -> dict[str, Any] | None:
    """What run_scripts saved beside the results of a run; None if absent."""
    try:
        found = json.loads((out / name / PROVENANCE).read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def result_file(out: pathlib.Path, name: str) -> pathlib.Path:
    """The JSON that load() reads for a run."""
    file = f"{SCRIPTS[name][0][:-3]}.json"
    if name == "benchmark_search":
        file = "settled-stop_tol0.0001.json"
    return out / name / file


def digest(path: pathlib.Path) -> str | None:
    """The SHA-256 of a file, or None if it cannot be read."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def wrong_modes(
    out: pathlib.Path, names: Iterable[str], mode: str
) -> list[str]:
    """The runs whose own provenance does not vouch for their results.

    It must say that the run got this mode, and the digest in it must be that
    of the result as it is now: a result that was written again since (by
    another mode, over the same path) is not the run that it describes. No
    provenance, or none of the digest, is wrong too: nothing is assumed.
    """
    bad = []
    for name in names:
        saved = read_provenance(out, name)
        if saved is None:
            bad.append(f"{name} (no {PROVENANCE})")
        elif (saved.get("mode"), saved.get("effective")) != (mode, mode):
            bad.append(f"{name} ({saved.get('effective')})")
        elif saved.get("result_sha256") != digest(result_file(out, name)):
            bad.append(f"{name} (result changed since its provenance)")
    return bad


def run_scripts(
    out: pathlib.Path, names: Iterable[str], mode: str = "native"
) -> list[str]:
    """Runs the scripts in one mode; returns the names of those that fail.

    A fall-back to another mode is an error in the scripts and their workers.
    """
    env = dict(os.environ, MSOAXON_MODE=mode)
    fallback = 'error:mode="native" asked for:UserWarning'
    env["PYTHONWARNINGS"] = ",".join(
        w for w in (env.get("PYTHONWARNINGS"), fallback) if w
    )
    failed = []
    for name in names:
        script, *args = SCRIPTS[name]
        option = {"initiation_site": "--json", "benchmark_search": "--out"}
        target = out / name
        target.mkdir(parents=True, exist_ok=True)
        (target / PROVENANCE).unlink(missing_ok=True)  # none of an older run
        if name == "initiation_site":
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
        else:
            saved = run_provenance(mode) | {
                "result_sha256": digest(result_file(out, name))
            }
            (out / name / PROVENANCE).write_text(
                json.dumps(saved, indent=1), encoding="utf-8"
            )
    return failed


def load(out: pathlib.Path, names: Iterable[str] = SCRIPTS) -> Results:
    """Reads the JSON each script saved."""
    files = {name: f"{SCRIPTS[name][0][:-3]}.json" for name in names}
    if "benchmark_search" in files:
        files["benchmark_search"] = "settled-stop_tol0.0001.json"
    return {
        name: json.loads((out / name / file).read_text(encoding="utf-8"))
        for name, file in files.items()
    }


# --- spike counts ----------------------------------------------------------


def whole(x: float) -> int:
    """A count that went through a share; it must be one.

    Raises:
        ValueError: If x is not a whole number (or not finite).
    """
    if not (math.isfinite(x) and abs(x - round(x)) < 1e-6):
        raise ValueError(f"{x} is not a count")
    return round(x)


def inhibition_counts(x: dict[str, Any]) -> list[Any]:
    """The counts of inhibition_window.py's noisy check and its curve [ms].

    That is the count at every delay, then the width, centre and centroid.
    """
    return [
        [whole(x["n_trials"] * p) for p in x["probability"]],
        *(round(x[k], 9) for k in ("width", "centre", "centroid")),
    ]


def counts(r: Results) -> dict[str, Any]:
    """Every spike count and site at fixed seeds behind the tables."""
    out: dict[str, Any] = {}
    for x in r["jing_deprivation"]["rows"]:
        out[f"jing_deprivation, {x['cell']}"] = [
            *x["counts"],
            *x["counts_above"],
        ]
    sites = r["initiation_site"]
    for x in sites["sustained"]:
        n = x["n_spikes"]
        shares = [x[k] for k in ("ais", "node1", "node2", "other")]
        key = f"initiation_site, {x['gE']:g}, {x['freq']:g} Hz"
        # without a spike the shares are undefined
        out[key] = [n, *(whole(n * s) for s in shares if n)]
    out["initiation_site, pair"] = [x["compartment"] for x in sites["pair"]]
    protocols = r["event_protocols"]
    for key, x in protocols["fibres"].items():
        if key != "delays_ms":
            out[f"event_protocols, {key}"] = [
                [whole(TRIALS * p) for p in repeat]
                for repeat in x["probability"]
            ]
    for model in ("multi", "two"):
        out[f"event_protocols, itd, {model}"] = [
            whole(TRIALS * p) for p in protocols["itd"][model]["probability"]
        ]
    for key in ("noisy_check", "noisy_check_default_noise"):
        x = r["coincidence_window"][key]
        out[f"coincidence_window, {key}"] = [
            whole(x["n_trials"] * p) for p in x["probability"]
        ]
    # the count at every delay, then the three numbers of the curve
    out["inhibition_window, noisy_check"] = inhibition_counts(
        r["inhibition_window"]["noisy_check"]
    )
    for run in ("axon_geometry", "axon_geometry_0.5", "axon_geometry_0.7"):
        for section in ("lehnert", "ld"):
            for x in r[run][section]:
                for detector in ("sites", "peak_sites"):
                    out[f"{run}, {section}, {x['label']}, {detector}"] = [
                        [d["n"], *(whole(d["n"] * d[k]) for k in SHARES)]
                        for d in x[detector]
                    ]
    out["axon_geometry, myelin"] = [
        x["sustained"] for x in r["axon_geometry"]["myelin"]["points"]
    ]
    return out


SHARES = ("distal", "other")


def changed_counts(now: dict[str, Any], exact: dict[str, Any]) -> list[str]:
    """What differs between two counts(), one line each."""
    return [
        f"{k}: {now.get(k)} now, {exact.get(k)} in exact mode"
        for k in sorted({*now, *exact})
        if now.get(k) != exact.get(k)
    ]


def other_mode(results: Results, mode: str) -> list[str]:
    """The runs whose file does not say that they ran in this mode.

    initiation_site.py does not save its mode; wrong_modes() covers every run
    by what run_scripts saved beside it.
    """
    said = {
        name: x.get(
            "mode", x.get("mode_requested", x.get("meta", {}).get("mode"))
        )
        for name, x in results.items()
        if name in COUNTED and name != "initiation_site"
    }
    return [f"{name} ({got})" for name, got in said.items() if got != mode]


def record_counts(out: pathlib.Path, reuse: bool = False) -> None:
    """Writes COUNTS from exact-mode runs of the scripts that count spikes.

    Args:
        out: The folder for the scripts' results.
        reuse: Take the results that out holds instead of running.

    Raises:
        SystemExit: If a script fails, or a result is not exact mode's.
    """
    if not reuse and (failed := run_scripts(out, COUNTED, "exact")):
        sys.exit(f"failed: {', '.join(failed)}; see the logs in {out}")
    results = load(out, COUNTED)
    wrong = [*other_mode(results, "exact"), *wrong_modes(out, COUNTED, "exact")]
    if wrong:
        sys.exit(f"not from exact mode: {', '.join(wrong)}")
    runs = {n: read_provenance(out, n) or {} for n in COUNTED}
    unsure = [
        n
        for n, p in runs.items()
        if p.get("dirty") is not False
        or not re.fullmatch(r"[0-9a-f]{40}", str(p.get("commit")))
    ]
    if unsure:
        sys.exit("not from a known, clean commit: " + ", ".join(unsure))
    reference = {
        "provenance": {
            "mode": "exact",
            # each run's own: commit, the commit of main in it, platform,
            # versions (and, for output adopted by hand, why it is exact)
            "runs": {
                n: {k: v for k, v in p.items() if k not in ("mode", "dirty")}
                for n, p in runs.items()
            },
        },
        "counts": counts(results),
    }
    lines = [
        f" {json.dumps(k)}: {json.dumps(v)}"
        for k, v in reference["counts"].items()
    ]
    text = (
        f'{{\n"provenance": {json.dumps(reference["provenance"], indent=1)},'
        '\n"counts": {\n' + ",\n".join(lines) + "\n}\n}\n"
    )
    COUNTS.write_text(text, encoding="utf-8", newline="\n")
    print(f"saved {COUNTS}")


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
        for kind, measure in (
            (
                "threshold",
                lambda crit, c=cell: coincidence.coincident_threshold(
                    c, 0.0, criterion=crit
                ),
            ),
            (
                "window",
                lambda crit, c=cell: (
                    1e3
                    * coincidence.coincidence_window(
                        c, 0.03, criterion=crit
                    ).width
                ),
            ),
            (
                "threshold",
                lambda crit, c=cell: somatic.rheobase_current(
                    c, criterion=crit
                ),
            ),
        ):
            a, b = (
                measure(x)
                for x in (coincidence.FACTOR, coincidence.Relative(0.5))
            )
            row += [(a, kind), (b, kind), (100 * (b / a - 1), "change")]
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
    """The published five of resonance.py's seven arms, and their notes."""
    for arm in list(r["resonance"]["results"].values())[:5]:
        row: Row = [(arm["rin"]["rin_steady"], "resonance")]
        sub, spike, epsg = (arm[k] for k in ("subthreshold", "spike", "epsg"))
        q = (sub["q"], "resonance")
        if sub["resonant"]:
            row += [(sub["f_res"], "Hz"), q]
        else:
            row += [(None, "Hz"), *([] if sub["q"] == 1.0 else [q])]
        f = (spike["f_best"], "Hz")
        if spike["resonant"]:
            row.append(f)
        else:
            row.append((None, "Hz"))
            if not spike["at_edge"]:
                # the dip's tolerance is 5e-3 of a threshold ratio near 1
                row += [(100 * (spike["dip"] - 1), "±0.5"), f]
        best = (epsg["f_best"], "train Hz")
        if epsg["resonant"]:
            row.append(best)
        else:
            row.append((None, "Hz"))
            if epsg["f_best"] == epsg["freqs"][-1]:
                row.append((epsg["f_best"], "count"))
        yield row


def resonance_words(r: Results) -> Iterator[list[str]]:
    """What resonance()'s cells say around their numbers."""
    for arm in list(r["resonance"]["results"].values())[:5]:
        sub, spike, epsg = (arm[k] for k in ("subthreshold", "spike", "epsg"))
        low_pass = "none (low-pass)" if sub["q"] == 1.0 else "none (Q #)"
        if not spike["at_edge"]:
            rises = "none (#% dip at # Hz)"
        elif spike["f_best"] == spike["freqs"][0]:
            rises = "none (rises with frequency)"
        else:
            rises = "none (falls to # Hz)"
        if epsg["f_best"] == epsg["freqs"][-1]:
            falls = "none (falls to # Hz)"
        elif max(epsg["thresholds"]) <= 1.005 * min(epsg["thresholds"]):
            falls = "none (flat)"
        else:
            falls = "a minimum inside the range"
        yield [
            "# MΩ",
            "# Hz, #" if sub["resonant"] else low_pass,
            "# Hz" if spike["resonant"] else rises,
            "# Hz" if epsg["resonant"] else falls,
        ]


def na_availability(model: str) -> Callable[[Results], Iterator[Row]]:
    """The rows of one model's table."""

    def rows(r: Results) -> Iterator[Row]:
        for c in r["na_availability"][model]:
            spikes = c["spike_amplitude_mV"]
            if None in spikes.values():  # the peaks, where none inflects:
                # na_availability_words() rejects a mixture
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


def na_availability_words(model: str) -> Callable[[Results], Iterator[Any]]:
    """Whether each stimulus's spike has an inflection (P3g)."""

    def words(r: Results) -> Iterator[list[str | None]]:
        for c in r["na_availability"][model]:
            none = [x is None for x in c["spike_amplitude_mV"].values()]
            if all(none):
                text = "no inflection (peak # / # / #)"
            else:
                text = " / ".join("none" if x else "#" for x in none) + " mV"
            yield [None] * 5 + [text]

    return words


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
    """The thresholds, and the spikes at each step."""
    for x in r["jing_deprivation"]["rows"]:
        yield [
            (x["single_pA"], "threshold"),
            (x["repetitive_pA"], "threshold"),
            (max(x["counts"]), "count"),
            *((n, "count") for n in x["counts_above"]),
        ]


def jing_words(r: Results) -> Iterator[list[str]]:
    """What jing()'s cells say around their numbers."""
    for x in r["jing_deprivation"]["rows"]:
        same = len(set(x["counts"])) == 1
        yield [
            "#",
            "none" if x["repetitive_pA"] is None else "#",
            "# at every step" if same else "not the same at every step",
            "# / # / #",
            x["type"],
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
                (x["conduction_ms"], "none"),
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
                row = [(1e3 * x["node_step_ms"], "none")]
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
            (x["conduction_ms"], "none"),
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
    # what each cell in columns says with # for its numbers; None: anything
    words: Callable[[Results], Iterator[list[str | None]]] | None = None


TABLES = [
    Table("coupling plane", "| couple12 \\ couple21", coupling),
    Table("coincidence windows", "| Model | Model EPSG (decay", windows),
    Table("spike criterion", "| Model | Spike height", criterion),
    Table("initiation site", "| `gE` | 200 Hz", initiation),
    Table("somatic spike", "| Somatic spike amplitude", somatic_spike),
    Table(
        *("resonance", "| | R_in (steady)", resonance),
        skip=1,
        words=resonance_words,
    ),
    Table(
        "Na availability, 45-compartment",
        "| 45-compartment: rest",
        na_availability("45-compartment"),
        words=na_availability_words("45-compartment"),
    ),
    Table(
        "Na availability, 2-compartment",
        "| 2-compartment: rest",
        na_availability("2-compartment"),
        words=na_availability_words("2-compartment"),
    ),
    Table("fibre drive", "| model | fibres/side", fibres, slice(2, None)),
    Table("pre-pulse", "| model | pre-pulse", prepulse, slice(2, None)),
    Table("EPSC trains", "| model | rate", trains, slice(2, None)),
    Table("ITD sweep", "| model | peak", itd),
    Table("inhibition window", "| dt_inh", inhibition),
    Table("Jing et al.", "| Cell | gKHT2", jing, slice(2, 7), words=jing_words),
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
    """The numbers in a cell; first None if it says that there is none."""
    found = [
        m.group().replace("\N{MINUS SIGN}", "-") for m in NUMBER.finditer(cell)
    ]
    none: list[Printed | None] = (
        [None] if cell.startswith(("none", "no spikes")) else []
    )
    return none + [Printed(float(x), len(x.partition(".")[2])) for x in found]


def skeleton(cell: str) -> str:
    """The cell with # for each number."""
    return NUMBER.sub("#", cell.replace("**", "").replace("`", ""))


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

    # table, row and number, from 1; number 0 is the words of a cell
    where: tuple[str, int, int]
    text: str
    outside: bool  # beyond the tolerance, and not KNOWN


Term = tuple[Printed | None, Value]  # what is printed, and what is computed


def judge(
    term: Term, before: list[Term], known: Known | None
) -> tuple[str, bool] | None:
    """Holds one printed number to the computed one.

    Args:
        term: The number.
        before: Those before it in its row, which a "change" is taken from.
        known: Its entry in KNOWN.

    Returns:
        None if it would print the same, else (what differs, whether it is
        outside the tolerance).

    Raises:
        ValueError: If a "change" has no two numbers before it.
    """
    old, (new, kind) = term
    if old is None or new is None or not math.isfinite(new):
        # an infinity or a NaN is never right, also where none is printed
        if old is None and new is None:
            return None
        return f"{old and old.value} printed, {new} computed", True
    half = 0.5 * 10**-old.digits
    if kind == "change":
        terms = [(x, k) for x, (_, k) in before[-2:] if x is not None]
        if len(terms) != 2:
            raise ValueError(f"nothing to take the change {old.value}% from")
        (a, _), (b, _) = terms
        implied = 100 * (b.value / a.value - 1)
        rounding = sum(50 * 10**-x.digits / x.value for x in (a, b))
        if abs(implied - old.value) > rounding + half:
            text = f"{old.value}% printed, but {implied:.3g}% by its terms"
            return text, True
        limit = sum(100 * allowed(k, x.value) / x.value for x, k in terms)
    else:
        limit = allowed(kind, old.value)
    now = f"{new:.{old.digits}f}"
    if float(now) == old.value:
        return None
    text = (
        f"{old.value:.{old.digits}f} printed, {now} now ({new:.6g}; "
        f"{kind}, tolerance {limit:.3g})"
    )
    # the last term: the rounding of the sum itself
    outside = abs(new - old.value) > limit + half + 1e-9 * abs(new)
    if known and outside and old.value == known.printed:
        outside = not known.low <= new <= known.high
        text += f": known, {known.why}"
    return text, outside


def compare(
    table: Table, page: str, results: Results
) -> tuple[int, list[Finding]]:
    """Compares one table; returns how many numbers it has, and the findings.

    Raises:
        ValueError: If the table and the results differ in rows.
    """
    body = table_rows(page, table.header, table.nth)[table.skip :]
    computed = list(table.rows(results))
    if len(body) != len(computed):
        raise ValueError(
            f"{table.name}: {len(body)} rows printed, {len(computed)} computed"
        )
    count, findings = 0, list[Finding]()
    if table.words is not None:
        for i, (cells, row) in enumerate(
            zip(body, table.words(results), strict=True), 1
        ):
            for cell, want in zip(cells[table.columns], row, strict=True):
                if want is not None and skeleton(cell) != want:
                    text = f"{cell!r} printed, but {want!r} now"
                    findings.append(Finding((table.name, i, 0), text, True))
    for i, (cells, row) in enumerate(zip(body, computed, strict=True), 1):
        shown = [x for c in cells[table.columns] for x in printed(c)]
        count += len(shown)
        if len(shown) != len(row):
            text = f"{len(shown)} numbers printed, {len(row)} computed"
            findings.append(Finding((table.name, i, 0), text, True))
            continue
        terms = list(zip(shown, row, strict=True))
        for j, term in enumerate(terms, 1):
            where = (table.name, i, j)
            if found := judge(term, terms[: j - 1], KNOWN.get(where)):
                findings.append(Finding(where, *found))
    return count, findings


def flipped(results: Results) -> int:
    """The decisions that benchmark_search.py --check found changed.

    Raises:
        SystemExit: If it compared none, which proves nothing.
    """
    total = results["benchmark_search"]["total"]
    if int(total.get("decisions", 0)) <= 0:
        sys.exit("benchmark_search.py --check compared no decisions")
    return int(total["mismatches"])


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
    ap.add_argument(
        "--record-counts",
        action="store_true",
        help=f"write {COUNTS.name} from exact-mode runs (hours), and stop",
    )
    a = ap.parse_args(argv)
    if a.record_counts:
        out = pathlib.Path(a.out_dir).resolve()
        out.mkdir(parents=True, exist_ok=True)
        record_counts(out, a.reuse)
        return
    if _fast.effective("native") != "native":
        print("native mode cannot run here: uv sync --extra fast")
        sys.exit(2)
    os.environ["MSOAXON_MODE"] = "native"  # for the table computed here
    out = pathlib.Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if not a.reuse and (failed := run_scripts(out, list(SCRIPTS))):
        sys.exit(f"failed: {', '.join(failed)}; see the logs in {out}")
    results = load(out)
    wrong = [
        *other_mode(results, "native"),
        *wrong_modes(out, SCRIPTS, "native"),
    ]
    if wrong:
        sys.exit(f"not from native mode: {', '.join(wrong)}")
    page = (REPO / "PYTHON.md").read_text(encoding="utf-8")
    total = 0
    exact = json.loads(COUNTS.read_text(encoding="utf-8"))["counts"]
    changed = changed_counts(counts(results), exact)
    for line in changed:
        print(f"a spike count changed: {line}")
    bad = len(changed)
    for table in TABLES:
        n, findings = compare(table, page, results)
        total += n
        outside = [f for f in findings if f.outside]
        bad += len(outside)
        print(f"{table.name}: {n} numbers, {len(outside)} outside")
        for f in findings:
            _, i, j = f.where
            print(f"  row {i}, number {j}: {f.text}{': OUTSIDE' * f.outside}")
    flips = flipped(results)
    print(f"{total} numbers, {bad} outside; {flips} decisions changed")
    if bad or flips:
        sys.exit(1)


if __name__ == "__main__":
    main()
