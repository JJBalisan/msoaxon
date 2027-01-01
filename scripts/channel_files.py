"""Makes today's channels as channel files (#613): msoaxon/data/channels.

    uv run scripts/channel_files.py            says which files differ
    uv run scripts/channel_files.py --write    writes them

A number is msoaxon.constants' own where it has a name there. The others
stand inside its rate functions, which the comments name. The file format is
msoaxon/_channel_file.py's. tests/test_channel_files_today.py holds every
curve of a file to its function, and the files to this script.

The exit status is 1 if a file differs and --write was not given.
"""

import argparse
import json
import pathlib

from msoaxon import _channel_file, constants

FOLDER = pathlib.Path(__file__).parents[1] / "msoaxon" / "data" / "channels"
# of every file: the files are msoaxon's own writing of a paper's equations
LICENCE = (
    "GPL-3.0-only, as msoaxon: this file is msoaxon's. The equations and "
    "numbers are the paper's."
)
ONE = {"base": 0.0, "scale": 1.0}  # a steady state from 0 to 1
KHURANA = constants.IH_TWO_GATE_KHURANA_2011


def q10(measured_c: float) -> dict:
    """A Q10 of 3 from there to 35 C: constants' _P_TEMP and _A_TEMP."""
    return {
        "kind": "q10",
        "q10": 3.0,
        "measured_c": measured_c,
        "target_c": 35.0,
    }


def sigmoid(mid: float, slope: float, base: float, scale: float) -> dict:
    """Returns base + scale / (1 + exp((V - mid) / slope)), as a file has it."""
    return {
        "function": "sigmoid",
        "base": base,
        "scale": scale,
        "mid_mv": mid,
        "slope_mv": slope,
    }


def exponential(scale: float, mid: float, slope: float) -> dict:
    """Returns scale * exp((V - mid) / slope), as a file has it."""
    return {
        "function": "exponential",
        "scale": scale,
        "mid_mv": mid,
        "slope_mv": slope,
    }


def linoid(scale: float, mid: float, slope: float) -> dict:
    """Returns scale * (V - mid) / (1 - exp(-(V - mid) / slope))."""
    return {
        "function": "linoid",
        "scale_per_mv": scale,
        "mid_mv": mid,
        "slope_mv": slope,
    }


def rates(inf: dict, numerator: float, base: float, *terms: dict) -> dict:
    """A gate whose time constant is numerator / (sum of terms) + base."""
    return {
        "mode": "inf_rates",
        "inf": inf,
        "numerator_ms": numerator,
        "base_ms": base,
        "terms": list(terms),
    }


def inf_tau(inf: dict, tau: dict, scale: dict) -> dict:
    """A gate with a function for its time constant, and a factor on it."""
    return {"mode": "inf_tau", "inf": inf, "tau_ms": tau, "tau_scale": scale}


def sodium(h_mid: float) -> dict:
    """The gates of minf and taum, hinf and tauh, and na_open."""
    third = {"kind": "over", "value": 3.0}
    m = sigmoid(-46.0, -11.0, **ONE)
    h = sigmoid(h_mid, constants.NA_H_SLOPE, **ONE)
    return {
        "gates": {
            "m": inf_tau(m, sigmoid(-20.5, -10.8, 0.141, -0.0826), third),
            "h": inf_tau(h, sigmoid(-40.6, -5.05, 4.0, -3.74), third),
        },
        "open": [
            {"weight": 0.993, "powers": {"m": 4, "h": 1}},
            {"weight": 0.007, "powers": {"m": 4}},
        ],
    }


def khurana(tau: constants.HTau) -> dict:
    """A gate of the two-gate h current: constants.tau_ih."""
    mid, slope = constants.IH_KHURANA_2011
    return rates(
        sigmoid(mid, slope, **ONE),
        tau.num,
        0.0,
        linoid(tau.a, tau.v_a, tau.k_a),
        exponential(tau.b, tau.v_b, -tau.k_b),
    )


def one(version: str, gates: dict, **powers: int) -> dict:
    """The only version of a channel, with one term in its open fraction."""
    return {
        "default": version,
        "versions": {
            version: {
                "gates": gates,
                "open": [{"weight": 1.0, "powers": powers}],
            }
        },
    }


_NABEL_MID, _NABEL_SLOPE, _NABEL_POWER = constants.KHT_NABEL_2019
_IH_BASE, _IH_SCALE, _IH_MID, _IH_WIDTH = constants.IH_TAU_DORSAL_BAUMANN_2013

# name: the file's content after format, version and name, in its order
CHANNELS = {
    "ih": {
        "ion": "nonspecific",
        "reversal_mv": constants.E_H,
        "source": (
            "Baumann et al. 2013, their dorsal fit (constants.ainf and taua)."
        ),
        "notes": "Measured at 32 C. The reversal potential is msoAxon.m's.",
        **one(
            "paper",
            {
                "a": inf_tau(  # ainf's own midpoint; taua
                    sigmoid(-80.4, 1 / constants.GATE_FITS.ih_k, **ONE),
                    {
                        "function": "gaussian",
                        "base": _IH_BASE,
                        "scale": _IH_SCALE,
                        "mid_mv": _IH_MID,
                        "width_mv2": _IH_WIDTH,
                    },
                    q10(32.0),
                )
            },
            a=1,
        ),
    },
    "ih_khurana_2011": {
        "ion": "nonspecific",
        "reversal_mv": constants.E_H_KHURANA_2011,
        "source": (
            "Khurana et al. 2011 (J Neurosci 31:8936), Methods, Computational "
            "modeling: constants.IH_TWO_GATE_KHURANA_2011."
        ),
        "notes": (
            "A fast and a slow gate with one steady state, at 35 C. They "
            "print neither the fitted data nor a Q10."
        ),
        "default": "paper",
        "versions": {
            "paper": {
                "gates": {
                    "a": khurana(KHURANA.fast),
                    "b": khurana(KHURANA.slow),
                },
                "open": [
                    {"weight": KHURANA.fast_share, "powers": {"a": 1}},
                    {"weight": 1 - KHURANA.fast_share, "powers": {"b": 1}},
                ],
            }
        },
    },
    "kht": {
        "ion": "k",
        "source": (
            "Rothman & Manis 2003: their slow variable p, alone, as msoAxon.m "
            "has it."
        ),
        "notes": (
            "Rothman & Manis have 0.85 n^2 + 0.15 p; Lehnert et al. 2014 "
            "describe theirs as without a slow variable, and msoAxon.m keeps "
            "p alone with weight 1. Measured at 22 C."
        ),
        **one(
            "code",
            {
                "p": {  # pinf with GateFits' defaults; taup
                    **rates(
                        sigmoid(
                            -constants.GATE_FITS.kht_vhalf,
                            -constants.GATE_FITS.kht_k,
                            **ONE,
                        ),
                        100.0,
                        5.0,
                        exponential(4.0, -60.0, 32.0),
                        exponential(5.0, -60.0, -22.0),
                    ),
                    "tau_scale": q10(22.0),
                }
            },
            p=1,
        ),
    },
    "kht_nabel_2019": {
        "ion": "k",
        "source": (
            "Nabel et al. 2019, Methods, Compartmental Modeling: "
            "constants.KHT_NABEL_2019 and KHT_TAU_NABEL_2019."
        ),
        "notes": (
            "The time constant is one they assumed (they ran 0.8 and 1.5 ms "
            "and report 0.8's results)."
        ),
        **one(
            "paper",
            {
                "p": {
                    "mode": "inf_tau",
                    "inf": sigmoid(_NABEL_MID, -_NABEL_SLOPE, **ONE),
                    "tau_ms": {
                        "function": "constant",
                        "value": constants.KHT_TAU_NABEL_2019,
                    },
                }
            },
            p=_NABEL_POWER,
        ),
    },
    "klt": {
        "ion": "k",
        "source": (
            "Mathews et al. 2010, as msoAxon.m has it (constants.winf, tauw, "
            "zinf, tauz)."
        ),
        "notes": (
            "27% of the channels do not inactivate: z never falls below 0.27. "
            "The two-compartment model holds z at rest."
        ),
        **one(
            "code",
            {
                "w": rates(
                    sigmoid(-57.34, -11.7, **ONE),
                    21.5,
                    0.35,
                    exponential(6.0, -60.0, 7.0),
                    exponential(24.0, -60.0, -50.6),
                ),
                "z": rates(
                    sigmoid(-67.0, 6.16, 0.27, 1 - 0.27),
                    170.0,
                    10.7,
                    exponential(5.0, -60.0, 10.0),
                    exponential(1.0, -70.0, -8.0),
                ),
            },
            w=4,
            z=1,
        ),
    },
    "kv7": {
        "ion": "k",
        "source": (
            "Jing et al. 2025 (J Comput Neurosci, "
            "doi:10.1007/s10827-025-00902-9), Appendix, after Kuba et al. "
            "2015 (Nat Commun 6:8815)."
        ),
        "notes": (
            "tau = 0.36 / (alpha + beta): Jing's factor, not 2.3^-1.2 of the "
            "rates' Q10 (decided 6 Dec 2026, #85). No temperature factor on "
            "the conductance."
        ),
        **one(
            "paper",
            {
                "u": {  # the two rates beside constants.uinf, and _U_TEMP
                    "mode": "alpha_beta",
                    "alpha_per_ms": linoid(0.001, -30.0, 9.0),
                    "beta_per_ms": linoid(-0.001, -30.0, -9.0),
                    "tau_scale": {"kind": "times", "value": 0.36},
                }
            },
            u=1,
        ),
    },
    "na": {
        "ion": "na",
        "source": (
            "Scott, Mathews & Golding 2010 (J Neurosci 30:2039), as msoAxon.m "
            "and TwoCpt.m of msoaxon 1.x have it (Lehnert et al. 2014, J "
            "Neurosci 34:5370)."
        ),
        "notes": (
            "0.7% of the channels do not inactivate: the open fraction is m^4 "
            "(0.993 h + 0.007). Both time constants are divided by 3, as "
            "constants.taum and tauh divide them."
        ),
        "default": "code",
        "why": (
            "constants.py records -62.5 mV as the inactivation midpoint of "
            "msoAxon.m and TwoCpt.m, and every default of msoaxon uses it."
        ),
        "versions": {
            "code": sodium(constants.NA_VHALF_DEFAULT),
            "scott_2010": {
                **sodium(constants.NA_VHALF_SCOTT_2010),
                "note": (
                    "The inactivation midpoint that Scott et al. 2010 "
                    "measured at the soma, -77 mV."
                ),
            },
        },
    },
}


def files() -> dict[str, str]:
    """Returns the text of each file, by its name; each one is checked."""
    out = {}
    for name, content in CHANNELS.items():
        data = {
            "format": _channel_file.FORMAT,
            "version": _channel_file.VERSION,
            "name": name,
        }
        for key, value in content.items():
            data[key] = value
            if key == "source":  # the licence stands after it
                data["licence"] = LICENCE
        _channel_file.parse(data, f"{name}.json")
        out[f"{name}.json"] = json.dumps(data, indent=2) + "\n"
    return out


def main(argv: list[str] | None = None) -> int:
    """Compares the files with the folder's, or writes them.

    Args:
        argv: The command line, without the program's name.

    Returns:
        1 if a file differs and was not written, else 0.
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folder", type=pathlib.Path, default=FOLDER)
    ap.add_argument("--write", action="store_true", help="write the files")
    args = ap.parse_args(argv)
    differ = 0
    for name, text in files().items():
        path = args.folder / name
        if path.exists() and path.read_text(encoding="utf-8") == text:
            continue
        if args.write:
            path.write_text(text, encoding="utf-8", newline="\n")
        else:
            differ = 1
        print(f"{'wrote' if args.write else 'would write'} {name}")
    return differ


if __name__ == "__main__":
    raise SystemExit(main())
