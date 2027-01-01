"""A tree from lengths and diameters: multi.cylinders() (#609).

multi.tree() takes the values of a Morphology. multi.cylinders() makes
them from a geometry in NEURON's names and units: L and diam in um, Ra in
Ohm cm, cm in uF/cm^2, gbar in S/cm^2. The numbers here are worked out by
hand, or come from cable theory. NEURON itself was not run.
"""

import warnings

import numpy as np
import pytest

import msoaxon
from msoaxon import Multi, constants as C, multi

PI = 3.141592653589793


def built(**changes):
    """A soma, an axon of one part and a dendrite on the soma."""
    values = {
        "parents": [1, 1],
        "L": [20.0, 100.0, 50.0],
        "diam": [20.0, 2.0, 4.0],
        "Ra": 100.0,
        "cm": 1.0,
        "gbar_lk": 0.0002,
    }
    return multi.cylinders(**{**values, **changes})


def refusal(call):
    with pytest.raises(ValueError) as caught:
        call()
    return str(caught.value)


# --- areas and axial conductances, by hand -----------------------------------


def test_the_area_of_a_part_is_the_side_of_its_cylinder():
    # pi * diam * L: 400 pi, 200 pi and 200 pi um^2
    assert built()["sa"] == pytest.approx(
        [1256.6370614359173, 628.3185307179587, 628.3185307179587], rel=1e-14
    )


def test_a_sphere_has_the_area_of_a_cylinder_as_long_as_it_is_wide():
    # a sphere of 20 um: pi * 20^2 um^2
    assert built()["sa"][0] == pytest.approx(PI * 20.0**2, rel=1e-14)


def test_the_axial_conductance_is_half_of_each_part_in_series():
    # Half of a part has Ra * (L / 2) / (pi diam^2 / 4) Ohm, lengths in cm:
    # soma: 100 * 10e-4 / (pi * 100e-8)  = 1e5 / pi       = 31830.99 Ohm
    # axon: 100 * 50e-4 / (pi * 1e-8)    = 5e7 / pi       = 15915494.31 Ohm
    # dendrite: 100 * 25e-4 / (pi * 4e-8) = 6.25e6 / pi   = 1989436.79 Ohm
    soma, axon, dendrite = 1e5 / PI, 5e7 / PI, 6.25e6 / PI
    assert built()["g_ax"] == pytest.approx(
        [1 / (soma + axon), 1 / (soma + dendrite)], rel=1e-14
    )
    # and as plain numbers [S]
    assert built()["g_ax"] == pytest.approx([6.2706e-08, 4.94739e-07], rel=1e-5)


def test_each_half_has_the_resistivity_of_its_own_part():
    g = built(Ra=[100.0, 200.0, 50.0])["g_ax"]
    soma, axon, dendrite = 1e5 / PI, 2 * 5e7 / PI, 0.5 * 6.25e6 / PI
    assert g == pytest.approx(
        [1 / (soma + axon), 1 / (soma + dendrite)], rel=1e-14
    )


def test_a_part_hangs_on_the_part_that_its_parent_names():
    # part 3 on part 2, not on the soma
    g = built(parents=[1, 2])["g_ax"]
    assert g[1] == pytest.approx(1 / (5e7 / PI + 6.25e6 / PI), rel=1e-14)


def test_the_units_are_turned_into_those_of_a_morphology():
    got = built(
        cm=[1.0, 0.01, 0.8],
        gbar_na=[0.02, 0.4, 0.0],
        gbar_kht=0.01,
        gbar_klt=0.155,
        gbar_h=0.002,
    )
    # 1 uF/cm^2 = 0.01 ms nS/um^2, 1 S/cm^2 = 10 nS/um^2
    assert got["cap"] == pytest.approx([0.01, 0.0001, 0.008], rel=1e-14)
    assert got["g_na"] == pytest.approx([0.2, 4.0, 0.0], rel=1e-14)
    assert got["g_kht"] == pytest.approx([0.1] * 3, rel=1e-14)
    assert got["g_klt"] == pytest.approx([1.55] * 3, rel=1e-14)
    assert got["g_h"] == pytest.approx([0.02] * 3, rel=1e-14)
    assert got["g_lk"] == pytest.approx([0.002] * 3, rel=1e-14)


def test_a_density_that_is_left_out_is_none():
    got = built()
    for name in ("g_na", "g_kht", "g_klt", "g_h"):
        assert np.array_equal(got[name], np.zeros(3)), name


def test_the_result_is_what_tree_takes():
    got = built()
    assert sorted(got) == sorted(
        ["parents", "g_ax", "sa", "cap", "g_na", "g_kht", "g_klt"]
        + ["g_h", "g_lk"]
    )
    cell = multi.tree(roles=["soma", "axon", "dendrite"], **got)
    assert cell.n == 3 and not cell.chain
    assert np.array_equal(cell.parent, [0, 0])
    assert np.array_equal(cell.sa, got["sa"])
    assert np.array_equal(cell.g_ax, got["g_ax"])
    assert np.array_equal(multi.compartments(cell, "dendrite"), [3])


def test_the_default_chain_comes_back_from_its_geometry():
    # the 45 compartments of the default cell, as cylinders: the soma's
    # diameter is its length (Constants.m)
    diam = C.SA / (PI * C.L)
    assert diam[0] == pytest.approx(C.L[0], rel=1e-14)
    got = multi.cylinders(
        parents=np.arange(1, 45),
        L=C.L,
        diam=diam,
        Ra=multi.R_AXIAL,
        cm=multi.CAP / 0.01,
        gbar_na=C.G_NA / 10,
        gbar_kht=C.G_KHT / 10,
        gbar_klt=C.G_KLT / 10,
        gbar_h=C.G_H / 10,
        gbar_lk=C.G_LK / 10,
    )
    for name in ("g_ax", "sa", "cap", "g_na", "g_kht", "g_klt", "g_h", "g_lk"):
        # measured: at most 5e-16 from the default cell's own values
        assert got[name] == pytest.approx(
            getattr(multi.LUMPED, name), rel=1e-13
        ), name


# --- a passive cable against cable theory ------------------------------------

# a cylinder of 1000 um with sealed ends, 2.45 length constants long
LENGTH, DIAM, RA, G_LEAK = 1000.0, 2.0, 150.0, 2e-4


def cable(n):
    """The cable in n parts of equal length; part 1 is at one end."""
    return multi.tree(
        roles=["soma"] + ["dendrite"] * (n - 1),
        **multi.cylinders(
            parents=np.arange(1, n),
            L=np.full(n, LENGTH / n),
            diam=np.full(n, DIAM),
            Ra=RA,
            cm=1.0,
            gbar_lk=G_LEAK,
        ),
    )


def input_resistance(morph):
    """Steady input resistance at part 1 [MOhm], from the cell's values."""
    g = np.diag(morph.g_lk * morph.sa)  # [nS]
    for p, c, g_ax in zip(
        morph.parent, morph.child, morph.g_ax * 1e9, strict=True
    ):
        g[[p, c], [p, c]] += g_ax
        g[[p, c], [c, p]] -= g_ax
    return np.linalg.inv(g)[0, 0] * 1e3


def theory(x_um):
    """Input resistance of the sealed cable at x from its end [MOhm].

    R_inf * cosh(x / lam) * cosh((l - x) / lam) / sinh(l / lam), with
    lam = sqrt(diam / (4 Ra g)) and R_inf = (2 / pi) sqrt(Ra / g) /
    diam^1.5, in cm and Ohm (Rall; Koch 1999, eq. 2.23 for x = 0).
    """
    d, ell, x = DIAM * 1e-4, LENGTH * 1e-4, x_um * 1e-4
    lam = np.sqrt(d / (4 * RA * G_LEAK))
    r_inf = 2 / PI * np.sqrt(RA / G_LEAK) / d**1.5
    return (
        r_inf
        * np.cosh(x / lam)
        * np.cosh((ell - x) / lam)
        / np.sinh(ell / lam)
        * 1e-6
    )


def test_the_theory_s_numbers_are_those_of_the_cable():
    # lam = sqrt(2e-4 / (4 * 150 * 2e-4)) cm = 408.2 um
    # R_inf = (2 / pi) * sqrt(750000) / (2e-4)^1.5 Ohm = 194.9 MOhm
    assert theory(0.0) == pytest.approx(197.852, rel=1e-5)


def test_a_cable_comes_nearer_to_the_theory_when_it_is_split_finer():
    # the centre of part 1 is half a part from the end
    error = {
        n: abs(input_resistance(cable(n)) / theory(LENGTH / n / 2) - 1)
        for n in (4, 8, 16, 32, 64)
    }
    # measured: 3.9e-2, 1.1e-2, 2.8e-3, 7.0e-4, 1.8e-4, a quarter each time
    for n in (8, 16, 32, 64):
        assert 3.0 < error[n // 2] / error[n] < 5.0, error
    assert error[64] < 5e-4


def test_a_fine_cable_has_the_input_resistance_of_its_end():
    # measured: 0.47% below the theory for the very end
    assert input_resistance(cable(256)) == pytest.approx(theory(0.0), rel=0.01)


def test_one_part_is_one_compartment_however_long_it_is():
    # nothing is split: one part of 1000 um is one leak, 60% off
    whole = cable(1)
    assert whole.n == 1
    assert input_resistance(whole) == pytest.approx(
        1e-3 / (G_LEAK * 10 * PI * DIAM * LENGTH) * 1e6, rel=1e-12
    )
    assert input_resistance(whole) < 0.5 * theory(0.0)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_run_of_the_cable_ends_at_the_voltage_of_its_input_resistance():
    morph = cable(8)
    t, x = msoaxon.run(
        Multi(morph=morph, node=1), "step", 5.0, 400.0, 10.0, 400.0
    )
    assert x.shape[1] >= 8 and t[-1] == 400.0
    # 10 pA for 395 ms, many time constants (5 ms): dV = I * R_in
    # measured: the two agree to 5e-10
    rise = x[-1, 0] - x[0, 0]
    assert rise == pytest.approx(
        10.0 * input_resistance(morph) * 1e-3, rel=1e-6
    )
    assert rise > 1.0  # [mV]


# --- refusals and warnings: a wrong unit is the main danger ------------------


@pytest.mark.parametrize("name", ["L", "diam", "Ra", "cm"])
@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_a_size_that_is_not_finite_and_above_zero_is_refused(name, bad):
    values = np.array([20.0, 100.0, 50.0])
    values[1] = bad
    # the one check that tree() has too (multi._in_bounds)
    what = "> 0" if np.isfinite(bad) else "finite"
    assert refusal(lambda: built(**{name: values})) == (
        f"{name} must be {what}, got {bad!r} ({name} of cylinders())"
    )


@pytest.mark.parametrize("name", ["gbar_na", "gbar_kht", "gbar_klt"])
@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_a_density_that_is_not_finite_or_below_zero_is_refused(name, bad):
    what = ">= 0" if np.isfinite(bad) else "finite"
    assert refusal(lambda: built(**{name: bad})) == (
        f"{name} must be {what}, got {bad!r} ({name} of cylinders())"
    )


@pytest.mark.parametrize("bad", [0.0, -0.1, float("nan")])
def test_the_leak_is_above_zero_as_tree_wants_it(bad):
    what = "> 0" if np.isfinite(bad) else "finite"
    assert refusal(lambda: built(gbar_lk=bad)) == (
        f"gbar_lk must be {what}, got {bad!r} (gbar_lk of cylinders())"
    )
    with pytest.raises(TypeError, match="gbar_lk"):
        multi.cylinders(parents=[], L=[1.0], diam=[1.0], Ra=100.0, cm=1.0)


def test_a_huge_whole_number_is_refused_in_words():
    for name in ("L", "diam", "Ra", "gbar_na"):
        text = refusal(lambda: built(**{name: [10**400, 1.0, 1.0]}))  # noqa: B023
        assert text == (
            f"{name} must be finite, got a whole number too large for a "
            f"double ({name} of cylinders())"
        )
    assert "part 3 hangs on part 18446744073709551616" in refusal(
        lambda: built(parents=[1, 2**64])
    )


@pytest.mark.parametrize("name", ["diam", "Ra", "cm", "gbar_h", "gbar_lk"])
def test_each_part_has_one_value(name):
    text = refusal(lambda: built(**{name: [1.0, 2.0]}))
    assert text.startswith(f"{name} must have one number for each part, 3")
    assert "got shape (2,)" in text


def test_the_lengths_say_how_many_parts_there_are():
    text = refusal(lambda: built(L=20.0))
    assert text == (
        "L must have one number for each part, got shape () (L of cylinders())"
    )
    assert "diam must have one number for each part, 3, got shape ()" in (
        refusal(lambda: built(diam=2.0))
    )


def test_parents_that_form_no_tree_are_refused_here_too():
    assert refusal(lambda: built(parents=[3, 2])) == (
        "parents must lead every part to the soma, part 1: parts "
        "2 -> 3 -> 2 hang on each other (a loop) (parents of cylinders())"
    )
    assert "part 3 hangs on part 7" in refusal(lambda: built(parents=[1, 7]))


@pytest.mark.parametrize(
    ("change", "said"),
    [
        # 100 um given in cm, and in m
        ({"L": [20.0, 0.01, 50.0]}, "L of part 2 is 0.01 um, outside 0.02 to"),
        ({"diam": [20.0, 2e-4, 4.0]}, "diam of part 2 is 0.0002 um, outside"),
        # 20 um given in nm
        ({"diam": [20000.0, 2.0, 4.0]}, "diam of part 1 is 20000.0 um"),
        # 100 Ohm cm given in Ohm m, and in Ohm um
        ({"Ra": 1.0}, "Ra of part 1 is 1.0 Ohm cm, outside 10 to 1000 Ohm"),
        ({"Ra": 1e6}, "Ra of part 1 is 1000000.0 Ohm cm"),
        # 1 uF/cm^2 given in F/m^2 (0.01) is inside; in pF/um^2 * 1e4 is not
        ({"cm": 100.0}, "cm of part 1 is 100.0 uF/cm^2, outside 0.001 to 10"),
        # 120 mS/cm^2 given as if S/cm^2
        ({"gbar_na": 120.0}, "gbar_na of part 1 is 120.0 S/cm^2, outside 0"),
        ({"gbar_lk": [0.0002, 0.0002, 12.0]}, "gbar_lk of part 3 is 12.0 S/cm"),
        # 1 uF/cm^2 given in F/cm^2
        ({"cm": 1e-6}, "cm of part 1 is 1e-06 uF/cm^2, outside 0.0001 to 10"),
    ],
)
def test_a_value_far_from_any_neuron_s_gets_a_warning(change, said):
    with pytest.warns(UserWarning) as caught:
        got = built(**change)
    assert len(caught) == 1
    text = str(caught[0].message)
    assert text.startswith(said), text
    name = next(iter(change))
    assert text.endswith(f"({name} of cylinders())")
    assert caught[0].filename == __file__
    assert got["sa"].shape == (3,)  # a warning: the values are still made


def test_the_cells_of_this_package_get_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        built(gbar_na=0.4, gbar_klt=0.155, cm=0.01)
        test_the_default_chain_comes_back_from_its_geometry()
        multi.cylinders(
            parents=[], L=[1.0], diam=[0.66], Ra=100.0, cm=0.8, gbar_lk=0.005
        )


def test_the_values_given_are_not_changed_and_not_kept():
    length, parents = np.array([20.0, 100.0, 50.0]), np.array([1, 1])
    got = built(L=length, parents=parents)
    got["sa"][0] = got["parents"][0] = 7
    assert np.array_equal(length, [20.0, 100.0, 50.0])
    assert np.array_equal(parents, [1, 1])
    assert built(L=length, parents=parents)["sa"][0] != 7


def test_values_that_are_no_plain_numbers_are_refused():
    with pytest.raises(TypeError, match="^diam must be"):
        built(diam=["20", "2", "4"])
    with pytest.raises(TypeError, match="^Ra must be"):
        built(Ra=True)


# --- review p609b ------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"gbar_na": 3.0},  # a mammalian node of Ranvier (McIntyre et al 2002)
        {"diam": [800.0, 500.0, 4.0]},  # a squid giant axon, an Aplysia soma
        {"diam": [20.0, 2.0, 0.04]},  # the neck of a dendritic spine
        {"cm": 0.0005},  # a thick myelin sheath
        {"L": [20.0, 0.05, 50.0]},  # a node of Ranvier in 20 parts
    ],
)
def test_the_parts_of_real_neurons_get_no_warning(change):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        built(**change)


def test_no_part_at_all_is_refused_in_words_that_name_the_lengths():
    text = refusal(
        lambda: multi.cylinders(
            parents=[], L=[], diam=[], Ra=100.0, cm=1.0, gbar_lk=0.0002
        )
    )
    assert text == (
        "L must have one number for each part, 1 at least, got shape (0,) "
        "(L of cylinders())"
    )


@pytest.mark.parametrize(
    "name", ["L", "diam", "Ra", "cm", "gbar_na", "gbar_lk"]
)
def test_none_is_no_number(name):
    with pytest.raises(TypeError) as caught:
        built(**{name: None})
    assert str(caught.value) == (
        f"{name} must be numbers, got None ({name} of cylinders())"
    )


@pytest.mark.parametrize("name", ["L", "diam", "Ra", "gbar_na"])
def test_rows_of_different_lengths_are_refused_in_words(name):
    assert refusal(lambda: built(**{name: [[1.0], [2.0, 3.0]]})) == (
        f"{name} must be numbers in one row, got rows of different lengths "
        f"({name} of cylinders())"
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    ("change", "said"),
    [
        # an area beyond the largest double
        (
            {"L": [1e300, 100.0, 50.0], "diam": [1e300, 2.0, 4.0]},
            "sa must be finite, got inf",
        ),
        # a part so thin that nothing flows along it
        ({"diam": [20.0, 1e-200, 4.0]}, "g_ax must be > 0, got 0.0"),
        ({"gbar_na": 1e308}, "g_na must be finite, got inf"),
        ({"cm": 1e-322}, "cap must be > 0, got 0.0"),
    ],
)
def test_what_is_made_is_checked_as_tree_checks_it(change, said):
    # a finite value can give one that tree() refuses: said here already
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        text = refusal(lambda: built(**change))
    assert text.startswith(said), text
    assert text.endswith("of cylinders())")
