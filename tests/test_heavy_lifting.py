"""
Tests for the numba line-summing kernels in linepyline.heavy_lifting_numba.

The kernels sum line shapes over a wavenumber grid in parallel. These tests check
that the result does not depend on how the work is split between threads:
repeated calls must be bit-identical, and each kernel must agree with a plain
serial loop over the lines to within rounding.

Inputs are CO2 lines for 600-750 cm-1 at dnu = 0.01 cm-1, prepared by
rtm.get_kappa_hitran for three pressures.

Run from the repository root with:  python -m pytest tests
"""
import numpy as np
import pytest

import linepyline
from linepyline import heavy_lifting as hl
from linepyline import heavy_lifting_numba as hln

PRESSURES = np.array([1e3, 1e4, 1e5])       # Pa
TEMPERATURES = np.array([220., 250., 290.])  # K
RTOL = 1e-10


@pytest.fixture(scope="module")
def co2():
    """Kernel arguments for CO2, 600-750 cm-1, dnu = 0.01 cm-1, as built by get_kappa_hitran."""
    model = linepyline.rtm(use_numba=False)
    captured = {}

    def capture(nu, nu_l, S, gamma, alpha, cutoff, line_shape, remove_plinth, force_lines_to_grid):
        captured.update(nu=nu, nu_l=nu_l, S=S, gamma=gamma, alpha=alpha, cutoff=cutoff)
        return np.zeros((S.shape[0], len(nu)))

    model.heavy_lifting = capture
    model.get_kappa_hitran("CO2", 600, 750, 0.01, p=PRESSURES, T=TEMPERATURES)
    assert captured["S"].shape[0] == len(PRESSURES)
    return captured


def kernel_args(lines, line_shape, remove_plinth, force_lines_to_grid):
    return (lines["nu"], lines["nu_l"], lines["S"], lines["gamma"], lines["alpha"],
            lines["cutoff"], line_shape, remove_plinth, force_lines_to_grid)


def binning_args(lines, line_shape, remove_plinth, Nbins_gamma=500, Nbins_alpha=10):
    return (lines["nu"], lines["nu_l"], lines["S"], lines["gamma"], lines["alpha"],
            Nbins_gamma, Nbins_alpha, lines["cutoff"], line_shape, remove_plinth)


def shuffled(lines, seed=0):
    """Same lines in a random order."""
    perm = np.random.default_rng(seed).permutation(len(lines["nu_l"]))
    out = dict(lines)
    out["nu_l"] = lines["nu_l"][perm]
    for name in ("S", "gamma", "alpha"):
        out[name] = np.ascontiguousarray(lines[name][:, perm])
    return out


def serial_reference(nu, nu_l, S, gamma, alpha, cutoff, line_shape, remove_plinth, force_lines_to_grid):
    """
    Serial loop over lines with the window and line placement of
    heavy_lifting_numba.heavy_lifting: Nwin grid points either side of the line,
    starting from the grid point to the right of it. (heavy_lifting.heavy_lifting
    centres the window on the nearest grid point and adds one more point, so it is
    not a reference to rounding precision.)
    """
    nu_min = nu[0]
    dnu = nu[1] - nu_min
    Ngrid = len(nu)
    Nwin = int(cutoff/dnu)
    Np, Nlines = S.shape
    kappa = np.zeros((Np, Ngrid))
    for i in range(Nlines):
        i0 = int((nu_l[i] - nu_min)/dnu + 1)
        i1 = max(0, i0 - Nwin)
        i2 = min(Ngrid, i0 + Nwin)
        if i1 >= i2:
            continue
        nu_center = nu_min + i0*dnu if force_lines_to_grid else nu_l[i]
        x = nu[i1:i2] - nu_center
        for k in range(Np):
            if line_shape == 'lorentz':
                lineshape = hl.lineshape_lorentz(x, gamma[k, i])
            if line_shape == 'pseudovoigt':
                lineshape = hl.lineshape_pseudovoigt(x, alpha[k, i], gamma[k, i])
            if line_shape == 'voigt':
                lineshape = hl.lineshape_voigt(x, alpha[k, i], gamma[k, i])
            if remove_plinth:
                lineshape -= hl.lineshape_lorentz(cutoff, gamma[k, i])
            kappa[k, i1:i2] += S[k, i]*lineshape
    return kappa


# ---------------------------------------------------------------- heavy_lifting

@pytest.mark.parametrize("line_shape", ["lorentz", "voigt"])
def test_heavy_lifting_repeat_calls_identical(co2, line_shape):
    args = kernel_args(co2, line_shape, True, False)
    first = hln.heavy_lifting(*args)
    for _ in range(3):
        np.testing.assert_array_equal(hln.heavy_lifting(*args), first)


@pytest.mark.parametrize("force_lines_to_grid", [False, True])
@pytest.mark.parametrize("remove_plinth", [True, False])
@pytest.mark.parametrize("line_shape", ["lorentz", "voigt", "pseudovoigt"])
def test_heavy_lifting_matches_serial_loop(co2, line_shape, remove_plinth, force_lines_to_grid):
    args = kernel_args(co2, line_shape, remove_plinth, force_lines_to_grid)
    np.testing.assert_allclose(hln.heavy_lifting(*args), serial_reference(*args), rtol=RTOL, atol=0)


def test_heavy_lifting_unsorted_lines(co2):
    args = kernel_args(shuffled(co2), "lorentz", True, False)
    np.testing.assert_allclose(hln.heavy_lifting(*args), serial_reference(*args), rtol=RTOL, atol=0)


@pytest.mark.parametrize("line_shape", ["lorentz", "voigt"])
def test_heavy_lifting_v1_matches_serial_loop(co2, line_shape):
    args = kernel_args(co2, line_shape, True, False)
    first = hln.heavy_lifting_v1(*args)
    np.testing.assert_array_equal(hln.heavy_lifting_v1(*args), first)
    np.testing.assert_allclose(first, serial_reference(*args), rtol=RTOL, atol=0)


# ---------------------------------------------------- heavy_lifting_with_binning
# heavy_lifting.heavy_lifting_with_binning is the serial version of the same
# algorithm (same windows, bins and interpolation), so it is the reference here.

@pytest.mark.parametrize("line_shape", ["lorentz", "voigt"])
def test_binning_repeat_calls_identical(co2, line_shape):
    args = binning_args(co2, line_shape, True)
    first = hln.heavy_lifting_with_binning(*args)
    for _ in range(3):
        np.testing.assert_array_equal(hln.heavy_lifting_with_binning(*args), first)


@pytest.mark.parametrize("remove_plinth", [True, False])
@pytest.mark.parametrize("line_shape", ["lorentz", "voigt"])
def test_binning_matches_numpy(co2, line_shape, remove_plinth):
    args = binning_args(co2, line_shape, remove_plinth)
    np.testing.assert_allclose(hln.heavy_lifting_with_binning(*args),
                               hl.heavy_lifting_with_binning(*args), rtol=RTOL, atol=0)


def test_binning_unsorted_lines(co2):
    args = binning_args(shuffled(co2), "lorentz", True)
    np.testing.assert_allclose(hln.heavy_lifting_with_binning(*args),
                               hl.heavy_lifting_with_binning(*args), rtol=RTOL, atol=0)


# ------------------------------------------ binning: lines near the ends of the grid
# A line's contribution at a grid point must not depend on where the grid ends.
# The reference is a wide grid that holds every line well inside it; the test grid
# is a slice of it, so some lines fall below its first point (but within the cutoff)
# and some fall between its last point and nu_max + dnu. dnu = 0.5 and integer
# end points make the grid exact in binary, so both grids give the same dnu, Nwin
# and grid-point positions.

WIDE = np.arange(500.0, 850.0, 0.5)
NARROW = WIDE[200:500]          # 600.0 ... 749.5


@pytest.fixture(scope="module")
def co2_coarse():
    """Kernel arguments for CO2 lines between 525 and 825 cm-1 (dnu = 0.5)."""
    model = linepyline.rtm(use_numba=False)
    captured = {}

    def capture(nu, nu_l, S, gamma, alpha, cutoff, line_shape, remove_plinth, force_lines_to_grid):
        captured.update(nu_l=nu_l, S=S, gamma=gamma, alpha=alpha, cutoff=cutoff)
        return np.zeros((S.shape[0], len(nu)))

    model.heavy_lifting = capture
    model.get_kappa_hitran("CO2", 550, 800, 0.5, p=PRESSURES, T=TEMPERATURES)
    nu_l = captured["nu_l"]
    # the cases the test is about must be present
    assert np.any((nu_l < NARROW[0] - 2*0.5) & (nu_l > NARROW[0] - captured["cutoff"]))
    assert np.any((nu_l > NARROW[0] - 0.5) & (nu_l < NARROW[0]))
    assert np.any((nu_l >= NARROW[-1]) & (nu_l < NARROW[-1] + 0.5))
    return captured


def binning_on(nu, lines, line_shape, remove_plinth):
    return (nu, lines["nu_l"], lines["S"], lines["gamma"], lines["alpha"],
            500, 10, lines["cutoff"], line_shape, remove_plinth)


@pytest.mark.parametrize("kernel", [hln.heavy_lifting_with_binning, hl.heavy_lifting_with_binning],
                         ids=["numba", "numpy"])
@pytest.mark.parametrize("remove_plinth", [True, False])
@pytest.mark.parametrize("line_shape", ["lorentz", "voigt"])
def test_binning_edge_lines(co2_coarse, kernel, line_shape, remove_plinth):
    wide = kernel(*binning_on(WIDE, co2_coarse, line_shape, remove_plinth))[:, 200:500]
    narrow = kernel(*binning_on(NARROW, co2_coarse, line_shape, remove_plinth))
    np.testing.assert_allclose(narrow, wide, rtol=RTOL, atol=RTOL*np.abs(wide).max())


# ------------------------------------------------- hand-placed lines
# A few Lorentz lines, broad enough (gamma = 0.5 cm-1 unless given) that the binned
# kernel's interpolation between precomputed shapes is accurate to ~1e-4.

def few_lines(nu_l, gamma=0.5, alpha=1e-3):
    nu_l = np.asarray(nu_l, dtype=float)
    shape = (1, len(nu_l))
    return nu_l, np.ones(shape), np.full(shape, gamma), np.full(shape, alpha)


@pytest.mark.parametrize("kernel, nearest_grid_index", [
    (hln.heavy_lifting, lambda x: int(x + 1)),          # grid point to the right of the line
    (hl.heavy_lifting, lambda x: int(np.round(x))),     # grid point nearest the line
])
def test_force_lines_to_grid_puts_line_on_its_grid_point(kernel, nearest_grid_index):
    nu = np.linspace(600., 610., 1001)
    nu_l, S, gamma, alpha = few_lines([603.0041], gamma=0.05)
    kappa = kernel(nu, nu_l, S, gamma, alpha, 2., 'lorentz', False, True)[0]
    i0 = nearest_grid_index((nu_l[0] - nu[0])/(nu[1] - nu[0]))
    assert np.argmax(kappa) == i0
    np.testing.assert_allclose(kappa[i0], 1/(np.pi*0.05), rtol=1e-9)


@pytest.mark.parametrize("remove_plinth", [False, True])
@pytest.mark.parametrize("kernel", [hln.heavy_lifting_with_binning, hl.heavy_lifting_with_binning],
                         ids=["numba", "numpy"])
def test_binning_grid_narrower_than_window(kernel, remove_plinth):
    # 10 cm-1 grid, 25 cm-1 cutoff: the window is clipped at both ends of the grid
    nu = np.linspace(600., 610., 1001)
    nu_l, S, gamma, alpha = few_lines([605.0033, 603.71])
    cutoff = 25.
    kappa = kernel(nu, nu_l, S, gamma, alpha, 500, 10, cutoff, 'lorentz', remove_plinth)
    ref = serial_reference(nu, nu_l, S, gamma, alpha, cutoff, 'lorentz', remove_plinth, False)
    np.testing.assert_allclose(kappa, ref, rtol=1e-3, atol=1e-3*np.abs(ref).max())
