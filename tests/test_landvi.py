"""LANDVI: land vegetation indices on broad-band averages (hypso.processing.l2b_algorithms)."""
import numpy as np
import pytest

from conftest import requires_real_capture
from hypso.processing import l2b_algorithms as alg

WAVELENGTHS = np.arange(379.0, 1000.0, 3.5)


def test_band_mean_is_exact_on_a_linear_spectrum():
    cube = (0.02 + 1e-4 * WAVELENGTHS)[None, None, :]
    for low, high in alg.VI_BANDS.values():
        assert alg.band_mean(cube, WAVELENGTHS, low, high)[0, 0] == pytest.approx(0.02 + 1e-4 * (low + high) / 2)


def test_band_mean_coverage():
    cube = np.tile(np.full(WAVELENGTHS.size, 0.1), (1, 2, 1))
    red = (WAVELENGTHS > 640) & (WAVELENGTHS < 670)
    cube[0, 0, np.flatnonzero(red)[0]] = np.nan              # one of the ~9 red bands missing: < 95 % covered
    out = alg.band_mean(cube, WAVELENGTHS, *alg.VI_BANDS["red"])
    assert np.isnan(out[0, 0]) and out[0, 1] == pytest.approx(0.1)
    cube[0, 0] = 0.1
    cube[0, 0, WAVELENGTHS < 500] = np.nan                   # outside the red range: no effect on it
    assert alg.band_mean(cube, WAVELENGTHS, *alg.VI_BANDS["red"])[0, 0] == pytest.approx(0.1)
    with pytest.raises(ValueError, match="outside"):
        alg.band_mean(cube, WAVELENGTHS[WAVELENGTHS < 780], *alg.VI_BANDS["nir"])


def test_indices_on_a_vegetation_spectrum():
    # blue 0.03, red 0.05, NIR 0.40 (steps well outside the band ranges)
    spectrum = np.where(WAVELENGTHS < 560, 0.03, np.where(WAVELENGTHS < 720, 0.05, 0.40))
    out = alg._landvi_broadband(spectrum[None, None, :], WAVELENGTHS)
    assert set(out) == {"ndvi", "evi", "savi"} and all(a["units"] == "1" for _, a in out.values())
    assert out["ndvi"][0][0, 0] == pytest.approx(0.35 / 0.45)
    assert out["evi"][0][0, 0] == pytest.approx(2.5 * 0.35 / (0.40 + 6 * 0.05 - 7.5 * 0.03 + 1))
    assert out["savi"][0][0, 0] == pytest.approx(1.5 * 0.35 / (0.40 + 0.05 + 0.5))
    # a flat spectrum: no vegetation signal
    flat = alg._landvi_broadband(np.full((1, 1, WAVELENGTHS.size), 0.2), WAVELENGTHS)
    assert all(v[0][0, 0] == pytest.approx(0.0) for v in flat.values())


def test_landvi_is_the_default_and_needs_rhos():
    assert alg.default_algorithm("LANDVI") == "broadband"
    assert alg.ALGORITHMS[("LANDVI", "broadband")][1] == ("rhos",)
    # every band inside both satellites' ranges (HYPSO-2 379-791 nm, HYPSO-1 391-803 nm)
    assert all(391 <= low and high <= 791 for low, high in alg.VI_BANDS.values())


@requires_real_capture
def test_derive_landvi_named_after_the_correction(l1c, tmp_path):
    import hypso
    srem = l1c.correct_atmosphere("srem")
    vi = srem.derive("LANDVI")
    assert vi.level == "L2B" and {"ndvi", "evi", "savi"} <= set(vi.variables)
    path = vi.write(out_dir=tmp_path)
    assert path.name.endswith(".L2B.LANDVI.srem.nc")
    other = l1c.correct_atmosphere("dps").derive("LANDVI").write(out_dir=tmp_path)
    assert other.name.endswith(".L2B.LANDVI.dps.nc") and other != path
    back = hypso.open(path)
    assert back.provenance[-1]["algorithm"] == "broadband"
    # the same numbers as the algorithm on the L2A's cube
    cube = srem.cube
    expected = alg._landvi_broadband(cube.values, cube["radiation_wavelength"].values)["ndvi"][0]
    np.testing.assert_allclose(vi.variables["ndvi"].values, expected.astype(np.float32), equal_nan=True)
    ndvi = vi.variables["ndvi"].values
    assert np.isfinite(ndvi).mean() > 0.9 and np.nanmin(ndvi) >= -1 and np.nanmax(ndvi) <= 1
