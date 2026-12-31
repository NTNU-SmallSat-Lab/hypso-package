"""SREM (hypso.ac.srem): the equations against their sources, and the "srem" method on a real capture."""
import json

import numpy as np
import pytest

from conftest import requires_real_capture
from hypso.ac import srem

#: Santer, OLCI Level 2 ATBD Rayleigh Correction Over Land (S3-L2-SD-03-C15-LISE-ATBD, issue 2.1), Table 1:
#: Rayleigh optical thickness of the 13 MERIS bands at 1012 hPa.
ATBD_BANDS = np.array([412.5, 442.5, 490, 510, 560, 620, 665, 681.25, 708.75, 753.75, 778.75, 865, 885])
ATBD_TAU = np.array([0.315280, 0.235910, 0.155155, 0.131714, 0.089912, 0.059433, 0.044730, 0.040562, 0.034558,
                     0.026944, 0.023617, 0.015459, 0.014099])


def test_rayleigh_optical_depth_follows_the_atbd_table():
    # Hansen and Travis' 0.00013 gives the table's spectral shape: one constant ratio (+0.53 %) in every band.
    ratio = srem.rayleigh_optical_depth(ATBD_BANDS) / ATBD_TAU
    np.testing.assert_allclose(ratio, 1.0053, atol=2e-4)
    # The paper's printed 0.0013 would not: +4.3 % at 412.5 nm, +0.7 % at 885 nm.
    um = ATBD_BANDS / 1000
    printed = 0.008569 * um ** -4 * (1 + 0.0113 * um ** -2 + 0.0013 * um ** -4) / ATBD_TAU
    assert printed[0] - printed[-1] > 0.03


def test_rayleigh_optical_depth_pressure_scaling():
    assert srem.rayleigh_optical_depth(550.0, 0.8) == pytest.approx(0.8 * srem.rayleigh_optical_depth(550.0))


def test_phase_function_is_normalised():
    mu = np.linspace(-1, 1, 200001)                          # mean over the sphere = mean over cos(Theta)
    assert np.trapezoid(srem.rayleigh_phase(mu), mu) / 2 == pytest.approx(1.0, abs=1e-9)
    assert srem.rayleigh_phase(1.0) == pytest.approx(1.5 * srem.PHASE_A + srem.PHASE_B)


def test_scattering_angle_conventions():
    # sun behind the sensor (relative azimuth 0, same zenith): exact backscattering
    assert srem.cos_scattering_angle(30, 30, 0) == pytest.approx(-1.0)
    # nadir view: Theta = 180 - solar zenith whatever the azimuth
    for phi in (0, 90, 180):
        assert np.degrees(np.arccos(srem.cos_scattering_angle(40, 0, phi))) == pytest.approx(140.0)
    # forward direction: relative azimuth 180, same zenith: Theta = 180 - 2 * zenith
    assert np.degrees(np.arccos(srem.cos_scattering_angle(30, 30, 180))) == pytest.approx(120.0)


def test_single_scattering_limit():
    # small optical depth: Eq. 7 tends to the single-scattering tau P / (4 mu_s mu_v)
    mu_s, mu_v, tau, p = 0.8, 0.95, 1e-6, 1.1
    assert srem.rayleigh_reflectance(tau, mu_s, mu_v, p) == pytest.approx(tau * p / (4 * mu_s * mu_v), rel=1e-5)


def test_inversion_recovers_the_surface():
    # TOA from the paper's forward model (Eq. 3), back through Eq. 4: the surface reflectance comes back exactly
    rng = np.random.default_rng(1)
    shape, wavelengths = (6, 5), np.array([403.7, 490.0, 560.0, 665.0, 865.0])
    sza, vza, raa = rng.uniform(20, 65, shape), rng.uniform(0, 30, shape), rng.uniform(0, 180, shape)
    rho_s = rng.uniform(0.0, 0.6, shape + (wavelengths.size,))
    mu_s, mu_v = np.cos(np.radians(sza)), np.cos(np.radians(vza))
    phase = srem.rayleigh_phase(srem.cos_scattering_angle(sza, vza, raa))
    rho_toa = np.empty_like(rho_s)
    for k, wl in enumerate(wavelengths):
        tau = srem.rayleigh_optical_depth(wl)
        t = srem.transmittance(tau, mu_s) * srem.transmittance(tau, mu_v)
        rho_toa[..., k] = (srem.rayleigh_reflectance(tau, mu_s, mu_v, phase)
                           + t * rho_s[..., k] / (1 - srem.backscattering_ratio(tau) * rho_s[..., k]))
    out = srem.surface_reflectance(rho_toa, wavelengths, sza, vza, raa)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, rho_s, atol=2e-6)
    # over a dark surface the Rayleigh path dominates: the TOA is brighter in the blue than the surface (over a bright
    # one the transmittance loss can outweigh it)
    dark = rho_s[..., 0] < 0.05
    assert dark.any() and (rho_toa[..., 0][dark] > rho_s[..., 0][dark]).all()


def test_nan_stays_nan():
    rho = np.full((2, 2, 1), 0.1)
    rho[0, 0, 0] = np.nan
    sza = np.array([[30.0, np.nan], [30.0, 30.0]])
    out = srem.surface_reflectance(rho, [550.0], sza, np.zeros((2, 2)), np.zeros((2, 2)))
    assert np.isnan(out[0, 0, 0]) and np.isnan(out[0, 1, 0]) and np.isfinite(out[1]).all()


def test_wrong_shape_refused():
    with pytest.raises(ValueError, match="bands"):
        srem.surface_reflectance(np.zeros((2, 2, 3)), [500.0, 600.0], np.zeros((2, 2)), np.zeros((2, 2)),
                                 np.zeros((2, 2)))


@requires_real_capture
class TestMethod:
    """The "srem" method on the test capture's L1C."""

    @pytest.fixture(scope="class")
    def l2a(self, l1c):
        return l1c.correct_atmosphere("srem")

    def test_product(self, l1c, l2a):
        assert l2a.level == "L2A" and l2a.atmospheric_correction == "srem" and l2a.cube.name == "rhos"
        step = l2a.provenance[-1]
        assert step["step"] == "l2a_srem"
        assert step["gas_absorption"] == "not corrected (SREM)" and "rs11111344" in step["reference"]
        assert len(json.loads(step["rayleigh_optical_depth"])) == l1c.cube.sizes["bands"]

    def test_values(self, l1c, l2a):
        # the same numbers as the module on the product's own arrays
        g = l1c.geometry
        expected = srem.surface_reflectance(l1c.cube.values, l1c.cube["radiation_wavelength"].values,
                                            g["solar_zenith"].values, g["sensor_zenith"].values,
                                            g["relative_azimuth"].values)
        # bands without input (no positive rhot anywhere: below about 400 nm on HYPSO-2) are NaN and recorded
        empty = json.loads(l2a.provenance[-1]["bands_without_input"])
        zero = ~(np.nan_to_num(l1c.cube.values) > 0).any(axis=(0, 1))
        assert empty == [int(i) for i in np.flatnonzero(zero)] and len(empty) > 0
        assert np.isnan(l2a.cube.values[..., empty]).all()
        expected[..., empty] = np.nan
        np.testing.assert_array_equal(l2a.cube.values, expected)
        # Rayleigh removed: darker than the TOA in the blue, almost unchanged in the NIR
        blue = int(np.argmin(np.abs(l1c.cube["radiation_wavelength"].values - 450)))
        nir = int(np.argmin(np.abs(l1c.cube["radiation_wavelength"].values - 850)))
        assert np.nanmedian(l2a.cube.values[..., blue]) < np.nanmedian(l1c.cube.values[..., blue]) - 0.03
        assert np.nanmedian(np.abs(l2a.cube.values[..., nir] - l1c.cube.values[..., nir])) < 0.02

    def test_pressure_option(self, l1c, l2a):
        low = l1c.correct_atmosphere("srem", surface_pressure=700.0)
        assert low.provenance[-1]["surface_pressure_hpa"] == 700.0
        blue = int(np.argmin(np.abs(l1c.cube["radiation_wavelength"].values - 450)))
        # less air, less Rayleigh removed: brighter surface
        assert np.nanmedian(low.cube.values[..., blue]) > np.nanmedian(l2a.cube.values[..., blue])
        with pytest.raises(ValueError, match="one value"):
            l1c.correct_atmosphere("srem", surface_pressure=np.ones(3))

    def test_write(self, l2a, tmp_path):
        import hypso
        path = l2a.write(out_dir=tmp_path)
        assert path.name.endswith(".L2A.RHOS.srem.nc")
        back = hypso.open(path)
        assert back.atmospheric_correction == "srem"
        # written with BitRound quantisation (hypso.io.product): equal to the file's precision
        np.testing.assert_allclose(back.cube.values, l2a.cube.values, rtol=2e-3, atol=1e-6)
