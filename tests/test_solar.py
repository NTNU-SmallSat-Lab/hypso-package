"""The shipped solar spectra: range and values."""
import numpy as np

from hypso.srf import load_solar_irradiance


def test_tsis_range_covers_aeronet_oc_nir():
    irradiance, wavelengths = load_solar_irradiance("tsis")
    assert wavelengths[0] == 350.0 and wavelengths[-1] == 1100.0
    assert np.all(np.diff(wavelengths) > 0) and np.all(np.isfinite(irradiance))
    for centre in (865.0, 870.0, 1020.0):                     # AERONET-OC NIR bands, with a 10 nm band around them
        band = np.abs(wavelengths - centre) <= 13.0
        assert band.sum() > 20000


def test_tsis_values_in_mw():
    irradiance, wavelengths = load_solar_irradiance("tsis")
    at = lambda nm: irradiance[np.argmin(np.abs(wavelengths - nm))]
    # TSIS-1 HSRS, mW m-2 nm-1: about 1.9e3 near 490 nm, 0.95e3 near 865 nm, 0.7e3 near 1020 nm
    assert 1500 < np.mean(irradiance[(wavelengths > 485) & (wavelengths < 495)]) < 2300
    assert 800 < np.mean(irradiance[(wavelengths > 860) & (wavelengths < 870)]) < 1100
    assert 550 < np.mean(irradiance[(wavelengths > 1015) & (wavelengths < 1025)]) < 850
    assert at(350.0) > 0
