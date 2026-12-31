"""SREM - Simplified and Robust Surface Reflectance Estimation Method.

Bilal, M.; Nazeer, M.; Nichol, J.E.; Bleiweiss, M.P.; Qiu, Z.; Jäkel, E.; Campbell, J.R.; Atique, L.; Huang, X.;
Lolli, S. A Simplified and Robust Surface Reflectance Estimation Method (SREM) for Use over Diverse Land Surfaces Using
Multi-Sensor Data. Remote Sens. 2019, 11, 1344. https://doi.org/10.3390/rs11111344

A land surface reflectance from TOA reflectance with Rayleigh scattering removed and no aerosol, gas or ancillary input
(the paper's Section 3.1: rho_A = 0, Tg_OG = Tg_O3 = Tg_H2O = 1). Per band, from the band centre and the sun and view
angles only:

    rho_s = (rho_TOA - rho_R) / ((rho_TOA - rho_R) S_atm + T_s T_v)                              (paper Eq. 4, 5)
    rho_R = P_R(Theta) (1 - exp(-M tau_r)) / (4 (mu_s + mu_v)),  M = 1/mu_s + 1/mu_v              (Eq. 7, 8)
    S_atm = 0.92 tau_r exp(-tau_r)                                                               (Eq. 11)
    T_s   = exp(-tau_r/mu_s) + exp(-tau_r/mu_s) (exp(0.52 tau_r/mu_s) - 1), T_v the same with mu_v (Eq. 12, 13)

rho_TOA is pi L d^2 / (E_sun mu_s) (Eq. 6), the L1C ``rhot``.

Two terms follow the sources the paper cites, not its typesetting:

- Rayleigh optical depth (Eq. 9, after Hansen and Travis 1974): tau_r = 0.008569 l^-4 (1 + 0.0113 l^-2 + 0.00013 l^-4),
  l in micrometres. The paper prints 0.0013 for the last coefficient. The Rayleigh optical thicknesses of the
  OLCI Rayleigh-over-land ATBD it cites for Eqs. 6 to 8 and 10 (Santer, S3-L2-SD-03-C15-LISE-ATBD, issue 2.1, Table 1,
  13 MERIS bands at 1012 hPa) are matched by 0.00013 to a constant +0.53 % in every band, and missed by 0.0013 by
  +0.7 % (885 nm) to +4.3 % (412.5 nm).
- Rayleigh phase function (Eq. 10): P_R = 3A (1 + cos^2 Theta) / 4 + B, A = 0.9587256, B = 1 - A, as the ATBD writes it
  (its Eq. 16; its Eq. 8 gives the same function's Fourier terms with 3A/4 and + B). The paper typesets 3A / (4 + B),
  which is not normalised (mean over the sphere 0.95 instead of 1).

The scattering angle, which the paper does not give, is cos Theta = -mu_s mu_v - sin(theta_s) sin(theta_v) cos(phi),
with phi the relative azimuth between the sun and sensor azimuths both taken from the pixel (HYPSO's
``relative_azimuth``, 0 to 180 degrees): phi = 0 with the sun behind the sensor is backscattering (Theta = 180 deg at
theta_s = theta_v).

Not in SREM, optional here: tau_r scaled by surface pressure / 1013.25 hPa, as the ATBD does (its Eq. 18). By default
(``surface_pressure=None``) the published method: the optical depth of Eq. 9 as it is.

SREM is meant for land. It removes no aerosol (too bright in the blue under haze) and corrects no gas absorption.
"""
import numpy as np

#: Molecular asymmetry coefficients of the Rayleigh phase function (OLCI Rayleigh-over-land ATBD, Eq. 16).
PHASE_A = 0.9587256
PHASE_B = 1.0 - PHASE_A
#: Hansen and Travis (1974) coefficients of the Rayleigh optical depth, wavelength in micrometres (see the module text
#: for the paper's misprint of the last one).
TAU_COEFFICIENTS = (0.008569, 0.0113, 0.00013)
#: Reference pressure for the optional pressure scaling, hPa.
STANDARD_PRESSURE = 1013.25


def rayleigh_optical_depth(wavelength_nm, pressure_ratio=1.0):
    """Rayleigh optical depth at ``wavelength_nm`` (Eq. 9 with Hansen and Travis' coefficients), times
    ``pressure_ratio`` (surface pressure / 1013.25 hPa; 1 in SREM itself)."""
    c0, c2, c4 = TAU_COEFFICIENTS
    um = np.asarray(wavelength_nm, dtype=float) / 1000.0
    return c0 * um ** -4 * (1.0 + c2 * um ** -2 + c4 * um ** -4) * pressure_ratio


def cos_scattering_angle(solar_zenith, sensor_zenith, relative_azimuth):
    """cos(Theta) from the angles in degrees; relative azimuth 0 = sun and sensor in the same direction from the
    pixel (backscattering)."""
    ts, tv, phi = (np.radians(np.asarray(a, dtype=float)) for a in (solar_zenith, sensor_zenith, relative_azimuth))
    return -np.cos(ts) * np.cos(tv) - np.sin(ts) * np.sin(tv) * np.cos(phi)


def rayleigh_phase(cos_theta):
    """Rayleigh phase function P_R(Theta) (Eq. 10 as in the cited ATBD, normalised to a mean of 1 over the sphere)."""
    return 3.0 * PHASE_A * (1.0 + np.asarray(cos_theta, dtype=float) ** 2) / 4.0 + PHASE_B


def rayleigh_reflectance(tau_r, mu_s, mu_v, phase):
    """Rayleigh path reflectance (Eqs. 7, 8)."""
    air_mass = 1.0 / mu_s + 1.0 / mu_v
    return phase * (1.0 - np.exp(-air_mass * tau_r)) / (4.0 * (mu_s + mu_v))


def backscattering_ratio(tau_r):
    """Atmospheric backscattering ratio S_atm (Eq. 11)."""
    return 0.92 * tau_r * np.exp(-tau_r)


def transmittance(tau_r, mu):
    """Total (direct + diffuse) Rayleigh transmittance along one path (Eqs. 12, 13)."""
    direct = np.exp(-tau_r / mu)
    return direct + direct * (np.exp(0.52 * tau_r / mu) - 1.0)


def surface_reflectance(rho_toa, wavelength_nm, solar_zenith, sensor_zenith, relative_azimuth,
                        surface_pressure=None) -> np.ndarray:
    """SREM surface reflectance (Eq. 4).

    Parameters
    ----------
    rho_toa : array_like, shape (lines, samples, bands)
        TOA reflectance pi L d^2 / (E_sun cos(solar zenith)).
    wavelength_nm : array_like, shape (bands,)
        Band centres, nm.
    solar_zenith, sensor_zenith, relative_azimuth : array_like, shape (lines, samples)
        Degrees; relative azimuth 0 to 180 with 0 = sun and sensor on the same side.
    surface_pressure : float or array_like (lines, samples), optional
        hPa. Scales the Rayleigh optical depth by surface_pressure / 1013.25 (not part of SREM). Default: none.

    Returns
    -------
    numpy.ndarray, float32, the shape of ``rho_toa``. NaN where the input or the geometry is not finite.
    """
    rho_toa = np.asarray(rho_toa)
    wavelength_nm = np.asarray(wavelength_nm, dtype=float)
    if rho_toa.ndim != 3 or rho_toa.shape[-1] != wavelength_nm.size:
        raise ValueError(f"rho_toa must be (lines, samples, bands) with {wavelength_nm.size} bands, got {rho_toa.shape}")
    mu_s = np.cos(np.radians(np.asarray(solar_zenith, dtype=float)))
    mu_v = np.cos(np.radians(np.asarray(sensor_zenith, dtype=float)))
    phase = rayleigh_phase(cos_scattering_angle(solar_zenith, sensor_zenith, relative_azimuth))
    ratio = 1.0 if surface_pressure is None else np.asarray(surface_pressure, dtype=float) / STANDARD_PRESSURE
    out = np.empty(rho_toa.shape, dtype=np.float32)
    for k, wavelength in enumerate(wavelength_nm):            # band by band: only 2D temporaries
        tau = rayleigh_optical_depth(wavelength, ratio)
        excess = rho_toa[..., k] - rayleigh_reflectance(tau, mu_s, mu_v, phase)
        out[..., k] = excess / (excess * backscattering_ratio(tau) + transmittance(tau, mu_s) * transmittance(tau, mu_v))
    return out
