"""The package's own L2B algorithms, on remote-sensing reflectance.

Each algorithm takes the L2A cube (``Rrs`` in sr-1; NDCI also ``rhos``) on
the product's bands and returns 2D products. Rrs at an algorithm's
wavelength is interpolated linearly between the two nearest bands (HYPSO's
bands are ~3.5 nm apart). Coefficients are those tabulated in ACOLITE
(``data/Shared/algorithms``), which follow the cited papers and NASA's
ATBDs:

- ``oc4``: OC4 band ratio, Sentinel-3 OLCI coefficients (O'Reilly and
  Werdell 2019): log10(chl) = sum a_i X**i,
  X = log10(max(Rrs443, Rrs490, Rrs510) / Rrs560).
- ``ci``: colour index (Hu et al. 2012; coefficients of Hu et al. 2019):
  CI = Rrs555 - (Rrs443 + (555 - 443) / (670 - 443) (Rrs670 - Rrs443)),
  chl = 10**(a0 + a1 CI).
- ``oci`` (default for BGC): NASA's chlor_a - CI below 0.25 mg m-3, OC4
  above 0.35, linear blend in between.
- ``ndci``: red-edge index (Mishra and Mishra 2012),
  NDCI = (R705 - R670) / (R705 + R670), chl = 14.039 + 86.115 NDCI +
  194.325 NDCI**2; calibrated for turbid and eutrophic waters only, no
  validity mask is applied.
- ``nechad2010``: rhow = pi Rrs665,
  SPM = A rhow / (1 - rhow / C), A = 355.85 g m-3, C = 0.1728 (Nechad et
  al. 2010); NaN where rhow >= 0.5 C (ACOLITE's default limit).

- ``nechad_switching``: the same at 665 nm, at 740 nm in muddy water
  (:data:`NECHAD_740`), mixed linearly where the red water reflectance is in
  :data:`MUDDY_RHOW_RED`.
- ``qaa`` (IOP group): Lee's Quasi-Analytical Algorithm, as
  implemented in ACOLITE (``acolite/parameters/qaa/qaa_compute.py``, with its
  2025-04-29 fix, and ``data/Shared/algorithms/QAA/qaa_settings.txt``
  "standard" coefficients): QAA v6 (reference 665 nm), with QAA v5
  (reference 560 nm) where Rrs665 < 0.0015 sr-1, at 443, 490, 560 and 665 nm.
  Total absorption ``a_<nm>`` and particulate backscattering ``bbp_<nm>``
  (m-1), and ``Kd_<nm>`` from a and bbp with Lee et al. 2005's
  model for a 30 degree sun (m-1). No split of absorption into phytoplankton
  and CDOM/detritus (QAA steps 7-10) yet.

- ``broadband`` (LANDVI group, on surface reflectance ``rhos``): the
  vegetation indices the SREM paper evaluates (Bilal et al. 2019, Remote Sens.
  11, 1344, Eqs. 14-16) on three broad bands: blue and red as Landsat 8 OLI's
  bands 2 and 4 (0.45-0.51 and 0.64-0.67 um, as USGS gives them), and NIR at
  775-790 nm. OLI's NIR band (0.85-0.88 um) is beyond HYPSO's range (HYPSO-2
  to 791 nm, HYPSO-1 to 803 nm); 775-790 nm is the stretch both satellites
  cover past the oxygen A band (760 nm), on vegetation's NIR plateau. Each band
  is the mean of the spectrum over its range (a boxcar response; the spectrum
  linear between band centres). NDVI = (NIR - Red) / (NIR + Red),
  EVI = 2.5 (NIR - Red) / (NIR + 6 Red - 7.5 Blue + 1),
  SAVI = 1.5 (NIR - Red) / (NIR + Red + 0.5). The names follow PACE OCI's
  LANDVI suite (``ndvi``, ``evi``); SAVI is not in it.
"""
import numpy as np

from hypso.io import cf

OC4_OLCI = (0.42540, -3.21679, 2.86907, -0.62628, -1.09333)
CI_HU2019 = (-0.4287, 230.47)
OCI_BLEND = (0.25, 0.35)
NDCI_MISHRA2012 = (14.039, 86.115, 194.325)
NECHAD2010_665 = {"wavelength": 665.0, "A": 355.85, "C": 0.1728, "max_rhow_C_factor": 0.5}

# Sentinel-2 band 6 (740 nm) coefficients of Nechad et al. 2010 (recalibration of 2016-09), as tabulated in ACOLITE
# (data/Shared/algorithms/Nechad/Nechad_calibration_201609.txt).
NECHAD_740 = {"wavelength": 740.0, "halfwidth": 6.0, "A": 1517.00, "C": 0.19736, "max_rhow_C_factor": 0.5}
# red water reflectance between which suspended matter goes over from 665 to 740 nm: the limits Dogliotti et al. 2015
# use for turbidity (645 and 859 nm)
MUDDY_RHOW_RED = (0.05, 0.07)

_CHL = {"units": "mg m-3", "standard_name": cf.CHLA_STANDARD_NAME}

#: Broad bands of the LANDVI indices, nm: blue and red are Landsat 8 OLI bands 2 and 4 as USGS gives them
#: (https://www.usgs.gov/faqs/what-are-band-designations-landsat-satellites, and the OLI section of
#: https://www.usgs.gov/landsat-missions/landsat-8). NIR: OLI's band 5 (850-880 nm) is beyond HYPSO's bands, so
#: 775-790 nm, inside both satellites' range and past the oxygen A band.
VI_BANDS = {"blue": (450.0, 510.0), "red": (640.0, 670.0), "nir": (775.0, 790.0)}
#: Minimum share of a band range covered by finite input (otherwise NaN), as hypso-calval's band averages.
MIN_COVERAGE = 0.95


def band_mean(cube: np.ndarray, wavelengths, low: float, high: float, step: float = 0.1,
              min_coverage: float = MIN_COVERAGE) -> np.ndarray:
    """Mean of the cube's spectrum over ``low``-``high`` nm (a boxcar band), the spectrum taken linear between
    band centres. Per pixel over the bands that are finite; NaN where they cover less than ``min_coverage`` of the
    range.

    Raises
    ------
    ValueError
        If the range is not inside the product's bands.
    """
    wavelengths = np.asarray(wavelengths, float)
    order = np.argsort(wavelengths)
    wl = wavelengths[order]
    if low < wl[0] or high > wl[-1]:
        raise ValueError(f"{low:g}-{high:g} nm is outside the product's bands ({wl[0]:.0f}-{wl[-1]:.0f} nm)")
    grid = np.arange(low, high + step / 2, step)
    upper = np.clip(np.searchsorted(wl, grid, side="right"), 1, wl.size - 1)
    t = (grid - wl[upper - 1]) / (wl[upper] - wl[upper - 1])
    weights = np.zeros(wl.size)                              # each band's share of the range
    np.add.at(weights, upper - 1, 1 - t)
    np.add.at(weights, upper, t)
    used = np.flatnonzero(weights)
    x = np.asarray(cube)[..., order[used]].astype(np.float64)
    w = weights[used]
    finite = np.isfinite(x)
    covered = finite @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(finite, x, 0.0) @ w / covered
    return np.where(covered >= min_coverage * weights.sum(), mean, np.nan)


def band_at(cube: np.ndarray, wavelengths, target: float, max_gap: float = 10.0) -> np.ndarray:
    """The cube at ``target`` nm, linearly interpolated between the nearest
    bands below and above it.

    Raises
    ------
    ValueError
        If ``target`` is outside the bands, or no band is within ``max_gap`` nm.
    """
    wavelengths = np.asarray(wavelengths, float)
    order = np.argsort(wavelengths)
    wl = wavelengths[order]
    below = np.searchsorted(wl, target, side="right") - 1
    above = min(below + 1, len(wl) - 1)
    if below < 0 or target > wl[-1]:
        raise ValueError(f"{target} nm is outside the product's bands ({wl[0]:.0f}-{wl[-1]:.0f} nm)")
    lo, hi = wl[below], wl[above]
    if min(abs(target - lo), abs(hi - target)) > max_gap:
        raise ValueError(f"no band within {max_gap} nm of {target} nm")
    weight = (target - lo) / (hi - lo) if hi > lo else 0.0
    return ((1 - weight) * cube[..., order[below]] + weight * cube[..., order[above]]).astype(np.float64)


def chl_oc4(rrs, wavelengths):
    blue = np.fmax(np.fmax(band_at(rrs, wavelengths, 443), band_at(rrs, wavelengths, 490)),
                   band_at(rrs, wavelengths, 510))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log10(blue / band_at(rrs, wavelengths, 560))
    return np.power(10.0, sum(a * x ** i for i, a in enumerate(OC4_OLCI)))


def chl_ci(rrs, wavelengths):
    r443, r555, r670 = (band_at(rrs, wavelengths, w) for w in (443, 555, 670))
    ci = r555 - (r443 + (555.0 - 443.0) / (670.0 - 443.0) * (r670 - r443))
    return np.power(10.0, CI_HU2019[0] + CI_HU2019[1] * ci)


def _oci(rrs, wavelengths):
    oc4, ci = chl_oc4(rrs, wavelengths), chl_ci(rrs, wavelengths)
    t1, t2 = OCI_BLEND
    weight = np.clip((ci - t1) / (t2 - t1), 0.0, 1.0)      # 0 at or below t1, 1 above t2
    chl = weight * oc4 + (1 - weight) * ci
    return {"chlor_a": (chl, {**_CHL, "long_name": "Chlorophyll-a concentration (OCI: CI and OC4 blend)"}),
            "chl_oc4": (oc4, {**_CHL, "long_name": "Chlorophyll-a concentration (OC4, OLCI coefficients)"}),
            "chl_ci": (ci, {**_CHL, "long_name": "Chlorophyll-a concentration (colour index, Hu et al.)"})}


def _oc4(rrs, wavelengths):
    return {"chl_oc4": _oci(rrs, wavelengths)["chl_oc4"]}


def _ci(rrs, wavelengths):
    return {"chl_ci": _oci(rrs, wavelengths)["chl_ci"]}


def _ndci(cube, wavelengths):
    r670, r705 = band_at(cube, wavelengths, 670), band_at(cube, wavelengths, 705)
    with np.errstate(divide="ignore", invalid="ignore"):
        ndci = (r705 - r670) / (r705 + r670)
    a0, a1, a2 = NDCI_MISHRA2012
    return {"chl_ndci": (a0 + a1 * ndci + a2 * ndci ** 2,
                         {**_CHL, "long_name": "Chlorophyll-a concentration (NDCI, Mishra and Mishra 2012; "
                                               "turbid and eutrophic waters only)"}),
            "ndci": (ndci, {"units": "1", "long_name": "Normalized Difference Chlorophyll Index (705, 670 nm)"})}


def _nechad2010(rrs, wavelengths):
    c = NECHAD2010_665
    rhow = np.pi * band_at(rrs, wavelengths, c["wavelength"])
    with np.errstate(divide="ignore", invalid="ignore"):
        spm = c["A"] * rhow / (1.0 - rhow / c["C"])
    spm = np.where(rhow >= c["max_rhow_C_factor"] * c["C"], np.nan, spm)
    return {"spm_nechad2010_665": (spm, {"units": "g m-3", "standard_name": cf.SPM_STANDARD_NAME,
                                         "long_name": "Suspended particulate matter (Nechad et al. 2010, 665 nm)"})}


def _nechad_switching(rrs, wavelengths):
    """Suspended matter from 665 nm, from 740 nm in muddy water where the red no longer responds, and a linear mix in
    between. No value where the band in use is above half its saturation reflectance C."""
    c, wl = NECHAD_740, np.asarray(wavelengths, float)
    near = np.abs(wl - c["wavelength"]) <= c["halfwidth"]
    if not near.any():
        raise ValueError(f"no band within {c['halfwidth']:.0f} nm of {c['wavelength']:.0f} nm")
    red, attrs = _nechad2010(rrs, wl)["spm_nechad2010_665"]
    rhow_red, rhow_nir = np.pi * band_at(rrs, wl, 665), np.pi * np.asarray(rrs[..., near], np.float64).mean(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        nir = c["A"] * rhow_nir / (1.0 - rhow_nir / c["C"])
    nir = np.where((rhow_nir <= 0) | (rhow_nir >= c["max_rhow_C_factor"] * c["C"]), np.nan, nir)
    low, high = MUDDY_RHOW_RED
    weight = np.clip((rhow_red - low) / (high - low), 0.0, 1.0)
    spm = np.where(weight <= 0, red, np.where(weight >= 1, nir, (1 - weight) * red + weight * nir))
    return {"spm_nechad_665_740": (spm, {**attrs, "long_name": "Suspended particulate matter (Nechad et al. 2010, "
                                                               "665 nm, 740 nm in muddy water)"})}


# QAA, ACOLITE's "standard" configuration. aw at 560/665 are Lee's aw555/aw670,
# as in Lee's code and ACOLITE.
QAA_WAVES = (443, 490, 560, 665)
QAA_STANDARD = {"aw": (0.00693, 0.015, 0.0596, 0.439), "bbw": (0.0025, 0.00158, 0.0009, 0.00034),
                "g": (0.08945, 0.1247), "h": (-0.469266027944581, -1.36582826429176, -1.14590292783408),
                "k": (0.39, 1.14), "l": (2.0, 1.2, -0.9), "m": (1.118, 4.373, 0.657, 1.489),
                "v5_below_rrs665": 0.0015}


def qaa(rrs, wavelengths, coef=QAA_STANDARD) -> dict:
    """Lee's QAA (v6, v5 where Rrs665 < 0.0015) at :data:`QAA_WAVES`:
    ``{wave: (a, bbp, Kd)}``, each an array of the spatial shape."""
    big = {w: band_at(rrs, wavelengths, w) for w in QAA_WAVES}
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        small = {w: r / (0.52 + 1.7 * r) for w, r in big.items()}                     # step 0: below-surface rrs
        g0, g1 = coef["g"]
        u = {w: (-g0 + np.sqrt(g0 ** 2 + 4 * g1 * r)) / (2 * g1) for w, r in small.items()}   # step 1
        aw, bbw, h, k, l, m = (coef[n] for n in ("aw", "bbw", "h", "k", "l", "m"))
        # step 2: absorption at the reference wavelength
        chi = np.log10((small[443] + small[490]) / (small[560] + 5 * small[665] * (small[665] / small[490])))
        a_ref = {5: aw[2] + np.power(10.0, h[2] + h[1] * chi + h[0] * chi ** 2),
                 6: aw[3] + k[0] * np.power(big[665] / (big[443] + big[490]), k[1])}
        ref = {5: (560, 555.0, 2), 6: (665, 670.0, 3)}                                 # (band, Lee's wave, index)
        # step 3: bbp at the reference wavelength; step 4: its spectral slope
        bbp_ref = {v: u[ref[v][0]] * a_ref[v] / (1 - u[ref[v][0]]) - bbw[ref[v][2]] for v in (5, 6)}
        slope = l[0] * (1 - l[1] * np.exp(l[2] * small[443] / small[560]))
        use_v5 = big[665] < coef["v5_below_rrs665"]
        out = {}
        for i, w in enumerate(QAA_WAVES):
            per_version = {}
            for v in (5, 6):
                if w == ref[v][0]:
                    a, bbp = a_ref[v], bbp_ref[v]
                else:
                    bbp = bbp_ref[v] * np.power(ref[v][1] / w, slope)                 # step 5
                    a = (1 - u[w]) * (bbw[i] + bbp) / u[w]                             # step 6
                kd = m[0] * a + m[1] * (1 - m[2] * np.exp(-m[3] * a)) * bbp            # Lee et al. 2005, as ACOLITE
                per_version[v] = (a, bbp, kd)
            out[w] = tuple(np.where(use_v5, x5, x6) for x5, x6 in zip(per_version[5], per_version[6]))
    return out


_QAA_REF = "Lee et al. 2002/2009 QAA v5/v6 as implemented in ACOLITE; Kd: Lee et al. 2005"


def _qaa_iop(rrs, wavelengths):
    out = {}
    for w, (a, bbp, kd) in qaa(rrs, wavelengths).items():
        out[f"a_{w}"] = (a, {"units": "m-1", "long_name": f"Total absorption coefficient at {w} nm (QAA)",
                             "standard_name": "volume_absorption_coefficient_of_radiative_flux_in_sea_water"})
        out[f"bbp_{w}"] = (bbp, {"units": "m-1", "long_name": f"Particulate backscattering coefficient at {w} nm "
                                                              "(QAA)"})
        out[f"Kd_{w}"] = (kd, {"units": "m-1", "long_name": f"Diffuse attenuation coefficient of downwelling "
                                                            f"irradiance at {w} nm (QAA, Lee et al. 2005)",
                               "standard_name": "volume_attenuation_coefficient_of_downwelling_radiative_flux_in_sea_water"})
    return out


#: (group, algorithm) -> (function, cube variables it accepts, reference, default for the group)
def _landvi_broadband(rhos, wavelengths):
    blue, red, nir = (band_mean(rhos, wavelengths, *VI_BANDS[b]) for b in ("blue", "red", "nir"))
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = (nir - red) / (nir + red)
        evi = 2.5 * (nir - red) / (nir + 6.0 * red - 7.5 * blue + 1.0)
        savi = 1.5 * (nir - red) / (nir + red + 0.5)
    bands = "blue 450-510, red 640-670, NIR 775-790 nm"
    return {"ndvi": (ndvi, {"units": "1", "long_name": f"Normalized Difference Vegetation Index ({bands})"}),
            "evi": (evi, {"units": "1", "long_name": f"Enhanced Vegetation Index ({bands})"}),
            "savi": (savi, {"units": "1", "long_name": f"Soil Adjusted Vegetation Index, L = 0.5 ({bands})"})}


ALGORITHMS = {
    ("BGC", "oci"): (_oci, ("Rrs",), "NASA OCI: Hu et al. 2012/2019 CI and O'Reilly and Werdell 2019 OC4", True),
    ("BGC", "oc4"): (_oc4, ("Rrs",), "O'Reilly and Werdell 2019 (OLCI OC4)", False),
    ("BGC", "ci"): (_ci, ("Rrs",), "Hu et al. 2012, coefficients Hu et al. 2019", False),
    ("BGC", "ndci"): (_ndci, ("Rrs", "rhos"), "Mishra and Mishra 2012", False),
    ("BGC", "nechad2010"): (_nechad2010, ("Rrs",), "Nechad et al. 2010", False),
    ("BGC", "nechad_switching"): (_nechad_switching, ("Rrs",), "Nechad et al. 2010; switching limits of Dogliotti et "
                                                               "al. 2015", False),
    ("IOP", "qaa"): (_qaa_iop, ("Rrs",), _QAA_REF, True),
    ("LANDVI", "broadband"): (_landvi_broadband, ("rhos",), "NDVI, EVI, SAVI as in Bilal et al. 2019 (Remote Sens. "
                                                           "11, 1344) Eqs. 14-16; blue and red Landsat 8 OLI bands "
                                                           "2 and 4 (USGS), NIR 775-790 nm", True),
}


def default_algorithm(group: str) -> str:
    """The default algorithm of an L2B group."""
    for (g, name), (*_, default) in ALGORITHMS.items():
        if g == group and default:
            return name
    raise ValueError(f"no package algorithm for group {group!r}; available: {sorted({g for g, _ in ALGORITHMS})}")
