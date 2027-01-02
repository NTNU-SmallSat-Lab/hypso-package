"""L1C to L2A: atmospheric correction.

:func:`correct_atmosphere` returns an L2A tree: the method's product cube on
the input's bands, its 2D products and flags, the input's geometry,
``pixel_flags`` and metadata, an ``atmospheric_correction`` global attribute
(used in file names), and an ``l2a_<method>`` provenance step.

Methods:

- "machi" (default): MACHI, Minimal Atmospheric Compensation for Hyperspectral
  Imagers (hypso.ac.machi, vendored from NTNU SmallSat Lab), in-process on the
  L1C cube: one scattering and one transmission spectrum for the whole image,
  fitted so corrected spectra are smooth; surface reflectance ``rhos``.
- "dps": dark pixel subtraction, in-process on the L1C cube; surface
  reflectance ``rhos``.
- "srem": SREM, Simplified and Robust Surface Reflectance Estimation Method
  (hypso.ac.srem; Bilal et al. 2019), in-process on the L1C cube: Rayleigh
  scattering removed per pixel from the sun and view angles, no aerosol, gas
  or ancillary input; surface reflectance ``rhos``. For land.
- "polymer": Polymer in a subprocess (hypso.ac.adapters._polymer_driver),
  from L1B (not ported yet); Polymer's water reflectance divided by pi, Rrs.
  Installation and settings come from the AC
  tool configuration (hypso.ac.config).
- "acolite": ACOLITE in a subprocess (hypso.ac.adapters._acolite_driver),
  from L1B (not ported yet); output="l2w" (Rrs, default) or "l2r" (rhos).
  EARTHDATA credentials (for ancillary data) are read from the
  HYPSO_ACOLITE_EARTHDATA_USERNAME/_PASSWORD environment variables, never
  from the configuration file.
- "ocsmart": OC-SMART (`python OCSMART.py` in its installation directory),
  from L1C; Rrs. OC-SMART reads its paths from a shared OCSMART_Input.txt
  in that directory: the file is written and restored under the same lock
  hypso-processing-pipeline uses (.OCSMART_Input.lock), so concurrent runs
  on one installation wait for each other.

- "toybox": toybox, NTNU's neural correction trained on simulated HYPSO-2
  spectra (and HYPSO-1, its own bundle), in a subprocess (hypso.ac.adapters._toybox_driver), from L1C; Rrs
  with its uncertainty per pixel and band. Experimental.

The product variable is ``Rrs`` or ``rhos`` and gives the quantity field of
the file name (hypso.io.naming: ``L2A.RRS.<method>`` or ``L2A.RHOS.<method>``).

External tools read a file: the input is written (masked if requested,
with metadata/srf added if missing) into `work_dir`, which is a temporary
directory removed afterwards unless given.
"""
import fcntl
import logging
import re
import shutil
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import xarray as xr

from hypso.ac.adapters.base import ACRunError, run_subprocess_driver
from hypso.ac.config import tool_config

from hypso.io.cf import RRS_STANDARD_NAME
from hypso.io.product import PRODUCT_DIMS, SPATIAL_DIMS, UNCERTAINTY_PREFIX, band_label, product_name, write_product
from hypso.io.naming import quantity_token
from hypso.io.provenance import ac_attrs, add_step
from hypso.masks.flags import FLAGS_NAME, apply_flags, decode_flags, encode_flags

logger = logging.getLogger(__name__)

_INPUT_LEVELS = {"machi": ("L1C",), "dps": ("L1C",), "srem": ("L1C",), "ocsmart": ("L1C",), "toybox": ("L1C",),
                 "polymer": ("L1B",), "acolite": ("L1B",)}
#: Tools whose HYPSO readers do not know the levels of format 3.0 (none since the
#: readers of POLYMER's eoread and of ACOLITE read format 3.0 only: their hypso-format-3 branches).
_NOT_PORTED = ()
#: Calibration release a method must be run on (the input's metadata/processing/l1b coefficient_release).
#: OC-SMART's HYPSO band table has the V2 band names, so it always takes V3.1v2spec (V3.1 gains, V2 spectral).
_REQUIRED_RELEASES = {"ocsmart": "V3.1v2spec"}


def _coefficient_release(tree) -> str | None:
    """The calibration release recorded in the product (None if not recorded)."""
    try:
        return tree["metadata/processing/l1b"].attrs.get("coefficient_release")
    except KeyError:
        return None


def _input_cube(tree: xr.DataTree, masked: bool, mask_flags) -> xr.DataArray:
    cube = tree.dataset[product_name(tree)]
    if not masked:
        return cube
    if FLAGS_NAME not in tree.dataset:
        raise ValueError("masked=True but the product has no pixel_flags")
    return apply_flags(cube, tree.dataset[FLAGS_NAME], mask_flags)


def _l2a_tree(tree: xr.DataTree, method: str, variable: str, cube: np.ndarray, parameters: dict,
              ac: dict, variables: dict = None, intermediates: dict = None) -> xr.DataTree:
    root = tree.to_dataset(inherit=False)
    source = root[product_name(tree)]
    out = root.drop_vars([product_name(tree), "wavelength", "radiation_wavelength", "fwhm"])
    out[variable] = xr.DataArray(np.asarray(cube, dtype=np.float32), dims=PRODUCT_DIMS, coords={
        name: ("bands", source[name].values) for name in ("wavelength", "radiation_wavelength", "fwhm")})
    for name, (values, attrs) in (variables or {}).items():
        out[name] = xr.Variable(SPATIAL_DIMS, values, attrs)
    out.attrs["processing_level"] = "L2A"
    out.attrs["atmospheric_correction"] = method
    out.attrs["l2a_quantity"] = quantity_token(variable)
    # the AC tool's version and commit in the global attributes too (also in metadata/processing)
    from hypso.io.provenance import ac_global_attrs
    out.attrs.update(ac_global_attrs(ac))

    result = tree.copy()
    result.dataset = out
    input_source = tree.encoding.get("source")
    result.encoding.pop("source", None)
    add_step(result, f"l2a_{method}", input_file=input_source or f"{tree.attrs['processing_level']} (in memory)",
             parameters=parameters, ac=ac)
    if intermediates:
        # The tool's other per-band outputs: kept out of the L2A's own variables;
        # Product.write writes them as the L2A.AUX file (processing.l2b.split_intermediates).
        from hypso.io.product import INTERMEDIATES_NODE, spatial_dims
        dims = spatial_dims(out)
        result[INTERMEDIATES_NODE] = xr.DataTree(xr.Dataset(
            {name: xr.Variable(dims, data, attrs) for name, (data, attrs) in intermediates.items()}))
    return result


def _dps(tree, masked, mask_flags, statistic="min", percentile=None):
    # hypso.ac.ac_dark_pixel_subtraction's math, with NaN-aware statistics so
    # masked (NaN) pixels are ignored instead of making the whole dark
    # spectrum NaN; identical on unmasked input.
    cube = _input_cube(tree, masked, mask_flags).values
    if statistic == "min":
        dark_spectrum = np.nanmin(cube, axis=(0, 1))
    elif statistic == "percentile":
        percentile = 1 if percentile is None else percentile
        dark_spectrum = np.nanpercentile(cube, percentile, axis=(0, 1))
    else:
        raise ValueError("statistic must be 'min' or 'percentile'")
    # Subtracting the dark spectrum removes the path signal only (no
    # transmittance, glint or sky-reflection correction), so the result is a
    # surface reflectance, rhos (user decision 2026-10-28, reversing the
    # 2026-10-26 one that divided by pi and stored it as Rrs).
    corrected = np.clip(cube - dark_spectrum, 0, None)
    # a band without input would come out 0 (0 minus its darkest value, 0): NaN, as for SREM and ACOLITE
    empty = _bands_without_input(tree)
    corrected[..., empty] = np.nan
    parameters = {"masked": masked, "mask_flags": list(mask_flags) if mask_flags else "all" if masked else "",
                  "statistic": statistic, "dark_spectrum": [float(v) for v in dark_spectrum],
                  "bands_without_input": [int(i) for i in empty]}
    if percentile is not None:
        parameters["percentile"] = percentile
    version, commit, dirty = _hypso_identity()
    return _l2a_tree(tree, "dps", "rhos", corrected, parameters,
                     ac_attrs("dps", version=f"hypso {version}", git_commit=commit, git_dirty=dirty,
                              settings_effective={"statistic": statistic, "percentile": percentile}))


def _srem(tree, masked, mask_flags, surface_pressure=None):
    # Bilal et al. (2019), hypso.ac.srem: the band centres are the calibrated ones (radiation_wavelength), the angles
    # the product's own (indirect or direct georeferencing, whichever the L1C carries as its geometry).
    from hypso.ac import srem
    cube = _input_cube(tree, masked, mask_flags)
    ds = tree.dataset
    missing = [n for n in ("solar_zenith", "sensor_zenith", "relative_azimuth") if n not in ds]
    if missing:
        raise ValueError(f"srem needs the sun and sensor angles; the product has no {', '.join(missing)}")
    if surface_pressure is not None and not np.isscalar(surface_pressure):
        raise ValueError("surface_pressure must be one value in hPa for the whole capture (or None)")
    wavelengths = cube["radiation_wavelength"].values
    corrected = srem.surface_reflectance(cube.values, wavelengths, ds["solar_zenith"].values, ds["sensor_zenith"].values,
                                         ds["relative_azimuth"].values, surface_pressure=surface_pressure)
    # a band with no positive input anywhere (HYPSO-2 below about 400 nm: no calibrated signal) would come out as minus
    # the Rayleigh reflectance over the transmittance: NaN, as for ACOLITE
    empty = _bands_without_input(tree)
    corrected[..., empty] = np.nan
    settings = {"surface_pressure_hpa": surface_pressure, "rayleigh_optical_depth": "Hansen and Travis (1974)",
                "phase_function": "Santer, OLCI Rayleigh-over-land ATBD Eq. 16"}
    parameters = {"masked": masked, "mask_flags": list(mask_flags) if mask_flags else "all" if masked else "",
                  "surface_pressure_hpa": "none (SREM: no pressure term)" if surface_pressure is None
                  else float(surface_pressure),
                  "aerosol": "not corrected (SREM)", "gas_absorption": "not corrected (SREM)",
                  "bands_without_input": [int(i) for i in empty],
                  "reference": "Bilal et al. 2019, Remote Sens. 11, 1344, doi:10.3390/rs11111344",
                  "rayleigh_optical_depth": [float(v) for v in srem.rayleigh_optical_depth(
                      wavelengths, 1.0 if surface_pressure is None else surface_pressure / srem.STANDARD_PRESSURE)]}
    version, commit, dirty = _hypso_identity()
    return _l2a_tree(tree, "srem", "rhos", corrected, parameters,
                     ac_attrs("srem", version=f"hypso {version}", git_commit=commit, git_dirty=dirty,
                              settings_effective=settings))


def _machi(tree, masked, mask_flags, est_min_R=0.05, tol=0.01, approach_rate=1.0, fit_exclude_flags=None,
           fit_subsample=1):
    # MACHI (hypso.ac.machi, vendored unchanged from upstream ebbc3e72): fit one
    # scattering (A) and one transmission (T) spectrum on the image's finite
    # pixels (all of them, as upstream - user decision 2026-10-27 - or without
    # those flagged in fit_exclude_flags), then rhos = (rhot - A) / T for every
    # pixel. The input is reflectance, so MACHI's solar spectrum is ones.
    from hypso.ac import machi
    cube = _input_cube(tree, masked, mask_flags).values
    lines, samples, bands = cube.shape
    pixels = cube.reshape(-1, bands)
    fit = np.isfinite(pixels).all(axis=1)
    if fit_exclude_flags:
        if FLAGS_NAME not in tree.dataset:
            raise ValueError("fit_exclude_flags given but the product has no pixel_flags")
        from hypso.masks.flags import decode_flags
        flags = decode_flags(tree.dataset[FLAGS_NAME])
        unknown = sorted(set(fit_exclude_flags) - set(flags))
        if unknown:
            raise ValueError(f"unknown flags {unknown}; the product has {sorted(flags)}")
        for name in fit_exclude_flags:
            fit &= ~flags[name].values.ravel()
    if fit.sum() < 2:
        raise ValueError("MACHI needs finite pixels to fit; none are left")
    # Bands without signal (all zero: HYPSO's smile correction blanks < 400 nm)
    # make MACHI's update divide by zero and stop at once; fit the others only.
    rows = np.flatnonzero(fit)
    used = np.flatnonzero([np.any(pixels[rows, b] != 0) for b in range(bands)])
    if fit_subsample > 1:
        # Every Nth fit pixel, plus each band's darkest one: MACHI starts A from
        # (and caps it at) the per-band minimum, and a plain subsample misses it
        # (A then shifts by ~1e-3, ~4% of dark water). With the minima kept, a
        # 1-in-16 fit changes rhos by ~7e-5 for 1/12 of the time and 1/4 of the
        # memory (reference capture, REFACTOR_PROGRESS.md ×80).
        darkest = [rows[int(np.argmin(pixels[rows, b]))] for b in used]
        rows = np.union1d(rows[::int(fit_subsample)], darkest)
    t_fit, a_fit, objective = machi.atm_correction(pixels[rows][:, used].astype(np.float64), solar=np.ones(used.size),
                                                   tol=tol, est_min_R=est_min_R, approach_rate=approach_rate)
    T = np.full(bands, np.nan)
    A = np.full(bands, np.nan)
    T[used], A[used] = t_fit, a_fit
    with np.errstate(divide="ignore", invalid="ignore"):
        corrected = np.where(T > 0, (cube - A) / T, np.nan)
    settings = {"est_min_R": est_min_R, "tol": tol, "approach_rate": approach_rate,
                "fit_exclude_flags": list(fit_exclude_flags or []), "fit_subsample": int(fit_subsample)}
    parameters = {**settings, "masked": masked, "mask_flags": list(mask_flags) if mask_flags else "all" if masked else "",
                  "fit_pixels": int(rows.size), "bands_fitted": int(used.size),
                  "bands_without_signal": [int(b) for b in np.setdiff1d(np.arange(bands), used)],
                  "iterations": len(objective) - 1,
                  "objective_final": float(objective[-1])}
    version, commit, dirty = _hypso_identity()
    result = _l2a_tree(tree, "machi", "rhos", corrected, parameters,
                       ac_attrs("machi", version=f"{MACHI_VERSION}, hypso {version}", git_commit=commit,
                                git_dirty=dirty, settings_effective=settings))
    wavelengths = tree.dataset["radiation_wavelength"].values
    result["metadata/machi"] = xr.DataTree(xr.Dataset(
        {"T": ("bands", np.asarray(T, dtype="f8"), {"long_name": "Atmospheric transmission fitted by MACHI",
                                                   "units": "1"}),
         "A": ("bands", np.asarray(A, dtype="f8"), {"long_name": "Atmospheric scattering (path reflectance) "
                                                                 "fitted by MACHI", "units": "1"}),
         "objective": ("iteration", np.asarray(objective, dtype="f8"),
                       {"long_name": "MACHI objective (mean squared spectral derivative) per iteration"})},
        coords={"wavelength": ("bands", np.asarray(wavelengths, dtype="f8"), {"units": "nm"})},
        attrs={"model": "rhos = (rhot - A) / T", "source": MACHI_VERSION}))
    return result


# Vendored MACHI version (hypso/ac/machi.py).
MACHI_VERSION = "MACHI ebbc3e72 (vendored)"


def _band_map(source_wavelengths, tool_wavelengths) -> tuple:
    """(source indices, tool indices): each tool band paired with the
    nearest source band. A tool band whose nearest source band is already
    taken is dropped. Returned as pairs so a dropped band cannot shift the
    ones after it (the removed capture-object adapters assigned the first N
    tool bands, misplacing every band after a dropped one)."""
    source = np.asarray(source_wavelengths, dtype=float)
    seen, source_idx, tool_idx = set(), [], []
    for t, wavelength in enumerate(np.asarray(tool_wavelengths, dtype=float)):
        index = int(np.argmin(np.abs(source - wavelength)))
        if index in seen:
            logger.warning("Duplicate prevented: %s mapped to %s", wavelength, index)
            continue
        seen.add(index)
        source_idx.append(index)
        tool_idx.append(t)
    return np.array(source_idx, dtype=int), np.array(tool_idx, dtype=int)


def _onto_bands(tree, tool_cube, tool_wavelengths) -> tuple:
    """The tool's (y, x, n) cube on the input product's bands (NaN where it
    has none), and how many bands it filled."""
    source_idx, tool_idx = _band_map(tree.dataset["radiation_wavelength"].values, tool_wavelengths)
    cube = np.full(tree.dataset[product_name(tree)].shape, np.nan, dtype=np.float32)
    cube[:, :, source_idx] = np.asarray(tool_cube)[:, :, tool_idx]
    return cube, int(len(source_idx))


def _tool_variables(path, keep, renames: dict = None, overrides: dict = None, shape=None) -> dict:
    """{name: (2D array, attrs)} for an AC tool's 2D output variables for
    which keep(name) is true, read with their own dtype (flags stay
    integer; masked float values become NaN), renamed per `renames`, with
    attributes made CF-valid (io.cf.tool_variable_attrs) and `overrides`
    applied. Variables of another shape than `shape` are skipped."""
    import netCDF4
    from hypso.io import cf
    out = {}
    with netCDF4.Dataset(path) as f:
        for name, var in f.variables.items():
            if var.ndim != 2 or not keep(name):
                continue
            data = var[:]
            data = (np.ma.filled(np.ma.asarray(data, dtype=np.float32), np.nan) if var.dtype.kind == "f"
                    else np.ma.getdata(data))
            if shape is not None and data.shape != tuple(shape):
                logger.warning("Skipping %s from %s: shape %s, product is %s", name, Path(path).name, data.shape, shape)
                continue
            attrs = cf.tool_variable_attrs({k: var.getncattr(k) for k in var.ncattrs()})
            attrs["source_variable"] = name
            new_name = (renames or {}).get(name, name)
            attrs.update((overrides or {}).get(new_name, {}))
            out[new_name] = (data, attrs)
    return out


def _git_identity(path) -> tuple:
    """(commit, dirty) of the git checkout holding ``path``: ("", None) when it is not one (e.g. a release
    install); dirty is True when tracked files have uncommitted changes, None when git cannot tell."""
    if not path:
        return "", None
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10)
        if out.returncode != 0 or not out.stdout.strip():
            return "", None
        status = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "", None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return out.stdout.strip(), dirty


def _git_commit(path) -> str:
    return _git_identity(path)[0]


def _hypso_identity() -> tuple:
    """(version, commit, dirty) of the hypso package itself, for the methods that run inside it (MACHI, DPS)."""
    from hypso.versioning import package_info
    info = package_info("hypso")
    return info["version"], info["git_commit"] or "", info["git_dirty"]


def _stage_input(tree: xr.DataTree, masked: bool, mask_flags, work_dir: Path, add_srfs: bool = True,
                 name: str = None) -> Path:
    """Write the tool's input file into work_dir (named `name`, default the
    product's own file name)."""
    from hypso.api import Product
    from hypso.processing.toa import srf_node

    staged = tree.copy()
    if masked:
        root = staged.to_dataset(inherit=False)
        root[product_name(tree)] = _input_cube(tree, masked, mask_flags)
        staged.dataset = root
    has_srfs = ("metadata" in staged.children and "srf" in staged["metadata"].children
                and any(name.startswith("Band_") for name in staged["metadata/srf"].dataset.data_vars))
    if add_srfs and not has_srfs:
        # Polymer reads per-band SRFs from metadata/srf (its srf_getter); an
        # L1B has none.
        staged["metadata/srf"] = xr.DataTree(srf_node(staged))
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / (name or Product(staged).filename())
    # Lossless: AC amplifies input errors about tenfold in Rrs (×71).
    write_product(staged, path, significant_bits=None)
    return path


# Polymer's flag bits (polymer/common.py: L2FLAGS and L2FLAGS_POLYMER). Its
# output's own flag_meanings attribute lists only the first three.
POLYMER_FLAGS = {"LAND": 1, "CLOUD_BASE": 2, "L1_INVALID": 4, "OUT_OF_BOUNDS": 16, "EXCEPTION": 32,
                 "THICK_AEROSOL": 64, "HIGH_AIR_MASS": 128, "EXTERNAL_MASK": 512, "CASE2": 1024,
                 "INCONSISTENCY": 2048, "ANOMALY_RWMOD_BLUE": 4096}


def _polymer_variables(path, shape) -> dict:
    """Polymer's 2D outputs: chla (10**logchl, user decision 2026-10-26),
    logfb, SPM, Rgli, Rnir and its flags (polymer_flags, with Polymer's full
    flag table)."""
    from hypso.io import cf
    variables = _tool_variables(path, keep=lambda n: n not in ("latitude", "longitude") and not n.startswith("rho_w"),
                                renames={"flags": "polymer_flags"}, shape=shape)
    if "logchl" in variables:
        logchl, attrs = variables.pop("logchl")
        variables["chla"] = (np.power(10.0, logchl).astype(np.float32),
                             {"units": "mg m-3", "long_name": "Chlorophyll-a concentration (Polymer, 10**logchl)",
                              "standard_name": cf.CHLA_STANDARD_NAME, "source_variable": "logchl"})
    descriptions = {"logfb": ("1", "log10 of the particle backscattering factor (Polymer)"),
                    "SPM": (None, "Suspended particulate matter (Polymer)"),
                    "Rgli": ("1", "Sun glint reflectance (Polymer)"),
                    "Rnir": ("1", "Reflectance at the NIR band used for aerosol correction (Polymer)")}
    for name, (units, long_name) in descriptions.items():
        if name in variables:
            data, attrs = variables[name]
            attrs.setdefault("long_name", long_name)
            if units:
                attrs.setdefault("units", units)
    if "polymer_flags" in variables:
        data, attrs = variables["polymer_flags"]
        attrs.update(long_name="Polymer flags", flag_masks=np.array(list(POLYMER_FLAGS.values()), dtype=data.dtype),
                     flag_meanings=" ".join(POLYMER_FLAGS))
    return variables


def _polymer(tree, masked, mask_flags, work_dir, config=None, **options):
    from hypso.ac.polymer_output import read_polymer_reflectance

    cfg = tool_config("polymer", config, options)
    version = cfg.get("version", "v2")
    input_file = _stage_input(tree, masked, mask_flags, work_dir)
    output_dir = work_dir / "polymer"
    output_dir.mkdir(parents=True, exist_ok=True)
    driver_config = {
        "polymer_base_path": cfg.get("base_path"),
        "polymer_path": cfg.get("polymer_path"),
        "eoread_path": cfg.get("eoread_path"),
        "eotools_path": cfg.get("eotools_path"),
        "core_path": cfg.get("core_path"),
        "polymer_l1_input_nc_file": str(input_file),
        "polymer_output_dir": str(output_dir),
        "if_exists": "overwrite",
        "srf_nc_path": "",   # SRFs are read from the input file's metadata/srf
        "polymer_version": version,
        "optional_output_datasets": list(cfg.get("optional_outputs", ["SPM"])),
        "polymer_settings": cfg.get("settings") or {},
        "ancillary_source": cfg.get("ancillary_source", "nasa"),
        "era5_allow_preliminary": cfg.get("era5_allow_preliminary", True),
    }
    # Polymer finds its static data and meteo files from environment variables (polymer/params.py):
    # without them it looks in the folder it is started from.
    data_env = {}
    if cfg.get("auxdata_path"):
        data_env.update(DIR_POLYMER_AUXDATA=str(cfg["auxdata_path"]), DIR_DATA=str(cfg["auxdata_path"]))
    if cfg.get("ancillary_path"):
        Path(cfg["ancillary_path"]).mkdir(parents=True, exist_ok=True)
        # DIR_POLYMER_ANCILLARY for Polymer's own readers, DIR_ANCILLARY for eoread's NASA and ERA5 ones
        data_env.update(DIR_POLYMER_ANCILLARY=str(cfg["ancillary_path"]), DIR_ANCILLARY=str(cfg["ancillary_path"]))
    result = run_subprocess_driver(python_path=cfg.get("python") or sys.executable,
                                   driver_module="hypso.ac.adapters._polymer_driver",
                                   config=driver_config, tool_name="polymer", extra_env=data_env or None)
    output_file = Path(result["output_file"])
    tool_cube, tool_wavelengths = read_polymer_reflectance(output_file)
    cube, n_bands = _onto_bands(tree, tool_cube, tool_wavelengths)
    variables = _polymer_variables(output_file, tree.dataset[product_name(tree)].shape[:2])

    settings = {k: driver_config[k] for k in ("polymer_version", "optional_output_datasets", "polymer_settings",
                                              "ancillary_source", "era5_allow_preliminary")}
    settings.update({k: str(cfg[k]) for k in ("auxdata_path", "ancillary_path") if cfg.get(k)})
    parameters = {"masked": masked, "mask_flags": list(mask_flags) if mask_flags else "all" if masked else "",
                  "input_level": tree.attrs["processing_level"], "bands_returned": n_bands,
                  "output_file": output_file.name}
    # Polymer returns water-leaving reflectance rho_w = pi Rrs; stored as Rrs
    # (sr-1) like the other water products (user decision 2026-10-28).
    cube = cube / np.pi
    parameters["converted"] = "Rrs = rho_w / pi"
    commit, dirty = _git_identity(cfg.get("polymer_path") or cfg.get("base_path"))
    components = {}                         # each part with its own checkout: eoread holds the HYPSO reader
    for part in ("eoread", "eotools", "core"):
        if cfg.get(f"{part}_path"):
            components[part] = _git_identity(cfg.get(f"{part}_path"))
    ac = ac_attrs("polymer", version=version, git_commit=commit, git_dirty=dirty, components=components,
                  install_path=cfg.get("base_path"), settings_effective=settings,
                  settings_user={**(options.get("settings") or {}), **{k: v for k, v in options.items() if k != "settings"}})
    # POLYMER stops without ancillary data (eoread's Ancillary_NASA asserts a product was found): no defaults to flag
    ac["ac_ancillary"] = ("ERA5 (POLYMER)" if driver_config["ancillary_source"] == "era5" else "NASA GMAO (POLYMER)") \
        + "; POLYMER stops without ancillary data"
    return _l2a_tree(tree, "polymer", "Rrs", cube, parameters, ac, variables)


# hypso.ac.adapters.acolite.ACOLITEAdapter's settings, applied over the
# sensor defaults and the configuration's settings_file.
ACOLITE_SETTINGS = {
    "polygon": None, "rgb_rhot": True, "rgb_rhos": True,
    "map_l2w": False,  # produces blank .pngs
    "l2w_mask": False, "l2w_mask_threshold": 0.2,
    "l2w_parameters": ["Rrs_*", "spm_nechad2010", "spm_nechad2016", "chl_re_mishra", "chl_oc2", "chl_oc3",
                       "chl_re_moses3b", "chl_re_moses3b740", "fai", "fai_rhot", "fait", "ndci"],
}
_ACOLITE_OUTPUTS = {"l2w": ("L2W", "Rrs"), "l2r": ("L2R", "rhos")}


def _acolite_version(path) -> str:
    # ACOLITE's own rule (acolite/__init__.py): config/config.txt's
    # `version`, otherwise it is a git clone.
    config_txt = Path(path or "", "config", "config.txt")
    if config_txt.is_file():
        for line in config_txt.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "version" and value.strip():
                return value.strip()
    return "git checkout"


def _acolite(tree, masked, mask_flags, work_dir, config=None, output="l2w", reuse_output=False, **options):
    from hypso.ac import load_acolite_l2r_nc, load_acolite_l2w_nc

    if output not in _ACOLITE_OUTPUTS:
        raise ValueError(f"output must be one of {sorted(_ACOLITE_OUTPUTS)}, got {output!r}")
    suffix, variable = _ACOLITE_OUTPUTS[output]
    cfg = tool_config("acolite", config, options)
    output_dir = work_dir / "acolite"
    existing = sorted(output_dir.glob(f"*_{suffix}.nc")) if output_dir.is_dir() else []
    sensor = str(tree.attrs.get("sat_id", "")).replace("-", "").upper()     # HYPSO-2 -> HYPSO2
    settings = {**ACOLITE_SETTINGS, **(cfg.get("settings") or {})}

    effective = None   # the settings ACOLITE reports it used (None when reusing an earlier run)
    if reuse_output and existing:
        logger.info("Reusing ACOLITE output %s", existing[-1])
    else:
        input_file = _stage_input(tree, masked, mask_flags, work_dir, add_srfs=False)
        if output_dir.is_dir():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True)
        result = run_subprocess_driver(
            python_path=cfg.get("python") or sys.executable, driver_module="hypso.ac.adapters._acolite_driver",
            config={"acolite_path": cfg.get("path"), "sensor": sensor, "settings_file": cfg.get("settings_file"),
                    "settings_overrides": {**settings, "inputfile": str(input_file), "output": str(output_dir)}},
            tool_name="acolite")
        existing = sorted(output_dir.glob(f"*_{suffix}.nc"))
        effective = result.get("settings")
    if len(existing) != 1:
        raise RuntimeError(f"expected one ACOLITE *_{suffix}.nc in {output_dir}, found {len(existing)}")
    l2r = existing if suffix == "L2R" else sorted(output_dir.glob("*_L2R.nc"))
    ancillary = acolite_ancillary_label(l2r[0]) if l2r else "unknown: no ACOLITE L2R to read it from"
    if ancillary.startswith("none"):
        logger.warning("ACOLITE used its default ozone and water vapour: %s", ancillary)

    data = (load_acolite_l2w_nc if output == "l2w" else load_acolite_l2r_nc)(existing[0])[variable]
    cube, n_bands = _onto_bands(tree, data.values, data["band"].values)
    # ACOLITE corrects a band with no input too and returns minus its path reflectance (Rrs about -0.12 to -0.15
    # below 405 nm, 2026-12-28); POLYMER and OC-SMART return NaN there.
    empty = _bands_without_input(tree)
    cube[..., empty] = np.nan
    # L2W carries ACOLITE's water products (chlorophyll, SPM, NDCI, ... - the
    # set depends on l2w_parameters) and l2_flags.
    variables = {}
    if output == "l2w":
        variables = _tool_variables(existing[0], keep=lambda n: n not in ("lat", "lon") and not n.startswith("Rrs"),
                                    renames={"l2_flags": "acolite_l2_flags"},
                                    overrides={"acolite_l2_flags": {"long_name": "ACOLITE L2W flags (l2_flags)"}},
                                    shape=tree.dataset[product_name(tree)].shape[:2])

    parameters = {"masked": masked, "mask_flags": list(mask_flags) if mask_flags else "all" if masked else "",
                  "input_level": tree.attrs["processing_level"], "output": output, "output_file": existing[0].name,
                  "bands_returned": n_bands, "reused_output": bool(reuse_output and existing),
                  "bands_without_input": [int(i) for i in empty]}
    settings_file = cfg.get("settings_file")
    commit, dirty = _git_identity(cfg.get("path"))
    ac = ac_attrs("acolite", version=_acolite_version(cfg.get("path")), git_commit=commit, git_dirty=dirty,
                  install_path=cfg.get("path"),
                  settings_effective=effective if effective is not None else
                  {"sensor": sensor, "settings_file": Path(settings_file).name if settings_file else "", **settings,
                   "note": "reused an earlier run's output; requested settings, not ACOLITE's report"},
                  settings_user={**(options.get("settings") or {}),
                                 **{k: v for k, v in options.items() if k != "settings"}})
    ac["ac_ancillary"] = ancillary
    return _l2a_tree(tree, f"acolite_{output}", variable, cube, parameters, ac, variables)


def _bands_without_input(tree) -> np.ndarray:
    """Indices of the bands whose input has no positive value anywhere: those the radiometric matrix leaves at zero and
    those the L1B zeroes (hypso.processing.calibrate.uncalibrated_bands)."""
    values = tree.dataset[product_name(tree)].values
    with np.errstate(invalid="ignore"):
        return np.flatnonzero(~(values > 0).any(axis=(0, 1)))


def acolite_ancillary_label(l2r) -> str:
    """``ac_ancillary`` of an ACOLITE run, from its L2R's global attributes (the values ACOLITE used: uoz, uwv,
    pressure, wind). ACOLITE does not fail without ancillary data: it uses its defaults (uoz_default 0.3 cm-atm,
    uwv_default 1.5 g cm-2) and keeps ``ancillary_type`` as asked, so equal values are the sign (2026-12-15: 269 of 355
    library L2Rs, Earthdata login not found)."""
    import netCDF4
    with netCDF4.Dataset(l2r) as f:
        a = {k: getattr(f, k, None) for k in ("uoz", "uwv", "pressure", "wind", "uoz_default", "uwv_default")}
    try:
        v = {k: float(x) for k, x in a.items() if x is not None}
    except (TypeError, ValueError):
        return "unknown: unreadable values in the ACOLITE L2R"
    if "uoz" not in v or "uwv" not in v:
        return "unknown: no ozone or water vapour in the ACOLITE L2R"
    values = (f"ozone {v['uoz']:.3f} cm-atm, water vapour {v['uwv']:.2f} g cm-2"
              + (f", pressure {v['pressure']:.1f} hPa" if "pressure" in v else "") + (f", wind {v['wind']:.1f} m s-1" if "wind" in v else ""))
    if v["uoz"] == v.get("uoz_default", 0.3) and v["uwv"] == v.get("uwv_default", 1.5):
        return f"none: ACOLITE defaults; {values}"
    return f"GMAO (ACOLITE); {values}"


# OC-SMART's sensor autodetection (src/sensorinfo.py) recognises HYPSO input
# files by their name prefix. Installations from the CameronLP/OC-SMART fork's
# hypso-refactor branch have one sensor per satellite (HYPSO1_HSI, HYPSO2_HSI;
# HYPSO-1 is a placeholder there, skipped until it has auxdata) and ship
# auxdata/sensorinfo/HYPSO<n>_HSI.txt; older installations (v2.6.3) have the
# single sensor HYPSO_HSI.
OCSMART_LEGACY_PREFIX = "HYPSO_HSI"


def _ocsmart_prefix(install_dir, tree) -> str:
    sensorinfo = Path(install_dir) / "auxdata" / "sensorinfo"
    if not any(sensorinfo.glob("HYPSO[0-9]_HSI.txt")):
        return OCSMART_LEGACY_PREFIX
    return str(tree.attrs.get("sat_id", "")).replace("-", "").upper() + "_HSI"     # HYPSO-2 -> HYPSO2_HSI


# OC-SMART output variables that repeat the input's geometry.
_OCSMART_GEOMETRY = {"Latitude", "Longitude", "Relative_azimuth", "Sensor_zenith", "Solar_zenith"}


def _ocsmart_version(install_dir) -> str:
    # Release installations are named like OCSMART_Linux_v2.6.3; a git checkout
    # (e.g. the CameronLP/OC-SMART fork) is identified by its branch, with the
    # commit recorded separately (ac_git_commit).
    match = re.search(r"v\d+(\.\d+)+", Path(install_dir).name)
    if match:
        return match.group(0)
    try:
        out = subprocess.run(["git", "-C", str(install_dir), "rev-parse", "--abbrev-ref", "HEAD"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"git:{out.stdout.strip()}" if out.returncode == 0 and out.stdout.strip() else "unknown"


@contextmanager
def _ocsmart_lock(install_dir):
    # Same lock file as hypso-processing-pipeline's ocsmart_config_lock.
    lock_path = Path(install_dir) / ".OCSMART_Input.lock"
    with open(lock_path, "a") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.info("Waiting for another OC-SMART run to release %s", lock_path)
            fcntl.flock(lock_file, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file, fcntl.LOCK_UN)


def _ocsmart_flags(tree: xr.DataTree, masked: bool, mask_flags) -> xr.DataTree:
    """The tree OC-SMART's input is staged from: with masked input, pixel_flags
    reduced to the flags applied (OC-SMART's HYPSO reader treats any set flag as
    not water); with unmasked input, no pixel_flags at all."""
    if FLAGS_NAME not in tree.dataset:
        return tree
    staged = tree.copy()
    root = staged.to_dataset(inherit=False)
    if not masked:
        root = root.drop_vars(FLAGS_NAME)
    elif mask_flags:
        flags = root[FLAGS_NAME]
        decoded = decode_flags(flags)
        missing = sorted(set(mask_flags) - set(decoded))
        if missing:
            raise KeyError(f"unknown flags {missing}; available: {sorted(decoded)}")
        root[FLAGS_NAME] = encode_flags({name: decoded[name].values for name in decoded if name in mask_flags},
                                        dims=flags.dims)
    staged.dataset = root
    return staged


def _ocsmart(tree, masked, mask_flags, work_dir, config=None, **options):
    from hypso.api import Product
    from hypso.ac import load_ocsmart_h5

    cfg = tool_config("ocsmart", config, options)
    install_dir = Path(cfg["dir"]).absolute()
    if "." in str(work_dir.absolute()):
        # OCSMART.py replaces every "." in its configured path values with its
        # own directory, so these paths must not contain one.
        raise ValueError(f"OC-SMART cannot use a work_dir whose path contains '.': {work_dir.absolute()}")
    l2_prod = cfg.get("l2_prod", OCSMART_L2_PROD)
    solz_limit, senz_limit = cfg.get("solz_limit", 70.0), cfg.get("senz_limit", 70.0)

    capture_id = _capture_id(tree)
    staging_dir = work_dir.absolute() / "ocsmart_staging" / "l1b"
    output_dir = work_dir.absolute() / "ocsmart"
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = _ocsmart_prefix(install_dir, tree)
    # The fork's HYPSO reader takes its land/water mask from the input's pixel_flags: with a land
    # flag, water is every pixel with no flag set (so lakes are water); otherwise OC-SMART's own
    # ocean mask (lakes are land). So masked input carries only the chosen flags, and unmasked input
    # none (OC-SMART's own mask, as for v2.6.3, which ignores pixel_flags).
    _stage_input(_ocsmart_flags(tree, masked, mask_flags), masked, mask_flags, staging_dir, add_srfs=False,
                 name=f"{prefix}_{capture_id}-l1c.nc")
    output_file = output_dir / f"{prefix}_{capture_id}-l1c_L2_OCSMART.h5"

    input_txt = install_dir / "OCSMART_Input.txt"
    lines = []
    with _ocsmart_lock(install_dir):
        original = input_txt.read_text() if input_txt.is_file() else None
        try:
            input_txt.write_text(f"l1b_path = {staging_dir}/\nl2_path = {output_dir}/\nl2_prod = {l2_prod}\n"
                                 f"solz_limit = {solz_limit}\nsenz_limit = {senz_limit}\n")
            process = subprocess.Popen([str(cfg.get("python") or "python3"), "OCSMART.py"], cwd=install_dir,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in process.stdout:
                logger.info("OC-SMART: %s", line.rstrip())
                lines.append(line)
            returncode = process.wait()
        finally:
            if original is not None:
                input_txt.write_text(original)
    if returncode != 0:
        raise ACRunError(tool="ocsmart", returncode=returncode, stdout="".join(lines), stderr="")
    if not output_file.is_file():
        raise ACRunError(tool="ocsmart", returncode=0, stdout="".join(lines), stderr="",
                         error_type="FileNotFoundError",
                         message=f"no OC-SMART output at {output_file} after a zero-exit run - it likely did not "
                                 f"recognise the sensor from the staged file name; see its output above")

    raw = load_ocsmart_h5(output_file)
    rrs = raw.pop("Rrs")
    cube, n_bands = _onto_bands(tree, rrs.values, rrs["band"].values)
    shape = tree.dataset[product_name(tree)].shape[:2]
    # per-band geophysical products (IOPs, AOD) become product variables (-> L2B.IOP; aod stays in the L2A);
    # the other per-band groups are the correction's intermediates (-> L2A.AUX)
    band_products = _ocsmart_band_variables({g: raw.pop(g) for g in list(raw) if g in _OCSMART_PRODUCTS},
                                            shape, _OCSMART_PRODUCTS)
    intermediates = _ocsmart_band_variables(raw, shape, _OCSMART_INTERMEDIATES)
    del raw
    # OC-SMART writes no attributes; units/names per its documentation.
    from hypso.io import cf
    chl = {"units": "mg m-3", "standard_name": cf.CHLA_STANDARD_NAME}
    variables = _tool_variables(
        output_file, keep=lambda n: n not in _OCSMART_GEOMETRY,
        renames={"L2_flags": "ocsmart_l2_flags", "chlor_a(oci)": "chlor_a_oci", "chlor_a(yoc)": "chlor_a_yoc",
                 "tsm(yoc)": "tsm_yoc"},
        overrides={"ocsmart_l2_flags": {"long_name": "OC-SMART L2 flags (L2_flags)"},
                   "chlor_a_oci": {**chl, "long_name": "Chlorophyll-a concentration, OCI algorithm (OC-SMART)"},
                   "chlor_a_yoc": {**chl, "long_name": "Chlorophyll-a concentration, YOC algorithm (OC-SMART)"},
                   "tsm_yoc": {"units": "g m-3", "standard_name": cf.SPM_STANDARD_NAME,
                               "long_name": "Total suspended matter, YOC algorithm (OC-SMART)"}},
        shape=shape)
    variables.update(band_products)

    parameters = {"masked": masked, "mask_flags": list(mask_flags) if mask_flags else "all" if masked else "",
                  "input_level": "L1C", "bands_returned": n_bands, "output_file": output_file.name}
    settings = {"l2_prod": l2_prod, "solz_limit": solz_limit, "senz_limit": senz_limit}
    ancillary = ocsmart_ancillary_label(lines, Path(install_dir) / "anc")
    commit, dirty = _git_identity(install_dir)
    ac = ac_attrs("ocsmart", version=_ocsmart_version(install_dir), git_commit=commit, git_dirty=dirty,
                  install_path=install_dir,
                  settings_effective=settings, settings_user=options)
    ac["ac_ancillary"] = ancillary
    return _l2a_tree(tree, "ocsmart", "Rrs", cube, parameters, ac, variables, intermediates=intermediates)


_GMAO_NAMES = {"MERRA2": "GMAO MERRA-2", "IT": "GMAO GEOS-IT (near real time)", "FP": "GMAO FP (near real time)"}


def ocsmart_ancillary_label(lines, anc_dir) -> str:
    """``ac_ancillary`` of an OC-SMART run: the GMAO files its output names that are in its ``anc`` folder (with
    metsource MERRA2, OC-SMART reads MERRA-2, else GEOS-IT NRT, and stops when neither is there; ozone climatology only
    in its older NCEP branch, said in its output)."""
    import re
    names = sorted(set(re.findall(r"GMAO_(?:MERRA2|IT|FP)\.\d{8}T\d{6}\.MET(?:\.NRT)?\.nc", "".join(lines))))
    used = [n for n in names if (Path(anc_dir) / n).is_file()]
    sources = sorted({_GMAO_NAMES[n.split(".")[0].split("_", 1)[1]] for n in used})
    climatology = any("using climatology ozone" in line for line in lines)
    if not sources:
        return "unknown: no GMAO file named in OC-SMART's output" + ("; ozone climatology" if climatology else "")
    return " + ".join(sources) + " (OC-SMART)" + ("; ozone climatology" if climatology else "")


#: OC-SMART's default l2_prod here: Rrs and AOD (L2A.RRS), its chlorophyll and TSM (L2B.BGC),
#: its IOPs (L2B.IOP), and the correction's per-band intermediates (L2A.AUX).
OCSMART_L2_PROD = "Lt,Lr,Lrc,rrs,chl,tsm,aod,aph,adg,bbp,at,bt,tg_sol,tg_sen,Lwp"

# OC-SMART's per-band outputs other than Rrs (its l2_prod). For HYPSO its input is
# rhot cos(solar zenith) / pi, i.e. radiance divided by the extraterrestrial
# solar irradiance F0 (checked: Lt equals it, 2026-11-04), so its radiances are
# normalised (sr-1). Group -> (variable prefix, long name, units); a group not
# listed keeps OC-SMART's name and gets no units.
_OCSMART_INTERMEDIATES = {
    "Lt": ("Lt", "Top-of-atmosphere radiance divided by F0", "sr-1"),
    "Lr": ("Lr", "Rayleigh radiance divided by F0", "sr-1"),
    "Lrc": ("Lrc", "Rayleigh-corrected radiance divided by F0 (Lt/(tg_sol tg_sen) - whitecaps - Lr)", "sr-1"),
    # OC-SMART's "Lwp" is its whitecap radiance (l1b_wcaps in OCSMART.py), not water-leaving radiance
    "Lwp": ("Lwp", "Whitecap radiance divided by F0", "sr-1"),
    "tg_sol": ("tg_sol", "Gas transmittance, sun to surface", "1"),
    "tg_sen": ("tg_sen", "Gas transmittance, surface to sensor", "1"),
}
# Its geophysical per-band products (OC-SMART user guide 3.6.1), named as NASA's OC IOP products.
_OCSMART_PRODUCTS = {
    "AOD": ("aod", "Aerosol optical depth", "1"),
    "aph": ("aph", "Absorption by phytoplankton", "m-1"),
    "adg": ("adg", "Absorption by detritus and gelbstoff (CDOM)", "m-1"),
    "bbp": ("bbp", "Backscattering by particulates", "m-1"),
    "at": ("apg", "Absorption by particulates and CDOM (water excluded)", "m-1"),
    "bt": ("bp", "Scattering by particulates", "m-1"),
}


def _ocsmart_band_variables(raw: dict, shape, table: dict) -> dict:
    """{name: (2D float32, attrs)}, one per band of each per-band group in an
    OC-SMART output: ``Lt_434``, ``aph_441``, ... (names and units from
    ``table``, {group: (prefix, long name, units)})."""
    out = {}
    for group, data in raw.items():
        if data.ndim != 3:
            continue
        if data.shape[:2] != tuple(shape):
            logger.warning("Skipping OC-SMART %s: shape %s, product is %s", group, data.shape[:2], shape)
            continue
        prefix, long_name, units = table.get(group, (group, f"OC-SMART {group}", None))
        for j, nm in enumerate(data["band"].values):
            attrs = {"long_name": f"{long_name} ({int(nm)} nm, OC-SMART)", "wavelength": float(nm),
                     "wavelength_units": "nanometers", "source_variable": f"{group}/{group}_{int(nm)}nm"}
            if units:
                attrs["units"] = units
            out[f"{prefix}_{int(nm)}"] = (np.asarray(data.values[:, :, j], dtype=np.float32), attrs)
    return out


def _capture_id(tree: xr.DataTree) -> str:
    """{target}_{YYYY-MM-DDTHH-MM-SSZ}, the capture directory name."""
    from datetime import datetime
    from hypso.io.naming import product_name as make_name
    from .capture import acquisition_time
    time = datetime.fromisoformat(acquisition_time(tree.attrs))
    return make_name(tree.attrs.get("sat_id"), time, tree.attrs.get("location_description"), "L1C").capture_id


#: toybox's model bundle per satellite (sat_id without the dash, lower case) unless the configuration or the call names
#: another: one bundle (id or path) for every satellite, or such a mapping. Its reader checks the satellite, calibration
#: release and SRFs against the bundle, so _REQUIRED_RELEASES has no entry. HYPSO-1 (2026-12-28) needs toybox-ac from
#: its main after PR #47: the HYPSO-2 mask networks run on HYPSO-1 by transfer, and the reader of older HYPSO-1 L1C.
#: Both trained with the haze coupling table and the off-nadir water term (Rrs for a nadir view at the scene's sun); HYPSO-2
#: until 2026-12-28: toybox-hypso2-v31-202611-ssa-aw (Rrs as seen).
TOYBOX_BUNDLES = {"hypso2": "toybox-hypso2-v31-202612-ssa-aw-haze-brdf", "hypso1": "toybox-hypso1-v31-202612-ssa-aw-haze-brdf"}
TOYBOX_BUNDLE = TOYBOX_BUNDLES["hypso2"]
#: toybox's author and how to cite it (its README and CITATION.cff, toybox-ac PR #44), in every toybox file's global
#: attributes (ac_author, ac_reference).
TOYBOX_AUTHOR = "Cameron Louis Penne"
TOYBOX_REFERENCE = ("Penne, C. L. (2026). Toybox: atmospheric correction for HYPSO-2 by neural networks trained on radiative "
                    "transfer simulations [Computer software, not published]. NTNU SmallSat Lab, Norwegian University of "
                    "Science and Technology.")
#: toybox_flags bits: toybox's ood_flag, with its fill value 255 turned into a bit of its own.
TOYBOX_FLAGS = {"rho_rc_residual": 1, "mahalanobis": 2, "geometry": 4, "glint_risk": 8, "land": 16, "cloud": 32,
                "aot_out_of_range": 64, "not_processed": 128, "muddy_chlorophyll_unreliable": 256, "glint_high": 512}
#: Wang and Bailey's (2001) high glint limit on L_GN (sr-1), when toybox's glint_lgn does not carry its own max_lgn.
TOYBOX_MAX_LGN = 0.005
#: toybox's two mask networks (clouds, shadow, snow; land, water, glint), run with the correction unless masks=False.
TOYBOX_MASKS = ("hypso2-cloudmask-202612", "hypso2-surfacemask-202612")
#: The package's algorithms applied to toybox's Rrs; their variables go into L2B.BGC.toybox and L2B.IOP.toybox.
TOYBOX_PRODUCTS = (("BGC", "oci"), ("BGC", "ndci"), ("BGC", "nechad2010"), ("BGC", "nechad_switching"), ("IOP", "qaa"))


def _toybox_output(path, tree) -> tuple:
    """(Rrs cube, wavelengths, L2A variables, L2A.AUX variables) of a toybox L2 file. The total uncertainty of each
    Rrs band goes next to it into the L2A (``unc_Rrs_443`` for ``Rrs_443``), its two parts into the L2A.AUX."""
    import netCDF4
    table = {"aot550": ("aot550", "Aerosol optical thickness at 550 nm (toybox)"),
             "aot550_log10_sigma_aleatoric": ("aot550_log10_sigma_aleatoric",
                                              "1-sigma aleatoric uncertainty of log10(aot550) (toybox)"),
             "aot550_log10_sigma_epistemic": ("aot550_log10_sigma_epistemic",
                                              "1-sigma epistemic uncertainty of log10(aot550) (toybox)")}
    shape = tree.dataset[product_name(tree)].shape[:2]
    with netCDF4.Dataset(path) as f:
        values = lambda n: np.ma.filled(np.ma.asarray(f[n][:], dtype=np.float32), np.nan)
        rrs, wavelengths = values("Rrs"), np.asarray(f["wavelength"][:], dtype=float)
        if rrs.shape[:2] != tuple(shape):
            raise ValueError(f"toybox returned {rrs.shape[:2]} pixels, the product has {tuple(shape)}")
        bands, kept = _band_map(tree.dataset["radiation_wavelength"].values, wavelengths)
        if len(kept) != len(wavelengths):
            raise ValueError(f"{len(wavelengths) - len(kept)} toybox bands have no band of their own in the product")
        labels = [band_label(w) for w in tree.dataset["wavelength"].values[bands]]      # as in the Rrs bands' names
        variables = {new: (values(n), {"units": "1", "long_name": text, "source_variable": n})
                     for n, (new, text) in table.items()}
        raw = np.ma.getdata(f["ood_flag"][:]).astype(np.uint8)
        variables["toybox_flags"] = (
            np.where(raw == 255, TOYBOX_FLAGS["not_processed"], raw).astype(np.int16),
            {"long_name": "toybox flags", "flag_masks": np.array(list(TOYBOX_FLAGS.values()), dtype=np.int16),
             "flag_meanings": " ".join(TOYBOX_FLAGS), "source_variable": "ood_flag",
             "comment": "Rrs is kept where a flag is set; its uncertainties are not reliable there"})
        if "glint_lgn" in f.variables:                  # toybox's optional high sun glint check (glint_check)
            lgn, source = values("glint_lgn"), f["glint_lgn"]
            limit = float(getattr(source, "max_lgn", TOYBOX_MAX_LGN))
            variables["glint_lgn"] = (lgn, {
                "units": "sr-1", "long_name": "normalized sun glint L_GN (Wang and Bailey 2001; toybox's glint check)",
                "comment": f"toybox_flags glint_high where glint_lgn >= {limit:g} sr-1 (Wang and Bailey 2001, p. 4791); "
                           f"Rrs is kept. Wind: {getattr(source, 'wind_source', '')}",
                "references": getattr(source, "references", ""), "source_variable": "glint_lgn"})
            flags, attrs = variables["toybox_flags"]
            with np.errstate(invalid="ignore"):
                high = np.isfinite(lgn) & (lgn >= limit)
            variables["toybox_flags"] = ((flags | np.where(high, TOYBOX_FLAGS["glint_high"], 0)).astype(flags.dtype), attrs)
        parts, aux = {kind: values(f"Rrs_sigma_{kind}") for kind in ("aleatoric", "epistemic")}, {}
        for j, (nm, label) in enumerate(zip(wavelengths, labels)):
            # no radiation_wavelength: ESA SNAP would draw the uncertainties into the Rrs spectrum
            common = {"units": "sr-1", "wavelength": float(nm), "wavelength_units": "nanometers"}
            variables[f"{UNCERTAINTY_PREFIX}Rrs_{label}"] = (
                np.hypot(parts["aleatoric"][:, :, j], parts["epistemic"][:, :, j]),
                {**common, "long_name": f"1-sigma uncertainty of Rrs_{label} (toybox)",
                 "standard_name": f"{RRS_STANDARD_NAME} standard_error",
                 "comment": "aleatoric and epistemic parts together (apart in the L2A.AUX file), from simulated "
                            "spectra; errors of the sensor's calibration are not included",
                 "source_variable": "Rrs_sigma_aleatoric Rrs_sigma_epistemic"})
            for kind, cube in parts.items():
                aux[f"Rrs_sigma_{kind}_{label}"] = (
                    cube[:, :, j], {**common, "long_name": f"1-sigma {kind} uncertainty of Rrs_{label} (toybox)",
                                    "source_variable": f"Rrs_sigma_{kind}"})
        if "Rrs_nadir" in f.variables:
            cube = values("Rrs_nadir")
            for j, (nm, label) in enumerate(zip(wavelengths, labels)):
                aux[f"Rrs_nadir_{label}"] = (cube[:, :, j], {
                    "units": "sr-1", "wavelength": float(nm), "wavelength_units": "nanometers", "source_variable": "Rrs_nadir",
                    "long_name": f"Rrs_{label} for a view from above and the sun overhead (toybox)",
                    "comment": "Rrs with Morel's f/Q (2002) and the pixel's own OC4 chlorophyll; compare this one with "
                               "PACE, AERONET-OC, OC-SMART and POLYMER. Less certain in turbid water"})
            aux["nadir_chl"] = (values("nadir_chl"), {"units": "mg m-3", "source_variable": "nadir_chl",
                "long_name": "OC4 chlorophyll used for Rrs_nadir, not a product (toybox)"})
        if "rho_rc" in f.variables:
            cube, centers = values("rho_rc"), np.asarray(f["rho_rc_wavelength"][:], dtype=float)
            for j, nm in enumerate(centers):
                label = band_label(tree.dataset["wavelength"].values[
                    np.argmin(np.abs(tree.dataset["radiation_wavelength"].values - nm))])
                aux[f"rhorc_{label}"] = (cube[:, :, j], {
                    "units": "1", "wavelength": float(nm), "wavelength_units": "nanometers", "source_variable": "rho_rc",
                    "long_name": f"Rayleigh- and gas-corrected reflectance, toybox's input ({label} nm)"})
        _toybox_masks(f, variables, aux)
    return rrs, wavelengths, variables, aux


def _toybox_masks(f, variables, aux) -> None:
    """The mask networks' flags and classes into the L2A, their probabilities into the L2A.AUX. Nothing is removed."""
    if "mask_flags" not in f.variables:
        return
    keep = lambda v, *names: {n: v.getncattr(n) for n in names}
    v = f["mask_flags"]
    variables["toybox_masks"] = (np.ma.getdata(v[:]).astype(np.int16), {
        "long_name": "cloud and surface masks (toybox's mask networks)", "source_variable": "mask_flags",
        **keep(v, "flag_masks", "flag_meanings", "hide_by_default", "networks", "limits", "comment"),
        # networks of another satellite (HYPSO-2's on HYPSO-1): toybox says so
        **({"transfer": v.getncattr("transfer")} if "transfer" in v.ncattrs() else {})})
    for name, text in (("cloud_class", "cloud class"), ("surface_class", "surface class")):
        if name in f.variables:
            v = f[name]
            variables[f"toybox_{name}"] = (np.ma.filled(v[:], 255).astype(np.uint8), {
                "long_name": f"most likely {text} (toybox's mask networks)", "source_variable": name,
                "comment": "255: no input", **keep(v, "flag_values", "flag_meanings")})
    for name in f.variables:
        if name.startswith("probability_"):
            v = f[name]
            aux[name] = (np.ma.filled(v[:], np.nan).astype(np.float32),
                         {"units": "1", "long_name": f"{v.long_name} (toybox)", "source_variable": name})


def _toybox_products(rrs, wavelengths) -> tuple:
    """({name: (values, attrs)} of TOYBOX_PRODUCTS, muddy-water mask). An algorithm whose bands toybox's bundle does not
    have is left out, with a warning."""
    from hypso.processing.l2b_algorithms import ALGORITHMS, MUDDY_RHOW_RED, band_at
    variables, largest = {}, np.finfo(np.float32).max
    for group, name in TOYBOX_PRODUCTS:
        function, _, reference, _ = ALGORITHMS[(group, name)]
        try:
            outputs = function(rrs, wavelengths)
        except ValueError as error:
            logger.warning("toybox: no %s %s: %s", group, name, error)
            continue
        for variable, (values, attrs) in outputs.items():
            with np.errstate(invalid="ignore"):
                values = np.where(np.abs(values) < largest, values, np.nan).astype(np.float32)
            variables[variable] = (values, {**attrs, "algorithm": name, "reference": reference,
                                            "comment": "formula applied to toybox's Rrs; not validated with water samples"})
    try:
        with np.errstate(invalid="ignore"):
            muddy = np.pi * band_at(rrs, wavelengths, 665) > MUDDY_RHOW_RED[0]
    except ValueError:
        muddy = np.zeros(rrs.shape[:2], bool)
    return variables, muddy


def _toybox_bundle(tree, chosen=None) -> str:
    """The bundle (id or path) for the capture's satellite: ``chosen`` as given, or its entry when it is a mapping
    ({hypso1: ..., hypso2: ...}; HYPSO-1 and HYPSO-2 work as keys too; a satellite it leaves out keeps its
    TOYBOX_BUNDLES entry), TOYBOX_BUNDLES when None."""
    sat = str(tree.attrs.get("sat_id", "")).replace("-", "").lower()      # HYPSO-1 -> hypso1
    chosen = {} if chosen is None else chosen
    if not isinstance(chosen, dict):
        return str(chosen)
    chosen = {**TOYBOX_BUNDLES, **{str(k).replace("-", "").lower(): v for k, v in chosen.items()}}
    if sat not in chosen:
        raise ValueError(f"no toybox bundle for {tree.attrs.get('sat_id')!r}: bundles for {', '.join(sorted(chosen))}")
    return str(chosen[sat])


def _toybox_glint_check(chosen=None) -> dict | None:
    """toybox's optional high sun glint check (toybox-ac ``toybox.glint``, from toybox-ac PR #54): the normalized sun
    glint L_GN of Wang and Bailey (2001) with Cox and Munk (1954) slopes, as hypso-calval's, and the flag ``glint_high``
    where it reaches 0.005 sr-1. None or False: off (the default). True: ``{"wind": "ancillary", "no_wind": "worst"}``;
    a mapping may set either. ``wind``: "ancillary" (toybox's ancillary wind), "worst" (no wind: the highest L_GN over
    toybox's training winds) or a speed in m s-1; ``no_wind``, used when toybox has no ancillary wind (mode onboard, or
    its climatology): "worst" or a speed."""
    if chosen is None or chosen is False:
        return None
    chosen = {} if chosen is True else chosen
    if not isinstance(chosen, dict) or set(chosen) - {"wind", "no_wind"}:
        raise ValueError(f"toybox glint_check: true, or a mapping with wind and no_wind; got {chosen!r}")
    out = {"wind": chosen.get("wind", "ancillary"), "no_wind": chosen.get("no_wind", "worst")}
    for key, words in (("wind", ("ancillary", "worst")), ("no_wind", ("worst",))):
        value = out[key]
        if isinstance(value, str) and value in words:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
            raise ValueError(f"toybox glint_check {key}: {' or '.join(words)}, or a speed in m s-1; got {value!r}")
        out[key] = float(value)
    return out


def _toybox_input_correction(tree, chosen=None) -> bool:
    """Whether toybox's input correction (toybox.hypso2_input) applies to the capture: ``chosen`` as given (true or
    false: every satellite), or its entry when it is a mapping ({hypso2: true}; HYPSO-2 works as a key too; a satellite it
    leaves out: off). Only HYPSO-2 has one: on for another satellite is an error."""
    sat = str(tree.attrs.get("sat_id", "")).replace("-", "").lower()      # HYPSO-2 -> hypso2
    if isinstance(chosen, dict):
        on = bool({str(k).replace("-", "").lower(): v for k, v in chosen.items()}.get(sat, False))
    else:
        on = bool(chosen)
    if on and sat != "hypso2":
        raise ValueError("toybox input_correction is its correction for HYPSO-2 (cross-track pattern, far-red step); "
                         f"not for {tree.attrs.get('sat_id')!r} (a mapping such as {{hypso2: true}} sets it per satellite)")
    return on


def _toybox_rrs_geometry(rrs_view) -> str:
    """settings_effective rrs_geometry from the bundle's outputs.Rrs_view: bundles trained with the off-nadir water term
    give Rrs for a nadir view at the scene's sun; older ones (and drivers that do not say) Rrs as seen."""
    return "nadir view, scene sun" if str(rrs_view or "").startswith("nadir") else "observed"


def _toybox(tree, masked, mask_flags, work_dir, config=None, **options):
    cfg = tool_config("toybox", config, options)
    unknown = sorted(set(cfg) - {"path", "python", "data_path", "bundle", "mode", "offline", "input_correction", "adjust",
                                 "masks", "nadir", "ancillary_fallback", "glint_check"})
    if unknown:
        raise ValueError(f"unknown toybox options {unknown}")
    mode = cfg.get("mode", "ancillary")
    if mode not in ("ancillary", "onboard"):
        raise ValueError(f"toybox mode must be 'ancillary' or 'onboard', got {mode!r}")
    bundle = _toybox_bundle(tree, cfg.get("bundle"))
    input_correction = _toybox_input_correction(tree, cfg.get("input_correction"))
    glint_check = _toybox_glint_check(cfg.get("glint_check"))
    masks = cfg.get("masks", True)
    masks = list(TOYBOX_MASKS) if masks is True else [masks] if isinstance(masks, str) else list(masks or [])
    input_file = _stage_input(tree, masked, mask_flags, work_dir)
    output_file = work_dir.absolute() / "toybox" / f"{input_file.stem}.toybox.nc"
    result = run_subprocess_driver(
        python_path=cfg.get("python") or sys.executable, driver_module="hypso.ac.adapters._toybox_driver",
        config={"toybox_path": cfg.get("path"), "data_path": cfg.get("data_path"),
                "bundle": bundle, "input_file": str(input_file.absolute()),
                "output_file": str(output_file), "mode": mode, "offline": bool(cfg.get("offline", False)),
                "ancillary_fallback": bool(cfg.get("ancillary_fallback", True)),
                "input_correction": input_correction, "adjust": cfg.get("adjust"),
                "masks": masks, "nadir": bool(cfg.get("nadir", True)), "glint_check": glint_check},
        tool_name="toybox")
    tool_cube, tool_wavelengths, variables, aux = _toybox_output(output_file, tree)
    cube, n_bands = _onto_bands(tree, tool_cube, tool_wavelengths)
    products, muddy = _toybox_products(tool_cube, tool_wavelengths)
    variables.update(products)
    flags, attrs = variables["toybox_flags"]
    variables["toybox_flags"] = (flags | np.where(muddy, TOYBOX_FLAGS["muddy_chlorophyll_unreliable"], 0).astype(flags.dtype), attrs)

    parameters = {"masked": masked, "mask_flags": list(mask_flags) if mask_flags else "all" if masked else "",
                  "input_level": "L1C", "bands_returned": n_bands, "output_file": output_file.name,
                  "l2b_algorithms": " ".join(name for _, name in TOYBOX_PRODUCTS)}
    commit, dirty = _git_identity(cfg.get("path"))
    used = result.get("mode", mode)                    # "onboard" when ancillary mode found no ancillary values
    anc = result.get("ancillary") or {}
    if anc.get("fallback"):
        logger.warning("toybox: no ancillary values (%s); corrected with %s", anc["fallback"],
                       "the bundle's defaults (onboard)" if anc.get("mode") == "onboard" else anc.get("source") or "a fallback")
    ac = ac_attrs("toybox", version=result["bundle_id"], git_commit=commit, git_dirty=dirty,
                  install_path=cfg.get("path"),
                  settings_effective={"mode": used, "mode_asked": mode, "bundle": result["bundle_id"], "model_sha256": result["model_sha256"],
                                      "input_correction": input_correction,
                                      "adjust": str(cfg.get("adjust") or ""),
                                      "masks": result.get("masks") or {},
                                      "rrs_geometry": _toybox_rrs_geometry(result.get("rrs_view")),
                                      "nadir": bool(cfg.get("nadir", True)),
                                      "glint_check": result.get("glint") or {},
                                      "ancillary": result["ancillary"]},
                  settings_user=options)
    ac["ac_ancillary"] = ancillary_label(anc)
    ac["ac_author"], ac["ac_reference"] = TOYBOX_AUTHOR, TOYBOX_REFERENCE
    return _l2a_tree(tree, "toybox", "Rrs", cube, parameters, ac, variables, intermediates=aux)


def ancillary_label(anc: dict) -> str:
    """The ``ac_ancillary`` attribute: where the ozone, water vapour, pressure and wind came from, or "none: ..." when
    the correction used fixed values (mode onboard, asked for or as the fallback). Toybox from 2026.12d falls back to
    its MERRA-2 monthly climatology first: then the source starts with "climatology" and the reason follows."""
    if anc.get("mode") == "onboard":
        return "none: fixed values (onboard)" + (f"; {anc['fallback']}" if anc.get("fallback") else "")
    defaulted = anc.get("defaulted") or []
    return (str(anc.get("source") or "unknown") + (f"; defaults for {', '.join(defaulted)}" if defaulted else "")
            + (f"; {anc['fallback']}" if anc.get("fallback") else ""))


_METHODS = {"machi": _machi, "dps": _dps, "srem": _srem, "polymer": _polymer, "acolite": _acolite, "ocsmart": _ocsmart,
            "toybox": _toybox}
_EXTERNAL = {"polymer", "acolite", "ocsmart", "toybox"}


def correct_atmosphere(tree: xr.DataTree, method: str = "machi", masked: bool = False, mask_flags=None,
                       work_dir=None, config=None, **options) -> xr.DataTree:
    """Atmospheric correction of an L1C tree.

    Parameters
    ----------
    tree : xarray.DataTree
        L1C product tree in sensor geometry (not regridded).
    method : {"machi", "dps", "srem", "polymer", "acolite", "ocsmart", "toybox"}, default "machi"
        See the module description. polymer and acolite are not ported to the
        current levels yet and raise NotImplementedError.
    masked : bool, default False
        Give the method NaN where ``pixel_flags`` are set (all flags, or only
        ``mask_flags``). The input product itself stays unmasked.
    mask_flags : list of str, optional
        Flags to mask with, e.g. ``["land", "cloud"]``.
    work_dir : str or path, optional
        External tools only: where the staged input and the tool's raw
        output go (kept); default a temporary directory, removed afterwards.
    config : str, path or dict, optional
        External tools only: AC tool configuration (:mod:`hypso.ac.config`);
        default the ``HYPSO_AC_CONFIG`` environment variable.
    **options
        Method-specific. machi: ``est_min_R`` (expected minimum surface
        reflectance, default 0.05), ``tol`` (default 0.01), ``approach_rate``
        (default 1), ``fit_exclude_flags`` (pixel_flags names left out of the
        fit; default none, all finite pixels), ``fit_subsample`` (fit on every
        Nth pixel plus each band's darkest; default 1, all). dps: ``statistic`` (``"min"`` or
        ``"percentile"``), ``percentile``. srem: ``surface_pressure``
        (hPa, one value; scales the Rayleigh optical depth by it / 1013.25,
        which SREM itself does not; default none). toybox: ``mode`` (``"ancillary"``
        or ``"onboard"``), ``bundle``. polymer, acolite, ocsmart, toybox: any key
        of the tool's configuration section (e.g. ``settings={...}``),
        overriding it; acolite also ``output`` (``"l2w"`` or ``"l2r"``) and
        ``reuse_output``.

    Returns
    -------
    xarray.DataTree
        L2A tree.
    """
    if method not in _METHODS:
        raise ValueError(f"unknown method {method!r}; available: {sorted(_METHODS)}")
    if method in _NOT_PORTED:
        raise NotImplementedError(f"{method} is not yet ported to the new levels (L1B radiance, L1C reflectance); "
                                  f"available: {sorted(set(_METHODS) - set(_NOT_PORTED))}")
    level = tree.attrs.get("processing_level")
    if level not in _INPUT_LEVELS[method]:
        raise ValueError(f"{method} needs an {' or '.join(_INPUT_LEVELS[method])} product, got {level}")
    needed = _REQUIRED_RELEASES.get(method)
    if needed and _coefficient_release(tree) != needed:
        raise ValueError(f"{method} needs calibration release {needed}, this product has "
                         f"{_coefficient_release(tree) or 'none recorded'}: calibrate with version={needed!r}")
    if tree.attrs.get("grid"):
        # The AC tools read sensor geometry; correct first, then regrid.
        raise ValueError(f"correct_atmosphere needs a product in sensor geometry, this one is on grid "
                         f"{tree.attrs['grid']!r}: run it before regrid()")
    if method not in _EXTERNAL:
        return _METHODS[method](tree, masked, mask_flags, **options)
    keep = work_dir is not None
    work_dir = Path(work_dir) if keep else Path(tempfile.mkdtemp(prefix=f"hypso_{method}_"))
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _METHODS[method](tree, masked, mask_flags, work_dir, config=config, **options)
    finally:
        if not keep:
            shutil.rmtree(work_dir, ignore_errors=True)
