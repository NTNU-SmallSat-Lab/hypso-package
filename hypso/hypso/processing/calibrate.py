"""L1A to L1B: radiometric, smile, destriping and spectral calibration.

Coefficient files come from the sensor's calibration catalog
(:mod:`hypso.calibration.catalog`; found or downloaded by
:mod:`hypso.calibration.store`); see the calibration guide for the variants
and releases.
"""
import logging
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import xarray as xr

from hypso.calibration.catalog import optional_model, sensor_key
from hypso.calibration.correction import CalibrationShapeMismatchError, read_coeffs_from_file
from hypso.calibration.destriping import run_destriping_correction
from hypso.calibration.keystone import correct_keystone
from hypso.calibration.radiometric import run_radiometric_calibration
from hypso.calibration import experimental
from hypso.calibration.registry import get_custom_calibration_coeffs
from hypso.calibration.smile import run_smile_correction
from hypso.calibration.summary import format_calibration_summary
from hypso.io.product import PRODUCT_DIMS, product_name
from hypso.io.provenance import add_step, calibration_attrs

from .capture import SUBSAMPLING_ATTRS, CaptureParams, capture_params

logger = logging.getLogger(__name__)

_FILE_KINDS = ("radiometric", "smile", "destriping", "spectral")


def _calibration_files(params: CaptureParams, coeff_type: str, version, coeff_files: dict):
    # set_calibration_coeff_files: explicit files, then a registered custom
    # set, then the sensor's built-in coefficients. Returns (files, selection);
    # selection is the versioned choice when the sensor provides one.
    if coeff_files is not None:
        return {key: coeff_files.get(key) for key in _FILE_KINDS}, None
    custom = get_custom_calibration_coeffs(params.sat_id, coeff_type)
    if custom is not None:
        return {key: custom.get(key) for key in _FILE_KINDS}, None
    spec = experimental.load_spec(version)       # an experimental calibration: its base release, then its own files
    if spec is not None:
        version = spec["base"]
    kwargs = {k: v for k, v in (("coeff_type", coeff_type), ("version", version)) if v is not None}
    files = params.sensor_profile.calibration_files(params.capture_type, aoi=capture_area(params), **kwargs)
    selected = {key: files.get(key) for key in _FILE_KINDS}
    selected["fwhm"] = files.get("fwhm")
    selected["crop_modes"] = files.get("crop_modes") or {}
    selected["calibrated_from_column"] = files.get("calibrated_from_column")
    selected["wavelength_scale"] = files.get("wavelength_scale")
    selected["wavelength_scale_status"] = files.get("wavelength_scale_status")
    selected["capture_type_files_skipped"] = files.get("capture_type_files_skipped") or []
    if spec is not None:
        return experimental.apply(spec, selected, files.get("selection"))
    return selected, files.get("selection")


def capture_area(params: CaptureParams) -> dict:
    """The capture's detector area in capture_config's names (hypso.calibration.catalog.AOI_KEYS), which a
    pre-made coefficient file must match to be used."""
    return {"aoi_x": params.x_start, "aoi_y": params.y_start, "column_count": params.x_stop - params.x_start,
            "row_count": params.y_stop - params.y_start, "bin_factor": params.bin_factor}


def _load(path, kind: str, params: CaptureParams, bin_factor: int = None, crop_mode: str = None):
    # load_calibration_coeff_files: a missing or unreadable file skips that
    # correction, except a shape mismatch, which is an error.
    kwargs = {} if crop_mode is None else {"crop_mode": crop_mode}
    try:
        return read_coeffs_from_file(path, kind, params.x_start, params.x_stop, params.y_start, params.y_stop,
                                     params.bin_factor if bin_factor is None else bin_factor,
                                     row_step=params.sample_div, **kwargs)
    except CalibrationShapeMismatchError:
        raise
    except Exception:
        return None


def _keystone_model(params: CaptureParams):
    """(path, entry, B_hat) of the sensor's optional keystone model; raises if
    it has none, warns if it is not enabled (reviewed) for use."""
    sensor = sensor_key(params.sat_id)
    path, entry = optional_model(sensor, "keystone")
    if path is None:
        raise ValueError(f"{params.sat_id} has no keystone model in the {sensor} calibration catalog")
    if not entry.get("enabled", False):
        warnings.warn(f"keystone correction: the {sensor} model {entry['version']} is not reviewed for use yet "
                      f"(enabled: false); results are experimental", UserWarning, stacklevel=3)
    return path, entry, np.load(path)["B_hat"]


def uncalibrated_bands(params: CaptureParams, n_bands: int, calibrated_from_column: int) -> np.ndarray:
    """Indices of the bands whose centre full-frame detector column lies
    before ``calibrated_from_column`` (band b covers columns
    ``x_start + b * bin_factor`` .. ``+ bin_factor - 1``)."""
    centres = params.x_start + np.arange(n_bands) * params.bin_factor + (params.bin_factor - 1) / 2
    return np.flatnonzero(centres < calibrated_from_column)


def l1a_to_l1b(tree: xr.DataTree, coeff_type: str = None, version=None, coeff_files: dict = None,
               radiometric: bool = True, smile: bool = True, destripe: bool = True,
               spectral: bool = True, keystone: bool = False,
               mask_uncalibrated: bool = True) -> xr.DataTree:
    """Calibrate an L1A tree to L1B (top-of-atmosphere radiance ``Lt``).

    Parameters
    ----------
    tree : xarray.DataTree
        L1A product tree.
    coeff_type : str, optional
        Radiometric variant: ``"abs"`` (default), ``"moved"`` or ``"lab"``, or a
        set registered with ``hypso.calibration.register_calibration_coeffs``.
        None uses the file's ``radiometric_coefficients_version`` if present,
        else the default. Without ``version``, a variant the default release
        lacks takes the newest release that has it (HYPSO-1 ``"moved"``: V2).
    version : str or dict, optional
        Coefficient release - an ID (``"cal202610"``) or name: ``"V3.1"``
        (default), ``"V3.1v2spec"`` (V2 band names, for OC-SMART), ``"V2"``,
        ``"V1"``; ``"V3"`` means V3.1 - or ``{correction: release}`` to mix
        them, e.g. ``{"smile": "V2"}`` (the catalog
        ``hypso/calibration/catalogs/<sensor>/coefficients.yaml``) - or an
        experimental calibration: a .yaml path or a dict with an ``id``
        (``exp`` or ``exp-<name>``), a ``base`` release and the files it
        replaces (:mod:`hypso.calibration.experimental`).
    coeff_files : dict, optional
        Explicit ``{kind: path}`` instead of ``coeff_type`` and ``version``.
    radiometric, smile, destripe, spectral : bool, default True
        False skips that correction.
    keystone : bool, default False
        Also correct keystone (spatial misregistration across the spectrum)
        with the sensor's optional distortion model, after radiometric
        calibration and before smile (:mod:`hypso.calibration.keystone`).
        Groundwork, unreviewed: HYPSO-2's model is shipped disabled, so this
        warns; sensors without a model raise ValueError.
    mask_uncalibrated : bool, default True
        Set to 0 the bands the radiometric matrix does not fully cover: those
        whose centre detector column lies before the catalog's
        ``calibrated_from_column`` (HYPSO-2 band 6, 399.7/400.2 nm, whose
        binned coefficient is diluted by the matrix's zero columns). Applied
        after smile and destriping, so the neighbouring bands are unchanged.
        False keeps them (products made before 2026-12-13).

    Returns
    -------
    xarray.DataTree
        L1B tree, without geometry (:func:`hypso.processing.georeference_l1b` adds
        it). The files used, their checksums and the package versions
        are recorded in ``metadata/processing/l1b``, and a summary is logged.
    """
    if tree.attrs.get("processing_level") != "L1A":
        raise ValueError(f"l1a_to_l1b needs an L1A tree, got {tree.attrs.get('processing_level')}")
    params = capture_params(tree)
    corrections = tree["metadata/corrections"].to_dataset(inherit=False)
    if coeff_type is None:
        coeff_type = corrections.attrs.get("radiometric_coefficients_version")
    else:
        corrections.attrs["radiometric_coefficients_version"] = str(coeff_type).lower()

    files, selection = _calibration_files(params, coeff_type, version, coeff_files)
    if selection is not None:
        coeff_type = selection["coeff_type"]
    if selection is None:
        # Files given explicitly or registered: cut as the sensor profile's imaging mode says.
        crop_modes = {**params.sensor_profile.capture_mode_crop_modes.get(params.capture_type, {}),
                      **files.pop("crop_modes", {})}
    else:
        # Catalog files: each pre-made file declares its own crop (and area) in coefficients.yaml; any other,
        # including the full-frame file used when a pre-made one is for another area, is cropped and binned.
        crop_modes = files.pop("crop_modes", {})
    calibrated_from_column = files.pop("calibrated_from_column", None)
    wavelength_scale = {name: files.pop(name, None) for name in ("wavelength_scale", "wavelength_scale_status")}
    skipped = files.pop("capture_type_files_skipped", [])
    rad_coeffs = _load(files["radiometric"], "radiometric", params,
                       crop_mode=crop_modes.get("radiometric", "crop_and_bin"))
    smile_coeffs = _load(files["smile"], "smile", params, crop_mode=crop_modes.get("smile", "crop_and_bin"))
    destriping_coeffs = _load(files["destriping"], "destriping", params,
                              crop_mode=crop_modes.get("destriping", "crop_and_bin"))
    spectral_coeffs = _load(files["spectral"], "spectral", params)
    spectral_coeffs_unbinned = _load(files["spectral"], "spectral", params, bin_factor=1)
    table = None
    if files.get("fwhm") is not None:
        with np.load(files["fwhm"]) as npz:
            table = (np.asarray(npz["wavelength"], dtype=float), np.asarray(npz["fwhm"], dtype=float))
        params = replace(params, fwhm_table=table)
    keystone_entry = None
    if keystone:
        files["keystone"], keystone_entry, keystone_b_hat = _keystone_model(params)

    root = tree.to_dataset(inherit=False)
    cube = np.asarray(root[product_name(tree)].values, dtype="double")   # load_l1a_nc_cube reads doubles
    applied = []
    if rad_coeffs is not None and radiometric:
        cube = run_radiometric_calibration(cube=cube, background_value=params.background_value,
                                           exp=params.exposure, image_height=params.image_height,
                                           image_width=params.image_width, frame_count=params.frame_count,
                                           bin_factor=params.bin_factor, rad_coeffs=rad_coeffs)
        applied.append("radiometric")
    if keystone_entry is not None:
        # The model describes raw detector geometry: before smile, on the AOI's full-frame offsets.
        cube = correct_keystone(cube, keystone_b_hat, x_start=params.x_start, y_start=params.y_start,
                                bin_factor=params.bin_factor, row_step=params.sample_div)
        applied.append("keystone")
    if smile_coeffs is not None and smile:
        cube = run_smile_correction(cube=cube, smile_coeffs=smile_coeffs)
        applied.append("smile")
    if destriping_coeffs is not None and destripe:
        cube = run_destriping_correction(cube=cube, destriping_coeffs=destriping_coeffs)
        applied.append("destriping")
    uncalibrated = []
    if mask_uncalibrated and calibrated_from_column is not None and "radiometric" in applied:
        # after smile: zeroing before it would ring into band 7 (up to 5% at the swath edges)
        uncalibrated = uncalibrated_bands(params, cube.shape[-1], calibrated_from_column)
        cube[..., uncalibrated] = 0

    wavelengths = root["radiation_wavelength"].values
    if spectral_coeffs is not None and spectral:
        wavelengths = np.asarray(spectral_coeffs, dtype=float)
        applied.append("spectral")

    out = root.drop_vars([product_name(tree), "wavelength", "radiation_wavelength", "fwhm"])
    # float32 from here on: the precision files hold anyway, half the memory of
    # float64 (REFACTOR_PROGRESS.md ×75); the corrections above run in float64.
    out["Lt"] = xr.DataArray(np.asarray(cube, dtype=np.float32), dims=PRODUCT_DIMS, coords={
        "wavelength": ("bands", np.around(wavelengths, 1)),
        "radiation_wavelength": ("bands", wavelengths),
        "fwhm": ("bands", params.fwhm(wavelengths))})
    out.attrs["processing_level"] = "L1B"
    for kind in _FILE_KINDS:
        out.attrs[f"{kind}_file"] = str(Path(files[kind]).name) if files[kind] is not None else "None"
    if wavelength_scale["wavelength_scale"] is not None:
        # the band wavelengths' scale as the spectral calibration states it (no conversion: see the catalog)
        out.attrs.update({k: str(v) for k, v in wavelength_scale.items() if v is not None})

    # metadata/corrections: the coefficients applied, kept with the product.
    if rad_coeffs is not None:
        corrections["rad_matrix"] = (("radrows", "radcols"), np.asarray(rad_coeffs, dtype="f4"))
    if spectral_coeffs is not None:
        corrections["wavelengths"] = ("bands", np.asarray(spectral_coeffs, dtype="f8"))
        corrections["spec_coeffs"] = ("specrows", np.asarray(spectral_coeffs, dtype="f8"))
    if table is not None:
        # the FWHM table travels with the product (TOA reflectance and SRFs use it)
        corrections["fwhm_table_wavelength"] = ("fwhm_lines", table[0])
        corrections["fwhm_table_fwhm"] = ("fwhm_lines", table[1])
    if spectral_coeffs_unbinned is not None:
        corrections["wavelengths_unbinned"] = ("bands_unbinned", np.asarray(spectral_coeffs_unbinned, dtype="f8"))
        corrections["spec_coeffs_unbinned"] = ("specrows_unbinned",
                                               np.asarray(spectral_coeffs_unbinned, dtype="f8"))

    result = tree.copy()
    result.dataset = out
    result["metadata/corrections"] = xr.DataTree(corrections)
    # the spatial subsampling as used (it may have been inferred from the cube's size)
    capture_config = result["metadata/capture_config"].to_dataset(inherit=False)
    for name in [n for n in SUBSAMPLING_ATTRS if n in capture_config.attrs] or ["spatial_subsampling"]:
        capture_config.attrs[name] = np.int64(params.sample_div)
    result["metadata/capture_config"] = xr.DataTree(capture_config)
    logger.info("%s", format_calibration_summary(params.sat_id, params.capture_type, files, applied, selection))
    parameters = {"coeff_type": coeff_type or "custom", "capture_type": params.capture_type,
                  "corrections_applied": applied}
    if selection is not None:
        parameters["coefficient_release"] = selection["release"]
        parameters["calibration_release"] = selection.get("release_id", selection["release"])   # calYYYYMM
        if selection.get("release_date"):
            parameters["calibration_release_date"] = selection["release_date"]
        if selection.get("release") == "experimental":      # an experimental calibration (hypso.calibration.experimental)
            parameters["calibration_experimental"] = "yes"
            parameters["calibration_base_release"] = selection.get("base_release", "")
            if selection.get("note"):
                parameters["calibration_note"] = selection["note"]
            if selection.get("doc"):
                parameters["calibration_doc"] = selection["doc"]
                parameters["calibration_doc_sha256"] = selection["doc_sha256"]
        for kind in ("radiometric", "smile", "spectral"):
            parameters[f"{kind}_version"] = selection[kind]
        parameters["fwhm_version"] = selection.get("fwhm") or "sensor profile"
        if "radiometric_capture_type" in selection:
            parameters["radiometric_capture_type"] = selection["radiometric_capture_type"]
    parameters["radiometric_crop"] = crop_modes.get("radiometric", "crop_and_bin")
    for kind in ("smile", "destriping"):
        if files[kind] is not None:
            parameters[f"{kind}_crop"] = crop_modes.get(kind, "crop_and_bin")
    if skipped:
        # pre-made capture-type files not used: made for another detector area than this capture's
        parameters["capture_type_files_skipped"] = list(skipped)
    if calibrated_from_column is not None:
        parameters["calibrated_from_column"] = int(calibrated_from_column)
        parameters["uncalibrated_bands_zeroed"] = [int(b) for b in uncalibrated]
    if keystone_entry is not None:
        parameters["keystone_version"] = keystone_entry["version"]
        parameters["keystone_model_enabled"] = bool(keystone_entry.get("enabled", False))
    source = tree.encoding.get("source")
    result.encoding.pop("source", None)
    add_step(result, "l1b", input_file=source or "L1A (in memory)",
             parameters=parameters,
             calibration=calibration_attrs(sensor_key(params.sat_id), files))
    return result
