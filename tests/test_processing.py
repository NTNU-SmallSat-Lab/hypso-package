"""hypso.processing: processing steps as tree -> tree functions, on the real
reference capture. End-to-end values are checked against the pre-refactor
baseline in test_regression_real_capture.py; each step was also checked
identical to the removed capture-object path before it was deleted
(REFACTOR_PROGRESS.md ×47-×52)."""
import json
from pathlib import Path

import numpy as np
import pytest

from hypso.calibration.store import checkout_dir
from conftest import COEFF_TYPE, COEFF_VERSION, LATS_PATH, LONS_PATH, requires_real_capture
from hypso.processing import capture_params, l1a_to_l1b, georeference_l1b, l1b_to_l1c

pytestmark = requires_real_capture


def test_capture_params(l1a):
    # Values the capture-object loader derived for this capture.
    params = capture_params(l1a.tree)
    assert (params.capture_type, params.sat_id) == ("wide", "HYPSO-2")
    assert params.spatial_dimensions == (598, 1092)
    assert (params.bin_factor, params.background_value, params.image_width) == (9, 72, 120)
    assert np.isclose(params.exposure, 0.04)
    assert params.iso_time == "2025-03-04T10:38:05.079200+00:00"


def test_l1a_to_l1b_leaves_input_unchanged(l1a):
    tree = l1a.tree
    before = tree.dataset["dn"].values.copy()
    corrections_attrs, root_attrs = dict(tree["metadata/corrections"].attrs), dict(tree.attrs)
    out = l1a_to_l1b(tree, "moved", version="V3")
    assert out["metadata/corrections"].attrs["radiometric_coefficients_version"] == "moved"
    assert dict(tree["metadata/corrections"].attrs) == corrections_attrs
    assert dict(tree.attrs) == root_attrs and tree.attrs["processing_level"] == "L1A"
    np.testing.assert_array_equal(tree.dataset["dn"].values, before)


def test_uncalibrated_bands():
    from hypso.processing.calibrate import uncalibrated_bands
    from types import SimpleNamespace
    # moby-like nominal AOI (x 428, bin 9): band 6 centres on column 486, band 7 on 495
    params = SimpleNamespace(x_start=428, bin_factor=9)
    assert list(uncalibrated_bands(params, 120, 493)) == list(range(7))
    assert list(uncalibrated_bands(params, 120, 488)) == list(range(7))
    assert list(uncalibrated_bands(params, 120, 0)) == []


def test_l1b_zeroes_uncalibrated_bands(l1a):
    # the radiometric matrix is zero below ~400 nm and the edge crosses the
    # rows diagonally: bands centred before calibrated_from_column are set to
    # 0 after smile, every other band is unchanged. V3.1 (the V3 smile puts
    # band 6 at 400.4 nm, so smile keeps it; the V2 smile zeroed it already)
    from hypso.processing.calibrate import uncalibrated_bands
    out = l1a_to_l1b(l1a.tree)
    kept = l1a_to_l1b(l1a.tree, mask_uncalibrated=False)["Lt"].values
    step = out["metadata/processing/l1b"].attrs
    bands = uncalibrated_bands(capture_params(l1a.tree), out["Lt"].shape[-1], step["calibrated_from_column"])
    assert step["calibrated_from_column"] == 493 and list(bands) == list(range(7))
    assert json.loads(step["uncalibrated_bands_zeroed"]) == list(bands)     # list attrs are JSON
    masked = out["Lt"].values
    assert np.abs(kept[..., 6]).max() > 0 and not masked[..., bands].any()
    others = np.setdiff1d(np.arange(masked.shape[-1]), bands)
    np.testing.assert_array_equal(masked[..., others], kept[..., others])


def test_steps_reject_wrong_levels(l1a, l1b_raw, l1c):
    with pytest.raises(ValueError, match="L1A"):
        l1a_to_l1b(l1b_raw.tree)
    with pytest.raises(ValueError, match="L1B"):
        georeference_l1b(l1c.tree)
    with pytest.raises(ValueError, match="L1B"):
        l1b_to_l1c(l1a.tree)
    with pytest.raises(ValueError, match="run georeference"):
        l1b_to_l1c(l1b_raw.tree)


def test_georeference_again_replaces_the_geometry(l1b_raw, l1b):
    assert not [n for n in l1b_raw.tree.dataset.data_vars if "latitude" in n or "zenith" in n]
    both = georeference_l1b(l1b_raw.tree, latitudes=LATS_PATH, longitudes=LONS_PATH, direct=True)
    again = georeference_l1b(both, latitudes=LATS_PATH, longitudes=LONS_PATH, direct=False)
    assert set(again.dataset.data_vars) == set(l1b.tree.dataset.data_vars)       # no *_direct left over
    for name in again.dataset.data_vars:
        np.testing.assert_array_equal(again.dataset[name].values, l1b.tree.dataset[name].values)


def test_l1b_raw_provenance(l1b_raw):
    step = l1b_raw.tree["metadata/processing/l1b"].attrs
    assert step["coeff_type"] == COEFF_TYPE and step["coefficient_release"] == COEFF_VERSION
    assert "radiometric" in step["corrections_applied"] and len(step["radiometric_sha256"]) == 64


def test_georeference_direct_and_fallback(l1b_raw):
    with_direct = georeference_l1b(l1b_raw.tree, latitudes=LATS_PATH, longitudes=LONS_PATH, direct=True).dataset
    assert {"latitude_direct", "solar_zenith_direct"} <= set(with_direct.data_vars)
    # Without coordinates the direct georeferencing becomes the main geometry.
    fallback = georeference_l1b(l1b_raw.tree).dataset
    np.testing.assert_array_equal(fallback["latitude"].values, with_direct["latitude_direct"].values)
    np.testing.assert_array_equal(fallback["solar_zenith"].values, with_direct["solar_zenith_direct"].values)


def test_georeference_argument_errors(l1b_raw):
    with pytest.raises(ValueError, match="both"):
        georeference_l1b(l1b_raw.tree, latitudes=LATS_PATH)
    with pytest.raises(ValueError, match="shape"):
        georeference_l1b(l1b_raw.tree, latitudes=np.zeros((2, 2)), longitudes=np.zeros((2, 2)))


def test_l1c_provenance_and_srfs(l1c):
    step = l1c.tree["metadata/processing/l1c"].attrs
    assert step["ssi_source"] == "tsis" and step["solar_zenith"] == "solar_zenith"
    srf = l1c.tree["metadata/srf"]
    assert np.isclose(step["earth_sun_distance_au"], srf.attrs["earth_sun_distance_au"])
    assert len([n for n in srf.dataset.data_vars if n.startswith("Band_")]) == 120


def test_wide_capture_abs_v31_uses_wide_matrix_and_fwhm_table(l1a):
    # The fixture is a wide capture: V3.1 abs uses the wide matrix as is (as V3 did, production
    # 73eb6b8a), and its FWHM table travels with the product (×92)
    from hypso.processing.capture import interpolate_fwhm
    tree = l1a_to_l1b(l1a.tree, "abs", version="V3.1")
    step = tree["metadata/processing/l1b"].attrs
    assert step["radiometric_capture_type"] == "wide" and step["radiometric_crop"] == "as_is"
    assert "wide_v31_abs" in step["radiometric_file"] and step["fwhm_version"] == "V3.1"
    corrections = tree["metadata/corrections"].dataset
    table = np.load(checkout_dir("hypso2") / "fwhm/h2_srf_fwhm_v31.npz")
    np.testing.assert_array_equal(corrections["fwhm_table_fwhm"].values, table["fwhm"])
    cube = tree.dataset["Lt"]
    np.testing.assert_allclose(cube["fwhm"].values, interpolate_fwhm(table["wavelength"], table["fwhm"],
                                                                     cube["radiation_wavelength"].values))
    v2 = l1a_to_l1b(l1a.tree, "abs", version="V2")
    assert v2["metadata/processing/l1b"].attrs["fwhm_version"] == "sensor profile"
    assert "fwhm_table_wavelength" not in v2["metadata/corrections"].dataset


def test_capture_of_another_area_uses_the_full_frame_matrix(l1a):
    # The reference capture is wide, from detector row 62: as if it started at row 0 (four HYPSO-1 wide
    # captures from 2023 do), the pre-made wide matrix (rows 62-1153) is not used but the full-frame V3.1
    # matrix, cut at the capture's rows
    tree = l1a.tree.copy()
    config = tree["metadata/capture_config"].to_dataset(inherit=False)
    config.attrs["aoi_y"] = np.int64(0)
    tree["metadata/capture_config"].dataset = config
    out = l1a_to_l1b(tree, "abs", version="V3.1")
    step = out["metadata/processing/l1b"].attrs
    assert step["radiometric_crop"] == "crop_and_bin" and "full_v31_abs" in step["radiometric_file"]
    assert "radiometric_capture_type" not in step and "radiometric" in step["capture_type_files_skipped"]
    full = np.load(checkout_dir("hypso2") / "radiometric/h2_radiometric_calibration_matrix_full_v31_abs.npz")
    full = np.asarray(full[full.files[0]], dtype=float)
    expected = full[0:1092, 428:1508].reshape(1092, -1, 9).mean(axis=2)
    np.testing.assert_allclose(out["metadata/corrections"].dataset["rad_matrix"].values, expected.astype("f4"))
    # the capture as it is still gets the pre-made matrix, with every crop recorded
    step = l1a_to_l1b(l1a.tree, "abs", version="V3.1")["metadata/processing/l1b"].attrs
    assert (step["radiometric_crop"], step["smile_crop"]) == ("as_is", "crop_and_bin")
    assert "destriping_crop" not in step and "capture_type_files_skipped" not in step   # HYPSO-2: no destriping


def test_as_is_radiometric_shape_mismatch_raises():
    from hypso.calibration.correction import CalibrationShapeMismatchError, read_coeffs_from_file
    wide = checkout_dir("hypso2") / "radiometric/h2_radiometric_calibration_matrix_wide_v31_abs.npz"
    with pytest.raises(CalibrationShapeMismatchError):
        # a nominal-sized AOI does not fit the pre-baked wide matrix
        read_coeffs_from_file(wide, "radiometric", x_start=428, x_stop=1508, y_start=0, y_stop=684,
                              bin_factor=9, crop_mode="as_is")


def test_srf_metadata_names_the_solar_spectrum_used(l1b):
    tsis = l1b_to_l1c(l1b.tree)["metadata/srf/F0"].attrs["description"]
    thuillier = l1b_to_l1c(l1b.tree, ssi_source="thuillier")["metadata/srf/F0"].attrs["description"]
    assert "TSIS-1" in tsis and "Thuillier" in thuillier and "TSIS" not in thuillier


def test_toa_reflectance_formula():
    from hypso.processing import toa_reflectance
    from hypso.srf import earth_sun_distance
    radiance = np.full((2, 3, 2), 100.0)
    f0 = np.array([1800.0, 1500.0])
    sza = np.full((2, 3), 60.0)
    d = earth_sun_distance("2025-07-04T00:00:00+00:00")
    rho = toa_reflectance(radiance, f0, "2025-07-04T00:00:00+00:00", sza)
    np.testing.assert_allclose(rho[0, 0], np.pi * 100.0 * d ** 2 / (f0 * 0.5))
    assert d > 1.016   # aphelion is in early July



def test_keystone_is_opt_in_and_flagged_unreviewed(l1a):
    # Groundwork (×77): off by default; HYPSO-2's model is shipped disabled, so it warns.
    default = l1a_to_l1b(l1a.tree, "moved", version="V2")
    assert "keystone" not in default["metadata/processing/l1b"].attrs["corrections_applied"]
    with pytest.warns(UserWarning, match="not reviewed"):
        corrected = l1a_to_l1b(l1a.tree, "moved", version="V2", keystone=True)
    step = corrected["metadata/processing/l1b"].attrs
    assert "keystone" in step["corrections_applied"] and step["keystone_version"] == "V1"
    assert step["keystone_model_enabled"] == "false" and len(step["keystone_sha256"]) == 64
    a, b = default.dataset["Lt"].values, corrected.dataset["Lt"].values
    assert a.shape == b.shape and not np.array_equal(a, b)
    assert np.median(np.abs(b - a) / np.maximum(np.abs(a), 1e-6)) < 0.02     # a sub-pixel resampling


def test_keystone_needs_a_model():
    from hypso.processing.calibrate import _keystone_model
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="no keystone model"):
        _keystone_model(SimpleNamespace(sat_id="HYPSO-1"))


def test_georeference_records_the_ground_surface_and_falls_back(l1b_raw, monkeypatch):
    import hypso.geometry.geometry as hgg
    from hypso.geometry import GeoidUnavailable
    # a stub geoid (no network needed): constant 40 m
    monkeypatch.setattr(hgg, "geoid_height", lambda lat, lon: np.full(np.shape(lat), 40.0))
    geoid = georeference_l1b(l1b_raw.tree)
    step = geoid["metadata/processing/georeference"].attrs
    assert step["ground_surface"] == "geoid" and step["geoid_model"] == "EGM2008"

    def broken(lat, lon):
        raise GeoidUnavailable("no grid")
    monkeypatch.setattr(hgg, "geoid_height", broken)
    ellipsoid = georeference_l1b(l1b_raw.tree)
    step = ellipsoid["metadata/processing/georeference"].attrs
    assert step["ground_surface"] == "ellipsoid" and "geoid_model" not in step
    # 40 m of geoid moves the pixels by metres, not kilometres
    d_lat = np.abs(geoid.dataset["latitude"].values - ellipsoid.dataset["latitude"].values)
    assert 0 < np.nanmax(d_lat) * 111.32e3 < 40


def test_georeference_checks_direct_against_the_target(l1b_raw, monkeypatch):
    import hypso.geometry.geometry as hgg
    monkeypatch.setattr(hgg, "geoid_height", lambda lat, lon: np.zeros(np.shape(lat)))
    tree = l1b_raw.tree.copy()
    lat0 = float(np.nanmean(georeference_l1b(tree)["latitude"].values))
    lon0 = float(np.nanmean(georeference_l1b(tree)["longitude"].values))
    tree.attrs.update(target_latitude=lat0, target_longitude=lon0)
    step = georeference_l1b(tree)["metadata/processing/georeference"].attrs
    assert step["direct_target_check"] == "passed" and step["direct_target_distance_km"] < 5
    tree.attrs.update(target_latitude=lat0 + 10.0)        # 1110 km from the centre, ~850 km from the swath
    step = georeference_l1b(tree)["metadata/processing/georeference"].attrs
    assert step["direct_target_check"] == "failed" and step["direct_target_distance_km"] > 500
    for key in ("target_latitude", "target_longitude"):
        tree.attrs.pop(key)
    step = georeference_l1b(tree)["metadata/processing/georeference"].attrs
    assert "direct_target_check" not in step


def test_experimental_calibration_end_to_end(l1a, tmp_path):
    # an experimental calibration (V3.1 with the V2 smile file) gives what mixing {"smile": "V2"} gives, and the product
    # says it is experimental, its ID, its base, its note, and each file's sha256 and git blob ID; a release says its
    # calYYYYMM ID
    from hypso.calibration import catalog
    from hypso.calibration.manifest import git_blob
    v2_smile = catalog.calibration_files("hypso2", version="V2")["smile"]
    spec = {"id": "exp-v2smile", "base": "cal202610", "smile": str(v2_smile), "note": "V3.1 with the V2 smile, a test"}
    exp = l1a_to_l1b(l1a.tree, "abs", version=spec)
    mixed = l1a_to_l1b(l1a.tree, "abs", version={"smile": "V2"})
    np.testing.assert_array_equal(exp.dataset["Lt"].values, mixed.dataset["Lt"].values)
    step = exp["metadata/processing/l1b"].attrs
    assert step["calibration_release"] == "exp-v2smile" and step["calibration_experimental"] == "yes"
    assert step["calibration_base_release"] == "cal202610" and step["calibration_note"] == "V3.1 with the V2 smile, a test"
    assert step["smile_git_blob"] == git_blob(v2_smile) and step["smile_file"] == Path(v2_smile).name
    release = l1a_to_l1b(l1a.tree, "abs", version="V3.1")["metadata/processing/l1b"].attrs
    assert release["calibration_release"] == "cal202610" and release["calibration_release_date"] == "2026-10-29"
    assert "calibration_experimental" not in release


def test_wavelength_scale_recorded(products, l1a, tmp_path):
    # L1B states the spectral calibration's wavelength scale (V2 here, likely vacuum), the later levels and the file
    # keep it; the lab calibration and an experimental spectral file state none
    from hypso.calibration import catalog
    from hypso.io.product import read_product, write_product
    for level in ("l1b_raw", "l1b", "l1c"):
        assert products[level].tree.attrs["wavelength_scale"] == "vacuum", level
        assert products[level].tree.attrs["wavelength_scale_status"].startswith("likely, not confirmed")
    write_product(products["l1c"].tree, tmp_path / "l1c.nc")
    assert read_product(tmp_path / "l1c.nc").attrs["wavelength_scale"] == "vacuum"
    assert "wavelength_scale" not in l1a_to_l1b(l1a.tree, "lab", version="V1").attrs
    spectral = catalog.calibration_files("hypso2", version="V3.1")["spectral"]
    spec = {"id": "exp-spectral", "base": "cal202610", "spectral": str(spectral), "note": "V3 spectral as a file, a test"}
    assert "wavelength_scale" not in l1a_to_l1b(l1a.tree, "abs", version=spec).attrs
