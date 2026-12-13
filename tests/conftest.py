"""Shared fixtures for the hypso-package test suite (plan §Verification).

Two kinds of tests live under tests/:

- Unit tests (test_sensors.py, test_io_schema_cf.py, test_ac_adapters.py,
  test_public_api.py) - no real data needed, run anywhere the package imports.
- Real-data tests (test_regression_real_capture.py, test_cf_format.py) - need
  the reference capture (HYPSO_DATA_AOC, found by find_data) and are skipped
  automatically when it isn't present (so the suite still runs in a fresh
  clone), per the approved plan.

The sys.path inserts mirror tests/baseline/compare_to_baseline.py so the suite
works both against an editable install (pip install -e hypso/) and a bare
checkout (the coefficient files in calibration_data/).
"""
import contextlib
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "hypso"))

def find_data(relative: str) -> Path:
    """A test dataset folder, e.g. ``HYPSO_DATA_AOC/aeronetvenice_...``, looked up under
    ``$HYPSO_TEST_DATA_ROOTS`` (os.pathsep-separated), then ~, ~/Datasets/STALE and ~/Datasets/REQUESTS
    (the user's datasets were reorganised into those on 2026-11-26). Returns the first that exists, else
    the path under ~ (so tests that need it skip with a readable reason)."""
    import os
    roots = [Path(r).expanduser() for r in os.environ.get("HYPSO_TEST_DATA_ROOTS", "").split(os.pathsep) if r]
    roots += [Path.home(), Path.home() / "Datasets" / "STALE", Path.home() / "Datasets" / "REQUESTS"]
    for root in roots:
        if (root / relative).exists():
            return root / relative
    return Path.home() / relative


CAPTURE_DIR = find_data("HYPSO_DATA_AOC/aeronetvenice_2025-03-04T10-38-05Z")
L1A_PATH = CAPTURE_DIR / "aeronetvenice_2025-03-04T10-38-05Z-l1a.nc"
LATS_PATH = CAPTURE_DIR / "processing-temp" / "latitudes_indirectgeoref.dat"
LONS_PATH = CAPTURE_DIR / "processing-temp" / "longitudes_indirectgeoref.dat"
COEFF_TYPE = "moved"
# The baseline (tests/baseline/baseline.json) was recorded with the pre-V3
# "moved" coefficients, which are coeff_type "moved", version "V2" in the
# versioned catalog (hypso/calibration/catalogs/hypso2/coefficients.yaml, ×48).
COEFF_VERSION = "V2"

BASELINE_PATH = Path(__file__).parent / "baseline" / "baseline.json"

requires_real_capture = pytest.mark.skipif(
    not L1A_PATH.is_file(),
    reason=f"reference capture not present at {L1A_PATH}",
)


@pytest.fixture(scope="session")
def products():
    """The reference capture through the public API, L1A -> L1C - the same
    chain tests/baseline/capture_baseline.py recorded baseline.json with
    (coeff_type moved / version V2 = the pre-V3 "moved" set, the same
    precomputed indirect-georeferencing lat/lon files). Built once per
    session (about a minute). The baseline predates the masking of bands the
    radiometric matrix does not fully cover (2026-12-13), so it is off here;
    test_processing checks it."""
    if not L1A_PATH.is_file():
        pytest.skip(f"reference capture not present at {L1A_PATH}")
    import hypso

    l1a = hypso.open(L1A_PATH)
    l1b_raw = l1a.calibrate(COEFF_TYPE, version=COEFF_VERSION, mask_uncalibrated=False)
    l1b = l1b_raw.georeference(latitudes=LATS_PATH, longitudes=LONS_PATH, direct=False)
    l1c = l1b.toa_reflectance()
    return {"l1a": l1a, "l1b_raw": l1b_raw, "l1b": l1b, "l1c": l1c}


@pytest.fixture(scope="session")
def l1a(products):
    return products["l1a"]


@pytest.fixture(scope="session")
def l1b_raw(products):
    return products["l1b_raw"]


@pytest.fixture(scope="session")
def l1b(products):
    return products["l1b"]


@pytest.fixture(scope="session")
def l1c(products):
    return products["l1c"]


@pytest.fixture(scope="session")
def written_nc_files(products, tmp_path_factory):
    """One file per level written by Product.write (L1A converted from the
    ground-station file, an L1B without and one with geometry, L1C, and a DPS L2A), for format assertions."""
    out_dir = tmp_path_factory.mktemp("nc_out")
    files = {level: product.write(out_dir=out_dir, label="radiance" if level == "l1b_raw" else None)
             for level, product in products.items()}
    files["l2a"] = products["l1c"].correct_atmosphere("dps").write(out_dir=out_dir)
    return files


def open_old_levels(path, **selection):
    """A production file with the levels from before format 3.0 (L1C georeferenced radiance, L1D
    reflectance; refused by hypso.open), as the Product of the level that holds the same now."""
    from unittest import mock
    import hypso
    from hypso.io.product import read_product
    with mock.patch("hypso.io.product._check_level"):
        tree = read_product(path, **selection)
    tree.attrs["processing_level"] = {"L1C": "L1B", "L1D": "L1C"}.get(tree.attrs["processing_level"],
                                                                      tree.attrs["processing_level"])
    return hypso.Product(tree)


@contextlib.contextmanager
def legacy_srf_modelling():
    """The SRF modelling before ×92 (production before 11756523): band FWHM
    from the nearest table line and Gaussian SRFs over +/-3 sigma. For
    comparisons against files made that way (baseline.json, production
    reprocess files)."""
    import hypso.srf.response as response
    from hypso.processing.capture import CaptureParams

    def nearest(self, wavelengths):
        lines, values = (self.fwhm_table if self.fwhm_table is not None
                         else (self.sensor_profile.fwhm_lookup_wl, self.sensor_profile.fwhm_lookup_fwhm))
        lines = np.asarray(lines)
        return np.array([values[np.argmin(np.abs(w - lines))] for w in np.asarray(wavelengths)], dtype=float)

    saved = CaptureParams.fwhm, response.SRF_N_SIGMA
    CaptureParams.fwhm, response.SRF_N_SIGMA = nearest, 3
    try:
        yield
    finally:
        CaptureParams.fwhm, response.SRF_N_SIGMA = saved
