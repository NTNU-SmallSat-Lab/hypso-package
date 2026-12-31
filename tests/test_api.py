"""hypso.open / hypso.Product - the public API (REFACTOR_PROGRESS.md ×50)."""
import json
from pathlib import Path

import numpy as np
import pytest

import hypso
from conftest import COEFF_TYPE, COEFF_VERSION, L1A_PATH, LATS_PATH, LONS_PATH, requires_real_capture, find_data

pytestmark = requires_real_capture


def test_product_is_immutable(l1a):
    l1b_raw = l1a.calibrate()
    assert l1a.level == "L1A" and l1b_raw.level == "L1B"
    with pytest.raises(AttributeError):
        l1a.level = "L1B"
    tree = l1a.tree
    tree.attrs["processing_level"] = "X"
    assert l1a.level == "L1A"


def test_contents(l1c):
    assert l1c.level == "L1C" and l1c.sat_id == "HYPSO-2" and l1c.target == "aeronetvenice"
    assert l1c.cube.name == "rhot" and l1c.cube.dims == ("lines", "samples", "bands")
    assert {"latitude", "longitude", "solar_zenith"} <= set(l1c.geometry.data_vars)
    assert l1c.flags == {}
    assert [s["step"] for s in l1c.provenance] == ["l1b", "georeference", "l1c"]
    assert l1c.provenance[0]["coefficient_release"] == COEFF_VERSION
    assert "rhot" in repr(l1c)


def test_wrong_level_explains(l1a):
    with pytest.raises(ValueError, match=r'needs an L1B product, this one is L1A: use \.to\("L1B"\) first'):
        l1a.toa_reflectance()


def test_to_runs_missing_steps(l1a, l1c):
    via_to = l1a.to("L1C", calibrate={"coeff_type": COEFF_TYPE, "version": COEFF_VERSION},
                    georeference={"latitudes": LATS_PATH, "longitudes": LONS_PATH, "direct": False})
    np.testing.assert_array_equal(via_to.cube.values, l1c.cube.values)
    with pytest.raises(ValueError):
        l1c.to("L1B")


def test_l1b_with_and_without_geolocation(l1a, l1b_raw, l1b, l1c, tmp_path, caplog):
    assert not l1b_raw.is_georeferenced and l1b.is_georeferenced and l1c.is_georeferenced
    caplog.set_level("WARNING", logger="hypso")

    # a normal chain, in memory and written, warns nowhere
    chain = l1a.calibrate(COEFF_TYPE, version=COEFF_VERSION).georeference(latitudes=LATS_PATH, longitudes=LONS_PATH,
                                                                         direct=False)
    path = chain.write(out_dir=tmp_path)
    assert "without geolocation" not in caplog.text
    assert path.name == "HYPSO2_HSI.20250304T103805.aeronetvenice.L1B.nc"
    reopened = hypso.open(path)
    assert reopened.is_georeferenced and reopened.tree.attrs["georeferenced"] == "true"
    assert reopened.tree.attrs["title"].endswith("(georeferenced)")
    assert "georeferenced" not in reopened.toa_reflectance().tree.attrs

    # radiance only: written with a warning
    raw_path = l1b_raw.write(out_dir=tmp_path, label="radiance")
    assert "without geolocation" in caplog.text and "georeference()" in caplog.text
    raw = hypso.open(raw_path)
    assert not raw.is_georeferenced and raw.tree.attrs["georeferenced"] == "false"
    np.testing.assert_allclose(raw.cube.values, l1b.cube.values, rtol=5e-5)

    for use in (lambda p: p.toa_reflectance(), lambda p: p.regrid()):
        with pytest.raises(ValueError, match=r"run georeference\(\) first"):
            use(l1b_raw)
    with pytest.raises(ValueError, match="geolocation"):
        l1b_raw.window(45.3, 12.5)
    with pytest.raises(ValueError, match="sensor geometry"):
        l1b.regrid().georeference()
    # georeferencing a reopened radiance file gives the same geometry
    again = raw.georeference(latitudes=LATS_PATH, longitudes=LONS_PATH, direct=False)
    np.testing.assert_array_equal(again.geometry["solar_zenith"].values, l1b.geometry["solar_zenith"].values)


def test_to_and_georeferencing(l1a, l1b_raw, l1b, l1c, caplog):
    caplog.set_level("WARNING", logger="hypso")
    calibrate = {"coeff_type": COEFF_TYPE, "version": COEFF_VERSION}
    georeference = {"latitudes": LATS_PATH, "longitudes": LONS_PATH, "direct": False}
    assert l1a.to("L1B", calibrate=calibrate, georeference=georeference).is_georeferenced
    assert l1b_raw.to("L1B", georeference=georeference).is_georeferenced
    np.testing.assert_array_equal(l1b_raw.to("L1C", georeference=georeference).cube.values, l1c.cube.values)
    np.testing.assert_array_equal(l1b.to("L1C", georeference=False).cube.values, l1c.cube.values)    # nothing to skip
    assert "without geolocation" not in caplog.text
    assert not l1a.to("L1B", calibrate=calibrate, georeference=False).is_georeferenced
    assert "without geolocation" in caplog.text
    for product in (l1a, l1b_raw):
        with pytest.raises(ValueError, match="needs geolocation"):
            product.to("L1C", georeference=False)


def test_write_names_and_round_trips(l1c, tmp_path):
    path = l1c.write(out_dir=tmp_path)
    assert path.name == "HYPSO2_HSI.20250304T103805.aeronetvenice.L1C.nc"
    reopened = hypso.open(path)
    assert reopened.level == "L1C"
    # bands keep 14 significant bits by default (×71)
    np.testing.assert_allclose(reopened.cube.values, l1c.cube.values, rtol=5e-5)
    assert [s["step"] for s in reopened.provenance] == ["l1b", "georeference", "l1c"]
    assert path.with_name(l1c.filename(label="test")).name.endswith(".L1C.test.nc")


# Production outputs for the reference capture (HYPSO_DATA_AOC_REPROCESS_AULUS2):
# the fake AC runners below return these real tool outputs, and the L2A
# products are compared against the production L2A files made from them.
REPROCESS_DIR = find_data("HYPSO_DATA_AOC_REPROCESS_AULUS2/aeronetvenice_2025-03-04T10-38-05Z")
POLYMER_OUTPUT = REPROCESS_DIR / "polymer" / "aeronetvenice_2025-03-04T10-38-05Z-moved_unmasked-l1c.polymer.nc"
ACOLITE_OUTPUTS = {s: REPROCESS_DIR / "acolite" / f"HYPSO2_2025_03_04_10_38_05_{s}.nc" for s in ("L2R", "L2W")}
OCSMART_OUTPUT = REPROCESS_DIR / "HYPSO_HSI_aeronetvenice_2025-03-04T10-38-05Z-l1d_L2_OCSMART.h5"
requires_ac_outputs = pytest.mark.skipif(not REPROCESS_DIR.is_dir(), reason=f"AC outputs not present at {REPROCESS_DIR}")


def _production_l2a(method):
    return hypso.open(REPROCESS_DIR / f"aeronetvenice_2025-03-04T10-38-05Z-moved_unmasked-l2a-{method}.nc")


def _assert_same_cube(l2a, production, scale=1.0, without=()):
    """without: bands NaN in l2a and left out of the comparison (ACOLITE's bands without input, NaN since 2026-12-28)."""
    np.testing.assert_array_equal(l2a.wavelengths, production.wavelengths)
    expected = production.cube.values * scale
    if len(without):
        assert np.isnan(l2a.cube.values[..., without]).all()
        expected = expected.copy()
        expected[..., without] = np.nan
    np.testing.assert_allclose(l2a.cube.values, expected, rtol=1e-6, equal_nan=True)


def test_quantization(l1c, tmp_path):
    import netCDF4 as nc
    exact = l1c.cube.values.astype(np.float32)
    lossless = hypso.open(l1c.write(out_dir=tmp_path, label="lossless", significant_bits=None))
    np.testing.assert_array_equal(lossless.cube.values, exact)
    path = l1c.write(out_dir=tmp_path)
    quantized = hypso.open(path).cube.values
    np.testing.assert_allclose(quantized, exact, rtol=5e-5)
    assert not np.array_equal(quantized, exact)
    # NaN survives (GranularBitRound would turn it into -0.0) and rewriting changes nothing
    tree = l1c.tree
    root = tree.to_dataset(inherit=False)
    values = root["rhot"].values.copy()          # .tree shares arrays: never modify them in place
    values[:5] = np.nan
    root["rhot"] = root["rhot"].copy(data=values)
    tree.dataset = root
    with_nan = hypso.open(hypso.Product(tree).write(out_dir=tmp_path, label="nan"))
    assert np.isnan(with_nan.cube.values[:5]).all()
    again = hypso.open(with_nan.write(out_dir=tmp_path, label="nan2")).cube.values
    np.testing.assert_array_equal(again, with_nan.cube.values)
    with nc.Dataset(path) as f:
        assert f.band_quantization == "BitRound, 14 significant bits (max relative error 3.1e-05)"
    with nc.Dataset(tmp_path / l1c.filename(label="lossless")) as f:
        assert f.band_quantization == "none (lossless)"


def test_dps(l1c):
    # Dark pixel subtraction: per-band minimum subtracted, clipped at 0; a
    # surface reflectance, rhos (2026-10-28; 2026-10-26 to -28 it was divided
    # by pi and stored as Rrs).
    l2a = l1c.correct_atmosphere("dps")
    cube = l1c.cube.values
    expected = np.clip(cube - cube.min(axis=(0, 1)), 0, None)
    # bands without input (no positive value anywhere, e.g. those L1B zeroes) are NaN, not 0
    empty = np.flatnonzero(~(cube > 0).any(axis=(0, 1)))
    assert empty.size and empty.max() < 10
    expected[..., empty] = np.nan
    np.testing.assert_allclose(l2a.cube.values, expected, rtol=1e-6)
    assert json.loads(l2a.provenance[-1]["bands_without_input"]) == empty.tolist()
    assert l2a.level == "L2A" and l2a.cube.name == "rhos" and l2a.atmospheric_correction == "dps"
    assert l2a.filename() == "HYPSO2_HSI.20250304T103805.aeronetvenice.L2A.RHOS.dps.nc"
    assert l2a.tree.attrs["l2a_quantity"] == "RHOS"
    assert [s["step"] for s in l2a.provenance][-1] == "l2a_dps"
    assert "latitude" in l2a.geometry


def test_dps_masked_ignores_flagged_pixels(l1c):
    from hypso.masks.flags import FLAGS_NAME, encode_flags
    land = np.zeros(l1c.cube.shape[:2], bool)
    land[:100] = True
    tree = l1c.tree
    root = tree.to_dataset(inherit=False)
    root[FLAGS_NAME] = encode_flags({"land": land})
    tree.dataset = root
    flagged = hypso.Product(tree)
    l2a = flagged.correct_atmosphere("dps", masked=True)
    assert np.isnan(l2a.cube.values[:100]).all()
    has_input = (l1c.cube.values > 0).any(axis=(0, 1))
    assert not np.isnan(l2a.cube.values[100:][..., has_input]).any()
    dark = np.nanmin(np.where(land[..., None], np.nan, l1c.cube.values), axis=(0, 1))
    np.testing.assert_allclose(l2a.cube.values[100:][..., has_input],
                               np.clip(l1c.cube.values[100:] - dark, 0, None)[..., has_input], rtol=1e-6)
    with pytest.raises(ValueError, match="pixel_flags"):
        l1c.correct_atmosphere("dps", masked=True)


def test_l2a_written_attributes(l1c, tmp_path):
    import netCDF4 as nc
    from hypso.io.cf import L2A_PRODUCTS
    path = l1c.correct_atmosphere("dps").write(out_dir=tmp_path)
    with nc.Dataset(path) as f:
        band = f[next(v for v in f.variables if v.startswith("rhos_"))]
        assert band.units == "1" and band.long_name.startswith("Surface Reflectance")
        assert f.l2a_quantity == "RHOS"
    # Rrs products (Polymer, ACOLITE L2W, OC-SMART) get the CF standard name
    assert L2A_PRODUCTS["Rrs"]["units"] == "sr-1"
    assert L2A_PRODUCTS["Rrs"]["standard_name"] == ("surface_ratio_of_upwelling_radiance_emerging_from_sea_water_"
                                                    "to_downwelling_radiative_flux_in_air")


def test_correct_atmosphere_level_and_method_errors(l1a, l1c):
    with pytest.raises(ValueError, match="needs an L1C"):
        l1a.correct_atmosphere("dps")
    with pytest.raises(ValueError, match="unknown method"):
        l1c.correct_atmosphere("magic")


def _fake_polymer(monkeypatch, calls):
    """Stands in for the Polymer subprocess: checks the staged input and
    returns the real Polymer v2 output for this capture."""
    import shutil
    import hypso.processing.atmospheric as atmospheric

    def run(python_path, driver_module, config, tool_name, extra_env=None):
        assert driver_module == "hypso.ac.adapters._polymer_driver" and tool_name == "polymer"
        calls.append({"config": config, "env": extra_env, "staged": hypso.open(config["polymer_l1_input_nc_file"])})
        out = Path(config["polymer_output_dir"]) / "raw.polymer.nc"
        shutil.copy(POLYMER_OUTPUT, out)
        return {"status": "ok", "output_file": str(out)}

    monkeypatch.setattr(atmospheric, "run_subprocess_driver", run)


POLYMER_CONFIG = {"polymer": {"base_path": "/opt/polymer", "polymer_path": "/opt/polymer/polymer", "version": "v2",
                              "settings": {"band_cloudmask": 790}}}


@requires_ac_outputs
def test_polymer_mocked(l1b, monkeypatch, tmp_path):
    import netCDF4 as nc
    from hypso.processing.atmospheric import POLYMER_FLAGS
    calls = []
    _fake_polymer(monkeypatch, calls)
    l2a = l1b.correct_atmosphere("polymer", config=POLYMER_CONFIG, settings={"bands_corr": [448, 660]},
                                 work_dir=tmp_path / "work")
    staged = calls[0]["staged"]
    assert staged.level == "L1B"
    assert any(n.startswith("Band_") for n in staged.tree["metadata/srf"].dataset.data_vars)   # SRFs added
    assert calls[0]["config"]["polymer_settings"] == {"band_cloudmask": 790, "bands_corr": [448, 660]}
    assert (tmp_path / "work").is_dir()                                                           # kept

    # Polymer's rho_w (the production file's cube) divided by pi: Rrs
    assert l2a.level == "L2A" and l2a.cube.name == "Rrs" and l2a.atmospheric_correction == "polymer"
    _assert_same_cube(l2a, _production_l2a("polymer"), scale=1 / np.pi)
    step = l2a.provenance[-1]
    assert step["step"] == "l2a_polymer" and step["ac_tool"] == "polymer" and step["ac_version"] == "v2"
    assert '"band_cloudmask": 790' in step["settings_effective"] and "bands_corr" in step["settings_user"]
    assert step["input_level"] == "L1B" and step["bands_returned"] == 113
    assert l2a.filename().endswith(".L2A.RRS.polymer.nc") and l2a.tree.attrs["l2a_quantity"] == "RRS"
    assert step["converted"] == "Rrs = rho_w / pi"

    # 2D products: chla = 10**logchl (linear, mg m-3) and Polymer's own flags
    variables = l2a.variables
    assert {"chla", "logfb", "SPM", "Rgli", "Rnir", "polymer_flags"} <= set(variables)
    assert set(l2a.tool_products()) == {"BGC"}                        # chla, SPM -> L2B (x88, x102)
    with nc.Dataset(POLYMER_OUTPUT) as f:
        logchl, flags = f["logchl"][:], f["flags"][:]
    np.testing.assert_allclose(variables["chla"].values, np.ma.filled(10.0 ** logchl.astype(np.float64), np.nan),
                               rtol=1e-5, equal_nan=True)
    assert variables["chla"].attrs["units"] == "mg m-3"
    np.testing.assert_array_equal(variables["polymer_flags"].values, flags)
    assert variables["polymer_flags"].attrs["flag_meanings"].split() == list(POLYMER_FLAGS)
    np.testing.assert_allclose(variables["chla"].values, _production_l2a("polymer").variables["chla"].values,
                               rtol=1e-5, equal_nan=True)

    # and they survive writing: chla in the L2B file next to the L2A (x88), flags in both
    reread = hypso.open(l2a.write(out_dir=tmp_path))
    assert "chla" not in reread.variables
    assert reread.variables["polymer_flags"].dtype == flags.dtype
    assert reread.variables["polymer_flags"].attrs["flag_meanings"] == variables["polymer_flags"].attrs["flag_meanings"]
    chl = hypso.open(tmp_path / l2a.tool_products()["BGC"].filename())
    assert chl.variables["chla"].attrs["standard_name"] == "mass_concentration_of_chlorophyll_a_in_sea_water"
    assert chl.variables["polymer_flags"].dtype == flags.dtype


@requires_ac_outputs
def test_polymer_masked_input_and_temp_cleanup(l1b, monkeypatch):
    from hypso.masks.flags import FLAGS_NAME, encode_flags
    calls = []
    _fake_polymer(monkeypatch, calls)
    land = np.zeros(l1b.cube.shape[:2], bool)
    land[:50] = True
    tree = l1b.tree
    root = tree.to_dataset(inherit=False)
    root[FLAGS_NAME] = encode_flags({"land": land})
    tree.dataset = root
    l2a = hypso.Product(tree).correct_atmosphere("polymer", masked=True, config=POLYMER_CONFIG)
    staged = calls[0]["staged"]
    assert staged.level == "L1B"
    assert np.isnan(staged.cube.values[:50]).all() and not np.isnan(staged.cube.values[50:]).any()
    np.testing.assert_array_equal(staged.cube.values[50:], l1b.cube.values[50:].astype(np.float32))   # lossless
    assert not Path(calls[0]["config"]["polymer_output_dir"]).exists()   # temporary work_dir removed
    assert l2a.flags["land"].values[:50].all()


@requires_ac_outputs
def test_polymer_data_folders_and_parts(l1b, monkeypatch, tmp_path):
    calls = []
    _fake_polymer(monkeypatch, calls)
    config = {"polymer": {**POLYMER_CONFIG["polymer"], "auxdata_path": str(tmp_path / "aux"),
                          "ancillary_path": str(tmp_path / "anc"), "eotools_path": str(tmp_path), "core_path": str(tmp_path)}}
    l2a = l1b.correct_atmosphere("polymer", config=config, work_dir=tmp_path / "work")
    env = calls[0]["env"]
    assert env == {"DIR_POLYMER_AUXDATA": str(tmp_path / "aux"), "DIR_DATA": str(tmp_path / "aux"),
                   "DIR_POLYMER_ANCILLARY": str(tmp_path / "anc"), "DIR_ANCILLARY": str(tmp_path / "anc")}
    assert (tmp_path / "anc").is_dir()                                       # made for the downloads
    step = l2a.provenance[-1]
    assert {"ac_eotools_git_commit", "ac_core_git_commit"} <= set(step)
    assert str(tmp_path / "aux") in step["settings_effective"]
    calls.clear()
    l1b.correct_atmosphere("polymer", config=POLYMER_CONFIG, work_dir=tmp_path / "work2")
    assert calls[0]["env"] is None                                           # nothing set without the keys


@pytest.mark.parametrize("method", ["polymer", "acolite"])
def test_polymer_and_acolite_take_l1b(l1c, method):
    with pytest.raises(ValueError, match="needs an L1B"):
        l1c.correct_atmosphere(method, config={method: {}})


def test_polymer_needs_configuration(l1b, monkeypatch):
    import hypso.processing.atmospheric as atmospheric
    monkeypatch.setattr(atmospheric, "_NOT_PORTED", ())
    monkeypatch.delenv("HYPSO_AC_CONFIG", raising=False)
    with pytest.raises(ValueError, match="HYPSO_AC_CONFIG"):
        l1b.correct_atmosphere("polymer")
    with pytest.raises(ValueError, match="no 'polymer' section"):
        l1b.correct_atmosphere("polymer", config={"acolite": {}})


def _fake_acolite(monkeypatch, calls):
    """Stands in for the ACOLITE subprocess: returns the real L2R/L2W
    outputs for this capture."""
    import shutil
    import hypso.processing.atmospheric as atmospheric

    def run(python_path, driver_module, config, tool_name):
        assert driver_module == "hypso.ac.adapters._acolite_driver" and tool_name == "acolite"
        overrides = config["settings_overrides"]
        calls.append({"config": config, "staged": hypso.open(overrides["inputfile"])})
        for path in ACOLITE_OUTPUTS.values():
            shutil.copy(path, Path(overrides["output"]) / path.name)
        return {"status": "ok", "settings": {**overrides, "dsf_wave_range": "450,800", "sensor": config["sensor"]}}

    monkeypatch.setattr(atmospheric, "run_subprocess_driver", run)


ACOLITE_CONFIG = {"acolite": {"path": "/opt/acolite", "settings": {"dsf_aot_estimate": "tiled"}}}


@requires_ac_outputs
def test_acolite_mocked(l1b, monkeypatch, tmp_path):
    import netCDF4 as nc
    import hypso.processing.atmospheric as atmospheric
    calls = []
    _fake_acolite(monkeypatch, calls)
    work = tmp_path / "work"
    l2w = l1b.correct_atmosphere("acolite", config=ACOLITE_CONFIG, work_dir=work)
    config = calls[0]["config"]
    assert config["sensor"] == "HYPSO2" and calls[0]["staged"].level == "L1B"
    assert config["settings_overrides"]["dsf_aot_estimate"] == "tiled"        # config settings applied
    assert config["settings_overrides"]["l2w_parameters"][0] == "Rrs_*"       # adapter defaults kept
    assert l2w.cube.name == "Rrs" and l2w.atmospheric_correction == "acolite_l2w"
    empty = atmospheric._bands_without_input(l1b.tree)          # zero radiance: below the calibrated columns, band 6
    assert len(empty) and l2w.provenance[-1]["bands_without_input"]
    _assert_same_cube(l2w, _production_l2a("acolite_l2w"), without=empty)
    step = l2w.provenance[-1]
    assert step["step"] == "l2a_acolite_l2w" and step["ac_tool"] == "acolite" and step["ac_version"] == "git checkout"
    assert '"dsf_wave_range": "450,800"' in step["settings_effective"]        # what ACOLITE reported
    assert l2w.filename().endswith(".L2A.RRS.acolite.nc")

    # L2W's 2D products and flags, with CF standard names where ACOLITE's aren't
    variables = l2w.variables
    assert {"acolite_l2_flags", "SPM_Nechad2010_664", "chl_re_mishra", "ndci"} <= set(variables)
    assert set(l2w.tool_products()["BGC"].variables.data_vars) >= {"chl_re_mishra", "ndci", "SPM_Nechad2010_664",
                                                                   "acolite_l2_flags"}
    with nc.Dataset(ACOLITE_OUTPUTS["L2W"]) as f:
        np.testing.assert_array_equal(variables["acolite_l2_flags"].values, f["l2_flags"][:])
    chl = variables["chl_re_mishra"].attrs
    assert chl["standard_name"] == "mass_concentration_of_chlorophyll_a_in_sea_water"
    assert chl["source_standard_name"] == "mass_concentration_of_chlorophyll_a_in_water"
    assert "standard_name" not in variables["ndci"].attrs                       # not a CF name
    np.testing.assert_allclose(variables["chl_re_mishra"].values,
                               _production_l2a("acolite_l2w").variables["chl_re_mishra"].values,
                               rtol=1e-6, equal_nan=True)

    # L2R from the same run: no second ACOLITE run, no 2D products
    l2r = l1b.correct_atmosphere("acolite", output="l2r", config=ACOLITE_CONFIG, work_dir=work, reuse_output=True)
    assert len(calls) == 1
    assert l2r.cube.name == "rhos" and l2r.atmospheric_correction == "acolite_l2r"
    _assert_same_cube(l2r, _production_l2a("acolite_l2r"), without=empty)
    assert l2r.provenance[-1]["reused_output"] == "true"
    assert l2r.filename().endswith(".L2A.RHOS.acolite.nc")
    with pytest.raises(ValueError, match="output must be"):
        l1b.correct_atmosphere("acolite", output="l3", config=ACOLITE_CONFIG)


# Stands in for OCSMART.py: checks the staged input against the
# OCSMART_Input.txt paths and copies the real OC-SMART output into l2_path.
FAKE_OCSMART = r"""
import shutil
from pathlib import Path
cfg = dict(line.split(" = ", 1) for line in Path("OCSMART_Input.txt").read_text().splitlines() if " = " in line)
l1b, l2 = Path(cfg["l1b_path"].strip()), Path(cfg["l2_path"].strip())
staged = sorted(l1b.glob("*.nc"))
assert len(staged) == 1 and staged[0].name.startswith(EXPECTED_PREFIX + "_"), staged
assert "hypso_water_mask" not in cfg, cfg           # no OC-SMART setting: the reader uses pixel_flags
import h5py
with h5py.File(staged[0], "r") as f:
    flags = f["pixel_flags"].attrs["flag_meanings"] if "pixel_flags" in f else None
flags = (flags.decode() if isinstance(flags, bytes) else flags).split() if flags is not None else None
assert flags == EXPECTED_FLAGS, (flags, EXPECTED_FLAGS)
print("fake OC-SMART processing", staged[0].name)
shutil.copy(REAL_OUTPUT, l2 / staged[0].name.replace(".nc", "_L2_OCSMART.h5"))
"""


def _as_release(product, release):
    """A copy of product recording the calibration release release."""
    from hypso.api import Product
    tree = product.tree
    tree["metadata/processing/l1b"].attrs["coefficient_release"] = release
    return Product(tree)


@pytest.mark.parametrize("release", ["V3.1", "V2", None])
def test_ocsmart_needs_v31v2spec(l1c, release):
    # OC-SMART always takes V3.1v2spec: any other release, or none recorded, is refused before it runs
    tree = l1c.tree
    if release is None:
        tree["metadata/processing/l1b"].attrs.pop("coefficient_release", None)
    else:
        tree["metadata/processing/l1b"].attrs["coefficient_release"] = release
    from hypso.api import Product
    with pytest.raises(ValueError, match="V3.1v2spec"):
        Product(tree).correct_atmosphere("ocsmart", config={"ocsmart": {"dir": "/nonexistent"}})


@requires_ac_outputs
@pytest.mark.parametrize("per_satellite, masked", [(False, False), (True, False), (True, True)],
                         ids=["v2.6.3", "fork", "fork-masked"])
def test_ocsmart_with_fake_installation(l1c, tmp_path, per_satellite, masked):
    # v2.6.3 knows one sensor HYPSO_HSI; the fork's hypso-refactor branch has
    # HYPSO1_HSI / HYPSO2_HSI, recognised by its sensorinfo files.
    install = tmp_path / "OCSMART_Linux_v2.6.3"
    install.mkdir()
    prefix = "HYPSO2_HSI" if per_satellite else "HYPSO_HSI"
    if per_satellite:
        (install / "auxdata" / "sensorinfo").mkdir(parents=True)
        (install / "auxdata" / "sensorinfo" / "HYPSO2_HSI.txt").write_text("")
    # masked input carries the applied flags in pixel_flags (the fork's HYPSO reader takes its
    # land/water mask from them, so lakes are water); unmasked input carries none
    expected_flags = ["land"] if masked else None
    (install / "OCSMART.py").write_text(f"REAL_OUTPUT = {str(OCSMART_OUTPUT)!r}\nEXPECTED_PREFIX = {prefix!r}\n"
                                        f"EXPECTED_FLAGS = {expected_flags!r}\n" + FAKE_OCSMART)
    (install / "OCSMART_Input.txt").write_text("original contents\n")
    config = {"ocsmart": {"dir": str(install), "python": __import__("sys").executable}}

    source = l1c.with_masks(land=np.zeros(l1c.cube.shape[:2], bool)) if masked else l1c
    source = _as_release(source, "V3.1v2spec")     # the fixture is V2; the fake installation ignores the input
    l2a = source.correct_atmosphere("ocsmart", masked=masked, config=config, work_dir=tmp_path / "work")
    assert (install / "OCSMART_Input.txt").read_text() == "original contents\n"     # restored
    assert (install / ".OCSMART_Input.lock").exists()                              # pipeline's lock file
    output = tmp_path / "work" / "ocsmart" / f"{prefix}_aeronetvenice_2025-03-04T10-38-05Z-l1c_L2_OCSMART.h5"
    assert output.is_file()
    assert l2a.cube.name == "Rrs" and l2a.atmospheric_correction == "ocsmart"
    _assert_same_cube(l2a, _production_l2a("ocsmart"))
    step = l2a.provenance[-1]
    assert step["ac_tool"] == "ocsmart" and step["ac_version"] == "v2.6.3"
    assert step["bands_returned"] == int((~np.isnan(l2a.cube.values).all(axis=(0, 1))).sum())
    assert l2a.filename().endswith(".L2A.RRS.ocsmart.nc")

    variables = l2a.variables
    assert {"chlor_a_oci", "chlor_a_yoc", "ocsmart_l2_flags"} <= set(variables)
    assert l2a.tool_products()["BGC"].filename().endswith(".L2B.BGC.ocsmart.nc")
    assert not {"Latitude", "Solar_zenith"} & set(variables)
    assert variables["chlor_a_oci"].attrs["units"] == "mg m-3"
    assert variables["ocsmart_l2_flags"].dtype.kind == "i"
    production = _production_l2a("ocsmart").variables
    for name in ("chlor_a_oci", "chlor_a_yoc"):
        np.testing.assert_allclose(variables[name].values, production[name].values, rtol=1e-6, equal_nan=True)


def test_ocsmart_errors(l1c, tmp_path):
    from hypso.ac.adapters.base import ACRunError
    install = tmp_path / "ocsmart_install"
    install.mkdir()
    (install / "OCSMART.py").write_text("print('no output written')\n")
    config = {"ocsmart": {"dir": str(install), "python": __import__("sys").executable}}
    l1c = _as_release(l1c, "V3.1v2spec")
    with pytest.raises(ValueError, match="contains '.'"):
        l1c.correct_atmosphere("ocsmart", config=config, work_dir=tmp_path / "work.v2")
    with pytest.raises(ACRunError, match="no OC-SMART output"):
        l1c.correct_atmosphere("ocsmart", config=config, work_dir=tmp_path / "work")
    (install / "OCSMART.py").write_text("raise SystemExit(3)\n")
    with pytest.raises(ACRunError):
        l1c.correct_atmosphere("ocsmart", config=config, work_dir=tmp_path / "work2")


def test_with_masks_and_variables_round_trip(l1c, tmp_path):
    import xarray as xr
    land = np.zeros(l1c.cube.shape[:2], bool)
    land[:20] = True
    cloud = np.zeros_like(land)
    cloud[:, :30] = True
    masked = l1c.with_masks(land=land, descriptions={"land": "test land"}).with_masks(cloud=cloud)
    assert list(masked.flags) == ["land", "cloud"] and l1c.flags == {}
    np.testing.assert_array_equal(masked.flags["land"].values, land)
    with_var = masked.with_variables(ndwi=xr.DataArray(np.ones(land.shape, np.float32), dims=("lines", "samples"),
                                                       attrs={"units": "1", "long_name": "test index"}))
    back = hypso.open(with_var.write(out_dir=tmp_path))
    assert list(back.variables.data_vars) == ["ndwi"] and back.variables["ndwi"].attrs["long_name"] == "test index"
    assert list(back.flags) == ["land", "cloud"]
    assert "test land" in back.tree.dataset["pixel_flags"].attrs["comment"]
    with pytest.raises(ValueError, match="already"):
        l1c.with_variables(latitude=np.zeros(land.shape))
    with pytest.raises(ValueError, match="shape"):
        l1c.with_variables(bad=np.zeros((2, 2)))


def test_spectrum_pixel_resolution(l1c):
    line, sample = l1c.pixel(45.314, 12.508)
    spectrum = l1c.spectrum(45.314, 12.508)
    assert spectrum.dims == ("bands",) and "radiation_wavelength" in spectrum.coords
    np.testing.assert_array_equal(spectrum.values, l1c.cube.values[line, sample])
    np.testing.assert_array_equal(l1c.spectrum(line=3, sample=4).values, l1c.cube.values[3, 4])
    # same ground resolution the capture-object API computed (876.38 m on this capture)
    assert abs(l1c.resolution - 876.3778) < 0.01


def test_window(l1c):
    site = (45.3139, 12.5083)
    line, sample = l1c.pixel(*site)
    w = l1c.window(*site, size=5)
    box = l1c.cube.values[line - 2:line + 3, sample - 2:sample + 3].astype(np.float64)   # window() works in float64
    assert w.attrs["box_size"] == "5x5" and w.attrs["box_pixel_count"] == 25
    assert (w.attrs["center_line"], w.attrs["center_sample"]) == (line, sample) and w.attrs["center_distance_m"] < 500
    np.testing.assert_allclose(w["mean"].values, box.mean(axis=(0, 1)))
    np.testing.assert_allclose(w["cv"].values, box.std(axis=(0, 1)) / np.median(box, axis=(0, 1)))
    in_range = (l1c.wavelengths >= 405) & (l1c.wavelengths <= 570)
    assert np.isclose(w.attrs["cv_median"], np.median(w["cv"].values[in_range]))
    assert w.attrs["pixel_valid"] == 25 and 0 < w.attrs["mean_solar_zenith"] < 90
    # flagged pixels are left out
    land = np.zeros(l1c.cube.shape[:2], bool)
    land[line - 2] = True
    masked = l1c.with_masks(land=land).window(*site, size=5, exclude_flags=["land"])
    assert masked.attrs["pixel_valid"] == 20
    np.testing.assert_allclose(masked["mean"].values, box[1:].mean(axis=(0, 1)))
    # clipped at the image edge
    corner = l1c.window(float(l1c.geometry["latitude"].values[0, 0]),
                        float(l1c.geometry["longitude"].values[0, 0]), size=3)
    assert corner.attrs["box_size"] == "2x2"
    with pytest.raises(ValueError, match="odd"):
        l1c.window(*site, size=4)
    with pytest.raises(ValueError, match="unknown flags"):
        l1c.with_masks(land=land).window(*site, exclude_flags=["cloud"])


def test_resample_and_satpy(l1c, tmp_path):
    from pyresample.geometry import AreaDefinition
    from satpy import Scene
    area = AreaDefinition("t", "t", "t", "EPSG:4326", 60, 40, (12.3, 45.2, 12.7, 45.45))
    land = np.zeros(l1c.cube.shape[:2], bool)
    land[:20] = True
    ds = l1c.with_masks(land=land).resample(area)
    assert ds["rhot"].shape == (40, 60, 120) and ds["flag_land"].dtype == bool
    assert np.isfinite(ds["rhot"].values[:, :, 50]).all()
    assert len(l1c.to_satpy().keys()) == 120
    # the Satpy reader plugin reads current-format file names
    scene = Scene(filenames=[str(l1c.write(out_dir=tmp_path))], reader="hypso_l1c")
    assert "rhot_413" in scene.available_dataset_names()


def test_resample_bilinear_and_swath_target(l1c):
    from pyresample.geometry import AreaDefinition
    area = AreaDefinition("t", "t", "t", "EPSG:4326", 60, 40, (12.3, 45.2, 12.7, 45.45))
    nearest, bilinear = l1c.resample(area), l1c.resample(area, method="bilinear")
    assert bilinear.attrs["resample_method"] == "bilinear"
    np.testing.assert_allclose(np.nanmean(bilinear["rhot"].values), np.nanmean(nearest["rhot"].values), rtol=0.02)
    # onto a swath (e.g. another sensor's, for matchups): its own swath gives the product back
    same = l1c.resample(l1c.swath_definition())
    np.testing.assert_array_equal(same["rhot"].values, l1c.cube.values)


def test_regrid_utm(l1c, tmp_path):
    import netCDF4 as nc
    from hypso.grid import OUTSIDE_FLAG
    g = l1c.regrid()
    # default: the capture's UTM zone at its own (coarser) resolution
    assert g.level == "L1C" and g.grid == "utm33n_876m" and g.resolution == 876.0
    assert g.cube.dims == ("y", "x", "bands") and g.cube.dtype == l1c.cube.dtype
    np.testing.assert_array_equal(g.wavelengths, l1c.wavelengths)
    assert g.filename() == "HYPSO2_HSI.20250304T103805.aeronetvenice.L1C.utm33n_876m.nc"
    outside = g.flags[OUTSIDE_FLAG].values
    assert 0.3 < outside.mean() < 0.8                                  # tilted swath in a north-up box
    assert np.isnan(g.cube.values[outside]).all() and np.isfinite(g.cube.values[~outside][:, 50]).all()
    step = g.provenance[-1]
    assert step["step"] == "regrid" and step["method"] == "nearest" and step["source_grid"] == "swath"
    assert step["crs"] == "EPSG:32633"
    # nearest neighbour: every grid spectrum is one measured spectrum, unmixed
    site = (45.3139, 12.5083)
    spectrum = g.spectrum(*site).values
    swath = l1c.cube.values.reshape(-1, l1c.cube.shape[2])
    assert (swath == spectrum).all(axis=1).any()
    bilinear = l1c.regrid(method="bilinear")
    np.testing.assert_allclose(bilinear.spectrum(*site).values[20:100], spectrum[20:100], rtol=0.05)

    path = g.write(out_dir=tmp_path)
    with nc.Dataset(path) as f:
        band = f["rhot_500"] if "rhot_500" in f.variables else f[next(n for n in f.variables if n.startswith("rhot_"))]
        assert band.dimensions == ("y", "x") and band.grid_mapping == "crs"
        assert f["x"].standard_name == "projection_x_coordinate" and "crs_wkt" in f["crs"].ncattrs()
        assert "crs_wgs84" not in f.variables
    reread = hypso.open(path)
    assert reread.grid == g.grid and reread.area_definition().shape == g.cube.shape[:2]
    np.testing.assert_allclose(reread.cube.values, g.cube.values, rtol=5e-5)   # f4, 14 significant bits; NaN outside the swath kept
    np.testing.assert_array_equal(reread.flags[OUTSIDE_FLAG].values, outside)
    # onto its own grid: unchanged
    np.testing.assert_array_equal(reread.regrid(reread).cube.values, reread.cube.values)
    with pytest.raises(ValueError, match="sensor geometry"):
        g.correct_atmosphere("dps")


def test_regrid_l1b_then_toa_matches_toa_then_regrid(l1b, l1c):
    # nearest neighbour picks the same source pixel for radiance and solar
    # zenith, so the per-pixel TOA step commutes with regridding
    a = l1b.regrid().toa_reflectance()
    b = l1c.regrid()
    assert a.level == "L1C" and a.grid == b.grid
    np.testing.assert_allclose(a.cube.values, b.cube.values, rtol=1e-6, equal_nan=True)


def test_regrid_flags_variables_and_options(l1c):
    land = np.zeros(l1c.cube.shape[:2], bool)
    land[:100] = True
    product = l1c.with_masks(land=land).with_variables(
        counts=np.arange(land.size, dtype=np.int32).reshape(land.shape),
        chla=np.full(land.shape, 2.0, dtype=np.float32))
    g = product.regrid("EPSG:4326")
    assert g.grid == "epsg4326_0p0079deg" and set(g.flags) == {"land", "outside_swath"}
    assert g.variables["counts"].dtype == np.int32                    # integers: nearest, dtype kept
    assert np.nanmax(np.abs(g.variables["chla"].values - 2.0)) < 1e-6
    assert g.flags["land"].values.any() and not (g.flags["land"].values & g.flags["outside_swath"].values).any()
    with pytest.raises(ValueError, match="GB cube"):
        l1c.regrid(resolution=30)
    with pytest.raises(ValueError, match="georeference"):
        hypso.open(L1A_PATH).regrid()
    with pytest.raises(ValueError, match="method"):
        l1c.regrid(method="cubic")


def test_regrid_average(l1c):
    land = np.zeros(l1c.cube.shape[:2], bool)
    land[:100] = True
    g = l1c.with_masks(land=land).regrid(resolution=3000, method="average")
    count = g.variables["source_pixel_count"].values
    assert count.sum() == land.size                                     # every pixel in exactly one cell
    assert g.provenance[-1]["flags_method"] == "bitwise OR over the cell"
    # a cell's spectrum is the mean of the swath pixels whose centres fall in it
    area = g.area_definition()
    cols, rows = area.get_array_indices_from_lonlat(l1c.geometry["longitude"].values,
                                                    l1c.geometry["latitude"].values)
    row, col = np.unravel_index(np.argmax(count), count.shape)
    members = (np.ma.getdata(rows) == row) & (np.ma.getdata(cols) == col) & ~np.ma.getmaskarray(rows)
    assert members.sum() == count[row, col]
    np.testing.assert_allclose(g.cube.values[row, col], l1c.cube.values[members].mean(axis=0), rtol=1e-6)
    # flags: a cell is land if any of its pixels is
    cell_land = np.zeros(count.shape, bool)
    np.logical_or.at(cell_land, (np.ma.getdata(rows)[land & ~np.ma.getmaskarray(rows)],
                                 np.ma.getdata(cols)[land & ~np.ma.getmaskarray(rows)]), True)
    np.testing.assert_array_equal(g.flags["land"].values, cell_land)
    np.testing.assert_array_equal(g.flags["outside_swath"].values, count == 0)
    with pytest.raises(ValueError, match="at least as coarse"):
        l1c.regrid(resolution=300, method="average")
    with pytest.raises(ValueError, match="AreaDefinition"):
        l1c.resample(l1c.swath_definition(), method="average")


def test_satpy_gridded(l1c, tmp_path):
    from pyresample.geometry import AreaDefinition
    from satpy import Scene
    g = l1c.regrid(resolution=3000, method="average")
    assert isinstance(g.to_satpy()["band_1"].attrs["area"], AreaDefinition)
    scene = Scene(filenames=[str(g.write(out_dir=tmp_path))], reader="hypso_l1c")
    name = next(n for n in scene.available_dataset_names() if n.startswith("rhot_"))
    scene.load([name])
    area = scene[name].attrs["area"]
    assert isinstance(area, AreaDefinition) and area.area_extent == g.area_definition().area_extent


def test_to_l2a(l1b, l1c):
    assert l1c.to("L2A").atmospheric_correction == "machi"          # the default method (×78)
    l2a = l1b.to("L2A", correct_atmosphere={"method": "dps"})      # runs toa_reflectance, then DPS
    assert l2a.level == "L2A" and l2a.atmospheric_correction == "dps"
    np.testing.assert_allclose(l2a.cube.values, l1c.correct_atmosphere("dps").cube.values)
    assert l2a.to("L2A") is l2a


def test_satpy_l2a(l1c, tmp_path):
    from pyresample.geometry import AreaDefinition, SwathDefinition
    from satpy import Scene
    l2a = l1c.correct_atmosphere("dps")
    scene = Scene(filenames=[str(l2a.write(out_dir=tmp_path))], reader="hypso_l2a")
    name = next(n for n in scene.available_dataset_names() if n.startswith("rhos_"))
    scene.load([name])
    assert isinstance(scene[name].attrs["area"], SwathDefinition)
    assert scene[name].attrs["units"] == "1"
    gridded = l2a.regrid(resolution=3000, method="average")
    scene = Scene(filenames=[str(gridded.write(out_dir=tmp_path))], reader="hypso_l2a")
    scene.load([name])
    assert isinstance(scene[name].attrs["area"], AreaDefinition)


def test_hsi2rgb_on_l1c(l1c):
    from hypso.rgb import HSI2RGB
    rgb = HSI2RGB(l1c.wavelengths, l1c.cube.values)
    assert rgb.shape == l1c.cube.shape[:2] + (3,)
    assert np.isfinite(rgb).all() and 0 <= rgb.min() and rgb.max() <= 1
    # Plausible brightness and colour balance. With the inverted sRGB gamma
    # (fixed 2026-10-26) this scene rendered dark and green: mean 0.081,
    # channel means R/G/B 0.065/0.107/0.071; correct: 0.244, 0.282/0.267/0.184.
    red, green, blue = rgb.mean(axis=(0, 1))
    assert 0.15 < rgb.mean() < 0.5
    assert green <= red


RGB_CAPTURE = find_data("HYPSO_DATA_AOC/ariake_2025-04-04T02-27-25Z")


@pytest.mark.skipif(not RGB_CAPTURE.is_dir(), reason=f"{RGB_CAPTURE} not present")
def test_rgb_camera_matches_ground_processing():
    # Groundwork for the RGB camera (×72): raw RGGB mosaic -> R, G, B, rotated
    # 180 degrees, as the ground processing's debayered PNG.
    from PIL import Image
    from hypso.rgb import find_camera_image, read_camera_image
    from hypso.io.naming import INSTRUMENTS
    image = read_camera_image(find_camera_image(RGB_CAPTURE))
    assert image.dims == ("y", "x", "channel") and image.shape == (2748, 3840, 3)
    assert image.attrs["acquisition_time"] == "2025-04-04T02:27:23Z" and "RGB" in INSTRUMENTS
    ground = np.asarray(Image.open(RGB_CAPTURE / "processing-temp" / "rgb-camera-image-debayered.png"), np.float32)
    assert np.abs(image.values - ground).mean() < 0.5
    assert read_camera_image(find_camera_image(RGB_CAPTURE), demosaic=False).dtype == np.uint8


def test_ocsmart_version_from_folder_name_or_git(tmp_path):
    import subprocess
    from hypso.processing.atmospheric import _ocsmart_version
    release = tmp_path / "OCSMART_Linux_v2.6.3"
    release.mkdir()
    assert _ocsmart_version(release) == "v2.6.3"
    checkout = tmp_path / "OC-SMART"
    checkout.mkdir()
    assert _ocsmart_version(checkout) == "unknown"
    subprocess.run(["git", "init", "-q", "-b", "hypso-refactor", str(checkout)], check=True)
    subprocess.run(["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                    "--allow-empty", "-m", "init"], check=True)
    assert _ocsmart_version(checkout) == "git:hypso-refactor"


@requires_ac_outputs
def test_ocsmart_every_output_is_written(l1c, tmp_path):
    """Every variable and band of OC-SMART's raw output ends up in a written
    file: Rrs in the L2A, chlorophyll in the L2B, flags in both, the other
    per-band groups (Lt, Lr, Lrc, Lwp, tg_sol, tg_sen) in the L2A.AUX file,
    geometry as the product's own (×98)."""
    import netCDF4
    install = tmp_path / "OCSMART_Linux_v2.6.3"
    (install / "auxdata" / "sensorinfo").mkdir(parents=True)
    (install / "auxdata" / "sensorinfo" / "HYPSO2_HSI.txt").write_text("")
    (install / "OCSMART.py").write_text(f"REAL_OUTPUT = {str(OCSMART_OUTPUT)!r}\nEXPECTED_PREFIX = 'HYPSO2_HSI'\n"
                                        f"EXPECTED_FLAGS = None\n" + FAKE_OCSMART)
    (install / "OCSMART_Input.txt").write_text("original contents\n")
    config = {"ocsmart": {"dir": str(install), "python": __import__("sys").executable}}
    l2a = _as_release(l1c, "V3.1v2spec").correct_atmosphere("ocsmart", config=config, work_dir=tmp_path / "work")
    out = tmp_path / "out"
    out.mkdir()
    l2a.write(out_dir=out)
    files = {".".join(p.name.split(".")[3:5]): hypso.open(p) for p in out.glob("*.nc")}
    assert set(files) == {"L2A.RRS", "L2A.AUX", "L2B.BGC"}, sorted(files)
    written = set().union(*(set(p.variables.data_vars) for p in files.values()))
    rrs_bands = set(np.floor(files["L2A.RRS"].wavelengths[~np.isnan(files["L2A.RRS"].cube.values).all(axis=(0, 1))])
                    .astype(int))
    renames = {"L2_flags": "ocsmart_l2_flags", "chlor_a(oci)": "chlor_a_oci", "chlor_a(yoc)": "chlor_a_yoc",
               "tsm(yoc)": "tsm_yoc"}
    geometry = {"Latitude", "Longitude", "Relative_azimuth", "Sensor_zenith", "Solar_zenith"}
    missing = []
    with netCDF4.Dataset(OCSMART_OUTPUT) as raw:
        for name in raw.variables:
            if name not in geometry and renames.get(name, name) not in written:
                missing.append(name)
        assert set(raw.groups) >= {"Rrs", "Lt", "Lr", "Lrc"}
        for group_name, group in raw.groups.items():
            for band in group.variables:
                nm = int(band.rsplit("_", 1)[1].rstrip("nm"))
                if group_name == "Rrs":
                    # OC-SMART's band table names a band by its integer wavelength; the cube's
                    # band is within 1 nm of it
                    if not any(abs(nm - b) <= 1 for b in rrs_bands):
                        missing.append(f"Rrs/{band}")
                elif f"{group_name}_{nm}" not in files["L2A.AUX"].variables:
                    missing.append(f"{group_name}/{band}")
    assert not missing, missing
    lt = files["L2A.AUX"].variables["Lt_560"]
    assert lt.attrs["units"] == "sr-1" and lt.attrs["source_variable"] == "Lt/Lt_560nm"


def test_ocsmart_input_carries_only_the_applied_flags(l1c):
    """OC-SMART's HYPSO reader treats any set pixel_flags bit as not water, so
    its input keeps only the flags that were applied; unmasked input has none."""
    from hypso.masks.flags import decode_flags
    from hypso.processing.atmospheric import _ocsmart_flags
    shape = l1c.cube.shape[:2]
    land, cloud = np.zeros(shape, bool), np.zeros(shape, bool)
    land[0, :3], cloud[1, :5] = True, True
    tree = l1c.with_masks(land=land, cloud=cloud).tree
    assert list(decode_flags(_ocsmart_flags(tree, True, None).dataset["pixel_flags"])) == ["land", "cloud"]
    only_cloud = _ocsmart_flags(tree, True, ["cloud"]).dataset["pixel_flags"]
    assert list(decode_flags(only_cloud)) == ["cloud"] and int((only_cloud != 0).sum()) == 5
    assert "pixel_flags" not in _ocsmart_flags(tree, False, None).dataset
    assert "pixel_flags" in tree.dataset                    # the product itself is unchanged
    with pytest.raises(KeyError, match="unknown flags"):
        _ocsmart_flags(tree, True, ["snow"])


@requires_ac_outputs
def test_ocsmart_iop_aod_tsm_go_to_l2b(l1c, tmp_path):
    """OC-SMART's IOPs (aph, adg, bbp, at, bt) are written as L2B.IOP, its
    chlorophyll and tsm(yoc) as L2B.BGC, and its AOD stays in the L2A.RRS
    file (PACE-style suites, x102), renamed as NASA's OC products (at -> apg,
    bt -> bp, AOD -> aod); the correction's intermediates stay in the L2A.AUX file. The real Venice output with
    synthetic IOP groups added (it was run with the default l2_prod of the time)."""
    import h5py
    import netCDF4
    import shutil
    output = tmp_path / "with_iops.h5"
    shutil.copy(OCSMART_OUTPUT, output)
    with h5py.File(output, "r+") as f:
        shape = f["Rrs"][next(iter(f["Rrs"]))].shape
        for group, value in (("aph", 0.02), ("adg", 0.05), ("bbp", 0.003), ("at", 0.07), ("bt", 0.4),
                             ("AOD", 0.1)):
            g = f.create_group(group)
            for nm in (441, 490):
                g.create_dataset(f"{group}_{nm}nm", data=np.full(shape, value, np.float32))
        f.create_dataset("tsm(yoc)", data=np.full(shape, 3.0, np.float32))
    install = tmp_path / "OCSMART_Linux_v2.6.3"
    (install / "auxdata" / "sensorinfo").mkdir(parents=True)
    (install / "auxdata" / "sensorinfo" / "HYPSO2_HSI.txt").write_text("")
    (install / "OCSMART.py").write_text(f"REAL_OUTPUT = {str(output)!r}\nEXPECTED_PREFIX = 'HYPSO2_HSI'\n"
                                        f"EXPECTED_FLAGS = None\n" + FAKE_OCSMART)
    (install / "OCSMART_Input.txt").write_text("original contents\n")
    config = {"ocsmart": {"dir": str(install), "python": __import__("sys").executable}}
    l2a = _as_release(l1c, "V3.1v2spec").correct_atmosphere("ocsmart", config=config, work_dir=tmp_path / "work")
    assert set(l2a.tool_products()) == {"BGC", "IOP"}
    out = tmp_path / "out"
    out.mkdir()
    l2a.write(out_dir=out)
    expected = {"IOP": {f"{q}_{nm}" for q in ("aph", "adg", "bbp", "apg", "bp") for nm in (441, 490)},
                "BGC": {"tsm_yoc", "chlor_a_oci", "chlor_a_yoc"}}
    for group, names in expected.items():
        path = next(p for p in out.glob(f"*.L2B.{group}.ocsmart.nc"))
        with netCDF4.Dataset(path) as f:
            assert names <= set(f.variables), (group, sorted(f.variables))
            if group == "IOP":
                assert f["apg_441"].units == "m-1" and f["apg_441"].source_variable == "at/at_441nm"
                bp = f["bp_490"][:].filled(np.nan)
                np.testing.assert_allclose(bp[np.isfinite(bp)], 0.4, rtol=5e-5)       # 14 bits
    aux = next(out.glob("*.L2A.AUX.ocsmart.nc"))
    with netCDF4.Dataset(aux) as f:
        assert not any(n.split("_")[0] in ("aph", "adg", "bbp", "apg", "bp", "aod", "at", "bt", "AOD")
                       for n in f.variables)
        assert "whitecap" in f["Lwp_441"].long_name.lower()
    with netCDF4.Dataset(next(out.glob("*.L2A.RRS.ocsmart.nc"))) as f:
        assert not {"aph_441", "tsm_yoc", "chlor_a_oci"} & set(f.variables)
        assert {"aod_441", "aod_490"} <= set(f.variables) and f["aod_441"].units == "1"
    assert sorted(".".join(p.name.split(".")[3:5]) for p in out.glob("*.nc")) == \
        ["L2A.AUX", "L2A.RRS", "L2B.BGC", "L2B.IOP"]


def test_iop_and_aot_names_route_to_l2b():
    from hypso.processing.l2b import tool_product_group
    for name in ("aph_441", "adg_490", "bbp_560", "apg_441", "bp_665", "a_443", "bb_443", "Kd_490"):
        assert tool_product_group(name) == "IOP", name
    for name in ("chlor_a_oci", "tsm_yoc", "SPM_Nechad2016_665"):
        assert tool_product_group(name) == "BGC", name
    # aerosol optical depth stays in the L2A (PACE's OC_AOP suite)
    for name in ("aod_441", "aot_550", "aod", "Lt_441", "tg_sol_441", "Rgli", "at_441", "bt_441", "logfb"):
        assert tool_product_group(name) is None, name
