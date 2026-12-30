"""hypso.io.product: one reader/writer for every level (DataTree model)."""
import warnings

import netCDF4 as nc
import numpy as np
import pytest
import xarray as xr

from conftest import requires_real_capture
from hypso.io import provenance
from hypso.io.product import PRODUCT_DIMS, convert_product, read_product, write_product

LINES, SAMPLES, BANDS = 4, 3, 5
WAVELENGTHS = np.array([400.04, 450.12, 500.27, 550.33, 600.49])


def _walk(group, prefix=""):
    out = {f"{prefix}/{name}": var for name, var in group.variables.items()}
    for name, sub in group.groups.items():
        out.update(_walk(sub, f"{prefix}/{name}"))
    return out


def _group_attrs(group, prefix=""):
    out = {prefix or "/": {k: group.getncattr(k) for k in group.ncattrs()}}
    for name, sub in group.groups.items():
        out.update(_group_attrs(sub, f"{prefix}/{name}"))
    return out


def _same(a, b):
    # NaN equals NaN (bands without input are NaN in L2A since DPS marks them too)
    a, b = np.asarray(a), np.asarray(b)
    return np.array_equal(a, b, equal_nan=a.dtype.kind in "fc" and b.dtype.kind in "fc")


# Set fresh on every write.
WRITE_TIME_ATTRS = ("date_created",)
# Format-2 global attributes write_product adds or updates on files from the
# current io/writer.py (checked separately in test_format_2_global_attrs).
FORMAT_2_ATTRS = WRITE_TIME_ATTRS + (
    "fps",   # metadata/capture_config: loader-added alias of framerate, dropped in format 2
    "Conventions", "processing_level", "product_format_version", "history",
    "geospatial_lat_min", "geospatial_lat_max", "geospatial_lon_min", "geospatial_lon_max",
    "geospatial_lat_units", "geospatial_lon_units")


def assert_same_file(path_a, path_b, ignore_attrs=WRITE_TIME_ATTRS, ignore_groups=()):
    """Same variables (values, dtype, dims, attrs) and group/global attrs.
    `ignore_groups`: group paths (and everything below them) to skip."""
    def keep(path):
        return not any(path == g or path.startswith(g + "/") for g in ignore_groups)

    with nc.Dataset(path_a) as a, nc.Dataset(path_b) as b:
        va = {k: v for k, v in _walk(a).items() if keep(k.rsplit("/", 1)[0])}
        vb = {k: v for k, v in _walk(b).items() if keep(k.rsplit("/", 1)[0])}
        assert sorted(va) == sorted(vb)
        for name in va:
            x, y = va[name], vb[name]
            assert x.dtype == y.dtype, name
            assert x.dimensions == y.dimensions, name
            assert _same(x[:], y[:]), name
            ax = {k: x.getncattr(k) for k in x.ncattrs() if k not in ignore_attrs}
            ay = {k: y.getncattr(k) for k in y.ncattrs() if k not in ignore_attrs}
            assert sorted(ax) == sorted(ay), name
            assert all(_same(ax[k], ay[k]) for k in ax), name
        ga = {k: v for k, v in _group_attrs(a).items() if keep(k)}
        gb = {k: v for k, v in _group_attrs(b).items() if keep(k)}
        assert sorted(ga) == sorted(gb)
        ga["/"] = {k: v for k, v in ga["/"].items() if k not in ignore_attrs}
        gb["/"] = {k: v for k, v in gb["/"].items() if k not in ignore_attrs}
        for g in ga:
            x = {k: v for k, v in ga[g].items() if k not in ignore_attrs}
            y = {k: v for k, v in gb[g].items() if k not in ignore_attrs}
            assert sorted(x) == sorted(y), g
            assert all(_same(x[k], y[k]) for k in x), (g, [k for k in x if not _same(x[k], y[k])])


def _tree(prefix="Lt", level="L1B", dtype=np.float32, geometry=True):
    rng = np.random.default_rng(0)
    cube = (rng.random((LINES, SAMPLES, BANDS)) * 1000).astype(dtype)
    root = xr.Dataset(
        {prefix: (PRODUCT_DIMS, cube)},
        coords={"wavelength": ("bands", np.around(WAVELENGTHS, 1)),
                "radiation_wavelength": ("bands", WAVELENGTHS),
                "fwhm": ("bands", np.full(BANDS, 5.46))},
        attrs={"processing_level": level, "sat_id": "HYPSO-2"})
    if geometry:
        root["latitude"] = (("lines", "samples"), rng.random((LINES, SAMPLES)).astype(np.float32) + 45)
        root["longitude"] = (("lines", "samples"), rng.random((LINES, SAMPLES)).astype(np.float32) + 12)
        root["solar_zenith"] = (("lines", "samples"), np.full((LINES, SAMPLES), 30, np.float32))
    tree = xr.DataTree(root)
    tree["metadata/capture_config"] = xr.DataTree(xr.Dataset(attrs={"exposure": 40.0, "frame_count": LINES}))
    tree["metadata/timing"] = xr.DataTree(xr.Dataset({"timestamps": ("lines", np.arange(LINES, dtype=float))}))
    return tree


# --- synthetic: no real data needed ---

def test_round_trip_is_exact(tmp_path):
    first, second = tmp_path / "a.nc", tmp_path / "b.nc"
    write_product(_tree(), first)
    write_product(read_product(first), second)
    assert_same_file(first, second)


def _on_grid(tree):
    """The tree on a made-up UTM grid of the same shape."""
    from pyproj import CRS
    root = tree.to_dataset(inherit=False).rename({"lines": "y", "samples": "x"})
    root = root.assign_coords(x=np.arange(SAMPLES) * 100.0, y=np.arange(LINES) * -100.0)
    root["crs"] = ((), np.int32(0), CRS.from_epsg(32633).to_cf())
    root.attrs.update(grid="utm33n_100m", grid_resolution=100.0, grid_resolution_x=100.0, grid_resolution_y=100.0)
    return xr.DataTree(root)


@pytest.mark.parametrize("gridded", [False, True])
@pytest.mark.parametrize("bands", [None, [1, 2, 4], [2]])
def test_datacube_reads_back_as_per_band_file(tmp_path, bands, gridded):
    from hypso.processing.bands import select_bands
    tree = _on_grid(_tree()) if gridded else _tree()
    if bands:
        tree = select_bands(tree, indices=bands)
    write_product(tree, tmp_path / "cube.nc", datacube=True)
    write_product(tree, tmp_path / "bands.nc")
    cube, per_band = (read_product(tmp_path / f"{name}.nc").dataset["Lt"] for name in ("cube", "bands"))
    xr.testing.assert_identical(cube, per_band)
    np.testing.assert_array_equal(cube["radiation_wavelength"], WAVELENGTHS[bands or slice(None)])
    np.testing.assert_array_equal(cube["band_index"], bands or np.arange(BANDS))


def test_datacube_without_band_index(tmp_path):
    """Files written before the cube stored band_index and radiation_wavelengths."""
    path = tmp_path / "cube.nc"
    write_product(_tree(), path, datacube=True)
    with nc.Dataset(path, "a") as f:
        f["Lt"].delncattr("band_index")
        f["Lt"].delncattr("radiation_wavelengths")
    cube = read_product(path).dataset["Lt"]
    assert "band_index" not in cube.coords
    np.testing.assert_array_equal(cube["radiation_wavelength"], np.around(WAVELENGTHS, 1))


def test_written_layout(tmp_path):
    path = tmp_path / "a.nc"
    write_product(_tree(), path)
    with nc.Dataset(path) as f:
        bands = [v for v in f.variables if v.startswith("Lt_")]
        assert bands == ["Lt_400", "Lt_450", "Lt_500", "Lt_550", "Lt_600"]
        var = f["Lt_450"]
        assert var.parameter == "Lt_450" and var.wave_name == "450" and var.band == 1
        assert var.wavelength == 450.1 and var.radiation_wavelength == 450.12
        assert var.coordinates == "latitude longitude" and var.grid_mapping == "crs_wgs84"
        assert "_FillValue" not in var.ncattrs()
        assert var.filters()["zlib"] and var.chunking() == [LINES, SAMPLES]
        assert f["latitude"].units == "degrees_north" and "crs_wgs84" in f.variables
        assert f.Conventions.startswith("CF-") and f.processing_level == "L1B"
        assert set(f.groups) == {"metadata"}


def test_without_geometry_has_no_geolocation_references(tmp_path):
    path = tmp_path / "a.nc"
    write_product(_tree(level="L1B", geometry=False), path)
    with nc.Dataset(path) as f:
        assert "coordinates" not in f["Lt_400"].ncattrs()
        assert "crs_wgs84" not in f.variables and "latitude" not in f.variables


def test_dn_is_written_as_uint16(tmp_path):
    path = tmp_path / "a.nc"
    write_product(_tree(prefix="dn", level="L1A", dtype=np.uint16, geometry=False), path)
    with nc.Dataset(path) as f:
        assert f["dn_400"].dtype == np.uint16
    assert read_product(path).dataset["dn"].dtype == np.uint16


def _write_legacy(path, ground_station_l1a=False):
    """A pre-refactor grouped file: /products + /geometry + legacy attrs."""
    rng = np.random.default_rng(1)
    with nc.Dataset(path, "w") as f:
        f.sat_id = "HYPSO-2"
        for dim, size in (("lines", LINES), ("samples", SAMPLES), ("bands", BANDS), ("gcps", 2)):
            f.createDimension(dim, size)
        products = f.createGroup("products")
        corrections = f.createGroup("metadata/corrections")
        wl = corrections.createVariable("wavelengths", "f4", ("bands",))
        wl[:] = WAVELENGTHS
        if ground_station_l1a:
            dn = products.createVariable("dn", "u2", ("lines", "samples", "bands"))
            dn[:] = rng.integers(0, 4000, (LINES, SAMPLES, BANDS))
            return
        f.processing_level = "L1C"
        for band, wave in enumerate(np.around(WAVELENGTHS, 1)):
            var = products.createVariable(f"rhot_{int(wave)}", "f4", ("lines", "samples"))
            var[:] = rng.random((LINES, SAMPLES))
            var.units, var.wave, var.band = "", wave, band
            var.wavelength, var.radiation_wavelength, var.fwhm = wave, (WAVELENGTHS[band],), 5.46
            var.coordinates = "/geometry/longitude /geometry/latitude"
        geometry = f.createGroup("geometry")
        lat = geometry.createVariable("latitude", "f4", ("lines", "samples"))
        lat[:] = 45.0
        lat.units, lat.valid_min, lat.valid_max = "degrees", -180.0, 180.0
        lon = geometry.createVariable("longitude", "f4", ("lines", "samples"))
        lon[:] = 12.0
        gcp = f.createGroup("metadata/gcp")
        gcp.createVariable("latitude", "f4", ("gcps",))[:] = [45.0, 45.1]


def test_legacy_grouped_file_is_normalised(tmp_path):
    legacy, out = tmp_path / "legacy.nc", tmp_path / "out.nc"
    _write_legacy(legacy)
    tree = read_product(legacy)
    assert tree.dataset["rhot"].dims == PRODUCT_DIMS
    np.testing.assert_allclose(tree.dataset["radiation_wavelength"], WAVELENGTHS)
    write_product(tree, out)
    with nc.Dataset(out) as f:
        assert "products" not in f.groups and "geometry" not in f.groups
        assert f["latitude"].units == "degrees_north" and f["latitude"].valid_max == 90
        assert f["rhot_400"].units == "1" and "wave" not in f["rhot_400"].ncattrs()
        assert f["rhot_400"].coordinates == "latitude longitude"
        assert set(f["metadata/gcp"].variables) == {"gcp_latitude"}


@pytest.mark.parametrize("level, prefix", [("L1C", "Lt"), ("L1D", "rhot"), ("L1B", "rhot")])
def test_levels_from_before_format_3_are_refused(tmp_path, level, prefix):
    path = tmp_path / "a.nc"
    write_product(_tree(level={"Lt": "L1B", "rhot": "L1C"}[prefix], prefix=prefix), path)
    with nc.Dataset(path, "a") as f:
        f.processing_level = level
    with pytest.raises(ValueError, match="before format 3.0"):
        read_product(path)


def test_format_1_l2_level_is_read_as_l2a(tmp_path):
    path = tmp_path / "a.nc"
    write_product(_tree(level="L2A", prefix="Rrs"), path)
    with nc.Dataset(path, "a") as f:
        f.processing_level = "L2"   # what format-1 (production) L2A files carry
    assert read_product(path).attrs["processing_level"] == "L2A"


def test_ground_station_l1a(tmp_path):
    source, out = tmp_path / "l1a.nc", tmp_path / "out.nc"
    _write_legacy(source, ground_station_l1a=True)
    tree = read_product(source)
    ds = tree.dataset
    assert ds.attrs["processing_level"] == "L1A" and ds["dn"].dtype == np.uint16
    assert np.all(ds["fwhm"].values > 0)  # from the HYPSO-2 sensor profile
    write_product(tree, out)
    with nc.Dataset(source) as a, nc.Dataset(out) as b:
        for band in range(BANDS):
            name = f"dn_{int(np.around(WAVELENGTHS, 1)[band])}"
            assert np.array_equal(b[name][:], a["products/dn"][:, :, band])
        assert not [k for k in b.ncattrs() if k.endswith("_file")]


def test_old_hypso1_l1a(tmp_path):
    """The old ground software's HYPSO-1 L1A (2024): no sat_id, the counts called Lt, and spec_coeffs a cubic over
    the detector column instead of a wavelengths variable."""
    path, coeffs = tmp_path / "old.nc", [-5.7197882e-09, 1.3240371e-05, 3.7514558e-01, 2.2647624e+02]
    with nc.Dataset(path, "w") as f:
        f.instrument, f.processing_level = "HYPSO-1 Hyperspectral Imager", "L1A"
        for dim, size in (("lines", LINES), ("samples", SAMPLES), ("bands", BANDS), ("coeffs", 4)):
            f.createDimension(dim, size)
        f.createGroup("products").createVariable("Lt", "u2", ("lines", "samples", "bands"))[:] = 7
        config = f.createGroup("metadata/capture_config")
        config.aoi_x, config.column_count, config.bin_factor = 428, BANDS * 9, 9
        f.createGroup("metadata/corrections").createVariable("spec_coeffs", "f4", ("coeffs",))[:] = coeffs
    ds = read_product(path).dataset
    assert ds.attrs["sat_id"] == "HYPSO-1" and ds["dn"].dtype == np.uint16
    columns = 428 + 9 * np.arange(BANDS)[:, None] + np.arange(9)
    np.testing.assert_allclose(ds["radiation_wavelength"], np.polyval(np.float32(coeffs), columns).mean(axis=1), rtol=1e-6)
    assert 390 < ds["radiation_wavelength"][0] < 391


def test_format_2_global_attrs(tmp_path):
    path = tmp_path / "a.nc"
    write_product(_tree(level="L2A", prefix="Rrs"), path)
    with nc.Dataset(path) as f:
        assert f.product_format_version == provenance.PRODUCT_FORMAT_VERSION
        assert f.processing_level == "L2A"
        assert f.Conventions == "CF-1.10, ACDD-1.3"
        assert 45 <= f.geospatial_lat_min <= f.geospatial_lat_max <= 46
        assert f.geospatial_lon_units == "degrees_east"
        assert "history" not in f.ncattrs()   # writing is not a processing step
    path = tmp_path / "b.nc"
    write_product(_tree(level="L1B", geometry=False), path)
    with nc.Dataset(path) as f:
        assert not [k for k in f.ncattrs() if k.startswith("geospatial")]


def _set_format(path, version):
    with nc.Dataset(path, "a") as f:
        f.product_format_version = version


@pytest.mark.parametrize("version", ["3.1", "4.0", "10.0"])
def test_reading_a_newer_format_warns(tmp_path, monkeypatch, version):
    monkeypatch.setattr("hypso.io.product.PRODUCT_FORMAT_VERSION", "3.0")
    path = tmp_path / "a.nc"
    write_product(_tree(), path)
    _set_format(path, version)
    with pytest.warns(UserWarning, match=f"a.nc: product format {version} is newer than 3.0"):
        assert "Lt" in read_product(path).dataset


@pytest.mark.parametrize("version", ["1", "2.0", "3.0", "3", "test"])
def test_reading_a_known_format_does_not_warn(tmp_path, monkeypatch, version):
    monkeypatch.setattr("hypso.io.product.PRODUCT_FORMAT_VERSION", "3.0")
    path = tmp_path / "a.nc"
    write_product(_tree(), path)
    _set_format(path, version)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        read_product(path)


def test_add_step_records_lineage(tmp_path):
    tree = _tree()
    provenance.add_step(tree, "l1b", input_file="/data/x.L1A.nc", parameters={"coeff_type": "moved",
                                                                              "masks": ["land"], "binned": True})
    provenance.add_step(tree, "l2a_acolite", input_file="x.L1B.nc",
                        ac=provenance.ac_attrs("acolite", "20250114.0",
                                               settings_effective={"dsf_wave_range": "450,800",
                                                                   "EARTHDATA_u": "me", "EARTHDATA_p": "secret"},
                                               settings_user={"dsf_wave_range": "450,800"}))
    first, second = tmp_path / "a.nc", tmp_path / "b.nc"
    write_product(tree, first)
    write_product(read_product(first), second)   # lineage survives a further read/write
    with nc.Dataset(second) as f:
        step = f["metadata/processing/l1b"]
        assert step.input_file == "x.L1A.nc" and step.coeff_type == "moved"
        assert step.masks == '["land"]' and step.binned == "true"
        assert step.software == "hypso-package" and step.software_version
        ac = f["metadata/processing/l2a_acolite"]
        assert ac.ac_tool == "acolite" and "secret" not in ac.settings_effective
        assert ac.settings_redacted_keys == "EARTHDATA_p, EARTHDATA_u"
        lines = f.history.splitlines()
        assert len(lines) == 2 and lines[0].split(": ", 1)[1].startswith("l1b from x.L1A.nc, hypso-package ")
        assert lines[1].endswith("acolite 20250114.0")


def test_calibration_attrs_checksums():
    from hypso.calibration.manifest import load
    from hypso.calibration.store import checkout_dir
    listed = load("hypso2")
    name = "radiometric/h2_radiometric_calibration_matrix_full_moved_v2.npz"
    attrs = provenance.calibration_attrs("hypso2", {"radiometric": checkout_dir("hypso2") / name, "smile": None})
    assert attrs["radiometric_sha256"] == listed[name]
    assert attrs["radiometric_file"] == name.split("/")[-1] and "smile_file" not in attrs
    assert attrs["calibration_catalog"] == "hypso2"
    assert attrs["calibration_package"] == "hypso" and attrs["calibration_package_version"]


def test_convert_product_names_and_records(tmp_path):
    source = tmp_path / "aeronetvenice_2025-06-12T09-58-02Z-l1a.nc"
    _write_legacy(source, ground_station_l1a=True)
    dst = convert_product(source)
    assert dst.name == "HYPSO2_HSI.20250612T095802.aeronetvenice.L1A.nc"
    assert source.exists()
    with nc.Dataset(dst) as f:
        assert f["metadata/processing/convert"].source_layout == "ground_station_l1a"
        assert f["metadata/processing/convert"].input_file == source.name
        assert "convert from aeronetvenice_2025-06-12T09-58-02Z-l1a.nc" in f.history


@pytest.mark.parametrize("filename", ["aeronetvenice_2025-06-12T09-58-02Z_2-l1a.nc", "renamed.nc"])
def test_convert_product_names_unmatched_file_from_attributes(tmp_path, filename):
    source = tmp_path / filename
    _write_legacy(source, ground_station_l1a=True)
    with nc.Dataset(source, "a") as f:
        f.location_description = "aeronetvenice"
        f.timestamp_acquired = "2025-06-12T09:58:02.123456Z"
    dst = convert_product(source)
    assert dst.name == "HYPSO2_HSI.20250612T095802.aeronetvenice.L1A.nc"
    assert source.exists()
    with nc.Dataset(dst) as f:
        assert f["metadata/processing/convert"].input_file == filename


def test_convert_product_unmatched_name_without_attributes(tmp_path):
    source = tmp_path / "renamed.nc"
    _write_legacy(source, ground_station_l1a=True)
    with pytest.raises(ValueError, match="not a HYPSO product file name: renamed.nc"):
        convert_product(source)


def _rebuffered_copy(path, location="aeronetvenice"):
    _write_legacy(path, ground_station_l1a=True)
    with nc.Dataset(path, "a") as f:
        f.location_description = location
        f.timestamp_acquired = "2025-06-12T09:58:02.123456Z"
    return path


def test_convert_product_replaces_its_own_output(tmp_path):
    source = _rebuffered_copy(tmp_path / "aeronetvenice_2025-06-12T09-58-02Z_2-l1a.nc")
    (tmp_path / "out").mkdir()
    first = convert_product(source, out_dir=tmp_path / "out")
    assert convert_product(source, out_dir=tmp_path / "out") == first


def test_convert_product_keeps_a_file_converted_from_another_source(tmp_path):
    """Rebuffered copies (_2, _3) get the same name: the second must not silently replace the first."""
    out = tmp_path / "out"
    out.mkdir()
    dst = convert_product(_rebuffered_copy(tmp_path / "aeronetvenice_2025-06-12T09-58-02Z_2-l1a.nc"), out_dir=out)
    before = dst.read_bytes()
    third = _rebuffered_copy(tmp_path / "aeronetvenice_2025-06-12T09-58-02Z_3-l1a.nc")
    with pytest.raises(FileExistsError, match=r"converted from aeronetvenice_2025-06-12T09-58-02Z_2-l1a\.nc; "
                                              r"not replacing it with the conversion of aeronetvenice_.*_3-l1a\.nc"):
        convert_product(third, out_dir=out)
    assert dst.read_bytes() == before
    assert convert_product(third, out_dir=out, overwrite=True) == dst
    with nc.Dataset(dst) as f:
        assert f["metadata/processing/convert"].input_file == third.name


def test_convert_product_refuses_a_newer_format(tmp_path, monkeypatch):
    """Converting with an older package would drop what it does not read and label the result with its own format."""
    monkeypatch.setattr("hypso.io.product.PRODUCT_FORMAT_VERSION", "3.0")
    source = tmp_path / "aeronetvenice_2025-06-12T09-58-02Z-l1a.nc"
    _write_legacy(source, ground_station_l1a=True)
    _set_format(source, "3.1")
    out = tmp_path / "out"
    out.mkdir()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)         # refused before reading, so no read warning as well
        with pytest.raises(ValueError, match="product format 3.1 is newer than 3.0, the format of the installed hypso .*"
                                             "label the result 3.0; update hypso to convert it"):
            convert_product(source, out_dir=out)
    assert not list(out.iterdir())


def test_convert_product_keeps_a_product_not_made_by_convert(tmp_path):
    """A current-format file written by processing has no convert step: converting an old file must not replace it."""
    out = tmp_path / "out"
    out.mkdir()
    existing = out / "HYPSO2_HSI.20250612T095802.aeronetvenice.L1A.nc"
    write_product(_tree(), existing)
    source = tmp_path / "aeronetvenice_2025-06-12T09-58-02Z-l1a.nc"
    _write_legacy(source, ground_station_l1a=True)
    with pytest.raises(FileExistsError, match="not made by convert_product"):
        convert_product(source, out_dir=out)


# --- real capture: written products survive read + write unchanged ---

@requires_real_capture
@pytest.mark.parametrize("level", ["l1a", "l1b_raw", "l1b", "l1c", "l2a"])
def test_real_files_round_trip(written_nc_files, tmp_path, level):
    # lossless rewrites: this checks the format, not the band quantization
    out = tmp_path / f"rt-{level}.nc"
    write_product(read_product(written_nc_files[level]), out, significant_bits=None)
    assert_same_file(written_nc_files[level], out, ignore_attrs=FORMAT_2_ATTRS + ("band_quantization", "_QuantizeBitRoundNumberOfSignificantBits"))
    again = tmp_path / f"rt2-{level}.nc"
    write_product(read_product(out), again, significant_bits=None)
    assert_same_file(out, again)
