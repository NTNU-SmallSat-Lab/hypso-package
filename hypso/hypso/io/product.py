"""One reader and one writer for every HYPSO product level, on
:class:`xarray.DataTree`.

In-memory model (what :func:`read_product` returns and :func:`write_product`
takes)::

    /                     root Dataset
        <prefix>          product cube, dims (lines, samples, bands), or
                          (y, x, bands) on a map grid (hypso.grid): "dn"
                          (L1A), "Lt" (L1B), "rhot" (L1C), or the AC
                          variable for L2A (e.g. "Rrs", "rhos")
        wavelength        coord (bands): nominal band centre, 0.1 nm rounded
        radiation_wavelength  coord (bands): precise as-calibrated centre
        fwhm              coord (bands)
        latitude, longitude, crs_wgs84, <angles>   only when georeferenced
        pixel_flags       optional CF flag variable (hypso.masks.flags);
                          the product itself is unmasked
        <other>           any other 2D variable - derived products such as
                          a chlorophyll map - with its attributes
        x, y, crs         gridded products only: projection coordinates and
                          the CF grid-mapping variable (latitude/longitude
                          stay, as 2D auxiliary coordinates)
        attrs             global attributes; processing_level is required
    /metadata/<group>     one child node per metadata group

On disk the cube is one 2D variable per band (``Lt_378``, ...), the layout
ESA SNAP reads, with geometry at the root and ``metadata/*`` nested. All CF
attributes come from :mod:`hypso.io.cf`, so a file read in any supported
layout is written back in the current one. Supported layouts: current flat
files, older grouped files (``/products`` and ``/geometry``), and
ground-station L1A files (one ``uint16`` ``/products/dn`` cube).
"""
import logging
import re
import warnings
from pathlib import Path

import numpy as np
import xarray as xr

from . import cf
from .naming import parse_product_name, product_name as make_product_name
from .provenance import PRODUCT_FORMAT_VERSION, add_step, utc_now
from .schema import get_schema

logger = logging.getLogger(__name__)

PRODUCT_DIMS = ("lines", "samples", "bands")
SPATIAL_DIMS = PRODUCT_DIMS[:2]
# Gridded products (hypso.grid.regrid): CF projection dims, with x/y
# coordinate variables and the `crs` grid-mapping variable.
GRID_DIMS = ("y", "x")
GRID_MAPPING = "crs"


def spatial_dims(ds) -> tuple:
    """(y, x) for a gridded product, else (lines, samples)."""
    return GRID_DIMS if all(d in ds.dims for d in GRID_DIMS) else SPATIAL_DIMS


def product_dims(ds) -> tuple:
    return spatial_dims(ds) + ("bands",)
BAND_COORDS = ("wavelength", "radiation_wavelength", "fwhm")
#: Prefix of a band variable's uncertainty (1 sigma), a 2D variable of its own: ``unc_Rrs_443`` for ``Rrs_443``.
#: In front, so that readers collecting the bands by name ("Rrs_...") do not take it for one; it has no ``band`` and
#: no ``radiation_wavelength`` attribute, so :func:`read_product` and ESA SNAP do not take it for a spectral band.
UNCERTAINTY_PREFIX = "unc_"
# Optional band coordinate: each band's index in the sensor's full band set,
# present after Product.select_bands (and on any product read from a file,
# from the bands' `band` attribute). Without it, bands are 0..n-1.
BAND_INDEX = "band_index"


def band_indices(cube) -> np.ndarray:
    """Each band's index in the sensor's full band set (``band_index``
    coordinate, else ``0..n-1``)."""
    if BAND_INDEX in cube.coords:
        return np.asarray(cube[BAND_INDEX].values, dtype=int)
    return np.arange(cube.sizes["bands"])


def band_label(wavelength) -> str:
    """A band's label in variable names: ``"443"`` for a band centre of 443.9 nm."""
    return str(int(float(wavelength)))


def band_coords(cube) -> dict:
    """The cube's band coordinates (including ``band_index`` when present), to
    carry over to a new cube on the same bands."""
    names = BAND_COORDS + ((BAND_INDEX,) if BAND_INDEX in cube.coords else ())
    return {name: ("bands", cube[name].values) for name in names}

ENCODING = {"zlib": True, "complevel": 4, "shuffle": True}
# Float band variables (L1B-L2A) keep this many significant mantissa bits by
# default (netCDF BitRound; values stay float32): about 40% smaller L1C bands
# at most 2**-15 (3.1e-5) relative error, far below the sensor noise
# (REFACTOR_PROGRESS.md ×71). Not GranularBitRound: netCDF-C 4.9.3 turns NaN
# and Inf into -0.0 with it; BitRound keeps them, and is idempotent.
SIGNIFICANT_BITS = 14
# An uncertainty needs no more than two digits: at most 2**-8 (0.4%) relative error.
UNCERTAINTY_BITS = 7

# Root geometry variable -> CF attribute builder. The *_direct variables are
# the package's direct georeferencing (ADCS telemetry); production's writer
# labelled them "(Indirect)" by a copy-paste slip, corrected here (x105).
_GEOMETRY_ATTRS = {
    "latitude": lambda: cf.latitude_attrs(),
    "longitude": lambda: cf.longitude_attrs(),
    "latitude_direct": lambda: {**cf.latitude_attrs(), "long_name": "Latitude (Direct)"},
    "longitude_direct": lambda: {**cf.longitude_attrs(), "long_name": "Longitude (Direct)"},
    "sensor_zenith": lambda: cf.zenith_angle_attrs("Sensor Zenith Angle"),
    "sensor_azimuth": lambda: cf.azimuth_angle_attrs("Sensor Azimuth Angle"),
    "solar_zenith": lambda: cf.zenith_angle_attrs("Solar Zenith Angle"),
    "solar_azimuth": lambda: cf.azimuth_angle_attrs("Solar Azimuth Angle"),
    "relative_azimuth": lambda: cf.azimuth_angle_attrs("Relative Azimuth Angle", valid_max=180.0),
    "sensor_zenith_direct": lambda: cf.zenith_angle_attrs("Sensor Zenith Angle (Direct)"),
    "sensor_azimuth_direct": lambda: cf.azimuth_angle_attrs("Sensor Azimuth Angle (Direct)"),
    "solar_zenith_direct": lambda: cf.zenith_angle_attrs("Solar Zenith Angle (Direct)"),
    "solar_azimuth_direct": lambda: cf.azimuth_angle_attrs("Solar Azimuth Angle (Direct)"),
    "relative_azimuth_direct": lambda: cf.azimuth_angle_attrs("Relative Azimuth Angle (Direct)", valid_max=180.0),
}

#: Root variables that georeferencing makes.
GEOMETRY_VARIABLES = tuple(_GEOMETRY_ATTRS) + ("crs_wgs84",)

# Legacy metadata/gcp names collided with root latitude/longitude in SNAP
# (b5ff9508); current files use the gcp_ prefix.
_GCP_RENAMES = {"latitude": "gcp_latitude", "longitude": "gcp_longitude",
                "sourceX": "gcp_sourceX", "sourceY": "gcp_sourceY"}

_LEVEL_ALIASES = {"L2": "L2A"}


def _check_level(path, level: str, prefix: str) -> None:
    """Refuse products with the levels of format 2 and older: L1D, or an L1C
    that holds radiance. Their reflectance and radiance would otherwise be
    mistaken for another level's."""
    expected = {"L1B": "Lt", "L1C": "rhot"}.get(level)
    if level == "L1D" or (expected is not None and prefix != expected):
        raise ValueError(f"{path}: a {level} product with {prefix!r} uses the levels from before format "
                         f"{PRODUCT_FORMAT_VERSION} (L1C georeferenced radiance, L1D reflectance; now L1B and L1C). "
                         f"Process the capture again from L1A.")


def _newer_format(attrs) -> str | None:
    """The file's product format if it is newer than this package's, else
    None. Older formats, files without the attribute and unreadable values
    give None."""
    from packaging.version import InvalidVersion, Version
    file_format = str(attrs.get("product_format_version", "1"))
    try:
        return file_format if Version(file_format) > Version(PRODUCT_FORMAT_VERSION) else None
    except InvalidVersion:
        return None


def _newer_than_installed(file_format: str) -> str:
    from hypso.versioning import package_info
    return (f"product format {file_format} is newer than {PRODUCT_FORMAT_VERSION}, the format of the installed "
            f"hypso {package_info('hypso')['version']}")


def _check_format(path, attrs) -> None:
    """Warn if the file's product format is newer than this package's."""
    file_format = _newer_format(attrs)
    if file_format:
        warnings.warn(f"{path}: {_newer_than_installed(file_format)}. It may be read incorrectly; update hypso.",
                      UserWarning, stacklevel=3)


def _level_key(processing_level: str) -> str:
    level = str(processing_level).upper()
    return _LEVEL_ALIASES.get(level, level)


# --------------------------------------------------------------------------
# read
# --------------------------------------------------------------------------

def _scalar(value) -> float:
    # radiation_wavelength was a 1-element tuple in pre-refactor files
    # (trailing-comma bug) - accept either form.
    return float(np.ravel(value)[0])


def _band_variables(ds: xr.Dataset) -> list:
    """Per-band 2D product variables (carry both `band` and `wavelength`
    attrs), sorted by their `band` index - never by name or file order."""
    dims = spatial_dims(ds)
    names = [n for n, v in ds.data_vars.items()
             if v.dims == dims and "band" in v.attrs and "wavelength" in v.attrs]
    return sorted(names, key=lambda n: int(ds[n].attrs["band"]))


def _flag_variables(ds: xr.Dataset) -> list:
    """CF flag variables (masks, see hypso.masks.flags), by their
    flag_meanings attribute."""
    return [n for n, v in ds.data_vars.items() if v.dims == spatial_dims(ds) and "flag_meanings" in v.attrs]


def _extra_variables(ds: xr.Dataset, exclude) -> list:
    """Other (lines, samples) variables - derived products, including an AC
    tool's own flags - excluding band, geometry, grid-mapping and
    pixel_flags variables."""
    from hypso.masks.flags import FLAGS_NAME
    skip = set(exclude) | set(_GEOMETRY_ATTRS) | {"crs_wgs84", GRID_MAPPING, FLAGS_NAME}
    return [n for n, v in ds.data_vars.items() if v.dims == spatial_dims(ds) and n not in skip]


def list_band_variables(path) -> list:
    """Per-band metadata of a product file, without reading pixel data.

    Returns
    -------
    list of dict
        ``{"name", "band", "wavelength", "radiation_wavelength", "fwhm",
        "units", "long_name"}`` sorted by band index, or one entry with band
        None for a single-cube (datacube) file. Used by the Satpy readers.
    """
    import netCDF4
    with netCDF4.Dataset(path) as f:
        group = f["products"] if "products" in f.groups else f
        bands = [(n, v) for n, v in group.variables.items()
                 if v.dimensions in (SPATIAL_DIMS, GRID_DIMS) and "band" in v.ncattrs()
                 and "wavelength" in v.ncattrs()]
        if not bands:
            cubes = [(n, v) for n, v in group.variables.items() if len(v.dimensions) == 3]
            return [{"name": n, "band": None, "wavelength": None, "radiation_wavelength": None, "fwhm": None,
                     "units": getattr(v, "units", ""), "long_name": getattr(v, "long_name", "")} for n, v in cubes]
        bands.sort(key=lambda item: int(item[1].band))
        return [{"name": n, "band": int(v.band), "wavelength": float(v.wavelength),
                 "radiation_wavelength": _scalar(getattr(v, "radiation_wavelength", v.wavelength)),
                 "fwhm": float(v.fwhm), "units": getattr(v, "units", ""), "long_name": getattr(v, "long_name", "")}
                for n, v in bands]


def _fwhm_from_profile(sat_id: str, wavelengths: np.ndarray) -> np.ndarray:
    # The sensor profile's table, interpolated as CaptureParams.fwhm, for
    # files that store no per-band fwhm (ground-station L1A).
    from hypso.processing.capture import interpolate_fwhm
    from hypso.sensors import get_sensor_profile
    profile = get_sensor_profile(sat_id)
    return interpolate_fwhm(profile.fwhm_lookup_wl, profile.fwhm_lookup_fwhm, wavelengths)


def _sat_id(attrs) -> str | None:
    """``sat_id``, or for files without it (the old ground software's L1A) the satellite in ``instrument``
    ("HYPSO-1 Hyperspectral Imager")."""
    if attrs.get("sat_id"):
        return attrs["sat_id"]
    instrument = attrs.get("instrument")
    found = re.match(r"(HYPSO-\d+)\b", str(instrument or ""))
    return found.group(1) if found else instrument


def _l1a_wavelengths(raw: xr.DataTree) -> np.ndarray:
    """A ground-station L1A's band wavelengths: ``metadata/corrections/wavelengths``, or for HYPSO-1 L1A from the
    old ground software (2024, which wrote ``rad_matrix`` and ``spec_coeffs`` only) its ``spec_coeffs``: the
    polynomial of wavelength over the full-frame detector column (highest power first), averaged over each band's
    ``bin_factor`` columns of the AOI, as the spectral coefficient files are (calibration.correction)."""
    corrections = raw["metadata/corrections"].to_dataset(inherit=False)
    if "wavelengths" in corrections:
        return corrections["wavelengths"].values
    coeffs = corrections["spec_coeffs"].values if "spec_coeffs" in corrections else None
    if coeffs is None or coeffs.ndim != 1 or not 2 <= coeffs.size <= 6:
        raise KeyError("metadata/corrections has neither wavelengths nor spec_coeffs polynomial coefficients")
    config = raw["metadata/capture_config"].attrs
    x_start, bin_factor = int(config["aoi_x"]), int(config["bin_factor"])
    columns = np.arange(x_start, x_start + int(config["column_count"]), dtype=float)
    return np.polyval(np.asarray(coeffs, dtype=float), columns).reshape(-1, bin_factor).mean(axis=1)


def _product_from_bands(ds: xr.Dataset, names: list):
    prefix = names[0].rsplit("_", 1)[0]
    cube = np.stack([ds[n].values for n in names], axis=-1)
    coords = {
        "wavelength": ("bands", [float(ds[n].attrs["wavelength"]) for n in names]),
        "radiation_wavelength": ("bands", [_scalar(ds[n].attrs.get("radiation_wavelength", ds[n].attrs["wavelength"]))
                                           for n in names]),
        "fwhm": ("bands", [float(ds[n].attrs["fwhm"]) for n in names]),
        BAND_INDEX: ("bands", [int(ds[n].attrs["band"]) for n in names]),
    }
    return prefix, xr.DataArray(cube, dims=product_dims(ds), coords=coords)


def _product_from_cube(name: str, var: xr.DataArray, wavelengths, sat_id: str, dims: tuple):
    def per_band(attr):
        # atleast_1d: netCDF returns a one-band cube's attributes as scalars.
        values = np.atleast_1d(var.attrs[attr]) if attr in var.attrs else None
        return values if values is not None and values.size == var.shape[-1] else None

    wavelengths = np.atleast_1d(np.asarray(wavelengths, dtype=float))
    # files written before radiation_wavelengths and band_index were stored have neither
    precise = per_band("radiation_wavelengths")
    fwhm = per_band("fwhm")
    if fwhm is None:
        fwhm = _fwhm_from_profile(sat_id, wavelengths)
    coords = {"wavelength": ("bands", np.around(wavelengths, 1)),
              "radiation_wavelength": ("bands", wavelengths if precise is None else precise.astype(float)),
              "fwhm": ("bands", fwhm.astype(float))}
    indices = per_band(BAND_INDEX)
    if indices is not None:
        coords[BAND_INDEX] = ("bands", indices.astype(int))
    return name, xr.DataArray(var.values, dims=dims + ("bands",), coords=coords)


def source_layout(path) -> str:
    """A product file's layout: ``"current"``, ``"legacy"`` (``/products`` and ``/geometry`` groups) or ``"ground_station_l1a"``."""
    import netCDF4
    with netCDF4.Dataset(path) as f:
        if "products" not in f.groups:
            return "current"
        return "ground_station_l1a" if "dn" in f["products"].variables else "legacy"


def read_product(path, wavelength_range=None, wavelengths=None, indices=None) -> xr.DataTree:
    """Read any supported HYPSO product file into the in-memory model.

    Parameters
    ----------
    path : str or pathlib.Path
    wavelength_range, wavelengths, indices : optional
        Read only some bands, selected as in
        :func:`hypso.processing.bands.select_bands` (at most one of them).
        Only the selected band variables are read from the file; a file
        holding the cube as one variable is read whole and then subset.

    Returns
    -------
    xarray.DataTree
        See the module description. ``tree.encoding["source"]`` holds the
        path (not written back).

    Raises
    ------
    ValueError
        If no product cube or processing level is found, or the file uses the
        levels from before format 3.0.

    Warns
    -----
    UserWarning
        If the file's ``product_format_version`` is newer than this package's.
    """
    raw = xr.open_datatree(path, engine="netcdf4", mask_and_scale=False, decode_times=False,
                           decode_coords=False, decode_timedelta=False)
    try:
        root = raw.to_dataset(inherit=False)
        _check_format(path, root.attrs)
        legacy = "products" in raw.children
        products = raw["products"].to_dataset(inherit=False) if legacy else root
        geometry = (raw["geometry"].to_dataset(inherit=False)
                    if legacy and "geometry" in raw.children else root)

        sat_id = _sat_id(root.attrs)
        names = _band_variables(products)
        left_out = set()                    # the bands a selection leaves out, with their uncertainties
        selection = {k: v for k, v in (("wavelength_range", wavelength_range), ("wavelengths", wavelengths),
                                       ("indices", indices)) if v is not None}
        if selection and names:
            # Choose the band variables from their attributes; only these are read below.
            from hypso.processing.bands import _positions
            proxy = xr.DataArray(np.zeros(len(names)), dims="bands", coords={
                "radiation_wavelength": ("bands", [_scalar(products[n].attrs.get("radiation_wavelength",
                                                                                   products[n].attrs["wavelength"]))
                                                   for n in names]),
                BAND_INDEX: ("bands", [int(products[n].attrs["band"]) for n in names])})
            every, names = names, [names[i] for i in _positions(proxy, wavelength_range, wavelengths, indices)]
            left_out = {name for n in set(every) - set(names) for name in (n, UNCERTAINTY_PREFIX + n)}
        cubeless = is_cubeless(root.attrs)
        if cubeless:
            if selection:
                raise ValueError(f"{path}: a {root.attrs.get('processing_level')} product without a cube has no "
                                 "bands to select")
            prefix = cube = None
        elif names:
            prefix, cube = _product_from_bands(products, names)
        else:
            cubes = [n for n, v in products.data_vars.items() if v.ndim == 3]
            if len(cubes) != 1:
                raise ValueError(f"{path}: no per-band product variables and {len(cubes)} 3D cubes")
            var = products[cubes[0]]
            wavelengths = var.attrs.get("wavelengths")
            if wavelengths is None or np.size(wavelengths) != var.shape[-1]:
                wavelengths = _l1a_wavelengths(raw)
            prefix, cube = _product_from_cube(cubes[0], var, wavelengths, sat_id, spatial_dims(products))
            if prefix == "Lt" and root.attrs.get("processing_level") == "L1A" and np.issubdtype(var.dtype, np.integer):
                prefix = "dn"       # the old ground software's L1A calls its raw counts Lt

        level = root.attrs.get("processing_level") or ("L1A" if prefix == "dn" else None)
        if level is None:
            raise ValueError(f"{path}: no processing_level attribute")
        _check_level(path, _level_key(level), prefix)

        dims = spatial_dims(products)
        out = xr.Dataset({} if cubeless else {prefix: cube},
                         attrs={**root.attrs, "processing_level": _level_key(level)})
        if sat_id and "sat_id" not in out.attrs:
            out.attrs["sat_id"] = sat_id
        for name in _GEOMETRY_ATTRS:
            if name in geometry.data_vars:
                out[name] = (dims, geometry[name].values)
        if dims == GRID_DIMS:
            for name in GRID_DIMS:
                out.coords[name] = (name, products[name].values, dict(products[name].attrs))
            out[GRID_MAPPING] = ((), products[GRID_MAPPING].values, dict(products[GRID_MAPPING].attrs))
        elif "latitude" in out and "crs_wgs84" in geometry.data_vars:
            out["crs_wgs84"] = ((), geometry["crs_wgs84"].values)
        extra = _extra_variables(products, [] if cubeless else left_out.union(names))
        for name in dict.fromkeys(_flag_variables(products) + extra):
            attrs = {k: v for k, v in products[name].attrs.items() if k not in ("coordinates", "grid_mapping")}
            out[name] = (dims, products[name].values, attrs)

        tree = xr.DataTree(out)
        if "metadata" in raw.children:
            for node in raw["metadata"].subtree:
                ds = node.to_dataset(inherit=False).load()
                if node.path.endswith("/gcp"):
                    ds = ds.rename({k: v for k, v in _GCP_RENAMES.items() if k in ds.variables})
                if "bands" in ds.dims and not cubeless and ds.sizes["bands"] != out.sizes["bands"]:
                    # full-band metadata under a band subset (see select_bands)
                    ds = ds.rename_dims({"bands": "bands_full"})
                tree[node.path] = xr.DataTree(ds)
        if selection:
            # Same bookkeeping as select_bands (band_index, metadata/srf trimmed,
            # processing step); the cube already holds only the read bands.
            from hypso.processing.bands import select_bands
            if names:
                selection = {"indices": tree.dataset[prefix][BAND_INDEX].values}
            tree.encoding["source"] = str(path)
            tree = select_bands(tree, **selection)
        # Not written to files; processing steps record it as their input.
        tree.encoding["source"] = str(path)
        return tree
    finally:
        raw.close()


# --------------------------------------------------------------------------
# write
# --------------------------------------------------------------------------

#: Levels whose products are 2D variables only, without a band cube.
CUBELESS_LEVELS = ("L2B",)


#: Child node of an in-memory L2A holding the AC tool's other per-band outputs
#: (2D variables); Product.write writes it as the L2A.AUX file, never into the L2A.
INTERMEDIATES_NODE = "ac_intermediates"


def is_cubeless(attrs) -> bool:
    """Whether a product with these global attributes has no band cube: L2B,
    and the L2A.AUX file of an AC tool's other outputs."""
    from hypso.io.naming import AUX_QUANTITY
    level = _level_key(attrs.get("processing_level", "") or "")
    return level in CUBELESS_LEVELS or (level == "L2A" and attrs.get("l2a_quantity") == AUX_QUANTITY)


def is_georeferenced(tree: xr.DataTree) -> bool:
    """Whether the product has pixel coordinates (an L1B only after georeferencing)."""
    return "latitude" in tree.dataset.data_vars


def has_cube(tree: xr.DataTree) -> bool:
    """Whether the product has a band cube (every level but L2B and L2A.AUX)."""
    return not is_cubeless(tree.attrs)


def product_name(tree: xr.DataTree) -> str:
    if not has_cube(tree):
        raise ValueError(f"{tree.attrs['processing_level']} products have no band cube; their products are "
                         "2D variables")
    dims = product_dims(tree.dataset)
    cubes = [n for n, v in tree.dataset.data_vars.items() if v.dims == dims]
    if len(cubes) != 1:
        raise ValueError(f"expected one {dims} product cube at the root, found {cubes}")
    return cubes[0]


def _encoding(var: xr.DataArray, dtype=None) -> dict:
    enc = {"_FillValue": None}
    if var.ndim:
        enc.update(ENCODING, chunksizes=var.shape)
    if dtype is not None:
        enc["dtype"] = dtype
    return enc


def _root_dataset(tree: xr.DataTree, datacube: bool, significant_bits=SIGNIFICANT_BITS):
    """Root Dataset as written, plus its encoding."""
    ds = tree.dataset
    cubeless = not has_cube(tree)
    prefix = None if cubeless else product_name(tree)
    schema = get_schema(_level_key(ds.attrs["processing_level"]))
    cube = None if cubeless else ds[prefix]
    has_geometry = "latitude" in ds.data_vars
    dims = spatial_dims(ds)
    gridded = dims == GRID_DIMS
    # Gridded: x/y + `crs` define the grid; latitude/longitude are auxiliary.
    geolocation = ({**cf.geolocation_ref_attrs(), "grid_mapping": GRID_MAPPING} if gridded
                   else cf.geolocation_ref_attrs())
    units = schema.product_units
    long_name = schema.product_long_name
    standard_name = schema.product_standard_name
    if schema.processing_level in ("L2", "L2A") and prefix in cf.L2A_PRODUCTS:
        product = cf.L2A_PRODUCTS[prefix]
        units, long_name, standard_name = product["units"], product["long_name"], product.get("standard_name")
    dtype = "u2" if prefix == "dn" else "f4"
    quantize = {}
    if significant_bits is not None and dtype == "f4":
        # netCDF4's significant_digits means bits for BitRound
        quantize = {"significant_digits": int(significant_bits), "quantize_mode": "BitRound"}

    out, encoding = {}, {}
    if cubeless:
        pass
    elif datacube:
        attrs = {"units": units, "long_name": long_name, "wavelength_units": "nanometers",
                 **({"standard_name": standard_name} if standard_name else {}),
                 "fwhm": cube["fwhm"].values, "wavelengths": cube["wavelength"].values,
                 "radiation_wavelengths": cube["radiation_wavelength"].values,
                 BAND_INDEX: band_indices(cube).astype(np.int32)}
        if has_geometry:
            attrs.update(geolocation)
        out[prefix] = xr.Variable(dims + ("bands",), cube.values, attrs)
        encoding[prefix] = {**_encoding(out[prefix], dtype), **quantize}
    else:
        indices = band_indices(cube)
        for band in range(cube.sizes["bands"]):
            wave = float(cube["wavelength"].values[band])
            wave_name = band_label(wave)
            name = f"{prefix}_{wave_name}"
            attrs = cf.band_attrs(
                long_name=f"{long_name} Band {indices[band]} ({wave_name} nm)",
                units=units,
                wavelength_nm=wave,
                radiation_wavelength_nm=float(cube["radiation_wavelength"].values[band]),
                fwhm=float(cube["fwhm"].values[band]),
                wave_name=wave_name,
                band_index=int(indices[band]),
                include_geolocation=has_geometry,
                var_name=name,
                standard_name=standard_name,
            )
            if has_geometry:
                attrs.update(geolocation)
            if UNCERTAINTY_PREFIX + name in ds.data_vars:
                attrs["ancillary_variables"] = UNCERTAINTY_PREFIX + name
            out[name] = xr.Variable(dims, cube.values[:, :, band], attrs)
            encoding[name] = {**_encoding(out[name], dtype), **quantize}

    for name, builder in _GEOMETRY_ATTRS.items():
        if name in ds.data_vars:
            out[name] = xr.Variable(dims, ds[name].values, builder())
            encoding[name] = _encoding(out[name], "f4")
    for name in dict.fromkeys(_flag_variables(ds) + _extra_variables(ds, [prefix])):
        var_attrs = {k: v for k, v in ds[name].attrs.items() if k not in ("coordinates", "grid_mapping")}
        if has_geometry:
            var_attrs.update(geolocation)
        out[name] = xr.Variable(dims, ds[name].values, var_attrs)
        encoding[name] = _encoding(out[name])
        if cubeless and out[name].dtype.kind == "f":
            # L2B's products are its float variables: written as float32, quantized like band variables
            encoding[name] = {**_encoding(out[name], "f4"), **quantize}
        elif name.startswith(UNCERTAINTY_PREFIX) and quantize:
            encoding[name] = {**_encoding(out[name], "f4"), **quantize,
                              "significant_digits": min(UNCERTAINTY_BITS, quantize["significant_digits"])}
    if gridded:
        for name in GRID_DIMS:
            out[name] = xr.Variable((name,), ds[name].values, dict(ds[name].attrs))
            encoding[name] = _encoding(out[name])
        out[GRID_MAPPING] = xr.Variable((), ds[GRID_MAPPING].values, dict(ds[GRID_MAPPING].attrs))
        encoding[GRID_MAPPING] = _encoding(out[GRID_MAPPING], "i4")
    elif has_geometry:
        # The grid-mapping variable's value carries no meaning (CF reads only
        # its attrs); keep the source file's, else 0.
        value = ds["crs_wgs84"].values if "crs_wgs84" in ds.variables else np.int32(0)
        out["crs_wgs84"] = xr.Variable((), value, cf.crs_wgs84_attrs())
        encoding["crs_wgs84"] = _encoding(out["crs_wgs84"], "i4")

    # Writing is not a processing step: history lines come from
    # provenance.add_step, not from here.
    level = _level_key(schema.processing_level)
    attrs = dict(ds.attrs)
    title = schema.title
    if level == "L1B":                  # the one level with and without geometry
        attrs["georeferenced"] = "true" if has_geometry else "false"
        title += " (georeferenced)" if has_geometry else ""
    attrs.update(cf.global_attrs(level, title))
    attrs["Conventions"] = f"{cf.CONVENTIONS}, ACDD-1.3"
    attrs["processing_level"] = level   # "L2A", not the format-1 "L2"
    attrs["product_format_version"] = PRODUCT_FORMAT_VERSION
    attrs["date_created"] = utc_now()
    # Lossless files say so too, so a reader never has to guess.
    attrs["band_quantization"] = (f"BitRound, {quantize['significant_digits']} significant bits (max relative "
                                  f"error {2.0 ** -(quantize['significant_digits'] + 1):.1e})"
                                  if quantize else "none (lossless)")
    if has_geometry:
        lat, lon = ds["latitude"].values, ds["longitude"].values
        attrs.update(geospatial_lat_min=float(np.nanmin(lat)), geospatial_lat_max=float(np.nanmax(lat)),
                     geospatial_lon_min=float(np.nanmin(lon)), geospatial_lon_max=float(np.nanmax(lon)),
                     geospatial_lat_units="degrees_north", geospatial_lon_units="degrees_east")
    return xr.Dataset(out, attrs=attrs), encoding


def write_product(tree: xr.DataTree, path, datacube: bool = False,
                  significant_bits=SIGNIFICANT_BITS) -> None:
    """Write a product tree in the current file format.

    Parameters
    ----------
    tree : xarray.DataTree
        In-memory model (see the module description).
    path : str or pathlib.Path
    datacube : bool, default False
        Write the cube as one 3D variable instead of one variable per band.
    significant_bits : int or None, default 14
        Keep this many significant mantissa bits of the float band variables
        (L1B-L2A; netCDF BitRound, max relative error ``2**-(bits + 1)``;
        values stay float32, NaN is kept, readers need nothing special). None
        writes them lossless. L1A counts, geometry, derived variables and
        metadata are always lossless. Recorded in the ``band_quantization``
        global attribute.
    """
    root, root_encoding = _root_dataset(tree, datacube, significant_bits)
    nodes = {"/": root}
    encoding = {"/": root_encoding}
    for node in tree.subtree:
        if node.is_root:
            continue
        if node.path.lstrip("/").split("/")[0] == INTERMEDIATES_NODE:
            # written as their own L2A.AUX file by Product.write
            if node.parent.is_root:
                logger.warning("write_product does not write the AC tool's intermediates (%d variables); "
                               "Product.write writes them as an L2A.AUX file", len(node.dataset.data_vars))
            continue
        ds = node.to_dataset(inherit=False)
        nodes[node.path] = ds
        encoding[node.path] = {name: _encoding(var) for name, var in ds.variables.items()}
    write_netcdf_safely(xr.DataTree.from_dict(nodes), path, encoding)


def _sha256(path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def write_netcdf_safely(tree: xr.DataTree, path, encoding=None, retries: int = 1) -> Path:
    """Write a DataTree to NetCDF so that ``path`` is either the complete file or untouched.

    The file is written on local disk first (``$HYPSO_WRITE_TMPDIR``, default the system temporary
    directory), copied next to the destination as ``<name>.part``, checked (SHA-256 of the copy against
    the local file) and renamed into place. An HDF or I/O error retries the whole write ``retries``
    times. Writing NetCDF/HDF5 directly to a network file system failed now and then ("NetCDF: HDF
    error" in about 1 of 100 writes to the NFS home, 2026-11); a plain sequential copy is far less
    exposed, and a failed attempt never leaves a partial file under the real name.
    """
    import os
    import shutil
    import tempfile
    path = Path(path)
    tmp_dir = os.environ.get("HYPSO_WRITE_TMPDIR") or tempfile.gettempdir()
    last_error = None
    for attempt in range(retries + 1):
        fd, local = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".nc", dir=tmp_dir)
        os.close(fd)
        part = path.with_name(path.name + ".part")
        try:
            tree.to_netcdf(local, engine="netcdf4", encoding=encoding)
            shutil.copyfile(local, part)
            if _sha256(local) != _sha256(part):
                raise OSError(f"copy of {path.name} to {path.parent} does not match the written file")
            os.replace(part, path)
            return path
        except (RuntimeError, OSError) as error:        # netCDF4 raises RuntimeError("NetCDF: HDF error")
            last_error = error
            logger.warning("writing %s failed (attempt %d of %d): %s", path.name, attempt + 1, retries + 1, error)
            part.unlink(missing_ok=True)
        finally:
            Path(local).unlink(missing_ok=True)
    raise last_error


def _name_fields(tree: xr.DataTree, level: str, name=None) -> tuple:
    """(method or source, quantity or group) for the file name of an L2A or L2B; (None, None) for other levels.

    The method comes from the source's file name when it has one, else from the
    product. The quantity comes from the product: the cube's variable, or for the
    products without a cube (L2A.AUX, L2B) ``l2a_quantity`` or ``l2b_group``.
    These are the rules of :meth:`hypso.api.Product.filename`.
    """
    attrs = tree.attrs
    if level == "L2A":
        from hypso.io.naming import name_method
        return (name_method((name and name.ac) or attrs["atmospheric_correction"]),
                product_name(tree) if has_cube(tree) else attrs["l2a_quantity"])
    if level == "L2B":
        return (name and name.ac) or attrs["l2b_source"], attrs["l2b_group"]
    return None, None


def _converted_from(path) -> str | None:
    """The source file name recorded by the ``convert`` step of an existing
    product; None if it has no such step or cannot be read."""
    import netCDF4
    try:
        with netCDF4.Dataset(path) as f:
            return str(f["metadata/processing/convert"].getncattr("input_file"))
    except (OSError, IndexError, KeyError, AttributeError):
        return None


def convert_product(src, out_dir=None, overwrite: bool = False) -> Path:
    """Convert a product file of any supported layout to the current format.

    Parameters
    ----------
    src : str or pathlib.Path
    out_dir : str or pathlib.Path, optional
        Default: next to ``src``.
    overwrite : bool, default False
        Replace an existing file of the new name even if it was not converted
        from a file of ``src``'s name.

    Returns
    -------
    pathlib.Path
        The new file, named by :mod:`hypso.io.naming`. A ``convert`` step is
        recorded; the source file is left untouched. The target and time come
        from the source's name, or from its attributes if the name does not
        match a known pattern.

    Raises
    ------
    ValueError
        If ``src``'s product format is newer than this package's: the result
        would lose what this version does not read and be labelled with this
        package's format, so a later read could not warn about it.
    FileExistsError
        If a file of the new name exists and was not converted from a file of
        ``src``'s name, e.g. another rebuffered copy of the capture
        (``..._2-l1a.nc`` and ``..._3-l1a.nc`` get the same name) or a product
        written by processing. Converting the same source again replaces its
        own output. Only file names are recorded, so two sources of the same
        name in different folders count as the same.
    """
    import netCDF4
    src = Path(src)
    with netCDF4.Dataset(src) as f:
        newer = _newer_format({name: f.getncattr(name) for name in f.ncattrs()})
    if newer:
        raise ValueError(f"{src}: {_newer_than_installed(newer)}. Converting it would drop what this version does not "
                         f"read and label the result {PRODUCT_FORMAT_VERSION}; update hypso to convert it.")
    tree = read_product(src)
    attrs = tree.attrs
    level = _level_key(attrs["processing_level"])
    sat_id = attrs.get("sat_id") or attrs.get("instrument")
    try:
        name = parse_product_name(src)
    except ValueError:
        # e.g. a rebuffered capture's <target>_<time>Z_2-l1a.nc: name it from the file's attributes
        if not attrs.get("location_description") or not (attrs.get("date_aquired")
                                                         or attrs.get("timestamp_acquired")):
            raise
        from hypso.api import Product
        filename = Product(tree).filename()
    else:
        ac, quantity = _name_fields(tree, level, name)
        filename = make_product_name(sat_id, name.time, name.target, level, ac=ac, grid=name.grid,
                                     label=name.label, quantity=quantity).filename()
    dst = Path(out_dir or src.parent) / filename
    if dst.resolve() == src.resolve():
        raise ValueError(f"{src} is already a current-format product name")
    if dst.exists() and not overwrite:
        previous = _converted_from(dst)
        if previous != src.name:
            made = f"converted from {previous}" if previous else "not made by convert_product"
            raise FileExistsError(f"{dst} exists and was {made}; not replacing it with the conversion of {src.name}. "
                                  "Convert into another out_dir, or pass overwrite=True.")
    add_step(tree, "convert", input_file=src, parameters={"source_layout": source_layout(src)})
    write_product(tree, dst)
    return dst
