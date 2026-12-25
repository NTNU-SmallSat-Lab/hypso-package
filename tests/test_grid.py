"""hypso.grid: grids and regridding, on synthetic products."""
import numpy as np
import pytest
import xarray as xr

from hypso import Product
from hypso.grid import utm_crs


@pytest.mark.parametrize("longitudes, epsg", [
    ([12.0, 12.6], 32633),
    ([179.0, 179.6], 32660),
    ([-179.6, -179.0], 32601),
    ([179.6, 179.9, -179.9], 32660),            # across the antimeridian, centre west of it
    ([179.9, -179.9, -179.6], 32601),           # centre east of it
    ([179.9, 180.1, 180.4], 32601),             # the same in 0-360, as hypso.maps gives them
])
def test_utm_zone_of_the_scene_centre(longitudes, epsg):
    assert utm_crs(np.full(len(longitudes), 45.0), longitudes).to_epsg() == epsg


@pytest.mark.parametrize("west, grid", [(179.65, "utm60s_"), (179.85, "utm1s_")])
def test_regrid_across_the_antimeridian(west, grid):
    line, sample = np.mgrid[0:60, 0:50]
    dims = ("lines", "samples")
    root = xr.Dataset(
        {"Lt": (dims + ("bands",), np.ones((60, 50, 1), np.float32)),
         "latitude": (dims, -17.5 + 0.008 * line),
         "longitude": (dims, (west + 0.01 * sample + 180) % 360 - 180)},
        coords={"wavelength": ("bands", [550.0]), "radiation_wavelength": ("bands", [550.0]),
                "fwhm": ("bands", [3.5])},
        attrs={"processing_level": "L1B", "sat_id": "HYPSO-2"})
    gridded = Product(xr.DataTree(root)).regrid()
    assert gridded.grid.startswith(grid)
    assert np.isfinite(gridded.cube.values).mean() > 0.9           # the swath fills its grid
    assert (np.diff(gridded.geometry["latitude"].values, axis=0) < 0).all()      # north is up
