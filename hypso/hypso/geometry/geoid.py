"""Geoid heights (EGM2008) for direct georeferencing.

The geoid is the equipotential surface of the Earth's gravity field that mean sea level
follows. EGM2008 (NGA's Earth Gravitational Model 2008) is a spherical-harmonic model of that
gravity field; the geoid is derived from it and given as the undulation ``N``: the height of
the geoid above the WGS84 ellipsoid, -107 m (south of India) to +86 m (New Guinea). The
ocean surface lies on the geoid to within about 1-2 m (dynamic topography, tides), so for
water targets the geoid, not the ellipsoid, is the ground. Land heights (DEMs such as
Copernicus GLO-30/90) are given above the same geoid, so a DEM would add to this.

The grid is PROJ's ``us_nga_egm08_25.tif`` (2.5 arc-minutes, from NGA), read through PROJ's
network access: PROJ fetches only the tiles a capture needs from cdn.proj.org and keeps them
in its cache (``~/.local/share/proj/cache.db``), or reads the whole file if it is installed
(``projsync --file us_nga_egm08_25.tif``). An explicit ``vgridshift`` pipeline is used on
purpose: a CRS-to-CRS transformer (EPSG:4979 to EPSG:4326+3855) silently returns ``N = 0``
when the grid cannot be had, while this pipeline raises :class:`GeoidUnavailable`.

Processes running side by side share PROJ's cache file, and a lookup that finds it locked by
another process fails. Such a lookup is retried (``GEOID_LOCK_RETRIES``, with a growing wait)
before it counts as unavailable.
"""
import random
import time
from functools import lru_cache

import numpy as np

#: The geoid model and the PROJ grid it is read from.
GEOID_MODEL = "EGM2008"
GEOID_GRID = "us_nga_egm08_25.tif"
#: Retries of a lookup that failed because another process held PROJ's cache lock.
GEOID_LOCK_RETRIES = 6


class GeoidUnavailable(RuntimeError):
    """The geoid grid could not be read (no network access and not installed)."""


@lru_cache(maxsize=1)
def _transformer():
    import pyproj
    from pyproj.exceptions import ProjError

    pyproj.network.set_network_enabled(True)
    # lon, lat (deg), h -> lon, lat, h + N: vgridshift with multiplier +1 adds the grid value
    pipeline = ("+proj=pipeline "
                "+step +proj=unitconvert +xy_in=deg +xy_out=rad "
                f"+step +proj=vgridshift +grids={GEOID_GRID} +multiplier=1 "
                "+step +proj=unitconvert +xy_in=rad +xy_out=deg")
    try:
        return pyproj.Transformer.from_pipeline(pipeline)
    except ProjError as e:
        raise GeoidUnavailable(f"{GEOID_MODEL} grid {GEOID_GRID} not available: {e}") from e


def _is_lock_error(error) -> bool:
    return "lock" in str(error).lower()


def _lookup(lon, lat) -> np.ndarray:
    """``N`` at finite lon/lat; retries while PROJ's cache is locked by another process."""
    from pyproj.exceptions import ProjError

    for attempt in range(GEOID_LOCK_RETRIES + 1):
        try:
            _, _, h = _transformer().transform(lon, lat, np.zeros(lon.shape), errcheck=True)
            return h
        except ProjError as e:
            if not _is_lock_error(e) or attempt == GEOID_LOCK_RETRIES:
                raise GeoidUnavailable(f"{GEOID_MODEL} lookup failed: {e}") from e
            time.sleep(0.1 * 2 ** attempt * (1 + random.random()))


def geoid_height(latitude, longitude) -> np.ndarray:
    """Geoid undulation ``N`` (m above the WGS84 ellipsoid), EGM2008, at geodetic latitude and
    longitude (degrees, any shape). NaN in gives NaN out.

    Raises :class:`GeoidUnavailable` if the grid cannot be read.
    """
    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    ok = np.isfinite(lat) & np.isfinite(lon)
    n = np.full(lat.shape, np.nan)
    if ok.any():
        n[ok] = _lookup(lon[ok], lat[ok])
    if not np.all(np.isfinite(n[ok])):
        raise GeoidUnavailable(f"{GEOID_MODEL} lookup returned non-finite heights")
    return n
