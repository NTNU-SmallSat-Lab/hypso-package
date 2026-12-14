"""The EGM2008 geoid as the ground surface of direct georeferencing (26.12).

The intersection and iteration tests replace the geoid lookup by a stub, so they need no
network; the lookup test needs the EGM2008 grid (PROJ's CDN or a local install) and is skipped
without it.
"""
import numpy as np
import pyproj
import pytest

import hypso.geometry.geometry as hgg
from hypso.geometry import GROUND_SURFACE, GeoidUnavailable, direct_georeference, geoid_height
from hypso.geometry.utils import R_eq, ellipsoid_line_intersection, f

from test_attitude_frame import _pose

TO_ECEF = pyproj.Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
TO_LLH = pyproj.Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)


def test_default_ground_surface_is_the_geoid():
    assert GROUND_SURFACE == "geoid"


def test_geoid_heights_known_places():
    try:
        n = geoid_height([45.43, 5.0, -8.0, 63.4], [12.33, 78.0, 147.0, 10.4])
    except GeoidUnavailable as e:
        pytest.skip(str(e))
    # EGM2008: Venice ~44 m, the Indian Ocean low ~-105 m, New Guinea ~+85 m, Trondheim ~40 m
    np.testing.assert_allclose(n, [44.0, -104.6, 84.6, 39.8], atol=0.5)


def test_geoid_height_keeps_shape_and_nan():
    try:
        n = geoid_height(np.array([[0.0, np.nan]]), np.array([[0.0, 0.0]]))
    except GeoidUnavailable as e:
        pytest.skip(str(e))
    assert n.shape == (1, 2) and np.isfinite(n[0, 0]) and np.isnan(n[0, 1])


def test_height_zero_is_bit_identical_to_the_ellipsoid():
    p = np.array([6878137.0, 1000.0, -2000.0])
    d = np.array([-0.99, 0.1, 0.05]); d /= np.linalg.norm(d)
    old_f = 1.0 / ((1.0 - f) ** 2)
    hh = 1 - (1 - old_f) * d[2] ** 2
    c1 = (d[0] * p[0] + d[1] * p[1] + old_f * d[2] * p[2]) / hh
    c2 = (p[0] ** 2 + p[1] ** 2 + old_f * p[2] ** 2 - R_eq * R_eq) / hh
    t_old = -c1 - np.sqrt(c1 * c1 - c2)
    point, t = ellipsoid_line_intersection(p, d)
    assert t == t_old and np.array_equal(point, p + t_old * d)


def test_raised_ellipsoid_is_constant_geodetic_height():
    """Semi-axes a + h, b + h stand for the surface of geodetic height h: worst 0.15 mm."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(500):
        h = rng.uniform(-110, 110)
        lat, lon = rng.uniform(-89, 89), rng.uniform(-180, 180)
        sat = np.array(TO_ECEF.transform(lon, lat, 5e5))
        d = -sat / np.linalg.norm(sat) + rng.normal(0, 0.3, 3)
        d /= np.linalg.norm(d)
        p, t = ellipsoid_line_intersection(sat, d, h)
        if t > 0:
            worst = max(worst, abs(TO_LLH.transform(*p)[2] - h))
    assert worst < 1e-3


def test_unknown_ground_surface_is_refused():
    with pytest.raises(ValueError, match="ground_surface"):
        direct_georeference(_pose(4), ground_surface="dem")


@pytest.mark.parametrize("n_const", [-100.0, 60.0])
def test_geoid_surface_moves_the_hits_to_height_n(monkeypatch, n_const):
    """With a constant geoid height N, every ground point is N above the ellipsoid: the path
    shortens by N / cos(view zenith) and the nadir pixel barely moves."""
    monkeypatch.setattr(hgg, "geoid_height", lambda lat, lon: np.full(np.shape(lat), n_const))
    pose = _pose(4)
    lat_e, lon_e, geo_e = direct_georeference(pose.copy(), ground_surface="ellipsoid")
    lat_g, lon_g, geo_g = direct_georeference(pose.copy(), ground_surface="geoid")
    path_e, path_g = geo_e[3], geo_g[3]
    # nadir-ish centre pixel: path shorter by ~N
    mid = path_e.shape[1] // 2
    assert abs((path_e[:, mid] - path_g[:, mid]).mean() - n_const) < 0.5
    # ground points of the five computed samples lie at height N: check the edges via ECEF
    campos, bx, bz, _ = geo_g
    for k in (0, path_g.shape[1] - 1):
        dirs = hgg.pixel_view_directions(bx, bz, [k], 266, 1, hgg.HYPSO_FOV_DEG, hgg.BORESIGHT_OFFSET_DEG)[:, 0]
        hit = campos + path_g[:, k:k + 1] * dirs
        h = np.array([TO_LLH.transform(*p)[2] for p in hit])
        np.testing.assert_allclose(h, n_const, atol=0.01)
    # the edge pixels move sideways by about N * tan(view angle), the centre almost not
    shift_mid = np.hypot(lat_g[:, mid] - lat_e[:, mid], lon_g[:, mid] - lon_e[:, mid]) * 111.32e3
    shift_edge = np.hypot(lat_g[:, 0] - lat_e[:, 0], lon_g[:, 0] - lon_e[:, 0]) * 111.32e3
    assert np.all(shift_mid < 1.0)
    assert np.all(shift_edge > 0.5) and np.all(shift_edge < abs(n_const) * np.tan(np.radians(5)))


def test_geoid_failure_propagates(monkeypatch):
    def broken(lat, lon):
        raise GeoidUnavailable("no grid")
    monkeypatch.setattr(hgg, "geoid_height", broken)
    with pytest.raises(GeoidUnavailable):
        direct_georeference(_pose(4), ground_surface="geoid")
    lat, _, _ = direct_georeference(_pose(4), ground_surface="ellipsoid")
    assert np.shape(lat) == (4, 684)


def test_lookup_retries_while_the_proj_cache_is_locked(monkeypatch):
    from pyproj.exceptions import ProjError
    import hypso.geometry.geoid as g

    calls = []

    class Flaky:
        def transform(self, lon, lat, h, errcheck=True):
            calls.append(1)
            if len(calls) < 3:
                raise ProjError("Internal Proj Error: Cannot take exclusive lock on cache.db")
            return lon, lat, np.full(np.shape(lon), 12.5)

    monkeypatch.setattr(g, "_transformer", lambda: Flaky())
    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    assert np.all(g.geoid_height([10.0, 20.0], [5.0, 6.0]) == 12.5)
    assert len(calls) == 3


def test_lookup_gives_up_on_other_errors_and_after_the_retries(monkeypatch):
    from pyproj.exceptions import ProjError
    import hypso.geometry.geoid as g

    calls = []

    class Broken:
        def __init__(self, message):
            self.message = message

        def transform(self, lon, lat, h, errcheck=True):
            calls.append(1)
            raise ProjError(self.message)

    monkeypatch.setattr(g.time, "sleep", lambda s: None)
    monkeypatch.setattr(g, "_transformer", lambda: Broken("network error"))
    with pytest.raises(g.GeoidUnavailable):
        g.geoid_height([10.0], [5.0])
    assert len(calls) == 1
    calls.clear()
    monkeypatch.setattr(g, "_transformer", lambda: Broken("Cannot take exclusive lock"))
    with pytest.raises(g.GeoidUnavailable):
        g.geoid_height([10.0], [5.0])
    assert len(calls) == g.GEOID_LOCK_RETRIES + 1
