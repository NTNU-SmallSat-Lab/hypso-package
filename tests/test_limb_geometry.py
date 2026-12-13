"""Limb geometry: ray tangent points, view directions, and that direct georeferencing's
defaults are unchanged by the boresight and FOV parameters."""
import numpy as np
import pytest

from hypso.geometry import (BORESIGHT_OFFSET_DEG, HYPSO_FOV_DEG, pixel_view_directions,
                            ray_tangent_point)

R_EQ = 6378137.0
R_POL = R_EQ * (1 - 1 / 298.257223563)


def test_tangent_point_over_the_equator():
    # a ray along +y that grazes the equator at 90 km, starting 2000 km before the tangent point
    start = np.array([R_EQ + 90e3, -2000e3, 0.0])
    lla, t = ray_tangent_point(start, np.array([0.0, 1.0, 0.0]))
    assert lla[0, 2] == pytest.approx(90e3, abs=1.0)
    assert lla[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert lla[0, 1] == pytest.approx(0.0, abs=1e-6)
    assert t[0] == pytest.approx(2000e3, abs=10.0)


def test_tangent_point_over_the_pole_uses_the_ellipsoid():
    start = np.array([-2000e3, 0.0, R_POL + 100e3])
    lla, _ = ray_tangent_point(start, np.array([1.0, 0.0, 0.0]))
    assert lla[0, 0] == pytest.approx(90.0, abs=1e-3)
    assert lla[0, 2] == pytest.approx(100e3, abs=1.0)


def test_ray_into_the_earth_has_negative_altitude():
    lla, _ = ray_tangent_point(np.array([R_EQ + 500e3, 0, 0]), np.array([-1.0, 0.05, 0]))
    assert lla[0, 2] < 0


def test_view_directions_span_the_fov_and_follow_the_boresight_offset():
    bx, bz = np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]])
    d = pixel_view_directions(bx, bz, [0, 1215], aoi_offset=0)
    angle = np.degrees(np.arccos(np.clip(d[0, 0] @ d[0, 1], -1, 1)))
    assert angle == pytest.approx(HYPSO_FOV_DEG, abs=1e-3)
    centre = pixel_view_directions(bx, bz, [607.5], aoi_offset=0, boresight_offset_deg=1.0)[0, 0]
    assert np.degrees(np.arccos(centre @ bz[0])) == pytest.approx(1.0, abs=1e-6)
    assert BORESIGHT_OFFSET_DEG == 0.0


def test_ray_pointing_up_has_its_lowest_point_at_the_start():
    start = np.array([R_EQ + 500e3, 0.0, 0.0])
    up_and_ahead = np.array([np.sin(np.radians(18)), np.cos(np.radians(18)), 0.0])   # 18 deg above horizontal
    lla, t = ray_tangent_point(start, up_and_ahead)
    assert t[0] == 0.0
    assert lla[0, 2] == pytest.approx(500e3, abs=1.0)
