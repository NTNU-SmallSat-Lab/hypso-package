"""Attitude frame and boresight roll of direct georeferencing (26.12).

- ``attitude_frame="teme"`` reproduces the pre-26.12 axes exactly;
- ``"gcrs"`` (the default) rotates the axes by precession and nutation since J2000,
  and leaves the position alone;
- the boresight roll as a rotation of every sample equals a tilted body z axis
  (the form the colleague's patch used: ``[0, sin(-r), cos(-r)]``);
- the sensor profiles carry the per-satellite values from their YAML files.
"""
import math as m

import astropy.coordinates as ac
import astropy.time as at
import astropy.units as u
import numpy as np
import pytest

from hypso.geometry import ATTITUDE_FRAME, frame_axes_itrs, pixel_view_directions
from hypso.geometry.utils import mat_from_quat, rotate_axis_angle
from hypso.sensors import get_sensor_profile

T0 = at.Time("2026-11-24T00:49:21", scale="utc").unix


def _pose(n=3):
    """A frame pose: 500 km over the equator at 0 deg E, body z nadir, x along +z (north)."""
    pose = np.zeros([n, 9])
    pose[:, 0] = T0 + np.arange(n)
    pose[:, 2:5] = [6878137.0, 0.0, 0.0]
    # rotation body -> inertial: x_b -> +Z, y_b -> +Y... chosen so z_b -> -X (nadir)
    # matrix columns are the images of the body axes
    rot = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    w = m.sqrt(1 + np.trace(rot)) / 2
    q = [w, (rot[2, 1] - rot[1, 2]) / (4 * w), (rot[0, 2] - rot[2, 0]) / (4 * w), (rot[1, 0] - rot[0, 1]) / (4 * w)]
    pose[:, 5:9] = q
    return pose


def _old_frame_axes_itrs(pose):
    """The pre-26.12 implementation: axes and position all read as TEME."""
    out = []
    for i in range(pose.shape[0]):
        t = at.Time(pose[i, 0], format="unix")
        mat = mat_from_quat(pose[i, 5:9].copy())
        vecs = np.column_stack([mat @ [1.0, 0, 0], mat @ [0, 0, 1.0], pose[i, 2:5]])
        teme = ac.TEME(ac.CartesianRepresentation(vecs * u.m), obstime=t)
        out.append(teme.transform_to(ac.ITRS(obstime=t)).cartesian.xyz.to_value(u.m))
    out = np.array(out)
    return out[:, :, 2], out[:, :, 0], out[:, :, 1]


def _angle_deg(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1, 1)))


def test_default_attitude_frame_is_gcrs():
    assert ATTITUDE_FRAME == "gcrs"


def test_teme_reproduces_the_previous_implementation():
    new = frame_axes_itrs(_pose(), attitude_frame="teme")
    old = _old_frame_axes_itrs(_pose())
    for a, b in zip(new, old):
        np.testing.assert_array_equal(a, b)


def test_gcrs_rotates_the_axes_by_precession_but_not_the_position():
    pos_g, x_g, z_g = frame_axes_itrs(_pose(), attitude_frame="gcrs")
    pos_t, x_t, z_t = frame_axes_itrs(_pose(), attitude_frame="teme")
    np.testing.assert_array_equal(pos_g, pos_t)
    # 50.3 arcsec/yr of general precession over ~26.9 years, plus up to ~0.005 deg of nutation
    assert _angle_deg(z_g, z_t) == pytest.approx(0.37, abs=0.03)
    assert np.allclose(np.linalg.norm(z_g, axis=1), 1.0)


def test_unknown_attitude_frame_is_refused():
    with pytest.raises(ValueError, match="attitude_frame"):
        frame_axes_itrs(_pose(), attitude_frame="j2000")


@pytest.mark.parametrize("roll", [-0.98, 0.0, 0.5])
def test_boresight_roll_equals_a_tilted_body_z(roll):
    # the colleague's form: tilt body z, then rotate each sample about body x
    bx = np.array([[1.0, 0, 0]])
    tilted = np.array([[0.0, m.sin(-m.radians(roll)), m.cos(-m.radians(roll))]])
    samples = [0, 300, 683]
    theirs = pixel_view_directions(bx, tilted, samples, aoi_offset=266)
    ours = pixel_view_directions(bx, np.array([[0, 0, 1.0]]), samples, aoi_offset=266, boresight_offset_deg=roll)
    np.testing.assert_allclose(ours, theirs, atol=1e-15)


def test_negative_roll_turns_the_line_of_sight_towards_body_plus_y():
    d = rotate_axis_angle(np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), m.radians(-0.98))
    assert d[1] > 0


@pytest.mark.parametrize("sat_id, roll", [("HYPSO-1", -0.58), ("HYPSO-2", -0.98)])
def test_sensor_profiles_carry_the_pointing_geometry(sat_id, roll):
    profile = get_sensor_profile(sat_id)
    assert profile.boresight_roll_deg == roll
    assert profile.attitude_frame == "gcrs"


# --- the legacy implementations (hypso.geometry.legacy) ----------------------------------------

def _pose_for_georef(n=4):
    """A pose that looks down at the Earth: _pose() over 4 consecutive seconds."""
    return _pose(n)


@pytest.mark.parametrize("legacy_name, kwargs, branch_kwargs", [
    ("direct_georeference_teme", {}, {"attitude_frame": "teme", "boresight_offset_deg": 0.0}),
    ("direct_georeference_gcrs", {"boresight_roll_deg": -0.98}, {"attitude_frame": "gcrs", "boresight_offset_deg": -0.98}),
    ("direct_georeference_gcrs", {"boresight_roll_deg": 0.0}, {"attitude_frame": "gcrs", "boresight_offset_deg": 0.0}),
])
def test_current_code_reproduces_the_legacy_code(legacy_name, kwargs, branch_kwargs):
    from hypso.geometry import direct_georeference, legacy
    lat_l, lon_l, geo_l = getattr(legacy, legacy_name)(_pose_for_georef(), image_height=684, aoi_offset=266, **kwargs)
    lat_b, lon_b, geo_b = direct_georeference(_pose_for_georef(), image_height=684, aoi_offset=266,
                                              ground_surface="ellipsoid", **branch_kwargs)   # the legacy code had no geoid
    # both must have georeferenced (an off-Earth pose returns -1 from both, which would compare equal)
    assert np.shape(lat_l) == np.shape(lat_b) == (4, 684)
    # and the ground points lie below the satellite (its sub-point, in ITRS)
    sub_lon = np.degrees(np.arctan2(geo_b[0][:, 1], geo_b[0][:, 0]))
    assert np.all(np.abs(lat_b) < 1) and np.all(np.abs(lon_b - sub_lon[:, None]) < 1)
    np.testing.assert_allclose(lat_b, lat_l, rtol=0, atol=1e-11)      # 1e-11 deg ~ 1 micrometre
    np.testing.assert_allclose(lon_b, lon_l, rtol=0, atol=1e-11)
    np.testing.assert_array_equal(geo_b[0], geo_l[0])                 # camera positions identical
    np.testing.assert_allclose(geo_b[3], geo_l[3], rtol=0, atol=1e-6)  # path lengths (m)


# --- boresight pitch ---------------------------------------------------------------------------

def test_pitch_zero_is_bit_identical():
    from hypso.geometry import pixel_view_directions as pvd
    campos, bx, bz = frame_axes_itrs(_pose(3))
    a = pvd(bx, bz, [0, 300, 683], 266, 1, boresight_offset_deg=-0.98)
    b = pvd(bx, bz, [0, 300, 683], 266, 1, boresight_offset_deg=-0.98, boresight_pitch_deg=0.0)
    assert np.array_equal(a, b)


@pytest.mark.parametrize("pitch", [0.26, -0.5])
def test_pitch_tilts_towards_body_x_and_keeps_the_roll(pitch):
    from hypso.geometry import pixel_view_directions as pvd
    _, bx, bz = frame_axes_itrs(_pose(2))
    by = np.cross(bz, bx)
    samples = [0, 342, 683]
    base = pvd(bx, bz, samples, 266, 1, boresight_offset_deg=-0.98)
    tilted = pvd(bx, bz, samples, 266, 1, boresight_offset_deg=-0.98, boresight_pitch_deg=pitch)
    # the same as turning every line of sight about body y with a rotation matrix: in body
    # coordinates (x, y, z) -> (x cos + z sin, y, z cos - x sin); body y components unchanged
    th = np.radians(pitch)
    to_body = lambda d: np.stack([np.einsum("fsk,fk->fs", d, ax) for ax in (bx, by, bz)], -1)
    x0, y0, z0 = np.moveaxis(to_body(base), -1, 0)
    expect = np.stack([x0 * np.cos(th) + z0 * np.sin(th), y0, z0 * np.cos(th) - x0 * np.sin(th)], -1)
    np.testing.assert_allclose(to_body(tilted), expect, atol=1e-12)
    # so the centre of the slit leans forward by exactly the pitch
    assert np.all(np.sign(to_body(tilted)[..., 0]) == np.sign(pitch))
    np.testing.assert_allclose(np.linalg.norm(tilted, axis=-1), 1.0, atol=1e-12)


def test_pitch_moves_the_ground_point_along_track():
    from hypso.geometry import direct_georeference
    pose = _pose(4)       # 500 km over the equator, body x north
    lat0, _, _ = direct_georeference(pose.copy(), ground_surface="ellipsoid")
    lat1, _, _ = direct_georeference(pose.copy(), ground_surface="ellipsoid", boresight_pitch_deg=0.3)
    shift_km = (lat1 - lat0).mean() * 111.32
    # about 500 km * tan(0.3 deg) = 2.6 km north
    assert 2.3 < shift_km < 2.9


def test_profiles_have_a_pitch():
    for sat in ("HYPSO-1", "HYPSO-2"):
        assert isinstance(get_sensor_profile(sat).boresight_pitch_deg, float)
        # 0 until the along-track timing is understood (docs/geometry.rst)
        assert get_sensor_profile(sat).boresight_pitch_deg == 0.0
