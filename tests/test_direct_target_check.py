"""The target check on direct coordinates (hypso.processing.georeference): synthetic swaths, no
real capture needed."""
import numpy as np

from hypso.processing.georeference import DIRECT_TARGET_MAX_KM, _target_distance_km


def _swath(lat0, lon0, lines=400, samples=120):
    # a north-south swath about 300 km long and 40 km wide around (lat0, lon0)
    lat = lat0 + np.linspace(-1.35, 1.35, lines)[:, None] + 0 * np.arange(samples)[None, :]
    lon = lon0 + np.linspace(-0.4, 0.4, samples)[None, :] + 0 * np.arange(lines)[:, None]
    return lat, lon


def test_target_inside_the_swath_is_near():
    lat, lon = _swath(63.7, 9.3)
    d = _target_distance_km({"target_latitude": 63.7025, "target_longitude": 9.339}, lat, lon)
    assert d is not None and d < 5


def test_target_minutes_of_orbit_away_is_flagged():
    # 2 minutes of frame-time error at 7 km/s: the swath lands about 840 km along track
    lat, lon = _swath(63.7 - 7.55, 9.3)
    d = _target_distance_km({"target_latitude": 63.7, "target_longitude": 9.3}, lat, lon)
    assert d > DIRECT_TARGET_MAX_KM and 650 < d < 720   # 840 km minus half the swath


def test_no_target_no_check():
    lat, lon = _swath(0.0, 0.0)
    assert _target_distance_km({}, lat, lon) is None
    assert _target_distance_km({"target_latitude": np.nan, "target_longitude": 1.0}, lat, lon) is None
    assert _target_distance_km({"target_latitude": "n/a", "target_longitude": 1.0}, lat, lon) is None


def test_target_distance_ignores_nan_pixels():
    lat, lon = _swath(10.0, 20.0)
    lat[:200] = np.nan
    d = _target_distance_km({"target_latitude": 10.0, "target_longitude": 20.0}, lat, lon)
    assert d is not None and d < 5
    lat[:] = np.nan
    assert _target_distance_km({"target_latitude": 10.0, "target_longitude": 20.0}, lat, lon) is None
