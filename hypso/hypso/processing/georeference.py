"""Georeferencing of an L1B: pixel latitude and longitude, and sun and sensor angles.

Two sources of pixel coordinates:

- indirect: latitude and longitude arrays you supply (e.g. the
  GCP-corrected ``processing-temp/latitudes_indirectgeoref.dat`` files),
  written as ``latitude``/``longitude``;
- direct: from ADCS attitude and position telemetry alone, written as
  ``latitude_direct``/``longitude_direct``.

Without indirect coordinates the direct ones become ``latitude`` and
``longitude`` too. Frame interpolation, direct georeferencing and the angles
use :mod:`hypso.geometry`.

Direct georeferencing uses the satellite's pointing geometry from its sensor
profile (``hypso/sensors/<sensor>_geometry.yaml``): the boresight roll and pitch, and the
frame the ADCS quaternion is relative to; the ground surface is the EGM2008 geoid. All go into the product's
provenance (``metadata/processing/georeference``: ``boresight_roll_deg``, ``boresight_pitch_deg``,
``attitude_frame``, ``ground_surface`` and, for the geoid, ``geoid_model``).

Direct coordinates are checked against the capture's target (the ``target_latitude`` and
``target_longitude`` attributes): a capture is pointed at its target, so the target lies in or
next to the swath. If the direct swath misses it by more than ``DIRECT_TARGET_MAX_KM``, the
frame times are probably wrong by tens of seconds or more (seen as 8 s to 6 minutes in library
captures); the coordinates are still written, with a warning, and the provenance records
``direct_target_distance_km`` and ``direct_target_check`` (``passed``/``failed``). Errors of a
few seconds keep the target inside the swath and pass.
"""
import logging
from pathlib import Path

import numpy as np
import xarray as xr

from hypso.geometry import compute_local_angles, direct_georeference, interpolate_at_frame_nc, \
    GROUND_SURFACE, GeoidUnavailable, GEOID_MODEL
from hypso.io.product import GEOMETRY_VARIABLES, SPATIAL_DIMS
from hypso.io.provenance import add_step

from .capture import CaptureParams, capture_params

logger = logging.getLogger(__name__)

#: Largest distance (km) from the capture's target to the nearest direct pixel before the
#: direct coordinates are flagged. On 190 library captures the target lies a median 1.4 km
#: (at most 55 km) from the indirect (GCP) swath; captures whose frame times are minutes off
#: put it 770 to 940 km from the direct one.
DIRECT_TARGET_MAX_KM = 100.0
_EARTH_RADIUS_KM = 6371.0

_ANGLES = ("sensor_zenith", "sensor_azimuth", "solar_zenith", "solar_azimuth", "relative_azimuth")


def _framepose(tree: xr.DataTree, params: CaptureParams):
    # run_frame_interpolation: per-frame pose from ADCS telemetry and line timestamps.
    # timestamps_srv is preferred when the product has it, else timestamps. Only the first one
    # matters: interpolate_at_frame rebuilds the rest from the frame rate and exposure
    # (capture_config). (No HYPSO-2 library capture checked so far stores timestamps_srv.)
    adcs = tree["metadata/adcs"].to_dataset(inherit=False)
    timing = tree["metadata/timing"].to_dataset(inherit=False)
    timestamps = timing["timestamps_srv"] if "timestamps_srv" in timing else timing["timestamps"]
    return interpolate_at_frame_nc(adcs={name: adcs[name].values for name in adcs.data_vars},
                                   lines_timestamps=timestamps.values,
                                   framerate=params.capture_config["framerate"],
                                   exposure=params.capture_config["exposure"],
                                   verbose=False)


def _angles(framepose, latitudes, longitudes, params: CaptureParams) -> dict:
    # run_angles_geometry: sun and sensor angles at the pixels. compute_local_angles works on
    # five samples per frame (both ends, the quarters, the middle) and interpolates the rest,
    # like direct_georeference. The sensor angles depend on the satellite position and the
    # pixel coordinates only, so they follow whichever coordinates are passed (indirect or
    # direct), not the attitude.
    samples = params.image_height
    indices = np.array([0, samples // 4 - 1, samples // 2 - 1, 3 * samples // 4 - 1, samples - 1], dtype="uint16")
    sun_azimuth, sun_zenith, sat_azimuth, sat_zenith = compute_local_angles(
        framepose_data=framepose, lats=latitudes, lons=longitudes, indices=indices, verbose=False)
    shape = params.spatial_dimensions
    solar_zenith = sun_zenith.reshape(shape)
    if np.nanmin(solar_zenith) >= 70.0:
        logger.warning("Solar zenith angle is >= 70 deg across the entire scene (min: %.1f deg) - standard "
                       "atmospheric correction methods (e.g. OC-SMART, default solz_limit=70) may find no "
                       "valid pixels for this capture.", np.nanmin(solar_zenith))
    solar_azimuth, sensor_azimuth = sun_azimuth.reshape(shape), sat_azimuth.reshape(shape)
    relative = np.abs(sensor_azimuth - solar_azimuth)
    relative = np.where(relative > 180, 360 - relative, relative)
    return {"sensor_zenith": sat_zenith.reshape(shape), "sensor_azimuth": sensor_azimuth,
            "solar_zenith": solar_zenith, "solar_azimuth": solar_azimuth, "relative_azimuth": relative}


def _target_distance_km(attrs, latitudes, longitudes, step: int = 8):
    """Great-circle distance (km) from the capture's target to the nearest pixel, on every
    ``step``-th line and sample; None if the capture has no (finite) target."""
    try:
        target_lat = float(attrs["target_latitude"])
        target_lon = float(attrs["target_longitude"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (np.isfinite(target_lat) and np.isfinite(target_lon)):
        return None
    lat = np.radians(np.asarray(latitudes)[::step, ::step])
    lon = np.radians(np.asarray(longitudes)[::step, ::step])
    tlat, tlon = np.radians(target_lat), np.radians(target_lon)
    h = np.sin((lat - tlat) / 2) ** 2 + np.cos(lat) * np.cos(tlat) * np.sin((lon - tlon) / 2) ** 2
    d = 2 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))
    return float(np.nanmin(d)) if np.isfinite(d).any() else None


def _read_coordinates(value, shape):
    """Array, or a path to a raw float32 file (the processing-temp .dat files)."""
    if value is None or isinstance(value, np.ndarray):
        return value
    return np.fromfile(Path(value), dtype=np.float32).reshape(shape)


def georeference_l1b(tree: xr.DataTree, latitudes=None, longitudes=None, direct: bool = True) -> xr.DataTree:
    """Add pixel coordinates and sun and sensor angles to an L1B tree.

    An already georeferenced L1B gets new geometry; none of the old is kept.

    Parameters
    ----------
    tree : xarray.DataTree
        L1B product tree.
    latitudes, longitudes : array_like or path, optional
        Indirect pixel coordinates, ``(lines, samples)`` arrays or paths to
        raw float32 files. Omit both to use direct georeferencing as the
        main geometry.
    direct : bool, default True
        Also compute direct georeferencing from the ADCS telemetry
        (``latitude_direct``, ``longitude_direct``, ``<angle>_direct``).
        Skipped with a warning if the telemetry points off the Earth.
        Uses the sensor profile's ``boresight_roll_deg``, ``boresight_pitch_deg`` and
        ``attitude_frame``.

    Returns
    -------
    xarray.DataTree
        L1B tree with geometry.
    """
    if tree.attrs.get("processing_level") != "L1B":
        raise ValueError(f"georeference_l1b needs an L1B tree, got {tree.attrs.get('processing_level')}")
    if tree.attrs.get("grid"):
        raise ValueError(f"georeference needs a product in sensor geometry, this one is on grid {tree.attrs['grid']!r}")
    if (latitudes is None) != (longitudes is None):
        raise ValueError("give both latitudes and longitudes, or neither")
    params = capture_params(tree)
    shape = params.spatial_dimensions
    sources = {"latitudes": latitudes, "longitudes": longitudes}
    latitudes, longitudes = _read_coordinates(latitudes, shape), _read_coordinates(longitudes, shape)
    framepose = _framepose(tree, params)

    out = tree.to_dataset(inherit=False)
    out = out.drop_vars([name for name in GEOMETRY_VARIABLES if name in out.variables])
    if latitudes is not None:
        if latitudes.shape != shape or longitudes.shape != shape:
            raise ValueError(f"coordinates have shape {latitudes.shape}/{longitudes.shape}, capture is {shape}")
        out["latitude"] = (SPATIAL_DIMS, latitudes)
        out["longitude"] = (SPATIAL_DIMS, longitudes)
        for name, values in _angles(framepose, latitudes, longitudes, params).items():
            out[name] = (SPATIAL_DIMS, values)

    # Direct georeferencing from the ADCS telemetry alone, with this satellite's pointing
    # geometry (sensor profile, from hypso/sensors/<sensor>_geometry.yaml): the boresight roll
    # and the frame the attitude quaternion is relative to. Written as *_direct next to the
    # indirect coordinates, or as the main coordinates when there are no indirect ones.
    direct_done = False
    if direct or latitudes is None:
        geometry = params.sensor_profile
        direct_kw = dict(framepose_data=framepose, image_height=params.image_height,
                         aoi_offset=params.y_start, row_step=params.sample_div, verbose=False,
                         boresight_offset_deg=geometry.boresight_roll_deg,
                         boresight_pitch_deg=geometry.boresight_pitch_deg,
                         attitude_frame=geometry.attitude_frame)
        # Ground surface: the EGM2008 geoid (mean sea level). Its grid comes from PROJ's CDN
        # (cached) or a local install; without either, the ellipsoid is used, which moves the
        # pixels by N * tan(view zenith), tens of metres. Logged and recorded in the provenance
        # (ground_surface), never silent.
        ground_surface = GROUND_SURFACE
        try:
            lat, lon, _ = direct_georeference(**direct_kw, ground_surface=ground_surface)
        except GeoidUnavailable as e:
            logger.warning("%s; direct georeferencing on the WGS84 ellipsoid instead of the geoid.", e)
            ground_surface = "ellipsoid"
            lat, lon, _ = direct_georeference(**direct_kw, ground_surface=ground_surface)
        # direct_georeference returns -1s when any line of sight misses the Earth
        if isinstance(lat, int) and isinstance(lon, int):
            logger.warning("ADCS telemetry points parts or all of the image off the Earth's horizon; "
                           "no direct georeferencing for this capture.")
        else:
            lat, lon = lat.reshape(shape), lon.reshape(shape)
            target_km = _target_distance_km(tree.attrs, lat, lon)
            if target_km is not None and target_km > DIRECT_TARGET_MAX_KM:
                logger.warning("Direct georeferencing puts the capture's target %.0f km from the swath "
                               "(limit %.0f km): the frame times are probably wrong; do not trust the "
                               "direct coordinates of this capture.", target_km, DIRECT_TARGET_MAX_KM)
            angles = _angles(framepose, lat, lon, params)
            out["latitude_direct"] = (SPATIAL_DIMS, lat)
            out["longitude_direct"] = (SPATIAL_DIMS, lon)
            for name, values in angles.items():
                out[f"{name}_direct"] = (SPATIAL_DIMS, values)
            if latitudes is None:
                out["latitude"], out["longitude"] = out["latitude_direct"], out["longitude_direct"]
                for name in _ANGLES:
                    out[name] = out[f"{name}_direct"]
            direct_done = True
    if "latitude" not in out:
        raise ValueError("no coordinates: none given and direct georeferencing failed")

    result = tree.copy()
    result.dataset = out
    source = tree.encoding.get("source")
    result.encoding.pop("source", None)
    parameters = {"georeferencing": "indirect" if latitudes is not None else "direct", "direct": direct_done}
    if direct_done:
        parameters["boresight_roll_deg"] = params.sensor_profile.boresight_roll_deg
        parameters["boresight_pitch_deg"] = params.sensor_profile.boresight_pitch_deg
        parameters["attitude_frame"] = params.sensor_profile.attitude_frame
        parameters["ground_surface"] = ground_surface
        if ground_surface == "geoid":
            parameters["geoid_model"] = GEOID_MODEL
        if target_km is not None:
            parameters["direct_target_distance_km"] = round(target_km, 1)
            parameters["direct_target_check"] = "passed" if target_km <= DIRECT_TARGET_MAX_KM else "failed"
    for name, value in sources.items():
        if value is not None and not isinstance(value, np.ndarray):
            parameters[f"{name}_file"] = Path(value).name
    add_step(result, "georeference", input_file=source or "L1B (in memory)", parameters=parameters)
    return result
