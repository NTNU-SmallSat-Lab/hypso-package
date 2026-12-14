"""Where each HYPSO pixel looks: direct georeferencing and limb geometry from ADCS telemetry.

The chain, for every frame (line) of a capture
==============================================

1. :func:`interpolate_at_frame_nc` / :func:`interpolate_at_frame`: the ADCS gives the
   satellite position and attitude a few times a second (4 Hz around a capture). Both are
   interpolated linearly to the time of each frame -> ``framepose`` (frames x 9).
2. :func:`frame_axes_itrs`: the attitude quaternion becomes a rotation matrix
   (:func:`utils.mat_from_quat`) whose columns are the body axes in an inertial frame. The
   body x and z axes and the satellite position go to ITRS, the Earth-fixed frame of
   latitude and longitude, with astropy at the frame's time.
3. :func:`pixel_view_directions`: each sample (pixel along the slit) looks along body z
   rotated about body x by its angle in the field of view (:func:`pixel_index_to_angle`)
   plus the boresight roll (:func:`utils.rotate_axis_angle`).
4. :func:`direct_georeference`: each line of sight is met with the ground surface, the
   EGM2008 geoid by default (:mod:`geoid`; the WGS84 ellipsoid raised by the geoid height,
   :func:`utils.ellipsoid_line_intersection`) or the ellipsoid at height 0 (before 26.12),
   no terrain either way, and turned into geodetic latitude and longitude. Done for 5 samples per frame; the others are
   interpolated (cubic) along the slit.
   :func:`limb_geometry` instead finds the lowest point of each line of sight
   (:func:`utils.ray_tangent_point`), for captures that look at the limb.
5. :func:`compute_local_angles`: sun and satellite zenith and azimuth at those points.

Frames
======

- TEME: true equator, mean equinox of the date. The ADCS position (and velocity) is in TEME.
- GCRS: the inertial frame fixed at J2000 (equal to J2000/EME2000 within 0.02 arcsec). The
  ADCS quaternion rotates body axes into GCRS (see :data:`ATTITUDE_FRAME`). Before 26.12 the
  package read it as TEME, which turned every line of sight by the precession and nutation
  since 2000 (0.37 degree in 2026).
- ITRS: Earth-fixed, rotating with the Earth (WGS84 latitude, longitude and height are
  defined on it). Every intersection with the ellipsoid is computed in ITRS.
- Body: +z is the imager's line of sight (boresight), +x is about along track, +y = z x x
  is along the slit. Sample 0 is on the +y side ("bottom of the frame"). Which side of the
  ground that is depends on how the satellite is turned: on a north-to-south pass, east when
  body x points against the flight (most captures), west when it points along it (see
  docs/geometry.rst, "Orientation").

See docs/geometry.rst for figures of all of this (docs/figures/geometry/).
"""
import logging

import numpy as np
import math as m
import pandas as pd
import datetime


import astropy.coordinates
import astropy.units
import astropy.time

import scipy.interpolate as si
from typing import Tuple, List

from .utils import mat_from_quat, \
                   rotate_axis_angle, \
                   ellipsoid_line_intersection, \
                   ecef_to_lat_lon_alt, \
                   ray_tangent_point

from .time import get_julian_day_number, \
                  get_greenwich_mean_sidereal_time_seconds
from .geoid import geoid_height

logger = logging.getLogger(__name__)

# PARAMETERS ----------------------------------------------------------------------

# GRS80 (Geodetic Reference System 1980, https://en.wikipedia.org/wiki/Geodetic_Reference_System_1980)
# R_eq = 6378137.0
# f = 1.0/298.257222100882711
# WGS84 (World Geodetic System 1984, https://en.wikipedia.org/wiki/World_Geodetic_System)
R_eq = 6378137.0
f = 1.0 / 298.257223563

e_2 = f * (2 - f)  # eccentricity squared
R_pl = 6356752.0

# ----------------------------------------------------------------------

#: Detector rows along the slit (the full spatial dimension of the sensor). A capture uses
#: ``image_height`` of them, starting at row ``aoi_offset`` (``y_start``), every ``row_step``.
hypso_height_sensor = 1216

#: Full field of view along the slit, degrees (theoretical 8.008).
HYPSO_FOV_DEG = 8.135

#: Angle of the slit centre from the body +z axis, about the body x axis (a roll), degrees.
#: The functions' default only: each satellite's measured value is ``boresight_roll_deg`` in its
#: sensor profile (``hypso/sensors/<sensor>_geometry.yaml``), which ``georeference_l1b`` passes in.
BORESIGHT_OFFSET_DEG = 0.0

#: Default boresight pitch: angle of the line of sight from the body y-z plane, about body y,
#: degrees. Positive tilts every line of sight towards body +x, which is ahead along track or
#: behind it depending on the orientation (docs/geometry.rst, "Orientation"). ``georeference_l1b`` passes the satellite's ``boresight_pitch_deg``.
BORESIGHT_PITCH_DEG = 0.0

#: Inertial frame the ADCS quaternion rotates the body axes into. ``"gcrs"``: the ADCS attitude
#: is relative to an inertial frame fixed at J2000 (GCRS, which is J2000/EME2000 to within
#: 0.02 arcsec), while the position telemetry is in TEME. ``"teme"``: the attitude is read as
#: relative to TEME, as this package did before 26.12 (the true equator and mean equinox of the
#: date). The two differ by precession and nutation since 2000, 0.37 degree in 2026 about the
#: ecliptic pole, which moves a nadir pixel about 3 km, mostly across track. See
#: docs/geometry.rst, "Attitude frame".
ATTITUDE_FRAME = "gcrs"

#: The values ``attitude_frame`` accepts.
ATTITUDE_FRAMES = ("gcrs", "teme")

#: Surface direct georeferencing intersects the lines of sight with. ``"geoid"``: the EGM2008
#: geoid (mean sea level, :mod:`hypso.geometry.geoid`), the ground for water targets; it lies
#: -107 to +86 m from the ellipsoid, which moves a pixel N * tan(view zenith) along the ground
#: (median about 20 m, up to 100 m at large view angles). ``"ellipsoid"``: WGS84, height 0,
#: as before 26.12. There is no terrain (DEM) yet. See docs/geometry.rst, "Ground surface".
GROUND_SURFACE = "geoid"

#: The values ``ground_surface`` accepts.
GROUND_SURFACES = ("geoid", "ellipsoid")

#: Re-intersections with the raised ellipsoid after the first hit (see direct_georeference).
GEOID_ITERATIONS = 2


def _ecef_to_geodetic_deg(xyz: np.ndarray) -> tuple:
    """Geodetic (WGS84) latitude and longitude, degrees, of ECEF points (..., 3), metres.
    Vectorized, for the geoid lookup; the coordinates written out come from astropy."""
    import pyproj
    lon, lat, _ = pyproj.Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True).transform(
        xyz[..., 0], xyz[..., 1], xyz[..., 2])
    return np.asarray(lat), np.asarray(lon)


def interpolate_at_frame_nc(adcs,
                            lines_timestamps: np.ndarray,
                            additional_time_offset: float=0.0,
                            framerate: float=15,
                            exposure: float=25,
                            verbose=False) -> np.ndarray:
    """:func:`interpolate_at_frame` for a product's ``metadata/adcs`` group:
    ``adcs`` is a dict of its variables (timestamps, position_x/y/z,
    quaternion_s/x/y/z).

    The position is in TEME (metres) and the quaternion is scalar first (s, x, y, z),
    rotating body axes into GCRS. ``lines_timestamps`` is copied (``np.array``), so the
    caller's array is left alone even though :func:`interpolate_at_frame` overwrites it.
    """

    pos_x = adcs["position_x"]
    pos_y = adcs["position_y"]
    pos_z = adcs["position_z"]
    pos = np.column_stack((pos_x, pos_y, pos_z))

    quat_s = adcs["quaternion_s"]
    quat_x = adcs["quaternion_x"]
    quat_y = adcs["quaternion_y"]
    quat_z = adcs["quaternion_z"]
    quat = np.column_stack((quat_s, quat_x, quat_y, quat_z))

    adcs_timestamps = adcs["timestamps"]

    # converting type "numpy.ma.MaskedArray" to "numpy.ndarray" (np.array copies, which also
    # protects the caller's lines_timestamps from the in-place rebuild below)
    pos = np.array(pos)
    quat = np.array(quat)
    adcs_timestamps = np.array(adcs_timestamps)
    lines_timestamps = np.array(lines_timestamps)

    return interpolate_at_frame(adcs_timestamps, pos, quat, lines_timestamps,
                                additional_time_offset, framerate, exposure, verbose)



def interpolate_at_frame(adcs_timestamps: np.ndarray, position: np.ndarray,
                         quaternion: np.ndarray, lines_timestamps: np.ndarray,
                         additional_time_offset: float=0.0,
                         framerate: float=15,
                         exposure: float=25,
                         verbose=False) -> np.ndarray:
    """
    Satellite position and attitude at the time of every frame.

    The ADCS samples position and attitude a few times a second; the imager takes
    ``frame_count`` frames at ``framerate``. Each of the seven numbers (position x, y, z and
    the quaternion's four components) is interpolated linearly in time to each frame.

    Frame times: with ``framerate > 0`` (the default, and what ``georeference_l1b`` uses)
    only the first recorded timestamp is kept, and frame ``i`` is at
    ``t_0 - exposure / 2 + i / framerate``: the middle of its exposure, on an exact frame
    clock. ``framerate = 0`` keeps the recorded timestamps. On the HYPSO-2 library captures
    the two agree to about 10 ms, and give the same along-track error.

    The quaternion components are interpolated one by one (not slerp) and not
    renormalised here; :func:`utils.mat_from_quat` normalises. Between ADCS samples 0.25 s
    apart the difference from slerp is negligible.

    Parameters
    ----------
    adcs_timestamps
        ADCS sample times, unix seconds, increasing.
    position
        ``(n, 3)`` satellite positions at the ADCS times, TEME, metres.
    quaternion
        ``(n, 4)`` attitude quaternions at the ADCS times, scalar first, rotating body
        axes into the inertial frame (GCRS, see :data:`ATTITUDE_FRAME`).
    lines_timestamps
        Frame timestamps, unix seconds. **Overwritten in place** when ``framerate > 0``
        (pass a copy if you need it; :func:`interpolate_at_frame_nc` does).
    additional_time_offset
        Seconds added to every frame time before interpolating (a tuning knob: moves the
        whole capture along track). 0 in production.
    framerate
        Frames per second; 0 to use the recorded timestamps as they are.
    exposure
        Exposure time in milliseconds (half of it is taken off the first timestamp).

    Returns
    -------
    numpy.ndarray or int
        ``framepose``, one row per frame: frame time (unix s), frame index, position x,
        y, z (TEME, m), quaternion s, x, y, z. -1 if the inputs are inconsistent or the
        ADCS samples do not cover every frame (no extrapolation).
    """

    if adcs_timestamps.shape[0] != position.shape[0]:
        logger.error("ADCS timestamps size does not match ADCS positions size")
        return -1
    if adcs_timestamps.shape[0] != quaternion.shape[0]:
        logger.error("ADCS timestamps size does not match ADCS quaternions size")
        return -1

    frame_count = lines_timestamps.shape[0]

    if verbose:
        logger.info("ADCS samples: %d", adcs_timestamps.shape[0])

    # Rebuild the frame times on an exact frame clock from the first timestamp: the recorded
    # ones carry jitter from the software that stamps them. Each frame's time is the middle
    # of its exposure (start - exposure / 2 for frame 0, which is what the first stamp marks).
    # This overwrites lines_timestamps in place.
    if framerate > 0.0:
        starttime = lines_timestamps[0]
        for i in range(lines_timestamps.shape[0]):
            lines_timestamps[i] = starttime - exposure / (2 * 1000.0) + i / framerate

    # Optional global time shift (a new array from here on)
    lines_timestamps = lines_timestamps + additional_time_offset

    # ADCS data time boundary
    adcs_ts_start = adcs_timestamps[0]
    adcs_ts_end = adcs_timestamps[-1]

    # lines/data cube time boundary
    frame_ts_start = lines_timestamps[0]
    frame_ts_end = lines_timestamps[-1]

    if verbose:
        logger.info("ADCS time range: %17.6f to %17.6f", adcs_ts_start, adcs_ts_end)
        logger.info("Frame time range: %17.6f to %17.6f", frame_ts_start, frame_ts_end)

    # The ADCS time range needs to completely include the frames/lines time range: griddata
    # does not extrapolate (it would return NaN), so a capture that runs past the telemetry
    # cannot be georeferenced directly
    if frame_ts_start < adcs_ts_start:
        logger.error("Frame timestamps begin earlier than ADCS data!")
        return -1
    if frame_ts_end > adcs_ts_end:
        logger.error("Frame timestamps end later than ADCS data!")
        return -1

    if verbose:
        # Printing how many samples there are in the hyperspectral data time range
        a = adcs_timestamps[:] > lines_timestamps[0]
        b = adcs_timestamps[:] < lines_timestamps[-1]
        logger.info("%d sample(s) inside frame time range", np.sum(a & b))
        logger.info("Interpolating %d frames", frame_count)

    # Linear in time, one component at a time. 'cubic' causes errors sometimes:
    # "ValueError: Expect x to not have duplicates" (repeated ADCS timestamps). At 4 Hz the
    # orbit is a straight line to well under a metre between samples.
    interpolation_method = 'linear'

    posdata_eci_x_interp = si.griddata(adcs_timestamps, position[:,0], lines_timestamps, method=interpolation_method)
    posdata_eci_y_interp = si.griddata(adcs_timestamps, position[:,1], lines_timestamps, method=interpolation_method)
    posdata_eci_z_interp = si.griddata(adcs_timestamps, position[:,2], lines_timestamps, method=interpolation_method)

    quatdata_q0_interp = si.griddata(adcs_timestamps, quaternion[:,0], lines_timestamps, method=interpolation_method)
    quatdata_q1_interp = si.griddata(adcs_timestamps, quaternion[:,1], lines_timestamps, method=interpolation_method)
    quatdata_q2_interp = si.griddata(adcs_timestamps, quaternion[:,2], lines_timestamps, method=interpolation_method)
    quatdata_q3_interp = si.griddata(adcs_timestamps, quaternion[:,3], lines_timestamps, method=interpolation_method)

    # Column 1 of framepose: the frame index 0 .. frame_count - 1 ("flash" = one exposure)
    flashindices = np.linspace(0, frame_count - 1, frame_count).astype(np.int32)

    framepose_data = np.column_stack((lines_timestamps, flashindices, posdata_eci_x_interp, posdata_eci_y_interp, posdata_eci_z_interp, quatdata_q0_interp, quatdata_q1_interp, quatdata_q2_interp, quatdata_q3_interp))

    return framepose_data


def pixel_index_to_angle(index, aoi_offset, fov_full, pixels_full) -> float:
    """
    Viewing angle of a detector pixel across the field of view.

    Parameters
    ----------
    index
        Pixel index within the capture's AOI.
    aoi_offset
        Offset of the AOI's first pixel on the full detector.
    fov_full
        field of view of the sensor in degrees
    pixels_full
        the count of pixels corresponding to full field of view

    Returns
    -------
    out
        offset angle to pixel from the fov center in radians
    """

    # Row on the full detector (callers pass index * row_step for subsampled captures)
    full_index = index + aoi_offset

    # Position of the row across the slit, -0.5 (row 0) to +0.5 (last row). The centre of
    # the slit is between the two middle rows (607.5 for 1216 rows), not on a row.
    # the angles
    #   -fov/4, 0, and fov/4
    # do *not* correspond to pixel nuber (starting at 1)
    #   171,    342,   and 513     (684/4, 684/2, and 3*684/4)
    # they correspond to
    #   171.75, 342.5, and 513.25

    # linear
    # angle = fov_full*(full_index/(pixels_full-1) - 0.5) * m.pi / 180.0

    # trigonometric: the slit is imaged through a lens, so equal steps on the detector are
    # equal steps in tan(angle), not in angle (a pinhole camera). The edge rows are at
    # +-fov/2 exactly; between them the difference from the linear form is tiny for an
    # 8 degree field of view, but this is the right one.
    pixel_position_decimal = (full_index / (pixels_full - 1) - 0.5)
    tan_fov = m.tan((fov_full/2.0) * (m.pi/180.0))
    angle = m.atan(2.0 * tan_fov * pixel_position_decimal)
    return angle


def frame_axes_itrs(framepose_data: np.ndarray, additional_time_offset: float = 0.0,
                    attitude_frame: str = ATTITUDE_FRAME) -> tuple:
    """Camera position and body x and z axes of every frame, in ITRS.

    The position telemetry is in TEME. The quaternion rotates the body axes into an inertial
    frame named by ``attitude_frame``: GCRS (J2000) by default, or TEME (the behaviour before
    26.12). Both are taken to ITRS, the Earth-fixed frame of the ground coordinates, with
    astropy at each frame's time.

    The axes are unit vectors and the frames share their origin (the Earth's centre), so
    astropy transforms them as positions of 1 m: a pure rotation, with no aberration or
    parallax.

    Parameters
    ----------
    framepose_data
        Per-frame pose (from :func:`interpolate_at_frame`): column 0 the unix time, 2-4 the
        TEME position (m), 5-8 the quaternion (scalar first).
    additional_time_offset
        Seconds added to the frame times for the transformations to ITRS (rotates the
        result about the Earth's axis: an east-west shift on the ground).
    attitude_frame
        ``"gcrs"`` or ``"teme"``: the frame the quaternion rotates the body axes into
        (see :data:`ATTITUDE_FRAME`).

    Returns
    -------
    campos_itrs, body_x_itrs, body_z_itrs : numpy.ndarray
        ``(frames, 3)`` each: position in metres, axes as unit vectors. Body z is the
        imager's pointing direction, body x is about along track for a nadir capture.
    """
    if attitude_frame not in ATTITUDE_FRAMES:
        raise ValueError(f"attitude_frame must be one of {ATTITUDE_FRAMES}, got {attitude_frame!r}")
    attitude_frame_class = {"gcrs": astropy.coordinates.GCRS, "teme": astropy.coordinates.TEME}[attitude_frame]

    times = framepose_data[:, 0]
    pos_teme = framepose_data[:, 2:5]
    quat = framepose_data[:, 5:9]  # rotates body axes into the attitude frame
    frame_count = times.shape[0]

    campos_itrs = np.zeros([frame_count, 3])
    body_x_itrs = np.zeros([frame_count, 3])
    body_z_itrs = np.zeros([frame_count, 3])

    # Body z is the imager's pointing direction, x is usually the along track direction.
    # The boresight roll is not applied here but per sample in pixel_view_directions.
    body_x_body = np.array([1.0, 0.0, 0.0])
    body_z_body = np.array([0.0, 0.0, 1.0])

    for i in range(frame_count):
        # Each frame at its own time: ITRS turns with the Earth (465 m/s at the equator) and
        # TEME/GCRS drift slowly, so every transformation needs the frame's obstime
        time_astropy = astropy.time.Time(times[i] + additional_time_offset, format='unix')
        itrs_frame = astropy.coordinates.ITRS(obstime=time_astropy)
        # Rotation body -> attitude frame; its columns are the body axes in that frame
        # (mat_from_quat normalises the interpolated quaternion first; note it does so in
        # place, on this row of framepose_data)
        mat = mat_from_quat(quat[i, :])
        body_x_att = np.matmul(mat, body_x_body)
        body_z_att = np.matmul(mat, body_z_body)

        if attitude_frame == "teme":
            # One transformation for axes and position, exactly as before 26.12
            teme = astropy.coordinates.TEME(astropy.coordinates.CartesianRepresentation(
                np.column_stack([body_x_att, body_z_att, pos_teme[i, :]]) * astropy.units.m), obstime=time_astropy)
            itrs = teme.transform_to(itrs_frame).cartesian.xyz.to_value(astropy.units.m)
            body_x_itrs[i, :], body_z_itrs[i, :], campos_itrs[i, :] = itrs[:, 0], itrs[:, 1], itrs[:, 2]
        else:
            axes = attitude_frame_class(astropy.coordinates.CartesianRepresentation(
                np.column_stack([body_x_att, body_z_att]) * astropy.units.m), obstime=time_astropy)
            axes_itrs = axes.transform_to(itrs_frame).cartesian.xyz.to_value(astropy.units.m)
            pos = astropy.coordinates.TEME(astropy.coordinates.CartesianRepresentation(
                pos_teme[i, :] * astropy.units.m), obstime=time_astropy)
            body_x_itrs[i, :], body_z_itrs[i, :] = axes_itrs[:, 0], axes_itrs[:, 1]
            campos_itrs[i, :] = pos.transform_to(itrs_frame).cartesian.xyz.to_value(astropy.units.m)

    return campos_itrs, body_x_itrs, body_z_itrs


def pixel_view_directions(body_x_itrs: np.ndarray, body_z_itrs: np.ndarray, sample_indices,
                          aoi_offset: int, row_step: int = 1, fov: float = HYPSO_FOV_DEG,
                          boresight_offset_deg: float = BORESIGHT_OFFSET_DEG,
                          boresight_pitch_deg: float = BORESIGHT_PITCH_DEG) -> np.ndarray:
    """Line-of-sight directions of slit samples, in ITRS.

    Parameters
    ----------
    body_x_itrs, body_z_itrs
        ``(frames, 3)`` body axes (from :func:`frame_axes_itrs`).
    sample_indices
        Sample indices within the capture (0 is the bottom of the frame, the +y side of the slit).
    aoi_offset, row_step
        Sample ``i`` is detector row ``aoi_offset + i * row_step``.
    fov
        Full field of view along the slit, degrees.
    boresight_offset_deg
        Angle of the slit centre from body +z, about body x, degrees (boresight roll).
    boresight_pitch_deg
        Then every line of sight turned about body y by this angle, degrees (boresight pitch).
        Positive tilts it towards body +x, the along-track direction of a normal capture.
        ``0`` (default) gives exactly the result without it.

    Returns
    -------
    numpy.ndarray
        ``(frames, samples, 3)`` directions.
    """
    sample_indices = np.atleast_1d(np.asarray(sample_indices, dtype=float))
    # One angle per sample, the same for every frame: the sample's position in the field of
    # view (tangent law over the slit) plus the boresight roll. Both are rotations about
    # body x, so they simply add. A negative angle turns body z towards +y, the sample 0 side.
    angles = [pixel_index_to_angle(index * row_step, aoi_offset, fov, hypso_height_sensor)
              + m.radians(boresight_offset_deg) for index in sample_indices]
    directions = np.zeros([body_x_itrs.shape[0], len(angles), 3])
    for i in range(body_x_itrs.shape[0]):
        for j, angle in enumerate(angles):
            # Rodrigues: body z rotated about body x (both in ITRS) -> unit line of sight
            directions[i, j, :] = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], angle)
    if boresight_pitch_deg != 0.0:
        # Boresight pitch: the whole fan turned about body y = z x x (right-handed, so a positive
        # angle turns z towards +x). Applied after the roll: the slit's own tilt, along track.
        body_y_itrs = np.cross(body_z_itrs, body_x_itrs)
        pitch = m.radians(boresight_pitch_deg)
        for i in range(body_x_itrs.shape[0]):
            for j in range(len(angles)):
                directions[i, j, :] = rotate_axis_angle(directions[i, j, :], body_y_itrs[i, :], pitch)
    return directions


def limb_geometry(framepose_data: np.ndarray, sample_indices, aoi_offset: int, row_step: int = 1,
                  fov: float = HYPSO_FOV_DEG, boresight_offset_deg: float = BORESIGHT_OFFSET_DEG,
                  additional_time_offset: float = 0.0, attitude_frame: str = ATTITUDE_FRAME,
                  boresight_pitch_deg: float = BORESIGHT_PITCH_DEG) -> dict:
    """Tangent points of slit samples' lines of sight, for captures that look at the limb.

    The tangent point is the lowest geodetic point of the ray. A ray that hits the Earth gets
    a negative altitude; :func:`direct_georeference` is the function for those.

    Parameters
    ----------
    framepose_data
        Per-frame position and attitude (from :func:`interpolate_at_frame`).
    sample_indices
        Sample indices within the capture.
    aoi_offset, row_step
        Sample ``i`` is detector row ``aoi_offset + i * row_step``.
    fov
        Full field of view along the slit, degrees.
    boresight_offset_deg
        Boresight roll: angle of the slit centre from body +z, about body x, degrees.
    additional_time_offset
        Seconds added to the frame times for the transformations to ITRS.
    attitude_frame
        Frame the quaternion rotates the body axes into, ``"gcrs"`` or ``"teme"``
        (see :data:`ATTITUDE_FRAME`).
    boresight_pitch_deg
        Boresight pitch, about body y, degrees (see :func:`pixel_view_directions`).

    Returns
    -------
    dict
        ``latitude``, ``longitude`` (degrees), ``altitude`` and ``range`` (metres), each
        ``(frames, samples)``; ``campos_itrs`` ``(frames, 3)``; ``sample_indices``.
    """
    campos, body_x, body_z = frame_axes_itrs(framepose_data, additional_time_offset, attitude_frame)
    directions = pixel_view_directions(body_x, body_z, sample_indices, aoi_offset, row_step,
                                       fov, boresight_offset_deg, boresight_pitch_deg)
    shape = directions.shape[:2]
    lat, lon, alt, rng = (np.zeros(shape) for _ in range(4))
    for i in range(shape[0]):
        lla, t = ray_tangent_point(campos[i, :], directions[i])
        lat[i], lon[i], alt[i], rng[i] = lla[:, 0], lla[:, 1], lla[:, 2], t
    return {"latitude": lat, "longitude": lon, "altitude": alt, "range": rng,
            "campos_itrs": campos, "sample_indices": np.atleast_1d(np.asarray(sample_indices))}


def direct_georeference(framepose_data: np.ndarray, image_height: int=684, aoi_offset: int=266,
                        verbose = False, row_step: int = 1, fov: float = HYPSO_FOV_DEG,
                        boresight_offset_deg: float = BORESIGHT_OFFSET_DEG,
                        attitude_frame: str = ATTITUDE_FRAME,
                        boresight_pitch_deg: float = BORESIGHT_PITCH_DEG,
                        ground_surface: str = GROUND_SURFACE) -> tuple:
    """
    Compute pixel coordinates (lat lon) using the framepose data

    Parameters
    ----------
    framepose_data
        Per-frame position and attitude (from :func:`interpolate_at_frame`).
    image_height
        Pixels per line (samples).
    aoi_offset
        Offset of the capture's first sample on the full detector.
    row_step
        Spatial subsampling (``sample_div``): sample ``i`` is detector row
        ``aoi_offset + i * row_step``.
    fov
        Full field of view along the slit, degrees.
    boresight_offset_deg
        Boresight roll: angle of the slit centre from body +z, about body x, degrees.
        Negative turns the line of sight towards body +y, the sample 0 side of the slit.
        ``georeference_l1b`` passes the satellite's ``boresight_roll_deg``.
    attitude_frame
        Frame the quaternion rotates the body axes into, ``"gcrs"`` (default) or
        ``"teme"`` (before 26.12); see :data:`ATTITUDE_FRAME`.
    boresight_pitch_deg
        Boresight pitch: every line of sight turned about body y, degrees; positive tilts it
        towards body +x (ahead or behind along track, depending on the orientation). ``georeference_l1b`` passes the satellite's
        ``boresight_pitch_deg``. See :func:`pixel_view_directions`.
    ground_surface
        Surface the lines of sight are intersected with: ``"geoid"`` (default, EGM2008, mean
        sea level) or ``"ellipsoid"`` (WGS84 height 0, before 26.12); see
        :data:`GROUND_SURFACE`. ``"geoid"`` raises :class:`~hypso.geometry.geoid.GeoidUnavailable`
        if the EGM2008 grid cannot be read.

    Returns
    -------
    latitudes, longitudes : numpy.ndarray
        Pixel coordinates in degrees.
    geometry : list
        ``[camera position, body x axis, body z axis, path lengths]`` in ITRS.
    All three are -1 if the line of sight misses the Earth.
    """

    # Tuning knob, 0 in production: seconds added to the frame times for the transformations
    # to ITRS. That rotates everything about the Earth's axis, i.e. shifts the locations
    # east-west. (The along-track counterpart is additional_time_offset in
    # interpolate_at_frame, which moves the pose itself.)
    additional_time_offset = -650.0 * 0.0 + 0.0

    if ground_surface not in GROUND_SURFACES:
        raise ValueError(f"ground_surface must be one of {GROUND_SURFACES}, got {ground_surface!r}")

    times = framepose_data[:, 0]
    frame_count = times.shape[0]

    # Computing the coordinates for every single pixel in python takes a long time.
    # This method computes the latlons for only 5 pixels in every frame/line
    # and uses cubic interpolation to determine the coords for the rest of the pixels.
    # Along one frame the ground points lie on a smooth curve (the slit is a fan of rays
    # meeting a smooth ellipsoid), so this is good to about 0.15 m on a real capture
    # (docs/figures/geometry/utils.png). With terrain it would not be: a DEM needs every pixel.

    latlon_top = np.zeros([frame_count, 2])
    latlon_mid_top = np.zeros([frame_count, 2])
    latlon_mid = np.zeros([frame_count, 2])
    latlon_mid_bot = np.zeros([frame_count, 2])
    latlon_bot = np.zeros([frame_count, 2])

    pathlength_top = np.zeros([frame_count])
    pathlength_mid_top = np.zeros([frame_count])
    pathlength_mid = np.zeros([frame_count])
    pathlength_mid_bot = np.zeros([frame_count])
    pathlength_bot = np.zeros([frame_count])

    if verbose:
        logger.info("Computing pixel latitude and longitude coordinates ...")  # computing pixel lat,lon's

    # Camera position and body axes of every frame, in ITRS (step 2 of the module docstring)
    campos_itrs, body_x_itrs, body_z_itrs = frame_axes_itrs(framepose_data, additional_time_offset, attitude_frame)
    # Five samples per frame, top (highest index) to bottom; the rest are interpolated below.
    # Top == -y axis side of slit ; Bot == +y axis side of slit
    # (0-based indices; the interpolation below uses the same points as 1-based positions)
    five_samples = [image_height - 1, 3 * image_height / 4 - 1, image_height / 2 - 1, image_height / 4 - 1, 0]
    # Their lines of sight, (frames, 5, 3), including the boresight roll (step 3)
    view_dirs = pixel_view_directions(body_x_itrs, body_z_itrs, five_samples, aoi_offset, row_step,
                                      fov, boresight_offset_deg, boresight_pitch_deg)

    # Step 4a: where the five rays of every frame meet the ground surface (ITRS, m), and t,
    # the distance along the unit line of sight (t = -1 if the ray misses the Earth).
    # First the WGS84 ellipsoid (height 0) ...
    hits = np.zeros((frame_count, 5, 3))
    ts = np.zeros((frame_count, 5))
    for i in range(frame_count):
        for k in range(5):
            hits[i, k], ts[i, k] = ellipsoid_line_intersection(campos_itrs[i, :], view_dirs[i, k])
    # ... then, for ground_surface="geoid", the geoid: N (EGM2008) is looked up at the
    # ellipsoid hit and the ray intersected again with the ellipsoid raised by N. N changes
    # slowly (tens of metres over hundreds of km) and the hit moves only N * tan(view zenith)
    # along the ground, so two more rounds settle it to well under a millimetre of height.
    if ground_surface == "geoid":
        hit_ok = ts > 0
        for _ in range(GEOID_ITERATIONS):
            lat_h, lon_h = _ecef_to_geodetic_deg(hits)
            n = np.where(hit_ok, geoid_height(np.where(hit_ok, lat_h, np.nan),
                                              np.where(hit_ok, lon_h, np.nan)), 0.0)
            for i in range(frame_count):
                for k in range(5):
                    if hit_ok[i, k]:
                        hits[i, k], ts[i, k] = ellipsoid_line_intersection(campos_itrs[i, :], view_dirs[i, k],
                                                                           float(n[i, k]))

    # Step 4b: geodetic latitude and longitude of the hits, with astropy
    pointing_off_earth_indicator = 0
    for i in range(frame_count):

        # converting frame/line unix timestamp to an astropy time type (needed to tell
        # astropy which ITRS, i.e. which Earth rotation, the ground points belong to)
        time_astropy = astropy.time.Time(times[i] + additional_time_offset, format='unix')

        view_dir_top, view_dir_mid_top, view_dir_mid, view_dir_mid_bot, view_dir_bot = view_dirs[i]
        pos_itrs_viewpoint_top, pos_itrs_viewpoint_mid_top, pos_itrs_viewpoint_mid, \
            pos_itrs_viewpoint_mid_bot, pos_itrs_viewpoint_bot = hits[i]
        t1, t2, t3, t4, t5 = ts[i]

        # Path length camera -> ground (m): |t * unit direction| = t
        pathlength_top[i]     = m.sqrt(((t1 * view_dir_top)**2).sum())
        pathlength_mid_top[i] = m.sqrt(((t2 * view_dir_mid_top)**2).sum())
        pathlength_mid[i]     = m.sqrt(((t3 * view_dir_mid)**2).sum())
        pathlength_mid_bot[i] = m.sqrt(((t4 * view_dir_mid_bot)**2).sum())
        pathlength_bot[i]     = m.sqrt(((t5 * view_dir_bot)**2).sum())

        # Convert the intersection position to an astropy type and tell astropy that it is a
        # position given in ITRS frame at the given frame/line timestamp
        pos_itrs_viewpoint_top_astropy_certesian = astropy.coordinates.CartesianRepresentation(pos_itrs_viewpoint_top * astropy.units.m)
        pos_itrs_viewpoint_mid_top_astropy_certesian = astropy.coordinates.CartesianRepresentation(pos_itrs_viewpoint_mid_top * astropy.units.m)
        pos_itrs_viewpoint_mid_astropy_certesian = astropy.coordinates.CartesianRepresentation(pos_itrs_viewpoint_mid * astropy.units.m)
        pos_itrs_viewpoint_mid_bot_astropy_certesian = astropy.coordinates.CartesianRepresentation(pos_itrs_viewpoint_mid_bot * astropy.units.m)
        pos_itrs_viewpoint_bot_astropy_certesian = astropy.coordinates.CartesianRepresentation(pos_itrs_viewpoint_bot * astropy.units.m)
        pos_viewpoint_top_astropy_itrs = astropy.coordinates.ITRS(pos_itrs_viewpoint_top_astropy_certesian, obstime=time_astropy)
        pos_viewpoint_mid_top_astropy_itrs = astropy.coordinates.ITRS(pos_itrs_viewpoint_mid_top_astropy_certesian, obstime=time_astropy)
        pos_viewpoint_mid_astropy_itrs = astropy.coordinates.ITRS(pos_itrs_viewpoint_mid_astropy_certesian, obstime=time_astropy)
        pos_viewpoint_mid_bot_astropy_itrs = astropy.coordinates.ITRS(pos_itrs_viewpoint_mid_bot_astropy_certesian, obstime=time_astropy)
        pos_viewpoint_bot_astropy_itrs = astropy.coordinates.ITRS(pos_itrs_viewpoint_bot_astropy_certesian, obstime=time_astropy)

        # Read lat,lon from the astropy ITRS position variable: geodetic (WGS84) latitude
        # and longitude in degrees, longitude in -180 .. 180 (for a geoid hit, the latitude and
        # longitude of the point N metres above the ellipsoid; its height is dropped)
        latlon_top[i, :]     = np.array([pos_viewpoint_top_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_top_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_mid_top[i, :] = np.array([pos_viewpoint_mid_top_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_mid_top_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_mid[i, :]     = np.array([pos_viewpoint_mid_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_mid_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_mid_bot[i, :] = np.array([pos_viewpoint_mid_bot_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_mid_bot_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_bot[i, :]     = np.array([pos_viewpoint_bot_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_bot_astropy_itrs.earth_location.geodetic.lon.value])

        # Check if hypso was pointing off the earth: a miss gives t = -1, so the five signs
        # add up to 5 only if all five rays hit
        five = int(np.sign(t1)) + int(np.sign(t2)) + int(np.sign(t3)) + int(np.sign(t4)) + int(np.sign(t5))
        # has to equal 5. if not, this frame/line was pointing off the earth
        if five == 5:
            pointing_off_earth_indicator += 1

    # One frame with a ray past the horizon (a limb capture, or a slew) and the whole capture
    # gets no direct coordinates; georeference_l1b checks for the -1 and warns
    if pointing_off_earth_indicator != frame_count:
        logger.error("At least one pixel was pointing beyond the earth's horizon!")
        return -1, -1, -1

    # COMPUTING SATELLITE TRACK TODO
    '''
    # Setting altitude to zero to compute satellite ground track from lat lon
    satpos_lat_lon_alt = ecef_to_lat_lon_alt(campos_itrs)
    satpos_lat_lon = satpos_lat_lon_alt.copy()
    satpos_lat_lon[:, 2] = np.zeros([satpos_lat_lon.shape[0], 1])[:, 0]
    # could also use "pos_astropy_itrs.earth_location.geodetic.lat.value"
    # and "pos_astropy_itrs.earth_location.geodetic.lon.value"
    # in the above for loop to get satellite ground track
    '''

    if verbose:
        logger.info("Interpolating pixel coordinate gaps...")

    pixels_lat = np.zeros([frame_count, image_height])
    pixels_lon = np.zeros([frame_count, image_height])
    pixels_pathlength = np.zeros([frame_count, image_height])

    # The five computed samples as 1-based positions (sample i is position i + 1), and every
    # sample of the frame. Cubic through five points along the slit.
    # Known limitation: longitude is interpolated as a plain number, so a frame that crosses
    # the antimeridian (+-180) would be interpolated through 0 instead.
    subsample_pixels_indices = np.array([image_height, 3 * image_height / 4, image_height / 2, image_height / 4, 1])
    all_pixels_indices = np.linspace(1, image_height, image_height)

    interpolation_method = 'cubic'

    for i in range(frame_count):
        lats = np.array([latlon_top[i, 0], latlon_mid_top[i, 0], latlon_mid[i, 0], latlon_mid_bot[i, 0], latlon_bot[i, 0]])
        lons = np.array([latlon_top[i, 1], latlon_mid_top[i, 1], latlon_mid[i, 1], latlon_mid_bot[i, 1], latlon_bot[i, 1]])
        pathlengths = np.array([pathlength_top[i], pathlength_mid_top[i], pathlength_mid[i], pathlength_mid_bot[i], pathlength_bot[i]])

        pixels_lat[i, :] = si.griddata(subsample_pixels_indices, lats, all_pixels_indices, method=interpolation_method)
        pixels_lon[i, :] = si.griddata(subsample_pixels_indices, lons, all_pixels_indices, method=interpolation_method)
        pixels_pathlength[i, :] = si.griddata(subsample_pixels_indices, pathlengths, all_pixels_indices, method=interpolation_method)

    if verbose:
        logger.info("Direct georeferencing done")

    return pixels_lat, pixels_lon, [campos_itrs, body_x_itrs, body_z_itrs, pixels_pathlength]


# https://pyorbital.readthedocs.io/en/latest/#computing-astronomical-parameters
# -> from pyorbital import astronomy
# Function verified using: https://gml.noaa.gov/grad/antuv/SolarCalc.jsp
def compute_local_angles(framepose_data: np.ndarray,
                         lats: np.ndarray, lons: np.ndarray,
                         indices: np.ndarray,
                         verbose=False) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Local Angles of the Capture (Second Variation)

    Parameters
    ----------
    framepose_data
        Per-frame position and attitude (from ``interpolate_at_frame``).
    lats
        Pixel latitudes (degrees).
    lons
        Pixel longitudes (degrees).
    indices
        neds to be an integer type

    Returns
    -------
    out
        Returns array of local angles, and a list of numpy arrays of the satellite and sun zenith and azimuth pos
    """
    if verbose:
        logger.info("Computing local angles (sun and satellite azimuth and zenith angles) ...")

    times = framepose_data[:,0]
    pos_teme = framepose_data[:,2:5]

    if times.shape[0] != lats.shape[0]:
        logger.error("Size of time array not the same as size of latlons!: %d != %d", times.shape[0], lats.shape[0])
        return None

    if lats.shape != lons.shape:
        logger.error("Size of latitudes and longitudes array do not match!: %s != %s", lats.shape, lons.shape)
        return None

    frame_count = times.shape[0]

    sun_azi_samples = np.zeros([times.shape[0], len(indices)])
    sun_zen_samples = np.zeros([times.shape[0], len(indices)])
    sat_azi_samples = np.zeros([times.shape[0], len(indices)])
    sat_zen_samples = np.zeros([times.shape[0], len(indices)])

    times_astropy = astropy.time.Time(times, format='unix')
    poses_astropy_teme = astropy.coordinates.TEME(astropy.coordinates.CartesianRepresentation(pos_teme.transpose(1, 0) * astropy.units.m), obstime=times_astropy)

    if verbose:
        logger.info("Using astropy on a subsampling of pixels ... (TODO skyfield may be faster)")

    for i in range(frame_count):
        sun_pos = astropy.coordinates.get_sun(times_astropy[i])

        for j, k in enumerate(indices):
            pixel_location_astropy = astropy.coordinates.EarthLocation(lat=lats[i, k] * astropy.units.deg,
                                                                       lon=lons[i, k] * astropy.units.deg,
                                                                       height=0 * astropy.units.m)
            sun_altaz = sun_pos.transform_to(astropy.coordinates.AltAz(obstime=times_astropy[i], location=pixel_location_astropy))
            sat_altaz = poses_astropy_teme[i].transform_to(astropy.coordinates.AltAz(obstime=times_astropy[i], location=pixel_location_astropy))

            sun_azi_samples[i, j] = sun_altaz.az.value
            sun_zen_samples[i, j] = 90.0 - sun_altaz.alt.value
            sat_azi_samples[i, j] = sat_altaz.az.value
            sat_zen_samples[i, j] = 90.0 - sat_altaz.alt.value

    image_height = lats.shape[1]
    all_pixels_indices = np.linspace(1,image_height,image_height)

    sun_azi_full = np.zeros([frame_count, image_height])
    sun_zen_full = np.zeros([frame_count, image_height])
    sat_azi_full = np.zeros([frame_count, image_height])
    sat_zen_full = np.zeros([frame_count, image_height])

    if verbose:
        logger.info("Interpolating the rest of the pixels ...")

    interpolation_method = 'cubic'

    # Why do the indices for interpolation be 1 more than for computing the angles again?
    subsample_pixels_indices = indices + 1
    for i in range(frame_count):
        sun_azi_full[i,:] = si.griddata(subsample_pixels_indices, sun_azi_samples[i,:], all_pixels_indices, method=interpolation_method)
        sun_zen_full[i,:] = si.griddata(subsample_pixels_indices, sun_zen_samples[i,:], all_pixels_indices, method=interpolation_method)
        sat_azi_full[i,:] = si.griddata(subsample_pixels_indices, sat_azi_samples[i,:], all_pixels_indices, method=interpolation_method)
        sat_zen_full[i,:] = si.griddata(subsample_pixels_indices, sat_zen_samples[i,:], all_pixels_indices, method=interpolation_method)

    if verbose:
        logger.info("Computing local angles done")

    return sun_azi_full, sun_zen_full, sat_azi_full, sat_zen_full





def compute_elevation_angle(image_pos, sat_pos) -> float:
    """
    Computes the elevation angle given a location and a satellite position in ITRS (type of ECEF)

    Parameters
    ----------
    image_pos
        Location on the ground, ITRS/ECEF (m).
    sat_pos
        Satellite position, ITRS/ECEF (m).

    Returns
    -------
    out
        Elevation angle in radians
    """
    viewpoint_mid_latlon_geocentric = np.array(
        [m.atan2(R_eq * image_pos[2], R_pl * m.sqrt(image_pos[0] ** 2 + image_pos[1] ** 2)),
         m.atan2(image_pos[1], image_pos[0])])
    lat = viewpoint_mid_latlon_geocentric[0]
    lon = viewpoint_mid_latlon_geocentric[1]
    norm_f = m.sqrt((R_eq * m.sin(lat)) ** 2 + (R_pl * m.cos(lon)) ** 2)
    # tangent along latitude
    north = np.array([-R_eq * m.sin(lat) * m.cos(lon), -R_eq * m.sin(lat) * m.sin(lon), R_pl * m.cos(lat)]) / norm_f
    # tangent along longitude
    east = np.array([-m.sin(lon), m.cos(lon), 0.0])
    vp_mid_normal = np.cross(east, north)

    pos_itrf_vp_to_sat = sat_pos - image_pos
    pos_ENU_vp_to_sat = np.array([np.dot(east, pos_itrf_vp_to_sat),
                                  np.dot(north, pos_itrf_vp_to_sat),
                                  np.dot(vp_mid_normal, pos_itrf_vp_to_sat)])
    elevation_angle = m.atan2(pos_ENU_vp_to_sat[2], m.sqrt(pos_ENU_vp_to_sat[0] ** 2 + pos_ENU_vp_to_sat[1] ** 2))

    return elevation_angle

def compute_off_nadir_angle(image_pos, sat_pos) -> float:
    """
    Compute the off-nadir angle between the image and the satellite position

    Parameters
    ----------
    image_pos
        Location on the ground, ITRS/ECEF (m).
    sat_pos
        Satellite position, ITRS/ECEF (m).

    Returns
    -------
    out
        The off-nadir angle float value in radians
    """

    pos_itrf_vp_to_sat = sat_pos - image_pos
    off_nadir_angle = m.acos(np.dot(pos_itrf_vp_to_sat / m.sqrt((pos_itrf_vp_to_sat**2).sum()), sat_pos / m.sqrt((sat_pos**2).sum())))

    return off_nadir_angle

def get_wkt(top_latlon, bot_latlon) -> str:
    """
    Gets WKT

    Parameters
    ----------
    top_latlon
        Latitude/longitude along the top edge of the capture.
    bot_latlon
        Latitude/longitude along the bottom edge of the capture.

    Returns
    -------
    out
        a long string in Well known text representation of shapes format
    """

    string = 'LINESTRING('
    # print(f'LINESTRING(', end='')
    for i in range(top_latlon.shape[0]):
        string = string + f'{top_latlon[i, 1] * 180.0 / m.pi} {top_latlon[i, 0] * 180.0 / m.pi}, '
        # print(f'{top_latlon[i,1]*180.0/m.pi} {top_latlon[i,0]*180.0/m.pi}, ', end='')
    for i in range(bot_latlon.shape[0]):
        j = bot_latlon.shape[0] - i - 1
        string = string + f'{bot_latlon[j, 1] * 180.0 / m.pi} {bot_latlon[j, 0] * 180.0 / m.pi}, '
        # print(f'{bot_latlon[j,1]*180.0/m.pi} {bot_latlon[j,0]*180.0/m.pi}, ', end='')
    string = string + f'{top_latlon[0, 1] * 180.0 / m.pi} {top_latlon[0, 0] * 180.0 / m.pi})'
    # print(f'{top_latlon[0,1]*180.0/m.pi} {top_latlon[0,0]*180.0/m.pi})', end='')
    return string

def get_wkt_points(latlon_top, latlon_mid_top, latlon_mid, latlon_mid_bot, latlon_bot) -> str:
    """
    Get WKT Points in a string readable format

    Parameters
    ----------
    latlon_top
        Latitude/longitude of the top point.
    latlon_mid_top
        Latitude/longitude of the mid-top point.
    latlon_mid
        Latitude/longitude of the mid point.
    latlon_mid_bot
        Latitude/longitude of the mid-bot point.
    latlon_bot
        Latitude/longitude of the bot point.

    Returns
    -------
    out
        String of the WKT points
    """
    string = ''
    for i in range(latlon_top.shape[0]):
        # string = '"POINT('
        string = string + f'"POINT({latlon_top[i, 1] * 180.0 / m.pi} {latlon_top[i, 0] * 180.0 / m.pi})",\n'
        string = string + f'"POINT({latlon_mid_top[i, 1] * 180.0 / m.pi} {latlon_mid_top[i, 0] * 180.0 / m.pi})",\n'
        string = string + f'"POINT({latlon_mid[i, 1] * 180.0 / m.pi} {latlon_mid[i, 0] * 180.0 / m.pi})",\n'
        string = string + f'"POINT({latlon_mid_bot[i, 1] * 180.0 / m.pi} {latlon_mid_bot[i, 0] * 180.0 / m.pi})",\n'
        string = string + f'"POINT({latlon_bot[i, 1] * 180.0 / m.pi} {latlon_bot[i, 0] * 180.0 / m.pi})",\n'
        # print(f'{bot_latlon[j,1]*180.0/m.pi} {bot_latlon[j,0]*180.0/m.pi}, ', end='')
    # string = string + f'{top_latlon[0,1]*180.0/m.pi} {top_latlon[0,0]*180.0/m.pi})'
    # print(f'{top_latlon[0,1]*180.0/m.pi} {top_latlon[0,0]*180.0/m.pi})', end='')
    return string

