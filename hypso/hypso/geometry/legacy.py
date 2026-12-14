"""Legacy direct georeferencing, kept verbatim for comparison and reproducibility.

Two frozen copies of the function the package used before 26.12, so results made with them
can be reproduced and :func:`hypso.geometry.direct_georeference` can be checked against
them (tests/test_attitude_frame.py, docs/scripts/compare_with_reference_code.py):

- :func:`direct_georeference_teme`: ``hypso/geometry/geometry.py`` at commit ``03b604be^``
  (before the 26.12 logging, ``row_step``, limb-geometry and ``attitude_frame`` changes). The
  ADCS quaternion is read as body -> TEME, no boresight roll. Same result as
  ``direct_georeference(..., attitude_frame="teme", boresight_offset_deg=0)``.
- :func:`direct_georeference_gcrs`: the same function with the GCRS patch
  (December 2026) applied verbatim: body axes read as GCRS and body z tilted by
  ``boresight_roll_deg`` (default -0.98, HYPSO-2; their per-satellite choice is 0 for
  HYPSO-1). ``boresight_pitch_deg`` is accepted and not used, as in the patch. Same result as
  ``direct_georeference(..., attitude_frame="gcrs", boresight_offset_deg=boresight_roll_deg)``.

Neither has ``row_step`` (spatial subsampling) or the newer options; use them only on
captures with ``sample_div == 1``. They are slower than the current code. The bodies below
are not edited apart from the function names (and ``pixel_index_to_angle``, copied in as
``_pixel_index_to_angle`` so this module does not follow later changes to it); ``verbose``
still prints. Do not "fix" them: their point is to stay as they were.
"""
import math as m
from typing import Tuple

import astropy.coordinates
import astropy.time
import astropy.units
import numpy as np
import scipy.interpolate as si

from .utils import mat_from_quat, rotate_axis_angle, ellipsoid_line_intersection

#: Detector rows along the slit, as in the legacy module.
hypso_height_sensor = 1216

__all__ = ["direct_georeference_teme", "direct_georeference_gcrs"]


# --- verbatim from hypso/geometry/geometry.py at 03b604be^ ------------------------------

def _pixel_index_to_angle(index, aoi_offset, fov_full, pixels_full) -> float:
    """
    :param index:
    :param aoi_offset:
    :param fov_full: field of view of the sensor in degrees
    :param pixels_full: the count of pixels corresponding to full field of view

    :return: offset angle to pixel from the fov center in radians
    """

    full_index = index + aoi_offset

    # the angles
    #   -fov/4, 0, and fov/4
    # do *not* correspond to pixel nuber (starting at 1)
    #   171,    342,   and 513     (684/4, 684/2, and 3*684/4)
    # they correspond to
    #   171.75, 342.5, and 513.25

    # linear
    # angle = fov_full*(full_index/(pixels_full-1) - 0.5) * m.pi / 180.0

    # trigonometric
    pixel_position_decimal = (full_index / (pixels_full - 1) - 0.5)
    tan_fov = m.tan((fov_full/2.0) * (m.pi/180.0))
    angle = m.atan(2.0 * tan_fov * pixel_position_decimal)
    return angle


def direct_georeference_teme(framepose_data: np.ndarray, image_height: int=684, aoi_offset: int=266,
                        verbose = False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute pixel coordinates (lat lon) using the framepose data

    :param framepose_data_path:
    :param image_height: pixels per line in a datacube

    :return: latitudes numpy arra, longitudes numpy array
    """

    # This time parameter is an offset to the time used in determining the
    # to the rotation of the earth, effectively shifting the lotations east-west
    # The north south offset is in the "interpolate_at_frame()" function
    additional_time_offset = -650.0 * 0.0 + 0.0

    times = framepose_data[:, 0]
    pos_teme = framepose_data[:, 2:5]
    quat_teme = framepose_data[:, 5:9] # expresses rotation of body axes to TEME axes

    frame_count = times.shape[0]

    # Computing the coordinates for every single pixel in python takes a long time.
    # This method computes the latlons for only 5 pixels in every frame/line
    # and uses linear/cubic interpolation to determine the coords for the rest of the pixels.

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

    campos_itrs = np.zeros([frame_count, 3])
    body_x_itrs = np.zeros([frame_count, 3])
    body_z_itrs = np.zeros([frame_count, 3])

    if verbose:
        print('[INFO] Computing pixel latitude and longitude coordinates ...')  # computing pixel lat,lon's

    # computing lat,lons using astropy
    pointing_off_earth_indicator = 0
    for i in range(frame_count):

        # converting frame/line unix timestamp to an astropy time type
        time_astropy = astropy.time.Time(times[i] + additional_time_offset, format='unix')

        # converting quaternion to rotation matrix
        mat = mat_from_quat(quat_teme[i, :])

        # Defining body axes, z is hsi pointing direction and x is usually the along track direction
        # change this after boresight calibration
        body_x_body = np.array([1.0, 0.0, 0.0])
        body_z_body = np.array([0.0, 0.0, 1.0])

        # rotating body axes to TEME
        body_x_teme = np.matmul(mat, body_x_body)
        body_z_teme = np.matmul(mat, body_z_body)

        # Converting axes and satellite position to an astropy TEME position type
        body_x_astropy_teme = astropy.coordinates.TEME(astropy.coordinates.CartesianRepresentation(body_x_teme * astropy.units.m), obstime=time_astropy)
        body_z_astropy_teme = astropy.coordinates.TEME(astropy.coordinates.CartesianRepresentation(body_z_teme * astropy.units.m), obstime=time_astropy)
        pos_astropy_teme = astropy.coordinates.TEME(astropy.coordinates.CartesianRepresentation(pos_teme[i, :] * astropy.units.m), obstime=time_astropy)

        # TEME to ITRS transformation
        body_x_astropy_itrs = body_x_astropy_teme.transform_to(astropy.coordinates.ITRS(obstime=time_astropy))
        body_z_astropy_itrs = body_z_astropy_teme.transform_to(astropy.coordinates.ITRS(obstime=time_astropy))
        pos_astropy_itrs = pos_astropy_teme.transform_to(astropy.coordinates.ITRS(obstime=time_astropy))

        # Converting ITRS astropy to numpy arrays
        body_x_itrs[i, :] = np.array([body_x_astropy_itrs.earth_location.value[0], body_x_astropy_itrs.earth_location.value[1], body_x_astropy_itrs.earth_location.value[2]])
        body_z_itrs[i, :] = np.array([body_z_astropy_itrs.earth_location.value[0], body_z_astropy_itrs.earth_location.value[1], body_z_astropy_itrs.earth_location.value[2]])
        campos_itrs[i, :] = np.array([pos_astropy_itrs.earth_location.value[0], pos_astropy_itrs.earth_location.value[1], pos_astropy_itrs.earth_location.value[2]])

        # Comments about orientations and reference frames and stuff:
        # For dayside captures, the HYPSO-1 and 2 satellite is moving ca. north to south.
        # Looking at raw data,
        # The lowest pixel index (0) ('bottom of frame') is west
        # corresponds to +y axis side of the slit
        # highest pixel index (683) ('top of frame') is east
        # corresponds to -y axis side of the slit

        # concerning direct georectification:
        # - get top pixel direction by rotating center view (ca. +z axis) around +x axis with positive angle
        # - get bottom pixel direction is rotation with negative angle

        center_fov_offset = 0.0 # shall be determined from geometric calibration at some point
        fov = 8.135 # degrees, theoretical 8.008 deg
        fov_half = fov / 2.0 # in degrees
        fov_half_half = fov / 4.0 # in degrees

        # Top == highest pixel index ; Bot == lowest pixel index
        # Top == -y axis side of slit ; Bot == +y axis side of slit
        # Getting angle offsets to the selection of pixel indices
        top_pixel_angle     = _pixel_index_to_angle(  image_height     - 1, aoi_offset, fov, hypso_height_sensor)
        mid_top_pixel_angle = _pixel_index_to_angle(3*image_height / 4 - 1, aoi_offset, fov, hypso_height_sensor)
        mid_pixel_angle     = _pixel_index_to_angle(  image_height / 2 - 1, aoi_offset, fov, hypso_height_sensor)
        mid_bot_pixel_angle = _pixel_index_to_angle(  image_height / 4 - 1, aoi_offset, fov, hypso_height_sensor)
        bot_pixel_angle     = _pixel_index_to_angle(                     0, aoi_offset, fov, hypso_height_sensor)

        # Computing direction vectors pointing from the satellite body axes in the direction of the pixel
        view_dir_top     = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], top_pixel_angle)
        view_dir_mid_top = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], mid_top_pixel_angle)
        view_dir_mid     = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], mid_pixel_angle)
        view_dir_mid_bot = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], mid_bot_pixel_angle)
        view_dir_bot     = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], bot_pixel_angle)

        # Given direction and position, draw a ray and find the closest intersection of
        # the ray with the earth ellipsoid.
        # Obtain the the intersection position in ITRS frame
        pos_itrs_viewpoint_top, t1     = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_top)
        pos_itrs_viewpoint_mid_top, t2 = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_mid_top)
        pos_itrs_viewpoint_mid, t3     = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_mid)
        pos_itrs_viewpoint_mid_bot, t4 = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_mid_bot)
        pos_itrs_viewpoint_bot, t5     = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_bot)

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

        # Read lat,lon from the astropy ITRS position variable
        latlon_top[i, :]     = np.array([pos_viewpoint_top_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_top_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_mid_top[i, :] = np.array([pos_viewpoint_mid_top_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_mid_top_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_mid[i, :]     = np.array([pos_viewpoint_mid_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_mid_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_mid_bot[i, :] = np.array([pos_viewpoint_mid_bot_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_mid_bot_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_bot[i, :]     = np.array([pos_viewpoint_bot_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_bot_astropy_itrs.earth_location.geodetic.lon.value])

        # Check if hypso was pointing off the earth
        five = int(np.sign(t1)) + int(np.sign(t2)) + int(np.sign(t3)) + int(np.sign(t4)) + int(np.sign(t5))
        # has to equal 5. if not, this frame/line was pointing off the earth
        if five == 5:
            pointing_off_earth_indicator += 1

    if pointing_off_earth_indicator != frame_count:
        print('[ERROR] At least one pixel was pointing beyond the earth\'s horizon!')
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
        print('[INFO] Interpolating pixel coordinate gaps...')

    pixels_lat = np.zeros([frame_count, image_height])
    pixels_lon = np.zeros([frame_count, image_height])
    pixels_pathlength = np.zeros([frame_count, image_height])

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
        print('[INFO] Direct georeferencing done')

    return pixels_lat, pixels_lon, [campos_itrs, body_x_itrs, body_z_itrs, pixels_pathlength]


# --- the same, with the GCRS patch (December 2026) ---------------------------------------

def direct_georeference_gcrs(framepose_data: np.ndarray, image_height: int=684, aoi_offset: int=266,
                        boresight_roll_deg=-0.98, boresight_pitch_deg=0, verbose=False) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute pixel coordinates (lat lon) using the framepose data

    :param framepose_data_path:
    :param image_height: pixels per line in a datacube

    :return: latitudes numpy arra, longitudes numpy array
    """

    # This time parameter is an offset to the time used in determining the
    # to the rotation of the earth, effectively shifting the lotations east-west
    # The north south offset is in the "interpolate_at_frame()" function
    additional_time_offset = -650.0 * 0.0 + 0.0

    times = framepose_data[:, 0]
    pos_teme = framepose_data[:, 2:5]
    quat_teme = framepose_data[:, 5:9] # expresses rotation of body axes to TEME axes

    frame_count = times.shape[0]

    # Computing the coordinates for every single pixel in python takes a long time.
    # This method computes the latlons for only 5 pixels in every frame/line
    # and uses linear/cubic interpolation to determine the coords for the rest of the pixels.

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

    campos_itrs = np.zeros([frame_count, 3])
    body_x_itrs = np.zeros([frame_count, 3])
    body_z_itrs = np.zeros([frame_count, 3])

    if verbose:
        print('[INFO] Computing pixel latitude and longitude coordinates ...')  # computing pixel lat,lon's

    # computing lat,lons using astropy
    pointing_off_earth_indicator = 0
    for i in range(frame_count):

        # converting frame/line unix timestamp to an astropy time type
        time_astropy = astropy.time.Time(times[i] + additional_time_offset, format='unix')

        # converting quaternion to rotation matrix
        mat = mat_from_quat(quat_teme[i, :])

        # Defining body axes, z is hsi pointing direction and x is usually the along track direction
        # change this after boresight calibration
        body_x_body = np.array([1.0, 0.0, 0.0])
        body_z_body = np.array([0.0, m.sin(-boresight_roll_deg*m.pi/180.0), m.cos(-boresight_roll_deg*m.pi/180.0)])

        # rotating body axes to GCRS
        body_x_gcrs = np.matmul(mat, body_x_body)
        body_z_gcrs = np.matmul(mat, body_z_body)

        # Converting axes and satellite position to an astropy TEME position type
        body_x_astropy_gcrs = astropy.coordinates.GCRS(astropy.coordinates.CartesianRepresentation(body_x_gcrs * astropy.units.m), obstime=time_astropy)
        body_z_astropy_gcrs = astropy.coordinates.GCRS(astropy.coordinates.CartesianRepresentation(body_z_gcrs * astropy.units.m), obstime=time_astropy)
        pos_astropy_teme = astropy.coordinates.TEME(astropy.coordinates.CartesianRepresentation(pos_teme[i, :] * astropy.units.m), obstime=time_astropy)

        # TEME to ITRS transformation
        body_x_astropy_itrs = body_x_astropy_gcrs.transform_to(astropy.coordinates.ITRS(obstime=time_astropy))
        body_z_astropy_itrs = body_z_astropy_gcrs.transform_to(astropy.coordinates.ITRS(obstime=time_astropy))
        pos_astropy_itrs = pos_astropy_teme.transform_to(astropy.coordinates.ITRS(obstime=time_astropy))

        # Converting ITRS astropy to numpy arrays
        body_x_itrs[i, :] = np.array([body_x_astropy_itrs.earth_location.value[0], body_x_astropy_itrs.earth_location.value[1], body_x_astropy_itrs.earth_location.value[2]])
        body_z_itrs[i, :] = np.array([body_z_astropy_itrs.earth_location.value[0], body_z_astropy_itrs.earth_location.value[1], body_z_astropy_itrs.earth_location.value[2]])
        campos_itrs[i, :] = np.array([pos_astropy_itrs.earth_location.value[0], pos_astropy_itrs.earth_location.value[1], pos_astropy_itrs.earth_location.value[2]])

        # Comments about orientations and reference frames and stuff:
        # For dayside captures, the HYPSO-1 and 2 satellite is moving ca. north to south.
        # Looking at raw data,
        # The lowest pixel index (0) ('bottom of frame') is west
        # corresponds to +y axis side of the slit
        # highest pixel index (683) ('top of frame') is east
        # corresponds to -y axis side of the slit

        # concerning direct georectification:
        # - get top pixel direction by rotating center view (ca. +z axis) around +x axis with positive angle
        # - get bottom pixel direction is rotation with negative angle

        center_fov_offset = 0.0 # shall be determined from geometric calibration at some point
        fov = 8.135 # degrees, theoretical 8.008 deg
        fov_half = fov / 2.0 # in degrees
        fov_half_half = fov / 4.0 # in degrees

        # Top == highest pixel index ; Bot == lowest pixel index
        # Top == -y axis side of slit ; Bot == +y axis side of slit
        # Getting angle offsets to the selection of pixel indices
        top_pixel_angle     = _pixel_index_to_angle(  image_height     - 1, aoi_offset, fov, hypso_height_sensor)
        mid_top_pixel_angle = _pixel_index_to_angle(3*image_height / 4 - 1, aoi_offset, fov, hypso_height_sensor)
        mid_pixel_angle     = _pixel_index_to_angle(  image_height / 2 - 1, aoi_offset, fov, hypso_height_sensor)
        mid_bot_pixel_angle = _pixel_index_to_angle(  image_height / 4 - 1, aoi_offset, fov, hypso_height_sensor)
        bot_pixel_angle     = _pixel_index_to_angle(                     0, aoi_offset, fov, hypso_height_sensor)

        # Computing direction vectors pointing from the satellite body axes in the direction of the pixel
        view_dir_top     = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], top_pixel_angle)
        view_dir_mid_top = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], mid_top_pixel_angle)
        view_dir_mid     = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], mid_pixel_angle)
        view_dir_mid_bot = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], mid_bot_pixel_angle)
        view_dir_bot     = rotate_axis_angle(body_z_itrs[i, :], body_x_itrs[i, :], bot_pixel_angle)

        # Given direction and position, draw a ray and find the closest intersection of
        # the ray with the earth ellipsoid.
        # Obtain the the intersection position in ITRS frame
        pos_itrs_viewpoint_top, t1     = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_top)
        pos_itrs_viewpoint_mid_top, t2 = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_mid_top)
        pos_itrs_viewpoint_mid, t3     = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_mid)
        pos_itrs_viewpoint_mid_bot, t4 = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_mid_bot)
        pos_itrs_viewpoint_bot, t5     = ellipsoid_line_intersection(campos_itrs[i, :], view_dir_bot)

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

        # Read lat,lon from the astropy ITRS position variable
        latlon_top[i, :]     = np.array([pos_viewpoint_top_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_top_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_mid_top[i, :] = np.array([pos_viewpoint_mid_top_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_mid_top_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_mid[i, :]     = np.array([pos_viewpoint_mid_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_mid_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_mid_bot[i, :] = np.array([pos_viewpoint_mid_bot_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_mid_bot_astropy_itrs.earth_location.geodetic.lon.value])
        latlon_bot[i, :]     = np.array([pos_viewpoint_bot_astropy_itrs.earth_location.geodetic.lat.value, pos_viewpoint_bot_astropy_itrs.earth_location.geodetic.lon.value])

        # Check if hypso was pointing off the earth
        five = int(np.sign(t1)) + int(np.sign(t2)) + int(np.sign(t3)) + int(np.sign(t4)) + int(np.sign(t5))
        # has to equal 5. if not, this frame/line was pointing off the earth
        if five == 5:
            pointing_off_earth_indicator += 1

    if pointing_off_earth_indicator != frame_count:
        print('[ERROR] At least one pixel was pointing beyond the earth\'s horizon!')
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
        print('[INFO] Interpolating pixel coordinate gaps...')

    pixels_lat = np.zeros([frame_count, image_height])
    pixels_lon = np.zeros([frame_count, image_height])
    pixels_pathlength = np.zeros([frame_count, image_height])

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
        print('[INFO] Direct georeferencing done')

    return pixels_lat, pixels_lon, [campos_itrs, body_x_itrs, body_z_itrs, pixels_pathlength]
