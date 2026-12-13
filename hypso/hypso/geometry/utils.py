import logging
import math as m
import numpy as np
import scipy.spatial as ss
# from .time_process import get_greenwich_mean_sidereal_time_seconds
import datetime
from typing import Tuple
import datetime


from .time import get_greenwich_mean_sidereal_time_seconds

logger = logging.getLogger(__name__)

def minimum_bounding_rectangle(points) -> np.ndarray:
    """
    Find the smallest bounding rectangle for a set of points.
    Returns a set of points representing the corners of the bounding box.
    source: https://stackoverflow.com/questions/13542855/algorithm-to-find-the-minimum-area-rectangle-for-given-points-in-order-to-comput/33619018#33619018

    Parameters
    ----------
    points
        nx2 matrix of coordinates

    Returns
    -------
    out
        a set of four points representing the corners of the bounding box.
    """
    pi2 = np.pi/2

    # get the convex hull for the points
    hull_points = points[ss.ConvexHull(points).vertices]

    # calculate edge angles
    edges = np.zeros((len(hull_points) - 1, 2))
    edges = hull_points[1:] - hull_points[:-1]

    angles = np.zeros((len(edges)))
    angles = np.arctan2(edges[:, 1], edges[:, 0])

    angles = np.abs(np.mod(angles, pi2))
    angles = np.unique(angles)

    # find rotation matrices
    rotations = np.vstack([
        np.cos(angles),
        np.cos(angles - pi2),
        np.cos(angles + pi2),
        np.cos(angles)]).T
    rotations = rotations.reshape((-1, 2, 2))

    # apply rotations to the hull
    rot_points = np.dot(rotations, hull_points.T)

    # find the bounding points
    min_x = np.nanmin(rot_points[:, 0], axis=1)
    max_x = np.nanmax(rot_points[:, 0], axis=1)
    min_y = np.nanmin(rot_points[:, 1], axis=1)
    max_y = np.nanmax(rot_points[:, 1], axis=1)

    # find the box with the best area
    areas = (max_x - min_x)*(max_y - min_y)
    best_idx = np.argmin(areas)

    # return the best box
    x1 = max_x[best_idx]
    x2 = min_x[best_idx]
    y1 = max_y[best_idx]
    y2 = min_y[best_idx]
    r = rotations[best_idx]

    rval = np.zeros((4, 2))
    rval[0] = np.dot([x1, y2], r)
    rval[1] = np.dot([x2, y2], r)
    rval[2] = np.dot([x2, y1], r)
    rval[3] = np.dot([x1, y1], r)

    return rval  # corner points of bbox


def mat_from_quat(quat) -> np.ndarray:
    """
    Matrix from Quaternion

    Parameters
    ----------
    quat
        must be a four element list of numbers or 4 element nump array

    Returns
    -------
    out
        a 3x3 numpy array containing the rotation matrix
    """

    mag = m.sqrt(quat[0]**2 + quat[1]**2 + quat[2]**2 + quat[3]**2)
    quat[0] /= mag
    quat[1] /= mag
    quat[2] /= mag
    quat[3] /= mag

    w2 = quat[0]*quat[0]
    x2 = quat[1]*quat[1]
    y2 = quat[2]*quat[2]
    z2 = quat[3]*quat[3]

    wx = quat[0]*quat[1]
    wy = quat[0]*quat[2]
    wz = quat[0]*quat[3]
    xy = quat[1]*quat[2]
    xz = quat[1]*quat[3]
    zy = quat[3]*quat[2]

    mat = np.zeros([3, 3])

    mat[0, 0] = w2 + x2 - y2 - z2
    mat[1, 0] = 2.0*(xy + wz)
    mat[2, 0] = 2.0*(xz - wy)
    mat[0, 1] = 2.0*(xy - wz)
    mat[1, 1] = w2 - x2 + y2 - z2
    mat[2, 1] = 2.0*(zy + wx)
    mat[0, 2] = 2.0*(xz + wy)
    mat[1, 2] = 2.0*(zy - wx)
    mat[2, 2] = w2 - x2 - y2 + z2

    return mat


def rotate_axis_angle(vec, axis, angle) -> np.ndarray:
    """
    Rotate vector ``vec`` around ``axis`` by ``angle``.

    Parameters
    ----------
    vec
        column vector
    axis
        column vector of unit length
    angle
        angle in radians

    Returns
    -------
    out
        vector vec rotated arous the given axis by the given angle
    """

    dot = np.dot(vec, axis)
    cross = np.cross(axis, vec)
    vec_rot = vec*m.cos(angle) + axis*(dot)*(1.0 - m.cos(angle)) + cross*m.sin(angle)
    return vec_rot


# Positions coordinates conversion functions

# PARAMETERS -----------------------------------------------

# ETRS89 (European Terrestrial Reference System 1989, https://en.wikipedia.org/wiki/European_Terrestrial_Reference_System_1989)
# R_eq = 6378137.0
# f = 1.0 / 298.257222101

# ED50
# R_eq = 6378388.0
# f = 1.0 / 297

# ITRFxx
# R_eq = ?
# f_1 = ?

# GRS80 (Geodetic Reference System 1980, https://en.wikipedia.org/wiki/Geodetic_Reference_System_1980)
# R_eq = 6378137.0
# f = 1.0 / 298.257222100882711

# WGS84 (World Geodetic System 1984, https://en.wikipedia.org/wiki/World_Geodetic_System)
R_eq = 6378137.0
f = 1.0 / 298.257223563

e_2 = f*(2 - f)  # eccentricity squared
R_pl = 6356752.0


# ---------------------------------------------------------

def ellipsoid_line_intersection(point, direction) -> Tuple[float, float]:
    """
    Calculates the ellipsodie and line intersection

    Parameters
    ----------
    point
        Start point of the line, ECEF (m).
    direction
        Direction of the line, ECEF.

    Returns
    -------
    out
        The intersection point on the WGS84 ellipsoid (ECEF, m) and the line parameter ``t``.
    """
    # x^2 + y^2 +f_*z^2 = a^2

    f_ = 1.0 / ((1.0 - f)**2)
    # Projecting ray onto spheroid
    h = 1 - (1 - f_)*direction[2]**2
    c1 = (direction[0]*point[0] + direction[1]*point[1] + f_*direction[2]*point[2]) / h
    c2 = (point[0]**2 + point[1]**2 + f_*point[2]**2 - R_eq*R_eq) / h

    discr = c1*c1 - c2
    if discr < 0:  # no intersection case
        t = -1.0
        surfacePoint = point
    else:
        t = -c1 - m.sqrt(discr)
        surfacePoint = point + t*direction
        # print(point, direction, t, surfacePoint)

    return surfacePoint, t


def ecef_to_lat_lon_alt(pos) -> np.ndarray:
    """
    Input pos has to be Nx3, and units in meters

    Parameters
    ----------
    pos
        (N, 3) ECEF positions in metres.

    Returns
    -------
    out
        lat lon (with respect to ECI axes) and altitude in degrees and meters
    """

    if len(pos.shape) != 2:
        logger.error("Wrong shape 1: %s", pos.shape)
        return []
    if pos.shape[1] != 3:
        logger.error("Wrong shape 2: %s", pos.shape)
        return []

    output_lat_lon_alt = np.zeros(pos.shape)
    for i in range(pos.shape[0]):

        norm = m.sqrt(pos[i, 0]**2 + pos[i, 1]**2 + pos[i, 2]**2)
        norm_xy = m.sqrt(pos[i, 0]**2 + pos[i, 1]**2)
        lat_i = m.asin(pos[i, 2] / norm)
        lat_ip1 = 0

        max_iterations = 50
        iterations = 0
        threshold = 1e-9
        error = 1
        while error > threshold:
            slat = m.sin(lat_i)
            N = R_eq / m.sqrt(1.0 - e_2*slat**2)
            lat_ip1 = m.atan2((N*e_2*slat + pos[i, 2]), norm_xy)
            error = abs(lat_ip1 - lat_i)
            lat_i = lat_ip1
            iterations = iterations + 1

        slat = m.sin(lat_ip1)
        clat = m.cos(lat_ip1)
        output_lat_lon_alt[i, 0] = lat_ip1
        output_lat_lon_alt[i, 1] = m.atan2(pos[i, 1], pos[i, 0])
        # equal to norm_xy / cos(lat) - N, but also valid over the poles (cos(lat) = 0)
        output_lat_lon_alt[i, 2] = norm_xy * clat + pos[i, 2] * slat - R_eq * m.sqrt(1.0 - e_2*slat**2)
    return output_lat_lon_alt


def eci_to_lat_loneci_alt(pos) -> np.ndarray:
    """
    ECI to latitude and longitude and altitude

    Parameters
    ----------
    pos
        (N, 3) ECI positions in metres.

    Returns
    -------
    out
        (N, 3) latitude, ECI longitude (degrees) and altitude (m).
    """
    return ecef_to_lat_lon_alt(pos)


def eci_lon_to_ecef_lon(datetime_utc, lon, time_offset) -> float:
    """
    ECI to longitude to ECEF Longitude conversion

    Parameters
    ----------
    datetime_utc
        Time (UTC), for the Earth's rotation angle.
    lon
        Longitude in the ECI frame (radians).
    time_offset
        Seconds added to the Greenwich mean sidereal time.

    Returns
    -------
    out
        Longitude in the ECEF frame (radians).
    """
    s_sdrl = get_greenwich_mean_sidereal_time_seconds(datetime_utc) + time_offset
    sdrl_rad = s_sdrl*2.0*m.pi / (24*3600)
    return lon - sdrl_rad


def eci_to_lat_lon_alt(pos, times, time_offset) -> np.ndarray:
    """
    ECI to Lat/Lon Altitude

    Parameters
    ----------
    pos
        needs to be Nx3
    times
        needs to be N
    time_offset
        is a float. is an additional time offset to adjust georeferencing

    Returns
    -------
    out
        Numpy array with pseudo latitude and longitude and altitude
    """

    if len(pos.shape) != 2:
        return []
    if pos.shape[1] != 3:
        return []

    if times.shape[0] != pos.shape[0]:
        return []

    pseudo_lat_lon_alt = eci_to_lat_loneci_alt(pos)

    for i in range(pseudo_lat_lon_alt.shape[0]):
        dt = datetime.datetime.fromtimestamp(times[i], tz=datetime.timezone.utc)
        pseudo_lat_lon_alt[i, 1] = (eci_lon_to_ecef_lon(dt, pseudo_lat_lon_alt[i, 1], time_offset) + m.pi) % (
                2*m.pi) - m.pi
        pseudo_lat_lon_alt[i, 0] = pseudo_lat_lon_alt[i, 0]
    return pseudo_lat_lon_alt


def pos_ecef_to_lat_lon_alt(pos) -> np.ndarray:
    """
    Coverts POS ECEF to latitude and longitude and altitude

    Parameters
    ----------
    pos
        (N, 3) ECEF positions in metres.

    Returns
    -------
    out
        (N, 3) latitude, longitude (degrees) and altitude (m).
    """
    return eci_to_lat_loneci_alt(pos)


def lat_lon_alt_to_ecef(lla) -> np.ndarray:
    """
    Converts latitude and longitude ALT to ECEF

    Parameters
    ----------
    lla
        (N, 3) latitude, longitude (degrees) and altitude (m).

    Returns
    -------
    out
        (N, 3) ECEF positions in metres.
    """
    pos_ecef = np.zeros(lla.shape)
    for i in range(lla.shape[0]):
        slat = m.sin(lla[i][0])
        clat = m.cos(lla[i][0])
        slon = m.sin(lla[i][1])
        clon = m.cos(lla[i][1])
        N = R_eq / m.sqrt(1.0 - e_2*slat**2)
        pos_ecef[i][0] = (N + lla[i][2])*clat*clon
        pos_ecef[i][1] = (N + lla[i][2])*clat*slon
        pos_ecef[i][2] = ((1 - e_2)*N + lla[i][2])*slat
    return pos_ecef


#def check_flipped():
    #datacube_flipped = check_star_tracker_orientation(self.adcs_vars)
    #
    #if not datacube_flipped:
    #
    #    if self.l1a_cube is not None:
    #        self.l1a_cube = self.l1a_cube[:, ::-1, :]
    #
    #    if self.l1b_cube is not None:  
    #        self.l1b_cube = self.l1b_cube[:, ::-1, :]
    #        
    #    if self.l2a_cube is not None:  
    #        self.l2a_cube = self.l2a_cube[:, ::-1, :]


    #self.datacube_flipped = datacube_flipped

    #if flip_lons:
    #    self.latitudes = self.latitudes[:,::-1]
    #    self.longitudes = self.longitudes[:,::-1]

    #if flip_lats:
    #    self.latitudes = self.latitudes[::-1,:]
    #    self.longitudes = self.longitudes[::-1,:]

def ray_tangent_point(point, directions) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lowest geodetic point along rays from one point: the tangent point of a limb view.

    Parameters
    ----------
    point
        Start point of the rays, ECEF (m), shape (3,).
    directions
        Ray directions, ECEF, shape (n, 3) or (3,); need not be unit vectors.

    Returns
    -------
    lat_lon_alt, distance : numpy.ndarray
        ``(n, 3)`` geodetic latitude and longitude (degrees) and altitude (m) of the
        tangent points, and ``(n,)`` distance from ``point`` (m). A ray that hits the
        Earth has a negative altitude.
    """
    point = np.asarray(point, dtype=float)
    directions = np.atleast_2d(np.asarray(directions, dtype=float))
    directions = directions / np.linalg.norm(directions, axis=1, keepdims=True)

    # Closest approach to the centre in a space where the ellipsoid is a sphere...
    scale = np.array([1.0, 1.0, R_eq / (R_eq * (1.0 - f))])
    p_s, d_s = point * scale, directions * scale
    t = -(d_s @ p_s) / np.einsum('ij,ij->i', d_s, d_s)

    # ...then refine on the geodetic altitude itself
    # Only the part of the ray in front of the start point counts: a ray that points away from
    # the Earth has its lowest point at the start (t = 0).
    rays = np.arange(directions.shape[0])
    t = np.maximum(t, 0.0)
    for half_width, count in ((150e3, 31), (12e3, 25), (1e3, 21), (100.0, 21)):
        ts = np.maximum(t[:, None] + np.linspace(-half_width, half_width, count)[None, :], 0.0)
        pts = point[None, None, :] + ts[..., None] * directions[:, None, :]
        alt = ecef_to_lat_lon_alt(pts.reshape(-1, 3))[:, 2].reshape(ts.shape)
        t = ts[rays, np.argmin(alt, axis=1)]

    lla = ecef_to_lat_lon_alt(point[None, :] + t[:, None] * directions)
    lla[:, :2] = np.degrees(lla[:, :2])
    return lla, t
