Geometry
========

``hypso.geometry`` turns the ADCS telemetry of a capture into where each pixel
looks: ground coordinates for nadir captures (direct georeferencing) and
tangent points for captures that look at the limb. Indirect georeferencing
(from ground control points, ``georeference(latitudes=..., longitudes=...)``)
does not use it.

From telemetry to lines of sight
--------------------------------

.. code-block:: text

   metadata/adcs (TEME)         metadata/timing
   position, quaternion         frame timestamps
          \                        /
           interpolate_at_frame_nc               one pose per frame (position, quaternion)
                    |
           frame_axes_itrs                       camera position, body x and z, in ITRS
                    |
           pixel_view_directions                 one unit vector per frame and sample
             (fov, boresight_offset_deg)
              /                     \
   direct_georeference          limb_geometry
   ray meets the ellipsoid       lowest geodetic point of the ray
   -> latitude, longitude        -> tangent latitude, longitude, altitude, range
   (5 samples per frame,         (any samples)
    the rest interpolated)
              \                     /
           compute_local_angles                  solar and sensor angles at those points

``Product.georeference()`` runs the left branch (``processing/georeference.py``).
The right branch has no ``Product`` method yet; call it on a frame pose, as in
the example below.

Frames and conventions
----------------------

- The quaternion rotates body axes to TEME. Position and velocity in the
  telemetry are in TEME.
- Body +z is the imager's line of sight (boresight); body x is about along
  track in a nadir capture.
- A sample's line of sight is body +z rotated about body x by
  ``pixel_index_to_angle(aoi_offset + i * row_step)``. That angle is negative
  for low rows, which turns the line of sight towards body +y: sample 0 is the
  +y side of the slit ("bottom of the frame").
- ``HYPSO_FOV_DEG`` (8.135, theoretical 8.008) is the full field of view along
  the slit; the angle follows a tangent law across it.
- ``BORESIGHT_OFFSET_DEG`` is an extra rotation about body x of every sample,
  for a camera that is not aligned with body +z. It is 0: no geometric
  calibration has set it (see below). ``direct_georeference``,
  ``pixel_view_directions`` and ``limb_geometry`` take ``fov`` and
  ``boresight_offset_deg`` as keyword arguments, so a value can be tried
  without changing the default.

Limb views
----------

A line of sight that misses the Earth has a tangent point: its lowest point
above the ellipsoid. Most of a limb pixel's signal comes from near that height,
so along a vertical slit the samples become an altitude profile.
``utils.ray_tangent_point`` finds it: the closest approach to the centre in a
space where the ellipsoid is a sphere, then refined on the geodetic altitude
(WGS84). A negative altitude means the ray hits the Earth.

.. code-block:: python

   import numpy as np
   import hypso
   from hypso.geometry import limb_geometry
   from hypso.processing import capture_params
   from hypso.processing.georeference import _framepose

   l1a = hypso.open("airglow_target_2026-12-11T01-56-55Z-l1a.nc")
   params = capture_params(l1a.tree)
   pose = _framepose(l1a.tree, params)
   g = limb_geometry(pose, np.arange(0, params.image_height, 8),
                     aoi_offset=params.y_start, row_step=params.sample_div)
   g["altitude"][30] / 1e3        # tangent altitudes (km) along the slit, middle frame

From 572 km, at about 2090 km range, one sample of a full 1216-row slit is
0.117 mrad, about 0.24 km in tangent altitude; an error of 0.1 degree in
pointing is about 3.6 km.

Boresight offset (measured, not applied)
----------------------------------------

The ADCS line of sight of each pixel can be compared with the line of sight to
its indirectly georeferenced ground position. In 15 HYPSO-2 nadir captures of
November and December 2026 (library, ``hypso:georeferencing = indirect``), the
true line of sight is rotated about body x by

- median -0.76 degree (middle half -0.84 to -0.73; all 15 negative, range -0.60
  to -1.36), constant within a capture to 0.007 degree;
- about body y by -0.03 degree median, but -1.37 to +1.01 from capture to
  capture (along track, where timing errors also land);
- with a trend of only +0.02 degree over the whole slit: the field of view is
  right.

A rotation about body x moves a nadir swath across track (0.76 degree is about
8 km from 572 km) and a limb view up or down (about 28 km at 2090 km). HYPSO-2
limb captures of the O2 A-band and the O(1S) line, both seen about 40 km above
their usual heights with the offset at 0, agree in sign and size. So part of
the offset is a fixed camera-to-body misalignment and part varies from capture
to capture. ``BORESIGHT_OFFSET_DEG`` stays 0 until the offset is measured on
more captures; the method is in the hypso-airglow repository
(``scripts/boresight_from_georef.py``).

Changes in 26.12 (branch limb-geometry)
---------------------------------------

- ``direct_georeference`` split into ``frame_axes_itrs`` and
  ``pixel_view_directions``; output bit-identical to before on a real capture.
- ``fov`` and ``boresight_offset_deg`` arguments, ``HYPSO_FOV_DEG`` and
  ``BORESIGHT_OFFSET_DEG`` constants (were locals, the offset unused).
- ``limb_geometry`` and ``utils.ray_tangent_point``.
- ``utils.ecef_to_lat_lon_alt``: altitude also right over the poles (was
  ``norm_xy / cos(lat) - N``).
