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

   metadata/adcs                metadata/timing
   position (TEME),             frame timestamps
   quaternion (GCRS)
          \                        /
           interpolate_at_frame_nc               one pose per frame (position, quaternion)
                    |
           frame_axes_itrs                       camera position, body x and z, in ITRS
             (attitude_frame)
                    |
           pixel_view_directions                 one unit vector per frame and sample
             (fov, boresight_offset_deg)
              /                     \
   direct_georeference          limb_geometry
   ray meets the geoid           lowest geodetic point of the ray
     (ground_surface)
   -> latitude, longitude        -> tangent latitude, longitude, altitude, range
   (5 samples per frame,         (any samples)
    the rest interpolated)
              \                     /
           compute_local_angles                  solar and sensor angles at those points

``Product.georeference()`` runs the left branch (``processing/georeference.py``)
with the satellite's boresight roll and attitude frame from its sensor profile
(``hypso/sensors/<sensor>_geometry.yaml``). The right branch has no ``Product``
method yet; call it on a frame pose, as in the example below.

.. figure:: figures/geometry/pipeline.png
   :width: 100%

   Direct georeferencing, one box per function, with the frame each quantity
   is in. Made by ``docs/scripts/geometry_explainer_figures.py``.

Frames and conventions
----------------------

- The quaternion rotates body axes into GCRS, the inertial frame fixed at
  J2000 (``ATTITUDE_FRAME = "gcrs"``; before 26.12 the package read it as
  TEME, see `Attitude frame`_). Position and velocity in the telemetry are in
  TEME.
- Body +z is the imager's line of sight (boresight); body x is about along
  track in a nadir capture.
- A sample's line of sight is body +z rotated about body x by
  ``pixel_index_to_angle(aoi_offset + i * row_step)``. That angle is negative
  for low rows, which turns the line of sight towards body +y: sample 0 is the
  +y side of the slit ("bottom of the frame").
- ``HYPSO_FOV_DEG`` (8.135, theoretical 8.008) is the full field of view along
  the slit; the angle follows a tangent law across it.
- The boresight roll is an extra rotation about body x of every sample, for a
  camera that is not aligned with body +z (``boresight_offset_deg``; negative
  turns the line of sight towards +y, the sample 0 side; see `Orientation`_
  for which side of the ground that is). Each
  satellite's value is ``boresight_roll_deg`` in its sensor profile: HYPSO-2
  -0.98, HYPSO-1 -0.58 (see `Boresight roll`_). ``BORESIGHT_OFFSET_DEG`` (0) is
  only the default of the functions themselves.
- The boresight pitch then turns every sample about body y, towards body +x
  (along track; ahead or behind depending on the orientation) for a positive
  angle (``boresight_pitch_deg``). It is 0
  for both satellites for now (see `Boresight pitch`_); ``BORESIGHT_PITCH_DEG``
  (0) is the functions' default. ``direct_georeference``, ``pixel_view_directions`` and
  ``limb_geometry`` take ``fov``, ``boresight_offset_deg``,
  ``boresight_pitch_deg`` and ``attitude_frame`` as keyword arguments, so a
  value can be tried without changing the default.

.. figure:: figures/geometry/frames_3d.png
   :width: 100%

   (a) ITRS, GCRS and TEME around the Earth at the time of a real HYPSO-2
   capture (the 0.38 degree between GCRS and TEME drawn 40 times larger), the
   orbit and the line of sight. (b) Body axes and the slit at the satellite in
   local east-north-up: the five samples ``direct_georeference`` computes per
   frame, every 60th line of sight, the boresight ground track.

Orientation
-----------

The pushbroom works with the satellite turned either way about its boresight:
body x, the axis the slit moves along, can point along the direction of flight
or against it. Turning the satellite round flips body y too, so the image comes
out mirrored across track:

- body x against the flight: on a north-to-south pass body y, and so sample 0,
  is east;
- body x along the flight: sample 0 is west.

.. figure:: figures/geometry/orientation_axes.png
   :width: 100%

   The satellite's body axes over the ground on a north-to-south pass: z is the
   boresight, x the axis the slit moves along, y = z × x along the slit, towards
   sample 0. (a) Body x against the flight: y and sample 0 point east.
   (b) Turned 180° about z, body x along the flight: y and sample 0 point west.
   Schematic, not to scale (the box is not the spacecraft, the field of view is
   widened); the lines of sight are from ``pixel_view_directions``. Made by
   ``docs/scripts/orientation_figure.py``.

All library captures are north-to-south (descending) passes. For HYPSO-2, 503 of
667 captures fly with body x against the flight and 164 along it, and it follows
the hemisphere: every capture south of 20°S flies with body x along the flight,
157 of the 158 north of 45°N against it, and both occur in between. HYPSO-1 flies
with body x against the flight in 132 of its 142 captures. Why the orientation
depends on the hemisphere is set by how captures are planned and pointed, not by
anything in this package.

What it changes:

- Georeferenced products are not affected: each pixel carries its own latitude
  and longitude. Anything that uses sample order instead (sample 0 as "left", a
  fixed east-west flip for display) is mirrored between the two kinds of capture.
- Corrections fixed to the body keep their sign in body axes. The roll turns
  the lines of sight towards +y, which is east in one orientation and west in
  the other; the pitch towards +x, ahead or behind. A clock error instead moves
  the ground along the flight in both. This is how a tilt and a clock offset
  could be told apart, but here the orientation goes with the hemisphere
  (`Tilt or clock: the flight direction`_).
- The orientation of a capture can be read from the telemetry: body x points
  along the flight when the boresight's ground point moves towards +x from
  frame to frame (``docs/scripts/along_track_check.py``, ``speed_kms`` > 0).

.. figure:: figures/geometry/orientation.png
   :width: 100%

   (a), (b) One exposure of a north-to-south pass seen from above, with body x
   against and along the flight: the slit on the ground (light at sample 0,
   dark at sample 1215), computed with ``pixel_view_directions`` and
   ``ellipsoid_line_intersection`` for a satellite 572 km up looking straight
   down. (c) Which way the library captures fly, by latitude (HYPSO-1 to the
   left, HYPSO-2 to the right). Made by ``docs/scripts/orientation_figure.py``.

Limb views
----------

HYPSO is a pushbroom imager. Each exposure images one strip of ground through
the slit. On the detector, that strip's pixels lie along one axis and the
spectrum along the other. A **sample** is one pixel along the slit, one
detector row: sample ``0 … image_height - 1`` of a line. A **band** is one
wavelength. A **line** (frame) is one exposure, and as the satellite moves
each new exposure is the next line. Pointing down, the samples spread out
across track (about 81 km for the full slit from 572 km, about 67 m per
sample).

A line of sight that misses the Earth has a tangent point: its lowest point
above the ellipsoid. Most of a limb pixel's signal comes from near that height.
For limb views the satellite is turned so the slit is vertical, and each
sample's line of sight then grazes the atmosphere at its own height. So along
the slit the samples become an altitude profile.
``utils.ray_tangent_point`` finds it: the closest approach to the centre in a
space where the ellipsoid is a sphere, then refined on the geodetic altitude
(WGS84). A negative altitude means the ray hits the Earth.

.. figure:: figures/geometry/samples.png
   :width: 100%

   (a) Pushbroom: one exposure sees a strip across track. Its pixels are the
   samples, and on the detector each sample is spread into bands. (b) Looking
   down, the samples spread across track. (c) At the limb, with the slit
   vertical, each sample's line of sight dips to its own lowest height (its
   tangent point) and climbs again. (d) So the samples are an altitude profile,
   about 0.28 km per sample at a 100 km centre for the full slit. Computed with
   ``pixel_view_directions``, ``ellipsoid_line_intersection`` and
   ``ray_tangent_point`` for made-up attitudes. Made by
   ``docs/scripts/samples_figure.py``.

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

Attitude frame
--------------

The ADCS gives the satellite position in TEME and the attitude quaternion
relative to an inertial frame. Until 26.12 the package read the quaternion as
relative to TEME too. It is relative to GCRS, which is J2000 (EME2000) to
within 0.02 arcsec: the change came with a colleague's boresight
calibration (December 2026), and the library captures support it (below).

TEME uses the true equator and the mean equinox of the date, so it turns away
from J2000 with precession (about 50 arcsec a year, about the ecliptic pole)
plus nutation: 0.37 degree in 2026. Reading GCRS numbers as TEME turns every
line of sight by that much. On the ground, from 550 km at nadir, that is 0.6
to 3.6 km depending on place and time of day (the rotation axis turns with the
Earth), mostly across track, so it looks like a boresight roll that changes
from capture to capture.

``frame_axes_itrs(..., attitude_frame="gcrs")`` takes the body axes from GCRS
to ITRS and the position from TEME to ITRS, both with astropy at each frame's
time. ``attitude_frame="teme"`` gives the old result exactly (a test checks it
against the old code).

.. figure:: figures/attitude_frame/geometry.png
   :width: 100%

   (a) The boresight roll seen along track. (b) Which frame each telemetry
   quantity is read in, before and after 26.12. (c) The nadir ground error from
   reading GCRS attitude as TEME, since 2000. Made by
   ``docs/scripts/attitude_frame_figures.py``.

Boresight roll
--------------

The roll is measured by comparing direct with indirect (GCP) georeferencing:
the angle about body x from each direct line of sight to the line of sight to
the indirect ground point of the same pixel. The lab's calibration chose -0.98 degree for
HYPSO-2 by minimising that difference, with the attitude in GCRS.

``docs/scripts/attitude_frame_check.py`` repeats the comparison on every
library capture with indirect georeferencing and an L1C (December 2026; 669
HYPSO-2 and 152 HYPSO-1 captures; those whose old direct is more than 30 km off
are left out of the statistics, 9 and 13: broken attitude telemetry). Medians
per satellite (the script writes one row per capture; the table is in this page only):

.. list-table::
   :header-rows: 1

   * -
     - roll, TEME (deg)
     - roll, GCRS (deg)
     - direct to indirect, before (km)
     - GCRS, roll 0 (km)
     - 26.12 (km)
   * - HYPSO-2 (660)
     - -0.76 (-0.88 to -0.70)
     - -1.01 (-1.03 to -0.97)
     - 12.3
     - 13.9
     - 4.9 (roll -0.98)
   * - HYPSO-1 (139)
     - -0.36 (-0.44 to -0.26)
     - -0.58 (-0.60 to -0.54)
     - 11.2
     - 12.6
     - 7.1 (roll -0.58)

(In brackets: the middle half of the captures.)

- GCRS is the right frame: with it the roll is three times more consistent
  from capture to capture, for both satellites. With TEME the HYPSO-2 roll is
  about -1.3 degree south of the equator and -0.75 north of it; with GCRS it is
  -1.0 everywhere.
- HYPSO-2's -0.98 is confirmed. The rest of the error (median 4.9 km, 0.3 km
  across track and 3.0 km along track) is mostly along track, where timing
  errors also land.
- HYPSO-1 needs -0.58, not the 0 the patch gave it: with 0 the across-track
  error is +5.35 km (median, always on one side); with -0.58 it is +0.03 km.
  The roll is -0.55 to -0.60 in every quarter from 2023 to 2026, a fixed
  misalignment. Under TEME it was -0.36, which hid it.
- The earlier estimate in this page (-0.76 from 15 captures, airglow limb
  views 40 km too high) was made with the attitude read as TEME. It matches the
  TEME column; the limb results need redoing with GCRS.

.. figure:: figures/attitude_frame/all_captures.png
   :width: 100%

   Per satellite: the roll that makes direct match indirect, in each frame;
   that roll against latitude; the ground distance from direct to indirect
   before 26.12, with GCRS alone and in 26.12.

.. figure:: figures/attitude_frame/example_capture.png
   :width: 100%

   One HYPSO-2 capture placed with indirect coordinates, with direct ones
   before 26.12 (17 km off) and in 26.12 (2.2 km off), over the Natural Earth
   coastline.

Boresight pitch
---------------

A pitch (rotation of every line of sight about body y, after the roll) is
supported but set to 0 for both satellites until a check of the payload timing
is done. Neither the slant range nor the flight direction separates a tilt from
a clock offset with the captures at hand (below and `Tilt or clock: the flight
direction`_).

What the HYPSO-2 library captures with indirect (GCP) coordinates show:

- The pitch that best matches the median error is +0.25 degree. It comes out
  the same from a fit of each capture's lines of sight to its indirect ground
  points (median +0.25, middle half -0.32 to +0.46), from the per-capture best
  of ``docs/scripts/pitch_sweep.py`` (one pitch from -1.2 to +0.8 degree in
  steps of 0.05 on 666 captures; median +0.25), and from the median
  along-track error over the slant range (+0.27). These use the same captures
  and the same reference, so their agreement shows only that the number does
  not depend on how it is computed, not that the cause is a pitch.
- A pitch moves the ground by slant range times tan(pitch); a time offset
  moves it by a fixed distance. Per fifth of the captures by slant range
  (``along_track_check.py``'s rows, along-track error under 30 km):

  .. list-table::
     :header-rows: 1

     * - slant range (km)
       - median along-track error (km)
       - as a pitch (deg)
       - as a time offset (s)
     * - 560 to 568
       - 2.35
       - 0.24
       - 0.34
     * - 568 to 593
       - 2.82
       - 0.28
       - 0.40
     * - 593 to 620
       - 2.42
       - 0.23
       - 0.35
     * - 620 to 669
       - 2.67
       - 0.24
       - 0.38
     * - 669 to 1253
       - 4.11
       - 0.34
       - 0.59

  The first four fifths cover only 20% in range and the error is flat over
  them, as either cause gives. Only the most off-nadir fifth is larger. A
  straight line through all captures has slope 0.47 degree (Theil-Sen, 95%
  interval 0.08 to 0.90) and an intercept of -1.9 km, so the data do not
  support a pure pitch either.
- What +0.25 would do (distance from direct to indirect, 666 captures):

  .. list-table::
     :header-rows: 1

     * - pitch (deg)
       - median (km)
       - 90th percentile (km)
       - captures closer
     * - 0
       - 4.9
       - 11.9
       -
     * - +0.25
       - 4.2
       - 14.0
       - 61%
     * - +0.35 (lowest median)
       - 4.1
       - 14.7
       - 58%

  The worst tenth gets worse: their along-track error at pitch 0 already
  points the other way (median -11.5 km), and 85% of the captures the pitch
  makes worse are of that sign. That part is the per-capture offset of
  `Along-track error (open)`_, which no fixed angle removes.

Near nadir a pitch of +0.25 and a time offset of about +0.37 s move the ground
by the same amount, so either would bring the same gain there. They differ off
nadir and, more, in limb views: a pitch tilts the limb lines of sight and moves
their tangent points along track, a time offset does not. Setting a pitch that
is really a clock error would put that tilt into ``limb_geometry``. Once the
timing is known, the pitch is fitted again on the corrected data and, if it is
not 0, set as ``boresight_pitch_deg`` in the sensor's ``_geometry.yaml``.

Tilt or clock: the flight direction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A tilt about body y moves the ground along body x; a clock offset moves it along
the flight direction. HYPSO-2 flies with body x against the flight direction in
503 captures and along it in 164, which looks like a way to tell them apart.
Median along-track error (indirect minus direct), all captures:

.. list-table::
   :header-rows: 1

   * - captures
     - n
     - along body x (km)
     - along the flight (km)
   * - body x against the flight
     - 503
     - +3.2
     - -3.2
   * - body x along the flight
     - 164
     - +2.4
     - +2.4

Taken alone this points at a body-fixed tilt (+0.26 degree in a joint fit, with a
clock offset near 0). It does not hold up, because the orientation follows the
hemisphere: all 112 captures south of 20°S fly with body x along the flight, and
all but one north of 45°N against it. The comparison is mostly north against
south, and the error depends on latitude anyway. Where both orientations occur:

.. list-table::
   :header-rows: 1

   * - latitude
     - n along / against
     - along body x, along / against (km)
   * - 20°S to 20°N
     - 26 / 21
     - +1.3 / -4.5
   * - 20°N to 45°N
     - 25 / 325
     - +0.2 / +2.8

In the tropics the sign flips along body x, as a clock offset would make it. At
the 17 sites captured in both orientations (129 captures), the per-site medians
favour a tilt at 7 and a clock offset at 10, with no clear difference (the
median of the body-x minus the flight-direction differences is -1.9 to +4.8 km,
95% interval). So the flight direction does not separate the two either. HYPSO-1
cannot be tried this way: 132 of its 142 captures fly with body x against the
flight.

HYPSO-1 gives no fixed pitch either: one pitch for all its captures (-0.25)
brings the median from 7.1 to 6.0 km, but the best pitch per capture moves with
the date (median -0.15 in 2023 and 2024, -1.2 in 2025, -0.95 in 2026), like the
HYPSO-1 time offset below.

Ground surface
--------------

``direct_georeference`` intersects the lines of sight with the EGM2008 geoid
(``ground_surface="geoid"``, ``GROUND_SURFACE``); before 26.12 it used the WGS84
ellipsoid at height 0 (``ground_surface="ellipsoid"``).

EGM2008, NGA's Earth Gravitational Model 2008, is a model of the Earth's gravity
field (spherical harmonics to degree 2190). The geoid is the surface of constant
gravity potential in that field that mean sea level follows. NGA publishes it as
a grid of geoid heights ``N`` above the WGS84 ellipsoid, from -107 m (south of
India) to +86 m (New Guinea). The sea surface lies on the geoid to within 1 to 2 m
(currents, tides), so for water targets the geoid is the ground. Land heights in
DEMs such as Copernicus GLO-30/90 are given above the same geoid.

How it is done (``hypso/geometry/geoid.py``):

- The grid is PROJ's ``us_nga_egm08_25.tif`` (2.5 arc-minutes). PROJ downloads
  only the tiles a capture needs from cdn.proj.org and caches them
  (``~/.local/share/proj/cache.db``). It reads the whole file instead if it is
  installed (``projsync --file us_nga_egm08_25.tif``), which is how to run
  offline. The lookup is an explicit ``vgridshift`` pipeline because the plain
  CRS-to-CRS transformer (EPSG:4979 to EPSG:4326+3855) silently returns
  ``N = 0`` when the grid is missing. The pipeline raises ``GeoidUnavailable``
  instead.
- Each ray first meets the ellipsoid. ``N`` is looked up there, and the ray meets
  the ellipsoid with both semi-axes ``N`` longer, twice more
  (``GEOID_ITERATIONS``). That raised ellipsoid is the surface of constant
  geodetic height ``N`` to within 0.15 mm (``tests/test_geoid.py``).
- ``georeference_l1b`` writes ``ground_surface`` and ``geoid_model`` into
  ``metadata/processing/georeference``. If the grid cannot be read, it logs a
  warning, uses the ellipsoid and records ``ground_surface = "ellipsoid"``.
- Processes running side by side share PROJ's cache file. A lookup that finds
  it locked by another process is retried up to ``GEOID_LOCK_RETRIES`` (6) times
  with a growing wait (under 10 s in all) before it counts as unavailable. Without
  the retry, 3 of 200 captures in a 6-worker batch fell back to the ellipsoid.
  Installing the grid (``projsync``) avoids the cache altogether.

The effect is small next to the along-track error below. A pixel moves by about
``N * tan(view zenith)``. On 40 library captures (30 HYPSO-2, 10 HYPSO-1, ``N`` of
-39 to +56 m) the median shift per capture is 10 m and the largest 106 m. The
distance to indirect coordinates does not change measurably (median -0.1 m), and
the run time goes up by about 0.3 s per capture. It is done because it is the
right surface, and because a DEM, once the along-track error is solved, adds
terrain on top of this geoid.

Not done: terrain (a DEM). A DEM would also need every pixel intersected, not
five per frame, because terrain breaks the smooth ground curve that the cubic
interpolation relies on. The sun and sensor angles (``compute_local_angles``)
are still computed at height 0; ``N`` changes them by under 0.01 degree.

Along-track error (open)
------------------------

With the attitude in GCRS and the roll applied, direct georeferencing is right
across track (median 0.3 km) but not along track: per capture the median
along-track distance to indirect is -10 to +10 km (10th to 90th percentile),
half of the captures more than 5 km. ``docs/scripts/along_track_check.py``
looks for the cause on 667 HYPSO-2 library captures (it writes one row per
capture; that table is not in the repository):

- It is a constant per capture: the error at the end of a capture differs from
  the start by less than 0.1 km. Not a time scale, frame rate or attitude-rate
  error.
- Not the frame timestamps: the recorded ones and the ones
  ``interpolate_at_frame`` rebuilds from the frame rate agree to 10 to 20 ms,
  and using the recorded ones changes the error by 0.1 km. The recorded frame
  intervals have no jitter.
- Not a slew or the ADCS sampling: the off-nadir angle is constant during a
  capture (pitch rate 0) and ADCS samples come every 0.25 s with no gaps.
- Not related to the pitch, the off-nadir angle (4 to 35 degrees, mostly a
  cross-track roll), exposure or frame rate (correlations near 0). Weakly
  related to latitude (r = -0.32) and to the date: the quarterly median moves
  between -0.8 and +0.7 s.
- As a time offset (error divided by the footprint speed, about 7 km/s) it is
  -1.1 to +1.7 s (10th to 90th percentile), and its histogram has peaks about one second apart (near
  -0.6, +0.4, +1.5, +2.5 s). That suggests a common offset plus a whole number
  of seconds that changes from capture to capture: a clock synchronised or
  stamped to whole seconds somewhere between the ADCS and the payload. The
  one-second structure is well above what a smooth distribution gives, but not
  proof; the check is to compare the payload and ADCS clocks of a capture
  directly.

HYPSO-1 (139 captures, roll -0.58) shows the same kind of error, larger: a
constant per capture (start to end within 0.07 km), along track -15 to +3 km
(10th to 90th percentile), as a time offset -0.45 to +2.2 s. It changes slowly
over the mission: the quarterly median is 0 to 0.7 s in 2023 and 2024, 1.4 to
2.0 s through 2025 and about 0.9 s in 2026, which points at a drifting offset
between the ADCS and payload clocks. There is no one-second structure. HYPSO-1
captures hold a pitch of about -10 degrees, and with a fixed attitude a time
offset and a pitch bias move the ground the same way, so this data cannot tell
them apart; the drift over months and the steady 4 Hz attitude favour the clock.

On top of the per-capture offset there is a common one (median about
+2.5 km, +0.37 s), which a pitch of +0.25 degree would also match; see
`Boresight pitch`_ for why it is not set.

Some captures are off by far more: 8 s (two HYPSO-2 captures on 2025-09-04) up
to 6 minutes (HYPSO-1, March and April 2024), almost all along track, with a
steady attitude and no gaps in the telemetry. These are frame times that are
wrong by that much, not broken attitude. ``georeference_l1b`` flags the worst of
them (`Checks on direct coordinates`_).

Until then, use indirect (GCP) coordinates for anything at pixel level.

Checks on direct coordinates
----------------------------

A capture is pointed at its target, so the target lies in or next to the swath.
``georeference_l1b`` measures the distance from the capture's target
(``target_latitude``, ``target_longitude`` in the product's attributes) to the
nearest direct pixel. Above ``DIRECT_TARGET_MAX_KM`` (100 km) it logs a warning;
the coordinates are still written. The provenance
(``metadata/processing/georeference``) records ``direct_target_distance_km`` and
``direct_target_check`` (``passed`` or ``failed``); a capture without a target
gets neither.

On 190 library captures the target is a median 1.4 km from the indirect (GCP)
swath, 3.3 km at the 95th percentile, and at most 55 km (a target just outside its
swath). The two captures whose frame times are minutes off put it 770 and 940 km
from the direct swath. Frame-time errors of a few seconds move the swath tens of
km along track, and the long swath still covers the target, so they pass: the check
catches gross errors only.

Helpers
-------

.. figure:: figures/geometry/utils.png
   :width: 100%

   What each helper does. ``interpolate_at_frame``: ADCS samples (4 Hz) to one
   pose per frame, linear in time, including the quaternion components.
   ``mat_from_quat``: the columns of R are the body axes in the inertial frame.
   ``rotate_axis_angle``: right-handed (Rodrigues). ``pixel_index_to_angle``:
   tangent law over the slit, plus the roll. ``ellipsoid_line_intersection``:
   the nearer root; a miss returns ``t = -1``. ``ray_tangent_point``: lowest
   geodetic point of a ray. Cubic interpolation from five samples per frame is
   good to 0.15 m. ``ecef_to_lat_lon_alt``: geodetic latitude along the
   ellipsoid normal.

Changes in 26.12 (branch attitude-frame-boresight)
--------------------------------------------------

- ``frame_axes_itrs``, ``direct_georeference`` and ``limb_geometry`` take
  ``attitude_frame`` (``ATTITUDE_FRAME = "gcrs"``, ``ATTITUDE_FRAMES``); the
  quaternion is read as GCRS by default. ``"teme"`` gives the old result.
- ``SensorProfile.boresight_roll_deg`` and ``SensorProfile.attitude_frame``,
  from ``hypso/sensors/<sensor>_geometry.yaml`` (HYPSO-2 -0.98, HYPSO-1 -0.58, both
  GCRS). ``georeference_l1b`` passes them to ``direct_georeference`` and writes
  both into ``metadata/processing/georeference``.
- Every ``latitude_direct`` and ``longitude_direct`` changes (HYPSO-2 by about
  10 km). Indirect coordinates do not change.
- ``hypso.geometry.legacy``: the code it replaces, frozen verbatim for comparison
  and for reproducing old results. ``direct_georeference_teme`` is
  ``direct_georeference`` as it was before 26.12 (``geometry.py`` at ``03b604be^``),
  ``direct_georeference_gcrs`` the same with the GCRS patch applied
  verbatim (GCRS, ``boresight_roll_deg``). No ``row_step``; ``verbose`` prints.
- Checked against them: ``tests/test_attitude_frame.py`` on a synthetic pose (to
  1e-11 degree), and ``docs/scripts/compare_with_reference_code.py`` on full captures
  (TEME and roll 0, and the production settings). On 8 captures (6 HYPSO-2,
  2 HYPSO-1) all 16 comparisons agree to under 1 mm
  (the script writes the per-capture table).

Changes in 26.12 (branch orientation-docs)
------------------------------------------

- `Orientation`_: body x points along or against the flight, which mirrors the
  image across track; sample 0 is east on most north-to-south passes, not west
  as these docs and the HYPSO-2 geometry file said before. Figure
  ``orientation_axes.png`` and ``orientation.png``
  (``docs/scripts/orientation_figure.py``). Wording of the
  roll and pitch directions fixed to match. No code change.

Changes in 26.12 (branch direct-target-check)
---------------------------------------------

- ``georeference_l1b`` checks direct coordinates against the capture's target
  (``DIRECT_TARGET_MAX_KM``, provenance ``direct_target_distance_km`` and
  ``direct_target_check``; see `Checks on direct coordinates`_).
- ``geoid_height`` retries while another process holds PROJ's cache lock
  (``GEOID_LOCK_RETRIES``).

Changes in 26.12 (branch boresight-pitch)
-----------------------------------------

- ``pixel_view_directions``, ``direct_georeference`` and ``limb_geometry`` take
  ``boresight_pitch_deg`` (default ``BORESIGHT_PITCH_DEG``, 0): a rotation of
  every line of sight about body y after the roll. Pitch 0 is bit-identical to
  before.
- ``SensorProfile.boresight_pitch_deg``, from the optional
  ``boresight_pitch_deg`` in ``<sensor>_geometry.yaml``, 0 for both
  satellites until the timing is checked. ``georeference_l1b`` passes it on and records it in
  ``metadata/processing/georeference``.
- ``docs/scripts/pitch_sweep.py``.

Changes in 26.12 (branch geoid-egm2008)
---------------------------------------

- ``direct_georeference(ground_surface=...)``: ``"geoid"`` (default, EGM2008) or
  ``"ellipsoid"`` (before 26.12). ``GROUND_SURFACE``, ``GROUND_SURFACES``.
- ``hypso.geometry.geoid``: ``geoid_height(lat, lon)``, ``GeoidUnavailable``,
  ``GEOID_MODEL``.
- ``utils.ellipsoid_line_intersection(point, direction, height=0.0)``: ``0``
  gives exactly the old result.
- ``georeference_l1b`` records ``ground_surface`` and ``geoid_model``, and falls
  back to the ellipsoid with a warning when the grid cannot be read.
- ``latitude_direct`` and ``longitude_direct`` move by tens of metres. The legacy
  comparisons (``tests/test_attitude_frame.py``,
  ``docs/scripts/compare_with_reference_code.py``) run the current code with
  ``ground_surface="ellipsoid"``, because the legacy code has no geoid.

Changes in 26.12 (branch limb-geometry)
---------------------------------------

- ``direct_georeference`` split into ``frame_axes_itrs`` and
  ``pixel_view_directions``; output bit-identical to before on a real capture.
- ``fov`` and ``boresight_offset_deg`` arguments, ``HYPSO_FOV_DEG`` and
  ``BORESIGHT_OFFSET_DEG`` constants (were locals, the offset unused).
- ``limb_geometry`` and ``utils.ray_tangent_point``.
- ``utils.ecef_to_lat_lon_alt``: altitude also right over the poles (was
  ``norm_xy / cos(lat) - N``).
