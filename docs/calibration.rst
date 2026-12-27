Calibration coefficients
========================

L1A to L1B calibration applies radiometric, smile, destriping and spectral
corrections, each from a coefficient file shipped in the sensor's calibration
package. The files are versioned, and you choose them with two arguments:

``coeff_type``
    The radiometric variant: ``abs``, ``moved`` or ``lab``. Default ``abs``.

``version``
    The coefficient release, by ID (``cal202610``) or name - ``V3.1`` (default),
    ``V3.1v2spec`` (for OC-SMART), ``V2``, ``V1`` (and, for HYPSO-2,
    ``V1v2spec``) - or a dictionary that sets the version of individual
    corrections, or an experimental calibration (below). Production's names ``v31`` and
    ``v31v2spec`` work too; ``V3`` maps to ``V3.1`` with a deprecation warning.

.. code-block:: python

   import hypso

   l1a = hypso.open("....L1A.nc")

   l1b = l1a.calibrate()                                # abs, V3.1
   l1b = l1a.calibrate(version="V3.1v2spec")            # V3.1 with the pre-V3 band names, for OC-SMART
   l1b = l1a.calibrate("moved", version="V2")           # the pre-V3 "moved" set

``hypso.processing.l1a_to_l1b(tree, ...)`` takes the same arguments for a
product tree.

Releases
--------

==============  ==========================  ===========  ========  ==============
Release         Radiometric variants        Smile        Spectral  FWHM
==============  ==========================  ===========  ========  ==============
V3.1 (default)  ``abs``, ``moved``          V3 (Sobel)   V3        V3.1 (in-orbit)
V3.1v2spec      ``abs``, ``moved``          V3 (Sobel)   **V2**    V3.1 (in-orbit)
V2              ``abs``, ``moved``          V2           V2        sensor profile
V1              ``lab``                     V1 (lab)     V1 (lab)  sensor profile
V1v2spec        ``lab``                     V1 (lab)     **V2**    sensor profile
==============  ==========================  ===========  ========  ==============

* **V3.1** (2026-10-29, production's default ``v31``): ``abs`` is V3 ``abs``
  rescaled, about 3.7% lower radiance for full-frame captures and 2.9% for
  wide ones (the wide matrix is used as is); ``moved`` is V3 ``moved``. V3
  ``abs`` was V3 ``moved`` scaled to the absolute level of HYPSO-1 relative
  to PACE over Libya-4, about 11% lower.
* **V3.1v2spec** is V3.1 with the V2 spectral calibration, for OC-SMART. The
  V3 spectral calibration moves band centres by +0.3 to +1.7 nm, which changes
  the integer wavelengths in band names (``Lt_<nm>``, ``rhot_<nm>``), and
  OC-SMART's HYPSO band table picks bands by those names. POLYMER needs band
  settings for the V3 names with V3.1.
* **V2** is the set used before V3 (``moved``, and ``abs``, which used to be
  called ``adjusted``).
* **V1** is the complete lab calibration (previously ``original``): the lab
  gains, the lab smile as delivered by the calibration team (2026-10-28), and
  band centres from row 608 of that smile matrix. Smile correction resamples
  every row onto the frame's centre row, which is detector row 608 for the AOC
  window (``aoi_y`` 62, 1092 rows), so those are the corrected cube's band
  wavelengths there; for windows centred elsewhere they are slightly off.
  Before 2026-11, V1 used the V2 smile and the old lab centre-row wavelengths.
* **V1v2spec** is V1 with the V2 band names, for OC-SMART.
* **V3** is superseded by V3.1: ``version="V3"`` uses V3.1 with a deprecation
  warning (the ``abs`` gains differ by about 3%).

The old names ``adjusted`` and ``original`` still work and mean ``abs``/V2 and
``lab``/V1, with a deprecation warning.

Release IDs
-----------

Each release also has an ID, ``cal`` + the year and month it was made, with a
letter for a second release in the same month (``release_ids`` in each
catalog). The names above stay valid; ``version="cal202610"`` and
``version="V3.1"`` select the same files. A product records the ID
(``calibration_release``, ``calibration_release_date``) next to the name
(``coefficient_release``), and each coefficient file's sha256 and git blob ID
(``git log --find-object=<blob>`` in hypso-package gives the commits that added
the file).

==========  ===============  ===============  =================================
ID          HYPSO-2          HYPSO-1          Date
==========  ===============  ===============  =================================
cal202610   V3.1 (default)   V3.1 (default)   2026-10-29
cal202610b  V3.1v2spec       V3.1v2spec       2026-10-29
cal202611   V1v2spec                          2026-11-04
cal202502   V2               V2               2025-02 (approximate / assumed)
cal202408   V1                                2024-08
cal202309                    V1               2023-09
==========  ===============  ===============  =================================

**Every release is documented**: its page in :doc:`calibration_releases/index`
says what it contains, where it came from, what changed from the previous
release, and its known issues. The catalog entry names the page (``doc``), and
the tests fail without it. A release is never changed after it is made: a new
calibration is a new ID.

Experimental calibrations
-------------------------

To test a calibration before it becomes a release, describe it in a small YAML
file and pass the path as ``version``:

.. code-block:: yaml

   id: exp-moonfree                  # "exp" or "exp-<name>"
   base: cal202610                   # what is not listed comes from this release
   radiometric: h2_v31_without_moon_gain.npz   # relative to this file, or absolute
   note: V3.1 with the V3 Moon gain divided out, to test the blue deficit
   doc: exp-moonfree.md              # optional: method, data, checks

.. code-block:: python

   l1b = l1a.calibrate(version="~/cal/exp-moonfree.yaml")

``note`` is required (at least a sentence saying what it is and what it
changes). The product records ``calibration_release`` = the experimental ID,
``calibration_experimental`` = yes, the base release, the note, the doc's name
and sha256, and every file's sha256 and git blob ID. It becomes a release by
moving its files into ``calibration_data/<sensor>``, adding a release with a
new ID and its page, and tagging a version (:doc:`versioning`).

FWHM and SRFs
-------------

Each band's FWHM comes from a table of lines: the release's ``fwhm`` version
(V3.1: in-orbit FWHM at 8 lines from 430 to 764 nm) or, for releases without
one, the sensor profile's built-in table. It is interpolated linearly between
the lines and constant outside them; before 2026-11 each band took the nearest
line's value. The table is kept in ``metadata/corrections``
(``fwhm_table_wavelength``, ``fwhm_table_fwhm``), so TOA reflectance and the
SRFs use the same FWHM. The SRFs are Gaussians over +/-4 sigma (+/-3 before),
as in production hypso-package 11756523 and h2-onboard-calibration.

HYPSO-1
-------

HYPSO-1 uses the same scheme (``hypso/calibration/catalogs/hypso1/coefficients.yaml``) with its own releases and a different default:

==============  ==========================  ===========  ==========  ========  ===============
Release         Radiometric variants        Smile        Destriping  Spectral  FWHM
==============  ==========================  ===========  ==========  ========  ===============
V3.1 (default)  ``abs``                     V3 (Sobel)   V1          V3        V3.1 (in-orbit)
V3.1v2spec      ``abs``                     V3 (Sobel)   V1          **V2**    V3.1 (in-orbit)
V2              ``moved``, ``abs``          V1           V1          V2        sensor profile
V1              ``lab``                     V1           V1          V1        sensor profile
==============  ==========================  ===========  ==========  ========  ===============

* The default is ``abs``/V3.1, as in production (``v31``); before 2026-11 it
  was ``moved``/V2. V3.1's gains are 0.972 times aria's HYPSO-1 V3; its smile
  is aria's full-frame V3 (Sobel) matrix, cropped for every capture type, and
  its spectral calibration aria's V3.
* ``abs`` is the set previously called ``adjusted``, ``lab`` the one called
  ``original``; the old names still work, with a deprecation warning. The
  coefficient files themselves are unchanged.
* Smile and destriping depend on the capture type (nominal, wide; custom and
  moon captures use the full-frame smile matrix and no destriping), and moon
  captures use the moon radiometric matrix whatever the variant. The nominal
  and wide files are pre-made for the standard windows; a capture of another
  area is treated like a custom one (below).

What the packages contain
-------------------------

Each sensor's catalog, ``hypso/calibration/catalogs/<sensor>/coefficients.yaml``,
lists which file each correction uses, by release. The files are in the git
repository (``calibration_data/<sensor>/``, one folder per
correction) and in the sensor's GitHub release (``calibration-hypso1``,
``calibration-hypso2``), from which an installed hypso downloads the files of
the release it uses (:mod:`hypso.calibration.store`; :doc:`installation`):

=================  ==========================================================================
Folder             Contents
=================  ==========================================================================
``radiometric/``   Gains: V3.1 ``abs`` (full frame, and a pre-binned wide-capture matrix used
                   as is), ``moved`` (V3.1 and V2), V2 ``abs``, V1 ``lab``; HYPSO-1 also a
                   moon matrix, used for moon captures whatever the variant.
``smile/``         V3 (Sobel, full frame, cropped per capture) for V3.1; V2 and the lab
                   smile (HYPSO-2), or the V1 nominal, wide and full-frame matrices (HYPSO-1).
``destriping/``    HYPSO-1 only: the V1 matrices for nominal and wide captures, used by every
                   HYPSO-1 release including V3.1, as in production. There is no V3 or V3.1
                   destriping, and HYPSO-2 has none in any release.
``spectral/``      Band centres: V3 (V3.1), V2 (V3.1v2spec, V2, V1v2spec), and for V1 the
                   lab smile's row 608 (HYPSO-2) or the lab centre row (HYPSO-1).
``fwhm/``          The V3.1 in-orbit FWHM tables; older releases use the sensor profile's
                   built-in table.
``optional/``      HYPSO-2's keystone/distortion model (``h2_distortion_model_v1.npz``), outside
                   the releases and off by default: ``calibrate(keystone=True)`` applies it,
                   with a warning, until it is reviewed.
``reference/``     Files kept for reference that no release selects and calibration never
                   reads (below).
=================  ==========================================================================

The catalog's ``reference_files`` section describes each reference file; in
short:

* HYPSO-2: the lab smile matrix as production shipped it, with its rows
  reversed (a known error; smile V1 is the corrected lab delivery); the old
  V1 lab centre-row wavelengths; lab-era full-frame spectral calibration
  matrices (plain and smoothed); the lab spectral polynomial (the same values
  as the calibration team's delivery; V1 takes its band wavelengths from the
  lab smile instead); engineering-model and pre-launch flight-model spectral
  coefficients; a moon radiometric matrix (HYPSO-2 moon captures use the
  release's gains, as in production); pre-binned 2025 nominal and wide gains;
  a band-centre table.
* HYPSO-1: pre-binned V1 gains for nominal and wide captures (the releases
  crop the full-frame gains instead); a band-centre table.

A test (``tests/test_coefficients.py``) checks that every file in ``data/``
is either selected by the catalog or listed as a reference file, and that
every path the catalog names exists. File names, contents and checksums are
unchanged by the folder layout, so products' provenance (file name and
SHA-256) stays comparable across versions.

Pre-made files and the detector area
------------------------------------

Most coefficient files cover the whole detector and are cropped and binned to
each capture's area. A few are pre-made for one imaging mode's area and used
as they are (``crop: as_is`` in the catalog): the V3.1 ``abs`` wide matrices of
both satellites, and HYPSO-1's V1 nominal and wide smile and destriping
matrices. Each declares the detector area it covers (``aoi``: ``aoi_x``,
``aoi_y``, ``column_count``, ``row_count``, ``bin_factor``, as in the L1A's
``metadata/capture_config``):

=============================================  ================================================
Pre-made file                                  Area (first row, rows; columns 428-1507, bin 9)
=============================================  ================================================
V3.1 ``abs`` wide matrix (HYPSO-2, HYPSO-1)    row 62, 1092 rows
HYPSO-1 V1 wide smile and destriping           row 62, 1092 rows
HYPSO-1 V1 nominal smile and destriping        row 266, 684 rows
=============================================  ================================================

The radiometric areas were checked against the full-frame V3.1 matrices
(0.06 % median difference at the declared area, 0.2 to 0.4 % one row or
column off). The smile and destriping files cannot be placed that way, so they
are given the standard windows' areas; for smile this makes no difference
(0.03 nm either way).

A pre-made file is used only for a capture of exactly its area. Any other
capture of that imaging mode gets the entry's full-frame file, cropped and
binned to the capture, or none where there is no full-frame file (HYPSO-1
destriping), as a custom capture would. The L1B records what was used:
``radiometric_crop``, and ``smile_crop`` and ``destriping_crop`` when there is
such a file, and ``capture_type_files_skipped`` naming the corrections whose
pre-made file was not used. A new imaging mode therefore needs no pre-made files; any it gets
must declare their area (a test checks that every ``as_is`` file does).

Before 2026-12-22 a pre-made file was used for every capture of its imaging
mode with the same number of rows, wherever the capture sat on the detector.
Four HYPSO-1 wide captures from 2023 start at detector row 0, not 62 (frohavet
2023-05-22, trondheim 2023-06-07, baotau 2023-08-21, fredrikstad 2023-08-18):
their L1B got gains, smile and destriping made for rows 62 lower down the
slit (V3.1 gains off by more than 2 % in 90 % of pixels). No HYPSO-2 capture
in the library is affected.

Mixing versions
---------------

Pass ``version`` as a dictionary with any of ``radiometric``, ``smile``,
``spectral``, ``spectral_full_frame`` and ``fwhm``; corrections you leave out come from
the V3.1 release:

.. code-block:: python

   # V3.1 radiometric (abs) with V2 smile
   l1a_to_l1b(l1a, version={"radiometric": "V3.1", "smile": "V2"})

Bands the radiometric matrix does not cover
-------------------------------------------

The HYPSO-2 radiometric matrices are zero at the short-wavelength end of the
detector, and the edge of the zero area runs diagonally across the rows.
Binning averages the coefficients of a band's columns, so a band binned
across that edge gets a diluted coefficient. On a nominal capture (AOI x 428,
bin 9) this is band 6 (399.7 nm with V2 band names, 400.2 nm with V3): 52% of
its V3.1 coefficients are zero, and its L1B radiance came out about half of
band 7's (403.7 nm). The smile correction zeroes only bands whose centre-row
wavelength is below 400 nm, which band 6 is not (400.4 nm on the smile grid).

Since 2026-12-13, L1B sets to 0 every band whose centre detector column lies
before the radiometric entry's ``calibrated_from_column`` in the catalog: the
first full-frame column whose coefficient is non-zero on every slit row
(V3.1 and V3: 493, V2: 488, V1: 491). The mask is applied after smile and destriping. Zeroing before smile
would change band 7 by up to 5% at the swath edges, through the spline. No
atmospheric correction fits on band 6 (ACOLITE's DSF uses 450-800 nm, POLYMER
from 449 nm, OC-SMART from 434 nm), so only the 400 nm output band changes.

HYPSO-1 since 2026-12-28 (until then it had no ``calibrated_from_column``):
V3.1 462, V2 468, V1 465, by the same rule. On a nominal, wide or custom AOI
(x 428, bin 9) that zeroes band 3 (401 nm): 18 % of its V3.1 coefficients are
zero, and nominal L1C read 401/408 nm about 0.90 where the Rayleigh slope gives
about 1.05. The pre-binned wide V3.1 file has its own value, 473, which also
zeroes band 4 (404 nm): that file's bands 3 and 4 are 0.71 and 0.75 x the full
V3.1 matrix binned on the same area (bands 5 and 6: 0.993 and 0.999), and in 36
wide L1C 401/408 nm and 404/408 nm read 0.64 and 0.80 (median), against 0.90 and
1.05-1.06 in nominal and custom captures. Bands 5 to 119 are unchanged (checked
bit for bit on a wide and a nominal capture). No atmospheric correction in the
package fits on these bands.

``l1a_to_l1b(..., mask_uncalibrated=False)`` (or ``calibrate(...,
mask_uncalibrated=False)``) keeps the old behaviour. Products made before the
change keep the diluted band(s) until they are reprocessed.

Wavelength scale (air or vacuum)
--------------------------------

A wavelength in air is shorter than the same light's wavelength in vacuum by
the refractive index of air: over the HYPSO bands the vacuum wavelength is
0.11 to 0.22 nm longer. No calibration file says which of the two its band
wavelengths are. The package treats every band centre as a vacuum wavelength:
F0 and the spectral response functions are built on the TSIS-1 solar spectrum,
which is a vacuum spectrum. If a calibration's band centres were air
wavelengths, F0 would be off by up to 0.72 % (HYPSO-2 band 5, 396.7 nm, at the
Ca II H solar line; median band 0.055 %), and TOA reflectance by the same with
the opposite sign (coupled-rt-gpu ``docs/WAVELENGTH_SCALE.md``).

The catalog's spectral entries may state the scale (``wavelength_scale``,
``vacuum`` or ``air``, with ``wavelength_scale_status`` saying how certain):

* HYPSO-2 V2 and V3 (every release except V1): **likely vacuum, not
  confirmed** (decision 2026-12-26). V3 was fitted in orbit and takes the scale
  of its reference spectrum; solar references such as TSIS-1 are vacuum. V2's
  origin is not recorded, but it lies 1.1 to 1.2 nm from the lab calibration,
  more than any air-vacuum difference, so it is taken as fitted in orbit too.
* HYPSO-2 V1 (the lab calibration): not stated yet. The lab labelled its lamp
  lines with air wavelengths, right for an instrument in air; in orbit, with
  the spectrograph in vacuum, the grating sends vacuum wavelength L to the
  pixel that saw air wavelength L in the lab, to first order (the lenses'
  change in vacuum has not been estimated).
* HYPSO-1: not stated.

L1B copies the stated scale into the global attributes ``wavelength_scale``
and ``wavelength_scale_status``, which later levels keep. They are absent when
the spectral calibration states none (also for custom files and experimental
spectral files) and in products made with hypso 26.12.9 or older; for those,
``spectral_version`` in ``metadata/processing/l1b`` names the calibration.
Nothing is converted, so no product changes: a calibration labelled ``air``
would need its band centres converted to vacuum before F0 and the SRFs.

What gets recorded
------------------

Each L1B (and every later level) records in ``metadata/processing/l1b``:
``coeff_type``, ``coefficient_release`` (``custom`` when mixed), the version
of each correction, the coefficient file names, and their SHA-256 checksums.
With a catalog that declares it, also ``calibrated_from_column`` and
``uncalibrated_bands_zeroed`` (the band indices set to 0).

When calibration runs, the package also logs a summary at INFO level through
Python's ``logging`` module:

.. code-block:: text

   Calibration summary: HYPSO-2, capture type wide, coeff_type abs, release V3.1
     radiometric  applied V3.1/abs  h2_radiometric_calibration_matrix_wide_v31_abs.npz
     keystone     off (opt-in: keystone=True)
     smile        applied V3  smile_correction_matrix_HYPSO-2_full_sobel_v3.npz
     destriping   skipped (no coefficients)
     spectral     applied V3  spectral_array_calibrated_poly_full_v3.npz
     fwhm         table V3.1  h2_srf_fwhm_v31.npz

The package does not configure logging itself. To see INFO messages, configure
it in your script, for example ``logging.basicConfig(level=logging.INFO)``.

Adding coefficients
-------------------

The HYPSO-2 catalog is ``hypso/calibration/catalogs/hypso2/coefficients.yaml``.
Adding a coefficient file or a release is an edit to that file, plus the new
file in its folder under ``calibration_data/hypso2/``. A new
file needs a new name (the GitHub release never replaces a file). Then update
the checksum manifest, upload the new file and tag a release (see
:doc:`versioning`)::

   python -m hypso.calibration.manifest update hypso2
   hypso-calibration upload --sensor hypso2

Keystone (optional, unreviewed)
-------------------------------

``calibrate(keystone=True)`` also corrects keystone (spatial misregistration
across the spectrum) with HYPSO-2's distortion model, after radiometric
calibration and before smile. The model is shipped for review and marked not
enabled, so applying it warns; it is off by default, and HYPSO-1 has no model.
What it is and where it came from: :doc:`coefficient_history`.

Where the coefficient files came from is recorded in :doc:`coefficient_history`.
