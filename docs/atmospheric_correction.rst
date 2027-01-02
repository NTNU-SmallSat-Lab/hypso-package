Atmospheric correction
======================

``Product.correct_atmosphere(method, ...)`` turns an L1C product into an
L2A product. Without a method it uses MACHI, which needs nothing installed:

.. code-block:: python

   import hypso

   l1c = hypso.open("....L1C.nc")
   l2a = l1c.correct_atmosphere()                    # MACHI (default)
   l2a = l1c.correct_atmosphere("ocsmart", config="ac_tools.yaml")
   l2a.write()      # HYPSO2_HSI.<time>.<target>.L2A.RRS.ocsmart.nc

==============  ===========  ==============================  ============================
Method          Input        Product                         Runs
==============  ===========  ==============================  ============================
``machi``       L1C          ``rhos``                        in this process (default)
``dps``         L1C          ``rhos``                        in this process
``srem``        L1C          ``rhos``                        in this process (land)
``polymer``     L1B [#f1]_   ``Rrs`` (Polymer's ``rho_w``    Polymer, in a subprocess
                             divided by pi)
``acolite``     L1B [#f1]_   ``Rrs`` (``output="l2w"``,      ACOLITE, in a subprocess
                             default) or ``rhos``
                             (``output="l2r"``)
``ocsmart``     L1C          ``Rrs``                         OC-SMART (``OCSMART.py``)
``toybox``      L1C          ``Rrs``                         toybox, in a subprocess
==============  ===========  ==============================  ============================

.. [#f1] Not ported yet: POLYMER's and ACOLITE's HYPSO readers know the
   levels from before format 3.0, so ``correct_atmosphere`` raises
   ``NotImplementedError`` for them.

The L2A product keeps the input's geometry, ``pixel_flags`` and metadata. Its
cube is on the input's bands; bands the method does not return are NaN. The
method, its version, the installation's git commit and the settings used are
recorded in ``metadata/processing/l2a_<method>``. The version and commit are
also global attributes of the L2A file and of the L2B and L2A.AUX files made
from it, so ``ncdump -h``, Panoply or SNAP show them:

=====================  ==========================================================
``ac_tool``            ``machi``, ``dps``, ``srem``, ``polymer``, ``acolite_l2w``, ``ocsmart``,
                       ``toybox``
``ac_version``         the tool's version (OC-SMART ``v2.6.3`` or ``git:<branch>``,
                       ACOLITE's ``config.txt`` version, POLYMER's configured
                       version; toybox's model bundle; MACHI, DPS and SREM:
                       ``hypso <version>``)
``ac_git_commit``      commit of the tool's git checkout, empty for a release
                       install; MACHI, DPS and SREM: the hypso package's commit
``ac_git_dirty``       ``true`` when the checkout had uncommitted changes to
                       tracked files, ``false``, ``unknown``, or empty without a commit
``ac_eoread_git_*``    POLYMER only: the eoread checkout, which holds the HYPSO reader
``ac_ancillary``       where the method's ozone, water vapour, pressure and wind
                       came from, ``<source>; <details>``; ``none: ...`` when it
                       used fixed values (toybox's onboard fallback, ACOLITE's
                       defaults uoz 0.3 / uwv 1.5, read from its L2R);
                       ``unknown: ...`` when it cannot be told. POLYMER and
                       OC-SMART stop without ancillary data, so never ``none``.
                       Not written by MACHI, DPS and SREM (no ancillary input)
``ac_author``          toybox only: its author, Cameron Louis Penne
``ac_reference``       toybox only: how to cite it (as its README and
                       CITATION.cff give it)
=====================  ==========================================================

The first bands have no input: L1B sets to 0 the bands whose detector columns
the radiometric calibration does not cover (:doc:`calibration`). Every method
gives NaN there, and DPS, SREM and ACOLITE list the band indices in
``bands_without_input`` (``metadata/processing/l2a_<method>``). DPS products
made with hypso 26.12.10 or older have 0 there instead (the band's darkest
value, 0, subtracted from 0). The list is taken from the data (the bands with
no positive value anywhere). With the V3.1 calibration:

====================================  ===========  ===================  ===============
Capture                               Bands        Band centres         First band kept
====================================  ===========  ===================  ===============
HYPSO-2                               0 to 6       379.1 to 400.2 nm    403.7 nm
HYPSO-1 nominal and custom            0 to 3       390.8 to 401.4 nm    404.9 nm
HYPSO-1 wide (pre-binned file)        0 to 4       390.8 to 404.9 nm    408.4 nm
====================================  ===========  ===================  ===============

Every method produces one of two quantities, named in the file name
(:doc:`products`): ``Rrs`` (``L2A.RRS.<method>``), remote-sensing reflectance
in sr-1 (CF standard name
``surface_ratio_of_upwelling_radiance_emerging_from_sea_water_to_downwelling_radiative_flux_in_air``),
or ``rhos`` (``L2A.RHOS.<method>``), surface reflectance, dimensionless.
Polymer's water-leaving reflectance ``rho_w`` (= pi Rrs) is divided by pi, so
all water products are ``Rrs``. ``dps`` subtracts each band's darkest value
from the TOA reflectance: only the path signal is removed (no transmittance
or glint correction), so the result is ``rhos``.

Each method's 2D outputs are kept as variables next to the cube (in
``product.variables``), with the tool's own flags as an integer flag variable.
The tool's geophysical products are L2B products (:doc:`products`), grouped
as PACE OCI's suites: chlorophyll and suspended matter in ``BGC``, IOPs and Kd
in ``IOP``. ``l2a.tool_products()`` returns them by group
(``{"BGC": ..., "IOP": ...}``), and ``l2a.write()`` writes them as L2B files
next to the L2A (``...L2B.BGC.polymer.nc``), each with the tool's flags; the
L2A file keeps the reflectance, the aerosol optical depth (as PACE's OC_AOP
suite), the correction's diagnostics (e.g. Polymer's ``logfb``, ``Rgli``,
``Rnir``) and the flags. ``write(tool_products=False)``
drops them. Which variable goes where:

==============  ==================================================================
Method          Variables
==============  ==================================================================
``dps``         none
``srem``        none
``polymer``     L2B BGC: ``chla`` (10**logchl, mg m-3), ``SPM``; L2A:
                ``logfb``, ``Rgli``, ``Rnir``, ``polymer_flags`` (with Polymer's
                flag table)
``acolite``     L2W: every 2D output except lat/lon/Rrs (what ``l2w_parameters``
                asks for): chlorophyll, ``ndci``, ``SPM_*``/``TUR_*`` to L2B
                BGC, ``kd*`` to L2B IOP, others in L2A; ``acolite_l2_flags``;
                L2R: none
``ocsmart``     L2B BGC: ``chlor_a_oci``, ``chlor_a_yoc``, ``tsm_yoc``; L2B IOP:
                ``aph_``, ``adg_``, ``apg_``, ``bbp_``, ``bp_<nm>``; L2A:
                ``aod_<nm>``, ``ocsmart_l2_flags``
``toybox``      L2A: ``unc_Rrs_<nm>`` (1 sigma, next to each ``Rrs_<nm>``),
                ``aot550`` and the uncertainties of its log10, ``toybox_flags``;
                L2A.AUX: the two parts of ``unc_Rrs``,
                ``Rrs_sigma_aleatoric_<nm>`` and ``Rrs_sigma_epistemic_<nm>``,
                and toybox's input ``rhorc_<nm>``; L2B BGC: ``chlor_a``,
                ``chl_*``, ``ndci``, ``spm_*``; L2B IOP: ``a_``, ``bbp_``,
                ``Kd_<nm>``
==============  ==================================================================

Tool standard names that are not CF names are kept as ``source_standard_name``;
ACOLITE's chlorophyll and SPM names are mapped to the CF ``..._in_sea_water``
names.

MACHI
-----

MACHI (Minimal Atmospheric Compensation for Hyperspectral Imagers, NTNU
SmallSat Lab, `github.com/NTNU-SmallSat-Lab/MACHI
<https://github.com/NTNU-SmallSat-Lab/MACHI>`_, MIT licence) is included in the
package (``hypso.ac.machi``, from upstream commit ``ebbc3e72``, unchanged). It
models the surface reflectance as ``rhos = (rhot - A) / T``, with one scattering
spectrum ``A`` and one transmission spectrum ``T`` for the whole image, fitted so
that the corrected spectra are as smooth as possible: surface spectra are
smooth, gas absorption is not. ``A`` starts from the darkest pixel per band.

.. code-block:: python

   l2a = l1c.correct_atmosphere("machi", est_min_R=0.05, tol=0.01)
   l2a.tree["metadata/machi"]        # the fitted T and A, and the objective per iteration

Options: ``est_min_R`` (expected minimum surface reflectance, default 0.05),
``tol`` (relative change of the objective at which the fit stops, default
0.01), ``approach_rate`` (default 1), and ``fit_exclude_flags`` (pixel_flags
left out of the fit, e.g. ``["cloud"]``; by default every finite pixel is used,
as upstream), and ``fit_subsample`` (fit on every Nth pixel; default 1). The
correction is applied to every pixel.

``fit_subsample`` trades a little accuracy for speed and memory, e.g. for many
captures in parallel. The fit always keeps each band's darkest pixel, because
MACHI starts the scattering spectrum from the per-band minimum; without it the
result over dark water shifts by several percent. On the reference capture:

=====================  =======  ===========  ====================================
``fit_subsample``      Fit      Peak memory  Change in ``rhos``
=====================  =======  ===========  ====================================
1 (default)            34 s     3.3 GB       (reference)
16                     2.7 s    0.8 GB       about 7e-5 (0.3% of dark water)
=====================  =======  ===========  ====================================

The bands without input (the table above) are not fitted and come out NaN.

It is fast and needs no tools, which makes it the default, but treat it as a
first look rather than a validated water product (upstream's own list): little
in situ validation yet; a simple light-propagation model; one correction for the
whole image although aerosols, glint and water vapour vary across it; no sun
glint correction; Rayleigh and aerosol scattering are hard to separate from
smooth surface spectra; bands with nearly complete absorption are a problem; and
it needs the expected minimum reflectance. Its output is surface reflectance
``rhos``, not water-leaving ``Rrs``. On the reference capture (598 x 1092 pixels,
120 bands) it takes about 30 s and 4 GB of memory.

SREM
----

SREM (Simplified and Robust Surface Reflectance Estimation Method; Bilal et
al., *Remote Sens.* 2019, 11, 1344, `doi:10.3390/rs11111344
<https://doi.org/10.3390/rs11111344>`_) is a land surface reflectance with
Rayleigh scattering removed, computed in this process (``hypso.ac.srem``). It
needs no aerosol, gas or ancillary input: per pixel and band, only the band
centre (the calibrated ``radiation_wavelength``) and the sun and view angles of
the product:

.. code-block:: text

   rho_s = (rhot - rho_R) / ((rhot - rho_R) S_atm + T_s T_v)          paper Eq. 4, 5
   rho_R = P_R(Theta) (1 - exp(-M tau_r)) / (4 (mu_s + mu_v))          Eq. 7
   M     = 1/mu_s + 1/mu_v                                             Eq. 8
   S_atm = 0.92 tau_r exp(-tau_r)                                      Eq. 11
   T     = exp(-tau_r/mu) + exp(-tau_r/mu) (exp(0.52 tau_r/mu) - 1)    Eq. 12, 13 (mu_s, mu_v)

``rhot`` is the L1C TOA reflectance, pi L d^2 / (F0 mu_s), the paper's Eq. 6.
Two terms follow the sources the paper cites rather than its typesetting:

- Rayleigh optical depth (Eq. 9, from Hansen and Travis 1974):
  ``tau_r = 0.008569 l^-4 (1 + 0.0113 l^-2 + 0.00013 l^-4)``, ``l`` in
  micrometres. The paper prints 0.0013 for the last coefficient. Against the
  Rayleigh optical thicknesses of the OLCI ATBD it cites (Santer, *OLCI Level 2
  ATBD Rayleigh Correction Over Land*, S3-L2-SD-03-C15-LISE-ATBD, issue 2.1,
  Table 1, 13 MERIS bands), 0.00013 is off by the same +0.53 % in every band;
  0.0013 is off by +0.7 % at 885 nm and +4.3 % at 412.5 nm
  (``tests/test_srem.py`` computes both).
- Rayleigh phase function (Eq. 10): ``P_R = 3A (1 + cos^2 Theta) / 4 + B``,
  ``A = 0.9587256``, ``B = 1 - A``, as the ATBD writes it (its Eq. 16, and its
  Fourier terms in Eq. 8). The paper typesets ``3A / (4 + B)``, which averages
  0.95 over the sphere instead of 1.

The scattering angle, which the paper does not give, is
``cos Theta = -mu_s mu_v - sin(theta_s) sin(theta_v) cos(phi)``, with ``phi``
the product's ``relative_azimuth`` (both azimuths seen from the pixel, so 0
with the sun behind the sensor is backscattering).

The option ``surface_pressure`` (hPa, one value for the capture) scales
``tau_r`` by it / 1013.25 hPa, as the ATBD does (its Eq. 18). SREM itself has no
pressure term, and that is the default. The L2A records the optical depths used
(``metadata/processing/l2a_srem``).

What SREM leaves in: aerosol scattering (the blue comes out too bright under
haze), all gas absorption (in HYPSO's range: the oxygen A band at 760 nm, water
vapour around 720 nm, ozone across the visible), adjacency and sun glint. It was
developed and validated for Landsat TM, ETM+ and OLI over land. Over water its
result is not a water-leaving reflectance: use it for land.

The bands without input (see above: HYPSO-2 bands 0 to 6, 379 to 400 nm;
HYPSO-1 bands 0 to 3, or 0 to 4 in wide captures) are NaN and listed as
``bands_without_input``, as for ACOLITE.
Land vegetation indices from it: ``l2a.derive("LANDVI")`` (:doc:`products`).

toybox
------

toybox is NTNU's neural atmospheric correction, trained on simulated HYPSO-2
spectra, and since 2026-12-28 on simulated HYPSO-1 spectra (one model per
satellite). It is experimental: its validation against AERONET-OC is still in
progress. It returns ``Rrs`` with its uncertainty per pixel and band, and the
aerosol optical thickness at 550 nm. The uncertainty ``unc_Rrs_<nm>`` (1 sigma)
is the square root of the summed squares of an aleatoric part (noise and
ambiguity) and an epistemic part (spread of the networks). It comes from simulated
spectra: errors of the sensor's calibration are not included, so it is a lower
limit.

.. code-block:: python

   l2a = l1c.correct_atmosphere("toybox", config="ac_tools.yaml")
   l2a = l1c.correct_atmosphere("toybox", config="ac_tools.yaml", mode="onboard")

A model belongs to one satellite, calibration release and set of SRFs. The
default bundle follows the satellite (``TOYBOX_BUNDLES``), both with release
``V3.1``: ``toybox-hypso2-v31-202612-ssa-aw-haze-brdf`` for HYPSO-2 (since
2026-12-28; before, ``toybox-hypso2-v31-202611-ssa-aw``) and
``toybox-hypso1-v31-202612-ssa-aw-haze-brdf`` for HYPSO-1, both trained with the
haze coupling table and the off-nadir water term. ``bundle`` in the
configuration or the call names one bundle (id or path) for every satellite, or
one per satellite (``{hypso1: ..., hypso2: ...}``; a satellite left out keeps
its default). A bundle of another satellite, release or SRFs is an error.

The HYPSO-1 bundle leaves 399-406 nm out of its input, the bands the L1C zeroes
or the radiometric matrices do not calibrate fully (:doc:`calibration`); its
``Rrs`` there is inferred from the other bands. It needs toybox-ac from its main
after PR #47: the mask networks are HYPSO-2's, run on HYPSO-1 with the HYPSO-1
bundle's own tables and bands and no input correction, and the attribute
``transfer`` of ``toybox_masks`` says so. ``input_correction`` is for HYPSO-2
only (a mapping sets it per satellite, below).

``mode="ancillary"`` (default) uses ozone, water vapour, pressure and wind from
NASA's GMAO files, which toybox downloads itself (machine
``urs.earthdata.nasa.gov`` in ``~/.netrc``): MERRA-2, else the near-real-time
GEOS-IT files (toybox-ac PR #37). Without them, toybox from release 2026.12d
uses its climatology: the month-of-year means of MERRA-2 for 2015-2024 (ozone,
water vapour, pressure; no wind) at the scene, linear between the months'
middles. ``ac_ancillary`` then starts with ``climatology`` and ends with why.
Without the climatology too (older toybox, or the file missing), it corrects
with fixed values as ``mode="onboard"`` does. In both cases it logs a warning
and records it: for fixed values the global attribute ``ac_ancillary`` starts
with ``none:`` and says why, and ``settings_effective`` has ``mode``
``onboard`` (``mode_asked`` ``ancillary``) and ``ancillary.fallback``.
``ancillary_fallback=False`` makes it an error instead.
``mode="onboard"`` uses fixed values and no external data.

``Rrs`` is kept where ``toybox_flags`` is set, but is then less reliable:
``rho_rc_residual``, ``mahalanobis`` and ``geometry`` (unlike the training data),
``glint_risk``, ``land``, ``cloud``, ``aot_out_of_range`` (aerosol outside the
training range), ``not_processed`` (no value), ``muddy_chlorophyll_unreliable``
(red water reflectance above 0.05, where blue-green chlorophyll formulas respond
to sediment too; the values are kept), ``glint_high`` (only with ``glint_check``,
below).

``Rrs`` is for a view from above at the image's sun: both default bundles were
trained with the change of the water's reflectance with the view direction
(SCIATRAN, 7 m/s wind), so the view angle is taken out. Older bundles (HYPSO-2
``toybox-hypso2-v31-202611-ssa-aw``, the default until 2026-12-28) give ``Rrs`` as
seen; ``settings_effective`` says which (``rrs_geometry``: ``nadir view, scene
sun`` or ``observed``). PACE, AERONET-OC, OC-SMART and POLYMER give ``Rrs`` for a
view from above with the sun overhead. The L2A.AUX file therefore also has
``Rrs_nadir_<nm>``, converted with Morel's f/Q (2002) and the pixel's own OC4
chlorophyll (for the default bundles the sun part only). Use it to compare with
them; the difference depends on the angles, from about 2 % to more than 10 %. It
is less certain in turbid water. ``nadir=False`` leaves it out. The L2B files use
``Rrs``.

Two small networks of their own find clouds and the surface, and write what they
found as flags; no value is removed. ``toybox_masks`` in the L2A has ``cloud``,
``snow_ice`` and ``land`` where the network is at least 90 % sure, the flags to leave
out for ocean colour (attribute ``hide_by_default``). ``thin_cloud``,
``cloud_shadow``, ``much_glint``, ``cloud_unsure`` and ``land_unsure`` are warnings:
turbid water can carry the last two. ``toybox_cloud_class`` and
``toybox_surface_class`` have the most likely class, the L2A.AUX file the
probabilities. ``masks=False`` leaves them out; ``masks=["hypso2-surfacemask-202612"]``
runs one of them. The ``land`` and ``cloud`` bits of ``toybox_flags`` are still the
L1 product's own flags.

.. code-block:: python

   hide = l2a.tree["toybox_masks"].values & 7        # cloud 1, snow_ice 2, land 4

The L2B files come from this package's own formulas applied to toybox's ``Rrs``
(:doc:`products`: ``oci``, ``ndci``, ``nechad2010``, ``nechad_switching``,
``qaa``), not from a network. They are not validated with water samples.

Two options change the reflectance before the network, both off by default:
``input_correction=True`` applies toybox's empirical correction for HYPSO-2 with
release ``V3.1`` (cross-track pattern and a step above 719 nm), which the bundles
of 2026-12 were tested with; ``adjust="file.csv"`` applies a gain and an offset
per wavelength. ``input_correction`` may be a mapping per satellite, as
``bundle``: ``{hypso2: true}`` corrects HYPSO-2 and leaves HYPSO-1 as it is
(``true`` alone is refused for HYPSO-1). The mask networks see the uncorrected
reflectance. ``settings_effective`` records the value used.

``glint_check`` (off by default; toybox-ac from PR #54) adds the high sun glint
check of hypso-calval after the correction: the normalized sun glint
``glint_lgn`` (sr-1) of Wang and Bailey (2001, doi:10.1364/AO.40.004790, Eq. 2)
from Cox and Munk's (1954, doi:10.1364/JOSA.44.000838) slope distribution, and
the ``toybox_flags`` bit ``glint_high`` where it is at least 0.005 sr-1 (Wang and
Bailey, p. 4791). It is a flag: ``Rrs`` is kept. ``glint_check=True`` uses
toybox's ancillary wind (GMAO MERRA-2, else GEOS-IT), and without one (mode
``onboard``, or the climatology, which has no wind) the highest L_GN any wind in
toybox's training range (0.5-15 m/s) gives. A mapping chooses: ``wind``
(``ancillary``, ``worst`` for no wind at all, or a speed in m s-1) and ``no_wind``
(``worst`` or a speed). ``settings_effective`` records the wind used
(``glint_check``: ``rule``, ``wind_ms``, ``wind_source``). This is not toybox's
``glint_risk`` bit (its training glint cut), which stays.

Masked input
------------

Products are written unmasked. To give a method masked input, pass
``masked=True``: pixels where any flag in ``pixel_flags`` is set (or only the
flags in ``mask_flags``) become NaN in the input the method sees.

.. code-block:: python

   l1c.correct_atmosphere("dps", masked=True, mask_flags=["land", "cloud"])

Tool configuration
------------------

The package does not assume where Polymer, ACOLITE or OC-SMART are installed.
Give their locations in a YAML file, passed as ``config=`` or named by the
``HYPSO_AC_CONFIG`` environment variable. Only the sections for the tools you
use are needed:

.. code-block:: yaml

   polymer:
     python: /path/to/envs/ac/bin/python    # optional; default: this Python
     base_path: /path/to/Polymer
     polymer_path: /path/to/Polymer/polymer
     eoread_path: /path/to/Polymer/eoread
     eotools_path: /path/to/Polymer/eotools
     core_path: /path/to/Polymer/core
     version: v2                            # Polymer build: v1 or v2
     ancillary_source: nasa                 # nasa or era5
     settings:                              # Polymer Params overrides
       bands_corr: [448, 459, 470]

   acolite:
     path: /path/to/acolite
     settings_file: /path/to/settings.txt   # optional, over the sensor defaults
     settings:
       dsf_wave_range: "450,800"

   ocsmart:
     dir: /path/to/OCSMART_Linux_v2.6.3
     python: /path/to/envs/ocsmart/bin/python
     solz_limit: 70.0

   toybox:
     path: /path/to/toybox-ac
     data_path: ~/HYPSO/toybox              # optional: model bundles and ancillary files
     bundle:                                # optional; default TOYBOX_BUNDLES, one per satellite
       hypso2: toybox-hypso2-v31-202612-ssa-aw-haze-brdf  # a satellite left out keeps its default
     glint_check:                           # optional; off when missing (true = these two)
       wind: ancillary                      # ancillary, worst, or a speed in m s-1
       no_wind: worst                       # without an ancillary wind: worst, or a speed

Any key can be overridden for one call, for example
``correct_atmosphere("polymer", settings={"band_cloudmask": 790})``;
``settings`` dictionaries are merged key by key.

ACOLITE downloads its ancillary data (ozone, water vapour, pressure, wind) from
NASA, which needs an Earthdata login: machine ``urs.earthdata.nasa.gov`` in
``~/.netrc``, or ``HYPSO_ACOLITE_EARTHDATA_USERNAME`` and
``HYPSO_ACOLITE_EARTHDATA_PASSWORD`` in the environment. It is never read from
the configuration file. When the data cannot be had, the correction fails;
it does not go on with ACOLITE's defaults. To use the defaults on purpose, set
``ancillary_data: False`` in ``settings``.

Working files
-------------

External tools read files, so the input is written to a working directory
together with the tool's raw output. By default this is a temporary directory
that is removed afterwards. Pass ``work_dir=`` to keep it. With a kept
``work_dir``, ``reuse_output=True`` reads ACOLITE's earlier output instead of
running it again, for example to get L2R after L2W from one run.

Notes per tool
--------------

* **Polymer** reads the per-band spectral response functions from the input
  file. They are added when the input has none (L1B files have none).
* **OC-SMART** reads its paths from ``OCSMART_Input.txt`` in its installation
  directory. The package writes that file for the run and restores it
  afterwards, under the same lock file hypso-processing-pipeline uses, so runs
  on one installation never overlap. Because ``OCSMART.py`` rewrites any ``.``
  in these paths, the working directory's path must not contain a dot.
