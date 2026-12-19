Calibration releases
====================

One page per calibration release: what it contains, where it came from, what changed from the
previous release, and its known issues. **Every release has one**: a release ID in a catalog's
``release_ids`` names its page (``doc``), and ``tests/test_coefficients.py`` fails if the page is
missing, lacks a section, or does not name every file the release reads. A new release starts from
:doc:`template`. Experimental calibrations (:mod:`hypso.calibration.experimental`) must carry at
least a ``note`` and may name a longer ``doc``; both go into the product's provenance.

========================  ======================  ==========  ==========================================
ID                        Catalog name            Date        In short
========================  ======================  ==========  ==========================================
:doc:`hypso2/cal202610`   HYPSO-2 V3.1 (default)  2026-10-29  V3 abs x0.963, V3 smile and spectral, FWHM
:doc:`hypso2/cal202610b`  HYPSO-2 V3.1v2spec      2026-10-29  V3.1 with V2 band names (OC-SMART)
:doc:`hypso2/cal202611`   HYPSO-2 V1v2spec        2026-11-04  Lab calibration with V2 band names
:doc:`hypso2/cal202502`   HYPSO-2 V2              2025-02     moved/abs, V2 smile and spectral
:doc:`hypso2/cal202408`   HYPSO-2 V1              2024-08     Laboratory calibration
:doc:`hypso1/cal202610`   HYPSO-1 V3.1 (default)  2026-10-29  V3 x0.972, V3 smile and spectral, FWHM
:doc:`hypso1/cal202610b`  HYPSO-1 V3.1v2spec      2026-10-29  V3.1 with V2 band names (OC-SMART)
:doc:`hypso1/cal202502`   HYPSO-1 V2              2025-02     moved/abs (date assumed)
:doc:`hypso1/cal202309`   HYPSO-1 V1              2023-09     Calibration team's v1
========================  ======================  ==========  ==========================================

.. toctree::
   :maxdepth: 1
   :hidden:

   hypso2/cal202610
   hypso2/cal202610b
   hypso2/cal202611
   hypso2/cal202502
   hypso2/cal202408
   hypso1/cal202610
   hypso1/cal202610b
   hypso1/cal202502
   hypso1/cal202309
   template
