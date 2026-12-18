calYYYYMM (HYPSO-N name)
========================

Copy to ``docs/calibration_releases/hypsoN/calYYYYMM.rst``, fill in every section, and add
``{id: calYYYYMM, date: ..., note: ..., doc: calibration_releases/hypsoN/calYYYYMM.rst}`` to the
catalog's ``release_ids``. The test requires the five sections below and every file name the release
reads. (The pages of existing releases were written with a helper; a new page may be written by hand.)

:Release ID: ``calYYYYMM``
:Catalog name: ``...``
:Date: YYYY-MM-DD
:Selects: radiometric ..., smile ..., spectral ..., fwhm ...

Summary
-------

One paragraph: what the release is and what it is for.

Files
-----

Every file the release reads, with the start of its sha256 and git blob ID from the manifest.

Origin
------

Who made it, from which measurements and code (repository, branch, commit, scripts), and when.

Changes from the previous release
---------------------------------

Per correction: what changed, by how much (measured on the files), and what that does to products
(levels, band names, spectral shape).

Known issues
------------

Everything known to be wrong or untested, with references. Update this section when an issue is found later.

Used by
-------

Which products or tools use it, and since when.
