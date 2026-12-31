Installation
============

.. code-block:: bash

   pip install hypso

Python 3.10 to 3.14 with pip. On Python 3.15 ``pip install hypso`` fails for
now: some dependencies (pyresample, and numcodecs through satpy and zarr) have
no wheels for 3.15 yet and do not build from source there
(``AttributeError: module 'builtins' has no attribute 'sentinel'``). Use an
environment with Python 3.14 or older, or take the dependencies from
conda-forge, which builds them for 3.15:

.. code-block:: bash

   uv venv -p 3.14 && uv pip install hypso
   # or
   conda create -n hypso -c conda-forge python=3.14 && conda activate hypso && pip install hypso

hypso does not cap the Python version in its metadata: pip on 3.15 would then
quietly pick an older hypso, which fails the same way. This note goes once the
dependencies publish 3.15 wheels.

The calibration coefficient files are not in the
package: hypso downloads those of the release it uses the first time it
calibrates a capture (about 40 MB per sensor and release, from the
repository's GitHub releases), checks them against its checksum manifest and
keeps them in your cache folder (``~/.cache/hypso`` on Linux; ``HYPSO_CACHE_DIR``
to choose another). The separate packages ``hypso1_calibration`` and
``hypso2_calibration`` are deprecated since 2026-12.

To download them ahead of time, or for a machine without internet:

.. code-block:: bash

   hypso-calibration fetch                         # each sensor's default release, into the cache
   hypso-calibration fetch --all --to /data/hypso-calibration
   export HYPSO_CALIBRATION_DIR=/data/hypso-calibration   # on the offline machine

``hypso-calibration where`` shows where each file is found.

From a clone, for development:

.. code-block:: bash

   git clone https://github.com/NTNU-SmallSat-Lab/hypso-package.git
   cd hypso-package
   pip install -e hypso

Install from a git clone (not a source archive) so the version can be read from
the git tags (:doc:`versioning`). A clone uses its own coefficient files
(``calibration_data/hypso1``, ``calibration_data/hypso2``)
and downloads nothing. An editable install also registers the Satpy
readers for the product files.

Atmospheric correction tools
----------------------------

MACHI, dark pixel subtraction (``dps``) and SREM (``srem``) need nothing more. Polymer, ACOLITE and
OC-SMART are separate installations that the package runs in their own
processes; tell it where they are in a YAML file
(:doc:`atmospheric_correction`).
