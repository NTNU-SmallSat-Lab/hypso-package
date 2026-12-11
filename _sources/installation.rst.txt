Installation
============

.. code-block:: bash

   pip install hypso

Python 3.10 or newer. The calibration coefficient files are not in the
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

Dark pixel subtraction (``dps``) needs nothing more. Polymer, ACOLITE and
OC-SMART are separate installations that the package runs in their own
processes; tell it where they are in a YAML file
(:doc:`atmospheric_correction`).
