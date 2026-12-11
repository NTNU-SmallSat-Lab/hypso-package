# HYPSO Python Package Repo
Processing of the hyperspectral images of the HYPSO-1 and HYPSO-2 satellites, from raw data (L1A) to
atmospherically corrected reflectance (L2A) and products derived from it (L2B).

**Documentation: [ntnu-smallsat-lab.github.io/hypso-package](https://ntnu-smallsat-lab.github.io/hypso-package/)**
(installation, quickstart, product levels, calibration, atmospheric correction, API reference).

This repo contains the Python package `hypso` (see [hypso/README.md](hypso/README.md) for a quick start)
and the calibration coefficient files of HYPSO-1 and HYPSO-2 (`calibration_data/`).
The coefficients are no longer separate packages (deprecated 2026-12): `hypso` holds their catalogs and
downloads the files it needs on first use; a clone uses its own.

## Installation
```
pip install hypso
```
Python 3.10 to 3.14. On Python 3.15 the install fails for now (pyresample and numcodecs have no 3.15 wheels yet);
use `uv venv -p 3.14` or a conda env with `python=3.14`. See `docs/installation.rst`.
From a clone, for development (a git clone, so the version can be read from the tags):
```
git clone https://github.com/NTNU-SmallSat-Lab/hypso-package.git
cd hypso-package
pip install -e hypso
```
Maintainers: a new or changed coefficient file must be uploaded to the sensor's GitHub release
(`hypso-calibration upload`) before users can download it; see `docs/versioning.rst`.
Polymer, ACOLITE and OC-SMART are separate installations; see
[Atmospheric correction](https://ntnu-smallsat-lab.github.io/hypso-package/atmospheric_correction.html).

## Development
`main` takes changes by pull request only. Work in progress on the refactor is logged in
[REFACTOR_PROGRESS.md](REFACTOR_PROGRESS.md); the docs are built from `docs/` (see
[Documentation](https://ntnu-smallsat-lab.github.io/hypso-package/documentation.html)).
