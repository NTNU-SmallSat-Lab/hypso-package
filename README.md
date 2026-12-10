# HYPSO Python Package Repo
Processing of the hyperspectral images of the HYPSO-1 and HYPSO-2 satellites, from raw data (L1A) to
atmospherically corrected reflectance (L2A) and products derived from it (L2B).

**Documentation: [ntnu-smallsat-lab.github.io/hypso-package](https://ntnu-smallsat-lab.github.io/hypso-package/)**
(installation, quickstart, product levels, calibration, atmospheric correction, API reference).

This repo contains the code for three separate Python packages:
- HYPSO package: `hypso` (see [hypso/README.md](hypso/README.md) for a quick start)
- HYPSO-1 calibration files: `hypso1_calibration`
- HYPSO-2 calibration files: `hypso2_calibration`

## Installation
```
pip install hypso
```
From a clone, for development (a git clone, so the version can be read from the tags):
```
git clone https://github.com/NTNU-SmallSat-Lab/hypso-package.git
cd hypso-package
pip install -e hypso -e hypso1_calibration -e hypso2_calibration
```
Polymer, ACOLITE and OC-SMART are separate installations; see
[Atmospheric correction](https://ntnu-smallsat-lab.github.io/hypso-package/atmospheric_correction.html).

## Development
`main` takes changes by pull request only. Work in progress on the refactor is logged in
[REFACTOR_PROGRESS.md](REFACTOR_PROGRESS.md); the docs are built from `docs/` (see
[Documentation](https://ntnu-smallsat-lab.github.io/hypso-package/documentation.html)).
