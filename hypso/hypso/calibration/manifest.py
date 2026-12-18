"""SHA-256 manifest of each sensor's coefficient files.

Each sensor's catalog folder (``hypso/calibration/catalogs/<sensor>/``) holds
``coefficients_manifest.yaml``: the checksum of every file in the git
checkout's ``calibration_data/<sensor>`` (the paths in it, as the catalog
names them). hypso checks downloaded and cached
files against it (:mod:`hypso.calibration.store`), and tests/test_versioning.py
fails when a checkout file no longer matches, so coefficients cannot change
without the manifest changing in the same commit - and that commit is the one
to tag as a new release. A new or changed file must also be uploaded to the
sensor's GitHub release (``hypso-calibration upload``) before users can
download it.

The same sha256_file() is what product provenance records per loaded
coefficient file, so a product's coefficients can be matched to a manifest.

    python -m hypso.calibration.manifest check  [sensor ...]
    python -m hypso.calibration.manifest update [sensor ...]
"""
import sys
from pathlib import Path

import yaml

from hypso.calibration.store import SENSORS, catalog_dir, checkout_dir, git_blob, sha256_file

MANIFEST_NAME = "coefficients_manifest.yaml"
#: Kept for old callers: the sensors whose catalogs hypso holds.
CALIBRATION_SENSORS = SENSORS

_HEADER = """\
# SHA-256 and git blob ID (git hash-object; its commits: git log
# --find-object=<id>) of every coefficient file of {sensor} (paths under the
# checkout's calibration_data/{sensor}/), maintained by
#   python -m hypso.calibration.manifest update {sensor}
# hypso checks downloaded files against it; tests/test_versioning.py fails if a
# file changes without this manifest changing too. Commit the updated manifest
# together with the coefficient change, upload new files with
# `hypso-calibration upload {sensor}`, and tag a release (vYY.M.N) - see
# docs/versioning.rst.
"""

__all__ = ["sha256_file", "git_blob", "compute", "compute_blobs", "manifest_path", "load", "load_blobs", "write",
           "check", "main"]


def _data_dir(sensor: str) -> Path:
    folder = checkout_dir(sensor)
    if folder is None:
        raise FileNotFoundError(f"{sensor}: no git checkout data folder (the manifest is made from a checkout)")
    return folder


def _files(sensor: str):
    root = _data_dir(sensor)
    return root, [p for p in sorted(root.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]


def compute(sensor: str) -> dict:
    """{path under calibration_data/<sensor>/ (posix): sha256} of the checkout's files."""
    root, paths = _files(sensor)
    return {p.relative_to(root).as_posix(): sha256_file(p) for p in paths}


def compute_blobs(sensor: str) -> dict:
    """{path under calibration_data/<sensor>/ (posix): git blob ID} of the checkout's files."""
    root, paths = _files(sensor)
    return {p.relative_to(root).as_posix(): git_blob(p) for p in paths}


def manifest_path(sensor: str) -> Path:
    """Path of a sensor's checksum manifest."""
    return Path(str(catalog_dir(sensor).joinpath(MANIFEST_NAME)))


def load(sensor: str) -> dict:
    """The manifest's ``{path: sha256}``."""
    return yaml.safe_load(manifest_path(sensor).read_text())["files"]


def load_blobs(sensor: str) -> dict:
    """The manifest's ``{path: git blob ID}``."""
    return yaml.safe_load(manifest_path(sensor).read_text()).get("git_blobs") or {}


def write(sensor: str) -> Path:
    """Recompute the checksums from the checkout and write the sensor's manifest."""
    path = manifest_path(sensor)
    body = yaml.safe_dump({"sensor": sensor, "files": compute(sensor), "git_blobs": compute_blobs(sensor)},
                          sort_keys=True)
    path.write_text(_HEADER.format(sensor=sensor) + body)
    return path


def check(sensor: str) -> dict:
    """{"missing": [...], "unlisted": [...], "changed": [...], "blobs": [...]} - all
    empty when the checkout's files match the manifest (blobs: git blob IDs missing or wrong)."""
    listed, actual = load(sensor), compute(sensor)
    blobs, actual_blobs = load_blobs(sensor), compute_blobs(sensor)
    return {
        "blobs": sorted(k for k in actual_blobs if blobs.get(k) != actual_blobs[k]),
        "missing": sorted(set(listed) - set(actual)),
        "unlisted": sorted(set(actual) - set(listed)),
        "changed": sorted(k for k in set(listed) & set(actual) if listed[k] != actual[k]),
    }


def main(argv) -> int:
    """Command line: ``check`` or ``update`` the given (default: all) sensors."""
    if not argv or argv[0] not in ("check", "update"):
        print(__doc__)
        return 2
    sensors = argv[1:] or SENSORS
    status = 0
    for sensor in sensors:
        if argv[0] == "update":
            print(f"wrote {write(sensor)}")
            continue
        problems = {k: v for k, v in check(sensor).items() if v}
        print(f"{sensor}: {'OK' if not problems else problems}")
        status |= bool(problems)
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
