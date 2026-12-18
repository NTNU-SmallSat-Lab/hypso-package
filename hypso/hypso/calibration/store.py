"""Where the calibration coefficient files are: found locally, or downloaded once and cached.

The catalogs (``catalogs/<sensor>/coefficients.yaml``) and the SHA-256 manifests
(``catalogs/<sensor>/coefficients_manifest.yaml``) ship with hypso. The coefficient
files themselves (about 40 MB per calibration release) do not: they are found in
this order:

1. ``$HYPSO_CALIBRATION_DIR/<sensor>/<path>``, when that variable is set (a folder
   made by ``hypso-calibration fetch --to DIR``, for example on a machine
   without internet);
2. the git checkout's data folder, ``<repo>/calibration_data/<sensor>``
   (development and hypso-prod, which install from git checkouts: no download);
3. the user cache, :func:`cache_dir` (``$HYPSO_CACHE_DIR`` or the platform's cache
   folder, ``~/.cache/hypso`` on Linux);
4. a download from the repository's GitHub release ``calibration-<sensor>`` (one
   release per sensor, every file of every calibration release as an asset), checked
   against the manifest, then kept in the cache.

A file found in 1, 3 or 4 must match the manifest's SHA-256. The checkout's files (2)
are the manifest's source and are checked by the tests, not here.

    hypso-calibration fetch [--sensor hypso2] [--release V3.1] [--to DIR]
"""
from __future__ import annotations

import hashlib
import logging
import os
import sys
import tempfile
import urllib.request
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

SENSORS = ("hypso1", "hypso2")
#: GitHub release download URL of a coefficient file: {sensor}, {name} (the file's name, no folders).
DOWNLOAD_URL = os.environ.get(
    "HYPSO_CALIBRATION_URL",
    "https://github.com/NTNU-SmallSat-Lab/hypso-package/releases/download/calibration-{sensor}/{name}")
RELEASE_TAG = "calibration-{sensor}"


class CalibrationFileError(OSError):
    """A coefficient file could not be found or downloaded, or its checksum does not match the manifest."""


def sha256_file(path) -> str:
    """SHA-256 hex digest of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob(path) -> str:
    """Git's object ID of a file's content (what ``git hash-object`` prints): the same for the file in any
    clone, install or download, and ``git log --find-object=<id>`` in hypso-package gives the commits that
    added or changed it. Needs no git to compute."""
    p = Path(path)
    h = hashlib.sha1(f"blob {p.stat().st_size}\0".encode())
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def catalog_dir(sensor: str):
    """The folder (an importlib resource) with a sensor's coefficients.yaml and manifest."""
    if sensor not in SENSORS:
        raise ValueError(f"Unknown sensor {sensor!r}. Known: {list(SENSORS)}")
    return files("hypso.calibration").joinpath("catalogs", sensor)


@lru_cache(maxsize=None)
def manifest(sensor: str) -> dict:
    """``{path under data/: sha256}`` of every coefficient file of a sensor."""
    return yaml.safe_load(catalog_dir(sensor).joinpath("coefficients_manifest.yaml").read_text())["files"]


def checkout_dir(sensor: str) -> Path | None:
    """The git checkout's data folder for a sensor (``calibration_data/<sensor>``), when hypso is imported
    from a checkout."""
    repo = Path(__file__).resolve().parents[3]
    folder = repo / "calibration_data" / sensor
    return folder if folder.is_dir() else None


def cache_dir() -> Path:
    """Where downloaded coefficient files are kept: ``$HYPSO_CACHE_DIR/calibration`` or the platform's cache."""
    if os.environ.get("HYPSO_CACHE_DIR"):
        return Path(os.environ["HYPSO_CACHE_DIR"]).expanduser() / "calibration"
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "hypso" / "calibration"


def _expected(sensor: str, name: str) -> str:
    try:
        return manifest(sensor)[name]
    except KeyError:
        raise CalibrationFileError(f"{sensor}: {name} is not in the coefficient manifest") from None


@lru_cache(maxsize=256)
def _sha256_once(path: Path, size: int, mtime: float) -> str:
    return sha256_file(path)


def _checked(path: Path, sensor: str, name: str) -> Path:
    stat = path.stat()
    if _sha256_once(path, stat.st_size, stat.st_mtime) != _expected(sensor, name):
        raise CalibrationFileError(f"{path}: the checksum does not match the {sensor} manifest for {name}. "
                                   "Delete the file to download it again.")
    return path


def download(sensor: str, name: str, target: Path) -> Path:
    """Download one coefficient file to ``target``, checked against the manifest (written atomically)."""
    expected = _expected(sensor, name)
    url = DOWNLOAD_URL.format(sensor=sensor, name=Path(name).name)
    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("downloading %s calibration file %s", sensor, name)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.")
    try:
        digest = hashlib.sha256()
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as response:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected:
            raise CalibrationFileError(f"{url}: the checksum does not match the {sensor} manifest for {name}")
        os.replace(tmp, target)
    except CalibrationFileError:
        raise
    except OSError as error:
        raise CalibrationFileError(
            f"Could not download the {sensor} calibration file {name} from {url}: {error}. Without internet, "
            "copy a folder made by `hypso-calibration fetch --to DIR` and set HYPSO_CALIBRATION_DIR=DIR.") from error
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return target


def locate(sensor: str, name: str, fetch: bool = True) -> Path:
    """The local path of a coefficient file (``name``: its path under data/, as in the catalog), downloaded
    into the cache if it is nowhere else and ``fetch``."""
    if os.environ.get("HYPSO_CALIBRATION_DIR"):
        path = Path(os.environ["HYPSO_CALIBRATION_DIR"]).expanduser() / sensor / name
        if path.is_file():
            return _checked(path, sensor, name)
    checkout = checkout_dir(sensor)
    if checkout is not None and (checkout / name).is_file():
        return checkout / name
    path = cache_dir() / sensor / name
    if path.is_file():
        return _checked(path, sensor, name)
    if not fetch:
        raise CalibrationFileError(f"{sensor}: {name} is not available locally")
    return download(sensor, name, path)
