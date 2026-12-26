"""Coefficient files found or downloaded (hypso.calibration.store, REFACTOR_PROGRESS.md TODO 4y)."""
import hashlib
import shutil

import pytest

from hypso.calibration import catalog, cli, store

NAME = "fwhm/h2_srf_fwhm_v31.npz"


@pytest.fixture
def no_checkout(monkeypatch, tmp_path):
    """As a pip install: no checkout data, an empty cache, downloads served from a local folder."""
    served = tmp_path / "served"
    served.mkdir()
    for name in store.manifest("hypso2"):
        if name.startswith(("fwhm/", "spectral/", "optional/")):
            shutil.copyfile(store.checkout_dir("hypso2") / name, served / name.split("/")[-1])
    monkeypatch.setattr(store, "checkout_dir", lambda sensor: None)
    monkeypatch.setenv("HYPSO_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("HYPSO_CALIBRATION_DIR", raising=False)
    monkeypatch.setattr(store, "DOWNLOAD_URL", served.as_uri() + "/{name}")
    return served


def test_the_checkout_is_used_without_download():
    assert store.locate("hypso2", NAME) == store.checkout_dir("hypso2") / NAME


def test_download_into_the_cache_then_reuse(no_checkout, tmp_path):
    path = store.locate("hypso2", NAME)
    assert path == tmp_path / "cache" / "calibration" / "hypso2" / NAME
    assert hashlib.sha256(path.read_bytes()).hexdigest() == store.manifest("hypso2")[NAME]
    (no_checkout / "h2_srf_fwhm_v31.npz").unlink()               # no second download
    assert store.locate("hypso2", NAME) == path


def test_a_wrong_download_is_refused_and_not_kept(no_checkout, tmp_path):
    (no_checkout / "h2_srf_fwhm_v31.npz").write_bytes(b"not the file")
    with pytest.raises(store.CalibrationFileError, match="checksum"):
        store.locate("hypso2", NAME)
    assert not list((tmp_path / "cache").rglob("*.npz"))


def test_no_internet_says_what_to_do(no_checkout, monkeypatch):
    monkeypatch.setattr(store, "DOWNLOAD_URL", "http://127.0.0.1:9/{name}")
    with pytest.raises(store.CalibrationFileError, match="HYPSO_CALIBRATION_DIR"):
        store.locate("hypso2", NAME)


def test_fetch_to_a_folder_for_offline_use(no_checkout, tmp_path, monkeypatch):
    names = [n for n in store.manifest("hypso2") if n.startswith(("fwhm/", "spectral/"))]
    monkeypatch.setattr(cli, "_files", lambda sensor, release, every: names)
    assert cli.fetch(["hypso2"], to=tmp_path / "offline") == 0
    monkeypatch.setenv("HYPSO_CALIBRATION_DIR", str(tmp_path / "offline"))
    monkeypatch.setattr(store, "DOWNLOAD_URL", "http://127.0.0.1:9/{name}")
    assert store.locate("hypso2", NAME) == tmp_path / "offline" / "hypso2" / NAME


def test_release_files_cover_the_selection():
    for sensor in store.SENSORS:
        for release in catalog.load(sensor)["releases"]:
            listed = set(catalog.release_files(sensor, release))
            assert listed <= set(store.manifest(sensor))
            entries = catalog.load(sensor)
            variants = entries["radiometric"][entries["releases"][release]["radiometric"]]
            for capture_type in (None, "nominal", "wide", "moon"):
                for coeff_type in variants:
                    chosen = catalog.calibration_files(sensor, capture_type, coeff_type, release, fetch=False)
                    used = {str(p.relative_to(store.checkout_dir(sensor))) for k, p in chosen.items()
                            if k not in ("selection", "crop_modes", "calibrated_from_column", "wavelength_scale",
                                         "wavelength_scale_status", "capture_type_files_skipped")
                            and p is not None}
                    assert used <= listed, (sensor, release, capture_type, coeff_type)


def test_file_names_are_unique_per_sensor():
    # the GitHub release holds the files without their folders
    for sensor in store.SENSORS:
        names = [n.split("/")[-1] for n in store.manifest(sensor)]
        assert len(names) == len(set(names))

