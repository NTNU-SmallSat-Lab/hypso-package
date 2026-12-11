"""Versioning (hypso.versioning) and the calibration coefficient manifests
(hypso.calibration.manifest) - see docs/versioning.rst."""
import re

import pytest
from packaging.version import Version

from hypso.calibration import manifest
from hypso.versioning import UNKNOWN_VERSION, package_info, version_from_describe

PACKAGES = ("hypso",)


# --- calibration coefficient manifests ---

@pytest.mark.parametrize("package", manifest.CALIBRATION_SENSORS)
def test_coefficients_match_manifest(package):
    # Fails when a coefficient file changes (or is added/removed) without
    # `python -m hypso.calibration.manifest update` in the same commit - that
    # commit should then be tagged as a new release.
    problems = {k: v for k, v in manifest.check(package).items() if v}
    assert not problems, (f"{package} data/ differs from {manifest.MANIFEST_NAME}: {problems}. "
                          f"Run `python -m hypso.calibration.manifest update {package}` and tag a release.")


def test_manifest_check_detects_changed_file(monkeypatch):
    package = "hypso2"
    listed = manifest.load(package)
    name = sorted(listed)[0]
    monkeypatch.setattr(manifest, "load", lambda p: {**listed, name: "0" * 64})
    assert manifest.check(package)["changed"] == [name]


# --- version derivation ---

@pytest.mark.parametrize("describe, dirty, date, expected", [
    ("v26.02.0-0-gc3c7c8c6", False, None, "26.2.0"),
    ("v26.02.0-0-gc3c7c8c6", True, "20261025", "26.2.0+d20261025"),
    ("v26.02.0-169-gc3c7c8c6", False, None, "26.2.1.dev169+gc3c7c8c6"),
    ("v26.02.0-169-gc3c7c8c6", True, "20261025", "26.2.1.dev169+gc3c7c8c6.d20261025"),
    ("v26.10.2-3-gabcdef12", True, None, "26.10.3.dev3+gabcdef12.dirty"),
    # Pre-release tags: values observed from setuptools_scm (wheels built from
    # a scratch clone tagged v26.10.0a1).
    ("v26.10.0a1-0-gca576f5a", False, None, "26.10.0a1"),
    ("v26.10.0a1-2-gca576f5a", False, None, "26.10.0a2.dev2+gca576f5a"),
    ("v26.10.0rc1-1-gca576f5a", True, "20261026", "26.10.0rc2.dev1+gca576f5a.d20261026"),
])
def test_version_from_describe(describe, dirty, date, expected):
    assert version_from_describe(describe, dirty, date) == expected
    Version(expected)  # valid PEP 440


@pytest.mark.parametrize("package", PACKAGES)
def test_package_info_from_this_checkout(package):
    info = package_info(package)
    assert info["source"] == "git"
    assert re.fullmatch(r"[0-9a-f]{40}", info["git_commit"])
    assert isinstance(info["git_dirty"], bool)
    assert info["version"] != UNKNOWN_VERSION
    Version(info["version"])


def test_packages_share_one_version():
    # One vYY.M.N tag versions all three packages.
    assert len({package_info(p)["version"] for p in PACKAGES}) == 1


def test_hypso_dunder_version():
    import hypso
    assert hypso.__version__ == package_info("hypso")["version"]
