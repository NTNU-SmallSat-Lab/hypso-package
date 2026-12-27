"""HYPSO-2 versioned calibration coefficients (hypso/calibration/catalogs/hypso2/coefficients.yaml,
REFACTOR_PROGRESS.md ×48; the hypso2_calibration package until 2026-12, ×115)."""
from functools import partial
from pathlib import Path

import numpy as np
import pytest

from hypso.calibration.manifest import sha256_file
from hypso.calibration import catalog
from hypso.calibration.store import checkout_dir

get_hypso2_calibration_files = partial(catalog.calibration_files, "hypso2")
resolve_coefficients = partial(catalog.resolve_coefficients, "hypso2")
CATALOG = catalog.load("hypso2")


def _names(files):
    return {k: (Path(str(v)).name if v is not None else None) for k, v in files.items()
            if k not in ("selection", "crop_modes", "calibrated_from_column", "wavelength_scale",
                         "wavelength_scale_status", "capture_type_files_skipped")}


def test_default_is_abs_v31():
    # V3.1, production's default (polymer_v3 c390ca27, ×92): V3 spectral and the in-orbit FWHM table
    files = get_hypso2_calibration_files()
    assert _names(files) == {
        "radiometric": "h2_radiometric_calibration_matrix_full_v31_abs.npz",
        "smile": "smile_correction_matrix_HYPSO-2_full_sobel_v3.npz",
        "destriping": None,
        "spectral": "spectral_array_calibrated_poly_full_v3.npz",
        "spectral_full_frame": "spectral_array_calibrated_poly_full_v3.npz",
        "fwhm": "h2_srf_fwhm_v31.npz",
    }
    assert files["selection"] == {"coeff_type": "abs", "release": "V3.1", "release_id": "cal202610",
                                  "release_date": "2026-10-29", "radiometric": "V3.1/abs",
                                  "smile": "V3", "spectral": "V3", "spectral_full_frame": "V3", "fwhm": "V3.1"}


def test_v31v2spec_and_release_names():
    # for OC-SMART: V3.1 with the pre-V3 band names; production's names work; V3 maps to V3.1
    files = get_hypso2_calibration_files(version="V3.1v2spec")
    assert _names(files)["spectral"] == "spectral_array_calibrated_poly_full_v2.npz"
    assert _names(files)["radiometric"] == "h2_radiometric_calibration_matrix_full_v31_abs.npz"
    assert files["selection"]["fwhm"] == "V3.1"
    assert get_hypso2_calibration_files(version="v31v2spec")["selection"]["release"] == "V3.1v2spec"
    assert get_hypso2_calibration_files(version="v31")["selection"]["release"] == "V3.1"
    with pytest.warns(DeprecationWarning, match="superseded by V3.1"):
        assert get_hypso2_calibration_files(version="V3")["selection"]["release"] == "V3.1"
    assert get_hypso2_calibration_files(version="V2")["selection"]["fwhm"] is None     # sensor profile table


@pytest.mark.parametrize("coeff_type, version, radiometric, smile, spectral", [
    ("moved", "V3.1", "h2_radiometric_calibration_matrix_full_moved_v3.npz",
     "smile_correction_matrix_HYPSO-2_full_sobel_v3.npz", "spectral_array_calibrated_poly_full_v3.npz"),
    ("moved", "V2", "h2_radiometric_calibration_matrix_full_moved_v2.npz",
     "smile_correction_matrix_HYPSO-2_full_v2.npz", "spectral_array_calibrated_poly_full_v2.npz"),
    ("abs", "v2", "h2_radiometric_calibration_matrix_full_v2_abs.npz",
     "smile_correction_matrix_HYPSO-2_full_v2.npz", "spectral_array_calibrated_poly_full_v2.npz"),
    # V1 = the complete lab set (×94): lab gains, lab smile, band centres from the lab smile's row 608
    ("lab", "V1", "h2_radiometric_calibration_matrix_full_v1_lab.npz",
     "smile_correction_matrix_HYPSO-2_full_lab.npz", "h2_spectral_array_lab_smile_row608.npz"),
    ("lab", "V1v2spec", "h2_radiometric_calibration_matrix_full_v1_lab.npz",
     "smile_correction_matrix_HYPSO-2_full_lab.npz", "spectral_array_calibrated_poly_full_v2.npz"),
])
def test_releases(coeff_type, version, radiometric, smile, spectral):
    names = _names(get_hypso2_calibration_files(coeff_type=coeff_type, version=version))
    assert (names["radiometric"], names["smile"], names["spectral"]) == (radiometric, smile, spectral)


def test_mixing_versions():
    with pytest.warns(UserWarning, match="renames integer-wavelength bands"):
        files = get_hypso2_calibration_files(coeff_type="moved", version={"spectral": "V3"})
    names = _names(files)
    assert names["radiometric"] == "h2_radiometric_calibration_matrix_full_moved_v3.npz"
    assert names["spectral"] == "spectral_array_calibrated_poly_full_v3.npz"
    assert files["selection"]["release"] == "custom"
    # V3.1 radiometric with V2 smile, everything else from the default release
    files = get_hypso2_calibration_files(version={"radiometric": "V3.1", "smile": "V2"})
    assert _names(files)["smile"] == "smile_correction_matrix_HYPSO-2_full_v2.npz"
    assert files["selection"]["radiometric"] == "V3.1/abs"


@pytest.mark.parametrize("alias, coeff_type, release", [("adjusted", "abs", "V2"), ("original", "lab", "V1")])
def test_deprecated_names(alias, coeff_type, release):
    with pytest.warns(DeprecationWarning):
        selection = resolve_coefficients(alias)
    assert (selection["coeff_type"], selection["release"]) == (coeff_type, release)


@pytest.mark.parametrize("kwargs", [
    dict(coeff_type="lab", version="V3"),        # lab exists only in V1
    dict(coeff_type="moved", version="V4"),
    dict(version={"destripe": "V3"}),            # unknown correction
])
def test_invalid_selections(kwargs):
    with pytest.raises(ValueError):
        resolve_coefficients(**kwargs)


def test_every_catalog_file_exists():
    data = checkout_dir("hypso2")
    names = [v["file"] for versions in CATALOG["radiometric"].values() for v in versions.values()]
    names += [o["file"] for versions in CATALOG["radiometric"].values() for v in versions.values()
              for o in (v.get("capture_types") or {}).values()]
    names += [v["file"] for kind in ("smile", "spectral") for v in CATALOG[kind].values()]
    missing = [n for n in names if not data.joinpath(n).is_file()]
    assert not missing


# The V2/V1 files are the pre-V3 files renamed, byte for byte: sha256 values
# from the coefficient manifest before the renames. Except V1's smile and
# spectral (×94): the lab delivery's smile (= production polymer_v1 ad8866c7)
# and its row 608 (polymer_v1 2b560445), replacing the V2 smile and the old
# lab centre row (b5eb0724..., now in reference/).
_PRE_V3_SHA256 = {
    ("radiometric", "V2", "moved"): "ceec3db9e1a164c060da2a273e8287c8d70cc1703f044c07068e427bd14d9513",
    ("radiometric", "V2", "abs"): "e022ac744aac9be56301e3d6880606264ecb541e2515f435bc33e2fdf3308a14",
    ("radiometric", "V1", "lab"): "933d83251050d9587f0e71d452511ff63b6a5212e52ecf0a7c90b92063783f29",
    ("smile", "V2", None): "3537f5d2bbc7c1d87e183b88959321802707b2a14ef8c89a38bfe9862d4dd4cd",
    ("spectral", "V2", None): "40627dd626d612c682085545734816e5c4324acb0a17ab3f2848a1ee3306c027",
    ("smile", "V1", None): "46e9aedd54e85c2aa3c08fb6f2fe1bab4f482c7e3d37af9558dcfa138664f587",
    ("spectral", "V1", None): "b372ffdc15ad74774b900218a0c1e0428d816f9ba7815f701d1ceae0f46b70f3",
}


@pytest.mark.parametrize("key, sha", list(_PRE_V3_SHA256.items()))
def test_pre_v3_files_unchanged(key, sha):
    from importlib.resources import files
    kind, version, variant = key
    entry = CATALOG[kind][version][variant] if variant else CATALOG[kind][version]
    assert sha256_file(checkout_dir("hypso2") / entry["file"]) == sha


def test_wide_captures_use_the_wide_v31_abs_matrix():
    # V3.1 abs uses the wide matrix for wide captures, as is (no crop/bin), like V3 did (production 73eb6b8a)
    wide = get_hypso2_calibration_files(capture_type="wide")
    assert _names(wide)["radiometric"] == "h2_radiometric_calibration_matrix_wide_v31_abs.npz"
    assert wide["crop_modes"] == {"radiometric": "as_is"}
    assert wide["selection"]["radiometric_capture_type"] == "wide"
    for capture_type, coeff_type, version in (("nominal", "abs", "V3.1"), ("wide", "moved", "V3.1"),
                                              ("wide", "abs", "V2")):
        files = get_hypso2_calibration_files(capture_type=capture_type, coeff_type=coeff_type, version=version)
        assert "wide" not in _names(files)["radiometric"] and files["crop_modes"] == {}


@pytest.mark.parametrize("coeff_type, version", [("abs", "V3.1"), ("abs", "V3.1v2spec"), ("abs", "V2"),
                                                  ("lab", "V1v2spec")])
def test_wavelength_scale_of_v2_and_later(coeff_type, version):
    """The V2 and V3 spectral calibrations: likely vacuum, not confirmed (user decision 2026-12-26)."""
    files = get_hypso2_calibration_files(coeff_type=coeff_type, version=version)
    assert files["wavelength_scale"] == "vacuum"
    assert files["wavelength_scale_status"].startswith("likely, not confirmed (user decision 2026-12-26)")


def test_wavelength_scale_not_stated():
    """The lab calibration (V1) and HYPSO-1 state no scale yet; a stated one is vacuum or air, with a status."""
    lab = get_hypso2_calibration_files(coeff_type="lab", version="V1")
    assert lab["wavelength_scale"] is None and lab["wavelength_scale_status"] is None
    assert catalog.calibration_files("hypso1", "wide")["wavelength_scale"] is None
    for sensor in ("hypso1", "hypso2"):
        for entry in catalog.load(sensor)["spectral"].values():
            if "wavelength_scale" in entry:
                assert entry["wavelength_scale"] in ("vacuum", "air") and entry["wavelength_scale_status"]


def test_calibrated_from_column():
    # first detector column calibrated on every slit row (zero share of the matrices, 2026-12-13)
    assert get_hypso2_calibration_files()["calibrated_from_column"] == 493
    assert get_hypso2_calibration_files(capture_type="wide")["calibrated_from_column"] == 493   # inherited
    assert get_hypso2_calibration_files(coeff_type="moved")["calibrated_from_column"] == 493
    assert get_hypso2_calibration_files(version="V2")["calibrated_from_column"] == 488
    assert get_hypso2_calibration_files(coeff_type="lab", version="V1")["calibrated_from_column"] == 491
    for version, variant in (("V3.1", "abs"), ("V3.1", "moved"), ("V2", "abs"), ("V2", "moved"), ("V1", "lab")):
        entry = CATALOG["radiometric"][version][variant]
        m = np.load(checkout_dir("hypso2") / entry["file"])
        m = np.asarray(m[m.files[0]], dtype=float)
        slit = m[(m > 0).any(axis=1)]
        full = np.flatnonzero((slit > 0).all(axis=0))
        assert full[0] == entry["calibrated_from_column"], (version, variant)


def test_hypso1_calibrated_from_column():
    # 2026-12-28: HYPSO-1 as HYPSO-2 (first column non-zero on every slit row), and the pre-binned wide V3.1 file's own
    # value: its bands 3 and 4 (401, 404 nm) are 0.71 and 0.75 x the full matrix binned on the same area
    files = partial(catalog.calibration_files, "hypso1")
    cat = catalog.load("hypso1")
    assert files("nominal")["calibrated_from_column"] == 462
    assert files("custom")["calibrated_from_column"] == 462
    assert files("wide")["calibrated_from_column"] == 473
    assert files("moon")["calibrated_from_column"] == 462                                  # inherited
    assert files("wide", version="V2")["calibrated_from_column"] == 468                     # no pre-binned V2 file
    assert files("nominal", coeff_type="lab", version="V1")["calibrated_from_column"] == 465
    for version, variant in (("V3.1", "abs"), ("V2", "abs"), ("V2", "moved"), ("V1", "lab")):
        entry = cat["radiometric"][version][variant]
        m = np.load(checkout_dir("hypso1") / entry["file"])
        m = np.asarray(m[m.files[0]], dtype=float)
        slit = m[(m > 0).any(axis=1)]
        full = np.flatnonzero((slit > 0).all(axis=0))
        assert full[0] == entry["calibrated_from_column"], (version, variant)
    wide = cat["radiometric"]["V3.1"]["abs"]["capture_types"]["wide"]
    w = np.load(checkout_dir("hypso1") / wide["file"])
    w = np.asarray(w[w.files[0]], dtype=float)
    f = np.load(checkout_dir("hypso1") / cat["radiometric"]["V3.1"]["abs"]["file"])
    f = np.asarray(f[f.files[0]], dtype=float)
    a = wide["aoi"]
    binned = f[a["aoi_y"]:a["aoi_y"] + a["row_count"], a["aoi_x"]:a["aoi_x"] + a["column_count"]].reshape(
        a["row_count"], -1, a["bin_factor"]).mean(axis=2)
    ratio = np.median(w[:, 3:7] / binned[:, 3:7], axis=0)
    assert (ratio[:2] < 0.8).all() and (np.abs(ratio[2:] - 1) < 0.01).all(), ratio
    assert wide["calibrated_from_column"] == a["aoi_x"] + 5 * a["bin_factor"]                 # band 5 is the first kept


def test_hypso1_versions_and_names():
    # HYPSO-1 on HYPSO-2's scheme (REFACTOR_PROGRESS.md ×69): V3.1 (default, ×92) / V2 / V1;
    # a variant without a version takes the newest release that has it (moved -> V2, lab -> V1).
    get_hypso1_calibration_files = partial(catalog.calibration_files, "hypso1")
    resolve1 = partial(catalog.resolve_coefficients, "hypso1")
    assert resolve1() == {"coeff_type": "abs", "release": "V3.1", "release_id": "cal202610", "release_date": "2026-10-29",
                          "radiometric": "V3.1/abs", "smile": "V3",
                          "destriping": "V1", "spectral": "V3", "spectral_full_frame": "V2", "fwhm": "V3.1"}
    assert resolve1("moved") == {"coeff_type": "moved", "release": "V2", "release_id": "cal202502", "release_date": "2025-02",
                                 "radiometric": "V2/moved", "smile": "V1",
                                 "destriping": "V1", "spectral": "V2", "spectral_full_frame": "V2", "fwhm": None}
    names = lambda f: {k: (Path(str(v)).name if v else None) for k, v in f.items()
                       if k not in ("crop_modes", "selection", "calibrated_from_column", "wavelength_scale",
                                    "wavelength_scale_status", "capture_type_files_skipped")}
    v31 = get_hypso1_calibration_files("wide")
    assert names(v31)["radiometric"] == "radiometric_calibration_matrix_HYPSO-1_wide_v31.npz"
    assert names(v31)["smile"] == "smile_correction_matrix_HYPSO-1_full_sobel_v3.npz"
    # each pre-made file declares its crop in the catalog (the V1 wide destriping too, since 2026-12-22)
    assert v31["crop_modes"] == {"radiometric": "as_is", "smile": "crop_and_bin", "destriping": "as_is"}
    assert names(get_hypso1_calibration_files("wide", version="v31v2spec"))["spectral"] == \
        "spectral_array_calibrated_poly_full.npz"
    wide = names(get_hypso1_calibration_files("wide", coeff_type="abs", version="V2"))
    assert wide["radiometric"] == "radiometric_calibration_matrix_HYPSO-1_full_v1_adjusted_v11.npz"
    assert wide["smile"] == "smile_correction_matrix_HYPSO-1_wide_v1.npz"
    assert wide["destriping"] == "destriping_matrix_HYPSO-1_wide_v1.npz"
    lab = names(get_hypso1_calibration_files("custom", coeff_type="lab", version="V1"))
    assert lab["radiometric"] == "radiometric_calibration_matrix_HYPSO-1_full_v1.npz" and lab["destriping"] is None
    assert lab["spectral"] == "spectral_calibration_wavelengths_center_row_HYPSO-1.npz"
    moon = names(get_hypso1_calibration_files("moon"))
    assert moon["radiometric"] == "radiometric_calibration_matrix_HYPSO-1_moon.npz"
    with pytest.warns(DeprecationWarning, match="deprecated"):
        assert names(get_hypso1_calibration_files("wide", coeff_type="adjusted")) == wide



@pytest.mark.parametrize("sensor", ["hypso1", "hypso2"])
def test_data_folder_is_organized(sensor):
    # ×93: every file in data/ is in its correction's folder and either selected by the catalog or listed
    # under reference_files; every path the catalog names exists
    data = checkout_dir(sensor)
    entries = catalog.load(sensor)

    def paths(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "file" and isinstance(value, str):
                    yield value
                else:
                    yield from paths(value)
    selected = {p for section in ("radiometric", "smile", "destriping", "spectral", "fwhm", "optional")
                for p in paths(entries.get(section, {}))}
    reference = set(entries.get("reference_files", {}))
    on_disk = {str(p.relative_to(data)) for p in data.rglob("*.npz")}
    assert selected | reference == on_disk
    assert not selected & reference
    assert all(p.split("/")[0] == "reference" for p in reference)
    assert all(p.split("/")[0] in ("radiometric", "smile", "destriping", "spectral", "fwhm", "optional")
               for p in selected)



def test_v1_spectral_is_the_lab_smile_row_608():
    # ×94 (user decision 2026-10-28): V1's band centres are row 608 of the lab smile, the centre row the
    # smile correction resamples onto for the AOC window (aoi_y 62, 1092 rows)
    files = get_hypso2_calibration_files(coeff_type="lab", version="V1")
    with np.load(files["smile"]) as smile, np.load(files["spectral"]) as spectral:
        np.testing.assert_array_equal(spectral[spectral.files[0]], smile[smile.files[0]][62 + 1092 // 2])


REPO = Path(__file__).resolve().parents[1]
RELEASE_SECTIONS = ("Summary", "Files", "Origin", "Changes from the previous release", "Known issues")


@pytest.mark.parametrize("sensor", ["hypso1", "hypso2"])
def test_release_ids(sensor):
    # every release has a unique, dated ID calYYYYMM[letter]; version= may name a release by its ID
    import re
    cat = catalog.load(sensor)
    ids = cat["release_ids"]
    assert set(ids) == set(cat["releases"])
    assert len({v["id"] for v in ids.values()}) == len(ids)
    for name, v in ids.items():
        assert re.fullmatch(r"cal20\d\d(0[1-9]|1[0-2])[b-z]?", v["id"]), v
        assert str(v["date"]).startswith(v["id"][3:7] + "-" + v["id"][7:9]), v
        kind = sorted(cat["radiometric"][cat["releases"][name]["radiometric"]])[0]   # a variant this release has
        by_id = catalog.resolve_coefficients(sensor, kind, version=v["id"].upper())
        assert by_id == catalog.resolve_coefficients(sensor, kind, version=name) and by_id["release_id"] == v["id"]
        assert catalog.release_name(sensor, v["id"]) == name
        assert catalog.release_files(sensor, v["id"]) == catalog.release_files(sensor, name)
    mixed = catalog.resolve_coefficients(sensor, version={"smile": "V1"})
    assert mixed["release"] == "custom" and mixed["release_id"] == "custom"


@pytest.mark.parametrize("sensor", ["hypso1", "hypso2"])
def test_every_release_is_documented(sensor):
    # user rule 2026-12-18: every calibration has a written record of what it is and what changed
    cat = catalog.load(sensor)
    for name, v in cat["release_ids"].items():
        page = REPO / "docs" / v["doc"]
        assert page.is_file(), f"{sensor} {name}: no page {page}"
        text = page.read_text()
        assert text.startswith(v["id"]), page
        for section in RELEASE_SECTIONS:
            assert f"\n{section}\n" in text, f"{page.name}: no section {section!r}"
        for f in catalog.release_files(sensor, name):
            assert f in text, f"{page.name}: does not name {f}"
        index = (REPO / "docs/calibration_releases/index.rst").read_text()
        assert f"{sensor}/{v['id']}" in index


def test_git_blob_ids_match_git(tmp_path):
    # the manifests' git blob IDs are git's own object IDs (git hash-object), so git log --find-object finds them
    import shutil
    import subprocess
    from hypso.calibration.manifest import check, git_blob, load_blobs
    f = tmp_path / "x.bin"
    f.write_bytes(b"hello\n")
    assert git_blob(f) == "ce013625030ba8dba906f756967f9e9ca394464a"
    for sensor in ("hypso1", "hypso2"):
        assert load_blobs(sensor)
        if checkout_dir(sensor) is not None:
            assert not check(sensor)["blobs"]
    folder = checkout_dir("hypso2")
    if shutil.which("git") and folder is not None:
        path = folder / "fwhm/h2_srf_fwhm_v31.npz"
        out = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True).stdout.strip()
        assert out == git_blob(path)


def test_experimental_calibration(tmp_path):
    # a release with some files replaced: its own exp ID, the base recorded, a note required; never taken for a release
    import shutil
    from hypso.calibration import experimental
    base = get_hypso2_calibration_files(version="cal202610")
    smile = tmp_path / "smile_test.npz"
    shutil.copy(get_hypso2_calibration_files(version="V2")["smile"], smile)
    (tmp_path / "exp-newsmile.md").write_text("Why and how.\n")
    spec_file = tmp_path / "exp-newsmile.yaml"
    spec_file.write_text("id: exp-newsmile\nbase: cal202610\nsmile: smile_test.npz\nnote: V3.1 with the V2 smile, a test\n"
                         "doc: exp-newsmile.md\ndate: 2026-12-18\n")
    spec = experimental.load_spec(str(spec_file))
    assert spec["smile"] == smile and spec["base"] == "cal202610"
    selected = {**{k: base[k] for k in ("radiometric", "smile", "destriping", "spectral", "fwhm")},
                "crop_modes": {"smile": "as_is"}, "calibrated_from_column": 493}
    files, sel = experimental.apply(spec, selected, base["selection"])
    assert files["smile"] == smile and files["radiometric"] == base["radiometric"] and "smile" not in files["crop_modes"]
    assert files["calibrated_from_column"] == 493            # radiometric not replaced: kept
    assert sel["release"] == "experimental" and sel["release_id"] == "exp-newsmile" and sel["base_release"] == "cal202610"
    assert sel["smile"] == "experimental (smile_test.npz)" and sel["spectral"] == "V3"
    assert sel["note"] == "V3.1 with the V2 smile, a test" and sel["doc"] == "exp-newsmile.md" and len(sel["doc_sha256"]) == 64
    radio = experimental.load_spec({"id": "exp-r", "base": "V3.1", "radiometric": str(base["radiometric"]),
                                    "note": "radiometric replaced, a test"})
    assert experimental.apply(radio, selected, base["selection"])[0]["calibrated_from_column"] is None
    assert experimental.load_spec("V3.1") is None and experimental.load_spec({"smile": "V2"}) is None
    good = {"id": "exp-x", "base": "cal202610", "smile": str(smile), "note": "a sentence about it"}
    for bad in ({**good, "id": "cal202612"},                 # not exp: would pass as a release
                {k: v for k, v in good.items() if k != "base"},
                {k: v for k, v in good.items() if k != "smile"},   # replaces nothing
                {k: v for k, v in good.items() if k != "note"},    # every calibration says what it is
                {**good, "note": "short"},
                {**good, "colour": 1}):
        with pytest.raises(ValueError):
            experimental.load_spec(bad)
    with pytest.raises(FileNotFoundError):
        experimental.load_spec({**good, "smile": str(tmp_path / "none.npz")})
    with pytest.raises(FileNotFoundError):
        experimental.load_spec({**good, "doc": str(tmp_path / "none.md")})


# Pre-made capture-type files (crop: as_is) cover one detector area, which the catalog declares (`aoi`);
# a capture of another area gets the full-frame file, cropped. Until 2026-12-22 four 2023 HYPSO-1 wide
# captures that start at detector row 0 got the files made for rows 62-1153.
_WIDE = {"aoi_x": 428, "aoi_y": 62, "column_count": 1080, "row_count": 1092, "bin_factor": 9}
_ROW0 = dict(_WIDE, aoi_y=0)


def _capture_type_entries(sensor):
    cat = catalog.load(sensor)
    for kind in ("radiometric", "smile", "destriping"):
        for version, item in (cat.get(kind) or {}).items():
            for entry in (item.values() if kind == "radiometric" else [item]):
                for capture_type, override in (entry.get("capture_types") or {}).items():
                    yield kind, version, capture_type, entry, override


def _matrix(sensor, name):
    m = np.load(checkout_dir(sensor) / name)
    return np.asarray(m[m.files[0]], dtype=float)


@pytest.mark.parametrize("sensor", ["hypso1", "hypso2"])
def test_premade_files_declare_their_area(sensor):
    # every file used as is says which detector area it covers, and has that area's shape
    premade = [e for e in _capture_type_entries(sensor) if e[4].get("crop") == "as_is"]
    assert premade
    for kind, version, capture_type, _, override in premade:
        aoi = override.get("aoi")
        assert aoi is not None and set(aoi) == set(catalog.AOI_KEYS), (kind, version, capture_type)
        assert _matrix(sensor, override["file"]).shape == (aoi["row_count"], aoi["column_count"] // aoi["bin_factor"])


@pytest.mark.parametrize("sensor", ["hypso1", "hypso2"])
def test_premade_radiometric_matrices_are_the_full_ones_at_their_area(sensor):
    # the pre-made wide V3.1 matrices match their full-frame matrix cut at the declared area, and worse
    # one row or column off (the smile and destriping files cannot be placed this way: catalog comments)
    def difference(pre, full, aoi, dy=0, dx=0):
        y, x, b = aoi["aoi_y"] + dy, aoi["aoi_x"] + dx, aoi["bin_factor"]
        cut = full[y:y + aoi["row_count"], x:x + aoi["column_count"]].reshape(aoi["row_count"], -1, b).mean(axis=2)
        ok = np.isfinite(pre) & np.isfinite(cut) & (pre != 0) & (cut != 0)
        return np.median(np.abs(pre[ok] / cut[ok] - 1))

    found = 0
    for kind, version, capture_type, entry, override in _capture_type_entries(sensor):
        if kind != "radiometric" or override.get("crop") != "as_is":
            continue
        found += 1
        pre, full, aoi = _matrix(sensor, override["file"]), _matrix(sensor, entry["file"]), override["aoi"]
        at_area = difference(pre, full, aoi)
        assert at_area < 1e-3, (version, capture_type, at_area)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            assert difference(pre, full, aoi, dy, dx) > 2 * at_area, (version, capture_type, dy, dx)
    assert found


def test_capture_of_another_area_gets_the_full_frame_files():
    h1 = partial(catalog.calibration_files, "hypso1", "wide", fetch=False)
    # the standard wide window, or no area given: the pre-made files, as before
    for aoi in (None, _WIDE):
        files = h1(aoi=aoi)
        assert _names(files)["radiometric"] == "radiometric_calibration_matrix_HYPSO-1_wide_v31.npz"
        assert _names(files)["destriping"] == "destriping_matrix_HYPSO-1_wide_v1.npz"
        assert files["crop_modes"] == {"radiometric": "as_is", "smile": "crop_and_bin", "destriping": "as_is"}
        assert files["capture_type_files_skipped"] == []
        assert files["selection"]["radiometric_capture_type"] == "wide"
    # a wide capture starting at detector row 0: the full V3.1 matrix, cropped; no destriping (no full-frame file)
    files = h1(aoi=_ROW0)
    assert _names(files)["radiometric"] == "radiometric_calibration_matrix_HYPSO-1_full_v31.npz"
    assert _names(files)["destriping"] is None
    assert files["crop_modes"] == {"smile": "crop_and_bin"}
    assert files["capture_type_files_skipped"] == ["radiometric", "destriping"]
    assert "radiometric_capture_type" not in files["selection"]
    # V1: the full-frame lab smile, cropped
    files = h1(coeff_type="lab", version="V1", aoi=_ROW0)
    assert _names(files)["smile"] == "spectral_calibration_matrix_HYPSO-1_full_v1.npz"
    assert files["crop_modes"] == {} and files["capture_type_files_skipped"] == ["smile", "destriping"]
    # another bin factor or column window counts as another area too
    for other in (dict(_WIDE, bin_factor=1, column_count=120), dict(_WIDE, aoi_x=427)):
        assert h1(aoi=other)["capture_type_files_skipped"] == ["radiometric", "destriping"]
    # HYPSO-2: the full V3.1 abs matrix, with its first calibrated column
    files = get_hypso2_calibration_files(capture_type="wide", fetch=False, aoi=_ROW0)
    assert _names(files)["radiometric"] == "h2_radiometric_calibration_matrix_full_v31_abs.npz"
    assert files["crop_modes"] == {} and files["capture_type_files_skipped"] == ["radiometric"]
    assert files["calibrated_from_column"] == 493
