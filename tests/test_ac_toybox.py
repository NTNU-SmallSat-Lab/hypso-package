"""correct_atmosphere("toybox"): the adapter with a stand-in toybox package (no model, no network)."""
import sys
import textwrap
from pathlib import Path

import netCDF4
import numpy as np
import pytest

import hypso
from hypso.ac.adapters.base import ACRunError
from hypso.io.product import band_label
from hypso.processing import atmospheric

STUB = {
    "__init__.py": """
        import os
        def data_root(): return os.environ["TOYBOX_DATA"]
        """,
    "bundle.py": """
        import os
        class Bundle:
            def __init__(self, path):
                self.id = os.path.basename(path)
                self.manifest = {"files": {"model.npz": "abc"}}
        """,
    "readers.py": """
        import netCDF4
        class Scene(tuple):                       # the shape, and toybox's Scene.geometry for the glint check
            geometry = None
        def read_hypso_l1c(path, bundle):
            with netCDF4.Dataset(path) as f:
                return Scene(f["latitude"].shape)
        def ancillary_for(scene, offline=False):
            if offline: raise RuntimeError("no ancillary files")
            return {"ozone_du": 300.0}
        """,
    "masks.py": """
        import os, numpy as np
        class MaskNet:
            def __init__(self, path): self.id = os.path.basename(path)
        def find_masks(scene, bundle, nets):
            return {"networks": {n.id.split("-")[1]: n.id for n in nets}, "limits": {}}
        """,
    "glint.py": """
        import numpy as np, netCDF4
        def glint_check(geometry, wind="ancillary", no_wind="worst", ancillary=None, max_lgn=0.005):
            w = (ancillary or {}).get("wind")
            use = wind if wind != "ancillary" or w is None else None
            use = no_wind if use == "ancillary" else use
            rule, speed = ("ancillary", float(w)) if use is None else ("worst", float("nan")) if use == "worst" else ("fixed", float(use))
            return {"rule": rule, "wind_ms": speed, "wind_source": "stub " + rule, "max_lgn": max_lgn}
        def append_to_l2(path, result):
            with netCDF4.Dataset(path, "a") as f:
                lgn = np.full(f["ood_flag"].shape, 0.001, "f4"); lgn[0, 2] = 0.02; lgn[1, 0] = np.nan
                v = f.createVariable("glint_lgn", "f4", ("y", "x"), fill_value=np.float32(np.nan)); v[:] = lgn
                v.max_lgn, v.wind_source, v.references = result["max_lgn"], result["wind_source"], "doi:10.1364/AO.40.004790"
        """,
    "run.py": """
        import os, numpy as np, netCDF4
        def correct_scene(scene, bundle, mode, ancillary):
            return {"Rrs": True, "ancillary": {"mode": mode, **(ancillary or {})}}
        def add_nadir(scene, bundle, out): out["nadir"] = True
        def write_l2(path, scene, bundle, out, masks=None):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with netCDF4.Dataset(path, "w") as n:
                for k, v in zip(("y", "x", "band"), (*scene, 2)): n.createDimension(k, v)
                n.createVariable("wavelength", "f4", ("band",))[:] = WAVELENGTHS
                for k, v in (("Rrs", 0.01), ("Rrs_sigma_aleatoric", 0.001), ("Rrs_sigma_epistemic", 0.002)):
                    n.createVariable(k, "f4", ("y", "x", "band"))[:] = v
                for k in ("aot550", "aot550_log10_sigma_aleatoric", "aot550_log10_sigma_epistemic"):
                    n.createVariable(k, "f4", ("y", "x"))[:] = 0.1
                flag = np.zeros(scene, "u1"); flag[0, 0], flag[0, 1] = 255, 64
                n.createVariable("ood_flag", "u1", ("y", "x"), fill_value=np.uint8(255))[:] = flag
                if "nadir" in out:
                    n.createVariable("Rrs_nadir", "f4", ("y", "x", "band"))[:] = 0.009
                    n.createVariable("nadir_chl", "f4", ("y", "x"))[:] = 1.0
                if masks:
                    v = n.createVariable("mask_flags", "i2", ("y", "x")); v[:] = 4
                    v.setncatts(dict(flag_masks=np.array([1, 2, 4], "i2"), flag_meanings="cloud snow_ice land", hide_by_default="cloud snow_ice land", networks=str(masks["networks"]), limits="", comment=""))
                    v = n.createVariable("surface_class", "u1", ("y", "x"), fill_value=np.uint8(255)); v[:] = 0
                    v.setncatts(dict(flag_values=np.arange(3, dtype="u1"), flag_meanings="land water complex_water"))
                    v = n.createVariable("probability_land", "f4", ("y", "x")); v[:] = 0.95; v.long_name = "probability of land"
        """}


@pytest.fixture
def stub(tmp_path, l1c):
    wavelengths = l1c.tree.dataset["radiation_wavelength"].values[[40, 60]]
    package = tmp_path / "install" / "toybox"
    package.mkdir(parents=True)
    for name, text in STUB.items():
        (package / name).write_text(textwrap.dedent(text).replace("WAVELENGTHS", repr([float(x) for x in wavelengths])))
    for name in (*atmospheric.TOYBOX_BUNDLES.values(), *atmospheric.TOYBOX_MASKS):
        (tmp_path / "data" / "bundles" / name).mkdir(parents=True)
    return {"toybox": {"path": str(tmp_path / "install"), "data_path": str(tmp_path / "data")}}


def test_toybox_product(stub, l1c, tmp_path):
    l2a = l1c.correct_atmosphere("toybox", config=stub)
    root = l2a.tree.dataset
    rrs = root["Rrs"].values
    assert np.flatnonzero(np.isfinite(rrs).any((0, 1))).tolist() == [40, 60]
    flags = root["toybox_flags"]
    assert flags.values[0, :3].tolist() == [128, 64, 0] and "aot_out_of_range" in flags.attrs["flag_meanings"]
    assert root.attrs["ac_tool"] == "toybox" and root.attrs["ac_version"] == atmospheric.TOYBOX_BUNDLE
    assert "aot550" in root and not any(n.startswith("Rrs_sigma") for n in root.data_vars)
    (tmp_path / "out").mkdir()
    l2a.write(out_dir=tmp_path / "out")
    names = sorted(p.name for p in (tmp_path / "out").iterdir())
    assert any(".L2A.RRS.toybox" in n for n in names) and any(".L2A.AUX.toybox" in n for n in names)


def test_toybox_masks(stub, l1c, tmp_path):
    """Flags and classes in the L2A, probabilities in the L2A.AUX, Rrs untouched; masks=False leaves them out."""
    l2a = l1c.correct_atmosphere("toybox", config=stub)
    root = l2a.tree.dataset
    assert (root["toybox_masks"].values == 4).all() and root["toybox_masks"].attrs["hide_by_default"] == "cloud snow_ice land"
    assert np.isfinite(root["Rrs"].values[..., 40]).all()
    l2a.write(out_dir=tmp_path)
    with netCDF4.Dataset(next(tmp_path.glob("*.L2A.RRS.toybox*"))) as f:
        assert {"toybox_masks", "toybox_surface_class"} <= set(f.variables) and "probability_land" not in f.variables
        assert all(m in f["toybox_masks"].networks for m in atmospheric.TOYBOX_MASKS)
    with netCDF4.Dataset(next(tmp_path.glob("*.L2A.AUX.toybox*"))) as f:
        assert "probability_land" in f.variables
        nadir = [n for n in f.variables if n.startswith("Rrs_nadir_")]
        assert len(nadir) == 2 and np.allclose(f[nadir[0]][:], 0.009, rtol=1e-2) and "nadir_chl" in f.variables
    plain = l1c.correct_atmosphere("toybox", config=stub, masks=False, nadir=False).tree
    assert "toybox_masks" not in plain.dataset
    assert not any("nadir" in n for group in plain.subtree for n in group.data_vars)
    one = l1c.correct_atmosphere("toybox", config=stub, masks=[atmospheric.TOYBOX_MASKS[1]]).tree.dataset
    assert atmospheric.TOYBOX_MASKS[0] not in one["toybox_masks"].attrs["networks"]
    with pytest.raises(ACRunError, match="no toybox mask bundle"):
        l1c.correct_atmosphere("toybox", config=stub, masks="other")


def test_toybox_bundle_per_satellite(stub, tmp_path):
    """The default bundle follows the satellite; one bundle or a mapping from the configuration; HYPSO-1 has no
    input_correction (it is HYPSO-2's)."""
    from types import SimpleNamespace
    h1, h2 = (SimpleNamespace(attrs={"sat_id": s}) for s in ("HYPSO-1", "HYPSO-2"))
    assert atmospheric._toybox_bundle(h1) == atmospheric.TOYBOX_BUNDLES["hypso1"] != atmospheric._toybox_bundle(h2)
    assert atmospheric._toybox_bundle(h2) == atmospheric.TOYBOX_BUNDLE
    assert atmospheric._toybox_rrs_geometry("nadir: trained with ...") == "nadir view, scene sun"
    assert atmospheric._toybox_rrs_geometry(None) == atmospheric._toybox_rrs_geometry("lambertian: ...") == "observed"
    assert atmospheric._toybox_bundle(h1, "/some/bundle") == "/some/bundle"
    assert atmospheric._toybox_bundle(h1, {"HYPSO-1": "a", "hypso2": "b"}) == "a"
    assert atmospheric._toybox_bundle(h1, {"hypso2": "b"}) == atmospheric.TOYBOX_BUNDLES["hypso1"]
    with pytest.raises(ValueError, match="no toybox bundle for 'HYPSO-3'"):
        atmospheric._toybox_bundle(SimpleNamespace(attrs={"sat_id": "HYPSO-3"}))
    with pytest.raises(ValueError, match="input_correction"):
        atmospheric._toybox(h1, False, None, tmp_path, config=stub, input_correction=True)
    ic = atmospheric._toybox_input_correction
    assert ic(h2, True) and not ic(h2, None) and not ic(h2, False) and not ic(h1, False)
    assert ic(h2, {"hypso2": True}) and ic(h2, {"HYPSO-2": True}) and not ic(h1, {"hypso2": True})
    assert not ic(h2, {"hypso1": False})
    with pytest.raises(ValueError, match="input_correction"):
        ic(h1, {"hypso1": True})


def test_toybox_masks_transfer(tmp_path):
    """The mask networks' transfer note (HYPSO-2 networks on HYPSO-1) goes with toybox_masks; absent, nothing."""
    for transfer in ("hypso2 V3.1 networks on hypso1 V3.1", None):
        path = tmp_path / f"m{transfer is None}.nc"
        with netCDF4.Dataset(path, "w") as n:
            n.createDimension("y", 1)
            v = n.createVariable("mask_flags", "i2", ("y",))
            v[:] = 4
            v.setncatts(dict(flag_masks=np.array([4], "i2"), flag_meanings="land", hide_by_default="land", networks="{}",
                             limits="{}", comment="", **({"transfer": transfer} if transfer else {})))
        variables, aux = {}, {}
        with netCDF4.Dataset(path) as f:
            atmospheric._toybox_masks(f, variables, aux)
        assert variables["toybox_masks"][1].get("transfer") == transfer


def test_toybox_products():
    """The package's formulas on toybox's Rrs, the muddy-water mask, and formulas left out when bands are missing."""
    wavelengths = np.array([410.0, 443, 490, 510, 555, 560, 620, 665, 670, 705, 740])
    rrs = np.full((1, 2, len(wavelengths)), 0.004)
    rrs[0, 1, 7:] = 0.03
    products, muddy = atmospheric._toybox_products(rrs, wavelengths)
    assert {"chlor_a", "ndci", "spm_nechad2010_665", "spm_nechad_665_740", "a_443", "bbp_560", "Kd_490"} <= set(products)
    assert muddy.tolist() == [[False, True]] and all(v.dtype == np.float32 for v, _ in products.values())
    products, muddy = atmospheric._toybox_products(rrs[..., :2], wavelengths[:2])
    assert products == {} and not muddy.any()


def test_toybox_uncertainty(stub, l1c, tmp_path):
    """unc_Rrs_<band> next to Rrs_<band>, under the band's own name; not a spectral band for SNAP or for hypso.open."""
    l1c.correct_atmosphere("toybox", config=stub).write(out_dir=tmp_path)
    labels = [band_label(l1c.tree.dataset["wavelength"].values[i]) for i in (40, 60)]
    with netCDF4.Dataset(next(tmp_path.glob("*.L2A.RRS.toybox*"))) as f:
        assert [n for n in f.variables if n.startswith("unc_")] == [f"unc_Rrs_{w}" for w in labels]
        for w in labels:
            var, band = f[f"unc_Rrs_{w}"], f[f"Rrs_{w}"]
            np.testing.assert_allclose(var[:], np.hypot(0.001, 0.002), rtol=2 ** -7)
            assert band.ancillary_variables == var.name and var.units == band.units == "sr-1"
            assert var.standard_name == f"{band.standard_name} standard_error"
            assert not {"band", "radiation_wavelength"} & set(var.ncattrs())
        assert sum(hasattr(v, "ancillary_variables") for v in f.variables.values()) == 2
    with netCDF4.Dataset(next(tmp_path.glob("*.L2A.AUX.toybox*"))) as f:
        assert {n for n in f.variables if "sigma" in n} == {f"Rrs_sigma_{k}_{w}" for k in ("aleatoric", "epistemic")
                                                            for w in labels}
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo"))
    from hypso_l2_reader import open_l2
    ds = open_l2(tmp_path, "toybox")                # the standalone reader: on the wavelengths of Rrs
    assert ds["unc_Rrs"].dims == ds["Rrs"].dims == ("lines", "samples", "wavelength")
    assert np.flatnonzero(np.isfinite(ds["unc_Rrs"].values).any((0, 1))).tolist() == [40, 60]
    path = next(tmp_path.glob("*.L2A.RRS.toybox*"))
    again = hypso.open(path)
    assert again.cube.sizes["bands"] == l1c.cube.sizes["bands"] and f"unc_Rrs_{labels[1]}" in again.variables
    centre = float(l1c.tree.dataset["radiation_wavelength"].values[60])
    for picked in (hypso.open(path, wavelengths=[centre]), again.select_bands(wavelengths=[centre])):
        assert [n for n in picked.variables if "Rrs" in n] == [f"unc_Rrs_{labels[1]}"]


def test_toybox_errors(stub, l1c):
    with pytest.raises(ACRunError, match="no ancillary files"):
        l1c.correct_atmosphere("toybox", config=stub, offline=True, ancillary_fallback=False)
    with pytest.raises(ACRunError, match="no toybox bundle"):
        l1c.correct_atmosphere("toybox", config=stub, bundle="other")
    with pytest.raises(ValueError, match="mode"):
        l1c.correct_atmosphere("toybox", config=stub, mode="ground")
    with pytest.raises(ValueError, match="unknown toybox options"):
        l1c.correct_atmosphere("toybox", config=stub, mod="onboard")


def test_toybox_without_ancillary(stub, l1c, tmp_path):
    """No ancillary values (offline here): corrected with fixed values (onboard), and the product says so."""
    import json
    l2a = l1c.correct_atmosphere("toybox", config=stub, offline=True)
    assert l2a.tree.dataset.attrs["ac_ancillary"].startswith("none: fixed values (onboard); RuntimeError: no ancillary files")
    settings = json.loads(l2a.tree["metadata/processing/l2a_toybox"].attrs["settings_effective"])
    assert settings["mode"] == "onboard" and settings["mode_asked"] == "ancillary" and "no ancillary files" in settings["ancillary"]["fallback"]
    (tmp_path / "out").mkdir()
    l2a.write(out_dir=tmp_path / "out")
    for path in (tmp_path / "out").iterdir():                   # every toybox file carries it, and its author
        with netCDF4.Dataset(path) as f:
            assert f.ac_ancillary.startswith("none:"), path.name
            assert f.ac_author == "Cameron Louis Penne" and f.ac_reference.startswith("Penne, C. L. (2026). Toybox"), path.name
    asked = l1c.correct_atmosphere("toybox", config=stub, mode="onboard").tree.dataset.attrs["ac_ancillary"]
    assert asked == "none: fixed values (onboard)"
    with_values = l1c.correct_atmosphere("toybox", config=stub).tree.dataset.attrs["ac_ancillary"]
    assert not with_values.startswith("none")


def test_toybox_climatology_fallback(stub, l1c, tmp_path):
    """Toybox from 2026.12d falls back to its MERRA-2 climatology before fixed values: the label starts with it and
    ends with why; ancillary_fallback=False turns the climatology off too."""
    readers = tmp_path / "install" / "toybox" / "readers.py"
    readers.write_text(readers.read_text().replace(
        '''def ancillary_for(scene, offline=False):
    if offline: raise RuntimeError("no ancillary files")''',
        '''def ancillary_for(scene, offline=False, climatology=True):
    if offline and climatology:
        return {"ozone_du": 310.0, "source": "climatology (MERRA-2 monthly means 2015-2024) + OMI NO2 climatology",
                "fallback": "AncillaryError: no GMAO files"}
    if offline: raise RuntimeError("no ancillary files")'''))
    l2a = l1c.correct_atmosphere("toybox", config=stub, offline=True)
    assert l2a.tree.dataset.attrs["ac_ancillary"] == ("climatology (MERRA-2 monthly means 2015-2024) + OMI NO2 climatology; "
                                                      "AncillaryError: no GMAO files")
    with pytest.raises(ACRunError, match="no ancillary files"):
        l1c.correct_atmosphere("toybox", config=stub, offline=True, ancillary_fallback=False)


def test_toybox_glint_check(stub, l1c, tmp_path):
    """toybox's optional high sun glint check (toybox-ac PR #54): off by default; on, glint_lgn in the L2A, the
    glint_high bit where it reaches the limit (Rrs kept), and the wind used in settings_effective."""
    import json
    settings = lambda l2a: json.loads(l2a.tree["metadata/processing/l2a_toybox"].attrs["settings_effective"])["glint_check"]
    off = l1c.correct_atmosphere("toybox", config=stub)
    assert "glint_lgn" not in off.tree.dataset and not (off.tree.dataset["toybox_flags"].values & 512).any()
    assert settings(off) == {}
    on = l1c.correct_atmosphere("toybox", config=stub, glint_check=True)
    root = on.tree.dataset
    flags = root["toybox_flags"].values
    assert root["glint_lgn"].attrs["units"] == "sr-1" and "glint_high" in root["toybox_flags"].attrs["flag_meanings"]
    assert flags[0, 2] & 512 and not flags[0, 3] & 512 and not flags[1, 0] & 512 and flags[0, 0] == 128
    assert np.isfinite(root["Rrs"].values[0, 2]).any()                        # a flag only
    used = settings(on)                                                        # the stub's ancillary has no wind
    assert used["rule"] == "worst" and used["wind_ms"] is None and used["asked"] == {"wind": "ancillary", "no_wind": "worst"}
    assert settings(l1c.correct_atmosphere("toybox", config=stub, glint_check={"no_wind": 6}))["wind_ms"] == 6.0
    assert settings(l1c.correct_atmosphere("toybox", config=stub, glint_check={"wind": "worst"}))["rule"] == "worst"
    readers = tmp_path / "install" / "toybox" / "readers.py"                   # with an ancillary wind
    readers.write_text(readers.read_text().replace('return {"ozone_du": 300.0}', 'return {"ozone_du": 300.0, "wind": 4.0}'))
    used = settings(l1c.correct_atmosphere("toybox", config=stub, glint_check=True))
    assert used["rule"] == "ancillary" and used["wind_ms"] == 4.0
    (tmp_path / "out").mkdir()
    on.write(out_dir=tmp_path / "out")
    rrs = next(p for p in (tmp_path / "out").iterdir() if ".L2A.RRS.toybox" in p.name)
    with netCDF4.Dataset(rrs) as f:
        assert "glint_lgn" in f.variables and f["toybox_flags"][0, 2] & 512
    for bad in ({"wind": "sometimes"}, {"no_wind": "ancillary"}, {"wind": -1}, {"speed": 5}, "yes"):
        with pytest.raises(ValueError, match="glint_check"):
            l1c.correct_atmosphere("toybox", config=stub, glint_check=bad)
