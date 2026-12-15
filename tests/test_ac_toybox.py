"""correct_atmosphere("toybox"): the adapter with a stand-in toybox package (no model, no network)."""
import textwrap

import numpy as np
import pytest

from hypso.ac.adapters.base import ACRunError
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
        def read_hypso_l1c(path, bundle):
            with netCDF4.Dataset(path) as f:
                return f["latitude"].shape
        def ancillary_for(scene, offline=False):
            if offline: raise RuntimeError("no ancillary files")
            return {"ozone_du": 300.0}
        """,
    "run.py": """
        import os, numpy as np, netCDF4
        def correct_scene(scene, bundle, mode, ancillary):
            return {"Rrs": True, "ancillary": {"mode": mode, **(ancillary or {})}}
        def write_l2(path, scene, bundle, out):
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
        """}


@pytest.fixture
def stub(tmp_path, l1c):
    wavelengths = l1c.tree.dataset["radiation_wavelength"].values[[40, 60]]
    package = tmp_path / "install" / "toybox"
    package.mkdir(parents=True)
    for name, text in STUB.items():
        (package / name).write_text(textwrap.dedent(text).replace("WAVELENGTHS", repr([float(x) for x in wavelengths])))
    (tmp_path / "data" / "bundles" / atmospheric.TOYBOX_BUNDLE).mkdir(parents=True)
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


def test_toybox_errors(stub, l1c):
    with pytest.raises(ACRunError, match="no ancillary files"):
        l1c.correct_atmosphere("toybox", config=stub, offline=True)
    with pytest.raises(ACRunError, match="no toybox bundle"):
        l1c.correct_atmosphere("toybox", config=stub, bundle="other")
    with pytest.raises(ValueError, match="mode"):
        l1c.correct_atmosphere("toybox", config=stub, mode="ground")
    with pytest.raises(ValueError, match="unknown toybox options"):
        l1c.correct_atmosphere("toybox", config=stub, mod="onboard")
