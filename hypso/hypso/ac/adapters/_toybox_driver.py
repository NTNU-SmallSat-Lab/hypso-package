"""Runs toybox (neural atmospheric correction, NTNU; repository toybox-ac) in its own process.

Invoked as `<python_path> -m hypso.ac.adapters._toybox_driver <config.json> <result.json>` by base.py's
run_subprocess_driver(), which hypso.processing.atmospheric calls.

toybox needs numpy and netCDF4 only, so it normally runs under this package's own interpreter. Its reader checks the
input against the model bundle: satellite, level, calibration release and SRFs. In mode "ancillary" toybox downloads its
own ozone, water vapour, pressure and wind (NASA GMAO files; Earthdata login in ~/.netrc) and fails when it cannot get
them; mode "onboard" uses the bundle's defaults and no external data.

config.json keys:
    toybox_path: the toybox-ac checkout (sys.path entry).
    data_path: toybox's data root (TOYBOX_DATA), or null for its default.
    bundle: a bundle id in <data root>/bundles, or the path of a bundle.
    input_file: L1C NetCDF file. output_file: where to write the toybox L2.
    input_correction: true applies toybox.hypso2_input (HYPSO-2, V3.1: cross-track pattern and far-red step).
    adjust: a sensor adjustment file (toybox.adjust), or null.
    masks: mask network bundles (toybox.masks), ids or paths; their flags go into the output file. Empty: none.
    nadir: true adds Rrs for a view from above with the sun overhead (toybox.nadir).
    glint_check: null, or {"wind": ..., "no_wind": ...}: toybox's high sun glint check (toybox.glint, toybox-ac PR #54),
        variable glint_lgn in the output file; the result's "glint" says which wind it used.
    mode: "ancillary" or "onboard". offline: use only ancillary files already downloaded.
    ancillary_fallback: in mode "ancillary", when toybox finds no GMAO files, use toybox's MERRA-2 climatology (toybox
        from 2026.12d; the result's "ancillary" then has a source "climatology ..." and "fallback", why), and without
        that correct in mode "onboard" instead of failing ("ancillary" then has mode "onboard" and "fallback").
        False: an error instead, climatology included.

result.json: {"status": "ok", "output_file": ..., "bundle_id": ..., "rrs_view": the bundle's outputs.Rrs_view,
"model_sha256": ..., "ancillary": {...}} or
{"status": "error", "error_type": ..., "message": ..., "traceback": ...}.
"""
import json
import os
import sys
import traceback
from pathlib import Path


def main(config_path: str, result_path: str) -> int:
    config = json.loads(Path(config_path).read_text())
    try:
        if config.get("data_path"):
            os.environ["TOYBOX_DATA"] = str(Path(config["data_path"]).expanduser())
        if config.get("toybox_path"):
            sys.path.insert(0, str(Path(config["toybox_path"]).expanduser()))
        from toybox import data_root
        from toybox.bundle import Bundle
        from toybox.readers import ancillary_for, read_hypso_l1c
        from toybox.run import correct_scene, write_l2

        path = Path(config["bundle"]).expanduser()
        if not path.is_dir():
            path = Path(data_root(), "bundles", config["bundle"])
        if not path.is_dir():
            raise FileNotFoundError(f"no toybox bundle {config['bundle']!r} (looked in {path.parent})")
        bundle = Bundle(str(path))
        scene = read_hypso_l1c(config["input_file"], bundle)
        masks = None
        if config.get("masks"):                   # on the scene as read: the networks correct their own input
            from toybox.masks import MaskNet, find_masks
            nets = []
            for name in config["masks"]:
                folder = Path(name).expanduser()
                folder = folder if folder.is_dir() else Path(data_root(), "bundles", name)
                if not folder.is_dir():
                    raise FileNotFoundError(f"no toybox mask bundle {name!r} (looked in {folder.parent}); masks=False runs without")
                nets.append(MaskNet(str(folder)))
            masks = find_masks(scene, bundle, nets)
        if config.get("input_correction"):
            import dataclasses
            import numpy as np
            from toybox.hypso2_input import correct_input
            rho = correct_input(scene.rho_t, np.arange(scene.rho_t.shape[1]), bundle.band_centers)
            scene = dataclasses.replace(scene, rho_t=rho.astype(scene.rho_t.dtype))
        if config.get("adjust"):
            from toybox.adjust import adjust_scene
            scene = adjust_scene(scene, bundle.band_centers, str(Path(config["adjust"]).expanduser()))
        mode, ancillary, fallback = config["mode"], None, None
        if mode == "ancillary":
            try:
                import inspect
                kw = ({"climatology": bool(config.get("ancillary_fallback"))}
                      if "climatology" in inspect.signature(ancillary_for).parameters else {})   # toybox from 2026.12d
                ancillary = ancillary_for(scene, offline=bool(config.get("offline")), **kw)
            except Exception as error:            # noqa: BLE001: no ancillary values (toybox's AncillaryError)
                if not config.get("ancillary_fallback"):
                    raise
                mode, fallback = "onboard", f"{type(error).__name__}: {error}"
        out = correct_scene(scene, bundle, mode=mode, ancillary=ancillary)
        if fallback:
            out["ancillary"] = {**out["ancillary"], "fallback": fallback}
        if "Rrs" not in out:
            raise ValueError("no pixel to correct: every pixel is masked, flagged invalid or lacks a band")
        if config.get("nadir"):
            from toybox.run import add_nadir
            add_nadir(scene, bundle, out)
        write_l2(config["output_file"], scene, bundle, out, **({"masks": masks} if masks else {}))
        glint = None
        if config.get("glint_check"):             # after the correction: its ancillary wind, when it had one
            try:
                from toybox.glint import append_to_l2, glint_check
            except ImportError as error:
                raise RuntimeError("glint_check needs toybox-ac with toybox.glint (toybox-ac PR #54)") from error
            asked = config["glint_check"]
            g = glint_check(scene.geometry, wind=asked["wind"], no_wind=asked["no_wind"], ancillary=out["ancillary"])
            append_to_l2(config["output_file"], g)
            speed = float(g["wind_ms"])
            glint = {"rule": g["rule"], "wind_ms": speed if speed == speed else None, "wind_source": g["wind_source"],
                     "max_lgn": g["max_lgn"], "asked": asked}
        if "rho_rc" in out:                       # toybox's input, for the L2A.AUX; its own L2 file does not have it
            import netCDF4
            used = bundle.model.in_mask
            with netCDF4.Dataset(config["output_file"], "a") as f:
                f.createDimension("input_band", int(used.sum()))
                f.createVariable("rho_rc_wavelength", "f8", ("input_band",))[:] = bundle.band_centers[used]
                f.createVariable("rho_rc", "f4", ("y", "x", "input_band"), fill_value=float("nan"))[:] = out["rho_rc"][..., used]
        result = {"status": "ok", "output_file": config["output_file"], "bundle_id": bundle.id, "mode": mode,
                  "rrs_view": str(bundle.manifest.get("outputs", {}).get("Rrs_view", "")),
                  "model_sha256": bundle.manifest["files"]["model.npz"], "ancillary": out["ancillary"],
                  "masks": {"networks": masks["networks"], "limits": masks["limits"]} if masks else {},
                  "glint": glint}
        Path(result_path).write_text(json.dumps(result, default=str))
        return 0
    except Exception as error:
        Path(result_path).write_text(json.dumps({"status": "error", "error_type": type(error).__name__,
                                                 "message": str(error), "traceback": traceback.format_exc()}))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
