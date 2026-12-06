"""Experimental calibrations: a release with some of its files replaced, for testing before it becomes a release.

An experimental calibration is a small YAML file (or the same as a dict), kept outside the calibration packages, which
only ever ship releases::

    id: exp-newsmile              # "exp" or "exp-<name>": never taken for a release
    base: cal202610               # a release (ID or name); what is not listed below comes from it
    smile: smile_test.npz         # paths relative to this file, or absolute
    note: Sobel smile refit with the 2026-11 lamp data
    date: 2026-12-10              # optional
    crop: {smile: crop_and_bin}   # optional: how a replaced file is cut to the capture (default crop_and_bin)

Pass it as ``version=`` (the path, or the dict) wherever a release is taken. The product records the experimental
ID as its ``calibration_release``, the base release, the note, and each file's sha256 and git blob ID, like a release.
When it is good, its files and a ``calYYYYMM`` entry go into the calibration package's ``coefficients.yaml``.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

KINDS = ("radiometric", "smile", "destriping", "spectral", "fwhm")
KEYS = {"id", "base", "note", "date", "crop", *KINDS}
EXP_ID = re.compile(r"exp(-[a-z0-9][a-z0-9-]{0,40})?")


def load_spec(version) -> dict | None:
    """The experimental calibration ``version`` names (a .yaml path or a dict with an ``id``), checked, with absolute
    file paths; None when ``version`` is a release (a name, an ID, a {correction: version} mix or None)."""
    if isinstance(version, dict) and "id" in version:
        spec, here = dict(version), Path.cwd()
    elif isinstance(version, (str, Path)) and str(version).lower().endswith((".yaml", ".yml")):
        path = Path(version).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"experimental calibration {path} not found")
        spec, here = yaml.safe_load(path.read_text()) or {}, path.parent
        spec["_source"] = str(path.resolve())
    else:
        return None
    unknown = set(spec) - KEYS - {"_source"}
    if unknown:
        raise ValueError(f"experimental calibration: unknown keys {sorted(unknown)}; known: {sorted(KEYS)}")
    if not isinstance(spec.get("id"), str) or not EXP_ID.fullmatch(spec["id"]):
        raise ValueError(f"experimental calibration id {spec.get('id')!r}: 'exp' or 'exp-<name>' (lower case, digits, -)")
    if not isinstance(spec.get("base"), str) or not spec["base"]:
        raise ValueError("experimental calibration: base, the release it starts from, is required")
    if not any(k in spec for k in KINDS):
        raise ValueError(f"experimental calibration {spec['id']}: replaces no file ({', '.join(KINDS)})")
    for kind in KINDS:
        if kind in spec and spec[kind] is not None:
            p = Path(spec[kind]).expanduser()
            p = p if p.is_absolute() else here / p
            if not p.is_file():
                raise FileNotFoundError(f"experimental calibration {spec['id']}: {kind} file {p} not found")
            spec[kind] = p
    return spec


def apply(spec: dict, files: dict, selection: dict | None) -> tuple[dict, dict]:
    """The base release's files and selection with the experimental files in place (a replaced file is cut with
    crop_and_bin unless ``crop`` says otherwise); the selection names the experimental ID and its base."""
    out = dict(files)
    crops = dict(out.get("crop_modes") or {})
    base = dict(selection or {})
    for kind in KINDS:
        if kind in spec:
            out[kind] = spec[kind]
            crops.pop(kind, None)
    crops.update(spec.get("crop") or {})
    out["crop_modes"] = crops
    sel = dict(base)
    sel.update({"release": "experimental", "release_id": spec["id"], "release_date": str(spec.get("date", "") or ""),
                "base_release": base.get("release_id", base.get("release", "")), "note": str(spec.get("note", "") or "")})
    for kind in KINDS:
        if kind in spec:
            name = Path(spec[kind]).name if spec[kind] is not None else "none"
            sel[kind] = f"experimental ({name})" if kind != "radiometric" else f"experimental ({name})/{base.get('coeff_type', 'abs')}"
    return out, sel
