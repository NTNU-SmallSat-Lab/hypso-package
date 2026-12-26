"""Coefficient selection from a sensor's catalog, ``catalogs/<sensor>/coefficients.yaml``.

A catalog has, per correction (radiometric, smile, destriping, spectral),
the file each version uses - radiometric per variant (coeff_type) - and
`releases` naming the version of each correction a release selects. Any
file entry may carry `capture_types: {<type>: {file, crop, aoi, description}}`
to use another file for that capture type; `crop: as_is` uses it without
cropping or binning. Such a pre-made file covers one detector area, which its
`aoi` declares in capture_config's names (AOI_KEYS). A capture whose own area
differs gets the entry's full-frame file instead, cropped to its area, or no
file if the entry has none (as a custom capture would). An optional
`known_capture_types` list makes any other capture type get no files
(HYPSO-1's long-standing behaviour).

The files themselves are found or downloaded by :mod:`hypso.calibration.store`
(only those of the selected release). Until 2026-12 the catalogs and files were
the separate packages hypso1_calibration and hypso2_calibration (deprecated; the
files are now in the repository's calibration_data/).
"""
import logging
import warnings
from functools import lru_cache

import yaml

from hypso.calibration import store

logger = logging.getLogger(__name__)

CORRECTIONS = ("radiometric", "smile", "destriping", "spectral", "spectral_full_frame", "fwhm")
#: Corrections a release may leave out (None: the sensor profile's own table).
OPTIONAL_CORRECTIONS = ("fwhm",)
#: The detector area of a capture, or of a pre-made (``crop: as_is``) file's ``aoi``: full-frame
#: column and row of its first pixel, its size in detector columns and rows, and the spectral binning;
#: the names of the L1A's ``metadata/capture_config``.
AOI_KEYS = ("aoi_x", "aoi_y", "column_count", "row_count", "bin_factor")


def same_area(declared: dict, aoi: dict) -> bool:
    """Whether a capture's detector area ``aoi`` is the area a pre-made file ``declared``."""
    return all(int(aoi[k]) == int(declared[k]) for k in AOI_KEYS)


@lru_cache(maxsize=None)
def _load(sensor: str) -> dict:
    return yaml.safe_load(store.catalog_dir(sensor).joinpath("coefficients.yaml").read_text())


def load(sensor: str) -> dict:
    """A sensor's coefficient catalog ("hypso1", "hypso2"); a copy, safe to change."""
    import copy
    return copy.deepcopy(_load(sensor))


def sensor_key(sat_id: str) -> str:
    """"HYPSO-2" -> "hypso2"."""
    return "hypso" + str(sat_id).split("-")[-1]


def _version_key(version: str, available) -> str:
    # "v3" and "V3" both name release/version V3.
    for key in available:
        if str(key).upper() == str(version).upper():
            return key
    raise ValueError(f"Unknown version {version!r}. Available: {sorted(available)}")


def _kind(correction: str) -> str:
    return "spectral" if correction == "spectral_full_frame" else correction


def resolve(catalog: dict, coeff_type: str = None, version=None) -> dict:
    """The coefficient selection for a coeff_type and version, without file
    paths: {"coeff_type", "release", "release_id" (calYYYYMM; see
    release_ids in coefficients.yaml), "release_date", "radiometric":
    "<version>/<variant>", and the version of each other correction}.

    coeff_type: radiometric variant; default the catalog's
        default_coeff_type. Deprecated names (`aliases`) map to a variant and
        release, with a DeprecationWarning.
    version: a release name or ID (default the catalog's default_release),
        or {correction: version} to mix; corrections missing from the dict
        come from the default release ("custom": its ID is "custom" too).
    """
    if coeff_type is None:
        coeff_type = catalog["default_coeff_type"]
    aliases = catalog.get("aliases") or {}
    if coeff_type in aliases:
        new_type, release = aliases[coeff_type]
        warnings.warn(f"coeff_type={coeff_type!r} is deprecated; use coeff_type={new_type!r}, "
                      f"version={release!r}", DeprecationWarning, stacklevel=3)
        coeff_type = new_type
        if version is None:
            version = release

    corrections = [c for c in CORRECTIONS if _kind(c) in catalog]
    releases = catalog["releases"]
    release_aliases = {str(k).upper(): v for k, v in (catalog.get("release_aliases") or {}).items()}
    if isinstance(version, str) and version.upper() in release_aliases \
            and version.upper() not in {str(r).upper() for r in releases}:
        target, message = release_aliases[version.upper()]
        if message:
            warnings.warn(f"version={version!r}: {message}; using {target!r}", DeprecationWarning, stacklevel=3)
        version = target
    release_ids = catalog.get("release_ids") or {}
    by_id = {str(v["id"]).lower(): name for name, v in release_ids.items()}
    if isinstance(version, str) and version.lower() in by_id:     # a release by its ID (cal202610)
        version = by_id[version.lower()]
    if version is None and coeff_type not in catalog["radiometric"][releases[catalog["default_release"]]["radiometric"]]:
        # A variant the default release lacks (HYPSO-1 "moved", "lab"): the newest release that has it.
        for name, release_selection in releases.items():
            if coeff_type in catalog["radiometric"].get(release_selection["radiometric"], {}):
                logger.info("coeff_type %r is not in release %s; using release %s", coeff_type,
                            catalog["default_release"], name)
                version = name
                break
    if version is None or isinstance(version, str):
        release = _version_key(version or catalog["default_release"], releases)
        selection = dict(releases[release])
    else:
        unknown = sorted(set(version) - set(corrections))
        if unknown:
            raise ValueError(f"Unknown corrections {unknown}. Known: {corrections}")
        release = "custom"
        selection = dict(releases[catalog["default_release"]])
        selection.update(version)

    for correction in corrections:
        if selection.get(correction) is None and correction in OPTIONAL_CORRECTIONS:
            selection[correction] = None
            continue
        selection[correction] = _version_key(selection[correction], catalog[_kind(correction)])

    variants = catalog["radiometric"][selection["radiometric"]]
    if coeff_type not in variants:
        raise ValueError(f"Invalid coeff_type: {coeff_type!r} for radiometric {selection['radiometric']}. "
                         f"Available: {sorted(variants)}")
    note = catalog.get("spectral_note")
    if note and release == "custom" and selection["spectral"] not in note["versions"]:
        warnings.warn(f"Spectral calibration {selection['spectral']}: {note['message']}", UserWarning, stacklevel=3)

    ident = release_ids.get(release) or {}
    out = {"coeff_type": coeff_type, "release": release, "release_id": str(ident.get("id", release)),
           "release_date": str(ident.get("date", "")),
           "radiometric": f"{selection['radiometric']}/{coeff_type}"}
    out.update({c: selection[c] for c in corrections if c != "radiometric"})
    return out


def calibration_files(sensor: str, capture_type=None, coeff_type=None, version=None, fetch: bool = True,
                      aoi: dict = None) -> dict:
    """Absolute paths of the selected coefficient files.

    aoi: the capture's detector area, ``{AOI_KEYS: value}``. A pre-made
        capture-type file whose declared ``aoi`` differs is not used: the
        entry's full-frame file is, cropped to the capture (or no file, if the
        entry has none). None: capture-type files are used whatever their area.

    Returns {"radiometric", "smile", "destriping", "spectral",
    "spectral_full_frame", "fwhm": path or None (fwhm: a table of lines and
    their FWHM; None: use the sensor profile's), "crop_modes": {kind: crop} for
    capture-type files that declare one, "calibrated_from_column": the
    radiometric entry's first fully calibrated detector column or None,
    "wavelength_scale" and "wavelength_scale_status": the spectral entry's
    ("vacuum" or "air", and how certain), or None where it states none,
    "capture_type_files_skipped": the corrections whose capture-type file was
    not used because its area is not the capture's, "selection": resolve(...)
    (plus "radiometric_capture_type" when a capture-type radiometric file was
    chosen)}.
    """
    catalog = _load(sensor)
    selection = resolve(catalog, coeff_type, version)
    known = catalog.get("known_capture_types")
    if known is not None and capture_type not in known:
        return {**{c: None for c in CORRECTIONS}, "crop_modes": {}, "calibrated_from_column": None,
                "wavelength_scale": None, "wavelength_scale_status": None,
                "capture_type_files_skipped": [], "selection": selection}
    radiometric_version, variant = selection["radiometric"].split("/")
    crop_modes = {}
    skipped = []

    def path(name):
        return store.locate(sensor, name, fetch=fetch) if name else None

    def capture_type_entry(kind, item):
        """The item's capture-type entry for this capture, or None (none, or made for another area)."""
        override = (item.get("capture_types") or {}).get(capture_type)
        if override is None:
            return None
        declared = override.get("aoi")
        if aoi is not None and declared is not None and not same_area(declared, aoi):
            if kind not in skipped:
                skipped.append(kind)
                logger.warning(
                    "%s %s capture: the %s file %s is made for the detector area %s, not this capture's %s; "
                    "using %s instead", sensor, capture_type, kind, override.get("file"),
                    {k: declared[k] for k in AOI_KEYS}, {k: int(aoi[k]) for k in AOI_KEYS},
                    f"{item['file']}, cropped" if item.get("file") else "no file")
            return None
        return override

    def entry(kind, item):
        override = capture_type_entry(kind, item)
        if override is None:
            return item.get("file")
        if kind == "radiometric":
            selection["radiometric_capture_type"] = capture_type
        if "crop" in override:
            crop_modes[kind] = override["crop"]
        return override.get("file")

    radiometric = catalog["radiometric"][radiometric_version][variant]
    out = {"radiometric": path(entry("radiometric", radiometric))}
    for correction in ("smile", "destriping", "spectral", "spectral_full_frame", "fwhm"):
        version_key = selection.get(correction)
        out[correction] = (path(entry(_kind(correction), catalog[_kind(correction)][version_key]))
                           if version_key is not None else None)
    out["crop_modes"] = crop_modes
    out["capture_type_files_skipped"] = skipped
    override = capture_type_entry("radiometric", radiometric) or {}
    out["calibrated_from_column"] = override.get("calibrated_from_column", radiometric.get("calibrated_from_column"))
    spectral = catalog["spectral"][selection["spectral"]] if selection.get("spectral") else {}
    out["wavelength_scale"] = spectral.get("wavelength_scale")
    out["wavelength_scale_status"] = spectral.get("wavelength_scale_status")
    out["selection"] = selection
    logger.debug("%s coefficients: %s", sensor, selection)
    return out


def optional_model(sensor: str, kind: str, version: str = None):
    """An optional, release-independent model (e.g. ``keystone``): ``(path,
    entry)`` for ``version`` (default the kind's ``default`` version), or
    ``(None, None)`` if the catalog has none. ``entry["enabled"]`` says whether
    it has been reviewed for use; callers decide what to do when it is false.
    Releases never select these."""
    models = _load(sensor).get("optional", {}).get(kind)
    if not models:
        return None, None
    key = _version_key(version or models["default"], [k for k in models if k != "default"])
    entry = models[key]
    return store.locate(sensor, entry["file"]), {"version": key, **entry}


def resolve_coefficients(sensor: str, coeff_type: str = None, version=None) -> dict:
    """:func:`resolve` on a sensor's catalog."""
    return resolve(_load(sensor), coeff_type, version)


def release_name(sensor: str, release: str) -> str:
    """The catalog name of a release given by name or ID (``"cal202610"`` -> ``"V3.1"``)."""
    catalog = _load(sensor)
    by_id = {str(v["id"]).lower(): name for name, v in (catalog.get("release_ids") or {}).items()}
    return by_id.get(str(release).lower(), release)


def release_files(sensor: str, release: str) -> list[str]:
    """Every file (path under data/) a release can read: all its radiometric variants and capture-type files,
    and the other corrections' files. For ``hypso-calibration fetch``. ``release``: a name or an ID."""
    catalog = _load(sensor)
    release = release_name(sensor, release)
    selection = catalog["releases"][_version_key(release, catalog["releases"])]
    found = set()

    def add(item):
        if item.get("file"):
            found.add(item["file"])
        found.update(o["file"] for o in (item.get("capture_types") or {}).values() if o.get("file"))

    for variant in catalog["radiometric"][selection["radiometric"]].values():
        add(variant)
    for correction, version in selection.items():
        if correction != "radiometric" and version is not None:
            add(catalog[_kind(correction)][version])
    return sorted(found)
