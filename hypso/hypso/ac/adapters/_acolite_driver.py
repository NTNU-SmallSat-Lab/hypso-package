"""Subprocess entry point for running ACOLITE atmospheric correction in an
isolated process. See ACOLITEAdapter.run_correction and base.py's
ACRunError/run_subprocess_driver docstrings for the mechanism.

Unlike Polymer, ACOLITE has no DEMONSTRATED version-conflict bug driving this
(only one ACOLITE build is wired into hypso-processing-pipeline's config
today - both the HYPSO-stage and PACE-stage runners point at the same
config.tools.acolite_path). The justification here is crash containment
(ACOLITE's gdal/pyresample/cartopy-heavy stack taking down the whole host
process on a segfault or hang) and parallelism (no two captures' ACOLITE runs
can safely overlap in one process today), plus consistency with the pattern
Polymer's isolation already established - and a future ACOLITE build split
(e.g. a dedicated PACE build, mirroring Polymer's HYPSO-vs-PACE split) would
face the identical sys.modules risk Polymer's already hit.

Not meant to be imported directly - invoked via
`<python_path> -m hypso.ac.adapters._acolite_driver <config.json> <result.json>`
by base.py's run_subprocess_driver(), which ACOLITEAdapter.run_correction calls.

Ancillary data (ozone, water vapour, pressure, wind) need a NASA Earthdata login. It is never part of config.json or of
ACOLITE's settings, which are both written to disk. It is taken from HYPSO_ACOLITE_EARTHDATA_USERNAME/_PASSWORD in the
environment, else from ~/.netrc (or $NETRC), machine urs.earthdata.nasa.gov: the name NASA documents, while ACOLITE
itself only looks for a machine called "earthdata". ACOLITE gets it through its own environment variables.

Without the data ACOLITE goes on with fixed defaults (300 DU, 15 mm, 1013.25 hPa) and still labels its output MERRA-2.
Here that is an error (AncillaryDataError), raised before the correction starts. To run on the defaults on purpose, set
ancillary_data: False.

config.json keys (all written by ACOLITEAdapter.run_correction):
    acolite_path: sys.path entry for the ACOLITE installation.
    sensor: platform name passed to acolite.acolite.settings.load() (e.g.
        "HYPSO2") - load() only applies a sensor's own
        config/defaults/<name>.txt when given that name; it does not
        auto-detect the sensor from the input file.
    settings_file: optional user settings file, layered over the sensor
        defaults with read() (see main()).
    settings_overrides: dict merged into the loaded settings object
        (input/output paths, l2w product list, etc) via settings[key] = value.

result.json: {"status": "ok", "settings": {...effective settings, credentials removed}} or
{"status": "error", "error_type": ..., "message": ..., "traceback": ...}.
"""
import json
import netrc
import os
import sys
import traceback
from pathlib import Path


EARTHDATA_MACHINE = "urs.earthdata.nasa.gov"


class AncillaryDataError(RuntimeError):
    """ACOLITE was asked to use ancillary data and did not get them."""


def earthdata_login():
    """(user, password) from the environment or the netrc file; None if neither has a login."""
    user = os.environ.get("HYPSO_ACOLITE_EARTHDATA_USERNAME")
    password = os.environ.get("HYPSO_ACOLITE_EARTHDATA_PASSWORD")
    if user and password:
        return user, password
    try:
        found = netrc.netrc(os.environ.get("NETRC")).authenticators(EARTHDATA_MACHINE)
    except (OSError, netrc.NetrcParseError):
        return None
    return (found[0], found[2]) if found and found[0] and found[2] else None


def require_ancillary(ancillary, has_login: bool):
    """Make ACOLITE's ancillary.get fail when it returns no ozone, water vapour or pressure, instead of letting
    ACOLITE go on with its defaults."""
    original = ancillary.get

    def get(date, *args, **kwargs):
        found = original(date, *args, **kwargs)
        missing = [k for k in ("uoz", "uwv", "pressure") if k not in (found or {})]
        if missing:
            hint = ("the download failed or NASA has no files for this time; see ACOLITE's log" if has_login else
                    f"no Earthdata login: add machine {EARTHDATA_MACHINE} to ~/.netrc")
            raise AncillaryDataError(f"no ancillary data for {date} (missing {', '.join(missing)}): {hint}")
        return found

    ancillary.get = get


def main(config_path: str, result_path: str) -> int:
    config = json.loads(Path(config_path).read_text())

    try:
        sys.path.append(config["acolite_path"])

        from acolite.acolite.settings import load, read
        from acolite.acolite import acolite_run

        # Always load the sensor defaults first, then layer settings_file's
        # own overrides on top with a plain read() (not load(settings_file),
        # which would replace the sensor defaults with only ACOLITE's generic
        # config/defaults.txt for anything settings_file doesn't itself
        # repeat - e.g. HYPSO2.txt's dsf_aot_estimate=tiled would silently
        # revert). Mirrors ac_runners_pace.py's PACE_OCI runner.
        settings = load(config["sensor"])
        if config.get("settings_file"):
            settings.update(read(config["settings_file"]))

        for key, value in config["settings_overrides"].items():
            settings[key] = value

        login = earthdata_login()
        if login:
            os.environ["EARTHDATA_u"], os.environ["EARTHDATA_p"] = login      # this process only
        if settings.get("ancillary_data"):
            from acolite.ac import ancillary
            require_ancillary(ancillary, has_login=login is not None)

        acolite_run(settings=settings)

        # The settings ACOLITE actually ran with (sensor defaults, then
        # settings_file, then overrides), for provenance.
        effective = {k: v for k, v in dict(settings).items() if k not in ("EARTHDATA_u", "EARTHDATA_p")}
        Path(result_path).write_text(json.dumps({"status": "ok", "settings": effective}, default=str))
        return 0

    except Exception as exc:
        Path(result_path).write_text(json.dumps({
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
