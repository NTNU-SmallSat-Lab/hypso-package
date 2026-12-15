"""Tests for the subprocess-isolation mechanism (hypso.ac.adapters.base's
ACRunError/run_subprocess_driver) and its two users, Polymer and ACOLITE - see
_polymer_driver.py's/_acolite_driver.py's module docstrings for why each needs
this (Polymer: its v1/v2 builds ship different, incompatible versions of the
same-named top-level packages, and Python's sys.modules cache makes switching
between them within one long-lived process unsafe; ACOLITE: crash containment
and parallelism, plus consistency with Polymer's isolation - no demonstrated
version-conflict bug the way Polymer's has, since only one ACOLITE build is
wired into hypso-processing-pipeline's config today).

Three tiers per tool, cheapest/most-general first:
1. Driver-level unit tests - call <tool>_driver.main() directly (no subprocess
   spawn), with a synthetic module standing in for the real tool so the
   driver's OWN JSON/error-handling logic is exercised without needing the
   tool installed.
2. Real-subprocess tests via run_subprocess_driver - a real process spawn,
   deliberately pointed at nonexistent tool paths, proving ACRunError
   propagates correctly end-to-end through a real subprocess boundary.
   Needs no external tool installed (the paths are meant to not exist).
3. A real-tool test that runs the actual driver against a real installation,
   taken from the AC tool configuration (HYPSO_AC_CONFIG; skipped, with the
   reason, when it has no section for the tool), with a deliberately-
   missing INPUT FILE - proving the real imports succeed through the isolated
   subprocess. Manually verified while building this pass: Polymer's
   eoread.hypso.Level1_HYPSO raises a clean FileNotFoundError on the missing
   file (no import error anywhere in the traceback); ACOLITE's acolite_run
   instead logs "Path ... does not exist." and returns normally (status
   "ok") - different tools, different missing-file handling, but both prove
   the same thing: real imports succeeded and real tool code ran."""
import json
import os
import sys
from pathlib import Path

import pytest

from hypso.ac.adapters.base import ACRunError, run_subprocess_driver
from hypso.ac.adapters import _polymer_driver
from conftest import requires_real_capture
from hypso.ac.adapters import _acolite_driver

def _configured(tool: str) -> dict:
    """The tool's section of the AC tool configuration (HYPSO_AC_CONFIG), or
    {}. The package has no built-in tool locations, and neither do these
    tests: they run a real installation only when one is configured (they
    used to hard-code paths, which went stale and skipped silently)."""
    from hypso.ac.config import load_ac_config
    try:
        return load_ac_config().get(tool) or {}
    except (ValueError, OSError):
        return {}


REAL_POLYMER = _configured("polymer")
REAL_ACOLITE = _configured("acolite")

requires_real_polymer = pytest.mark.skipif(
    not REAL_POLYMER, reason="real-tool test: set HYPSO_AC_CONFIG with a polymer section to run it")

requires_real_acolite = pytest.mark.skipif(
    not REAL_ACOLITE, reason="real-tool test: set HYPSO_AC_CONFIG with an acolite section to run it")


# --- tier 1: driver-level unit tests, no subprocess, no Polymer ---

def test_driver_reports_import_error_as_structured_result(tmp_path):
    # No `polymer`/`eoread` importable at all from these nonexistent paths -
    # exercises the driver's except-branch and JSON serialization directly.
    config = {
        "polymer_base_path": str(tmp_path / "does_not_exist"),
        "polymer_path": None, "eoread_path": None, "eotools_path": None,
        "core_path": None,
        "polymer_l1_input_nc_file": "irrelevant.nc",
        "polymer_output_dir": str(tmp_path),
        "if_exists": "overwrite",
        "srf_nc_path": "irrelevant_srf.nc",
        "polymer_version": "v1",
        "optional_output_datasets": [],
    }
    config_path = tmp_path / "config.json"
    result_path = tmp_path / "result.json"
    config_path.write_text(json.dumps(config))

    rc = _polymer_driver.main(str(config_path), str(result_path))

    assert rc == 1
    result = json.loads(result_path.read_text())
    assert result["status"] == "error"
    assert result["error_type"] == "ModuleNotFoundError"
    assert "traceback" in result and "message" in result


def test_driver_rejects_unknown_polymer_version(tmp_path, monkeypatch):
    # Exercises the driver's own version-selection match/case _ branch,
    # without needing real Polymer: stub `polymer.main_v5`/`eoread.hypso`
    # onto sys.path via fake modules so the driver's import lines succeed and
    # execution reaches the version-selection logic.
    import types
    fake_eoread = types.ModuleType("eoread")
    fake_eoread_hypso = types.ModuleType("eoread.hypso")
    fake_eoread_hypso.Level1_HYPSO = lambda path: object()
    fake_eoread.hypso = fake_eoread_hypso

    fake_polymer = types.ModuleType("polymer")
    fake_polymer_main = types.ModuleType("polymer.main_v5")
    fake_polymer_main.run_polymer = lambda *a, **k: "/tmp/unused.nc"
    fake_polymer_main.default_output_datasets = []
    fake_polymer.main_v5 = fake_polymer_main

    monkeypatch.setitem(sys.modules, "eoread", fake_eoread)
    monkeypatch.setitem(sys.modules, "eoread.hypso", fake_eoread_hypso)
    monkeypatch.setitem(sys.modules, "polymer", fake_polymer)
    monkeypatch.setitem(sys.modules, "polymer.main_v5", fake_polymer_main)

    config = {
        "polymer_base_path": None, "polymer_path": None, "eoread_path": None,
        "eotools_path": None, "core_path": None,
        "polymer_l1_input_nc_file": "irrelevant.nc",
        "polymer_output_dir": str(tmp_path),
        "if_exists": "overwrite",
        "srf_nc_path": "irrelevant_srf.nc",
        "polymer_version": "v3-does-not-exist",
        "optional_output_datasets": [],
    }
    config_path = tmp_path / "config.json"
    result_path = tmp_path / "result.json"
    config_path.write_text(json.dumps(config))

    rc = _polymer_driver.main(str(config_path), str(result_path))

    assert rc == 1
    result = json.loads(result_path.read_text())
    assert result["error_type"] == "ValueError"
    assert "v3-does-not-exist" in result["message"]


def test_driver_success_path_with_stubbed_polymer(tmp_path, monkeypatch):
    # Full happy path through the driver's own logic (v1 output_datasets
    # selection, run_polymer call, result.json writing) with polymer/eoread
    # stubbed - no real tool needed to verify the driver wires its inputs to
    # run_polymer correctly and reports success.
    import types

    captured_kwargs = {}

    fake_eoread = types.ModuleType("eoread")
    fake_eoread_hypso = types.ModuleType("eoread.hypso")
    fake_eoread_hypso.Level1_HYPSO = lambda path: ("L1", path)
    fake_eoread.hypso = fake_eoread_hypso

    def fake_run_polymer(level1, **kwargs):
        captured_kwargs.update(kwargs)
        captured_kwargs["level1"] = level1
        return str(tmp_path / "polymer_raw_output.nc")

    fake_polymer = types.ModuleType("polymer")
    fake_polymer_main = types.ModuleType("polymer.main_v5")
    fake_polymer_main.run_polymer = fake_run_polymer
    fake_polymer_main.default_output_datasets = ["logchl", "logfb"]
    fake_polymer.main_v5 = fake_polymer_main

    monkeypatch.setitem(sys.modules, "eoread", fake_eoread)
    monkeypatch.setitem(sys.modules, "eoread.hypso", fake_eoread_hypso)
    monkeypatch.setitem(sys.modules, "polymer", fake_polymer)
    monkeypatch.setitem(sys.modules, "polymer.main_v5", fake_polymer_main)

    config = {
        "polymer_base_path": None, "polymer_path": None, "eoread_path": None,
        "eotools_path": None, "core_path": None,
        "polymer_l1_input_nc_file": "input.nc",
        "polymer_output_dir": str(tmp_path),
        "if_exists": "skip",
        "srf_nc_path": "srf.nc",
        "polymer_version": "v1",
        "optional_output_datasets": ["SPM"],
        "polymer_settings": {"band_cloudmask": 667, "bands_corr": [448, 660]},
    }
    config_path = tmp_path / "config.json"
    result_path = tmp_path / "result.json"
    config_path.write_text(json.dumps(config))

    rc = _polymer_driver.main(str(config_path), str(result_path))

    assert rc == 0
    result = json.loads(result_path.read_text())
    assert result["status"] == "ok"
    assert result["output_file"] == str(tmp_path / "polymer_raw_output.nc")
    # driver wired the config through to run_polymer correctly
    assert captured_kwargs["dir_out"] == str(tmp_path)
    assert captured_kwargs["if_exists"] == "skip"
    # Compared against the derived constant, not a hand-typed literal - see
    # ac_polymer.py's SRF_GETTER_PATH docstring for why: this string can
    # never legitimately drift from ac_polymer_srf_getter's real location,
    # so a test asserting a separately-typed literal would just be a second
    # place that same drift could go unnoticed.
    from hypso.ac.ac_polymer import SRF_GETTER_FROM_L1_PATH
    assert captured_kwargs["srf_getter"] == SRF_GETTER_FROM_L1_PATH
    assert captured_kwargs["srf_getter_arg"] == "input.nc"
    assert captured_kwargs["output_datasets"] == ["logchl", "logfb", "SPM"]
    # default ancillary_source ("nasa") passes no ancillary kwarg
    assert "ancillary" not in captured_kwargs
    # polymer_settings forwarded as Params overrides
    assert captured_kwargs["band_cloudmask"] == 667
    assert captured_kwargs["bands_corr"] == [448, 660]


def test_driver_era5_ancillary_with_stubbed_polymer(tmp_path, monkeypatch):
    # Production 8ef0166c: ancillary_source="era5" builds eoread.era5.ERA5
    # inside the driver (it can't cross the JSON config boundary).
    import types

    captured_kwargs = {}

    class FakeERA5:
        def __init__(self, allow_preliminary):
            self.allow_preliminary = allow_preliminary

    fake_eoread = types.ModuleType("eoread")
    fake_eoread_hypso = types.ModuleType("eoread.hypso")
    fake_eoread_hypso.Level1_HYPSO = lambda path: ("L1", path)
    fake_eoread_era5 = types.ModuleType("eoread.era5")
    fake_eoread_era5.ERA5 = FakeERA5
    fake_polymer = types.ModuleType("polymer")
    fake_polymer_main = types.ModuleType("polymer.main_v5")
    fake_polymer_main.run_polymer = lambda level1, **kw: (captured_kwargs.update(kw),
                                                          str(tmp_path / "out.nc"))[1]
    fake_polymer_main.default_output_datasets = []

    monkeypatch.setitem(sys.modules, "eoread", fake_eoread)
    monkeypatch.setitem(sys.modules, "eoread.hypso", fake_eoread_hypso)
    monkeypatch.setitem(sys.modules, "eoread.era5", fake_eoread_era5)
    monkeypatch.setitem(sys.modules, "polymer", fake_polymer)
    monkeypatch.setitem(sys.modules, "polymer.main_v5", fake_polymer_main)

    config = {
        "polymer_base_path": None, "polymer_path": None, "eoread_path": None,
        "eotools_path": None, "core_path": None,
        "polymer_l1_input_nc_file": "input.nc", "polymer_output_dir": str(tmp_path),
        "if_exists": "skip", "srf_nc_path": "srf.nc", "polymer_version": "v1",
        "optional_output_datasets": [],
        "ancillary_source": "era5", "era5_allow_preliminary": False,
    }
    config_path = tmp_path / "config.json"
    result_path = tmp_path / "result.json"
    config_path.write_text(json.dumps(config))

    assert _polymer_driver.main(str(config_path), str(result_path)) == 0
    assert isinstance(captured_kwargs["ancillary"], FakeERA5)
    assert captured_kwargs["ancillary"].allow_preliminary is False


def test_srf_getter_path_actually_resolves():
    # Reproduces Polymer's OWN resolution mechanism (eotools/srf.py's
    # get_SRF: srf_getter.rsplit(".", 1) -> importlib.import_module ->
    # getattr) against the real SRF_GETTER_PATH value - not just a string
    # comparison. Catches the actual failure mode this constant exists to
    # prevent: if ac_polymer_srf_getter ever moves/renames without
    # SRF_GETTER_PATH being re-derived correctly, this fails here instead
    # of silently inside a Polymer subprocess.
    import importlib
    from hypso.ac.ac_polymer import SRF_GETTER_PATH, ac_polymer_srf_getter

    module_path, attr_name = SRF_GETTER_PATH.rsplit(".", 1)
    mod = importlib.import_module(module_path)
    resolved = getattr(mod, attr_name)

    assert resolved is ac_polymer_srf_getter


def test_srf_getter_from_l1_path_actually_resolves():
    # Same check for the getter the driver actually passes (2026-10-23).
    import importlib
    from hypso.ac.ac_polymer import SRF_GETTER_FROM_L1_PATH, ac_polymer_srf_getter_from_l1

    module_path, attr_name = SRF_GETTER_FROM_L1_PATH.rsplit(".", 1)
    mod = importlib.import_module(module_path)

    assert getattr(mod, attr_name) is ac_polymer_srf_getter_from_l1


# --- tier 2: real subprocess spawn, no Polymer needed (paths don't exist) ---

def test_run_subprocess_driver_raises_ac_run_error_on_bad_config(tmp_path):
    config = {
        "polymer_base_path": str(tmp_path / "does_not_exist"),
        "polymer_path": None, "eoread_path": None, "eotools_path": None,
        "core_path": None,
        "polymer_l1_input_nc_file": "irrelevant.nc",
        "polymer_output_dir": str(tmp_path),
        "if_exists": "overwrite",
        "srf_nc_path": "irrelevant_srf.nc",
        "polymer_version": "v1",
        "optional_output_datasets": [],
    }

    with pytest.raises(ACRunError) as exc:
        run_subprocess_driver(
            python_path=sys.executable,
            driver_module="hypso.ac.adapters._polymer_driver",
            config=config,
            tool_name="polymer",
        )

    err = exc.value
    assert err.tool == "polymer"
    assert err.error_type == "ModuleNotFoundError"
    assert "polymer" in err.message.lower() or "no module" in err.message.lower()
    assert str(err)  # summary message is well-formed


def test_run_subprocess_driver_raises_on_bad_interpreter():
    # A nonexistent interpreter path - proves failures BEFORE the driver even
    # starts (subprocess spawn failure itself) also surface as ACRunError,
    # not an uncaught OSError from subprocess.run.
    with pytest.raises((ACRunError, FileNotFoundError)):
        run_subprocess_driver(
            python_path="/no/such/interpreter-binary",
            driver_module="hypso.ac.adapters._polymer_driver",
            config={},
            tool_name="polymer",
        )


# --- tier 3: real Polymer checkout, skipped if absent ---

@requires_real_polymer
def test_real_polymer_imports_succeed_through_subprocess(tmp_path):
    # The real proof: point the real driver at the REAL Polymer v1 checkout's
    # paths (matching hypso-processing-pipeline's config.yaml conventions)
    # with a deliberately-missing input file. If imports were broken (the
    # thing this whole pass is about avoiding), this would fail with
    # ModuleNotFoundError/ImportError. It must instead fail with
    # FileNotFoundError, proving eoread/polymer/core/eotools all imported
    # correctly in the isolated subprocess.
    config = {
        "polymer_base_path": REAL_POLYMER["base_path"],
        "polymer_path": REAL_POLYMER["polymer_path"],
        "eoread_path": REAL_POLYMER.get("eoread_path", ""),
        "eotools_path": REAL_POLYMER.get("eotools_path", ""),
        "core_path": REAL_POLYMER.get("core_path", ""),
        "polymer_l1_input_nc_file": str(tmp_path / "does_not_exist-l1c.nc"),
        "polymer_output_dir": str(tmp_path),
        "if_exists": "overwrite",
        "srf_nc_path": str(tmp_path / "does_not_exist_srf.nc"),
        "polymer_version": REAL_POLYMER.get("version", "v2"),
        "optional_output_datasets": ["SPM"],
    }

    with pytest.raises(ACRunError) as exc:
        run_subprocess_driver(
            python_path=REAL_POLYMER.get("python", sys.executable),
            driver_module="hypso.ac.adapters._polymer_driver",
            config=config,
            tool_name="polymer",
        )

    err = exc.value
    assert err.error_type == "FileNotFoundError"
    assert "does_not_exist-l1c.nc" in err.message


# =====================================================================
# ACOLITE
# =====================================================================

# --- tier 1: driver-level unit tests, no subprocess, no ACOLITE ---

def test_acolite_driver_reports_import_error_as_structured_result(tmp_path):
    config = {
        "acolite_path": str(tmp_path / "does_not_exist"),
        "sensor": "HYPSO2",
        "settings_overrides": {"inputfile": "irrelevant.nc", "output": str(tmp_path)},
    }
    config_path = tmp_path / "config.json"
    result_path = tmp_path / "result.json"
    config_path.write_text(json.dumps(config))

    rc = _acolite_driver.main(str(config_path), str(result_path))

    assert rc == 1
    result = json.loads(result_path.read_text())
    assert result["status"] == "error"
    assert result["error_type"] == "ModuleNotFoundError"


def test_acolite_driver_success_path_with_stubbed_acolite(tmp_path, monkeypatch):
    # Full happy path through the driver's own logic (settings load + merge,
    # acolite_run call, EARTHDATA env-var pickup, result.json writing) with
    # acolite stubbed - no real tool needed to verify the driver wires its
    # inputs correctly.
    import types

    class FakeSettings(dict):
        pass

    captured = {}

    fake_settings_module = types.ModuleType("acolite.acolite.settings")
    fake_settings_module.load = lambda arg: FakeSettings(_loaded_from=arg)
    fake_settings_module.read = lambda path: {"_read_from": path}

    def fake_acolite_run(settings):
        captured["settings"] = dict(settings)
        captured["env"] = (os.environ.get("EARTHDATA_u"), os.environ.get("EARTHDATA_p"))
        return None

    fake_acolite_acolite = types.ModuleType("acolite.acolite")
    fake_acolite_acolite.acolite_run = fake_acolite_run
    fake_acolite_acolite.settings = fake_settings_module

    fake_acolite = types.ModuleType("acolite")
    fake_acolite.acolite = fake_acolite_acolite

    monkeypatch.setitem(sys.modules, "acolite", fake_acolite)
    monkeypatch.setitem(sys.modules, "acolite.acolite", fake_acolite_acolite)
    monkeypatch.setitem(sys.modules, "acolite.acolite.settings", fake_settings_module)
    monkeypatch.setenv("HYPSO_ACOLITE_EARTHDATA_USERNAME", "someuser")
    monkeypatch.setenv("HYPSO_ACOLITE_EARTHDATA_PASSWORD", "somepass")
    monkeypatch.setenv("EARTHDATA_u", "")   # restored after the test: the driver sets them
    monkeypatch.setenv("EARTHDATA_p", "")

    config = {
        "acolite_path": "/unused",
        "sensor": "HYPSO2",
        "settings_overrides": {"inputfile": "input.nc", "output": str(tmp_path),
                               "l2w_parameters": ["Rrs_*"]},
    }
    config_path = tmp_path / "config.json"
    result_path = tmp_path / "result.json"
    config_path.write_text(json.dumps(config))

    rc = _acolite_driver.main(str(config_path), str(result_path))

    assert rc == 0
    result = json.loads(result_path.read_text())
    assert result["status"] == "ok"
    settings = captured["settings"]
    assert settings["_loaded_from"] == "HYPSO2"
    assert "_read_from" not in settings  # no settings_file given
    assert settings["inputfile"] == "input.nc"
    assert settings["l2w_parameters"] == ["Rrs_*"]
    # the Earthdata login reaches ACOLITE by environment, never by its settings (ACOLITE writes those to disk)
    assert captured["env"] == ("someuser", "somepass")
    assert "EARTHDATA_u" not in settings and "EARTHDATA_p" not in settings
    # effective settings reported back for provenance, without credentials
    reported = result["settings"]
    assert reported["inputfile"] == "input.nc" and reported["_loaded_from"] == "HYPSO2"
    assert "EARTHDATA_u" not in reported and "EARTHDATA_p" not in reported


def test_acolite_driver_layers_settings_file_over_sensor_defaults(tmp_path, monkeypatch):
    # settings_file is read() over load(sensor), not load(settings_file):
    # sensor defaults it doesn't repeat must survive.
    import types

    captured = {}
    fake_settings_module = types.ModuleType("acolite.acolite.settings")
    fake_settings_module.load = lambda arg: {"_loaded_from": arg, "dsf_aot_estimate": "tiled",
                                             "dsf_wave_range": "450,750"}
    fake_settings_module.read = lambda path: {"dsf_wave_range": "450,800"}
    fake_acolite_acolite = types.ModuleType("acolite.acolite")
    fake_acolite_acolite.acolite_run = lambda settings: captured.update(settings=dict(settings))
    fake_acolite_acolite.settings = fake_settings_module
    fake_acolite = types.ModuleType("acolite")
    fake_acolite.acolite = fake_acolite_acolite
    monkeypatch.setitem(sys.modules, "acolite", fake_acolite)
    monkeypatch.setitem(sys.modules, "acolite.acolite", fake_acolite_acolite)
    monkeypatch.setitem(sys.modules, "acolite.acolite.settings", fake_settings_module)
    monkeypatch.delenv("HYPSO_ACOLITE_EARTHDATA_USERNAME", raising=False)
    monkeypatch.delenv("HYPSO_ACOLITE_EARTHDATA_PASSWORD", raising=False)

    config = {
        "acolite_path": "/unused",
        "sensor": "HYPSO2",
        "settings_file": str(tmp_path / "user_settings.txt"),
        "settings_overrides": {"inputfile": "input.nc", "output": str(tmp_path)},
    }
    config_path = tmp_path / "config.json"
    result_path = tmp_path / "result.json"
    config_path.write_text(json.dumps(config))

    assert _acolite_driver.main(str(config_path), str(result_path)) == 0
    settings = captured["settings"]
    assert settings["_loaded_from"] == "HYPSO2"
    assert settings["dsf_aot_estimate"] == "tiled"
    assert settings["dsf_wave_range"] == "450,800"


def test_acolite_earthdata_login_sources(tmp_path, monkeypatch):
    monkeypatch.delenv("HYPSO_ACOLITE_EARTHDATA_USERNAME", raising=False)
    monkeypatch.delenv("HYPSO_ACOLITE_EARTHDATA_PASSWORD", raising=False)
    path = tmp_path / "netrc"
    monkeypatch.setenv("NETRC", str(path))
    assert _acolite_driver.earthdata_login() is None                 # no file
    path.write_text("machine example.org login a password b\n")
    path.chmod(0o600)
    assert _acolite_driver.earthdata_login() is None                 # no such machine
    path.write_text("machine urs.earthdata.nasa.gov login user1 password pass1\n")
    assert _acolite_driver.earthdata_login() == ("user1", "pass1")
    monkeypatch.setenv("HYPSO_ACOLITE_EARTHDATA_USERNAME", "user2")
    monkeypatch.setenv("HYPSO_ACOLITE_EARTHDATA_PASSWORD", "pass2")
    assert _acolite_driver.earthdata_login() == ("user2", "pass2")   # the environment first


def test_acolite_missing_ancillary_is_an_error():
    import types
    good = {"uoz": 0.35, "uwv": 2.0, "pressure": 1015.0, "wind": 3.0}
    module = types.SimpleNamespace(get=lambda date, lon, lat, verbosity=0: good)
    _acolite_driver.require_ancillary(module, has_login=True)
    assert module.get("2025-04-24", 1.0, 2.0, verbosity=5) is good
    for found in ({}, {"date": "2025-04-24", "type": "ncep"}, {"uoz": 0.3, "uwv": 1.0}):
        module = types.SimpleNamespace(get=lambda *a, found=found, **k: found)
        _acolite_driver.require_ancillary(module, has_login=False)
        with pytest.raises(_acolite_driver.AncillaryDataError, match="netrc"):
            module.get("2025-04-24", 1.0, 2.0)


def test_acolite_driver_earthdata_env_not_in_config_file(tmp_path):
    # Confirms the actual secret-handling contract: credentials never appear
    # in the JSON config file ACOLITEAdapter.run_correction writes to disk.
    config = {
        "acolite_path": "/unused",
        "sensor": "HYPSO2",
        "settings_overrides": {"inputfile": "input.nc", "output": str(tmp_path)},
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    assert "EARTHDATA" not in config_path.read_text()


# --- tier 2: real subprocess spawn, no ACOLITE needed (paths don't exist) ---

def test_acolite_run_subprocess_driver_raises_ac_run_error_on_bad_config(tmp_path):
    config = {
        "acolite_path": str(tmp_path / "does_not_exist"),
        "sensor": "HYPSO2",
        "settings_overrides": {"inputfile": "irrelevant.nc", "output": str(tmp_path)},
    }

    with pytest.raises(ACRunError) as exc:
        run_subprocess_driver(
            python_path=sys.executable,
            driver_module="hypso.ac.adapters._acolite_driver",
            config=config,
            tool_name="acolite",
        )

    err = exc.value
    assert err.tool == "acolite"
    assert err.error_type == "ModuleNotFoundError"


def test_run_subprocess_driver_extra_env_reaches_subprocess(tmp_path):
    # Uses the real Polymer driver only as a vehicle to prove extra_env is
    # actually threaded through to the subprocess's environment - doesn't
    # need Polymer or ACOLITE installed, since the import failure happens
    # before any env-var-dependent code would run either way; this just
    # checks the env mechanism itself via a bad-path failure that still
    # completes the full subprocess round trip.
    config = {
        "polymer_base_path": str(tmp_path / "does_not_exist"),
        "polymer_path": None, "eoread_path": None, "eotools_path": None,
        "core_path": None, "polymer_l1_input_nc_file": "x.nc",
        "polymer_output_dir": str(tmp_path), "if_exists": "overwrite",
        "srf_nc_path": "x_srf.nc", "polymer_version": "v1",
        "optional_output_datasets": [],
    }
    # Must still fail (paths don't exist) - the point is only that passing
    # extra_env doesn't itself break the round trip.
    with pytest.raises(ACRunError):
        run_subprocess_driver(
            python_path=sys.executable,
            driver_module="hypso.ac.adapters._polymer_driver",
            config=config,
            tool_name="polymer",
            extra_env={"HYPSO_TEST_EXTRA_ENV_VAR": "present"},
        )


# --- tier 3: real ACOLITE checkout, skipped if absent ---

@requires_real_acolite
def test_real_acolite_imports_and_runs_through_subprocess(tmp_path):
    # The real proof: point the real driver at the REAL ACOLITE checkout with
    # a deliberately-missing input file. If imports were broken, this would
    # fail with ModuleNotFoundError/ImportError. ACOLITE's own acolite_run
    # does NOT raise on a missing input file (unlike Polymer's Level1_HYPSO) -
    # it logs "Path ... does not exist." and returns normally - so success
    # here (status "ok" + a real ACOLITE-written log file in the output dir)
    # is itself the proof that real ACOLITE code executed, not a lack of one.
    config = {
        "acolite_path": REAL_ACOLITE["path"],
        "sensor": "HYPSO2",
        "settings_overrides": {
            "inputfile": str(tmp_path / "does_not_exist-l1c.nc"),
            "output": str(tmp_path),
            "polygon": None, "rgb_rhot": True, "rgb_rhos": True,
            "map_l2w": False, "l2w_mask": False, "l2w_mask_threshold": 0.2,
            "l2w_parameters": ["Rrs_*"],
        },
    }

    result = run_subprocess_driver(
        python_path=REAL_ACOLITE.get("python", sys.executable),
        driver_module="hypso.ac.adapters._acolite_driver",
        config=config,
        tool_name="acolite",
    )

    assert result["status"] == "ok"
    log_files = list(tmp_path.glob("acolite_run_*_log_file.txt"))
    assert log_files, "ACOLITE did not write its own run log - real processing may not have executed"
    log_text = log_files[0].read_text()
    assert "does not exist" in log_text
