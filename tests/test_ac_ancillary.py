"""ac_ancillary of ACOLITE, OC-SMART (and POLYMER's fixed text): where each method's ozone, water vapour, pressure and
wind came from, "none: ..." when it used fixed values."""
import netCDF4

from hypso.processing.atmospheric import acolite_ancillary_label, ocsmart_ancillary_label


def l2r(path, **attrs):
    with netCDF4.Dataset(path, "w") as f:
        f.setncatts({"uoz_default": 0.3, "uwv_default": 1.5, "pressure_default": 1013.25, "ancillary_type": "GMAO_MERRA2_MET", **attrs})
    return path


def test_acolite(tmp_path):
    used = acolite_ancillary_label(l2r(tmp_path / "a_L2R.nc", uoz=0.3048, uwv=4.7265, pressure=1009.23, wind=1.67))
    assert used == "GMAO (ACOLITE); ozone 0.305 cm-atm, water vapour 4.73 g cm-2, pressure 1009.2 hPa, wind 1.7 m s-1"
    defaults = acolite_ancillary_label(l2r(tmp_path / "b_L2R.nc", uoz=0.3, uwv=1.5, pressure=1013.25, wind=2.0))
    assert defaults.startswith("none: ACOLITE defaults; ozone 0.300 cm-atm, water vapour 1.50")      # the label says MERRA-2: not trusted
    assert acolite_ancillary_label(l2r(tmp_path / "c_L2R.nc")).startswith("unknown")


def test_ocsmart(tmp_path):
    anc = tmp_path / "anc"
    anc.mkdir()
    (anc / "GMAO_IT.20261218T140000.MET.NRT.nc").write_bytes(b"x")
    (anc / "GMAO_IT.20261218T150000.MET.NRT.nc").write_bytes(b"x")
    lines = ["Ozone & MET file GMAO_MERRA2.20261218T140000.MET.nc not found on local drive, downloading from NASA OBPG ...\n",
             "MERRA2 refined ancillary data unavailable, downloading MERRA2 IT NRT ancillary data ... \n",
             "Ozone & Met file GMAO_IT.20261218T150000.MET.NRT.nc located on local drive.\n",
             "request /getfile/GMAO_IT.20261218T140000.MET.NRT.nc\n"]
    assert ocsmart_ancillary_label(lines, anc) == "GMAO GEOS-IT (near real time) (OC-SMART)"        # MERRA-2 named, not there
    (anc / "GMAO_MERRA2.20261218T140000.MET.nc").write_bytes(b"x")
    assert ocsmart_ancillary_label(lines, anc) == "GMAO GEOS-IT (near real time) + GMAO MERRA-2 (OC-SMART)"
    assert ocsmart_ancillary_label(["Reading Ozone data ...\n"], anc).startswith("unknown")
