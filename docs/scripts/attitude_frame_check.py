"""Direct against indirect georeferencing, with the ADCS attitude read as TEME or as GCRS.

    PYTHONPATH=hypso python docs/scripts/attitude_frame_check.py OUT.csv LIST.txt [--workers 4]

LIST.txt has one library capture directory per line (``capture.json`` and a ``*.L1C.nc``
with ``georeferencing = indirect``). The indirect (GCP) coordinates are the reference.

Per capture, on a grid of frames and samples:

- ``roll_<frame>_deg``, ``pitch_<frame>_deg``: median angle from the direct line of sight
  to the line of sight to the indirect ground point, about body x (the boresight roll that
  would make the two agree) and about body y (along track), with the attitude in that frame;
- ``err_<config>_km``: median distance on the ground from the direct to the indirect pixel,
  and its across-track (``xt``, along body y) and along-track (``at``) components, for

  - ``old``: TEME, roll 0 (the package before 26.12);
  - ``gcrs0``: GCRS, roll 0 (the frame change alone);
  - ``new``: GCRS, the satellite's ``boresight_roll_deg`` (26.12).

Ground points are on the ellipsoid (height 0), so terrain adds a little error over land.
Used by docs/scripts/attitude_frame_figures.py for docs/geometry.rst.
"""
import argparse
import csv
import json
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr
from pyproj import Transformer

from hypso.geometry import frame_axes_itrs, pixel_view_directions
from hypso.processing import capture_params
from hypso.processing.georeference import _framepose

warnings.filterwarnings("ignore")
A, B = 6378137.0, 6378137.0 * (1 - 1 / 298.257223563)
TO_ECEF = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
FRAME_STEP, SAMPLE_STEP = 20, 40


def ellipsoid_hit(pos, dirs):
    """First intersection of rays ``pos + t * dirs`` with the WGS84 ellipsoid; NaN if none.
    pos (frames, 3), dirs (frames, samples, 3)."""
    s = np.array([1 / A, 1 / A, 1 / B])
    p, d = pos[:, None, :] * s, dirs * s
    a, b, c = (d * d).sum(-1), 2 * (p * d).sum(-1), (p * p).sum(-1) - 1
    disc = b * b - 4 * a * c
    t = (-b - np.sqrt(np.where(disc >= 0, disc, np.nan))) / (2 * a)
    return pos[:, None, :] + t[..., None] * dirs


def about_x_y(vec, bx, by, bz):
    """Angles (deg) of directions about body x (in the y-z plane, + turns z towards -y) and
    about body y."""
    x, y, z = (np.einsum("...k,...k->...", vec, b[:, None, :]) for b in (bx, by, bz))
    return np.degrees(np.arctan2(-y, z)), np.degrees(np.arcsin(np.clip(x / np.linalg.norm(vec, axis=-1), -1, 1)))


def one(capture_dir):
    d = Path(capture_dir)
    meta = json.loads((d / "capture.json").read_text())["properties"]
    l1c = min(d.glob("*.L1C.nc"), key=lambda p: len(p.name))     # the plain L1C, not a variant
    tree = xr.open_datatree(l1c)
    if tree["metadata/processing/georeference"].attrs.get("georeferencing") != "indirect":
        return None
    params = capture_params(tree)
    pose = _framepose(tree, params)
    frames = np.arange(0, pose.shape[0], FRAME_STEP)
    samples = np.arange(0, params.image_height, SAMPLE_STEP)
    lat = tree["latitude"].values[np.ix_(frames, samples)]
    lon = tree["longitude"].values[np.ix_(frames, samples)]
    truth = np.stack(TO_ECEF.transform(lon, lat, np.zeros_like(lat)), -1)
    roll_sat = params.sensor_profile.boresight_roll_deg
    row = dict(capture=d.name, sat_id=params.sat_id, datetime=meta["datetime"],
               latitude=float(np.nanmedian(lat)), longitude=float(np.nanmedian(lon)),
               image_height=params.image_height, frames=pose.shape[0], roll_profile_deg=roll_sat)
    for frame in ("teme", "gcrs"):
        campos, bx, bz = frame_axes_itrs(pose[frames], attitude_frame=frame)
        by = np.cross(bz, bx)
        los_truth = truth - campos[:, None, :]
        los_truth /= np.linalg.norm(los_truth, axis=-1, keepdims=True)
        model = pixel_view_directions(bx, bz, samples, params.y_start, params.sample_div)
        dx = about_x_y(los_truth, bx, by, bz)[0] - about_x_y(model, bx, by, bz)[0]
        dy = about_x_y(los_truth, bx, by, bz)[1] - about_x_y(model, bx, by, bz)[1]
        row[f"roll_{frame}_deg"] = float(np.nanmedian(dx))
        row[f"pitch_{frame}_deg"] = float(np.nanmedian(dy))
        row[f"roll_{frame}_spread_deg"] = float(np.nanstd(dx))
        configs = {"old": 0.0} if frame == "teme" else {"gcrs0": 0.0, "new": roll_sat}
        for name, roll in configs.items():
            dirs = pixel_view_directions(bx, bz, samples, params.y_start, params.sample_div,
                                         boresight_offset_deg=roll)
            diff = truth - ellipsoid_hit(campos, dirs)          # direct -> indirect, metres
            row[f"err_{name}_km"] = float(np.nanmedian(np.linalg.norm(diff, axis=-1)) / 1e3)
            row[f"err_{name}_xt_km"] = float(np.nanmedian(np.einsum("fsk,fk->fs", diff, by)) / 1e3)
            row[f"err_{name}_at_km"] = float(np.nanmedian(np.einsum("fsk,fk->fs", diff, bx)) / 1e3)
    return row


def safe(capture_dir):
    try:
        return one(capture_dir)
    except Exception as e:                                       # a broken capture is skipped, not fatal
        return {"capture": Path(capture_dir).name, "error": f"{type(e).__name__}: {str(e)[:120]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("list")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    dirs = [line.strip() for line in Path(args.list).read_text().splitlines() if line.strip()]
    rows, failed = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, r in enumerate(pool.map(safe, dirs, chunksize=4)):
            if r is None:
                continue
            (failed if "error" in r else rows).append(r)
            if i % 50 == 0:
                print(f"{i}/{len(dirs)}", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} captures, {len(failed)} failed")
    for r in failed[:20]:
        print("FAILED", r["capture"], r["error"])


if __name__ == "__main__":
    main()
