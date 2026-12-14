"""Where the along-track error of direct georeferencing comes from.

    PYTHONPATH=hypso python docs/scripts/along_track_check.py OUT.csv LIST.txt [--workers 4]

LIST.txt as for attitude_frame_check.py (library capture directories with an indirect L1C).
Direct georeferencing as in 26.12 (GCRS attitude, the satellite's boresight roll); the indirect
(GCP) coordinates are the reference. Per capture:

- ``at_rebuilt_km`` / ``at_recorded_km``: median along-track distance (along body x) from
  direct to indirect, with the frame times rebuilt from the frame rate (what
  ``interpolate_at_frame`` does) and with the recorded frame timestamps (``framerate=0``);
  ``xt_*`` the same across track;
- ``at_start_km``, ``at_end_km``: the along-track error over the first and last fifth of the
  frames (a drift points at a time scale or attitude-rate error, a constant at an offset);
- ``speed_kms``: speed of the boresight footprint along body x on the ground;
  ``dt_rebuilt_s``: the along-track error as a time offset (error / speed);
- ``rec_minus_rebuilt_start_s``, ``..._end_s``: recorded minus rebuilt frame time;
  ``frame_interval_jitter_ms``: spread of the recorded frame intervals;
- ``at_motion_km``: the along-track error along the direction of motion (+ = the true
  position is ahead of the direct one); ``look_forward``: body z points ahead of nadir;
  ``body_pitch_deg``: angle of nadir from body z about body y (signed, body-fixed);
- ``srv_minus_onboard_s``: median server minus onboard frame timestamp, if both are stored;
- ``off_nadir_deg``: mean angle of body z from nadir; ``pitch_rate_dps``: mean rate of change
  of that angle; ``adcs_max_gap_s``, ``adcs_in_window``: ADCS sampling during the capture.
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

from hypso.geometry import frame_axes_itrs, interpolate_at_frame_nc, pixel_view_directions
from hypso.processing import capture_params

from attitude_frame_check import ellipsoid_hit

warnings.filterwarnings("ignore")
TO_ECEF = Transformer.from_crs("EPSG:4979", "EPSG:4978", always_xy=True)
FRAME_STEP, SAMPLE_STEP = 10, 60


def poses(tree, params):
    adcs = tree["metadata/adcs"].to_dataset(inherit=False)
    adcs = {k: adcs[k].values.copy() for k in adcs.data_vars}
    timing = tree["metadata/timing"].to_dataset(inherit=False)
    ts = (timing["timestamps_srv"] if "timestamps_srv" in timing else timing["timestamps"]).values.astype(float)
    srv_minus_onboard = (float(np.median(timing["timestamps_srv"].values.astype(float) - timing["timestamps"].values.astype(float)))
                         if "timestamps_srv" in timing and "timestamps" in timing else float("nan"))
    cfg = params.capture_config
    # interpolate_at_frame overwrites the timestamps it is given: pass copies
    rebuilt = interpolate_at_frame_nc(adcs, ts.copy(), framerate=cfg["framerate"], exposure=cfg["exposure"])
    recorded = interpolate_at_frame_nc(adcs, ts.copy(), framerate=0)
    return adcs, ts, rebuilt, recorded, srv_minus_onboard


def errors(pose, params, truth, frames, samples):
    """Along- and across-track error (m), (frames, samples), and the frame axes."""
    campos, bx, bz = frame_axes_itrs(pose[frames])
    by = np.cross(bz, bx)
    dirs = pixel_view_directions(bx, bz, samples, params.y_start, params.sample_div,
                                 boresight_offset_deg=params.sensor_profile.boresight_roll_deg)
    diff = truth - ellipsoid_hit(campos, dirs)
    return np.einsum("fsk,fk->fs", diff, bx), np.einsum("fsk,fk->fs", diff, by), campos, bx, bz


def one(capture_dir):
    d = Path(capture_dir)
    tree = xr.open_datatree(min(d.glob("*.L1C.nc"), key=lambda p: len(p.name)))
    if tree["metadata/processing/georeference"].attrs.get("georeferencing") != "indirect":
        return None
    params = capture_params(tree)
    adcs, ts, rebuilt, recorded, srv_minus_onboard = poses(tree, params)
    if isinstance(rebuilt, int) or isinstance(recorded, int):
        return {"capture": d.name, "error": "ADCS does not cover the frames"}
    n = rebuilt.shape[0]
    frames = np.arange(0, n, FRAME_STEP)
    samples = np.arange(0, params.image_height, SAMPLE_STEP)
    lat = tree["latitude"].values[np.ix_(frames, samples)]
    lon = tree["longitude"].values[np.ix_(frames, samples)]
    truth = np.stack(TO_ECEF.transform(lon, lat, np.zeros_like(lat)), -1)

    at_rb, xt_rb, campos, bx, bz = errors(rebuilt, params, truth, frames, samples)
    at_rc, xt_rc, *_ = errors(recorded, params, truth, frames, samples)

    # footprint speed along body x, from the boresight ground points
    ground = ellipsoid_hit(campos, bz[:, None, :])[:, 0, :]
    dt = np.diff(rebuilt[frames, 0])
    vel = np.diff(ground, axis=0) / dt[:, None]
    speed = np.median(np.einsum("fk,fk->f", vel, bx[:-1]))
    fifth = max(1, len(frames) // 5)

    up = campos / np.linalg.norm(campos, axis=1, keepdims=True)
    off_nadir = np.degrees(np.arccos(np.clip(-np.einsum("fk,fk->f", bz, up), -1, 1)))
    t_frames = rebuilt[frames, 0]
    pitch_rate = np.median(np.diff(off_nadir) / np.diff(t_frames))
    t_adcs = adcs["timestamps"]
    inside = (t_adcs >= rebuilt[0, 0] - 1) & (t_adcs <= rebuilt[-1, 0] + 1)
    gaps = np.diff(t_adcs[inside]) if inside.sum() > 1 else np.array([np.nan])
    rec_int = np.diff(ts)
    meta = json.loads((d / "capture.json").read_text())["properties"]
    nadir = -up
    body_pitch = np.degrees(np.arctan2(np.einsum("fk,fk->f", nadir, bx), np.einsum("fk,fk->f", nadir, bz)))
    motion = np.sign(speed)                      # +1: body x points along the motion
    look_forward = float(np.median(np.einsum("fk,fk->f", bz, bx))) * motion > 0
    descending = float((campos[-1] - campos[0]) @ np.array([0, 0, 1.0])) < 0

    return dict(capture=d.name, sat_id=params.sat_id, datetime=meta["datetime"],
                latitude=float(np.nanmedian(lat)), descending=descending, frames=n,
                framerate=float(params.capture_config["framerate"]), exposure_ms=float(params.capture_config["exposure"]),
                at_rebuilt_km=float(np.nanmedian(at_rb)) / 1e3, at_recorded_km=float(np.nanmedian(at_rc)) / 1e3,
                xt_rebuilt_km=float(np.nanmedian(xt_rb)) / 1e3, xt_recorded_km=float(np.nanmedian(xt_rc)) / 1e3,
                at_start_km=float(np.nanmedian(at_rb[:fifth])) / 1e3, at_end_km=float(np.nanmedian(at_rb[-fifth:])) / 1e3,
                at_motion_km=float(np.nanmedian(at_rb)) / 1e3 * motion, look_forward=bool(look_forward),
                body_pitch_deg=float(np.median(body_pitch)), srv_minus_onboard_s=srv_minus_onboard,
                speed_kms=float(speed) / 1e3, dt_rebuilt_s=float(np.nanmedian(at_rb) / speed),
                rec_minus_rebuilt_start_s=float(recorded[0, 0] - rebuilt[0, 0]),
                rec_minus_rebuilt_end_s=float(recorded[-1, 0] - rebuilt[-1, 0]),
                frame_interval_ms=float(np.median(rec_int) * 1e3),
                frame_interval_jitter_ms=float(np.std(rec_int) * 1e3),
                off_nadir_deg=float(np.median(off_nadir)), pitch_rate_dps=float(pitch_rate),
                adcs_in_window=int(inside.sum()), adcs_max_gap_s=float(np.nanmax(gaps)))


def safe(capture_dir):
    try:
        return one(capture_dir)
    except Exception as e:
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
            if i % 100 == 0:
                print(f"{i}/{len(dirs)}", flush=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} captures, {len(failed)} failed")
    for r in failed[:10]:
        print("FAILED", r["capture"], r["error"])


if __name__ == "__main__":
    main()
