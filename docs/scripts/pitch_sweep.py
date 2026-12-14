"""Direct against indirect (GCP) georeferencing for a range of boresight pitches.

For each library capture with indirect coordinates (its L1C), the lines of
sight are built with the profile's roll and GCRS attitude, then rotated about
body y by each pitch in PITCHES (positive tilts them ahead, towards body +x),
and met with the ellipsoid. Per capture and pitch it keeps the median distance
to the indirect coordinates and the median along-track part (km).

    PYTHONPATH=hypso python docs/scripts/pitch_sweep.py capture_dirs.txt sweep.json

capture_dirs.txt lists capture directories, one per line. Then the summary per
satellite (captures with distance under 30 km at pitch 0, the cut used for the
roll):

    python docs/scripts/pitch_sweep.py --summary sweep.json

The rows are per capture and stay out of the repository.
"""
import sys, json, warnings
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, xarray as xr
sys.path.insert(0, "docs/scripts")
warnings.filterwarnings("ignore")
from attitude_frame_check import ellipsoid_hit, TO_ECEF
from hypso.geometry import frame_axes_itrs, pixel_view_directions
from hypso.geometry.utils import rotate_axis_angle
from hypso.processing import capture_params
from hypso.processing.georeference import _framepose
PITCHES = np.round(np.arange(-1.2, 0.81, 0.05), 3)


def one(d):
    try:
        d = Path(d)
        tree = xr.open_datatree(min(d.glob("*.L1C.nc"), key=lambda p: len(p.name)))
        if tree["metadata/processing/georeference"].attrs.get("georeferencing") != "indirect":
            return None
        p = capture_params(tree); pose = _framepose(tree, p)
        fr = np.arange(0, pose.shape[0], 20); sm = np.arange(0, p.image_height, 40)
        lat = tree["latitude"].values[np.ix_(fr, sm)]; lon = tree["longitude"].values[np.ix_(fr, sm)]
        truth = np.stack(TO_ECEF.transform(lon, lat, np.zeros_like(lat)), -1)
        campos, bx, bz = frame_axes_itrs(pose[fr], attitude_frame="gcrs")
        by = np.cross(bz, bx)
        dirs = pixel_view_directions(bx, bz, sm, p.y_start, p.sample_div,
                                     boresight_offset_deg=p.sensor_profile.boresight_roll_deg)
        out = dict(capture=d.name, sat=p.sat_id, err={}, at={})
        for pitch in PITCHES:
            th = np.radians(pitch)
            # rotate every line of sight about body y: z -> z cos + x sin (towards +x for th > 0)
            dd = dirs * np.cos(th) + np.cross(by[:, None, :], dirs) * np.sin(th) \
                 + by[:, None, :] * np.einsum("fsk,fk->fs", dirs, by)[..., None] * (1 - np.cos(th))
            diff = truth - ellipsoid_hit(campos, dd)
            out["err"][str(pitch)] = float(np.nanmedian(np.linalg.norm(diff, axis=-1)) / 1e3)
            out["at"][str(pitch)] = float(np.nanmedian(np.einsum("fsk,fk->fs", diff, bx)) / 1e3)
        return out
    except Exception as e:
        return dict(capture=Path(d).name, error=str(e)[:100])

def summary(path):
    rows = [r for r in json.load(open(path)) if "error" not in r]
    for sat in sorted({r["sat"] for r in rows}):
        rs = [r for r in rows if r["sat"] == sat and r["err"]["0.0"] < 30]
        keys = sorted(rs[0]["err"], key=float)
        err = np.array([[r["err"][k] for k in keys] for r in rs])
        best_common = int(np.argmin(np.median(err, 0)))
        best_each = np.array([float(keys[i]) for i in err.argmin(1)])
        k0 = keys.index("0.0")
        print(f"{sat}: {len(rs)} captures; median km at pitch 0 {np.median(err[:, k0]):.2f}, "
              f"at {keys[best_common]} {np.median(err[:, best_common]):.2f}; best pitch per capture "
              f"median {np.median(best_each):+.2f}, middle half {np.percentile(best_each, 25):+.2f} "
              f"to {np.percentile(best_each, 75):+.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary(sys.argv[2]); sys.exit()
    dirs = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    with ProcessPoolExecutor(4) as ex:
        rows = [r for r in ex.map(one, dirs, chunksize=4) if r]
    json.dump(rows, open(sys.argv[2], "w"))
    print(len(rows), "rows;", sum("error" in r for r in rows), "errors")
