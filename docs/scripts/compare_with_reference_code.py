"""Direct georeferencing of this branch against the legacy code (original, and with the GCRS patch).

    PYTHONPATH=hypso python docs/scripts/compare_with_reference_code.py OUT.csv CAPTURE_DIR [...]
        [--workers 4] [--list LIST.txt]

The two legacy implementations are frozen in the package, in :mod:`hypso.geometry.legacy`
(made from git: ``hypso/hypso/geometry/geometry.py`` at ``03b604be^``, and the same with the
patch applied verbatim):

- ``original``: :func:`legacy.direct_georeference_teme`, attitude read as TEME, no boresight
  roll. Compared with this branch run with ``attitude_frame="teme"`` and roll 0: the two must
  agree to rounding (the refactor and the frame option change nothing).
- ``patched``: :func:`legacy.direct_georeference_gcrs`, the GCRS patch (December
  2026): body axes read as GCRS, body z tilted by the roll. Compared with this branch as
  ``georeference_l1b`` runs it: GCRS and the sensor profile's ``boresight_roll_deg``. Both get
  the profile's roll, so the comparison tests the code, not the roll value (the patch's own
  per-satellite rolls were -0.98 for HYPSO-2 and 0 for HYPSO-1; HYPSO-1 is -0.58 since 26.12.2).

Both are run on the same frame pose (``processing.georeference._framepose``) on full
captures. A capture directory is a library capture with an L1C (``*.L1C.nc``); captures with
spatial subsampling are skipped (the legacy code has no ``row_step``). Per capture and
comparison: largest latitude and longitude difference (degrees), largest ground distance
(metres), largest camera-position difference, run times, and each version's median distance
to the indirect (GCP) coordinates when the L1C has them. tests/test_attitude_frame.py runs the
same comparison on a synthetic pose.
"""
import argparse
import csv
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr

warnings.filterwarnings("ignore")


def distance_m(lat_a, lon_a, lat_b, lon_b):
    """Ground distance (m) between two coordinate grids, local flat-Earth (fine below km)."""
    return np.hypot((lat_a - lat_b) * 111.32e3, (lon_a - lon_b) * 111.32e3 * np.cos(np.radians(lat_b)))


def compare_capture(capture_dir):
    import hypso.geometry as hg
    from hypso.geometry import legacy
    from hypso.processing import capture_params
    from hypso.processing.georeference import _framepose

    d = Path(capture_dir)
    tree = xr.open_datatree(min(d.glob("*.L1C.nc"), key=lambda p: len(p.name)))
    params = capture_params(tree)
    if params.sample_div != 1:
        return [dict(capture=d.name, sat_id=params.sat_id, comparison="skipped",
                     note="sample_div != 1: the legacy code has no row_step")]
    pose = _framepose(tree, params)
    georef = tree["metadata/processing/georeference"].attrs.get("georeferencing")
    indirect = (tree["latitude"].values, tree["longitude"].values) if georef == "indirect" else None
    profile = params.sensor_profile
    kw = dict(image_height=params.image_height, aoi_offset=params.y_start)
    kwb = dict(kw, ground_surface="ellipsoid")       # the legacy code intersects with the ellipsoid

    cases = [
        ("original vs branch(teme, roll 0)",
         lambda: legacy.direct_georeference_teme(pose.copy(), **kw),
         lambda: hg.direct_georeference(pose.copy(), **kwb, attitude_frame="teme", boresight_offset_deg=0.0)),
        ("patched vs branch(profile)",
         lambda: legacy.direct_georeference_gcrs(pose.copy(), **kw, boresight_roll_deg=profile.boresight_roll_deg),
         lambda: hg.direct_georeference(pose.copy(), **kwb, attitude_frame=profile.attitude_frame,
                                        boresight_offset_deg=profile.boresight_roll_deg)),
    ]
    rows = []
    for name, run_ref, run_branch in cases:
        t0 = time.time(); lat_r, lon_r, geo_r = run_ref()
        t1 = time.time(); lat_b, lon_b, geo_b = run_branch()
        t2 = time.time()
        if isinstance(lat_r, int) or isinstance(lat_b, int):
            rows.append(dict(capture=d.name, sat_id=params.sat_id, comparison=name,
                             note=f"off the Earth: reference {isinstance(lat_r, int)}, branch {isinstance(lat_b, int)}"))
            continue
        row = dict(capture=d.name, sat_id=params.sat_id, comparison=name,
                   max_dlat_deg=float(np.abs(lat_b - lat_r).max()),
                   max_dlon_deg=float(np.abs(lon_b - lon_r).max()),
                   max_distance_m=float(distance_m(lat_b, lon_b, lat_r, lon_r).max()),
                   max_campos_diff_m=float(np.abs(geo_b[0] - geo_r[0]).max()),
                   time_reference_s=round(t1 - t0, 1), time_branch_s=round(t2 - t1, 1), note="")
        if indirect is not None:
            row["to_indirect_reference_km"] = float(np.median(distance_m(lat_r, lon_r, *indirect)) / 1e3)
            row["to_indirect_branch_km"] = float(np.median(distance_m(lat_b, lon_b, *indirect)) / 1e3)
        rows.append(row)
    return rows


def _worker(capture_dir):
    try:
        return compare_capture(capture_dir)
    except Exception as e:
        return [dict(capture=Path(capture_dir).name, comparison="failed", note=f"{type(e).__name__}: {str(e)[:150]}")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out", help="CSV to write")
    ap.add_argument("captures", nargs="*", help="library capture directories")
    ap.add_argument("--list", help="file with one capture directory per line")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tolerance-m", type=float, default=0.001,
                    help="largest ground difference that still counts as identical (default 1 mm)")
    args = ap.parse_args()
    dirs = list(args.captures)
    if args.list:
        dirs += [line.strip() for line in Path(args.list).read_text().splitlines() if line.strip()]
    if not dirs:
        ap.error("no captures given")

    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for capture_rows in pool.map(_worker, dirs):
            for r in capture_rows:
                rows.append(r)
                if "max_distance_m" in r:
                    ok = "OK  " if r["max_distance_m"] <= args.tolerance_m else "DIFF"
                    extra = (f"  to indirect {r['to_indirect_reference_km']:.3f} / {r['to_indirect_branch_km']:.3f} km"
                             if "to_indirect_branch_km" in r else "")
                    print(f"{ok} {r['capture']:42s} {r['comparison']:34s} max {r['max_distance_m'] * 1e3:9.3f} mm"
                          f"  ({r['time_reference_s']:.0f} s / {r['time_branch_s']:.0f} s){extra}", flush=True)
                else:
                    print(f"---- {r['capture']:42s} {r.get('comparison', '')}: {r.get('note', '')}", flush=True)
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("capture", "sat_id", "comparison"), k))
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    compared = [r for r in rows if "max_distance_m" in r]
    bad = [r for r in compared if r["max_distance_m"] > args.tolerance_m]
    print(f"\n{len(compared)} comparisons, {len(bad)} above {args.tolerance_m * 1e3:g} mm; written to {args.out}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
