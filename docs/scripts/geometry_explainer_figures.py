"""Explainer figures for docs/geometry.rst: what direct georeferencing does, step by step.

    PYTHONPATH=hypso python docs/scripts/geometry_explainer_figures.py [CAPTURE_DIR]

Writes into docs/figures/geometry/:

- ``pipeline.png``: the chain from ADCS telemetry to pixel coordinates, one box per function,
  with the frame every quantity is in;
- ``frames_3d.png``: the reference frames (ITRS, GCRS, TEME) around the Earth with a real
  capture's satellite position, orbit and line of sight, and the body axes and slit at the
  satellite;
- ``utils.png``: one panel per helper (``interpolate_at_frame``, ``mat_from_quat``,
  ``rotate_axis_angle``, ``pixel_index_to_angle``, ``ellipsoid_line_intersection``,
  ``ray_tangent_point``, the five-sample interpolation of ``direct_georeference`` and
  ``ecef_to_lat_lon_alt``).

The capture (default: the Adelaide HYPSO-2 capture of 2026-11-24 in the library) supplies the
real pose; everything else is drawn from the package's own functions.
"""
import math as m
import sys
import warnings
from pathlib import Path

import astropy.coordinates as ac
import astropy.time as at
import astropy.units as u
import matplotlib.pyplot as plt
import numpy as np
import scipy.interpolate as si
import xarray as xr
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch
from pyproj import Transformer
from scipy.spatial.transform import Rotation

from hypso.geometry import (HYPSO_FOV_DEG, direct_georeference, frame_axes_itrs,
                            pixel_view_directions)
from hypso.geometry.geometry import hypso_height_sensor, pixel_index_to_angle
from hypso.geometry.utils import mat_from_quat, ray_tangent_point, rotate_axis_angle
from hypso.processing import capture_params
from hypso.processing.georeference import _framepose

from attitude_frame_check import ellipsoid_hit

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parents[1] / "figures" / "geometry"
EXAMPLE = "/home/camerop/HYPSO/library/captures/2026/2026_11/adelaide_2026-11-24T00-49-21Z"
TO_LLA = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)

# Body axes keep the x/y/z = red/green/blue habit; the rest uses the reference palette in its
# fixed order (blue, orange, aqua) and the text inks.
BX, BY, BZ = "#ec4647", "#008a17", "#257de0"
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
REF, MUTED, FAINT = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": REF, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#ececec",
                     "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 160})


def load(capture_dir):
    d = Path(capture_dir)
    l1c = min(d.glob("*.L1C.nc"), key=lambda p: len(p.name))
    tree = xr.open_datatree(l1c)
    params = capture_params(tree)
    adcs = tree["metadata/adcs"].to_dataset(inherit=False)
    adcs = {k: adcs[k].values.copy() for k in adcs.data_vars}
    pose = _framepose(tree, params)
    return d.name, tree, params, adcs, pose


# --------------------------------------------------------------------------------------------
# pipeline.png

def box(ax, x, y, w, h, title, body, color, fc="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012",
                                ec=color, fc=fc, lw=1.5))
    ax.text(x + 0.012, y + h - 0.012, title, ha="left", va="top", fontsize=8.5, weight="bold",
            color=REF, family="monospace")
    ax.text(x + 0.012, y + h - 0.042, body, ha="left", va="top", fontsize=7.5, color=REF, linespacing=1.35)


def down(ax, x, y0, y1, color=MUTED, label=None):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>", mutation_scale=11, color=color, lw=1.3))
    if label:
        ax.text(x + 0.01, (y0 + y1) / 2, label, fontsize=7, color=MUTED, va="center")


def figure_pipeline():
    fig, ax = plt.subplots(figsize=(12, 12.5))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    W = 0.6; X = 0.02
    steps = [
        ("metadata/adcs  +  metadata/timing",
         "ADCS samples (4 Hz around the capture): timestamps; position_x/y/z in TEME (m);\n"
         "quaternion_s/x/y/z, body → inertial (GCRS, J2000). Frame timestamps of the imager.", MUTED, 0.090),
        ("interpolate_at_frame_nc → interpolate_at_frame",
         "Frame times rebuilt from the first timestamp: t_i = t_0 − exposure/2 + i / framerate.\n"
         "Position and the four quaternion components interpolated linearly to each frame.\n"
         "→ framepose (frames × 9): time, index, position (TEME), quaternion.", C1, 0.105),
        ("frame_axes_itrs(framepose, attitude_frame='gcrs')",
         "mat_from_quat: rotation matrix R; body x = R·[1,0,0], body z = R·[0,0,1] in GCRS.\n"
         "astropy, at each frame's time: axes GCRS → ITRS, position TEME → ITRS.\n"
         "('teme' reads the axes as TEME instead: the behaviour before 26.12.)", C1, 0.105),
        ("pixel_view_directions(..., boresight_offset_deg)",
         "pixel_index_to_angle(aoi_offset + i·row_step): tangent law over the 8.135° slit, 1216 rows.\n"
         "Plus the boresight roll (HYPSO-2 −0.98°, HYPSO-1 −0.58°, from <sensor>_geometry.yaml).\n"
         "rotate_axis_angle(body z, body x, angle) → line of sight per frame and sample, ITRS.", C1, 0.105),
        ("ellipsoid_line_intersection(camera, line of sight, height)",
         "First point where the ray meets the WGS84 ellipsoid, and t; then twice more with the\n"
         "ellipsoid raised by the EGM2008 geoid height N there (no terrain). 5 samples per frame:\n"
         "top, ¾, ½, ¼, bottom. Any t < 0: the ray misses the Earth, and direct_georeference returns −1.", C1, 0.105),
        ("astropy ITRS → geodetic",
         "Latitude and longitude of the 5 ground points, and the path length |t|.", C1, 0.07),
        ("scipy griddata, cubic, over the sample index",
         "The other samples of each frame from the 5: latitude, longitude, path length\n"
         "→ direct_georeference returns (frames × samples) latitude and longitude.", C1, 0.085),
        ("compute_local_angles  (georeference_l1b → _angles)",
         "Solar and sensor zenith and azimuth at the ground points (5 per frame, interpolated).\n"
         "→ latitude_direct, longitude_direct, <angle>_direct in the L1B / L1C.", MUTED, 0.085),
    ]
    y = 0.985
    centres = []
    for i, (title, body, color, h) in enumerate(steps):
        y -= h
        box(ax, X, y, W, h, title, body, color, fc="#f7f7f7" if color == MUTED else "white")
        centres.append((y, h))
        if i:
            down(ax, X + W / 2, prev_y, y + h)
        prev_y = y
        y -= 0.022
    # side notes: frames
    notes = [(0, "TEME (position)\nGCRS (attitude)"), (1, "TEME / GCRS,\nper frame"),
             (2, "ITRS (Earth-fixed)"), (3, "ITRS unit vectors"), (4, "ITRS, metres"),
             (5, "WGS84 degrees"), (6, "WGS84 degrees"), (7, "degrees")]
    for k, txt in notes:
        yy, hh = centres[k]
        ax.text(X + W + 0.02, yy + hh / 2, txt, fontsize=7.5, color=MUTED, va="center")
    # limb branch
    yy, hh = centres[3]
    bx0 = 0.76
    box(ax, bx0, yy - 0.115, 0.22, 0.115, "limb_geometry",
        "Same lines of sight;\nray_tangent_point: lowest\ngeodetic point of each ray\n"
        "→ tangent lat, lon,\naltitude, range.", C3)
    ax.add_patch(FancyArrowPatch((X + W, yy + hh * 0.3), (bx0, yy - 0.02), arrowstyle="-|>",
                                 mutation_scale=11, color=C3, lw=1.3, connectionstyle="arc3,rad=-0.15"))
    ax.text(bx0, yy + 0.006, "limb captures", fontsize=7.5, color=MUTED)
    # what changed in 26.12
    ax.text(0.76, 0.30, "Changed in 26.12", fontsize=8.5, weight="bold", color=REF)
    ax.text(0.76, 0.285, "• attitude read as GCRS, not TEME\n  (frame_axes_itrs, attitude_frame)\n"
            "• boresight roll per satellite\n  (pixel_view_directions,\n  boresight_offset_deg,\n"
            "  from <sensor>_geometry.yaml)\n• ground: EGM2008 geoid,\n  not the ellipsoid\n  (ground_surface)\n• all recorded in\n  metadata/processing/georeference",
            fontsize=7.5, color=REF, va="top", linespacing=1.4)
    ax.text(X, 0.0, "Boxes in blue: hypso.geometry functions that direct_georeference runs. Grey: inputs "
            "and the next processing step.", fontsize=7.5, color=MUTED)
    fig.savefig(OUT / "pipeline.png", bbox_inches="tight")
    plt.close(fig)
    print("pipeline.png")


# --------------------------------------------------------------------------------------------
# frames_3d.png

def arrow3(ax, origin, vec, color, label=None, lw=2, ls="-", offset=1.08, fs=8):
    o = np.asarray(origin); v = np.asarray(vec)
    ax.plot(*np.column_stack([o, o + v]), color=color, lw=lw, ls=ls)
    ax.scatter(*(o + v), color=color, s=14, depthshade=False)
    if label:
        ax.text(*(o + v * offset), label, color=color, fontsize=fs)


def exaggerate(r_from, r_to, factor):
    """Rotation r_to with its difference from r_from scaled by ``factor`` (for drawing)."""
    delta = Rotation.from_matrix(r_to @ r_from.T).as_rotvec()
    return Rotation.from_rotvec(delta * factor).as_matrix() @ r_from


def figure_frames(name, params, pose):
    mid = pose.shape[0] // 2
    t = at.Time(pose[mid, 0], format="unix")
    eye = np.eye(3)
    to_itrs = lambda frame: frame(ac.CartesianRepresentation(eye.T * u.m), obstime=t).transform_to(
        ac.ITRS(obstime=t)).cartesian.xyz.to_value(u.m)
    r_teme, r_gcrs = to_itrs(ac.TEME), to_itrs(ac.GCRS)      # columns: frame axes in ITRS
    campos, bx, bz = frame_axes_itrs(pose, attitude_frame="gcrs")
    by = np.cross(bz, bx)
    R = 6378137.0

    fig = plt.figure(figsize=(14, 6.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    # Earth wireframe in ITRS
    uu, vv = np.meshgrid(np.linspace(0, 2 * np.pi, 37), np.linspace(-np.pi / 2, np.pi / 2, 19))
    ax.plot_wireframe(np.cos(vv) * np.cos(uu), np.cos(vv) * np.sin(uu), np.sin(vv), color=FAINT, lw=0.4)
    for k, lab in enumerate(("X  (lon 0°)", "Y  (lon 90° E)", "Z  (pole)")):
        arrow3(ax, [0, 0, 0], eye[k] * 1.6, REF, f"ITRS {lab}" if k else f"ITRS {lab}", lw=1.4)
    factor = 40.0
    r_g_draw = exaggerate(r_teme, r_gcrs, factor)
    arrow3(ax, [0, 0, 0], r_teme[:, 0] * 1.45, C2, "TEME X (equinox of date)", lw=1.6, offset=1.04)
    arrow3(ax, [0, 0, 0], r_g_draw[:, 0] * 1.45, C1, "GCRS X (J2000)", lw=1.6, offset=1.12)
    arrow3(ax, [0, 0, 0], r_teme[:, 2] * 1.35, C2, None, lw=1.2, ls="--")
    arrow3(ax, [0, 0, 0], r_g_draw[:, 2] * 1.35, C1, None, lw=1.2, ls="--")
    # orbit: the great circle through the satellite and its direction of motion
    p = campos[mid] / R
    vel = campos[-1] - campos[0]
    vel /= np.linalg.norm(vel)
    nrm = np.cross(p, vel); nrm /= np.linalg.norm(nrm)
    e1 = p / np.linalg.norm(p); e2 = np.cross(nrm, e1)
    th = np.linspace(0, 2 * np.pi, 200)
    orbit = np.linalg.norm(p) * (np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2))
    ax.plot(*orbit.T, color=MUTED, lw=1, ls=":")
    ax.scatter(*p, color=REF, s=30, marker="s", depthshade=False)
    ax.text(*(p * 1.08), "HYPSO-2", fontsize=8)
    ground = ellipsoid_hit(campos[mid:mid + 1], bz[mid:mid + 1, None, :])[0, 0] / R
    ax.plot(*np.column_stack([p, ground]), color=BZ, lw=2)
    ax.text(*(ground * 0.9), "line of sight", color=BZ, fontsize=8)
    ax.set_box_aspect([1, 1, 1]); ax.set_axis_off()
    lim = 1.3
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    sub = ac.EarthLocation.from_geocentric(*campos[mid], unit=u.m)
    ax.view_init(elev=float(sub.lat.deg) * 0.6 + 10, azim=float(sub.lon.deg) - 35)
    ax.set_title(f"(a) Frames at {t.isot[:19]} UTC ({name})\n"
                 f"TEME↔GCRS difference drawn ×{factor:.0f} (true {np.degrees(Rotation.from_matrix(r_gcrs @ r_teme.T).magnitude()):.2f}°); "
                 "dashed: their Z axes", loc="left", fontsize=9)

    # (b) body axes and slit at the satellite, in a local frame
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    up = campos[mid] / np.linalg.norm(campos[mid])
    north = np.array([0, 0, 1.0]) - up * up[2]; north /= np.linalg.norm(north)
    east = np.cross(north, up)
    local = lambda v: np.array([v @ east, v @ north, v @ up])
    h = np.linalg.norm(campos[mid]) - np.linalg.norm(ground * R)
    sat = np.array([0, 0, h / 1e3])
    samples = np.arange(0, params.image_height, 1)
    five = np.array([params.image_height - 1, 3 * params.image_height / 4 - 1, params.image_height / 2 - 1,
                     params.image_height / 4 - 1, 0])
    roll = params.sensor_profile.boresight_roll_deg
    dirs = pixel_view_directions(bx[mid:mid + 1], bz[mid:mid + 1], samples, params.y_start, params.sample_div,
                                 boresight_offset_deg=roll)[0]
    hits = ellipsoid_hit(campos[mid:mid + 1], dirs[None])[0]
    hits_l = np.array([local(hp - campos[mid]) for hp in hits]) / 1e3 + sat
    ax.plot(*hits_l.T, color=REF, lw=2)
    for k in range(0, len(samples), 60):
        ax.plot(*np.column_stack([sat, hits_l[k]]), color=FAINT, lw=0.6)
    d5 = pixel_view_directions(bx[mid:mid + 1], bz[mid:mid + 1], five, params.y_start, params.sample_div,
                               boresight_offset_deg=roll)[0]
    h5 = ellipsoid_hit(campos[mid:mid + 1], d5[None])[0]
    h5_l = np.array([local(hp - campos[mid]) for hp in h5]) / 1e3 + sat
    for k in range(5):
        ax.plot(*np.column_stack([sat, h5_l[k]]), color=C3, lw=1.2)
    ax.scatter(*h5_l.T, color=C3, s=22, depthshade=False, label="the 5 samples computed per frame")
    ax.text(*hits_l[0], "  sample 0 (+y)", fontsize=7.5)
    ax.text(*hits_l[-1], f"  sample {len(samples) - 1} (−y)", fontsize=7.5)
    # ground track of the capture
    track = np.array([local(ellipsoid_hit(campos[i:i + 1], bz[i:i + 1, None, :])[0, 0] - campos[mid])
                      for i in range(0, pose.shape[0], 20)]) / 1e3 + sat
    ax.plot(*track.T, color=MUTED, lw=1, ls="--", label="boresight ground track")
    L = 160
    arrow3(ax, sat, local(bx[mid]) * L, BX, "body x (along track)", fs=8)
    arrow3(ax, sat, local(by[mid]) * L, BY, "body y (slit, sample 0 side)", fs=8)
    arrow3(ax, sat, local(bz[mid]) * L, BZ, "body z (boresight)", offset=1.15, fs=8)
    ax.scatter(*sat, color=REF, s=30, marker="s", depthshade=False)
    gx, gy = np.meshgrid(np.linspace(-150, 150, 2), np.linspace(-150, 150, 2))
    ax.plot_surface(gx, gy, np.zeros_like(gx), color="#f2f2f2", alpha=0.5)
    ax.set_xlabel("east (km)"); ax.set_ylabel("north (km)"); ax.set_zlabel("up (km)")
    ax.set_xlim(-150, 150); ax.set_ylim(-150, 150); ax.set_zlim(0, h / 1e3 * 1.05)
    ax.set_box_aspect([1, 1, 1.2])
    ax.view_init(elev=18, azim=-60)
    ax.legend(loc="upper left", fontsize=7.5)
    ax.set_title(f"(b) Body axes and slit at the satellite (middle frame), local east-north-up\n"
                 f"GCRS attitude, roll {roll:+.2f}°; grey rays: every 60th sample. The satellite pitches\n"
                 f"during a capture (to slow the ground speed), so body z is not nadir", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "frames_3d.png", bbox_inches="tight")
    plt.close(fig)
    print("frames_3d.png")


# --------------------------------------------------------------------------------------------
# utils.png

def figure_utils(name, params, adcs, pose):
    fig = plt.figure(figsize=(16, 8.6))
    gs = fig.add_gridspec(2, 4, wspace=0.32, hspace=0.42)

    # (a) interpolate_at_frame
    ax = fig.add_subplot(gs[0, 0])
    t_adcs = adcs["timestamps"] - pose[0, 0]
    t_frames = pose[:, 0] - pose[0, 0]
    q = adcs["quaternion_x"]
    win = (t_adcs > -1.5) & (t_adcs < 6.5)
    ax.plot(t_frames[t_frames < 6], pose[t_frames < 6, 6], ".", color=C1, ms=3, label="per frame (linear)")
    ax.plot(t_adcs[win], q[win], "o", color=C2, ms=6, mec="white", mew=1, label="ADCS samples")
    ax.set_xlabel("time from first frame (s)"); ax.set_ylabel("quaternion x component")
    ax.set_title("interpolate_at_frame\nADCS samples → one pose per frame", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="best")

    # (b) mat_from_quat
    ax = fig.add_subplot(gs[0, 1], projection="3d")
    qq = np.array([m.cos(m.radians(20)), *(m.sin(m.radians(20)) * np.array([0.3, 0.5, 0.81]) / np.linalg.norm([0.3, 0.5, 0.81]))])
    R = mat_from_quat(qq.copy())
    for k, (c, lab) in enumerate(zip((BX, BY, BZ), ("x", "y", "z"))):
        arrow3(ax, [0, 0, 0], np.eye(3)[k], FAINT, None, lw=1.2)
        arrow3(ax, [0, 0, 0], R[:, k], c, f"body {lab} = R[:, {k}]", fs=7.5)
    ax.text(0.95, 0, 0, "inertial X", color=MUTED, fontsize=7)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1); ax.set_box_aspect([1, 1, 1])
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.view_init(elev=20, azim=30)
    ax.set_title("mat_from_quat\nquaternion (scalar first) → R; its columns\nare the body axes in the inertial frame",
                 loc="left", fontsize=9)

    # (c) rotate_axis_angle
    ax = fig.add_subplot(gs[0, 2], projection="3d")
    x_ax, z_ax = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
    arrow3(ax, [0, 0, 0], x_ax, BX, "axis: body x", fs=7.5)
    arrow3(ax, [0, 0, 0], z_ax, BZ, "body z", fs=7.5)
    for ang, c in ((-40, BY), (40, C2)):
        v = rotate_axis_angle(z_ax, x_ax, m.radians(ang))
        arrow3(ax, [0, 0, 0], v, c, f"{ang:+d}°", fs=7.5)
        arc = np.array([rotate_axis_angle(z_ax, x_ax, m.radians(a)) * 0.5 for a in np.linspace(0, ang, 20)])
        ax.plot(*arc.T, color=c, lw=1)
    arrow3(ax, [0, 0, 0], [0, 1, 0], FAINT, "+y", lw=1, fs=7)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-0.2, 1.1); ax.set_box_aspect([1, 1, 0.65])
    ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    ax.view_init(elev=15, azim=15)
    ax.set_title("rotate_axis_angle (Rodrigues, right-handed)\na negative angle about x turns z towards +y\n"
                 "(angles exaggerated; the slit spans ±4.07°)", loc="left", fontsize=9)

    # (d) pixel_index_to_angle
    ax = fig.add_subplot(gs[0, 3])
    rows = np.arange(hypso_height_sensor)
    ang = np.degrees([pixel_index_to_angle(r, 0, HYPSO_FOV_DEG, hypso_height_sensor) for r in rows])
    roll = params.sensor_profile.boresight_roll_deg
    ax.axvspan(params.y_start, params.y_start + params.image_height * params.sample_div, color="#eef4fc",
               label=f"this capture's rows ({params.y_start} to {params.y_start + params.image_height - 1})")
    ax.plot(rows, ang, color=MUTED, lw=2, label="pixel angle (tangent law)")
    ax.plot(rows, ang + roll, color=C1, lw=2, label=f"+ boresight roll {roll:+.2f}°")
    ax.axhline(0, color=REF, lw=0.6)
    ax.set_xlabel("detector row (aoi_offset + i·row_step)"); ax.set_ylabel("angle about body x (deg)")
    ax.set_title("pixel_index_to_angle\n8.135° over 1216 rows; centre between rows 607 and 608",
                 loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="upper left")

    # (e) ellipsoid_line_intersection (schematic, not to scale)
    ax = fig.add_subplot(gs[1, 0])
    a, b = 1.0, 0.8          # flattening exaggerated
    ax.add_patch(Ellipse((0, 0), 2 * a, 2 * b, fc="#f2f2f2", ec=REF, lw=1.2))
    sat = np.array([0.45, 1.35])
    for d, c, lab in ((np.array([-0.25, -1.0]), C1, "hit: nearer root, t > 0"),
                      (np.array([-1.0, -0.12]), C2, "miss: t = −1, start point returned")):
        d = d / np.linalg.norm(d)
        # roots of the ray with the ellipse (x/a)^2 + (y/b)^2 = 1
        A = (d[0] / a) ** 2 + (d[1] / b) ** 2
        B = 2 * (sat[0] * d[0] / a ** 2 + sat[1] * d[1] / b ** 2)
        Cc = (sat[0] / a) ** 2 + (sat[1] / b) ** 2 - 1
        disc = B * B - 4 * A * Cc
        if disc >= 0:
            t1, t2 = (-B - m.sqrt(disc)) / (2 * A), (-B + m.sqrt(disc)) / (2 * A)
            ax.plot(*np.column_stack([sat, sat + d * t2]), color=c, lw=1.5)
            ax.plot(*(sat + d * t1), "o", color=c, ms=7, mec="white", mew=1.2)
            ax.plot(*(sat + d * t2), "o", color=c, ms=5, mfc="white")
            ax.annotate("returned", sat + d * t1, xytext=(12, 4), textcoords="offset points", fontsize=7)
            ax.annotate("far root", sat + d * t2, xytext=(10, 0), textcoords="offset points", fontsize=7, color=MUTED)
        else:
            ax.plot(*np.column_stack([sat, sat + d * 1.9]), color=c, lw=1.5, ls="--")
        ax.plot([], [], color=c, label=lab)
    ax.plot(*sat, "s", color=REF, ms=7)
    ax.set_aspect("equal"); ax.set_xlim(-1.6, 1.3); ax.set_ylim(-1.0, 1.6)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.01))
    ax.set_title("ellipsoid_line_intersection\nscale z by a/b, solve the sphere quadratic\n(schematic; flattening exaggerated)",
                 loc="left", fontsize=9)

    # (f) ray_tangent_point (schematic)
    ax = fig.add_subplot(gs[1, 1])
    ax.add_patch(Ellipse((0, 0), 2, 2, fc="#f2f2f2", ec=REF, lw=1.2))
    sat = np.array([-1.2, 1.25])
    d = np.array([1.0, -0.08]); d /= np.linalg.norm(d)
    tt = -(sat @ d)
    tp = sat + tt * d
    ax.plot(*np.column_stack([sat, sat + d * 2.2]), color=C3, lw=1.5)
    ax.plot(*tp, "o", color=C3, ms=7, mec="white", mew=1.2)
    surf = tp / np.linalg.norm(tp)
    ax.plot(*np.column_stack([surf, tp]), color=REF, lw=1)
    ax.annotate("tangent point:\nlowest geodetic point", tp, xytext=(8, 10), textcoords="offset points", fontsize=7)
    ax.text(*((surf + tp) / 2 + np.array([0.05, -0.03])), "altitude", fontsize=7, color=MUTED)
    ax.annotate("", sat + d * tt, xytext=sat, arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.8),
                xycoords="data")
    ax.text(*(sat + d * tt / 2 + np.array([-0.1, 0.07])), "range t", fontsize=7, color=MUTED)
    ax.plot(*sat, "s", color=REF, ms=7)
    ax.set_aspect("equal"); ax.set_xlim(-1.4, 1.5); ax.set_ylim(-0.1, 1.55)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("ray_tangent_point (limb views)\nclosest approach in sphere space, then refined\n"
                 "on geodetic altitude; < 0 if the ray hits", loc="left", fontsize=9)

    # (g) five samples + cubic interpolation, against all samples computed exactly
    ax = fig.add_subplot(gs[1, 2])
    mid = pose.shape[0] // 2
    sub = pose[mid:mid + 1].copy()
    lat5, lon5, _ = direct_georeference(sub, image_height=params.image_height, aoi_offset=params.y_start,
                                        row_step=params.sample_div, boresight_offset_deg=roll,
                                        ground_surface="ellipsoid")   # same surface as the exact hits
    campos, bxx, bzz = frame_axes_itrs(sub)
    samples = np.arange(params.image_height)
    hits = ellipsoid_hit(campos, pixel_view_directions(bxx, bzz, samples, params.y_start, params.sample_div,
                                                        boresight_offset_deg=roll))
    lon_x, lat_x, _ = TO_LLA.transform(hits[..., 0], hits[..., 1], hits[..., 2])
    err = np.hypot((lat5 - lat_x) * 111.32e3, (lon5 - lon_x) * 111.32e3 * np.cos(np.radians(lat_x)))[0]
    ax.plot(samples, err, color=C1, lw=1.5)
    five = np.array([0, params.image_height / 4 - 1, params.image_height / 2 - 1, 3 * params.image_height / 4 - 1,
                     params.image_height - 1])
    ax.plot(five, np.zeros(5), "o", color=C3, ms=7, mec="white", mew=1.2, label="the 5 computed samples")
    ax.set_xlabel("sample"); ax.set_ylabel("cubic interpolation error (m)")
    ax.set_title(f"direct_georeference: 5 samples, the rest cubic\nmax error {err.max():.2f} m on this frame\n"
                 f"(sample spacing {np.linalg.norm(hits[0, 1] - hits[0, 0]):.0f} m)", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")

    # (h) ecef_to_lat_lon_alt: geodetic against geocentric latitude
    ax = fig.add_subplot(gs[1, 3])
    a, b = 1.0, 0.75
    ax.add_patch(Ellipse((0, 0), 2 * a, 2 * b, fc="#f2f2f2", ec=REF, lw=1.2))
    th = m.radians(40)
    P = np.array([a * m.cos(th), b * m.sin(th)])
    nrm = np.array([P[0] / a ** 2, P[1] / b ** 2]); nrm /= np.linalg.norm(nrm)
    Q = P + 0.35 * nrm
    ax.plot(*np.column_stack([[0, 0], Q]), color=C2, lw=1.3)
    ax.plot(*np.column_stack([P - nrm * (P[1] / nrm[1]), Q]), color=C1, lw=1.3)
    ax.plot([-1.1, 1.3], [0, 0], color=MUTED, lw=0.6)
    ax.plot(*Q, "s", color=REF, ms=6)
    ax.text(*(Q + [0.04, 0.02]), "point", fontsize=7)
    ax.text(0.15, 0.05, "geocentric ψ", color=C2, fontsize=7)
    foot = P - nrm * (P[1] / nrm[1])
    ax.text(foot[0] + 0.05, -0.12, "geodetic φ (normal)", color=C1, fontsize=7)
    ax.text(*(P + nrm * 0.2 + [0.06, -0.06]), "altitude", fontsize=7, color=MUTED)
    lats = np.radians(np.linspace(0, 90, 91))
    e2 = 1 / 298.257223563 * (2 - 1 / 298.257223563)
    diff = np.degrees(lats - np.arctan((1 - e2) * np.tan(lats)))
    ax.text(-1.15, -0.95, f"WGS84: φ − ψ up to {diff.max():.2f}° (≈ 21 km) at 45°", fontsize=7, color=MUTED)
    ax.set_aspect("equal"); ax.set_xlim(-1.2, 1.5); ax.set_ylim(-1.05, 1.2)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_title("ecef_to_lat_lon_alt\ngeodetic latitude: along the ellipsoid normal\n(schematic; flattening exaggerated)",
                 loc="left", fontsize=9)

    fig.suptitle(f"hypso.geometry helpers (real data from {name} where it is used)", x=0.01, ha="left", fontsize=10)
    fig.savefig(OUT / "utils.png", bbox_inches="tight")
    plt.close(fig)
    print("utils.png; max cubic error m:", round(float(err.max()), 3))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    name, tree, params, adcs, pose = load(sys.argv[1] if len(sys.argv) > 1 else EXAMPLE)
    figure_pipeline()
    figure_frames(name, params, pose)
    figure_utils(name, params, adcs, pose)
