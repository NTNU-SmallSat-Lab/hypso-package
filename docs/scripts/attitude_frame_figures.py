"""Figures for docs/geometry.rst, "Attitude frame" and "Boresight roll".

    PYTHONPATH=hypso python docs/scripts/attitude_frame_figures.py [EXAMPLE_CAPTURE_DIR [CHECK_CSV]]

Writes into docs/figures/attitude_frame/:

- ``geometry.png``: the two corrections, (a) the boresight roll as seen along track,
  (b) which frame each telemetry quantity is read in, before and after 26.12,
  (c) the angle between TEME and GCRS since 2000, and the ground shift it causes;
- ``example_capture.png``: one capture's image placed with indirect coordinates, with old
  direct coordinates and with new direct coordinates, over the coastline;
- ``all_captures.png``: from the ``direct_vs_indirect.csv`` that docs/scripts/attitude_frame_check.py
  writes (not in the repository: it lists library captures; give its path as the second
  argument, default ``~/HYPSO/analyses/georef_attitude_frame/direct_vs_indirect.csv``),
  the roll that makes direct match indirect per capture in each frame, how it depends on
  latitude, and the ground error of the old and new direct georeferencing.
"""
import sys
import warnings
from pathlib import Path

import astropy.coordinates as ac
import astropy.time as at
import astropy.units as u
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pyproj import Transformer

from hypso.geometry import HYPSO_FOV_DEG, frame_axes_itrs, pixel_view_directions
from hypso.geometry.utils import ellipsoid_line_intersection
from hypso.processing import capture_params
from hypso.processing.georeference import _framepose
from hypso.sensors import get_sensor_profile

from attitude_frame_check import ellipsoid_hit

warnings.filterwarnings("ignore")
TO_LLA = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
OUT = Path(__file__).resolve().parents[1] / "figures" / "attitude_frame"
EXAMPLE = "/home/camerop/HYPSO/library/captures/2026/2026_11/adelaide_2026-11-24T00-49-21Z"

# Reference categorical palette, fixed order: slot 1 = the new georeferencing, 2 = the old,
# 3 = the frame change alone. The indirect (GCP) reference is drawn in the text ink.
NEW, OLD, GCRS0, REF, MUTED = "#257de0", "#f47230", "#00b894", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": REF, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "legend.frameon": False, "savefig.dpi": 160})


def teme_gcrs_angle(time):
    """Rotation angle (deg) between TEME and GCRS at ``time``, and the rotation matrix that
    takes a vector's TEME numbers to the ITRS vector with the same numbers read as GCRS."""
    eye = np.eye(3)
    to_itrs = lambda frame: frame(ac.CartesianRepresentation(eye.T * u.m), obstime=time).transform_to(
        ac.ITRS(obstime=time)).cartesian.xyz.to_value(u.m)
    r_teme, r_gcrs = to_itrs(ac.TEME), to_itrs(ac.GCRS)
    d = r_teme.T @ r_gcrs
    return np.degrees(np.arccos((np.trace(d) - 1) / 2)), r_teme, r_gcrs


def nadir_shift_km(r_teme, r_gcrs, lat, lon, alt=550e3):
    """Ground shift (km) of a nadir line of sight from ``alt`` over (lat, lon) when the same
    attitude numbers are read as GCRS instead of TEME (matrices from :func:`teme_gcrs_angle`)."""
    p = ac.EarthLocation.from_geodetic(lon * u.deg, lat * u.deg, alt * u.m)
    pos = np.array([p.x.value, p.y.value, p.z.value])
    los = -pos / np.linalg.norm(pos)
    los_gcrs = r_gcrs @ r_teme.T @ los            # ITRS -> TEME numbers -> read as GCRS -> ITRS
    g1, _ = ellipsoid_line_intersection(pos, los)
    g2, _ = ellipsoid_line_intersection(pos, los_gcrs)
    return np.linalg.norm(g2 - g1) / 1e3


def box(ax, xy, w, h, text, color, fc="white"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.03",
                                ec=color, fc=fc, lw=1.4))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=8, color=REF)


def arrow(ax, a, b, color, label=None, dy=0.03):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=color, lw=1.4))
    if label:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + dy, label, ha="center", fontsize=7, color=MUTED)


def figure_geometry():
    fig = plt.figure(figsize=(14, 4.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.5, 1.1], wspace=0.3)

    # (a) boresight roll, seen along body x (into the page); +y drawn to the left. Which side of the
    # ground +y is depends on the orientation (docs/geometry.rst, "Orientation")
    ax = fig.add_subplot(gs[0])
    h = 550.0
    half = np.radians(HYPSO_FOV_DEG / 2)
    for roll, color in ((0.0, MUTED), (-0.98, NEW)):
        r = np.radians(roll)
        # a negative roll turns the line of sight towards body +y (left)
        edges = h * np.tan(np.array([-half, 0.0, half]) - r)
        for k, e in enumerate(edges):
            ax.plot([0, -e], [h, 0], color=color, lw=2 if k == 1 else 1, ls="-" if k == 1 else "--")
    ax.annotate("", xy=(-h * np.tan(np.radians(0.98)), -18), xytext=(0, -18),
                arrowprops=dict(arrowstyle="->", color=NEW, lw=1.4))
    ax.text(-h * np.tan(np.radians(0.98)) / 2, -48, "9.4 km towards +y", ha="center", fontsize=7.5, color=REF)
    ax.axhline(0, color=REF, lw=1)
    ax.plot(0, h, "s", color=REF, ms=8)
    ax.text(3, h + 30, "HYPSO-2, 550 km", fontsize=8)
    ax.text(-45, -48, "+y side,\nsample 0", fontsize=7, color=MUTED, va="center")
    ax.text(45, -48, "−y side,\nlast sample", ha="right", fontsize=7, color=MUTED, va="center")
    ax.set_xlim(-46, 46); ax.set_ylim(-75, 780)
    ax.set_xlabel("across track (km), axis stretched"); ax.set_ylabel("height (km)")
    ax.set_title("(a) Boresight roll about body x\n(looking along body x; +y is east on most passes)", loc="left", fontsize=9)
    ax.plot([], [], color=MUTED, lw=2, label="roll 0 (before 26.12)")
    ax.plot([], [], color=NEW, lw=2, label="roll −0.98° (HYPSO-2, 26.12)")
    ax.plot([], [], color=MUTED, ls="--", label="slit edges, 8.135° FOV")
    ax.legend(loc="upper left", fontsize=7, ncol=1)

    # (b) frames of the telemetry
    ax = fig.add_subplot(gs[1]); ax.set_axis_off(); ax.set_xlim(-0.01, 1.02); ax.set_ylim(-0.2, 1.02)
    ax.set_title("(b) Which frame the telemetry is read in", loc="left", fontsize=9)
    rows = ((0.56, "before 26.12", "TEME", OLD), (0.04, "26.12", "GCRS (J2000)", NEW))
    for y0, title, quat_frame, color in rows:
        ax.text(0.0, y0 + 0.37, title, fontsize=8.5, weight="bold", color=REF)
        box(ax, (0.0, y0 + 0.18), 0.24, 0.13, "ADCS quaternion\n(body → inertial)", color)
        box(ax, (0.0, y0), 0.24, 0.13, "ADCS position", MUTED)
        box(ax, (0.36, y0 + 0.18), 0.24, 0.13, f"body x, z in\n{quat_frame}", color, fc="#f5f5f5")
        box(ax, (0.36, y0), 0.24, 0.13, "position in TEME", MUTED, fc="#f5f5f5")
        box(ax, (0.72, y0 + 0.04), 0.27, 0.23, "ITRS (Earth-fixed):\nline of sight meets\nthe WGS84 ellipsoid", REF)
        arrow(ax, (0.24, y0 + 0.245), (0.36, y0 + 0.245), color)
        arrow(ax, (0.24, y0 + 0.065), (0.36, y0 + 0.065), MUTED)
        arrow(ax, (0.60, y0 + 0.245), (0.72, y0 + 0.2), color)
        arrow(ax, (0.60, y0 + 0.065), (0.72, y0 + 0.11), MUTED)
    ax.text(0.0, -0.04, "TEME: true equator, mean equinox of the date (moves with precession).\n"
            "GCRS: inertial, fixed at J2000. The same quaternion numbers give axes 0.37° apart\n"
            "in 2026. astropy does every transformation to ITRS.", fontsize=7, color=MUTED, va="top")

    # (c) TEME vs GCRS over time: range of the nadir ground shift over places and times of day
    ax = fig.add_subplot(gs[2])
    years = np.arange(2000, 2031, 1.0)
    lo_, med_, hi_, ang_ = [], [], [], []
    for y in years:
        t = at.Time(f"{int(y)}-07-01T10:30:00", scale="utc")
        angle, r_teme, r_gcrs = teme_gcrs_angle(t)
        # the frames differ by a rotation about the ecliptic pole, which turns with the Earth:
        # the shift depends on where the view is, so sample latitudes and longitudes
        v = [nadir_shift_km(r_teme, r_gcrs, la, lo) for la in (-60, -30, 0, 30, 60) for lo in range(0, 360, 30)]
        lo_.append(min(v)); med_.append(np.median(v)); hi_.append(max(v)); ang_.append(angle)
    ax.fill_between(years, lo_, hi_, color=NEW, alpha=0.18, lw=0, label="range over 60° S to 60° N, all longitudes")
    ax.plot(years, med_, color=NEW, lw=2, label="median")
    for y, name, dx, dy in ((2022.04, "HYPSO-1 launch", -85, 22), (2024.62, "HYPSO-2 launch", 8, -40)):
        k = np.interp(y, years, med_)
        ax.plot(y, k, "o", color=NEW, ms=6, mec="white", mew=1.5)
        ax.annotate(name, (y, k), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=REF,
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6))
    a26 = np.interp(2026.5, years, ang_)
    ax.set_xlabel("year"); ax.set_ylabel("nadir ground shift from 550 km (km)")
    ax.set_ylim(0, max(hi_) * 1.1)
    ax.legend(fontsize=7, loc="upper left")
    ax.text(2001, max(hi_) * 0.78, f"angle between the frames:\n{a26:.2f}° in 2026, ≈ 50″ per year", fontsize=7,
            color=MUTED, ha="left")
    ax.set_title("(c) Error from reading GCRS attitude as TEME", loc="left", fontsize=9)
    fig.savefig(OUT / "geometry.png", bbox_inches="tight")
    plt.close(fig)
    print("geometry.png; angle 2026:", round(a26, 4), "shift 2026 km min/med/max:",
          [round(float(np.interp(2026.5, years, v)), 2) for v in (lo_, med_, hi_)])


def direct_grid(pose, params, frame, roll, sample_step=6):
    """Direct latitude, longitude on all frames and every ``sample_step``-th sample (the
    lines of sight of :func:`hypso.geometry.pixel_view_directions`, met with the ellipsoid
    for all pixels at once)."""
    samples = np.arange(0, params.image_height, sample_step)
    campos, bx, bz = frame_axes_itrs(pose, attitude_frame=frame)
    dirs = pixel_view_directions(bx, bz, samples, params.y_start, params.sample_div, boresight_offset_deg=roll)
    g = ellipsoid_hit(campos, dirs)
    lon, lat, _ = TO_LLA.transform(g[..., 0], g[..., 1], g[..., 2])
    return samples, lat, lon


def rgb(tree, samples):
    """True-colour image from the L1C rhot bands, per-channel 2-98 % stretch."""
    names = [v for v in tree.to_dataset(inherit=False).data_vars if v.startswith("rhot_")]
    wl = np.array([float(n.split("_")[1]) for n in names])
    chans = []
    for target in (650, 550, 470):
        c = tree[names[int(np.argmin(abs(wl - target)))]].values[:, samples].astype(float)
        lo, hi = np.nanpercentile(c, [2, 98])
        chans.append(np.clip((c - lo) / (hi - lo), 0, 1))
    return np.nan_to_num(np.dstack(chans))


def figure_example(capture_dir):
    d = Path(capture_dir)
    l1c = min(d.glob("*.L1C.nc"), key=lambda p: len(p.name))
    tree = xr.open_datatree(l1c)
    params = capture_params(tree)
    pose = _framepose(tree, params)
    roll = params.sensor_profile.boresight_roll_deg
    samples, lat_old, lon_old = direct_grid(pose, params, "teme", 0.0)
    _, lat_new, lon_new = direct_grid(pose, params, "gcrs", roll)
    lat_ind = tree["latitude"].values[:, samples]; lon_ind = tree["longitude"].values[:, samples]
    img = rgb(tree, samples)
    err = lambda la, lo: np.median(np.hypot((la - lat_ind) * 111.0, (lo - lon_ind) * 111.0 * np.cos(np.radians(lat_ind))))
    panels = (("indirect (GCP)", lat_ind, lon_ind, REF, None),
              ("direct, before 26.12\n(TEME, roll 0)", lat_old, lon_old, OLD, err(lat_old, lon_old)),
              (f"direct, 26.12\n(GCRS, roll {roll:+.2f}°)", lat_new, lon_new, NEW, err(lat_new, lon_new)))
    pad = 0.15
    extent = [np.nanmin(lon_ind) - pad, np.nanmax(lon_ind) + pad, np.nanmin(lat_ind) - pad, np.nanmax(lat_ind) + pad]
    fig, axes = plt.subplots(1, 3, figsize=(11, 6.2), subplot_kw={"projection": ccrs.PlateCarree()})
    coast = cfeature.NaturalEarthFeature("physical", "coastline", "10m", facecolor="none")
    for ax, (title, la, lo, color, e) in zip(axes, panels):
        ax.set_extent(extent, ccrs.PlateCarree())
        ax.scatter(lo.ravel(), la.ravel(), c=img.reshape(-1, 3), s=0.6, marker="s", lw=0,
                   transform=ccrs.PlateCarree(), rasterized=True)
        ax.add_feature(coast, edgecolor="#ffd400", linewidth=1.1)
        # swath outline in the panel's colour
        ring_la = np.concatenate([la[:, 0], la[-1, :], la[::-1, -1], la[0, ::-1]])
        ring_lo = np.concatenate([lo[:, 0], lo[-1, :], lo[::-1, -1], lo[0, ::-1]])
        ax.plot(ring_lo, ring_la, color=color, lw=1.6, transform=ccrs.PlateCarree())
        sub = f"\nmedian distance to indirect: {e:.1f} km" if e is not None else "\nreference"
        # set_title does not show on these GeoAxes once subplots_adjust runs: plain axes text
        ax.text(0, 1.015, title + sub, transform=ax.transAxes, fontsize=9, va="bottom", ha="left")
        gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="#cccccc")
        gl.top_labels = gl.right_labels = False
        gl.xlabel_style = gl.ylabel_style = {"size": 7, "color": MUTED}
    fig.suptitle(f"{d.name} ({params.sat_id}): the same image placed by three georeferencings; "
                 "yellow = Natural Earth coastline", fontsize=9, x=0.01, ha="left")
    fig.subplots_adjust(left=0.04, right=0.99, top=0.86, bottom=0.04, wspace=0.12)
    # no bbox_inches="tight": with the Natural Earth feature it empties the saved axes
    fig.savefig(OUT / "example_capture.png")
    plt.close(fig)
    print("example_capture.png", panels[1][4], panels[2][4])


def figure_all(csv):
    df = pd.read_csv(csv)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    stats = {}
    for row, sat in enumerate(("HYPSO-2", "HYPSO-1")):
        roll_sat = get_sensor_profile(sat).boresight_roll_deg
        s = df[df.sat_id == sat]
        # captures whose old direct is off by more than 30 km have broken attitude telemetry
        # (mostly HYPSO-1 in 2022): they are not boresight evidence either way
        good = s[s.err_old_km < 30]
        stats[sat] = dict(n=len(s), n_good=len(good),
                          roll_teme=good.roll_teme_deg.median(), roll_gcrs=good.roll_gcrs_deg.median(),
                          iqr_teme=good.roll_teme_deg.quantile([.25, .75]).tolist(),
                          iqr_gcrs=good.roll_gcrs_deg.quantile([.25, .75]).tolist(),
                          **{f"err_{c}": good[f"err_{c}_km"].median() for c in ("old", "gcrs0", "new")},
                          **{f"p90_{c}": good[f"err_{c}_km"].quantile(.9) for c in ("old", "gcrs0", "new")})
        st = stats[sat]

        ax = axes[row, 0]
        bins = np.arange(-2.5, 1.51, 0.05)
        ax.hist(good.roll_teme_deg.clip(-2.5, 1.5), bins, color=OLD, alpha=0.75, label="attitude read as TEME", ec="white", lw=0.3)
        ax.hist(good.roll_gcrs_deg.clip(-2.5, 1.5), bins, color=NEW, alpha=0.75, label="attitude read as GCRS", ec="white", lw=0.3)
        ax.axvline(roll_sat, color=REF, lw=1.2, ls="--")
        ax.text(roll_sat + 0.05, ax.get_ylim()[1] * 0.6, f"sensor profile\n{roll_sat:+.2f}°", fontsize=7, va="top")
        ax.set_title(f"{sat}: roll that makes direct match indirect\n"
                     f"median TEME {st['roll_teme']:+.2f}°, GCRS {st['roll_gcrs']:+.2f}° ({len(good)} captures)",
                     loc="left", fontsize=9)
        ax.set_xlabel("boresight roll (deg)"); ax.set_ylabel("captures")
        ax.legend(fontsize=7, loc="upper right")

        ax = axes[row, 1]
        ax.scatter(good.latitude, good.roll_teme_deg, s=9, color=OLD, alpha=0.6, lw=0, label="TEME")
        ax.scatter(good.latitude, good.roll_gcrs_deg, s=9, color=NEW, alpha=0.6, lw=0, label="GCRS")
        for col, color in (("roll_teme_deg", OLD), ("roll_gcrs_deg", NEW)):
            edges = np.arange(-80, 81, 10)
            mid = (edges[:-1] + edges[1:]) / 2
            med = [good[(good.latitude >= a) & (good.latitude < b)][col].median() if
                   ((good.latitude >= a) & (good.latitude < b)).sum() >= 5 else np.nan for a, b in zip(edges[:-1], edges[1:])]
            ax.plot(mid, med, color=color, lw=2)
        ax.axhline(roll_sat, color=REF, lw=1, ls="--")
        ax.set_ylim(-2.5, 1.5)
        ax.set_xlabel("capture latitude (deg)"); ax.set_ylabel("roll that matches indirect (deg)")
        ax.set_title(f"{sat}: the TEME roll depends on latitude,\nthe GCRS roll much less (lines: 10° bin medians)",
                     loc="left", fontsize=9)
        ax.legend(fontsize=7, loc="lower left", markerscale=2)

        ax = axes[row, 2]
        for c, color, name in (("old", OLD, "before (TEME, roll 0)"), ("gcrs0", GCRS0, "GCRS, roll 0"),
                               ("new", NEW, f"26.12 (GCRS, roll {roll_sat:+.2f}°)")):
            v = np.sort(good[f"err_{c}_km"].values)
            ax.plot(v, np.arange(1, len(v) + 1) / len(v), color=color, lw=2,
                    label=f"{name}: median {np.median(v):.1f} km" + (" (= GCRS, roll 0)" if c == "new" and roll_sat == 0 else ""),
                    ls=":" if c == "new" and roll_sat == 0 else "-")
        ax.set_xlim(0, 30); ax.set_ylim(0, 1)
        ax.set_xlabel("median distance direct → indirect per capture (km)")
        ax.set_ylabel("fraction of captures")
        ax.set_title(f"{sat}: ground error of direct georeferencing", loc="left", fontsize=9)
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "all_captures.png", bbox_inches="tight")
    plt.close(fig)
    for k, v in stats.items():
        print(k, {a: (np.round(b, 3) if not isinstance(b, list) else np.round(b, 3).tolist()) for a, b in v.items()})


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    figure_geometry()
    figure_example(sys.argv[1] if len(sys.argv) > 1 else EXAMPLE)
    csv_path = Path(sys.argv[2] if len(sys.argv) > 2 else
                    "~/HYPSO/analyses/georef_attitude_frame/direct_vs_indirect.csv").expanduser()
    if csv_path.exists():
        figure_all(csv_path)
    else:
        print(f"no {csv_path}: all_captures.png not made (run attitude_frame_check.py first)")
