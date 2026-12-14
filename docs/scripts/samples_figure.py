"""What a "sample" is, pointing down and at the limb: docs/figures/geometry/samples.png.

    PYTHONPATH=hypso python docs/scripts/samples_figure.py

A sample is one pixel along the slit (one detector row, one column of an image line). The
geometry is computed with the package's own functions (pixel_view_directions,
ellipsoid_line_intersection, ray_tangent_point) for a satellite 572 km over the equator and
the full 1216-row slit; only the attitude is made up (straight down, or the slit vertical
towards the limb).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon, Rectangle

from hypso.geometry import pixel_view_directions
from hypso.geometry.utils import R_eq, ellipsoid_line_intersection, f, ray_tangent_point

OUT = Path(__file__).resolve().parents[1] / "figures" / "geometry" / "samples.png"
REF, MUTED, ACCENT = "#191919", "#666666", "#257de0"
CMAP = plt.get_cmap("Blues")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": REF, "xtick.color": MUTED,
                     "ytick.color": MUTED, "legend.frameon": False, "savefig.dpi": 160})

H_SAT = 572e3
N_SAMPLES, AOI = 1216, 0                      # the full slit
SAT = np.array([R_eq + H_SAT, 0.0, 0.0])     # over the equator at 0 E (ECEF x), north = +z
SHOWN = np.linspace(0, N_SAMPLES - 1, 9).astype(int)
norm = Normalize(-300, N_SAMPLES)             # sample index -> colour (light = 0, dark = last)


def color(i):
    return CMAP(norm(i))


def nadir():
    """Body z straight down, body x along the flight (north): the slit spans east-west."""
    bx, bz = np.array([[0.0, 0.0, 1.0]]), np.array([[-1.0, 0.0, 0.0]])
    dirs = pixel_view_directions(bx, bz, np.arange(N_SAMPLES), AOI)[0]
    ground = np.array([ellipsoid_line_intersection(SAT, d)[0] for d in dirs])
    return dirs, ground


def limb(centre_tangent_km=100.0):
    """The satellite pitched so the slit is vertical and its centre grazes 100 km: body x
    horizontal (east, perpendicular to the plane of the rays), body z towards the northern limb."""
    r_sat = np.linalg.norm(SAT)
    dep = np.arccos((R_eq + centre_tangent_km * 1e3) / r_sat)       # below the local horizontal
    bz = np.array([[-np.sin(dep), 0.0, np.cos(dep)]])
    bx = np.array([[0.0, 1.0, 0.0]])
    dirs = pixel_view_directions(bx, bz, np.arange(N_SAMPLES), AOI)[0]
    lla, dist = ray_tangent_point(SAT, dirs)
    return dirs, lla, dist


def panel_image(ax):
    """Pushbroom: one exposure images a strip of ground through the slit; on the detector the
    strip's pixels (samples) lie along one axis and the spectrum (bands) along the other."""
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    # ground grid in perspective: a parallelogram, motion towards the lower left
    def g(u, v):        # u: across track (0..1), v: along track (0..1, 0 = front)
        return 0.4 + 6.2 * u + 2.0 * v, 0.6 + 2.6 * v
    n_u, n_v, strip = 8, 6, 2
    for k in range(n_u + 1):
        ax.plot(*zip(g(k / n_u, 0), g(k / n_u, 1)), color=MUTED, lw=0.6)
    for k in range(n_v + 1):
        ax.plot(*zip(g(0, k / n_v), g(1, k / n_v)), color=MUTED, lw=0.6)
    for k in range(n_u):     # the strip seen now: one ground pixel per sample
        corners = [g(k / n_u, strip / n_v), g((k + 1) / n_u, strip / n_v), g((k + 1) / n_u, (strip + 1) / n_v),
                   g(k / n_u, (strip + 1) / n_v)]
        ax.add_patch(Polygon(corners, facecolor=color((n_u - 1 - k) / (n_u - 1) * (N_SAMPLES - 1)), edgecolor="white", lw=0.6))
    ax.annotate("", xy=g(-0.08, -0.05), xytext=g(-0.08, 0.9), arrowprops=dict(arrowstyle="-|>", color=REF, lw=1.2))
    ax.text(*g(-0.12, 0.55), "motion:\nthe next\nexposure is\nthe next line", ha="right", va="center", fontsize=8)
    ax.text(*g(0.5, -0.12), "one exposure sees one strip across track: its pixels are the samples",
            ha="center", va="top", fontsize=8)
    # optics: the strip -> slit -> spectrometer -> detector
    top_mid = g(0.5, (strip + 0.5) / n_v)
    slit = (4.4, 5.6)
    for u in (0, 1):
        ax.plot([g(u, (strip + 0.5) / n_v)[0], slit[0]], [g(u, (strip + 0.5) / n_v)[1], slit[1]],
                color=MUTED, lw=0.7, ls="--")
    ax.plot([slit[0] - 0.45, slit[0] + 0.45], [slit[1], slit[1]], color=REF, lw=2.2)
    ax.text(slit[0] + 0.55, slit[1], "slit", va="center", fontsize=8)
    ax.text(slit[0] + 0.55, slit[1] + 0.75, "spectrometer\n(spreads each point\nof the slit into a spectrum)",
            va="center", fontsize=7.5, color=MUTED)
    ax.annotate("", xy=(4.3, 7.0), xytext=(slit[0] - 0.05, slit[1] + 0.2),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, ls="--"))
    # detector frame: samples (x) by wavelength (y)
    x0, y0, w, h = 0.6, 7.0, 3.6, 2.3
    rainbow = plt.get_cmap("turbo")
    for j in range(12):
        for k in range(n_u):
            ax.add_patch(Rectangle((x0 + k * w / n_u, y0 + j * h / 12), w / n_u, h / 12,
                                   facecolor=rainbow(0.08 + 0.84 * j / 11), edgecolor="none", alpha=0.85))
    for k in range(n_u):
        ax.add_patch(Rectangle((x0 + k * w / n_u, y0 - 0.22), w / n_u, 0.18,
                               facecolor=color((n_u - 1 - k) / (n_u - 1) * (N_SAMPLES - 1)), edgecolor="white", lw=0.6))
    ax.add_patch(Rectangle((x0, y0), w, h, facecolor="none", edgecolor=REF, lw=0.8))
    ax.text(x0 + w / 2, y0 - 0.35, "samples (spatial, along the slit)\n← last … sample 0 →", ha="center",
            va="top", fontsize=8)
    ax.text(x0 - 0.12, y0 + h / 2, "bands\n(wavelength)", ha="right", va="center", fontsize=8, rotation=90)
    ax.text(x0 + w + 0.15, y0 + h - 0.05, "detector, one exposure:\nsamples × bands\n= one line of the image",
            va="top", fontsize=8)
    ax.set_title("(a) Pushbroom: a sample is one pixel along the slit", loc="left")


def panel_nadir(ax, dirs, ground):
    """Cross-section perpendicular to the flight: the fan of samples meets the ground."""
    km = 1e-3
    ys = ground[:, 1] * km
    for i in SHOWN:
        ax.plot([0, ys[i]], [H_SAT * km, (ground[i, 0] - R_eq) * km], color=color(i), lw=1.2)
    ax.scatter(ys, (ground[:, 0] - R_eq) * km, c=[color(i) for i in range(N_SAMPLES)], s=4, zorder=3)
    yy = np.linspace(-60, 60, 200)
    ax.plot(yy, -(yy ** 2) / (2 * R_eq * km), color=REF, lw=1.2)             # the ground, curved
    ax.plot(0, H_SAT * km, marker="s", color=REF, ms=7)
    ax.text(3, H_SAT * km, "satellite, 572 km\n(flying into the page)", va="center", fontsize=8)
    ax.text(ys[0], -22, f"sample 0\n{ys[0]:+.0f} km", ha="center", va="top", fontsize=8, color=MUTED)
    ax.text(ys[-1], -22, f"sample {N_SAMPLES - 1}\n{ys[-1]:+.0f} km", ha="center", va="top", fontsize=8, color=MUTED)
    ax.set_xlim(-60, 60); ax.set_ylim(-70, 640)
    ax.set_xlabel("across track, east of the sub-satellite point (km)")
    ax.set_ylabel("height (km)")
    ax.set_title(f"(b) Looking down: the samples spread across track\n"
                 f"(swath {abs(ys[-1] - ys[0]):.0f} km, one sample ≈ {abs(ys[-1] - ys[0]) / N_SAMPLES * 1e3:.0f} m)",
                 loc="left")


def panel_limb(ax, dirs, lla, dist):
    """Altitude along each ray against the distance from the satellite: a ray comes down from
    572 km, reaches its lowest point (the tangent point) and climbs again; the slit fans these
    out in height."""
    import pyproj
    to_lla = pyproj.Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
    s = np.linspace(0, 4.2e6, 600)
    ax.axhspan(-60, 0, color="#f2f2f2", zorder=0)
    ax.text(150, -32, "the Earth (below 0 km)", fontsize=8, color=MUTED, va="center")
    ax.axhspan(85, 105, color="#eef4fc", zorder=0)
    ax.text(4150, 95, "airglow layer", fontsize=8, color=ACCENT, va="center", ha="right")
    for i in SHOWN:
        pts = SAT + s[:, None] * dirs[i]
        alt = to_lla.transform(pts[:, 0], pts[:, 1], pts[:, 2])[2] / 1e3
        if lla[i, 2] < 0:                       # stops where it hits the ground
            stop = np.argmax(alt < 0)
            ax.plot(s[:stop + 1] / 1e3, alt[:stop + 1], color=color(i), lw=1.2)
            ax.plot(s[stop] / 1e3, 0, "x", color=color(i), ms=5)
        else:
            ax.plot(s / 1e3, alt, color=color(i), lw=1.2)
            ax.plot(dist[i] / 1e3, lla[i, 2] / 1e3, "o", color=color(i), ms=5, mec="white", mew=0.6, zorder=4)
    ax.plot(0, H_SAT / 1e3, marker="s", color=REF, ms=7)
    ax.text(60, H_SAT / 1e3 + 15, "satellite", fontsize=8)
    ax.set_xlim(0, 4200); ax.set_ylim(-60, 620)
    ax.set_xlabel("distance along the line of sight from the satellite (km)")
    ax.set_ylabel("altitude above the ellipsoid (km)")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_title("(c) At the limb, slit vertical: each sample's ray dips to its own\n"
                 "lowest height, the tangent point (dots; × = hits the Earth)", loc="left")


def panel_profile(ax, lla):
    alt = lla[:, 2] / 1e3
    idx = np.arange(N_SAMPLES)
    hit = alt < 0
    ax.axhspan(-50, 0, color="#f2f2f2", zorder=0)
    ax.text(N_SAMPLES * 0.02, -25, "rays that hit the Earth (negative altitude)", fontsize=8, color=MUTED, va="center")
    ax.axhspan(85, 105, color="#eef4fc", zorder=0)
    ax.text(N_SAMPLES * 0.98, 95, "airglow layer, about 85–105 km", fontsize=8, color=ACCENT, va="center", ha="right")
    ax.scatter(idx[~hit], alt[~hit], c=[color(i) for i in idx[~hit]], s=3, lw=0)
    ax.plot(idx[hit], np.maximum(alt[hit], -50), color=MUTED, lw=1, ls=":")
    for i in SHOWN:
        if alt[i] > 0:
            ax.plot(i, alt[i], "o", color=color(i), ms=4, mec="white", mew=0.5)
    step = np.median(np.abs(np.diff(alt[~hit])))
    ax.set_xlim(0, N_SAMPLES); ax.set_ylim(-50, np.nanmax(alt) * 1.05)
    ax.set_xlabel("sample (detector row along the slit)")
    ax.set_ylabel("tangent altitude (km)")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_title(f"(d) So along the slit, the samples are an altitude profile\n"
                 f"(one sample ≈ {step * 1e3:.0f} m of tangent altitude at the 100 km centre)", loc="left")


def main():
    nd, ground = nadir()
    ld, lla, dist = limb()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.6))
    panel_image(axes[0, 0])
    panel_nadir(axes[0, 1], nd, ground)
    panel_limb(axes[1, 0], ld, lla, dist)
    panel_profile(axes[1, 1], lla)
    fig.text(0.01, 0.005, "Computed with hypso.geometry (pixel_view_directions, ellipsoid_line_intersection, "
             "ray_tangent_point) for 572 km and the full 1216-row slit (8.135°); colour = sample index, "
             "the same in every panel.\n Attitudes made up: straight down, and pitched to the northern limb.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(OUT, "altitudes km:", np.round(lla[SHOWN, 2] / 1e3, 1))


if __name__ == "__main__":
    main()
