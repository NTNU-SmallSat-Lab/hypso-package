"""How the satellite is turned relative to its flight: docs/figures/geometry/orientation_axes.png
and docs/figures/geometry/orientation.png.

    PYTHONPATH=hypso python docs/scripts/orientation_figure.py [HYPSO2_CSV [HYPSO1_CSV]]

orientation_axes.png: the satellite and its body axes in 3D over the ground, in both
orientations, with the slit's lines of sight (from pixel_view_directions) and where sample 0
lands. A schematic: the box is not the real spacecraft, and height and field of view are not to
scale (the fan is widened so it can be seen).

orientation.png:

(a), (b): one exposure of a north-to-south (descending) pass seen from above, with body x
against and along the flight direction. The ground points of the slit are computed with the
package's own functions (pixel_view_directions, ellipsoid_line_intersection) for a satellite
572 km over the equator looking straight down; only the attitude is made up.

(c): which way the library captures fly, against latitude. Reads the per-capture tables that
docs/scripts/along_track_check.py writes (not in the repository: they list library captures),
default ~/HYPSO/analyses/georef_attitude_frame/along_track.csv (HYPSO-2) and
along_track_hypso1.csv (HYPSO-1). A capture's body x points along the flight when the
footprint moves towards +x (``speed_kms`` > 0). Captures more than 30 km off are left out.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from hypso.geometry import pixel_view_directions
from hypso.geometry.utils import R_eq, ellipsoid_line_intersection

OUT = Path(__file__).resolve().parents[1] / "figures" / "geometry" / "orientation.png"
OUT_AXES = OUT.with_name("orientation_axes.png")
DATA = Path.home() / "HYPSO" / "analyses" / "georef_attitude_frame"
REF, MUTED = "#191919", "#666666"
AGAINST, ALONG = "#257de0", "#f47230"     # fixed order: the common case first
CMAP = plt.get_cmap("Greys")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.labelcolor": REF, "xtick.color": MUTED,
                     "ytick.color": MUTED, "legend.frameon": False, "savefig.dpi": 160})

H_SAT = 572e3
N_SAMPLES = 1216
SAT = np.array([R_eq + H_SAT, 0.0, 0.0])     # over the equator at 0 E: east = ECEF +y, north = +z
DOWN = np.array([-1.0, 0.0, 0.0])
NORTH, SOUTH = np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
norm = Normalize(-400, N_SAMPLES)


def slit_on_ground(body_x):
    """East and north (km) of every sample's ground point, body z straight down."""
    dirs = pixel_view_directions(body_x[None, :], DOWN[None, :], np.arange(N_SAMPLES), 0)[0]
    ground = np.array([ellipsoid_line_intersection(SAT, d)[0] for d in dirs])
    return ground[:, 1] / 1e3, ground[:, 2] / 1e3


def panel_pass(ax, body_x, title, colour):
    east, north = slit_on_ground(body_x)
    body_y = np.cross(DOWN, body_x)              # y = z x x
    # already imaged: the ground the slit swept before (north of it, the pass goes south)
    ax.fill_between([east.min(), east.max()], 0, 60, color="#eeeeee", lw=0)
    ax.text(-20, 55, "already imaged", ha="center", va="center", color=MUTED, fontsize=8)
    # the slit on the ground, light at sample 0 to dark at the last sample
    for i in range(0, N_SAMPLES - 16, 16):
        ax.plot(east[i:i + 17], north[i:i + 17], color=CMAP(norm(i)), lw=5, solid_capstyle="butt")
    ax.plot(east[0], north[0], "o", ms=7, mfc="white", mec=REF, mew=1.2)
    i0 = 0
    ax.annotate("sample 0", (east[i0], north[i0]), xytext=(east[i0], -22), ha="center",
                fontsize=8.5, color=REF, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.annotate(f"sample {N_SAMPLES - 1}", (east[-1], north[-1]), xytext=(east[-1], -22), ha="center",
                fontsize=8.5, color=REF, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    # flight direction and the body axes, projected on the ground (east, north)
    L = 32
    ax.annotate("", xy=(-66, -48), xytext=(-66, 12),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=2.2))
    ax.text(-66, 22, "flight\n(N to S)", color=MUTED, fontsize=8, ha="center", va="center")
    for vec, name in ((body_x, "body x"), (body_y, "body y")):
        e, n = vec[1] * L, vec[2] * L
        ax.annotate("", xy=(e, n), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.8))
        ax.text(e * 0.6, n * 1.22 + (7 if n >= 0 else -4), name, color=colour, ha="center",
                va="center", fontsize=8.5, fontweight="bold")
    ax.plot(0, 0, "o", color=REF, ms=4)
    ax.text(-3, -7, "nadir", fontsize=7.5, color=MUTED, ha="right")
    ax.set_xlim(-80, 75); ax.set_ylim(-55, 62); ax.set_aspect("equal")
    ax.set_xlabel("east (km)"); ax.set_ylabel("north (km)")
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.set_title(title, loc="left")
    return east[0]


def orientation_table(path):
    d = pd.read_csv(path)
    d = d[d.at_rebuilt_km.abs() < 30]
    return pd.DataFrame({"latitude": d.latitude, "along": d.speed_kms > 0})


def panel_latitude(ax, tables):
    bins = np.arange(-60, 75, 5)
    width = 2.0
    for k, (sat, t) in enumerate(tables):
        for along, colour, shift in ((False, AGAINST, -width / 2), (True, ALONG, width / 2)):
            v = t.latitude[t.along == along]
            h, e = np.histogram(v, bins)
            centres = (e[:-1] + e[1:]) / 2
            if k == 0:
                ax.barh(centres + shift, h, height=width, color=colour, lw=0,
                        label=f"body x {'along' if along else 'against'} the flight")
            else:
                ax.barh(centres + shift, -h, height=width, color=colour, lw=0)
    ax.axvline(0, color=MUTED, lw=0.8)
    xmax = ax.get_xlim()
    lim = max(abs(xmax[0]), abs(xmax[1]))
    ax.set_xlim(-lim, lim)
    ticks = ax.get_xticks()
    ax.set_xticks(ticks); ax.set_xticklabels([f"{abs(int(t))}" for t in ticks])
    ax.set_xlim(-lim, lim)
    (s2, t2), (s1, t1) = tables
    ax.text(lim * 0.95, -57, f"{int((~t2.along).sum())} against, {int(t2.along.sum())} along",
            ha="right", va="bottom", fontsize=8, color=REF)
    ax.text(-lim * 0.95, -57, f"{int((~t1.along).sum())} against, {int(t1.along.sum())} along",
            ha="left", va="bottom", fontsize=8, color=REF)
    ax.set_xlabel("captures per 5 degrees of latitude")
    ax.set_ylabel("capture latitude (deg)")
    ax.legend(loc="lower left", fontsize=8, bbox_to_anchor=(0.0, 0.1))
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.text(-lim * 0.5, 71, "HYPSO-1", ha="center", fontsize=8.5, color=REF, fontweight="bold")
    ax.text(lim * 0.5, 71, "HYPSO-2", ha="center", fontsize=8.5, color=REF, fontweight="bold")
    ax.set_ylim(-60, 76)
    ax.set_title("(c) Library captures, all north to south", loc="left")


def _box(ax, centre, axes, half, colour):
    """A box with edges along the body axes; the +z face (towards the Earth) darker, with the slit."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    bx, by, bz = axes
    corner = lambda i, j, k: centre + i * half[0] * bx + j * half[1] * by + k * half[2] * bz
    faces, colours = [], []
    for sign in (-1, 1):
        faces.append([corner(sign, j, k) for j, k in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); colours.append("#e4e4e4")
        faces.append([corner(i, sign, k) for i, k in ((-1, -1), (1, -1), (1, 1), (-1, 1))]); colours.append("#d4d4d4")
        faces.append([corner(i, j, sign) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        colours.append("#9a9a9a" if sign == 1 else "#f0f0f0")
    ax.add_collection3d(Poly3DCollection(faces, facecolors=colours, edgecolors="#555555", linewidths=0.6, alpha=0.95))
    # the slit on the +z face: long along body y
    slit = [centre + half[2] * 1.01 * bz + i * 0.12 * half[0] * bx + j * 0.8 * half[1] * by
            for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    ax.add_collection3d(Poly3DCollection([slit], facecolors=REF, edgecolors=REF))


def panel_axes(ax, body_x, title, colour, h=60.0, widen=5.0):
    """Local east-north-up, not to scale: satellite at height h over (0, 0), pass north to south."""
    down = np.array([0.0, 0.0, -1.0])
    body_y = np.cross(down, body_x)
    sat = np.array([0.0, 0.0, h])
    # lines of sight from the package (frame-free: body axes in, unit vectors out), met with z = 0
    samples = np.arange(N_SAMPLES)
    dirs = pixel_view_directions(body_x[None, :], down[None, :], samples, 0)[0]
    t = h / -dirs[:, 2]
    ground = sat + t[:, None] * dirs
    ground[:, :2] *= widen                                   # widen the fan so it can be seen
    # ground: the strip already imaged (north of the slit), the slit, the ground track
    w = np.abs(ground[:, 0]).max()
    ax.plot_surface(np.array([[-w, w], [-w, w]]), np.array([[0, 0], [45, 45]]), np.zeros((2, 2)),
                    color="#e9e9e9", alpha=0.6, lw=0, shade=False)
    ax.text(-w, 46, 0, "already imaged", color=MUTED, fontsize=7.5)
    for i in range(0, N_SAMPLES - 16, 16):
        ax.plot(ground[i:i + 17, 0], ground[i:i + 17, 1], 0, color=CMAP(norm(i)), lw=4)
    ax.plot([0, 0], [55, -55], [0, 0], color=MUTED, lw=1, ls=":")
    ax.quiver(-w - 12, 25, 0, 0, -45, 0, color=MUTED, lw=2.2, arrow_length_ratio=0.18)
    ax.text(-w - 12, 30, 0, "flight", color=MUTED, fontsize=8, ha="center")
    # the fan: edges and centre
    for i, ls in ((0, "--"), (N_SAMPLES // 2, "-"), (N_SAMPLES - 1, "--")):
        ax.plot([sat[0], ground[i, 0]], [sat[1], ground[i, 1]], [sat[2], 0], color=MUTED, lw=0.9, ls=ls)
    ax.scatter(*ground[0], s=40, facecolor="white", edgecolor=REF, depthshade=False, zorder=10)
    ax.text(ground[0, 0], ground[0, 1] - 12, 0, "sample 0", fontsize=9, ha="center", color=REF,
            fontweight="bold")
    # the satellite and its axes
    _box(ax, sat, (body_x, body_y, down), (5.0, 8.0, 4.0), colour)
    L = 24
    for vec, name, off in ((body_x, "x", (0, 0, 4)), (body_y, "y", (0, 0, 4)), (down, "z (boresight)", (2, 0, 0))):
        ax.quiver(*sat, *(vec * L), color=colour, lw=2.2, arrow_length_ratio=0.18)
        ax.text(*(sat + vec * L * 1.15 + np.array(off)), f"body {name}", color=colour, fontsize=9,
                fontweight="bold", ha="left" if name.startswith("z") else "center")
    # compass
    c = np.array([-40.0, -48.0, 0.0])
    ax.quiver(*c, 0, 12, 0, color=REF, lw=1, arrow_length_ratio=0.3)
    ax.quiver(*c, 12, 0, 0, color=REF, lw=1, arrow_length_ratio=0.3)
    ax.text(c[0], c[1] + 16, 0, "N", fontsize=8, ha="center")
    ax.text(c[0] + 16, c[1], 0, "E", fontsize=8, va="center")
    ax.set_xlim(-55, 55); ax.set_ylim(-55, 55); ax.set_zlim(0, 85)
    ax.set_box_aspect((1, 1, 0.8), zoom=1.35)
    ax.view_init(elev=18, azim=-28)
    ax.set_axis_off()
    ax.set_title(title, loc="left", fontsize=9.5, y=0.9)
    return ground[0, 0]


def figure_axes():
    fig = plt.figure(figsize=(12, 6.2))
    a = fig.add_subplot(1, 2, 1, projection="3d")
    b = fig.add_subplot(1, 2, 2, projection="3d")
    e_a = panel_axes(a, np.array([0.0, 1.0, 0.0]), "(a) Body x against the flight (most captures)\n"
                     "body y = z × x points east: sample 0 is east", AGAINST)
    e_b = panel_axes(b, np.array([0.0, -1.0, 0.0]), "(b) Body x along the flight (southern captures)\n"
                     "turned 180° about z: body y and sample 0 are west", ALONG)
    assert e_a > 0 > e_b
    fig.text(0.5, 0.02, "Schematic, not to scale: the box is not the spacecraft; height and field of view "
             "are not to scale. Lines of sight from pixel_view_directions.", ha="center", fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.02, bottom=0.04, wspace=0.0)
    fig.savefig(OUT_AXES, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(OUT_AXES)


def main():
    figure_axes()
    h2 = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "along_track.csv"
    h1 = Path(sys.argv[2]) if len(sys.argv) > 2 else DATA / "along_track_hypso1.csv"
    fig = plt.figure(figsize=(12.5, 5.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.25], wspace=0.28)
    e_against = panel_pass(fig.add_subplot(gs[0]), NORTH,
                           "(a) Body x against the flight\n(most captures; northern hemisphere)", AGAINST)
    e_along = panel_pass(fig.add_subplot(gs[1]), SOUTH,
                         "(b) Body x along the flight\n(southern hemisphere)", ALONG)
    assert e_against > 0 > e_along, "sample 0 should be east in (a), west in (b)"
    panel_latitude(fig.add_subplot(gs[2]), [("HYPSO-2", orientation_table(h2)), ("HYPSO-1", orientation_table(h1))])
    fig.subplots_adjust(left=0.05, right=0.99, top=0.86, bottom=0.11)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(OUT, f"sample 0 east of nadir: {e_against:+.1f} km (a), {e_along:+.1f} km (b)")


if __name__ == "__main__":
    main()
