"""
This script draws the heat map of a mass-cut scan (written by mass_cut_scan.py) and marks the
regions where the dark photon width matters in a different way:

  A  m_D < M_B(1S): the A' peak is below the cut, so it is never integrated and the width
     hardly matters.
  B  M_B(1S) < m_D, string can't break (sqrt(sigma) < M_CHI): the peak passes the cut and
     dominates. There the result is proportional to 1 / width, but the code's width is the
     free-pair width, which confinement doesn't support.
  C  M_B(1S) < m_D, string can break (sqrt(sigma) > M_CHI): the peak dominates, and the A'
     can decay to dark mesons, whose total width is close to the free-pair width (duality).

The M_B(1S) = m_D line comes from the M_B column of the file, and the string-breaking line
sqrt(sigma) = M_CHI from sigma = C alpha_D m_D^2, with C and G_D read from the file's header.
The string-breaking line is a soft boundary: pair creation in the string goes as
exp(-pi M_CHI^2 / sigma), which turns on gradually. Nothing is recomputed.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from scan_files import describe, load_grid, read_settings

# ===== Parameters you can adjust =====

RESULTS = Path(__file__).parent / "results"
SCAN_FILE = RESULTS / "s_channel_masscut_C1_V00_13.6TeV_eps0.01_gD0.3_17x14.csv"
COLOR_MAP = "Blues"  # any matplotlib colormap name
COLOR_RANGE = (
    None  # (lowest, highest) cross section in pb for the color scale; None = automatic
)

# ===== End of adjustable parameters =====

INK, INK_2 = "#0b0b0b", "#52514e"
# a white outline keeps the lines readable on both the light and the dark cells
HALO = [patheffects.Stroke(linewidth=3.5, foreground="white"), patheffects.Normal()]


def log_edges(values):
    """Cell edges halfway between log-spaced scan points, for pcolormesh."""
    step = np.sqrt(values[1] / values[0])
    return np.geomspace(values[0] / step, values[-1] * step, len(values) + 1)


def crossing_line(m_d_values, m_chi_values, ratio):
    """For each M_CHI, the m_D where ratio[i_D, i_chi] crosses 1, interpolating log(ratio)
    linearly in log(m_D) between the two scan points on either side."""
    m_d_cross = np.full(len(m_chi_values), np.nan)
    for j in range(len(m_chi_values)):
        log_ratio = np.log(ratio[:, j])
        changes = np.flatnonzero(np.diff(np.sign(log_ratio)) != 0)
        if len(changes) == 0:
            continue
        k = changes[0]
        t = log_ratio[k] / (log_ratio[k] - log_ratio[k + 1])
        m_d_cross[j] = m_d_values[k] * (m_d_values[k + 1] / m_d_values[k]) ** t
    return m_d_cross


def extend_to(x, y, x_low, x_high):
    """Extend a line through the points (x, y) straight (on log-log axes) to x_low and
    x_high, so it reaches the edges of the heat map."""
    lx, ly = np.log(x), np.log(y)
    y_low = ly[0] + (ly[1] - ly[0]) / (lx[1] - lx[0]) * (np.log(x_low) - lx[0])
    y_high = ly[-1] + (ly[-1] - ly[-2]) / (lx[-1] - lx[-2]) * (np.log(x_high) - lx[-1])
    return np.r_[x_low, x, x_high], np.exp(np.r_[y_low, ly, y_high])


def label_angle(ax, x, y):
    """Angle in degrees, on screen, of the line through the points x and y (data
    coordinates), so a label can be written along it."""
    (x0, y0), (x1, y1) = ax.transData.transform(np.column_stack([x, y]))
    return np.degrees(np.arctan2(y1 - y0, x1 - x0))


settings = read_settings(SCAN_FILE)
if settings["mass_cut"] is None:
    raise SystemExit(f"{SCAN_FILE.name} is not a mass-cut scan (no MASS_CUT in the header)")
c_tension, v0 = settings["mass_cut"]
alpha_d = settings["g_d"] ** 2 / (4 * np.pi)

m_d_values, m_chi_values, totals = load_grid(SCAN_FILE)
# the fourth column is M_B(1S), in the same order as sigma
m_b = np.loadtxt(SCAN_FILE, delimiter=",", usecols=3).reshape(totals.shape)

x_edges, y_edges = log_edges(m_chi_values), log_edges(m_d_values)

# Line M_B(1S) = m_D, from the saved bound-state masses
m_d_bound = crossing_line(m_d_values, m_chi_values, m_b / m_d_values[:, None])
if np.isnan(m_d_bound).any():
    raise SystemExit("M_B(1S) = m_D isn't crossed at every M_CHI of the scan")
x_line, m_d_bound = extend_to(m_chi_values, m_d_bound, x_edges[0], x_edges[-1])
# Line sqrt(sigma) = M_CHI with sigma = C alpha_D m_D^2, i.e. m_D = M_CHI / sqrt(C alpha_D)
m_d_break = x_line / np.sqrt(c_tension * alpha_d)

fig, ax = plt.subplots(figsize=(7.8, 6.6))
mesh = ax.pcolormesh(
    x_edges,
    y_edges,
    np.ma.masked_where(totals <= 0, totals),
    norm="log",
    cmap=COLOR_MAP,
    shading="flat",
)
if COLOR_RANGE is not None:
    mesh.set_clim(*COLOR_RANGE)
ax.set_facecolor("#d9d9d9")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(x_edges[0], x_edges[-1])
ax.set_ylim(y_edges[0], y_edges[-1])

# Region B, hatched: the peak passes the cut but the string can't break
plt.rcParams["hatch.linewidth"] = 0.7
ax.fill_between(x_line, m_d_bound, m_d_break, facecolor="none", edgecolor="white",
                hatch="///", linewidth=0, alpha=0.7)

ax.plot(x_line, 2 * x_line, color=INK_2, lw=1.2, ls=(0, (1, 2)), path_effects=HALO)
ax.plot(x_line, m_d_bound, color=INK, lw=1.8, path_effects=HALO)
ax.plot(x_line, m_d_break, color=INK, lw=1.8, ls=(0, (5, 3)), path_effects=HALO)

ax.set_xlabel(r"Dark monopole mass $M_\chi$ (GeV)")
ax.set_ylabel(r"Dark photon mass $m_D$ (GeV)")
ax.set_title(describe(settings).replace(", $\\sqrt", "\n$\\sqrt", 1), fontsize=10)
fig.colorbar(mesh, label=r"$\sigma(pp \to \chi\bar{\chi})$ (pb)", pad=0.02)

ax.legend(
    handles=[
        Line2D([], [], color=INK, lw=1.8, label=r"$M_B(1S) = m_D$"),
        Line2D([], [], color=INK, lw=1.8, ls=(0, (5, 3)),
               label=rf"$\sqrt{{\sigma}} = M_\chi$, string breaking (soft); "
                     rf"$\sigma = C\alpha_D m_D^2$, $C$ = {c_tension:g}"),
        Line2D([], [], color=INK_2, lw=1.2, ls=(0, (1, 2)),
               label=r"$m_D = 2M_\chi$: the code's width opens $\chi\bar\chi$ above this"),
        Patch(facecolor="#6b8fb8", edgecolor="white", hatch="///",
              label="B: width the result depends on is not reliable"),
    ],
    loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=1, fontsize=8.5, frameon=False,
)
fig.tight_layout()
fig.canvas.draw()  # fix the layout, so the label angles below come out right

box = dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none", alpha=0.85)
ax.text(18, 2.2, "A   peak below the cut:\nthe width hardly matters", fontsize=8.5,
        color=INK, bbox=box, ha="center", va="center")
ax.text(2.2, 2500, "C   peak kept, string breaks:\n"
        "width $\\approx$ free-pair width (duality)", fontsize=8.5, color=INK, bbox=box,
        ha="left", va="center")
# B: along the middle of its band
x_b = np.array([4.0, 8.0])
y_b = np.sqrt(np.interp(np.log(x_b), np.log(x_line), m_d_bound)
              * x_b / np.sqrt(c_tension * alpha_d))
ax.text(np.sqrt(x_b[0] * x_b[1]), np.sqrt(y_b[0] * y_b[1]),
        "B   peak kept, string can't break:\nfree-pair width not reliable", fontsize=8,
        color=INK, bbox=box, ha="center", va="center", rotation=label_angle(ax, x_b, y_b),
        rotation_mode="anchor")

output = SCAN_FILE.with_name(SCAN_FILE.stem + "_regions.png")
fig.savefig(output, dpi=160)
print(f"Saved the figure to {output}")
plt.show()
