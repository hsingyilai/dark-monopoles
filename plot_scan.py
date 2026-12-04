"""
This script draws the heat map of a saved scan in results/, in the same style as 2D_scan.py,
without recomputing anything. It works for any results file: s-channel or photon fusion, with
or without the k cut. The title (channel, energy, couplings and cut) is read from the file's
header, so it always matches the scan.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scan_files import describe, load_grid, read_settings

# ===== Parameters you can adjust =====

RESULTS = Path(__file__).parent / "results"
SCAN_FILE = RESULTS / "s_channel_13.6TeV_eps0.01_gD0.3_21x21.csv"
COLOR_MAP = "Blues"  # any matplotlib colormap name
COLOR_RANGE = (
    None  # (lowest, highest) cross section in pb for the color scale; None = automatic
)

# ===== End of adjustable parameters =====


def log_edges(values):
    """Cell edges halfway between log-spaced scan points, for pcolormesh."""
    step = np.sqrt(values[1] / values[0])
    return np.geomspace(values[0] / step, values[-1] * step, len(values) + 1)


m_d_values, m_chi_values, totals = load_grid(SCAN_FILE)
settings = read_settings(SCAN_FILE)

fig, ax = plt.subplots(figsize=(7.5, 5.5))
# Points with nothing left after a cut can't go on a log color scale: hide them, and let the
# gray background show through there
mesh = ax.pcolormesh(
    log_edges(m_chi_values),
    log_edges(m_d_values),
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
ax.set_xlabel(r"Dark monopole mass $M_\chi$ (GeV)")
ax.set_ylabel(r"Dark photon mass $m_D$ (GeV)")
title = describe(settings)
if np.any(totals <= 0):
    title += " (gray: nothing left)"
ax.set_title(title, fontsize=10)
fig.colorbar(mesh, label=r"$\sigma(pp \to \chi\bar{\chi})$ (pb)")
fig.tight_layout()
output = SCAN_FILE.with_suffix(".png")
fig.savefig(output, dpi=160)
print(f"Saved the figure to {output}")
plt.show()
