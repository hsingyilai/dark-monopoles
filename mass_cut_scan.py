"""
This script scans the s-channel cross section of fermionic dark magnetic monopole pairs in
the dark monopole mass and the dark photon mass, like k_cut_scan.py, but with a different
cut: it keeps only collisions with sqrt(s_hat) >= M_B(1S), the mass of the lightest
monopole-antimonopole bound state.

Why the cut: a massive dark photon confines the monopoles, so a free pair never exists and the
lightest state the collision can make is the ground state of the bound pair. Its mass, from
bound_state.py, replaces the free-pair threshold 2 M_CHI as the energy the collision must
reach. M_B(1S) is computed at every point with the G_D, C and V0 set in fermion.py.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad

import bound_state
import fermion

# ===== Parameters you can adjust =====

# Scan range of the dark monopole mass, in GeV
M_CHI_MIN = 1.0
M_CHI_MAX = 100.0
# 14 log-spaced points keep about the spacing of 2D_scan.py's 21 points over 1-1000 GeV
N_M_CHI = 14

# Scan range of the dark photon mass, in GeV
M_D_MIN = 1.0
M_D_MAX = 10000.0
# 17 log-spaced points are exactly the points of 2D_scan.py's 21-point scan above 1 GeV
N_M_D = 17

EPSREL = 1e-4  # relative accuracy of each integral; smaller is slower
COLOR_MAP = "Blues"  # any matplotlib colormap name

# The collision energy S, the couplings EPS and G_D, the constants C and V0 of the bound-state
# potential, the PDF set and the list of quarks are set in fermion.py

# ===== End of adjustable parameters =====


def sigma_from_quark_cut(pid, q, m_q, s_hat_min, epsrel=1e-4):
    """Like fermion.sigma_from_quark, but integrating only over s_hat >= s_hat_min.
    Returns the cross section from one quark flavour in GeV^-2 and its error estimate.
    Uses the current module values of M_CHI, M_D, EPS, G_D and S in fermion.
    """
    # Start at the pair threshold, the quark threshold or the cut, whichever is highest
    v_min = np.log(max(4 * fermion.M_CHI**2, 4 * m_q**2, s_hat_min) / fermion.S)
    if v_min >= 0:
        # the cut is above the proton-proton collision energy: nothing left
        return 0.0, 0.0

    # Same treatment of the resonance as fermion.sigma_from_quark. It matters when the pole
    # is above the cut, i.e. when m_D > M_B(1S).
    v_pole = np.log(fermion.M_D**2 / fermion.S)
    half_width = 30 * fermion.dark_photon_width(fermion.M_D, fermion.M_CHI) / fermion.M_D
    if v_min < v_pole < 0:
        v_limits = sorted(
            {
                v_min,
                max(v_min, v_pole - half_width),
                min(0.0, v_pole + half_width),
                0.0,
            }
        )
    else:
        v_limits = [v_min, 0.0]

    sigma_q = 0.0
    error = 0.0
    for v_low, v_high in zip(v_limits, v_limits[1:]):
        piece, piece_error = quad(
            fermion.integrand,
            v_low,
            v_high,
            args=(pid, q, m_q),
            epsabs=0,
            epsrel=epsrel,
            limit=200,
        )
        sigma_q += piece
        error += piece_error
    return sigma_q, error


def log_edges(values):
    """Cell edges halfway between log-spaced scan points, for pcolormesh."""
    step = np.sqrt(values[1] / values[0])
    return np.geomspace(values[0] / step, values[-1] * step, len(values) + 1)


m_chi_values = np.geomspace(M_CHI_MIN, M_CHI_MAX, N_M_CHI)
m_d_values = np.geomspace(M_D_MIN, M_D_MAX, N_M_D)
totals = np.zeros((N_M_D, N_M_CHI))  # totals[i, j]: m_d_values[i], m_chi_values[j]
bound_masses = np.zeros((N_M_D, N_M_CHI))  # M_B(1S) at each point, GeV

for i, m_d in enumerate(m_d_values):
    for j, m_chi in enumerate(m_chi_values):
        # fermion.integrand reads these two values from the fermion module
        fermion.M_D = m_d
        fermion.M_CHI = m_chi

        # the ground-state mass, from bound_state.py with fermion's G_D, C and V0
        m_b = bound_state.bound_states(m_chi, m_d, 0, 1)["mass"][0]
        bound_masses[i, j] = m_b
        s_hat_min = m_b**2
        for pid, q, m_q in fermion.QUARKS:
            sigma_q, error = sigma_from_quark_cut(pid, q, m_q, s_hat_min, epsrel=EPSREL)
            totals[i, j] += sigma_q * fermion.GEV2_TO_PB
        print(
            f"M_D = {m_d:.2f} GeV, M_CHI = {m_chi:.2f} GeV, M_B(1S) = {m_b:.4g} GeV: "
            f"total {totals[i, j]:.3e} pb"
        )

# Save every point to results/ before plotting, so closing the plot window can't lose the scan.
# The file name records the settings. An existing file is never overwritten: _2, _3, ... is added.
results_dir = Path(__file__).parent / "results"
results_dir.mkdir(exist_ok=True)
name = (
    f"s_channel_masscut_C{fermion.C:g}_V0{fermion.V0:g}_{np.sqrt(fermion.S) / 1000:g}TeV"
    f"_eps{fermion.EPS:g}_gD{fermion.G_D:g}_{N_M_D}x{N_M_CHI}"
)
path = results_dir / f"{name}.csv"
copy = 2
while path.exists():
    path = results_dir / f"{name}_{copy}.csv"
    copy += 1
header = (
    "sigma(pp -> chi chibar), s-channel q qbar -> gamma* -> A' -> chi chibar, "
    "from mass_cut_scan.py\n"
    "only sqrt(s_hat) >= M_B(1S), the ground-state mass from bound_state.py; zero where that "
    "is above sqrt(S)\n"
    f"MASS_CUT = M_B(1S), C = {fermion.C:g}, V0 = {fermion.V0:g} GeV\n"
    f"sqrt(S) = {np.sqrt(fermion.S) / 1000:g} TeV, EPS = {fermion.EPS:g}, "
    f"G_D = {fermion.G_D:g}, EPSREL = {EPSREL:g}, PDF {fermion.pdf.set().name}\n"
    f"m_D: {N_M_D} log points {M_D_MIN:g} to {M_D_MAX:g} GeV, "
    f"m_chi: {N_M_CHI} log points {M_CHI_MIN:g} to {M_CHI_MAX:g} GeV\n"
    'load: m_D, m_chi, sigma, M_B = np.loadtxt(path, delimiter=",", unpack=True)\n'
    "m_D_GeV,m_chi_GeV,sigma_pb,M_B_1S_GeV"
)
# one row per point, in the same order as the loop: m_D outer, m_chi inner
m_d_grid, m_chi_grid = np.meshgrid(m_d_values, m_chi_values, indexing="ij")
rows = np.column_stack(
    [m_d_grid.ravel(), m_chi_grid.ravel(), totals.ravel(), bound_masses.ravel()]
)
np.savetxt(path, rows, delimiter=",", fmt="%.10g", header=header)
print(f"Saved the scan to {path}")

fig, ax = plt.subplots(figsize=(7.5, 5.5))
# Points with nothing left after the cut can't go on a log color scale: hide them, and
# let the gray background show through there
mesh = ax.pcolormesh(
    log_edges(m_chi_values),
    log_edges(m_d_values),
    np.ma.masked_where(totals <= 0, totals),
    norm="log",
    cmap=COLOR_MAP,
    shading="flat",
)
ax.set_facecolor("#d9d9d9")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel(r"Dark monopole mass $M_\chi$ (GeV)")
ax.set_ylabel(r"Dark photon mass $m_D$ (GeV)")
ax.set_title(
    rf"$\sqrt{{S}}$ = {np.sqrt(fermion.S) / 1000:.1f} TeV, "
    rf"$\epsilon$ = {fermion.EPS:g}, $g_D$ = {fermion.G_D:g}, "
    rf"$\sqrt{{\hat s}} \geq M_B(1S)$, $C$ = {fermion.C:g}, $V_0$ = {fermion.V0:g} GeV",
    fontsize=10,
)
fig.colorbar(mesh, label=r"$\sigma(pp \to \chi\bar{\chi})$ (pb)")
fig.tight_layout()
plt.show()
