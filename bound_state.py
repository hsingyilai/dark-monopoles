"""
This script calculates the masses of the bound states of a dark monopole and antimonopole,
confined by the flux tube of the massive dark photon, in the potential

    V(r) = -alpha_D / r + sigma * r + V0,   sigma = C * alpha_D * m_D^2,   alpha_D = G_D^2 / (4 pi)

with G_D, C and V0 taken from fermion.py. The kinetic energy is relativistic,
2 sqrt(p^2 + M_CHI^2) - 2 M_CHI for two particles of momentum p in their rest frame (the
spinless Salpeter equation), so the masses stay sensible when the monopoles are fast. For slow
monopoles it reduces to the Schrodinger equation, p^2 / M_CHI. Each level's mass is
M_B = 2 M_CHI + E + V0, where E is an eigenvalue of 2 sqrt(p^2 + M_CHI^2) - 2 M_CHI + V(r).

Running it prints the levels at one point (M_CHI, M_D), then computes the ground state (1S)
on the grid of 2D_scan.py, saves it to results/ and plots it.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh, eigh_tridiagonal

import fermion

# ===== Parameters you can adjust =====

# One point whose levels are printed in detail
M_CHI = 5.0  # dark monopole mass, GeV (the short-distance mass used in the cross sections)
M_D = 10.0  # dark photon mass, GeV

N_LEVELS = 3  # radial levels to compute for each angular momentum
L_VALUES = [0, 1]  # orbital angular momenta l (0 = S wave, 1 = P wave, ...)

# Grid for the ground-state map: the same ranges and points as 2D_scan.py
M_CHI_MIN = 1.0
M_CHI_MAX = 1000.0
N_M_CHI = 21
M_D_MIN = 0.1
M_D_MAX = 10000.0
N_M_D = 21
COLOR_MAP = "Blues"  # any matplotlib colormap name

# Numerical grid in r: N_GRID points from 0 to R_MAX_FACTOR times the size of the ground
# state, estimated as the smallest of the slow-string, fast-string and Coulomb sizes. The
# defaults give the lowest few levels to about 1e-3; raise both for highly excited levels.
R_MAX_FACTOR = 30.0
N_GRID = 1000

# The G_D, C and V0 used here are set in fermion.py

# ===== End of adjustable parameters =====


def ground_state_size(m_chi, sigma, alpha_d):
    """Rough size of the ground state (GeV^-1): the smallest of the slow-string size
    (m_chi sigma)^(-1/3), the fast-string size 1/sqrt(sigma) and the Coulomb (Bohr) radius
    2 / (alpha_d m_chi). Only used to place the numerical grid."""
    return min((m_chi * sigma) ** (-1 / 3), 1 / np.sqrt(sigma), 2 / (alpha_d * m_chi))


def bound_states(m_chi, m_d, ell=0, n_levels=3):
    """Bound states of angular momentum ell for monopole mass m_chi and dark photon mass
    m_d (GeV), using fermion.G_D, fermion.C and fermion.V0. Returns a dict of arrays, one
    entry per radial level:
        energy   E above 2 m_chi, without V0 (GeV)
        mass     2 m_chi + E + V0 (GeV)
        radius   mean separation <r> (GeV^-1)
        v2       <p^2 / (p^2 + m_chi^2)>, the speed squared of each constituent
        psi0_sq  |psi(0)|^2 (GeV^3), only nonzero for ell = 0
    and the scalar sigma (GeV^2)."""
    alpha_d = fermion.G_D**2 / (4 * np.pi)
    sigma = fermion.C * alpha_d * m_d**2

    # Grid for u(r) = r R(r): N_GRID interior points, u = 0 at r = 0 and at r_max
    r_max = R_MAX_FACTOR * ground_state_size(m_chi, sigma, alpha_d)
    h = r_max / (N_GRID + 1)
    r = h * np.arange(1, N_GRID + 1)

    # p^2 acting on u: -u'' + l(l+1)/r^2 u, as a finite difference (a tridiagonal matrix).
    # Its eigenvectors diagonalize p^2, so the square root can be taken on its eigenvalues.
    p2_diagonal = 2 / h**2 + ell * (ell + 1) / r**2
    p2_off_diagonal = -np.ones(N_GRID - 1) / h**2
    p2, p2_vectors = eigh_tridiagonal(p2_diagonal, p2_off_diagonal)
    # 2 sqrt(p^2 + m^2) - 2 m, written as 2 p^2 / (sqrt(p^2 + m^2) + m) so that it stays
    # accurate when p^2 << m^2
    kinetic = 2 * p2 / (np.sqrt(p2 + m_chi**2) + m_chi)
    hamiltonian = (p2_vectors * kinetic) @ p2_vectors.T
    hamiltonian[np.diag_indices(N_GRID)] += -alpha_d / r + sigma * r

    energy, u = eigh(hamiltonian, subset_by_index=[0, n_levels - 1])
    weight = u**2  # probability per grid point, for each level (columns)
    radius = np.sum(weight * r[:, None], axis=0)
    # speed squared p^2 / (p^2 + m^2), averaged over each state in the p^2 eigenbasis
    in_p2_basis = p2_vectors.T @ u
    v2 = np.sum(in_p2_basis**2 * (p2 / (p2 + m_chi**2))[:, None], axis=0)
    if ell == 0:
        # |psi(0)|^2 = u'(0)^2 / (4 pi), with u'(0) ~ u(h) / h and u normalized to 1
        psi0_sq = (u[0] / np.sqrt(h) / h) ** 2 / (4 * np.pi)
    else:
        psi0_sq = np.zeros(n_levels)
    return {
        "energy": energy,
        "mass": 2 * m_chi + energy + fermion.V0,
        "radius": radius,
        "v2": v2,
        "psi0_sq": psi0_sq,
        "sigma": sigma,
    }


if __name__ == "__main__":
    alpha_d = fermion.G_D**2 / (4 * np.pi)
    sigma = fermion.C * alpha_d * M_D**2
    print(
        f"M_CHI = {M_CHI:g} GeV, M_D = {M_D:g} GeV, G_D = {fermion.G_D:g} "
        f"(alpha_D = {alpha_d:.3e}), C = {fermion.C:g}, V0 = {fermion.V0:g} GeV"
    )
    print(f"sigma = {sigma:.4g} GeV^2, sqrt(sigma) = {np.sqrt(sigma):.4g} GeV")
    names = "SPDFGH"
    print(
        f"\n{'state':>6} {'E (GeV)':>9} {'M_B (GeV)':>10} {'M_B - M_D':>10} "
        f"{'<r> M_D':>8} {'v^2':>6} {'|psi(0)|^2 (GeV^3)':>19}"
    )
    for ell in L_VALUES:
        result = bound_states(M_CHI, M_D, ell, N_LEVELS)
        for n in range(N_LEVELS):
            label = f"{n + 1}{names[ell] if ell < len(names) else f'l={ell}'}"
            psi0 = f"{result['psi0_sq'][n]:.4g}" if ell == 0 else "-"
            print(
                f"{label:>6} {result['energy'][n]:9.4f} {result['mass'][n]:10.4f} "
                f"{result['mass'][n] - M_D:10.4f} {result['radius'][n] * M_D:8.2f} "
                f"{result['v2'][n]:6.3f} {psi0:>19}"
            )


    # ----- ground state (1S) on the grid of 2D_scan.py -----
    m_chi_values = np.geomspace(M_CHI_MIN, M_CHI_MAX, N_M_CHI)
    m_d_values = np.geomspace(M_D_MIN, M_D_MAX, N_M_D)
    mass = np.zeros((N_M_D, N_M_CHI))  # mass[i, j]: m_d_values[i], m_chi_values[j]
    energy = np.zeros((N_M_D, N_M_CHI))
    for i, m_d in enumerate(m_d_values):
        for j, m_chi in enumerate(m_chi_values):
            ground = bound_states(m_chi, m_d, 0, 1)
            mass[i, j] = ground["mass"][0]
            energy[i, j] = ground["energy"][0]

    # Save every point to results/, like the scans; an existing file is never overwritten
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)
    name = f"bound_state_1S_gD{fermion.G_D:g}_C{fermion.C:g}_V0{fermion.V0:g}_{N_M_D}x{N_M_CHI}"
    path = results_dir / f"{name}.csv"
    copy = 2
    while path.exists():
        path = results_dir / f"{name}_{copy}.csv"
        copy += 1
    header = (
        "ground state (1S) of a dark monopole-antimonopole pair, from bound_state.py\n"
        f"V(r) = -alpha_D/r + sigma r + V0, sigma = C alpha_D m_D^2, G_D = {fermion.G_D:g}, "
        f"C = {fermion.C:g}, V0 = {fermion.V0:g} GeV; M_B = 2 m_chi + E + V0\n"
        f"m_D: {N_M_D} log points {M_D_MIN:g} to {M_D_MAX:g} GeV, "
        f"m_chi: {N_M_CHI} log points {M_CHI_MIN:g} to {M_CHI_MAX:g} GeV (as in 2D_scan.py)\n"
        'load: m_D, m_chi, M_B, E = np.loadtxt(path, delimiter=",", unpack=True)\n'
        "m_D_GeV,m_chi_GeV,M_B_GeV,E_GeV"
    )
    # one row per point, in the same order as the loop: m_D outer, m_chi inner
    m_d_grid, m_chi_grid = np.meshgrid(m_d_values, m_chi_values, indexing="ij")
    rows = np.column_stack([m_d_grid.ravel(), m_chi_grid.ravel(), mass.ravel(), energy.ravel()])
    np.savetxt(path, rows, delimiter=",", fmt="%.10g", header=header)
    print(f"\nSaved the ground-state masses to {path}")

    def log_edges(values):
        """Cell edges halfway between log-spaced points, for pcolormesh."""
        step = np.sqrt(values[1] / values[0])
        return np.geomspace(values[0] / step, values[-1] * step, len(values) + 1)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    mesh = ax.pcolormesh(
        log_edges(m_chi_values),
        log_edges(m_d_values),
        mass,
        norm="log",
        cmap=COLOR_MAP,
        shading="flat",
    )
    # Where the ground state is as heavy as the dark photon
    if (mass - m_d_grid).min() < 0 < (mass - m_d_grid).max():
        ax.contour(m_chi_values, m_d_values, mass - m_d_grid, levels=[0.0], colors="#0b0b0b",
                   linewidths=1.5)
        ax.plot([], [], color="#0b0b0b", lw=1.5, label=r"$M_B(1S) = m_D$")
        ax.legend(loc="lower right", fontsize=9, framealpha=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Dark monopole mass $M_\chi$ (GeV)")
    ax.set_ylabel(r"Dark photon mass $m_D$ (GeV)")
    ax.set_title(
        rf"Ground-state mass, $g_D$ = {fermion.G_D:g}, $C$ = {fermion.C:g}, "
        rf"$V_0$ = {fermion.V0:g} GeV"
    )
    fig.colorbar(mesh, label=r"$M_B(1S) = 2M_\chi + E + V_0$ (GeV)")
    fig.tight_layout()
    output = path.with_suffix(".png")
    fig.savefig(output, dpi=160)
    print(f"Saved the figure to {output}")
    plt.show()
