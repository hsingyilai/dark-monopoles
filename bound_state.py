"""
This script calculates the masses of the bound states of a dark monopole and antimonopole,
confined by the flux tube of the massive dark photon. The pair is treated as slow
(non-relativistic) in the potential

    V(r) = -alpha_D / r + sigma * r + V0,   sigma = C * alpha_D * m_D^2,   alpha_D = G_D^2 / (4 pi)

with G_D, C and V0 taken from fermion.py. Each level's mass is M_B = 2 M_CHI + E + V0, where
E is an eigenvalue of the radial Schrodinger equation with the reduced mass M_CHI / 2.
"""

import numpy as np
from scipy.linalg import eigh_tridiagonal

import fermion

# ===== Parameters you can adjust =====

M_CHI = 5.0  # dark monopole mass, GeV (the short-distance mass used in the cross sections)
M_D = 10.0  # dark photon mass, GeV

N_LEVELS = 3  # radial levels to compute for each angular momentum
L_VALUES = [0, 1]  # orbital angular momenta l (0 = S wave, 1 = P wave, ...)

# Numerical grid, in units of the natural length (2 mu sigma)^(-1/3). The defaults give
# the lowest few levels to about 1e-4; raise RHO_MAX for highly excited levels.
RHO_MAX = 30.0
N_GRID = 6000

# The G_D, C and V0 used here are set in fermion.py

# ===== End of adjustable parameters =====


def dimensionless_levels(lam, ell, n_levels):
    """Lowest levels of -u'' + (-lam/rho + rho + ell(ell+1)/rho^2) u = eps u, with
    u(0) = u(RHO_MAX) = 0. Returns eps, the normalized u (one column per level) and rho."""
    h = RHO_MAX / (N_GRID + 1)
    rho = h * np.arange(1, N_GRID + 1)  # interior points; u is zero at both ends
    potential = -lam / rho + rho + ell * (ell + 1) / rho**2
    # -u'' as a finite difference: (2 u_i - u_(i-1) - u_(i+1)) / h^2
    diagonal = 2 / h**2 + potential
    off_diagonal = -np.ones(N_GRID - 1) / h**2
    eps, u = eigh_tridiagonal(
        diagonal, off_diagonal, select="i", select_range=(0, n_levels - 1)
    )
    u = u / np.sqrt(h)  # normalize so that sum(u^2) * h = 1
    return eps, u, rho


def bound_states(m_chi, m_d, ell=0, n_levels=3):
    """Bound states of angular momentum ell for monopole mass m_chi and dark photon mass
    m_d (GeV), using fermion.G_D, fermion.C and fermion.V0. Returns a dict of arrays, one
    entry per radial level:
        energy   E above 2 m_chi, without V0 (GeV)
        mass     2 m_chi + E + V0 (GeV)
        radius   mean separation <r> (GeV^-1)
        v2       <p^2> / m_chi^2, the speed squared of each constituent
        psi0_sq  |psi(0)|^2 (GeV^3), only nonzero for ell = 0
    and the scalars sigma (GeV^2) and lam (strength of the Coulomb term, dimensionless)."""
    alpha_d = fermion.G_D**2 / (4 * np.pi)
    mu = m_chi / 2  # reduced mass of the pair
    sigma = fermion.C * alpha_d * m_d**2
    length = (2 * mu * sigma) ** (-1 / 3)  # natural length, GeV^-1
    energy_unit = (sigma**2 / (2 * mu)) ** (1 / 3)  # natural energy, GeV
    lam = alpha_d * 2 * mu * length  # Coulomb strength in these units

    eps, u, rho = dimensionless_levels(lam, ell, n_levels)
    h = rho[1] - rho[0]
    weight = u**2 * h  # probability per grid point, for each level (columns)
    energy = eps * energy_unit
    radius = length * np.sum(weight * rho[:, None], axis=0)
    # kinetic energy = E - <potential>, where the potential excludes the centrifugal term
    mean_potential = energy_unit * np.sum(weight * (rho - lam / rho)[:, None], axis=0)
    kinetic = energy - mean_potential
    # kinetic = p^2 / (2 mu) = p^2 / m_chi for the relative momentum p of each constituent
    v2 = kinetic / m_chi
    if ell == 0:
        # |psi(0)|^2 = u'(0)^2 / (4 pi), with u'(0) ~ u(h) / h, converted to GeV^3
        psi0_sq = (u[0] / rho[0]) ** 2 / length**3 / (4 * np.pi)
    else:
        psi0_sq = np.zeros(n_levels)
    return {
        "energy": energy,
        "mass": 2 * m_chi + energy + fermion.V0,
        "radius": radius,
        "v2": v2,
        "psi0_sq": psi0_sq,
        "sigma": sigma,
        "lam": lam,
    }


if __name__ == "__main__":
    alpha_d = fermion.G_D**2 / (4 * np.pi)
    sigma = fermion.C * alpha_d * M_D**2
    x = np.sqrt(sigma) / M_CHI
    print(
        f"M_CHI = {M_CHI:g} GeV, M_D = {M_D:g} GeV, G_D = {fermion.G_D:g} "
        f"(alpha_D = {alpha_d:.3e}), C = {fermion.C:g}, V0 = {fermion.V0:g} GeV"
    )
    print(
        f"sigma = {sigma:.4g} GeV^2, sqrt(sigma) = {np.sqrt(sigma):.4g} GeV, "
        f"x = sqrt(sigma)/M_CHI = {x:.3f}, "
        f"string-breaking exponent pi M_CHI^2/sigma = {np.pi / x**2:.3g}"
    )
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

    # Checks that the model applies: Coulomb term small, string formed inside the
    # bound state, slow constituents, and no string breaking
    ground = bound_states(M_CHI, M_D, 0, 1)
    checks = [
        ("Coulomb strength lambda << 1", ground["lam"], ground["lam"] < 0.3),
        ("<r> M_D >> 1 (string inside the state)", ground["radius"][0] * M_D,
         ground["radius"][0] * M_D > 3),
        ("v^2 below ~0.3 (non-relativistic)", ground["v2"][0], ground["v2"][0] < 0.3),
        ("pi M_CHI^2 / sigma >> 1 (no string breaking)", np.pi / x**2, np.pi / x**2 > 10),
    ]
    print()
    for text, value, ok in checks:
        print(f"{'ok  ' if ok else 'FAIL'} {text}: {value:.3g}")
