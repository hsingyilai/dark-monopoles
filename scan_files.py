"""
Helpers for the scan results in results/: the settings written in a file's header, and the
cross sections as a grid. Used by reach.py, compare_channels.py and plot_scan.py, so a plot or
an estimate always uses the energy and couplings of the file it reads, not the values set in
fermion.py today.
"""

import re

import numpy as np

# Header spellings: the s-channel files write "sqrt(S) = 13.6 TeV, EPS = 0.01, G_D = 0.3" and
# the photon-fusion files "sqrt(s) = 13.6 TeV, eps = 0.01, gD = 0.3"; both are accepted.
_NUMBER = r"([0-9.eE+-]+)"
_REQUIRED = {
    "sqrt_s_tev": r"sqrt\(s\)\s*=\s*" + _NUMBER + r"\s*TeV",
    "eps": r"\beps\s*=\s*" + _NUMBER,
    "g_d": r"\bg_?d\s*=\s*" + _NUMBER,
}


def read_settings(path):
    """The settings in a results file's header, as a dict:
    sqrt_s_tev, eps, g_d (always present), k_cut (None without a cut), and channel
    ("s" for the s-channel, "gg" for photon fusion)."""
    header = " ".join(line for line in open(path) if line.startswith("#"))
    settings = {}
    for key, pattern in _REQUIRED.items():
        match = re.search(pattern, header, re.IGNORECASE)
        if match is None:
            raise SystemExit(f"{path.name}: no {key} in the header")
        settings[key] = float(match.group(1))
    match = re.search(r"K_CUT\s*=\s*" + _NUMBER, header)
    settings["k_cut"] = float(match.group(1)) if match else None
    if "photon fusion" in header:
        settings["channel"] = "gg"
    elif "s-channel" in header:
        settings["channel"] = "s"
    else:
        raise SystemExit(f"{path.name}: the header names neither channel")
    return settings


def common_settings(*paths):
    """Settings shared by several results files: stops if they differ in energy, epsilon,
    g_D or the cut, since comparing or combining them would then be meaningless."""
    settings = [read_settings(path) for path in paths]
    for key in ("sqrt_s_tev", "eps", "g_d", "k_cut"):
        values = [s[key] for s in settings]
        same = all(v is None for v in values) or (
            None not in values and np.allclose(values, values[0])
        )
        if not same:
            listing = ", ".join(f"{v} in {p.name}" for v, p in zip(values, paths))
            raise SystemExit(f"the files differ in {key}: {listing}")
    shared = dict(settings[0])
    shared.pop("channel")
    return shared


def describe(settings):
    """A plot title for the settings, in matplotlib's LaTeX: channel (if known), energy,
    couplings and cut."""
    parts = []
    channel = settings.get("channel")
    if channel == "gg":
        parts.append(r"$\gamma\gamma \to \chi\bar\chi$")
    elif channel == "s":
        parts.append(r"$q\bar q \to \gamma^* \to A' \to \chi\bar\chi$")
    parts.append(rf"$\sqrt{{s}}$ = {settings['sqrt_s_tev']:g} TeV")
    parts.append(rf"$\epsilon$ = {settings['eps']:g}, $g_D$ = {settings['g_d']:g}")
    if settings["k_cut"] is None:
        parts.append("no cuts")
    else:
        parts.append(rf"$M_{{\chi\bar\chi}} \geq {settings['k_cut']:g}\, m_D$")
    return ", ".join(parts)


def tag(settings):
    """A short file-name tag for the settings, e.g. 13.6TeV_eps0.01_gD0.3_kcut3."""
    text = f"{settings['sqrt_s_tev']:g}TeV_eps{settings['eps']:g}_gD{settings['g_d']:g}"
    if settings["k_cut"] is not None:
        text += f"_kcut{settings['k_cut']:g}"
    return text


def load_grid(path):
    """Read a results file into (m_D values, m_chi values, sigma[i_D, i_chi]) in pb."""
    columns = np.loadtxt(path, delimiter=",", unpack=True)
    m_d, m_chi, sigma = columns[0], columns[1], columns[2]
    m_d_values, m_chi_values = np.unique(m_d), np.unique(m_chi)
    if len(sigma) != len(m_d_values) * len(m_chi_values):
        raise SystemExit(f"{path.name}: {len(sigma)} points, not a full grid")
    # rows are written with m_D as the outer loop, so a reshape restores the grid
    return m_d_values, m_chi_values, sigma.reshape(len(m_d_values), len(m_chi_values))
