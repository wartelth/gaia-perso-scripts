"""
Plots "de ouf" pour My Gaia sample (étoiles Gaia DR3).
HR diagram (density), carte ciel, parallaxes, mouvements propres, HR en magnitude absolue.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.colors import LogNorm


# Style dark pro
BG = "#0e1117"
FG = "#fafafa"
AXES = "#94a3b8"
CMAP = "viridis"
CMAP_HR = "inferno"  # ou "plasma", "magma"


def _style_ax(ax):
    ax.set_facecolor(BG)
    ax.xaxis.label.set_color(FG)
    ax.yaxis.label.set_color(FG)
    ax.tick_params(colors=AXES)
    ax.title.set_color(FG)
    for spine in ax.spines.values():
        spine.set_color(AXES)


def plot_hr_density(df: pd.DataFrame, out_path: Path):
    """HR diagram en densité (hexbin / 2D hist) – pro look."""
    bp_rp = (df["phot_bp_mean_mag"] - df["phot_rp_mean_mag"]).to_numpy()
    g = df["phot_g_mean_mag"].to_numpy()
    valid = np.isfinite(bp_rp) & np.isfinite(g)
    bp_rp, g = bp_rp[valid], g[valid]

    fig, ax = plt.subplots(figsize=(10, 7))
    h = ax.hexbin(bp_rp, g, gridsize=60, mincnt=1, cmap=CMAP_HR, norm=LogNorm(), edgecolors="none")
    ax.invert_yaxis()
    ax.set_xlabel("BP − RP (mag)", fontsize=12)
    ax.set_ylabel("G (mag)", fontsize=12)
    ax.set_title("Gaia DR3 – Diagramme HR (densité)", fontsize=14)
    plt.colorbar(h, ax=ax, label="Nombre d'étoiles", pad=0.02)
    _style_ax(ax)
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()


def plot_sky_map(df: pd.DataFrame, out_path: Path):
    """Carte du ciel (RA, Dec) – points colorés par magnitude G."""
    ra = df["ra"].to_numpy()
    dec = df["dec"].to_numpy()
    g = df["phot_g_mean_mag"].to_numpy()
    valid = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(g)
    ra, dec, g = ra[valid], dec[valid], g[valid]

    fig, ax = plt.subplots(figsize=(12, 7))
    sc = ax.scatter(ra, dec, c=g, s=1.5, alpha=0.7, cmap="magma_r", vmin=g.min(), vmax=np.percentile(g, 95))
    ax.set_xlabel("Ascension droite (°)", fontsize=12)
    ax.set_ylabel("Déclinaison (°)", fontsize=12)
    ax.set_title("Gaia DR3 – Carte du ciel (couleur = G mag)", fontsize=14)
    plt.colorbar(sc, ax=ax, label="G (mag)", pad=0.02)
    ax.set_aspect("equal", adjustable="box")
    _style_ax(ax)
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()


def plot_parallax_dist(df: pd.DataFrame, out_path: Path):
    """Distribution des parallaxes (mas) – qualité / distances."""
    plx = df["parallax"].to_numpy()
    plx = plx[np.isfinite(plx) & (plx > 0) & (plx < 50)]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(plx, bins=60, color="#38bdf8", alpha=0.85, edgecolor="#0e1117")
    ax.axvline(plx.mean(), color="#f472b6", ls="--", lw=2, label=f"Moyenne = {plx.mean():.2f} mas")
    ax.set_xlabel("Parallaxe (mas)", fontsize=12)
    ax.set_ylabel("Nombre d'étoiles", fontsize=12)
    ax.set_title("Gaia DR3 – Distribution des parallaxes", fontsize=14)
    ax.legend(facecolor="#1e293b", edgecolor=AXES, labelcolor=FG)
    _style_ax(ax)
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()


def plot_proper_motion(df: pd.DataFrame, out_path: Path):
    """Mouvements propres (pmra, pmdec) – scatter coloré par G."""
    pmra = df["pmra"].to_numpy()
    pmdec = df["pmdec"].to_numpy()
    g = df["phot_g_mean_mag"].to_numpy()
    valid = np.isfinite(pmra) & np.isfinite(pmdec) & np.isfinite(g)
    pmra, pmdec, g = pmra[valid], pmdec[valid], g[valid]

    fig, ax = plt.subplots(figsize=(9, 8))
    sc = ax.scatter(pmra, pmdec, c=g, s=2, alpha=0.6, cmap="viridis", vmin=np.percentile(g, 5), vmax=np.percentile(g, 95))
    ax.axhline(0, color=AXES, ls=":", alpha=0.5)
    ax.axvline(0, color=AXES, ls=":", alpha=0.5)
    ax.set_xlabel("μ_α* (mas/an)", fontsize=12)
    ax.set_ylabel("μ_δ (mas/an)", fontsize=12)
    ax.set_title("Gaia DR3 – Mouvements propres (couleur = G mag)", fontsize=14)
    plt.colorbar(sc, ax=ax, label="G (mag)", pad=0.02)
    _style_ax(ax)
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()


def plot_hr_absolute(df: pd.DataFrame, out_path: Path):
    """HR en magnitude absolue M_G (pour parallaxe > 0). M_G = G + 5 log10(ϖ/100)."""
    plx = df["parallax"].to_numpy()
    g = df["phot_g_mean_mag"].to_numpy()
    bp_rp = (df["phot_bp_mean_mag"] - df["phot_rp_mean_mag"]).to_numpy()
    valid = np.isfinite(plx) & (plx > 0.1) & np.isfinite(g) & np.isfinite(bp_rp)
    plx, g, bp_rp = plx[valid], g[valid], bp_rp[valid]
    M_G = g + 5 * np.log10(plx / 100.0)

    fig, ax = plt.subplots(figsize=(10, 7))
    h = ax.hexbin(bp_rp, M_G, gridsize=55, mincnt=1, cmap="plasma", norm=LogNorm(), edgecolors="none")
    ax.invert_yaxis()
    ax.set_xlabel("BP − RP (mag)", fontsize=12)
    ax.set_ylabel("M_G (mag absolue)", fontsize=12)
    ax.set_title("Gaia DR3 – Diagramme HR (magnitude absolue)", fontsize=14)
    plt.colorbar(h, ax=ax, label="Nombre d'étoiles", pad=0.02)
    _style_ax(ax)
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()


def plot_mag_distributions(df: pd.DataFrame, out_path: Path):
    """Distributions des magnitudes G, BP, RP."""
    g = df["phot_g_mean_mag"].dropna().to_numpy()
    bp = df["phot_bp_mean_mag"].dropna().to_numpy()
    rp = df["phot_rp_mean_mag"].dropna().to_numpy()

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(g, bins=50, alpha=0.7, label="G", color="#38bdf8", density=True, edgecolor="none")
    ax.hist(bp, bins=50, alpha=0.7, label="BP", color="#f472b6", density=True, edgecolor="none")
    ax.hist(rp, bins=50, alpha=0.7, label="RP", color="#4ade80", density=True, edgecolor="none")
    ax.set_xlabel("Magnitude", fontsize=12)
    ax.set_ylabel("Densité", fontsize=12)
    ax.set_title("Gaia DR3 – Distributions des magnitudes", fontsize=14)
    ax.legend(facecolor="#1e293b", labelcolor=FG)
    _style_ax(ax)
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()


def plot_spatial_xy(df: pd.DataFrame, out_path: Path):
    """Projection (X, Y) dans le plan galactique (pc) – distance = 1/parallax * 1000 mas->pc."""
    plx = df["parallax"].to_numpy()
    ra = np.deg2rad(df["ra"].to_numpy())
    dec = np.deg2rad(df["dec"].to_numpy())
    valid = np.isfinite(plx) & (plx > 0.05) & np.isfinite(ra) & np.isfinite(dec)
    plx, ra, dec = plx[valid], ra[valid], dec[valid]
    dist_pc = 1000.0 / plx  # mas -> pc
    # Simplification: X = dist*cos(dec)*cos(ra), Y = dist*cos(dec)*sin(ra) (ICRS vers plan équatorial)
    x = dist_pc * np.cos(dec) * np.cos(ra)
    y = dist_pc * np.cos(dec) * np.sin(ra)
    # Limiter pour visu
    r = np.sqrt(x**2 + y**2)
    keep = r < 3000
    x, y = x[keep], y[keep]

    fig, ax = plt.subplots(figsize=(9, 9))
    ax.scatter(x, y, s=0.8, alpha=0.5, c="#7dd3fc")
    ax.scatter(0, 0, s=120, marker="*", color="gold", zorder=5, edgecolors="white")
    ax.set_xlabel("X (pc) – direction RA=0", fontsize=12)
    ax.set_ylabel("Y (pc)", fontsize=12)
    ax.set_title("Gaia DR3 – Plan (X,Y) héliocentrique (étoiles < 3 kpc)", fontsize=14)
    ax.set_aspect("equal", adjustable="box")
    _style_ax(ax)
    fig.patch.set_facecolor(BG)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, facecolor=BG, bbox_inches="tight")
    plt.close()


def generate_all(gaia_csv: Path, out_dir: Path):
    """Génère tous les plots Gaia stellar."""
    df = pd.read_csv(gaia_csv)
    required = ["ra", "dec", "parallax", "pmra", "pmdec", "phot_g_mean_mag", "phot_bp_mean_mag", "phot_rp_mean_mag"]
    if not all(c in df.columns for c in required):
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    plots = [
        ("hr_diagram_gaia_sample.png", plot_hr_density, "HR (densité)"),
        ("gaia_sky_map.png", plot_sky_map, "Carte ciel"),
        ("gaia_parallax_dist.png", plot_parallax_dist, "Parallaxes"),
        ("gaia_proper_motion.png", plot_proper_motion, "Mouvements propres"),
        ("gaia_hr_absolute.png", plot_hr_absolute, "HR magnitude absolue"),
        ("gaia_mag_distributions.png", plot_mag_distributions, "Distributions mag"),
        ("gaia_spatial_xy.png", plot_spatial_xy, "Plan XY (pc)"),
    ]
    for fname, func, label in plots:
        try:
            func(df, out_dir / fname)
            generated.append(fname)
            print(f"    Saved {fname} ({label})")
        except Exception as e:
            print(f"    Skip {fname}: {e}")
    return generated
