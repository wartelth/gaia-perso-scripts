#!/usr/bin/env python3
"""
Generate experiment figures: orbit plane, 3D orbit, O–C residuals, covariance,
sky positions, and (if present) HR diagram from Gaia stellar sample.

Run from project root: python experiments/generate_plots.py
Output: output/experiment_plots/
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import gaia_access
from utils.io import load_config, load_sample_asteroid_list
from utils.visualization import (
    plot_sky_positions,
    plot_residuals_oc,
    plot_orbit_plane,
    plot_covariance_heatmap,
    plot_orbit_3d,
)
from core.orbit_determination import (
    fit_heteroscedastic_orbit,
    get_orbit_path,
    ELEMENT_NAMES,
)


def main():
    out_dir = ROOT / "output" / "experiment_plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Writing figures to {out_dir}")

    config = load_config()
    asteroid_list = load_sample_asteroid_list(config)
    epoch_ref = config.get("reference_epoch_mjd", 60000.0)

    for ast in asteroid_list:
        aid, name = ast["id"], ast["name"]
        print(f"  Processing {name} ({aid})...")

        gaia_df = gaia_access.load_gaia_astrometry(aid)
        ground_df = gaia_access.load_ground_astrometry(aid)
        combined = pd.concat([gaia_df, ground_df], ignore_index=True)
        if combined.empty:
            print(f"    No data, skip.")
            continue

        # Orbit fit
        result = fit_heteroscedastic_orbit(combined, epoch_ref)
        el = result["elements"]
        res_df = result["residuals_df"]

        # Sky positions
        fig_sky = plot_sky_positions(combined, title=f"Sky positions – {name}")
        fig_sky.write_html(out_dir / f"sky_{aid}.html")

        # O–C residuals
        fig_oc = plot_residuals_oc(
            res_df["epoch"].to_numpy(),
            res_df["ra_oc_arcsec"].to_numpy(),
            res_df["dec_oc_arcsec"].to_numpy(),
            title=f"O–C residuals – {name}",
        )
        fig_oc.write_html(out_dir / f"residuals_{aid}.html")

        # Covariance heatmap
        fig_cov = plot_covariance_heatmap(
            result["covariance"],
            element_names=ELEMENT_NAMES,
            title=f"Covariance – {name}",
        )
        fig_cov.write_html(out_dir / f"covariance_{aid}.html")

        # Orbit path (ecliptic plane and 3D)
        times, x_au, y_au, z_au = get_orbit_path(el, epoch_ref, n_pts=200, span_years=5.0)
        fig_plane = plot_orbit_plane(x_au, y_au, title=f"Orbit (ecliptic) – {name}")
        fig_plane.write_html(out_dir / f"orbit_plane_{aid}.html")
        fig_3d = plot_orbit_3d(x_au, y_au, z_au, title=f"Orbit 3D – {name}")
        fig_3d.write_html(out_dir / f"orbit_3d_{aid}.html")

    # My Gaia sample (stellar) – tous les plots "de ouf"
    gaia_csv = ROOT / "my_gaia_sample.csv"
    if gaia_csv.exists():
        print("  My Gaia sample (étoiles DR3) – génération des plots...")
        from experiments.gaia_stellar_plots import generate_all
        generate_all(gaia_csv, out_dir)

    print("Done.")


if __name__ == "__main__":
    main()
