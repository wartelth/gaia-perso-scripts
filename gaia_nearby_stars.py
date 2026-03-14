#!/usr/bin/env python3
"""
Gaia DR3 — nearby stars only (e.g. parallax > 1 mas => distance < 1 kpc).
Anonymous query, no registration. Saves CSV and optionally plots.
Run: pip install astroquery astropy matplotlib
     python gaia_nearby_stars.py
"""

from astroquery.gaia import Gaia
import numpy as np
import matplotlib.pyplot as plt

# Nearby: parallax > 1 mas => distance < 1000 pc
query = """
SELECT TOP 5000
    source_id, ra, dec, parallax, pmra, pmdec,
    phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag
FROM gaiadr3.gaia_source
WHERE parallax IS NOT NULL
  AND parallax > 1
  AND parallax_over_error > 5
  AND random_index < 5000000
"""

print("Fetching nearby Gaia DR3 sample (anonymous)...")
job = Gaia.launch_job(query)
results = job.get_results()
print(f"Received {len(results)} nearby stars.")

results.write("gaia_nearby_sample.csv", format="csv", overwrite=True)
print("Saved to gaia_nearby_sample.csv")

# Quick HR diagram
bp_rp = np.asarray(results["phot_bp_mean_mag"] - results["phot_rp_mean_mag"], dtype=float)
g_mag = np.asarray(results["phot_g_mean_mag"], dtype=float)
valid = np.isfinite(bp_rp) & np.isfinite(g_mag)
bp_rp_plot, g_mag_plot = bp_rp[valid], g_mag[valid]

fig, ax = plt.subplots(figsize=(8, 6))
ax.invert_yaxis()
ax.scatter(bp_rp_plot, g_mag_plot, s=3, alpha=0.7, c="darkgreen")
ax.set_xlabel("BP - RP (mag)")
ax.set_ylabel("G (mag)")
ax.set_title("Gaia DR3 — nearby stars (parallax > 1 mas)")
plt.tight_layout()
plt.savefig("gaia_nearby_hr.png", dpi=120)
print("Saved gaia_nearby_hr.png")
plt.show()
