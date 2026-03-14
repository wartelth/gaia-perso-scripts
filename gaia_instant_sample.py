#!/usr/bin/env python3
"""
Instant Gaia DR3 sample — no registration, anonymous access.
Gets 5,000 real stars in seconds via the official Gaia Archive (astroquery).
Run: pip install astroquery astropy matplotlib pandas
     python gaia_instant_sample.py
"""

from astroquery.gaia import Gaia
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Instant anonymous query (TOP 5000, representative random sample) ---
query = """
SELECT TOP 5000
    source_id, ra, dec, parallax, pmra, pmdec,
    phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag
FROM gaiadr3.gaia_source
WHERE parallax IS NOT NULL
  AND random_index < 1000000
"""

print("Submitting query to Gaia Archive (anonymous)...")
job = Gaia.launch_job(query)
results = job.get_results()
print(f"Received {len(results)} stars.")

# Save for later
csv_file = "my_gaia_sample.csv"
results.write(csv_file, format="csv", overwrite=True)
print(f"Saved to {csv_file}")

# --- 2. HR diagram (G mag vs BP-RP color) ---
# BP-RP from separate columns (Gaia DR3)
bp_rp = np.asarray(results["phot_bp_mean_mag"] - results["phot_rp_mean_mag"], dtype=float)
g_mag = np.asarray(results["phot_g_mean_mag"], dtype=float)
valid = np.isfinite(bp_rp) & np.isfinite(g_mag)
bp_rp_plot = bp_rp[valid]
g_mag_plot = g_mag[valid]

fig, ax = plt.subplots(figsize=(8, 6))
ax.invert_yaxis()  # bright at top
ax.scatter(bp_rp_plot, g_mag_plot, s=2, alpha=0.6, c="navy")
ax.set_xlabel("BP - RP (mag)")
ax.set_ylabel("G (mag)")
ax.set_title("Gaia DR3 sample — HR diagram (anonymous, 5k stars)")
plt.tight_layout()
plt.savefig("gaia_hr_diagram.png", dpi=120)
print("Saved HR diagram to gaia_hr_diagram.png")
plt.show()
