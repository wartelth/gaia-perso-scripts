from astroquery.gaia import Gaia
import astropy.units as u
from astropy.coordinates import SkyCoord

# Optional Gaia login
# Gaia.login(user='', password='')

coord = SkyCoord(ra=56.75*u.deg, dec=24.1167*u.deg, frame='icrs')  # Pleiades center
radius = 5 * u.deg

print("Radius:", radius)
print("Center coordinates (RA, Dec):", coord.ra.deg, coord.dec.deg)

query = f"""
SELECT TOP 10 source_id, ra, dec, parallax, pmra, pmdec, radial_velocity,
       phot_g_mean_mag, bp_rp
FROM gaiadr3.gaia_source
WHERE CONTAINS(
        POINT('ICRS', ra, dec),
        CIRCLE('ICRS', {coord.ra.deg}, {coord.dec.deg}, {radius.to(u.deg).value})
      )=1
  AND parallax IS NOT NULL
  AND parallax_over_error > 10
  AND abs(parallax) > 0.1
"""

print("Query:\n", query)

# Use async for large jobs, but here it's small
job = Gaia.launch_job_async(query)
print("Job submitted:", job)

table = job.get_results()
print("Number of rows received:", len(table))
print(table)

# Save results
output_file = 'pleiades_gaia_test.fits'
table.write(output_file, overwrite=True)
print("Saved table to", output_file)

import astropy.coordinates as coord
import astropy.units as u

# Assuming you have an Astropy Table 'table' with the columns above
c = coord.SkyCoord(
    ra=table['ra']*u.deg,
    dec=table['dec']*u.deg,
    distance=coord.Distance(parallax=table['parallax']*u.mas, allow_negative=False),  # handles negative parallaxes
    pm_ra_cosdec=table['pmra']*u.mas/u.yr,
    pm_dec=table['pmdec']*u.mas/u.yr,
    radial_velocity=table['radial_velocity']*u.km/u.s,   # will be NaN where missing
    frame='icrs'
)

# Heliocentric Cartesian (origin at Sun, X toward Galactic center, Z toward NGP)
cart = c.cartesian.xyz.to(u.pc)          # positions
vel = c.velocity.d_xyz.to(u.km/u.s)      # velocities (if RV exists)

# Add to your table/vaex df
table['X'], table['Y'], table['Z'] = cart.x.value, cart.y.value, cart.z.value