import astropy.coordinates as coord
import astropy.units as u
import fileinput

table = fileinput.open("pleiades_gaia_test.fits")

print(table)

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

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa

fig = plt.figure(figsize=(10,10))
ax = fig.add_subplot(111, projection='3d')
sc = ax.scatter(table['X'][::10], table['Y'][::10], table['Z'][::10],
                c=table['bp_rp'][::10], s=1, cmap='RdYlBu_r', alpha=0.5)
ax.set_xlabel('X (pc)'); ax.set_ylabel('Y (pc)'); ax.set_zlabel('Z (pc)')
plt.colorbar(sc, label='BP-RP color')
plt.show()