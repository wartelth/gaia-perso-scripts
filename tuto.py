import numpy as np
import pandas as pd
from astroquery.simbad import Simbad
from astropy.coordinates import SkyCoord
from astropy import units as u

cluster_name = 'NGC 2567'

print("Resetting SIMBAD fields")
Simbad.reset_votable_fields()

custom_simbad = Simbad()

print("Adding votable fields")
custom_simbad.add_votable_fields(
    'otype',
    'dim',
    'plx_value',
    'pmra',
    'pmdec'
)

print(f"Querying SIMBAD for object: {cluster_name}")
result = custom_simbad.query_object(cluster_name)
print("Raw SIMBAD result:")
print(result)

row = result[0]
print("Extracted row:")
print(row)

print("Converting RA/DEC to SkyCoord")
coord = SkyCoord(row['ra'], row['dec'], unit=(u.hourangle, u.deg))

ra = coord.ra
dec = coord.dec

print(f"RA (deg): {ra.deg}")
print(f"DEC (deg): {dec.deg}")

print("Checking major axis")
if not np.isnan(row['galdim_majaxis']):
    radius = row['galdim_majaxis'] * u.arcmin / 2
    print(f"Computed radius: {radius}")
else:
    radius = None
    print("No valid major axis; radius is None")
