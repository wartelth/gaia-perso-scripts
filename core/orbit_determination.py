"""
Heteroscedastic orbit determination: combine Gaia + ground, fit osculating elements.

Uses scipy.optimize + custom weighted least-squares; Astropy for geometry
and element conversion. Outputs elements, covariance, residuals, reference epoch.
"""

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import scipy.optimize as opt
from astropy import units as u
from astropy.coordinates import solar_system_ephemeris, get_body_barycentric
from astropy.time import Time

# Ensure we have ephemeris for Earth
try:
    solar_system_ephemeris.set("jpl")
except Exception:
    solar_system_ephemeris.set("builtin")

from utils.weighting import weights_from_dataframe

# Element names for 6-vector: a (AU), e, i (rad), Omega (rad), omega (rad), M (rad)
ELEMENT_NAMES = ["a", "e", "i", "Omega", "omega", "M"]


def _elements_to_state(elements: np.ndarray, gm_sun_au: float = 2.959122082855909e-04) -> Tuple[np.ndarray, np.ndarray]:
    """Convert (a, e, i, Omega, omega, M) to heliocentric ecliptic position and velocity (AU, AU/day)."""
    a, e, i, Omega, omega, M = elements
    # Mean motion n = sqrt(GM/a^3) in rad/day when a in AU, GM in AU^3/day^2
    n = np.sqrt(gm_sun_au / (a ** 3))
    # Eccentric anomaly from Kepler equation M = E - e*sin(E)
    E = opt.fsolve(lambda E: E - e * np.sin(E) - M, M)[0]
    # True anomaly
    nu = 2 * np.arctan2(np.sqrt(1 + e) * np.sin(E / 2), np.sqrt(1 - e) * np.cos(E / 2))
    # Distance
    r = a * (1 - e * np.cos(E))
    # Position in orbital plane
    x_orb = r * np.cos(nu)
    y_orb = r * np.sin(nu)
    # Velocity in orbital plane (dx/dt, dy/dt) from vis-viva and tangent
    v_r = n * a * e * np.sin(E) / (1 - e * np.cos(E))
    v_t = n * a * np.sqrt(1 - e * e) / (1 - e * np.cos(E))
    vx_orb = -np.sin(nu) * v_t + np.cos(nu) * v_r
    vy_orb = np.cos(nu) * v_t + np.sin(nu) * v_r
    # Rotate to ecliptic: Rz(-Omega) Rx(-i) Rz(-omega)
    cO, sO = np.cos(Omega), np.sin(Omega)
    ci, si = np.cos(i), np.sin(i)
    co, so = np.cos(omega), np.sin(omega)
    # Position
    x_ecl = (cO * co - sO * so * ci) * x_orb + (-cO * so - sO * co * ci) * y_orb
    y_ecl = (sO * co + cO * so * ci) * x_orb + (-sO * so + cO * co * ci) * y_orb
    z_ecl = (so * si) * x_orb + (co * si) * y_orb
    pos = np.array([x_ecl, y_ecl, z_ecl])
    # Velocity
    vx_ecl = (cO * co - sO * so * ci) * vx_orb + (-cO * so - sO * co * ci) * vy_orb
    vy_ecl = (sO * co + cO * so * ci) * vx_orb + (-sO * so + cO * co * ci) * vy_orb
    vz_ecl = (so * si) * vx_orb + (co * si) * vy_orb
    vel = np.array([vx_ecl, vy_ecl, vz_ecl])
    return pos, vel


def _state_to_ra_dec(pos_helio_au: np.ndarray, time_mjd: float) -> Tuple[float, float]:
    """Geocentric (ra, dec) in degrees from heliocentric position at given MJD."""
    t = Time(time_mjd, format="mjd")
    try:
        earth = get_body_barycentric("earth", t)
        earth_au = np.array([earth.x.to(u.AU).value, earth.y.to(u.AU).value, earth.z.to(u.AU).value])
    except Exception:
        # Fallback: circular orbit at 1 AU in ecliptic
        day = time_mjd - 51544.5
        omega_earth = 2 * np.pi / 365.25
        earth_au = np.array([np.cos(omega_earth * day), np.sin(omega_earth * day), 0.0])
    pos_geo_au = pos_helio_au - earth_au
    # ICRS: assume ecliptic ≈ J2000 for prototype; proper transform would use astropy
    # Simple: x toward vernal equinox, z toward NEP → ra, dec
    x, y, z = pos_geo_au[0], pos_geo_au[1], pos_geo_au[2]
    r = np.sqrt(x * x + y * y + z * z) + 1e-30
    dec = np.arcsin(z / r)
    ra = np.arctan2(y, x)
    return np.degrees(ra), np.degrees(dec)


def _predict_ra_dec(elements: np.ndarray, epoch_mjd: float, obs_mjd: float) -> Tuple[float, float]:
    """Predict (ra, dec) at obs_mjd given elements at epoch_mjd (both MJD)."""
    # Propagate: M(obs) = M(epoch) + n * (obs_mjd - epoch_mjd)
    a, e, i, Omega, omega, M = elements
    gm = 2.959122082855909e-04
    n = np.sqrt(gm / (a ** 3))
    M_obs = M + n * (obs_mjd - epoch_mjd)
    elements_obs = np.array([a, e, i, Omega, omega, M_obs])
    pos, _ = _elements_to_state(elements_obs)
    return _state_to_ra_dec(pos, obs_mjd)


def fit_heteroscedastic_orbit(
    df: pd.DataFrame,
    epoch_mjd: float,
    w_ra: Optional[np.ndarray] = None,
    w_dec: Optional[np.ndarray] = None,
    x0: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Fit osculating elements at reference epoch using heteroscedastic weights.

    Args:
        df: Combined Gaia + ground DataFrame with epoch, ra, dec, ra_error, dec_error.
        epoch_mjd: Reference epoch (MJD) for elements.
        w_ra, w_dec: Weights (inverse variance); if None, computed from df.
        x0: Initial guess [a, e, i, Omega, omega, M]; if None, use default.

    Returns:
        Dict with elements, covariance, residuals_df, epoch_mjd, timing_seconds, chi2.
    """
    t0 = time.perf_counter()
    if w_ra is None or w_dec is None:
        w_ra, w_dec = weights_from_dataframe(df)
    epochs = df["epoch"].to_numpy()
    ra_obs = np.deg2rad(df["ra"].to_numpy())
    dec_obs = np.deg2rad(df["dec"].to_numpy())
    n_obs = len(epochs)

    if x0 is None:
        # Default: a~2.7 AU, e~0.1, i~10 deg, rest 0
        x0 = np.array([2.77, 0.076, np.radians(10.6), np.radians(80.3), np.radians(73.1), np.radians(95.4)])

    def residuals(x: np.ndarray) -> np.ndarray:
        """Weighted (ra, dec) residuals in rad; sqrt(w)*(obs - pred)."""
        ra_res = np.zeros(n_obs * 2)
        for i in range(n_obs):
            ra_p, dec_p = _predict_ra_dec(x, epoch_mjd, epochs[i])
            ra_p, dec_p = np.radians(ra_p), np.radians(dec_p)
            ra_res[2 * i] = np.sqrt(w_ra[i]) * (ra_obs[i] - ra_p)
            ra_res[2 * i + 1] = np.sqrt(w_dec[i]) * (dec_obs[i] - dec_p)
        return ra_res

    # Bounds to keep orbit physical
    bounds = ([0.1, 0, 0, -np.pi, -np.pi, -np.pi], [50, 1, np.pi, np.pi, np.pi, 2 * np.pi])
    sol = opt.least_squares(residuals, x0, bounds=bounds, method="trf", ftol=1e-9, xtol=1e-9)
    elements = sol.x

    # Covariance from J^T W J
    eps = 1e-8
    J = np.zeros((n_obs * 2, 6))
    r0 = residuals(elements)
    for j in range(6):
        ej = np.zeros(6)
        ej[j] = eps
        J[:, j] = (residuals(elements + ej) - r0) / eps
    W = np.eye(n_obs * 2)  # residuals already weighted
    try:
        cov = np.linalg.inv(J.T @ J)
    except np.linalg.LinAlgError:
        cov = np.eye(6) * 1e-6
    chi2 = float(np.sum(r0 ** 2))
    dof = n_obs * 2 - 6
    sigma0 = np.sqrt(chi2 / dof) if dof > 0 else 0.0
    cov *= sigma0 ** 2

    # Residuals DataFrame (O-C in arcsec)
    ra_oc = np.degrees(ra_obs - np.array([np.radians(_predict_ra_dec(elements, epoch_mjd, epochs[i])[0]) for i in range(n_obs)])) * 3600
    dec_oc = np.degrees(dec_obs - np.array([np.radians(_predict_ra_dec(elements, epoch_mjd, epochs[i])[1]) for i in range(n_obs)])) * 3600
    residuals_df = pd.DataFrame({
        "epoch": epochs,
        "ra_oc_arcsec": ra_oc,
        "dec_oc_arcsec": dec_oc,
    })

    elapsed = time.perf_counter() - t0
    elements_dict = dict(zip(ELEMENT_NAMES, elements.tolist()))
    return {
        "elements": elements_dict,
        "elements_vec": elements,
        "covariance": cov,
        "residuals_df": residuals_df,
        "epoch_mjd": epoch_mjd,
        "timing_seconds": elapsed,
        "chi2": chi2,
        "dof": dof,
        "sigma0": sigma0,
    }
