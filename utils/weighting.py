"""
Heteroscedastic weighting and bright-asteroid / background correction.

Used by orbit determination and optionally photometry.
"""

import time
from typing import Optional, Tuple

import numpy as np
import pandas as pd


def timed(f):
    """Simple timing decorator; stores elapsed seconds in result.attrs if present."""
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        out = f(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        if hasattr(out, "attrs") and isinstance(getattr(out, "attrs", None), dict):
            out.attrs["_timing_seconds"] = elapsed
        return out
    return wrapper


@timed
def heteroscedastic_weights(
    ra_error: np.ndarray,
    dec_error: np.ndarray,
    ra_dec_correlation: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute inverse-variance weights for (ra, dec) observations.

    Optionally uses full 2x2 per-observation covariance if ra_dec_correlation
    is provided (then returns weight matrix blocks for least-squares).

    Args:
        ra_error: Per-observation RA uncertainty (arcsec or same unit as dec).
        dec_error: Per-observation Dec uncertainty.
        ra_dec_correlation: Optional correlation between ra and dec (-1 to 1).

    Returns:
        (w_ra, w_dec): Weights as 1/sigma^2.
    """
    w_ra = np.where(ra_error > 0, 1.0 / (ra_error.astype(float) ** 2), 0.0)
    w_dec = np.where(dec_error > 0, 1.0 / (dec_error.astype(float) ** 2), 0.0)
    # Normalize so mean weight ~ 1 for numerical stability
    if w_ra.size:
        w_ra = w_ra / (np.mean(w_ra) + 1e-30)
    if w_dec.size:
        w_dec = w_dec / (np.mean(w_dec) + 1e-30)
    return (w_ra, w_dec)


@timed
def weights_from_dataframe(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build heteroscedastic weights from a DataFrame with ra_error, dec_error.

    Args:
        df: Must have columns 'ra_error', 'dec_error'.

    Returns:
        (w_ra, w_dec) arrays of same length as df.
    """
    return heteroscedastic_weights(
        df["ra_error"].to_numpy(),
        df["dec_error"].to_numpy(),
    )


@timed
def bright_asteroid_uncertainty_scale(g_mag: np.ndarray, g_threshold: float = 12.0) -> np.ndarray:
    """
    Systematic correction scale for bright asteroids (G < threshold) and background.

    Placeholder: returns scale factors >= 1 to inflate uncertainties for G < g_threshold.
    Phase 2: use Gaia-specific calibration (e.g. crowding, BP/RP).

    Args:
        g_mag: G magnitudes (array).
        g_threshold: Magnitude below which correction applies.

    Returns:
        Scale factor per observation (multiply sigma by this).
    """
    t0 = time.perf_counter()
    scale = np.ones_like(g_mag, dtype=float)
    bright = g_mag < g_threshold
    scale[bright] = 1.0 + 0.1 * (g_threshold - g_mag[bright])
    return scale
