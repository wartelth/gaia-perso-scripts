"""
Triaxial ellipsoid + photocentre offset from photometry.

TODO – Phase 2: full genetic/AI inversion, GPU (PyTorch) version.
"""

import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import scipy.optimize as opt


def triaxial_light_curve_model(
    epoch: np.ndarray,
    a_axis: float,
    b_axis: float,
    c_axis: float,
    period: float,
    phase0: float,
    photocentre_offset: float,
    mag0: float,
) -> np.ndarray:
    """
    Simple triaxial ellipsoid + photocentre: magnitude vs epoch.

    a >= b >= c (axes in relative units). Aspect varies with phase = (epoch - epoch0) / period.
    Photocentre offset adds a sinusoidal term. All angles in rad.
    """
    phase = 2 * np.pi * (epoch - phase0) / period
    # Cross-section proxy: view-dependent brightness (simplified)
    aspect = np.sqrt((b_axis * np.cos(phase)) ** 2 + (c_axis * np.sin(phase)) ** 2) / (a_axis + 1e-30)
    mag = mag0 - 2.5 * np.log10(aspect + 1e-30) + photocentre_offset * np.sin(phase)
    return mag


def fit_triaxial_photocentre(
    df: pd.DataFrame,
    epoch_col: str = "epoch",
    mag_col: str = "g_mag",
    mag_err_col: str = "g_mag_error",
    a_b_c_bounds: Optional[tuple] = None,
) -> Dict[str, Any]:
    """
    Fit triaxial ellipsoid (a >= b >= c) and photocentre offset to photometry.

    Args:
        df: DataFrame with epoch, g_mag, g_mag_error.
        epoch_col, mag_col, mag_err_col: Column names.
        a_b_c_bounds: ( (a_min, a_max), (b_min, b_max), (c_min, c_max) ) or None.

    Returns:
        Dict with axes (a, b, c), period, phase0, photocentre_offset, mag0,
        residuals, timing_seconds, chi2.
    """
    t0 = time.perf_counter()
    epoch = df[epoch_col].to_numpy()
    mag = df[mag_col].to_numpy()
    mag_err = np.where(
        df[mag_err_col].to_numpy() > 0,
        df[mag_err_col].to_numpy(),
        0.01,
    )
    n = len(epoch)

    if a_b_c_bounds is None:
        a_b_c_bounds = ((0.5, 2.0), (0.3, 1.5), (0.2, 1.0))

    def residuals(x: np.ndarray) -> np.ndarray:
        a, b, c = x[0], x[1], x[2]
        period, phase0, pcoff, mag0 = x[3], x[4], x[5], x[6]
        if a < b or b < c or a < c:
            return np.ones(n) * 1e6
        pred = triaxial_light_curve_model(epoch, a, b, c, period, phase0, pcoff, mag0)
        return (mag - pred) / mag_err

    x0 = np.array([1.0, 0.8, 0.6, 500.0, epoch.mean(), 0.05, mag.mean()])
    bounds = [
        (a_b_c_bounds[0][0], a_b_c_bounds[0][1]),
        (a_b_c_bounds[1][0], a_b_c_bounds[1][1]),
        (a_b_c_bounds[2][0], a_b_c_bounds[2][1]),
        (50, 2000),
        (epoch.min(), epoch.max()),
        (-0.5, 0.5),
        (mag.min() - 1, mag.max() + 1),
    ]
    sol = opt.least_squares(residuals, x0, bounds=([b[0] for b in bounds], [b[1] for b in bounds]), method="trf")
    a, b, c = sol.x[0], sol.x[1], sol.x[2]
    # Enforce a >= b >= c
    if a < b:
        a, b = b, a
    if b < c:
        b, c = c, b
    if a < b:
        a, b = b, a
    period, phase0, pcoff, mag0 = sol.x[3], sol.x[4], sol.x[5], sol.x[6]
    pred = triaxial_light_curve_model(epoch, a, b, c, period, phase0, pcoff, mag0)
    res = mag - pred
    chi2 = float(np.sum((res / mag_err) ** 2))
    return {
        "a_axis": a,
        "b_axis": b,
        "c_axis": c,
        "period": period,
        "phase0": phase0,
        "photocentre_offset": pcoff,
        "mag0": mag0,
        "residuals": res,
        "mag_pred": pred,
        "chi2": chi2,
        "timing_seconds": time.perf_counter() - t0,
    }


