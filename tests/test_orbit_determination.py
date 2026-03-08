"""Unit tests for orbit determination: elements shape, covariance, residuals."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.orbit_determination import fit_heteroscedastic_orbit, ELEMENT_NAMES


@pytest.fixture
def synthetic_astrometry():
    """Synthetic Gaia-like observations (epoch, ra, dec, errors)."""
    n = 10
    epoch = np.linspace(59800, 60200, n)
    # Rough linear motion in ra, dec (simplified)
    ra = 170 + 0.02 * (epoch - 60000)
    dec = 20 + 0.01 * (epoch - 60000)
    ra_error = np.full(n, 0.05)
    dec_error = np.full(n, 0.05)
    return pd.DataFrame({
        "epoch": epoch,
        "ra": ra,
        "dec": dec,
        "ra_error": ra_error,
        "dec_error": dec_error,
    })


def test_orbit_returns_elements_and_covariance(synthetic_astrometry):
    """Orbit fit returns elements dict and 6x6 covariance."""
    result = fit_heteroscedastic_orbit(synthetic_astrometry, epoch_mjd=60000.0)
    assert "elements" in result
    assert "covariance" in result
    for name in ELEMENT_NAMES:
        assert name in result["elements"]
    cov = result["covariance"]
    assert cov.shape == (6, 6)
    assert np.allclose(cov, cov.T, atol=1e-10)


def test_orbit_residuals_dataframe(synthetic_astrometry):
    """Residuals DataFrame has expected columns and length."""
    result = fit_heteroscedastic_orbit(synthetic_astrometry, epoch_mjd=60000.0)
    res_df = result["residuals_df"]
    assert len(res_df) == len(synthetic_astrometry)
    assert "epoch" in res_df.columns
    assert "ra_oc_arcsec" in res_df.columns
    assert "dec_oc_arcsec" in res_df.columns


def test_more_observations_fit_completes(synthetic_astrometry):
    """Fit with more observations completes and returns valid structure."""
    df_20 = pd.concat(
        [synthetic_astrometry, synthetic_astrometry.assign(epoch=synthetic_astrometry["epoch"] + 1)],
        ignore_index=True,
    )
    result_20 = fit_heteroscedastic_orbit(df_20, epoch_mjd=60000.0)
    assert result_20["covariance"].shape == (6, 6)
    assert len(result_20["residuals_df"]) == len(df_20)
    assert np.isfinite(result_20["sigma0"])
