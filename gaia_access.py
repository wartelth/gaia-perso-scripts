"""
Gaia and ground-based data access – placeholder module.

Replace these functions with your real Gaia/ground query scripts.
Returns pandas DataFrames with consistent columns for the pipeline.
"""

import time
from pathlib import Path
from typing import Union

import pandas as pd


def _project_root() -> Path:
    """Project root (directory containing gaia_access.py)."""
    return Path(__file__).resolve().parent


def _timing_decorator(func):
    """Decorator that records and can report timing (no-op for I/O stubs)."""
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        if hasattr(result, "attrs"):
            result.attrs["_timing_seconds"] = elapsed
        return result
    return wrapper


@_timing_decorator
def load_gaia_astrometry(
    asteroid_id_or_list: Union[int, str, list],
) -> pd.DataFrame:
    """
    Load Gaia astrometry for one or more asteroids.

    Placeholder: returns synthetic/CSV data for known IDs; replace with
    real Gaia archive queries (e.g. astroquery.gaia, TAP).

    Args:
        asteroid_id_or_list: Single asteroid ID (int or str) or list of IDs.

    Returns:
        DataFrame with columns: epoch, ra, dec, ra_error, dec_error, g_mag,
        and optionally parallax, pmra, pmdec, source_id. source = 'gaia'.
    """
    empty = pd.DataFrame(
        columns=[
            "epoch", "ra", "dec", "ra_error", "dec_error", "g_mag",
            "parallax", "pmra", "pmdec", "source_id", "source",
        ]
    )
    sample_dir = _project_root() / "data" / "sample_data"

    def load_one(aid) -> pd.DataFrame:
        aid_str = str(aid).strip().lower()
        csv_map = {
            "1": "ceres.csv",
            "4": "vesta.csv",
            "neo_example": "neo_example.csv",
        }
        fname = csv_map.get(aid_str)
        if not fname or not (sample_dir / fname).exists():
            return empty.copy()
        df = pd.read_csv(sample_dir / fname)
        for col in ["parallax", "pmra", "pmdec", "source_id"]:
            if col not in df.columns:
                df[col] = None
        df["source"] = "gaia"
        return df

    if isinstance(asteroid_id_or_list, list):
        frames = [load_one(aid) for aid in asteroid_id_or_list]
        out = pd.concat(frames, ignore_index=True) if frames else empty
    else:
        out = load_one(asteroid_id_or_list)
    return out


@_timing_decorator
def load_gaia_photometry(asteroid_id: Union[int, str]) -> pd.DataFrame:
    """
    Load Gaia photometry (G band, etc.) for one asteroid.

    Placeholder: returns synthetic or CSV-based series for shape tab.
    Replace with real Gaia DR3 photometry.

    Args:
        asteroid_id: Asteroid identifier (int or str).

    Returns:
        DataFrame with columns: epoch, g_mag, g_mag_error, optionally bp_rp.
    """
    t0 = time.perf_counter()
    sample_dir = _project_root() / "data" / "sample_data"
    aid_str = str(asteroid_id).strip().lower()
    # Synthetic light curve: simple sine for triaxial ellipsoid demo
    import numpy as np
    epochs = np.linspace(59800, 60200, 25)
    g_mag = 7.2 + 0.15 * np.sin(2 * np.pi * (epochs - 59800) / 500)
    g_mag_error = np.full_like(epochs, 0.02)
    df = pd.DataFrame({
        "epoch": epochs,
        "g_mag": g_mag,
        "g_mag_error": g_mag_error,
        "bp_rp": np.full_like(epochs, 0.5),
    })
    if aid_str == "4":
        df["g_mag"] = 6.1 + 0.12 * np.sin(2 * np.pi * (epochs - 59800) / 400)
    elif aid_str == "neo_example":
        df["g_mag"] = 14.0 + 0.2 * np.sin(2 * np.pi * (epochs - 59800) / 300)
    elapsed = time.perf_counter() - t0
    df.attrs["_timing_seconds"] = elapsed
    return df


@_timing_decorator
def load_ground_astrometry(asteroid_id: Union[int, str]) -> pd.DataFrame:
    """
    Load ground-based astrometry for one asteroid.

    Placeholder: loads from data/sample_data/<id>_ground.csv if present,
    else returns small synthetic table. Replace with MPC/astrometry service.

    Args:
        asteroid_id: Asteroid identifier (int or str).

    Returns:
        DataFrame with columns: epoch, ra, dec, ra_error, dec_error, source.
    """
    empty = pd.DataFrame(
        columns=["epoch", "ra", "dec", "ra_error", "dec_error", "source"]
    )
    sample_dir = _project_root() / "data" / "sample_data"
    aid_str = str(asteroid_id).strip().lower()
    ground_path = sample_dir / f"{aid_str}_ground.csv"
    if ground_path.exists():
        df = pd.read_csv(ground_path)
        if "source" not in df.columns:
            df["source"] = "ground"
        return df
    # Synthetic 3 observations
    import numpy as np
    df = pd.DataFrame({
        "epoch": [59900.0, 60000.0, 60100.0],
        "ra": [170.0 + np.random.randn() * 0.5, 171.8, 173.5],
        "dec": [20.0 + np.random.randn() * 0.5, 21.1, 21.9],
        "ra_error": [0.1, 0.1, 0.1],
        "dec_error": [0.1, 0.1, 0.1],
        "source": "ground",
    })
    return df
