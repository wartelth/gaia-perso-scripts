"""
NAROO plate re-reduction – placeholder.

Load sample CSV only. Replace with real NAROO re-reduction pipeline when available.
"""

from pathlib import Path
from typing import Union

import pandas as pd


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_naroo_reduction(asteroid_id: Union[int, str]) -> pd.DataFrame:
    """
    Load NAROO re-reduced astrometry for one asteroid.

    Placeholder: loads from data/sample_data/naroo_sample.csv if present,
    else returns empty DataFrame with standard columns.
    Future: plug real NAROO plate re-reduction pipeline here.

    Args:
        asteroid_id: Asteroid identifier.

    Returns:
        DataFrame with epoch, ra, dec, ra_error, dec_error, source.
    """
    sample_dir = _project_root() / "data" / "sample_data"
    path = sample_dir / "naroo_sample.csv"
    if path.exists():
        df = pd.read_csv(path)
        if "source" not in df.columns:
            df["source"] = "naroo"
        return df
    return pd.DataFrame(columns=["epoch", "ra", "dec", "ra_error", "dec_error", "source"])
