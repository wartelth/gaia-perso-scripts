"""
I/O: config load/save, orbit export (INPOP-ready), sample asteroid list.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Load YAML config. Default: config/config.yaml under project root.

    Args:
        config_path: Optional path to YAML file.

    Returns:
        Config dictionary.
    """
    if config_path is None:
        config_path = _project_root() / "config" / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(config: Dict[str, Any], config_path: Optional[Path] = None) -> None:
    """Save config to YAML."""
    if config_path is None:
        config_path = _project_root() / "config" / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, default_flow_style=False)


def load_sample_asteroid_list(config: Optional[Dict[str, Any]] = None) -> List[Dict[str, str]]:
    """
    Load sample asteroid list from config (sample_asteroids).

    Returns:
        List of dicts with 'id' and 'name' for sidebar.
    """
    if config is None:
        config = load_config()
    return config.get("sample_asteroids", [
        {"id": "1", "name": "(1) Ceres"},
        {"id": "4", "name": "(4) Vesta"},
        {"id": "neo_example", "name": "NEO Example (synthetic)"},
    ])


def export_orbit_inpop(
    elements: Dict[str, float],
    covariance: Any,
    object_id: str,
    object_name: str,
    epoch_mjd: float,
    output_dir: Optional[Path] = None,
) -> Tuple[Path, Path]:
    """
    Export osculating elements and covariance to JSON and CSV (INPOP-ready).

    Args:
        elements: Dict with a, e, i, Omega, omega, M (or equivalent) in standard units.
        covariance: 6x6 (or compatible) array or list.
        object_id: Object identifier.
        object_name: Human-readable name.
        epoch_mjd: Reference epoch (MJD).
        output_dir: Directory for output files; default config output_dir.

    Returns:
        (path_json, path_csv).
    """
    t0 = time.perf_counter()
    if output_dir is None:
        config = load_config()
        output_dir = _project_root() / config.get("output_dir", "output")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "object_id": object_id,
        "object_name": object_name,
        "epoch_mjd": epoch_mjd,
        "elements": elements,
        "covariance": np.asarray(covariance).tolist() if covariance is not None else None,
    }
    path_json = output_dir / f"orbit_{object_id.replace(' ', '_')}.json"
    with open(path_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    row = {"epoch_mjd": epoch_mjd, "object_id": object_id, "object_name": object_name, **elements}
    df = pd.DataFrame([row])
    path_csv = output_dir / f"orbit_{object_id.replace(' ', '_')}.csv"
    df.to_csv(path_csv, index=False)
    elapsed = time.perf_counter() - t0
    return path_json, path_csv
