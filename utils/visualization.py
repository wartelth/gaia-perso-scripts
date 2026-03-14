"""
Plotly figures for dashboard: residuals, O-C, light curve, orbit plane.
Dark-theme compatible (no hardcoded white background).
"""

import time
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# Use dark template for Streamlit dark theme
PLOTLY_TEMPLATE = "plotly_dark"


def _timed(f):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        out = f(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        if hasattr(out, "layout") and hasattr(out.layout, "template"):
            pass  # fig
        return out
    return wrapper


@_timed
def plot_sky_positions(
    df: pd.DataFrame,
    ra_col: str = "ra",
    dec_col: str = "dec",
    color_col: Optional[str] = "source",
    title: str = "Sky positions (RA, Dec)",
) -> go.Figure:
    """
    Scatter (RA, Dec) with optional color by source.

    Args:
        df: DataFrame with ra, dec and optional source.
        ra_col: RA column name.
        dec_col: Dec column name.
        color_col: Column for color (e.g. source).
        title: Plot title.

    Returns:
        Plotly Figure (dark-theme compatible).
    """
    if color_col and color_col in df.columns:
        fig = px.scatter(df, x=ra_col, y=dec_col, color=color_col, title=title)
    else:
        fig = px.scatter(df, x=ra_col, y=dec_col, title=title)
    fig.update_layout(template=PLOTLY_TEMPLATE)
    fig.update_layout(xaxis_title="RA (deg)", yaxis_title="Dec (deg)")
    return fig


@_timed
def plot_residuals_oc(
    epochs: np.ndarray,
    ra_residual: np.ndarray,
    dec_residual: np.ndarray,
    ra_unit: str = "arcsec",
    dec_unit: str = "arcsec",
    title: str = "O-C residuals",
) -> go.Figure:
    """
    O-C residuals: RA and Dec vs epoch (two subplots or combined).

    Args:
        epochs: Observation epochs (e.g. MJD).
        ra_residual: RA O-C.
        dec_residual: Dec O-C.
        ra_unit, dec_unit: Axis labels.
        title: Figure title.

    Returns:
        Plotly Figure.
    """
    fig = make_subplots(rows=2, cols=1, subplot_titles=("RA residual", "Dec residual"), vertical_spacing=0.12)
    fig.add_trace(go.Scatter(x=epochs, y=ra_residual, mode="markers+lines", name="RA"), row=1, col=1)
    fig.add_trace(go.Scatter(x=epochs, y=dec_residual, mode="markers+lines", name="Dec"), row=2, col=1)
    fig.update_xaxes(title_text="Epoch (MJD)", row=2, col=1)
    fig.update_yaxes(title_text=f"RA ({ra_unit})", row=1, col=1)
    fig.update_yaxes(title_text=f"Dec ({dec_unit})", row=2, col=1)
    fig.update_layout(template=PLOTLY_TEMPLATE, title=title, height=400)
    return fig


@_timed
def plot_light_curve(
    epochs: np.ndarray,
    mag: np.ndarray,
    mag_error: Optional[np.ndarray] = None,
    mag_model: Optional[np.ndarray] = None,
    title: str = "Light curve",
) -> go.Figure:
    """
    Magnitude vs epoch; optionally overplot model (inverted y for magnitude).

    Args:
        epochs: Epochs.
        mag: Magnitudes.
        mag_error: Optional errors.
        mag_model: Optional model magnitudes.
        title: Figure title.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=mag, mode="markers", name="Observed",
                             error_y=dict(type="data", array=mag_error) if mag_error is not None else None))
    if mag_model is not None:
        fig.add_trace(go.Scatter(x=epochs, y=mag_model, mode="lines", name="Model"))
    fig.update_layout(template=PLOTLY_TEMPLATE, title=title, xaxis_title="Epoch (MJD)", yaxis_title="G mag")
    fig.update_yaxes(autorange="reversed")
    return fig


@_timed
def plot_orbit_plane(
    x_au: np.ndarray,
    y_au: np.ndarray,
    title: str = "Orbit (ecliptic plane)",
) -> go.Figure:
    """
    Orbit in plane (x, y) in AU (e.g. ecliptic).

    Args:
        x_au, y_au: Heliocentric positions in AU.
        title: Figure title.

    Returns:
        Plotly Figure.
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_au, y=y_au, mode="lines+markers", name="Orbit"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(symbol="circle", size=12), name="Sun"))
    fig.update_layout(template=PLOTLY_TEMPLATE, title=title, xaxis_title="x (AU)", yaxis_title="y (AU)")
    fig.update_layout(yaxis=dict(scaleanchor="x", scaleratio=1))
    return fig


@_timed
def plot_covariance_heatmap(
    cov: np.ndarray,
    element_names: Optional[list] = None,
    title: str = "Covariance matrix",
) -> go.Figure:
    """
    Heatmap of covariance matrix (elements).

    Args:
        cov: 6x6 (or NxN) covariance.
        element_names: Labels (e.g. ['a','e','i','Omega','omega','M']).
        title: Figure title.

    Returns:
        Plotly Figure.
    """
    n = cov.shape[0]
    if element_names is None:
        element_names = [f"e{i}" for i in range(n)]
    fig = go.Figure(data=go.Heatmap(z=cov, x=element_names, y=element_names, colorscale="Viridis"))
    fig.update_layout(template=PLOTLY_TEMPLATE, title=title, xaxis_title="", yaxis_title="")
    return fig


@_timed
def plot_orbit_3d(
    x_au: np.ndarray,
    y_au: np.ndarray,
    z_au: np.ndarray,
    title: str = "Orbit (heliocentric ecliptic, 3D)",
) -> go.Figure:
    """
    3D orbit in heliocentric ecliptic (AU). Sun at origin.

    Args:
        x_au, y_au, z_au: Heliocentric positions in AU.
        title: Figure title.

    Returns:
        Plotly Figure (3D scatter + line).
    """
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(
        x=x_au, y=y_au, z=z_au, mode="lines+markers",
        line=dict(color="royalblue", width=4),
        marker=dict(size=2),
        name="Orbit",
    ))
    fig.add_trace(go.Scatter3d(
        x=[0], y=[0], z=[0], mode="markers",
        marker=dict(symbol="diamond", size=14, color="gold"),
        name="Sun",
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=title,
        scene=dict(
            xaxis_title="x (AU)",
            yaxis_title="y (AU)",
            zaxis_title="z (AU)",
            aspectmode="data",
        ),
    )
    return fig
