#!/usr/bin/env python3
"""
Mini deep learning experiment: predict orbital (a, e) from a short arc of (ra, dec).

Synthetic training data: perturb fitted orbits for Ceres, Vesta, NEO; generate
short arcs (e.g. 10 epochs over 200 days), add noise. MLP learns to regress (a, e)
from the 20-d arc vector. Illustrates "AI-based" orbit inference from limited data.

Run from project root: python experiments/orbit_from_arc_mlp.py
Output: output/experiment_plots/orbit_mlp_predicted_vs_true.png
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import gaia_access
from utils.io import load_config, load_sample_asteroid_list
from core.orbit_determination import (
    fit_heteroscedastic_orbit,
    predict_ra_dec_batch,
    ELEMENT_NAMES,
)

# Optional: use PyTorch if available, else a tiny JAX/NumPy MLP or sklearn
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


def build_synthetic_arcs(config, n_clones_per_orbit=400, arc_days=200, n_epochs=10, obs_noise_deg=0.01):
    """
    For each sample asteroid: fit orbit, then generate n_clones_per_orbit
    perturbed orbits; for each, compute short arc (ra, dec) at n_epochs epochs.
    Returns (X, y): X shape (n_samples, 20), y shape (n_samples, 2) with (a, e).
    """
    asteroid_list = load_sample_asteroid_list(config)
    epoch_ref = config.get("reference_epoch_mjd", 60000.0)

    X_list, y_list = [], []

    for ast in asteroid_list:
        aid = ast["id"]
        gaia_df = gaia_access.load_gaia_astrometry(aid)
        ground_df = gaia_access.load_ground_astrometry(aid)
        combined = pd.concat([gaia_df, ground_df], ignore_index=True)
        if combined.empty:
            continue
        result = fit_heteroscedastic_orbit(combined, epoch_ref)
        el_vec = result["elements_vec"]  # (a, e, i, Omega, omega, M)

        # Perturb elements to get many "clone" orbits (same regime, different a,e)
        rng = np.random.default_rng(42)
        for _ in range(n_clones_per_orbit):
            a, e, i, O, w, M = el_vec
            # Scale noise so orbits stay physical and varied
            a_new = a + rng.normal(0, 0.08 * a)
            a_new = np.clip(a_new, 0.2, 40.0)
            e_new = e + rng.normal(0, 0.03)
            e_new = np.clip(e_new, 0.0, 0.99)
            i_new = i + rng.normal(0, 0.02)
            O_new = O + rng.normal(0, 0.05)
            w_new = w + rng.normal(0, 0.05)
            M_new = M + rng.normal(0, 0.1)
            el_clone = np.array([a_new, e_new, i_new, O_new, w_new, M_new])

            obs_mjds = epoch_ref + np.linspace(0, arc_days, n_epochs)
            ra, dec = predict_ra_dec_batch(el_clone, epoch_ref, obs_mjds)
            ra = ra + rng.normal(0, obs_noise_deg, size=n_epochs)
            dec = dec + rng.normal(0, obs_noise_deg, size=n_epochs)

            X_list.append(np.concatenate([ra, dec]))  # (20,)
            y_list.append([a_new, e_new])

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.stack(y_list, axis=0).astype(np.float32)
    return X, y


def train_mlp(X_train, y_train, X_val, y_val, epochs=200, lr=1e-3):
    """Train a small MLP: 20 -> 64 -> 64 -> 2, ReLU, MSE."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch required for orbit_from_arc_mlp. Install: pip install torch")

    n_in = X_train.shape[1]
    model = nn.Sequential(
        nn.Linear(n_in, 64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.ReLU(),
        nn.Linear(64, 2),
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt = torch.from_numpy(X_train)
    yt = torch.from_numpy(y_train)
    Xv = torch.from_numpy(X_val)
    yv = torch.from_numpy(y_val)

    for ep in range(epochs):
        model.train()
        pred = model(Xt)
        loss = nn.functional.mse_loss(pred, yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (ep + 1) % 50 == 0:
            model.eval()
            with torch.no_grad():
                val_pred = model(Xv)
                val_loss = nn.functional.mse_loss(val_pred, yv).item()
            print(f"  Epoch {ep+1}  train MSE = {loss.item():.6f}  val MSE = {val_loss:.6f}")

    model.eval()
    with torch.no_grad():
        y_pred_val = model(Xv).numpy()
    return model, y_pred_val


def main():
    print("Building synthetic short-arc dataset from fitted orbits (Ceres, Vesta, NEO)...")
    config = load_config()
    X, y = build_synthetic_arcs(config, n_clones_per_orbit=400, arc_days=200, n_epochs=10, obs_noise_deg=0.01)
    print(f"  Total samples: {X.shape[0]}, X shape {X.shape}, y (a,e) shape {y.shape}")

    # Normalize features (zero mean, unit var) and split
    X_mean, X_std = X.mean(axis=0), X.std(axis=0) + 1e-8
    X_n = (X - X_mean) / X_std
    n = len(X_n)
    perm = np.random.default_rng(123).permutation(n)
    n_val = max(1, n // 5)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    X_train, X_val = X_n[train_idx], X_n[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    if not TORCH_AVAILABLE:
        print("PyTorch not installed. Skipping MLP training; saving dataset only.")
        out_dir = ROOT / "output" / "experiment_plots"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir / "orbit_arc_dataset.npz", X=X, y=y, X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val)
        print("  Saved orbit_arc_dataset.npz. Install torch and re-run to train MLP.")
        return

    print("Training MLP (a, e from 20-d arc)...")
    model, y_pred_val = train_mlp(X_train, y_train, X_val, y_val, epochs=200, lr=1e-3)

    # Plot predicted vs true (a, e)
    out_dir = ROOT / "output" / "experiment_plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_val[:, 0], y_pred_val[:, 0], alpha=0.5, s=10)
    axes[0].plot([0, 40], [0, 40], "k--", alpha=0.7)
    axes[0].set_xlabel("True a (AU)")
    axes[0].set_ylabel("Predicted a (AU)")
    axes[0].set_title("Semi-major axis")
    axes[0].set_facecolor("#0e1117")
    axes[0].xaxis.label.set_color("white")
    axes[0].yaxis.label.set_color("white")
    axes[0].tick_params(colors="white")

    axes[1].scatter(y_val[:, 1], y_pred_val[:, 1], alpha=0.5, s=10)
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.7)
    axes[1].set_xlabel("True e")
    axes[1].set_ylabel("Predicted e")
    axes[1].set_title("Eccentricity")
    axes[1].set_facecolor("#0e1117")
    axes[1].xaxis.label.set_color("white")
    axes[1].yaxis.label.set_color("white")
    axes[1].tick_params(colors="white")

    fig.suptitle("Orbit-from-arc MLP: predicted vs true (validation set)", color="white")
    fig.patch.set_facecolor("#0e1117")
    plt.tight_layout()
    fig.savefig(out_dir / "orbit_mlp_predicted_vs_true.png", dpi=120, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved {out_dir / 'orbit_mlp_predicted_vs_true.png'}")
    print("Done.")


if __name__ == "__main__":
    main()
