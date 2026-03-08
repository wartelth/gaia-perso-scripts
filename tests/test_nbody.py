"""Unit tests for N-body: REBOUND propagation and JAX kernel consistency."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.nbody_propagation import (
    run_rebound_propagation,
    detect_close_encounters,
    jax_nbody_acceleration,
    cpu_nbody_acceleration_naive,
    run_jax_nbody_n2,
    run_cpu_nbody_naive,
    JAX_AVAILABLE,
)


def test_rebound_propagation_returns_sim_and_encounters():
    """REBOUND run returns simulation and encounter list structure."""
    elements_list = [
        {"a": 2.77, "e": 0.076, "i": 0.18, "Omega": 1.4, "omega": 1.27, "M": 1.66},
        {"a": 2.36, "e": 0.089, "i": 0.12, "Omega": 1.5, "omega": 1.2, "M": 0.5},
    ]
    (sim, encounters), _ = run_rebound_propagation(
        elements_list, epoch_mjd=60000.0, t_span_years=0.1, integrator="IAS15"
    )
    assert sim is not None
    assert len(sim.particles) >= 3  # Sun + 2 asteroids
    assert isinstance(encounters, list)
    for enc in encounters:
        assert "body_i" in enc and "body_j" in enc and "d_min_au" in enc


def test_jax_vs_cpu_acceleration_small_n():
    """JAX N² acceleration matches naive CPU for 3 bodies (small N)."""
    if not JAX_AVAILABLE:
        pytest.skip("JAX not available")
    np.random.seed(42)
    pos = np.random.randn(3, 3) * 0.5 + np.array([[0, 0, 0], [1, 0, 0], [2.5, 0, 0]])
    masses = np.array([1.0, 0.0, 0.0])
    acc_jax = jax_nbody_acceleration(pos, masses)
    acc_cpu = cpu_nbody_acceleration_naive(pos, masses)
    np.testing.assert_allclose(acc_jax, acc_cpu, rtol=1e-5, atol=1e-8)
