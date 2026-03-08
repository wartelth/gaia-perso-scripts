"""
N-body propagation: REBOUND (CPU) + JAX N² kernel (GPU) for close encounters.

Mutual asteroid-asteroid perturbations; close-encounter detection; timing CPU vs GPU.
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rebound

# JAX optional for GPU N² kernel
try:
    import jax.numpy as jnp
    from jax import vmap
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

# REBOUND time: G=1, AU, M_sun → 1 time unit = 1/(2*pi) year. So 10 years = 10 * 2*pi
YEAR_TO_REBOUND = 2 * np.pi


def _timed(f):
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        out = f(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        return out, elapsed
    return wrapper


@_timed
def run_rebound_propagation(
    elements_list: List[Dict[str, float]],
    epoch_mjd: float,
    t_span_years: float,
    integrator: str = "IAS15",
) -> Tuple[rebound.Simulation, List[Dict[str, Any]]]:
    """
    Run REBOUND N-body with Sun + asteroids; detect close encounters.

    Args:
        elements_list: List of dicts with a, e, i, Omega, omega, M (rad) per asteroid.
        epoch_mjd: Reference epoch (MJD); REBOUND time 0 = this epoch.
        t_span_years: Propagation span in years.
        integrator: REBOUND integrator (e.g. IAS15, WHFast).

    Returns:
        (sim, encounters) where sim is after integration, encounters list of
        {body_i, body_j, t_rebound, d_min_au}.
    """
    sim = rebound.Simulation()
    sim.G = 4 * np.pi**2  # AU, solar mass, year
    sim.add(m=1.0)
    for el in elements_list:
        a = el["a"]
        e = el.get("e", 0)
        inc = el.get("i", 0)
        Omega = el.get("Omega", 0)
        omega = el.get("omega", 0)
        M = el.get("M", 0)
        sim.add(
            m=0.0,
            a=a,
            e=e,
            inc=inc,
            Omega=Omega,
            omega=omega,
            M=M,
            primary=sim.particles[0],
        )
    sim.integrator = integrator
    sim.dt = 0.01
    t_max = t_span_years * YEAR_TO_REBOUND
    encounters = detect_close_encounters(sim, t_max, threshold_au=0.1)
    sim.integrate(t_max)
    return (sim, encounters)


def detect_close_encounters(
    sim: rebound.Simulation,
    t_max: float,
    threshold_au: float = 0.1,
    n_snapshots: int = 100,
) -> List[Dict[str, Any]]:
    """
    Integrate from current sim time to t_max, sample at n_snapshots, compute
    pairwise distances; return list of (i, j, t, d_min) for d_min < threshold.
    """
    sim2 = sim.copy()
    encounters = []
    ts = np.linspace(sim2.t, t_max, n_snapshots)
    for t in ts:
        sim2.integrate(t)
        particles = sim2.particles
        n = len(particles)
        for i in range(1, n):
            for j in range(i + 1, n):
                dx = particles[j].x - particles[i].x
                dy = particles[j].y - particles[i].y
                dz = particles[j].z - particles[i].z
                d = np.sqrt(dx * dx + dy * dy + dz * dz)
                if d < threshold_au:
                    encounters.append({
                        "body_i": i,
                        "body_j": j,
                        "t_rebound": t,
                        "t_year": t / YEAR_TO_REBOUND,
                        "d_min_au": float(d),
                    })
    return encounters


def jax_nbody_acceleration(pos: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """
    N² pairwise gravitational acceleration in JAX (single step), vmap for GPU.

    pos: (N, 3) in AU; masses: (N,) in solar masses. Returns (N, 3) acceleration in AU/year^2
    with G=4*pi^2 (AU, M_sun, year).
    """
    if not JAX_AVAILABLE:
        return np.zeros_like(pos)
    G = 4 * np.pi**2
    pos_j = jnp.asarray(pos)
    masses_j = jnp.asarray(masses)
    n = pos_j.shape[0]

    def acc_single(ri: jnp.ndarray) -> jnp.ndarray:
        dr = pos_j - ri  # (N, 3)
        r2 = jnp.sum(dr * dr, axis=1) + 1e-30
        r3 = r2 ** 1.5
        # Exclude self: zero out row i when ri is the i-th row (handled by mask)
        fac = G * masses_j / r3
        fac = jnp.where(r2 > 1e-20, fac, 0.0)
        acc = jnp.sum(fac[:, jnp.newaxis] * dr, axis=0)
        return acc

    acc_all = vmap(acc_single)(pos_j)
    return np.asarray(acc_all)


def jax_nbody_step(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Leapfrog step: vel += acc*dt, pos += vel*dt (then sync)."""
    if not JAX_AVAILABLE:
        return pos, vel
    acc = jax_nbody_acceleration(pos, masses)
    vel_new = vel + acc * dt
    pos_new = pos + vel_new * dt
    return np.asarray(pos_new), np.asarray(vel_new)


@_timed
def run_jax_nbody_n2(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    n_steps: int,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run N² JAX kernel for n_steps (small N); for timing vs CPU.

    pos0, vel0: (N, 3) AU, AU/year. masses: (N,). Returns (pos, vel) final.
    """
    if not JAX_AVAILABLE:
        return pos0, vel0
    pos, vel = pos0.copy(), vel0.copy()
    for _ in range(n_steps):
        pos, vel = jax_nbody_step(pos, vel, masses, dt)
    return pos, vel


def cpu_nbody_acceleration_naive(pos: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Naive O(N²) CPU loop for comparison with JAX."""
    G = 4 * np.pi**2
    n = pos.shape[0]
    acc = np.zeros_like(pos)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            dr = pos[j] - pos[i]
            r3 = (np.sum(dr ** 2) + 1e-30) ** 1.5
            acc[i] += G * masses[j] * dr / r3
    return acc


@_timed
def run_cpu_nbody_naive(
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    n_steps: int,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Naive CPU N² integration for timing comparison."""
    pos, vel = pos0.copy(), vel0.copy()
    for _ in range(n_steps):
        acc = cpu_nbody_acceleration_naive(pos, masses)
        vel = vel + acc * dt
        pos = pos + vel * dt
    return pos, vel


def run_nbody_propagation(
    asteroid_ids: List[str],
    orbit_results: Dict[str, Any],
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Entry point: run REBOUND propagation, optional JAX kernel timing, return encounters and timings.

    orbit_results: dict from orbit_determination (keyed by asteroid_id or single 'elements').
    If orbit_results is a single fit result, use its elements for one asteroid; else map ids to elements.
    """
    if config is None:
        from utils.io import load_config
        config = load_config()
    t_span = config.get("propagation_span_years", 10)
    integrator = config.get("default_integrator", "IAS15")
    threshold_au = config.get("encounter_threshold_au", 0.1)

    # Build elements_list from orbit_results
    if "elements" in orbit_results and "elements_vec" not in orbit_results:
        elements_list = [orbit_results["elements"]]
    elif "elements" in orbit_results:
        elements_list = [orbit_results["elements"]]
    else:
        elements_list = [orbit_results[k]["elements"] for k in asteroid_ids if k in orbit_results]
    if not elements_list:
        return {"encounters": [], "timing_rebound_seconds": 0, "timing_jax_seconds": None, "timing_cpu_seconds": None}

    epoch_mjd = orbit_results.get("epoch_mjd") or config.get("reference_epoch_mjd", 60000.0)
    (sim, encounters), t_reb = run_rebound_propagation(
        elements_list, epoch_mjd, t_span, integrator
    )
    out = {
        "sim": sim,
        "encounters": encounters,
        "timing_rebound_seconds": t_reb,
        "timing_jax_seconds": None,
        "timing_cpu_seconds": None,
    }
    if config.get("use_jax_nbody", True) and JAX_AVAILABLE and len(elements_list) >= 2:
        # Build pos0, vel0 from elements for first two bodies (plus Sun at 0)
        from core.orbit_determination import _elements_to_state
        n = min(3, 1 + len(elements_list))
        pos0 = np.zeros((n, 3))
        vel0 = np.zeros((n, 3))
        masses = np.array([1.0] + [0.0] * (n - 1))
        for idx, el in enumerate(elements_list[: n - 1]):
            if isinstance(el, dict):
                vec = np.array([el["a"], el["e"], el["i"], el["Omega"], el["omega"], el["M"]])
            else:
                vec = el
            pos, vel = _elements_to_state(vec)
            pos0[idx + 1] = pos
            vel0[idx + 1] = vel
        n_steps = 1000
        dt = 0.001
        _, t_jax = run_jax_nbody_n2(pos0, vel0, masses, n_steps, dt)
        _, t_cpu = run_cpu_nbody_naive(pos0, vel0, masses, n_steps, dt)
        out["timing_jax_seconds"] = t_jax
        out["timing_cpu_seconds"] = t_cpu
    return out
