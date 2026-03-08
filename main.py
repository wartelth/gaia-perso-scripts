"""
Gaia SSSB Prototype – Streamlit dashboard entry point.

Run: python main.py (or streamlit run main.py)
"""

import sys
from pathlib import Path

# Project root on path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

import gaia_access
from utils.io import load_config, load_sample_asteroid_list, export_orbit_inpop
from utils.visualization import (
    plot_sky_positions,
    plot_residuals_oc,
    plot_light_curve,
    plot_orbit_plane,
    plot_covariance_heatmap,
)
from core.orbit_determination import fit_heteroscedastic_orbit, ELEMENT_NAMES
from core.shape_inversion import fit_triaxial_photocentre, triaxial_light_curve_model
from core.nbody_propagation import run_nbody_propagation
from core.mass_estimation import estimate_mass_from_encounters
from physics.ppn_tests_placeholder import get_ppn_and_frame_results

# Page config and dark theme
st.set_page_config(page_title="Gaia SSSB Prototype", page_icon="🪐", layout="wide")
st.markdown("""
<style>
  .stApp { background-color: #0e1117; }
  .block-container { padding-top: 1rem; }
  h1, h2, h3 { color: #fafafa; }
  .stSelectbox label { color: #fafafa; }
</style>
""", unsafe_allow_html=True)

config = load_config()
asteroid_list = load_sample_asteroid_list(config)

# Sidebar
st.sidebar.title("Gaia SSSB Prototype")
st.sidebar.markdown("CNES / Paris Observatory")
selected = st.sidebar.selectbox(
    "Select asteroid",
    options=[a["id"] for a in asteroid_list],
    format_func=lambda x: next((a["name"] for a in asteroid_list if a["id"] == x), x),
)
selected_name = next((a["name"] for a in asteroid_list if a["id"] == selected), selected)
run_full_pipeline = st.sidebar.button("Run full pipeline on 3 asteroids")

# Session state for orbit result (for export and N-body)
if "orbit_result" not in st.session_state:
    st.session_state["orbit_result"] = None
if "orbit_asteroid_id" not in st.session_state:
    st.session_state["orbit_asteroid_id"] = None
if "orbit_asteroid_name" not in st.session_state:
    st.session_state["orbit_asteroid_name"] = None

def run_orbit_tab(asteroid_id: str, asteroid_name: str):
    """Load data, fit orbit, store in session state."""
    with st.spinner("Loading Gaia + ground data..."):
        gaia_df = gaia_access.load_gaia_astrometry(asteroid_id)
        ground_df = gaia_access.load_ground_astrometry(asteroid_id)
    combined = pd.concat([gaia_df, ground_df], ignore_index=True)
    if combined.empty:
        st.warning("No astrometry for this asteroid.")
        return None
    epoch_ref = config.get("reference_epoch_mjd", 60000.0)
    with st.spinner("Fitting heteroscedastic orbit..."):
        result = fit_heteroscedastic_orbit(combined, epoch_ref)
    st.session_state["orbit_result"] = result
    st.session_state["orbit_asteroid_id"] = asteroid_id
    st.session_state["orbit_asteroid_name"] = asteroid_name
    return result

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Data Ingestion",
    "Orbit Determination",
    "Close Encounters & Masses",
    "Shape & Spin",
    "Physics",
])

with tab1:
    st.header("Data Ingestion")
    gaia_df = gaia_access.load_gaia_astrometry(selected)
    ground_df = gaia_access.load_ground_astrometry(selected)
    ph_df = gaia_access.load_gaia_photometry(selected)
    st.subheader("Gaia astrometry")
    if not gaia_df.empty:
        st.dataframe(gaia_df, use_container_width=True)
        fig_sky = plot_sky_positions(gaia_df, title=f"Gaia sky positions – {selected_name}")
        st.plotly_chart(fig_sky, use_container_width=True)
    else:
        st.info("No Gaia data.")
    st.subheader("Ground astrometry")
    if not ground_df.empty:
        st.dataframe(ground_df, use_container_width=True)
    else:
        st.info("No ground data.")
    st.subheader("Gaia photometry")
    if not ph_df.empty:
        st.dataframe(ph_df, use_container_width=True)
        fig_lc = plot_light_curve(ph_df["epoch"].to_numpy(), ph_df["g_mag"].to_numpy(), ph_df.get("g_mag_error"), title="G magnitude vs epoch")
        st.plotly_chart(fig_lc, use_container_width=True)
    else:
        st.info("No photometry.")

with tab2:
    st.header("Orbit Determination")
    combined = pd.concat([
        gaia_access.load_gaia_astrometry(selected),
        gaia_access.load_ground_astrometry(selected),
    ], ignore_index=True)
    if combined.empty:
        st.warning("No astrometry. Load data first.")
    else:
        epoch_ref = config.get("reference_epoch_mjd", 60000.0)
        with st.spinner("Fitting orbit..."):
            orbit_result = fit_heteroscedastic_orbit(combined, epoch_ref)
        st.session_state["orbit_result"] = orbit_result
        st.session_state["orbit_asteroid_id"] = selected
        st.session_state["orbit_asteroid_name"] = selected_name
        st.metric("Orbit fit time (CPU)", f"{orbit_result['timing_seconds']:.3f} s")
        st.subheader("Improved elements (reference epoch)")
        el = orbit_result["elements"]
        for k, v in el.items():
            st.text(f"  {k}: {v:.6g}")
        st.subheader("Residuals (O-C arcsec)")
        st.dataframe(orbit_result["residuals_df"], use_container_width=True)
        res_df = orbit_result["residuals_df"]
        fig_oc = plot_residuals_oc(
            res_df["epoch"].to_numpy(),
            res_df["ra_oc_arcsec"].to_numpy(),
            res_df["dec_oc_arcsec"].to_numpy(),
            title="O-C residuals",
        )
        st.plotly_chart(fig_oc, use_container_width=True)
        st.subheader("Covariance matrix")
        cov = orbit_result["covariance"]
        fig_cov = plot_covariance_heatmap(cov, element_names=ELEMENT_NAMES, title="Covariance (elements)")
        st.plotly_chart(fig_cov, use_container_width=True)

with tab3:
    st.header("Close Encounters & Masses")
    orb = st.session_state.get("orbit_result")
    if orb is None:
        st.info("Run Orbit Determination tab first for the selected asteroid.")
    else:
        with st.spinner("Running N-body propagation (REBOUND)..."):
            nbody_out = run_nbody_propagation([selected], orb, config)
        st.metric("REBOUND propagation time", f"{nbody_out['timing_rebound_seconds']:.3f} s")
        if nbody_out.get("timing_jax_seconds") is not None:
            st.metric("JAX N² kernel time", f"{nbody_out['timing_jax_seconds']:.3f} s")
        if nbody_out.get("timing_cpu_seconds") is not None:
            st.metric("CPU N² (naive) time", f"{nbody_out['timing_cpu_seconds']:.3f} s")
            if nbody_out["timing_cpu_seconds"] > 0:
                ratio = nbody_out["timing_cpu_seconds"] / max(nbody_out["timing_jax_seconds"], 1e-6)
                st.metric("CPU / JAX speedup", f"{ratio:.1f}×")
        encounters = nbody_out.get("encounters", [])
        st.subheader("Close encounters")
        if encounters:
            st.dataframe(pd.DataFrame(encounters), use_container_width=True)
        else:
            st.write("No close encounters below threshold in this run.")
        mass_result = estimate_mass_from_encounters(encounters, orb)
        st.subheader("Mass estimation (placeholder)")
        st.write(f"Mass: {mass_result['mass_kg']:.3e} kg (± {mass_result['mass_uncertainty_kg']:.2e})")
        st.write(f"Fit quality: {mass_result['fit_quality']}")

with tab4:
    st.header("Shape & Spin")
    ph_df = gaia_access.load_gaia_photometry(selected)
    if ph_df.empty:
        st.warning("No photometry for shape fit.")
    else:
        with st.spinner("Fitting triaxial ellipsoid + photocentre..."):
            shape_result = fit_triaxial_photocentre(ph_df)
        st.metric("Shape fit time", f"{shape_result['timing_seconds']:.3f} s")
        st.write("Axes (a ≥ b ≥ c):", shape_result["a_axis"], shape_result["b_axis"], shape_result["c_axis"])
        st.write("Photocentre offset:", shape_result["photocentre_offset"])
        st.write("Period (days):", shape_result["period"])
        epoch = ph_df["epoch"].to_numpy()
        mag_pred = triaxial_light_curve_model(
            epoch,
            shape_result["a_axis"], shape_result["b_axis"], shape_result["c_axis"],
            shape_result["period"], shape_result["phase0"], shape_result["photocentre_offset"], shape_result["mag0"],
        )
        fig_lc2 = plot_light_curve(
            epoch, ph_df["g_mag"].to_numpy(), ph_df.get("g_mag_error"),
            mag_model=mag_pred, title="Light curve + triaxial model",
        )
        st.plotly_chart(fig_lc2, use_container_width=True)
        st.caption("TODO – Phase 2: full genetic/AI inversion, GPU (PyTorch) version.")

with tab5:
    st.header("Physics")
    ppn = get_ppn_and_frame_results()
    st.write("PPN γ:", ppn["ppn_gamma"])
    st.write("Mach principle frame link:", ppn["mach_frame_link"])
    st.caption(ppn.get("notes", ""))

# Export button (below tabs or in sidebar)
st.sidebar.markdown("---")
if st.sidebar.button("Export orbit (INPOP-ready)"):
    orb = st.session_state.get("orbit_result")
    aid = st.session_state.get("orbit_asteroid_id")
    aname = st.session_state.get("orbit_asteroid_name")
    if orb is None or aid is None:
        st.sidebar.warning("Run Orbit Determination first.")
    else:
        path_json, path_csv = export_orbit_inpop(
            orb["elements"],
            orb["covariance"],
            aid,
            aname or aid,
            orb["epoch_mjd"],
        )
        st.sidebar.success(f"Exported: {path_json.name}, {path_csv.name}")

# Full pipeline on 3 asteroids
if run_full_pipeline:
    progress = st.progress(0)
    status = st.empty()
    ids = [a["id"] for a in asteroid_list[:3]]
    results_summary = []
    for i, aid in enumerate(ids):
        status.text(f"Running pipeline for {aid}...")
        progress.progress((i + 1) / 3)
        gaia = gaia_access.load_gaia_astrometry(aid)
        ground = gaia_access.load_ground_astrometry(aid)
        combined = pd.concat([gaia, ground], ignore_index=True)
        if combined.empty:
            results_summary.append({"id": aid, "orbit": "no data"})
            continue
        orb = fit_heteroscedastic_orbit(combined, config.get("reference_epoch_mjd", 60000.0))
        nbody_out = run_nbody_propagation([aid], orb, config)
        results_summary.append({
            "id": aid,
            "chi2": orb["chi2"],
            "encounters": len(nbody_out.get("encounters", [])),
        })
    progress.progress(1.0)
    status.text("Done.")
    st.subheader("Full pipeline summary (3 asteroids)")
    st.dataframe(pd.DataFrame(results_summary), use_container_width=True)

# When run as "python main.py", launch Streamlit
if __name__ == "__main__":
    if "streamlit" not in (sys.argv[0] or "").lower():
        from streamlit.web import cli as stcli
        sys.argv = ["streamlit", "run", str(ROOT / "main.py"), "--server.headless", "true"]
        stcli.main()
