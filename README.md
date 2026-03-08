# Gaia Small Solar System Bodies (SSSB) Prototype

CNES / Paris Observatory research prototype: Gaia 10-year dataset + ground-based data for ultra-precise orbits, shape/spin models, mass determination and fundamental physics tests.

## Setup

- **Python**: 3.12
- **Install**:
  ```bash
  pip install -r requirements.txt
  ```
- **Optional (GPU)**:
  ```bash
  pip install "jax[cuda12]"
  ```
  or `jax[cuda11]` depending on your CUDA version. Without GPU, JAX runs on CPU.

## How to run

```bash
python main.py
```

This starts the Streamlit dashboard. Alternatively:

```bash
streamlit run main.py
```

- **Sidebar**: Select asteroid (e.g. (1) Ceres, (4) Vesta, NEO Example). Use **Export orbit (INPOP-ready)** to save current orbit + covariance to `output/` after running Orbit Determination.
- **Tabs**:
  1. **Data Ingestion** – Gaia + ground tables and sky/light-curve plots
  2. **Orbit Determination** – Heteroscedastic fit, residuals, covariance, improved elements
  3. **Close Encounters & Masses** – N-body propagation (REBOUND), encounter list, JAX vs CPU timing, placeholder mass
  4. **Shape & Spin** – Triaxial ellipsoid + photocentre fit from photometry
  5. **Physics** – Placeholder PPN γ and frame link
- **Run full pipeline on 3 asteroids** – Runs ingestion → orbit → N-body for all three sample asteroids and shows a summary.

## Project structure

```
/
├── main.py                  # Streamlit dashboard entry point
├── requirements.txt
├── README.md
├── config/
│   └── config.yaml
├── data/
│   └── sample_data/         # Example asteroids (CSV)
├── gaia_access.py           # Placeholder data access (replace with your scripts)
├── core/
│   ├── orbit_determination.py
│   ├── shape_inversion.py
│   ├── nbody_propagation.py
│   └── mass_estimation.py
├── utils/
│   ├── weighting.py
│   ├── visualization.py
│   └── io.py
├── archival/
│   └── naroo_placeholder.py
├── physics/
│   └── ppn_tests_placeholder.py
└── tests/
```

## Replacing Gaia access

Edit **`gaia_access.py`** and replace the placeholder bodies of:

- `load_gaia_astrometry(asteroid_id_or_list)` → return pandas DataFrame with `epoch`, `ra`, `dec`, `ra_error`, `dec_error`, `g_mag`, etc.
- `load_gaia_photometry(asteroid_id)` → return DataFrame with `epoch`, `g_mag`, `g_mag_error`
- `load_ground_astrometry(asteroid_id)` → return DataFrame with same astrometry columns

Keep the same column names and types so the rest of the pipeline works unchanged.

## Next steps (Phase 2)

- Full genetic/AI shape inversion; GPU (PyTorch) version
- DynaAstVO integration; parallel IP computation
- Real NAROO plate re-reduction
- PPN/SME tests from Gaia+ground SSSB astrometry
- LSST/CSST data ingestion (optional)

## Tests

```bash
pytest tests/ -v
```
