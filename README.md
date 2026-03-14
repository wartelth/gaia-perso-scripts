# Gaia SSSB Prototype – Experiments

Research prototype for **Small Solar System Bodies (SSSBs)** with Gaia + ground-based data: ultra-precise orbits, N-body dynamics, mass estimation, shape/photocentre modelling, and placeholders for fundamental physics tests.

---

## 1. Objectives

This prototype focuses on:

- **Homogeneous Gaia + ground data** over a range of heliocentric distances.
- **Accurate orbits** from a few years of data and **heteroscedastic** combination of space vs. ground astrometry.
- **Dynamical modelling**: N-body propagation, close encounters, and mass estimation from mutual perturbations.
- **Shape & photocentre**: triaxial ellipsoid + photocentre offset from photometry (foundation for future joint astrometric–photometric inversion).
- **Perspectives**: placeholders for PPN tests and reference-frame link (Gaia QSO frame ↔ dynamical SSO frame).

---

## 2. Methodology and technical approach

- **Heterogeneous data**: Gaia astrometry (sub-mas to mas-level) and ground-based astrometry combined with a **heteroscedastic weighting scheme** (inverse variance) for robust orbit determination.
- **Computational stack**: NumPy/SciPy for orbit fitting; **REBOUND** for N-body; optional **JAX** N² kernel for GPU-accelerated close-encounter checks; Streamlit for an interactive dashboard.
- **Sample data**: Synthetic Gaia-like CSV for **(1) Ceres**, **(4) Vesta**, and an **NEO example**, plus optional **instant Gaia DR3 stellar samples** (5k stars) for HR diagrams and context.

---

## 3. What we do with our sample data

| Theme | Experiment |
|-------|------------|
| **Orbit determination** | Heteroscedastic fit of osculating elements (a, e, i, Ω, ω, M) from combined Gaia + ground tables; O–C residuals and covariance. |
| **N-body & close encounters** | REBOUND propagation of Sun + asteroids; close-encounter detection; optional JAX N² kernel; placeholder mass from encounters. |
| **Weighting** | `utils/weighting.py`: weights from `ra_error` / `dec_error` for consistent space–ground combination. |
| **Shape & photocentre** | Triaxial ellipsoid + photocentre fit to G-mag light curve; visualisation of model vs. observed light curve. |
| **Fundamental physics** | Placeholder PPN γ and “Mach principle” frame link in the dashboard. |
| **Gaia stellar context** | `gaia_instant_sample.py` / `gaia_nearby_stars.py`: anonymous Gaia DR3 queries → HR diagram and **my_gaia_sample.csv** (no registration). |
| **My Gaia sample (plots)** | `experiments/gaia_stellar_plots.py`: 7 figures from **my_gaia_sample.csv** — HR (densité), carte ciel (RA/Dec), parallaxes, mouvements propres, HR magnitude absolue, distributions G/BP/RP, plan (X,Y) héliocentrique (pc). |
| **Cool plots** | `experiments/generate_plots.py`: orbites (2D/3D), O–C, covariance pour Ceres/Vesta/NEO + tous les plots Gaia stellar ci-dessus. Sortie dans `output/experiment_plots/`. |
| **Mini deep learning** | `experiments/orbit_from_arc_mlp.py`: synthetic short arcs from fitted orbits → small MLP predicts (a, e) from arc. |

---

### Plots (embedded)

**My Gaia sample (Gaia DR3 stellar)**

| [HR (densité)](output/experiment_plots/hr_diagram_gaia_sample.png) | [Carte ciel](output/experiment_plots/gaia_sky_map.png) | [Parallaxes](output/experiment_plots/gaia_parallax_dist.png) |
|:--:|:--:|:--:|
| ![HR diagram](output/experiment_plots/hr_diagram_gaia_sample.png) | ![Sky map](output/experiment_plots/gaia_sky_map.png) | ![Parallax dist](output/experiment_plots/gaia_parallax_dist.png) |

| [Mouvements propres](output/experiment_plots/gaia_proper_motion.png) | [HR magnitude absolue](output/experiment_plots/gaia_hr_absolute.png) | [Distributions G/BP/RP](output/experiment_plots/gaia_mag_distributions.png) | [Plan (X,Y) pc](output/experiment_plots/gaia_spatial_xy.png) |
|:--:|:--:|:--:|:--:|
| ![Proper motion](output/experiment_plots/gaia_proper_motion.png) | ![HR absolute](output/experiment_plots/gaia_hr_absolute.png) | ![Mag distributions](output/experiment_plots/gaia_mag_distributions.png) | ![Spatial XY](output/experiment_plots/gaia_spatial_xy.png) |

**Orbit MLP (predicted vs true)**

| [Predicted vs true (a, e)](output/experiment_plots/orbit_mlp_predicted_vs_true.png) |
|:--:|
| ![Orbit MLP](output/experiment_plots/orbit_mlp_predicted_vs_true.png) |

**Interactive HTML (orbits, O–C, covariance)**  
Open in browser: **[output/experiment_plots/index.html](output/experiment_plots/index.html)** — or run `python -m http.server 8000` then http://localhost:8000/output/experiment_plots/

- [Sky / residuals / covariance / orbit 2D & 3D – Ceres](output/experiment_plots/sky_1.html) · [Vesta](output/experiment_plots/sky_4.html) · [NEO](output/experiment_plots/sky_neo_example.html)

---

## 4. Setup and run

- **Python**: 3.12  
- **Install**:
  ```bash
  pip install -r requirements.txt
  ```
- **Optional (GPU)**:
  ```bash
  pip install "jax[cuda12]"
  ```
  or `jax[cuda11]` depending on your CUDA version.

**Dashboard (full pipeline)**:
```bash
python main.py
# or
streamlit run main.py
```

- **Sidebar**: Select asteroid (Ceres, Vesta, NEO Example). Use **Export orbit (INPOP-ready)** after Orbit Determination to save orbit + covariance to `output/`.
- **Tabs**: Data ingestion → Orbit determination → Close encounters & masses → Shape & spin → Physics.

**Quick Gaia stellar sample (no login)**:
```bash
python gaia_instant_sample.py   # 5k stars → my_gaia_sample.csv + HR
python gaia_nearby_stars.py    # nearby stars only
```
Avec **my_gaia_sample.csv** présent, `generate_plots.py` produit **7 plots stellaires** : HR (densité), carte ciel (RA/Dec, couleur = G), distribution parallaxes, mouvements propres (μ_α*, μ_δ), HR magnitude absolue M_G, distributions G/BP/RP, plan (X,Y) héliocentrique en pc.

**Experiment plots** (astéroïdes + My Gaia sample):
```bash
python experiments/generate_plots.py
```
Figures (PNG + HTML Plotly) → `output/experiment_plots/`.

**Voir l’index dans le navigateur (sans hébergement)**  
Quelqu’un qui clone le repo peut voir les plots de deux façons :

1. **Ouvrir le fichier directement**  
   Double-clic sur `output/experiment_plots/index.html` (ou glisser-déposer dans le navigateur, ou `open output/experiment_plots/index.html` sous macOS). Les **images PNG** (My Gaia sample, Orbit MLP) s’affichent tout de suite. Les **iframes** (plots Plotly des astéroïdes) peuvent être bloquées en `file://` selon le navigateur.

2. **Serveur local (tout fonctionne)**  
   À la racine du repo : `python -m http.server 8000` puis ouvrir http://localhost:8000/output/experiment_plots/ . Aucune installation de serveur : Python est suffisant. Tous les plots (PNG + HTML en iframes) s’affichent.

Contenu de l’index : section 1 = **My Gaia sample** (7 plots stellaires), section 2 = Orbit MLP, section 3 = Ceres, Vesta, NEO.

**Mini deep learning** (orbit-from-arc MLP):
```bash
python experiments/orbit_from_arc_mlp.py
```
Trains a small MLP on synthetic short arcs and plots predicted vs. true (a, e).

---

## 5. Project structure

```
/
├── main.py                     # Streamlit dashboard
├── gaia_access.py              # Gaia + ground data (CSV placeholders; plug real TAP/astroquery)
├── config/
│   └── config.yaml
├── data/
│   └── sample_data/            # Ceres, Vesta, NEO example (CSV)
├── core/
│   ├── orbit_determination.py  # Heteroscedastic fit, covariance, O–C
│   ├── nbody_propagation.py    # REBOUND + JAX N², encounters
│   ├── mass_estimation.py
│   └── shape_inversion.py      # Triaxial + photocentre
├── utils/
│   ├── weighting.py
│   ├── visualization.py        # Sky, O–C, orbit plane, covariance, 3D orbit
│   └── io.py
├── physics/
│   └── ppn_tests_placeholder.py
├── archival/
│   └── naroo_placeholder.py
├── experiments/
│   ├── generate_plots.py       # Toutes les figures (astéroïdes + Gaia stellar)
│   ├── gaia_stellar_plots.py   # 7 plots My Gaia sample (HR, ciel, parallaxes, pm, etc.)
│   └── orbit_from_arc_mlp.py   # Mini DL: (a,e) from short arc
├── output/
│   └── experiment_plots/      # Figures générées + index.html pour tout visualiser
├── gaia_instant_sample.py     # Échantillon Gaia DR3 stellaire → my_gaia_sample.csv + HR
├── gaia_nearby_stars.py
├── my_gaia_sample.csv         # (généré) ~5k étoiles Gaia DR3
└── tests/
```

---

## 6. Replacing Gaia access

Edit **`gaia_access.py`** and implement:

- `load_gaia_astrometry(asteroid_id_or_list)` → DataFrame: `epoch`, `ra`, `dec`, `ra_error`, `dec_error`, `g_mag`, …
- `load_gaia_photometry(asteroid_id)` → DataFrame: `epoch`, `g_mag`, `g_mag_error`
- `load_ground_astrometry(asteroid_id)` → same astrometry columns

Keep the same column names so the rest of the pipeline runs unchanged.

---

## 7. Tests

```bash
pytest tests/ -v
```

---

## 8. Next steps (Phase 2)

- Full genetic/AI shape inversion; GPU (e.g. PyTorch) version.
- DynaAstVO integration; parallel impact probability (IP) computation.
- Real NAROO plate re-reduction and archival exploitation.
- PPN/SME tests from Gaia+ground SSSB astrometry.
- LSST/CSST data ingestion (optional).
