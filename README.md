# matopiba-cmip6-rainfall

Analysis script for the two-tier hierarchical evaluation of 26 CMIP6 Global Climate Models (`historical` experiment, realization `r1i1p1f1`, 1979–2014) over the MATOPIBA agricultural frontier in north-central Brazil.

## Overview

This repository provides the computational workflow (`matopiba_cmip6_ivt_vimfd_evaluation.py`) used to assess seasonal precipitation skill and diagnose physical moisture mechanisms across two spatial tiers:

1. Tier 1 — Statistical Screening (2.80° × 2.80° Common Grid):
   - Bilinear remapping of 26 CMIP6 models and NOAA CPC Unified Gauge-Based precipitation (0.50°) onto a common 2.80° grid.
   - Cosine-latitude area-weighted regional averaging within the MATOPIBA boundary.
   - Seasonal (DJF, MAM, JJA, SON) and full-series evaluation using Pearson correlation ($r$), $|\text{BIAS}|$, RMSE, Taylor diagrams, and a Min–Max composite skill score (0–4 scale).
   - Significance testing adjusted for serial autocorrelation via effective degrees of freedom ($N_{\text{eff}}$).

2. Tier 2 — Process-Oriented Moisture Diagnostics (1.25° × 1.25° Baseline Grid):
   - Column-integrated diagnostics for ECMWF ERA5 reanalysis (0.25°) and the structurally independent three-model subset (`ENSMEAN`: TAIESM1, FIO-ESM-2-0, and CMCC-CM2-SR5).
   - Trapezoidal vertical integration of Water Vapor Transport (IVT, 1000–500 hPa) and native-grid centered finite-difference computation of Vertically Integrated Moisture Flux Divergence (VIMFD) prior to bilinear interpolation onto the 1.25° grid.
   - Simultaneous (lag 0) and antecedent (lag −1) lead–lag coupling analysis between precipitation and VIMFD for raw and deseasonalized monthly series.

## Data Availability

- Processed Regional Datasets: Archived on Zenodo (`10.5281/zenodo.24958319`).
- Original Sources:
  - CMIP6 outputs: Earth System Grid Federation (ESGF)
  - ERA5 reanalysis: Copernicus Climate Data Store (CDS)
  - CPC precipitation: NOAA Physical Sciences Laboratory (PSL)

## Usage

1. Download the processed datasets from Zenodo (`10.5281/zenodo.24958319`) and place them in your local data directory (update the input/output paths in the script if needed).
2. Install the required Python packages (e.g., `numpy`, `pandas`, `xarray`, `scipy`, `matplotlib`).
3. Run the main analysis script:
   ```bash
   python matopiba_cmip6_ivt_vimfd_evaluation.py
