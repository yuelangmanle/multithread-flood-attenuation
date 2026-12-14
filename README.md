# Flood-peak attenuation in bifurcated river corridors

Numerical solvers, global river-network screening scripts, verification datasets, and figure generators for:

> Deng, Z., Xia, Y., Yu, J., & Liao, Z. *Flood-peak attenuation in bifurcated river corridors: Bimodal wave splitting and bidirectional confluence backwater*.

## Repository layout

```text
multithread-flood-attenuation/
├── scripts/
│   ├── network_dispersion.py    # Exact Laplace-domain variance decomposition on DAGs
│   ├── swe_1d_benchmarks.py     # Coupled 1D SWE and local-inertial solvers (Suites A–D)
│   ├── swe_1d_extended.py       # Skewed Gamma, ultra-flat lowland, and USGS-GRIT runs
│   ├── swe_2d_planar_loop.py    # Conservative 2D SWE solver on a 90-degree loop (20 m & 10 m)
│   ├── grit_inland_screen.py    # Global GRIT v0.6 delta-apex screening (32,588 inland loops)
│   ├── dem_slope_spectrum.py    # Non-tidal Copernicus GLO-90 slopes across 21 rivers
│   └── plot_figures.py          # Reproduces Figs. 3, 4, 6, S1, and Graphical Abstract
├── data/
│   ├── swe_1d_suite_a.csv
│   ├── swe_1d_suites_bc.csv
│   ├── swe_1d_process_isolation.csv
│   ├── swe_1d_suite_d.csv
│   ├── swe_1d_skewed_gamma.csv
│   ├── swe_1d_ultraflat.csv
│   ├── swe_1d_usgs_grit.csv
│   ├── swe_2d_planar_loop.csv
│   ├── grit_inland_corridors.csv
│   ├── grit_apex_sensitivity.csv
│   ├── dem_21river_spectrum.csv
│   ├── dem_cache_100pt.json
│   ├── ne_110m_land.geojson
│   └── usgs_events/             # Observed hourly USGS streamflow events (6 gauges)
├── figures/                     # Manuscript figures (300 DPI PNG)
├── requirements.txt
└── LICENSE
```

## Environment

Tested with Python 3.9+ and standard scientific packages:

```bash
pip install -r requirements.txt
```

## Reproducing results

All scripts resolve paths relative to the repository root and can be run directly from the top-level directory.

1. **Laplace-domain network variance verification**

   ```bash
   python3 scripts/network_dispersion.py
   ```

2. **Coupled 1D Saint-Venant benchmarks (Suites A–D, skewed Gamma, ultra-flat, and USGS-GRIT)**

   ```bash
   python3 scripts/swe_1d_benchmarks.py
   python3 scripts/swe_1d_extended.py
   ```

3. **Conservative 2D shallow-water planar-loop benchmark (20 m and 10 m grids; generates Fig. 5)**

   ```bash
   python3 scripts/swe_2d_planar_loop.py
   ```

4. **Data-driven figures (Figs. 3, 4, 6, S1, and Graphical Abstract)**

   ```bash
   python3 scripts/plot_figures.py
   ```

5. **Global GRIT v0.6 screening and 21-river DEM slope spectrum**

   The processed outputs (`data/grit_inland_corridors.csv`, `data/grit_apex_sensitivity.csv`, and `data/dem_21river_spectrum.csv`) are included in this repository so that all figures and summary tables can be reproduced directly without downloading the full global hydrography. To re-run the global extraction from raw source files, download GRIT v0.6 (`GRITv06_segments_simple_GLOBAL_EPSG8857.gpkg`) from Zenodo (https://doi.org/10.5281/zenodo.11219313), place it under `data/grit/`, and run:

   ```bash
   python3 scripts/grit_inland_screen.py
   python3 scripts/dem_slope_spectrum.py
   ```

## Source data

- **GRIT v0.6:** Wortmann et al. (2025), *Water Resources Research*, 61(5), e2024WR038308 (https://doi.org/10.1029/2024WR038308).
- **Copernicus GLO-90 DEM:** European Space Agency, accessed via Open-Meteo elevation API (`data/dem_cache_100pt.json` archives the sampled profiles).
- **USGS streamflow records:** U.S. Geological Survey National Water Information System (NWIS); six hourly flood hydrographs are archived in `data/usgs_events/`.

## License

MIT License. See [LICENSE](LICENSE) for details.
