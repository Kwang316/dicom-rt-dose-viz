# DICOM-RT-Dose-Viz

Radiation therapy dose visualisation — DVH computation, dose colour-wash on axial slices,
and clinical constraint checking for head-neck OARs. Interactive Plotly Dash dashboard.

## Quick Start (no TCIA download needed)

```bash
pip install -r requirements.txt

# Generate synthetic RT DICOM files
python generate_synthetic_rt.py --out ./synthetic_rt

# Launch interactive dashboard
python dashboard.py \
  --rtdose  ./synthetic_rt/RTDOSE.dcm \
  --rtstruct ./synthetic_rt/RTSTRUCT.dcm

# Open http://localhost:8050
```

## With Real TCIA Data

```
Collection: Head-Neck-PET-CT
https://www.cancerimagingarchive.net/collection/head-neck-pet-ct/
```

Download RTDOSE.dcm and RTSTRUCT.dcm for any patient, then:

```bash
python dashboard.py --rtdose /data/RTDOSE.dcm --rtstruct /data/RTSTRUCT.dcm
```

## Dashboard Features

- **DVH curves** — per-structure cumulative dose-volume histogram
- **Dose colour-wash** — axial slice heatmap with structure contour overlays
- **Slice slider** — scroll through all axial slices interactively
- **Constraint table** — PASS/FAIL per head-neck OAR constraint

## Dose Constraints Implemented

| Structure | Constraint | Basis |
|---|---|---|
| Parotid (L/R) | Dmean ≤ 26 Gy | QUANTEC 2010 |
| Spinal Cord | Dmax ≤ 45 Gy | QUANTEC 2010 |
| Mandible | Dmax ≤ 70 Gy | RTOG 0615 |

## File Overview

| File | Purpose |
|---|---|
| `dvh_compute.py` | DVH computation + OAR constraint logic |
| `generate_synthetic_rt.py` | Creates RTDOSE + RTSTRUCT DICOM without real data |
| `dashboard.py` | Plotly Dash interactive visualisation app |
