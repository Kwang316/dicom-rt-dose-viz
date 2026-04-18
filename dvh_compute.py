"""
DICOM-RT-Dose-Viz: Compute Dose-Volume Histograms from RTDOSE + RTSTRUCT DICOM.
Generates interactive Plotly DVH curves and checks clinical dose constraints.
"""
import argparse
import json
import numpy as np
import pydicom
import SimpleITK as sitk
from pathlib import Path


# Typical head-neck OAR constraints (Gy)
CONSTRAINTS = {
    "PAROTID_L": {"D_mean": 26, "metric": "Dmean"},
    "PAROTID_R": {"D_mean": 26, "metric": "Dmean"},
    "SPINAL_CORD": {"Dmax": 45, "metric": "Dmax"},
    "MANDIBLE":    {"Dmax": 70, "metric": "Dmax"},
}


def load_dose_grid(rtdose_path: str) -> tuple[np.ndarray, tuple]:
    ds       = pydicom.dcmread(rtdose_path)
    scale    = float(ds.DoseGridScaling)
    dose_gy  = ds.pixel_array.astype(np.float32) * scale
    origin   = tuple(float(x) for x in ds.ImagePositionPatient)
    spacing  = (
        float(ds.PixelSpacing[0]),
        float(ds.PixelSpacing[1]),
        float(ds.GridFrameOffsetVector[1]) - float(ds.GridFrameOffsetVector[0])
        if len(ds.GridFrameOffsetVector) > 1 else 3.0,
    )
    return dose_gy, origin, spacing


def rtstruct_to_mask(rtstruct_path: str, dose_grid_shape: tuple,
                     origin: tuple, spacing: tuple) -> dict[str, np.ndarray]:
    """Convert RTSTRUCT contours to binary masks on the dose grid."""
    ds = pydicom.dcmread(rtstruct_path)
    masks = {}
    for roi_seq, contour_seq in zip(ds.StructureSetROISequence,
                                     ds.ROIContourSequence):
        name  = roi_seq.ROIName.upper().replace(" ", "_")
        mask  = np.zeros(dose_grid_shape, dtype=np.uint8)
        if not hasattr(contour_seq, "ContourSequence"):
            continue
        for contour in contour_seq.ContourSequence:
            pts = np.array(contour.ContourData).reshape(-1, 3)
            for pt in pts:
                iz = int(round((pt[2] - origin[2]) / spacing[2]))
                iy = int(round((pt[1] - origin[1]) / spacing[1]))
                ix = int(round((pt[0] - origin[0]) / spacing[0]))
                if 0 <= iz < dose_grid_shape[0] and 0 <= iy < dose_grid_shape[1] and 0 <= ix < dose_grid_shape[2]:
                    mask[iz, iy, ix] = 1
        masks[name] = mask
    return masks


def compute_dvh(dose_gy: np.ndarray, mask: np.ndarray,
                n_bins: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Returns (dose_bins_gy, cumulative_volume_fraction)."""
    values    = dose_gy[mask > 0]
    bins      = np.linspace(0, dose_gy.max(), n_bins + 1)
    hist, _   = np.histogram(values, bins=bins)
    cum_dvh   = 1.0 - np.cumsum(hist) / (hist.sum() + 1e-9)
    return bins[:-1], cum_dvh


def check_constraints(structure_name: str, dose_in_struct: np.ndarray) -> dict:
    if structure_name not in CONSTRAINTS:
        return {}
    c      = CONSTRAINTS[structure_name]
    result = {}
    if "D_mean" in c:
        dmean = float(dose_in_struct.mean())
        result["Dmean_Gy"]    = round(dmean, 2)
        result["constraint"]  = f"Dmean ≤ {c['D_mean']} Gy"
        result["passed"]      = dmean <= c["D_mean"]
    if "Dmax" in c:
        dmax = float(dose_in_struct.max())
        result["Dmax_Gy"]   = round(dmax, 2)
        result["constraint"] = f"Dmax ≤ {c['Dmax']} Gy"
        result["passed"]     = dmax <= c["Dmax"]
    return result


def generate_dvh_report(rtdose: str, rtstruct: str, output_json: str) -> None:
    dose_gy, origin, spacing = load_dose_grid(rtdose)
    masks = rtstruct_to_mask(rtstruct, dose_gy.shape, origin, spacing)

    report = {}
    for name, mask in masks.items():
        bins, cum = compute_dvh(dose_gy, mask)
        dose_in   = dose_gy[mask > 0]
        report[name] = {
            "dvh_dose_gy":    bins.tolist(),
            "dvh_volume_frac": cum.tolist(),
            "Dmean_Gy":       round(float(dose_in.mean()), 2) if dose_in.size else 0,
            "Dmax_Gy":        round(float(dose_in.max()),  2) if dose_in.size else 0,
            "constraints":    check_constraints(name, dose_in),
        }

    with open(output_json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"DVH report saved to {output_json}")
    for name, data in report.items():
        if data["constraints"]:
            passed = data["constraints"].get("passed", "N/A")
            print(f"  {name}: {data['constraints'].get('constraint','')}"
                  f" — {'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rtdose",   required=True)
    parser.add_argument("--rtstruct", required=True)
    parser.add_argument("--output",   default="dvh_report.json")
    args = parser.parse_args()
    generate_dvh_report(args.rtdose, args.rtstruct, args.output)
