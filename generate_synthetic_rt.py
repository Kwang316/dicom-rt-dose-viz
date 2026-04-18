"""
generate_synthetic_rt.py
Creates minimal synthetic RTDOSE and RTSTRUCT DICOM files so the
full DVH pipeline runs immediately without downloading TCIA data.

Usage:
    python generate_synthetic_rt.py --out ./synthetic_rt
    python dashboard.py --rtdose ./synthetic_rt/RTDOSE.dcm \
                        --rtstruct ./synthetic_rt/RTSTRUCT.dcm
"""
import argparse
import datetime
import numpy as np
import pydicom
from pathlib import Path
from pydicom.dataset import Dataset, FileDataset
from pydicom.sequence import Sequence
from pydicom.uid import generate_uid


GRID_SHAPE  = (50, 60, 40)    # z, y, x slices
SPACING_MM  = (3.0, 3.0, 3.0)
ORIGIN_MM   = (-75.0, -90.0, -60.0)

# Synthetic dose distribution: Gaussian centred on PTV
def make_dose_grid(shape, peak_gy=70.0) -> np.ndarray:
    z, y, x = [np.arange(s) for s in shape]
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    cz, cy, cx = [s // 2 for s in shape]
    sigma = min(shape) / 4
    dose  = peak_gy * np.exp(
        -(((Z - cz) / sigma) ** 2 +
          ((Y - cy) / sigma) ** 2 +
          ((X - cx) / sigma) ** 2) / 2
    )
    return dose.astype(np.float32)


# Structure definitions: name → (centre_frac, radius_frac)
STRUCTURES = {
    "PTV":          ((0.50, 0.50, 0.50), 0.18),   # target — centre, high dose
    "PAROTID_L":    ((0.25, 0.40, 0.65), 0.08),
    "PAROTID_R":    ((0.75, 0.40, 0.65), 0.08),
    "SPINAL_CORD":  ((0.50, 0.50, 0.55), 0.04),
    "MANDIBLE":     ((0.50, 0.30, 0.70), 0.12),
}

def make_structure_mask(shape, centre_frac, radius_frac) -> np.ndarray:
    z, y, x = [np.arange(s) for s in shape]
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")
    cz = centre_frac[2] * shape[0]
    cy = centre_frac[1] * shape[1]
    cx = centre_frac[0] * shape[2]
    r  = radius_frac * min(shape)
    return (((Z - cz) / r) ** 2 +
            ((Y - cy) / r) ** 2 +
            ((X - cx) / r) ** 2) <= 1.0


def write_rtdose(dose_grid: np.ndarray, out_path: Path) -> None:
    scale = float(dose_grid.max()) / 32767.0
    arr   = (dose_grid / scale).astype(np.uint16)

    ds = FileDataset(str(out_path), {}, preamble=b"\x00" * 128)
    ds.is_implicit_VR = False
    ds.is_little_endian = True

    ds.file_meta = Dataset()
    ds.file_meta.MediaStorageSOPClassUID    = "1.2.840.10008.5.1.4.1.1.481.2"
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID          = "1.2.840.10008.1.2.1"

    ds.SOPClassUID    = "1.2.840.10008.5.1.4.1.1.481.2"
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.Modality       = "RTDOSE"
    ds.DoseGridScaling = str(scale)
    ds.DoseSummationType = "PLAN"
    ds.DoseType         = "PHYSICAL"
    ds.DoseUnits        = "GY"

    ds.Rows, ds.Columns = dose_grid.shape[1], dose_grid.shape[2]
    ds.NumberOfFrames   = dose_grid.shape[0]
    ds.PixelSpacing     = [str(SPACING_MM[1]), str(SPACING_MM[2])]
    ds.ImagePositionPatient = [str(ORIGIN_MM[0]), str(ORIGIN_MM[1]), str(ORIGIN_MM[2])]
    ds.ImageOrientationPatient = ["1", "0", "0", "0", "1", "0"]
    ds.SliceThickness   = str(SPACING_MM[0])
    ds.GridFrameOffsetVector = [str(i * SPACING_MM[0]) for i in range(dose_grid.shape[0])]

    ds.BitsAllocated  = 16
    ds.BitsStored     = 16
    ds.HighBit        = 15
    ds.PixelRepresentation = 0
    ds.SamplesPerPixel = 1
    ds.PixelData      = arr.tobytes()

    pydicom.dcmwrite(str(out_path), ds)
    print(f"  RTDOSE written: {out_path}  (peak={dose_grid.max():.1f} Gy)")


def write_rtstruct(shape, out_path: Path) -> None:
    ds = FileDataset(str(out_path), {}, preamble=b"\x00" * 128)
    ds.is_implicit_VR = False
    ds.is_little_endian = True

    ds.file_meta = Dataset()
    ds.file_meta.MediaStorageSOPClassUID    = "1.2.840.10008.5.1.4.1.1.481.3"
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID          = "1.2.840.10008.1.2.1"

    ds.SOPClassUID    = "1.2.840.10008.5.1.4.1.1.481.3"
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.Modality       = "RTSTRUCT"

    roi_seqs      = []
    contour_seqs  = []

    for roi_num, (name, (cfrac, rfrac)) in enumerate(STRUCTURES.items(), start=1):
        # ROI entry
        roi = Dataset()
        roi.ROINumber   = roi_num
        roi.ROIName     = name
        roi.ROIGenerationAlgorithm = "AUTOMATIC"
        roi_seqs.append(roi)

        # Contour entry
        mask   = make_structure_mask(shape, cfrac, rfrac)
        roi_cs = Dataset()
        roi_cs.ReferencedROINumber = roi_num
        roi_cs.ROIDisplayColor     = ["255", "0", "0"]

        contours = []
        for z_idx in range(shape[0]):
            layer = mask[z_idx]
            if not layer.any():
                continue
            z_mm = ORIGIN_MM[2] + z_idx * SPACING_MM[0]
            ys, xs = np.where(layer)
            pts = []
            for y, x in zip(ys[::4], xs[::4]):   # subsample for file size
                pts += [
                    ORIGIN_MM[0] + x * SPACING_MM[2],
                    ORIGIN_MM[1] + y * SPACING_MM[1],
                    z_mm,
                ]
            if len(pts) < 9:
                continue
            c = Dataset()
            c.ContourGeometricType  = "CLOSED_PLANAR"
            c.NumberOfContourPoints = len(pts) // 3
            c.ContourData           = [str(round(p, 2)) for p in pts]
            contours.append(c)

        roi_cs.ContourSequence = Sequence(contours)
        contour_seqs.append(roi_cs)

    ds.StructureSetROISequence = Sequence(roi_seqs)
    ds.ROIContourSequence      = Sequence(contour_seqs)

    pydicom.dcmwrite(str(out_path), ds)
    print(f"  RTSTRUCT written: {out_path}  ({len(STRUCTURES)} structures)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="./synthetic_rt")
    args   = parser.parse_args()
    out    = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    dose = make_dose_grid(GRID_SHAPE)
    write_rtdose(dose, out / "RTDOSE.dcm")
    write_rtstruct(GRID_SHAPE, out / "RTSTRUCT.dcm")

    print(f"\nRun dashboard:")
    print(f"  python dashboard.py --rtdose {out}/RTDOSE.dcm --rtstruct {out}/RTSTRUCT.dcm")
