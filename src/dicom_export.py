"""Minimal-viable DICOM export for the Streamlit demo's download bundle.

The goal is a *single-slice CT Image Storage* dataset that any clinical
viewer (3D Slicer, RadiAnt, Horos, OHIF) can open. We do NOT chase full
clinical conformance — there is no patient orientation matrix, no proper
study hierarchy across multiple slices, no scanner-specific private
tags. We just write the minimum set of attributes the CT Image IOD
requires to be readable.

Pixel encoding
--------------
The input is a 2-D mu map in 1/cm at some reference energy. We rescale
to Hounsfield Units so the viewer's auto-window heuristics work out of
the box:

    HU = 1000 * (mu - mu_water) / mu_water         (default mu_water = 0.184)

DICOM stores ``pixel_value * RescaleSlope + RescaleIntercept = HU``;
with intercept = -1000 and slope = 1 the stored integer is ``HU + 1000``.
PixelRepresentation = 1 (signed int16) is used so that FBP recons with
small negative mu (sub-air) survive the round trip.

Caveats:
- For polychromatic acquisitions the "HU" produced here is at the chosen
  reference mu_water, not the spectrum's effective HU. The viewer will
  show roughly-correct contrast but a calibrated CT number requires the
  effective-energy mu_water for the kVp.
- Single-slice output. The notebook 06 stack would need a 3-D variant
  with consistent SeriesInstanceUID and SliceLocation per slice — that
  is out of scope for this stage.

PET ↔ X-ray bridge
------------------
Identical export logic applies to a PET attenuation-correction mu_511
map (same array shape, same 1/cm units). The only difference is the
Modality tag ("PT" vs "CT") and the reference mu_water at 511 keV
(~0.0958 1/cm). The function takes ``mu_water`` as a parameter for that
reason.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional, Tuple

import numpy as np

import pydicom
from pydicom.dataset import Dataset, FileDataset
from pydicom.uid import (
    CTImageStorage,
    ExplicitVRLittleEndian,
    PYDICOM_IMPLEMENTATION_UID,
    generate_uid,
)


_DEFAULT_MU_WATER = 0.184                            # 1/cm at 80 keV


def array_to_dicom(
    image_array: np.ndarray,
    voxel_size_mm: Tuple[float, float],
    *,
    series_description: str = "X-ray CT Reconstruction",
    patient_name: str = "XRAY_CT_RECON_DEMO",
    patient_id: str = "DEMO_001",
    study_instance_uid: Optional[str] = None,
    series_instance_uid: Optional[str] = None,
    rescale_to_hu: bool = True,
    mu_water: float = _DEFAULT_MU_WATER,
    slice_thickness_mm: float = 1.0,
) -> FileDataset:
    """Convert a 2-D mu (1/cm) numpy array to a minimal valid CT DICOM dataset.

    Parameters
    ----------
    image_array : ndarray, shape (Ny, Nx), float
        Linear attenuation coefficient map in 1/cm.
    voxel_size_mm : (vy, vx)
        Row spacing and column spacing in mm.
    series_description, patient_name, patient_id : str
        Free-text metadata.
    study_instance_uid, series_instance_uid : str, optional
        Pass these to group multiple ``array_to_dicom`` outputs into the
        same study / series. ``None`` generates fresh UIDs.
    rescale_to_hu : bool, default True
        If True, encode HU = 1000 * (mu - mu_water) / mu_water with
        RescaleIntercept = -1000 (the viewer reads HU directly). If
        False, encode mu scaled by 1000 with RescaleSlope = 0.001 — keeps
        the original 1/cm units at the cost of viewer auto-windowing.
    mu_water : float, default 0.184
        Reference water mu for the HU rescale. Override for non-80-keV
        spectra or 511 keV PET mu maps (0.0958).
    slice_thickness_mm : float, default 1.0
        Cosmetic in the single-slice case; some viewers need it set.

    Returns
    -------
    FileDataset
        Ready to write with ``ds.save_as(path_or_buf, enforce_file_format=True)``.
    """
    arr = np.asarray(image_array, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"image_array must be 2-D, got shape {arr.shape}")
    Ny, Nx = arr.shape
    vy, vx = (float(v) for v in voxel_size_mm)

    if rescale_to_hu:
        hu = 1000.0 * (arr - mu_water) / mu_water
        rescale_intercept = -1000.0
        rescale_slope = 1.0
        rescale_type = "HU"
        # Stored value SV = (HU - intercept) / slope = HU + 1000.
        sv = (hu - rescale_intercept) / rescale_slope
    else:
        # Preserve mu (1/cm) directly: SV = mu / 0.001 -> HU readback = mu/0.001 * 0.001 + 0 = mu.
        rescale_intercept = 0.0
        rescale_slope = 0.001
        rescale_type = "US"                              # "unspecified units"
        sv = arr / rescale_slope
    # Clip to int16 range (FBP recons can have small negatives even after HU rescale).
    sv_int16 = np.clip(sv.round(), np.iinfo(np.int16).min,
                        np.iinfo(np.int16).max).astype(np.int16)

    now = datetime.now()
    date_str = now.strftime("%Y%m%d")
    time_str = now.strftime("%H%M%S")

    # ---- File meta (Part 10 header) ---------------------------------------
    file_meta = Dataset()
    sop_instance_uid = generate_uid()
    file_meta.MediaStorageSOPClassUID = CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID

    ds = FileDataset(
        filename_or_obj="",                              # in-memory dataset
        dataset={},
        file_meta=file_meta,
        preamble=b"\0" * 128,
    )

    # ---- Patient ----------------------------------------------------------
    ds.PatientName = patient_name
    ds.PatientID = patient_id

    # ---- Study / Series / Instance UIDs ----------------------------------
    ds.StudyInstanceUID = study_instance_uid or generate_uid()
    ds.SeriesInstanceUID = series_instance_uid or generate_uid()
    ds.SOPInstanceUID = sop_instance_uid
    ds.SOPClassUID = CTImageStorage

    # ---- Modality / image type / description -----------------------------
    ds.Modality = "CT"
    ds.ImageType = ["DERIVED", "PRIMARY", "AXIAL"]
    ds.SeriesDescription = series_description
    ds.Manufacturer = "xray-ct-recon (Stage 6.5++d demo)"
    ds.InstitutionName = "xray-ct-recon Streamlit demo"

    # ---- Dates / times ---------------------------------------------------
    ds.StudyDate = date_str
    ds.StudyTime = time_str
    ds.SeriesDate = date_str
    ds.SeriesTime = time_str
    ds.ContentDate = date_str
    ds.ContentTime = time_str
    ds.AcquisitionDate = date_str
    ds.AcquisitionTime = time_str

    # ---- Geometry --------------------------------------------------------
    ds.Rows = int(Ny)
    ds.Columns = int(Nx)
    ds.PixelSpacing = [vy, vx]                           # [row spacing, col spacing]
    ds.SliceThickness = float(slice_thickness_mm)
    ds.ImagePositionPatient = [0.0, 0.0, 0.0]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.SliceLocation = 0.0
    ds.InstanceNumber = 1
    ds.SeriesNumber = 1
    ds.StudyID = "1"

    # ---- Pixel format ----------------------------------------------------
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1                           # signed int16

    # ---- Rescale ---------------------------------------------------------
    ds.RescaleIntercept = float(rescale_intercept)
    ds.RescaleSlope = float(rescale_slope)
    ds.RescaleType = rescale_type

    # ---- Window (cosmetic; helps viewer auto-display) --------------------
    if rescale_to_hu:
        ds.WindowCenter = 40.0                           # soft-tissue window
        ds.WindowWidth = 400.0
    # else: leave defaults

    # ---- Pixel data ------------------------------------------------------
    ds.PixelData = sv_int16.tobytes()

    return ds


def save_dicom_bytes(ds: FileDataset) -> bytes:
    """Serialize a FileDataset to bytes (suitable for zipfile.writestr).

    pydicom 3.x requires the explicit ``enforce_file_format=True`` flag
    (or the legacy ``write_like_original=False`` positional, which is
    now deprecated) to write a Part-10 file with the 128-byte preamble
    and ``DICM`` magic at the top; without it the file lacks the
    preamble and most viewers refuse it.
    """
    import io
    buf = io.BytesIO()
    ds.save_as(buf, enforce_file_format=True)
    return buf.getvalue()
