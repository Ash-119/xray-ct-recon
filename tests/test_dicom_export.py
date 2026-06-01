"""Tests for ``src.dicom_export``.

The goal is to confirm that ``array_to_dicom`` produces a CT IOD that:

1. Round-trips through pydicom (write -> dcmread).
2. Encodes Hounsfield Units correctly (air -> -1000, water -> 0).
3. Preserves the input pixel spacing.
4. Recovers the input array (within int16 quantisation) after applying
   the stored RescaleSlope / RescaleIntercept.
5. Uses signed int16 pixel representation so FBP recons with small
   sub-air mu survive the round trip.

The DICOM file format is checked end-to-end by writing through
``save_dicom_bytes`` (which adds the Part-10 preamble) — any failure
to set the implicit/explicit VR and transfer syntax correctly would
surface as a pydicom read error here.
"""
from __future__ import annotations

import io

import numpy as np
import pydicom
import pytest

from src.dicom_export import array_to_dicom, save_dicom_bytes


def _round_trip(arr, voxel=(0.5, 0.5), **kwargs):
    ds = array_to_dicom(arr, voxel, **kwargs)
    b = save_dicom_bytes(ds)
    return pydicom.dcmread(io.BytesIO(b))


def test_basic_round_trip_loads_as_ct_image():
    """A minimal 8x8 mu map should write + re-read as a CT IOD."""
    arr = np.full((8, 8), 0.184, dtype=np.float32)
    rd = _round_trip(arr)
    assert rd.Modality == "CT"
    assert int(rd.Rows) == 8
    assert int(rd.Columns) == 8
    assert "DERIVED" in rd.ImageType
    # PixelData decodes to a 2-D array.
    assert rd.pixel_array.shape == (8, 8)


def test_hu_water_maps_to_zero():
    """A flat water-mu map should read back as HU ~ 0 everywhere."""
    arr = np.full((4, 4), 0.184, dtype=np.float32)
    rd = _round_trip(arr)
    hu = rd.pixel_array * float(rd.RescaleSlope) + float(rd.RescaleIntercept)
    assert np.allclose(hu, 0.0, atol=1.0), f"water HU = {hu}, expected 0"


def test_hu_air_maps_to_minus_1000():
    """A flat mu=0 (air) map should read back as HU = -1000."""
    arr = np.zeros((4, 4), dtype=np.float32)
    rd = _round_trip(arr)
    hu = rd.pixel_array * float(rd.RescaleSlope) + float(rd.RescaleIntercept)
    assert np.allclose(hu, -1000.0, atol=1.0)


def test_hu_bone_value_matches_formula():
    """mu = 0.4 -> HU = 1000 * (0.4 - 0.184) / 0.184 ≈ 1174."""
    arr = np.full((4, 4), 0.4, dtype=np.float32)
    rd = _round_trip(arr)
    hu = rd.pixel_array * float(rd.RescaleSlope) + float(rd.RescaleIntercept)
    expected = 1000.0 * (0.4 - 0.184) / 0.184
    assert np.allclose(hu, expected, atol=1.5), (
        f"bone-mu HU = {hu.mean():.1f}, expected {expected:.1f}"
    )


def test_pixel_spacing_matches_input():
    """PixelSpacing in DICOM = [row spacing, col spacing] in mm."""
    arr = np.zeros((4, 4), dtype=np.float32)
    rd = _round_trip(arr, voxel=(0.898, 0.5))
    ps = [float(v) for v in rd.PixelSpacing]
    assert ps == pytest.approx([0.898, 0.5], abs=1e-6)


def test_signed_pixel_representation_preserves_negatives():
    """An FBP recon dips slightly below mu=0 at edges. After HU rescale
    those become slightly-below-(-1000) HU values that require the
    *signed* int16 pixel representation to survive."""
    arr = np.full((4, 4), -0.02, dtype=np.float32)        # sub-air mu
    rd = _round_trip(arr)
    assert int(rd.PixelRepresentation) == 1                # 1 = signed
    hu = rd.pixel_array.astype(np.int32) * float(rd.RescaleSlope) \
         + float(rd.RescaleIntercept)
    # mu = -0.02 -> HU = 1000 * (-0.02 - 0.184)/0.184 ≈ -1108.7.
    assert np.allclose(hu, -1108.7, atol=1.0)


def test_uid_isolation_between_calls():
    """Two independent calls should produce different SOPInstanceUIDs
    (so multiple slices in a zip don't collide)."""
    arr = np.zeros((4, 4), dtype=np.float32)
    d1 = _round_trip(arr)
    d2 = _round_trip(arr)
    assert d1.SOPInstanceUID != d2.SOPInstanceUID
    assert d1.SeriesInstanceUID != d2.SeriesInstanceUID
    assert d1.StudyInstanceUID != d2.StudyInstanceUID


def test_shared_study_uid_when_passed():
    """Passing a study_instance_uid groups multiple datasets under one
    DICOM study — the bundled phantom + recon in make_results_zip rely
    on this."""
    arr = np.zeros((4, 4), dtype=np.float32)
    from pydicom.uid import generate_uid
    su = generate_uid()
    d1 = _round_trip(arr, study_instance_uid=su)
    d2 = _round_trip(arr, study_instance_uid=su)
    assert d1.StudyInstanceUID == d2.StudyInstanceUID == su
    # Series and SOP UIDs must still differ — they are different images.
    assert d1.SeriesInstanceUID != d2.SeriesInstanceUID
    assert d1.SOPInstanceUID != d2.SOPInstanceUID


def test_rejects_non_2d_input():
    arr = np.zeros((4, 4, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="2-D"):
        array_to_dicom(arr, voxel_size_mm=(0.5, 0.5))
