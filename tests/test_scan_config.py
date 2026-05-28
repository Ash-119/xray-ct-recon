"""Tests for ``src.scan_config.suggest_cone_beam_geometry``.

Five tests guarding the auto-configuration:

1. ``test_digimouse_axial_not_truncated`` — the regression that
   motivated this module: Digimouse y-extent (99.2 mm) must fit in
   detector rows with margin, and rotation_axis='y' must correctly
   pick y as the axial axis.
2. ``test_clinical_preset_and_coverage`` — synthetic clinical volume
   uses the clinical SAD/SDD preset and covers both axial extent and
   transaxial diagonal at the chosen magnification.
3. ``test_detector_dims_are_positive_even`` — defensive: detector
   pixel counts must be positive even integers and n_views > 0.
4. ``test_magnification_matches_preset`` — M on the returned geometry
   equals SDD/SAD from the preset.
5. ``test_nyquist_lower_bound_on_n_views`` — n_views satisfies the
   Nyquist bound pi/2 * detector_cols.
6. ``test_rotation_axis_y_uses_y_extent`` — switching rotation_axis
   from 'z' to 'y' on the same volume picks Ny*vy as axial and
   therefore changes which detector dimension grows.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.multi_angle_geometry import MultiAngleConeBeam3D
from src.scan_config import suggest_cone_beam_geometry


# ---------------------------------------------------------------------------
# 1) Digimouse axial coverage (regression for head-tail truncation)
# ---------------------------------------------------------------------------

def test_digimouse_axial_not_truncated():
    shape = (208, 992, 380)
    voxel = 0.1
    g = suggest_cone_beam_geometry(
        volume_shape=shape, voxel_size_mm=voxel,
        scanner_type="preclinical", rotation_axis="y",
        verbose=False,
    )
    assert isinstance(g, MultiAngleConeBeam3D)
    assert g.rotation_axis == "y"
    M = g.source_to_detector_mm / g.source_to_isocenter_mm
    H_axial = 992 * 0.1                       # mm; Digimouse long axis
    margin = 1.15
    needed_at_det = H_axial * M * margin
    detector_axial_mm = g.detector_shape[0] * g.detector_pixel_size_mm
    assert detector_axial_mm >= needed_at_det, (
        f"Digimouse axial coverage {detector_axial_mm:.2f} mm "
        f"< required {needed_at_det:.2f} mm — head/tail will truncate"
    )


# ---------------------------------------------------------------------------
# 2) Clinical preset + coverage
# ---------------------------------------------------------------------------

def test_clinical_preset_and_coverage():
    shape = (400, 512, 512)                    # 400 axial slices, 512x512 in-plane
    voxel = 1.0
    g = suggest_cone_beam_geometry(
        volume_shape=shape, voxel_size_mm=voxel,
        scanner_type="clinical", rotation_axis="z",
        verbose=False,
    )
    assert g.source_to_isocenter_mm == pytest.approx(600.0)
    assert g.source_to_detector_mm == pytest.approx(1000.0)
    M = g.source_to_detector_mm / g.source_to_isocenter_mm
    assert M == pytest.approx(5.0 / 3.0)

    margin = 1.15
    needed_axial_mm = 400.0 * M * margin
    assert g.detector_shape[0] * g.detector_pixel_size_mm >= needed_axial_mm

    W_diag = math.sqrt(512.0 ** 2 + 512.0 ** 2)
    needed_trans_mm = W_diag * M * margin
    assert g.detector_shape[1] * g.detector_pixel_size_mm >= needed_trans_mm


# ---------------------------------------------------------------------------
# 3) Detector dims positive even; n_views positive
# ---------------------------------------------------------------------------

def test_detector_dims_are_positive_even():
    g = suggest_cone_beam_geometry(
        volume_shape=(64, 64, 64), voxel_size_mm=1.0,
        scanner_type="preclinical", rotation_axis="z",
        verbose=False,
    )
    rows, cols = g.detector_shape
    assert rows > 0 and rows % 2 == 0, f"rows={rows} not positive even"
    assert cols > 0 and cols % 2 == 0, f"cols={cols} not positive even"
    assert g.n_views > 0


# ---------------------------------------------------------------------------
# 4) Magnification matches preset
# ---------------------------------------------------------------------------

def test_magnification_matches_preset():
    g = suggest_cone_beam_geometry(
        volume_shape=(100, 200, 200), voxel_size_mm=0.5,
        scanner_type="preclinical", rotation_axis="z",
        verbose=False,
    )
    assert g.source_to_isocenter_mm == pytest.approx(200.0)
    assert g.source_to_detector_mm == pytest.approx(400.0)
    M = g.source_to_detector_mm / g.source_to_isocenter_mm
    assert M == pytest.approx(2.0)


# ---------------------------------------------------------------------------
# 5) Nyquist lower bound on n_views
# ---------------------------------------------------------------------------

def test_nyquist_lower_bound_on_n_views():
    g = suggest_cone_beam_geometry(
        volume_shape=(64, 256, 256), voxel_size_mm=0.5,
        scanner_type="clinical", rotation_axis="z",
        verbose=False,
    )
    nyq = math.ceil(math.pi / 2.0 * g.detector_shape[1])
    assert g.n_views >= nyq, (
        f"n_views={g.n_views} below Nyquist bound {nyq} = "
        f"ceil(pi/2 * det_cols={g.detector_shape[1]})"
    )


# ---------------------------------------------------------------------------
# 6) rotation_axis='y' uses Ny*vy as axial
# ---------------------------------------------------------------------------

def test_rotation_axis_y_uses_y_extent():
    """A volume with Ny >> Nz should yield much bigger detector rows
    under rotation_axis='y' (axial=y) than under rotation_axis='z'
    (axial=z)."""
    shape = (50, 500, 100)                       # Ny dominates
    voxel = 0.2
    g_y = suggest_cone_beam_geometry(
        volume_shape=shape, voxel_size_mm=voxel,
        scanner_type="preclinical", rotation_axis="y", verbose=False,
    )
    g_z = suggest_cone_beam_geometry(
        volume_shape=shape, voxel_size_mm=voxel,
        scanner_type="preclinical", rotation_axis="z", verbose=False,
    )
    # axial-y: 500*0.2 = 100 mm; axial-z: 50*0.2 = 10 mm. The 'y' case
    # should need *much* more axial detector to cover the long axis.
    assert g_y.detector_shape[0] > g_z.detector_shape[0] * 3


# ---------------------------------------------------------------------------
# Sanity: invalid inputs raise
# ---------------------------------------------------------------------------

def test_invalid_scanner_type_raises():
    with pytest.raises(ValueError, match="scanner_type"):
        suggest_cone_beam_geometry(
            volume_shape=(32, 32, 32), voxel_size_mm=1.0,
            scanner_type="cosmic", verbose=False,
        )


def test_invalid_rotation_axis_raises():
    with pytest.raises(ValueError, match="rotation_axis"):
        suggest_cone_beam_geometry(
            volume_shape=(32, 32, 32), voxel_size_mm=1.0,
            rotation_axis="x", verbose=False,
        )


def test_margin_must_exceed_one():
    with pytest.raises(ValueError, match="coverage_margin"):
        suggest_cone_beam_geometry(
            volume_shape=(32, 32, 32), voxel_size_mm=1.0,
            coverage_margin=1.0, verbose=False,
        )
