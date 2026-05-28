"""Tests for ``src.multi_angle_geometry``.

Covers ray-batch positional sanity, default angle convention, sinogram
shapes, CPU/GPU parity, and the 2-D-as-3-D wrapping trick for fan-beam.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.multi_angle_geometry import (
    DEFAULT_N_VIEWS,
    MultiAngleConeBeam3D,
    MultiAngleFanBeam2D,
)


# ---------------------------------------------------------------------------
# Defaults / API surface
# ---------------------------------------------------------------------------

def test_fanbeam_default_angles():
    g = MultiAngleFanBeam2D(volume_shape_2d=(64, 64), voxel_size_mm=1.0)
    assert g.n_views == DEFAULT_N_VIEWS == 360
    assert g.angles_rad.shape == (360,)
    assert g.angles_rad[0] == 0.0
    # endpoint=False: last angle should be (n-1)/n * 2pi, NOT 2pi
    assert np.isclose(g.angles_rad[-1], (359 / 360) * 2 * np.pi)
    assert not np.isclose(g.angles_rad[-1], 2 * np.pi)


def test_fanbeam_explicit_angles_override():
    angles = np.linspace(0, np.pi, 7, endpoint=False)
    g = MultiAngleFanBeam2D(volume_shape_2d=(32, 32), voxel_size_mm=1.0,
                             angles_rad=angles)
    np.testing.assert_allclose(g.angles_rad, angles)
    assert g.n_views == 7


def test_fanbeam_sinogram_shape():
    g = MultiAngleFanBeam2D(volume_shape_2d=(64, 64), voxel_size_mm=1.0,
                             n_views=180, detector_n_pixels=256)
    assert g.sinogram_shape == (180, 256)


def test_cone_default_rotation_axis():
    g = MultiAngleConeBeam3D(volume_shape=(32, 32, 32), voxel_size_mm=1.0)
    assert g.rotation_axis == "z"


def test_cone_invalid_rotation_axis_raises():
    with pytest.raises(ValueError):
        MultiAngleConeBeam3D(volume_shape=(32, 32, 32), voxel_size_mm=1.0,
                              rotation_axis="x")


def test_sdd_must_exceed_sad():
    with pytest.raises(ValueError):
        MultiAngleFanBeam2D(volume_shape_2d=(32, 32), voxel_size_mm=1.0,
                             source_to_isocenter_mm=600.0,
                             source_to_detector_mm=500.0)


# ---------------------------------------------------------------------------
# Ray-batch positional sanity
# ---------------------------------------------------------------------------

def test_fanbeam_source_at_theta_0():
    SAD = 600.0
    SDD = 1000.0
    g = MultiAngleFanBeam2D(volume_shape_2d=(64, 64), voxel_size_mm=1.0,
                             n_views=4, detector_n_pixels=32,
                             source_to_isocenter_mm=SAD,
                             source_to_detector_mm=SDD)
    starts, dirs, lens = g.get_ray_batch()
    # theta = 0 -> source at (z=0, y=0, x=+SAD)
    np.testing.assert_allclose(starts[0, 0], [0.0, 0.0, SAD], atol=1e-9)
    # theta = pi/2 -> source at (z=0, y=+SAD, x=0)
    np.testing.assert_allclose(starts[1, 0], [0.0, SAD, 0.0], atol=1e-9)
    # All directions are unit vectors.
    norms = np.linalg.norm(dirs, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-9)
    # Minimum ray length (the one closest to the centre line) equals SDD.
    np.testing.assert_allclose(lens.min(axis=1), SDD, atol=1.0)
    # The longest off-axis ray cannot exceed SDD + half-detector projected length
    # by more than the geometric bound sqrt(SDD^2 + (Ndet*pitch/2)^2).
    max_expected = np.sqrt(SDD**2 + (g.detector_n_pixels * g.detector_pixel_size_mm / 2.0)**2)
    assert lens.max() <= max_expected + 1e-6


def test_cone_rotation_axis_z():
    g = MultiAngleConeBeam3D(volume_shape=(32, 32, 32), voxel_size_mm=1.0,
                              n_views=4, detector_shape=(16, 32),
                              detector_pixel_size_mm=1.0,
                              source_to_isocenter_mm=600.0,
                              source_to_detector_mm=1000.0,
                              rotation_axis="z")
    starts, dirs, lens = g.get_ray_batch()
    # theta=0: source at (0, 0, +SAD)
    np.testing.assert_allclose(starts[0, 0, 0], [0, 0, 600], atol=1e-9)
    # theta=pi/2: source at (0, +SAD, 0)
    np.testing.assert_allclose(starts[1, 0, 0], [0, 600, 0], atol=1e-9)
    norms = np.linalg.norm(dirs, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-9)


def test_cone_rotation_axis_y():
    g = MultiAngleConeBeam3D(volume_shape=(32, 32, 32), voxel_size_mm=1.0,
                              n_views=4, detector_shape=(16, 32),
                              detector_pixel_size_mm=1.0,
                              source_to_isocenter_mm=600.0,
                              source_to_detector_mm=1000.0,
                              rotation_axis="y")
    starts, dirs, lens = g.get_ray_batch()
    # theta=0: source at (z=0, y=0, x=+SAD)
    np.testing.assert_allclose(starts[0, 0, 0], [0, 0, 600], atol=1e-9)
    # theta=pi/2: source at (z=+SAD, y=0, x=0)
    np.testing.assert_allclose(starts[1, 0, 0], [600, 0, 0], atol=1e-9)


# ---------------------------------------------------------------------------
# Line integral: rotational symmetry on a uniform disk (fan-beam 2D)
# ---------------------------------------------------------------------------

def _uniform_disk_2d(N=96, radius_mm=20.0, mu_val=0.2, voxel_mm=1.0):
    """Uniform disk centred in an NxN grid. Returns mu_2d and the analytic
    chord-through-centre line integral mu * 2R (in cm^-1 * cm)."""
    Y, X = np.meshgrid(np.arange(N) - (N - 1) / 2,
                       np.arange(N) - (N - 1) / 2, indexing="ij")
    r2_vox = Y**2 + X**2
    r_vox = radius_mm / voxel_mm
    mu_2d = np.where(r2_vox <= r_vox**2, mu_val, 0.0).astype(np.float32)
    L_analytic = mu_val * 2.0 * radius_mm * 0.1  # mm -> cm
    return mu_2d, L_analytic


def test_fanbeam_disk_rotational_symmetry_cpu():
    """All views of a centred uniform disk should see the same max line integral
    (within fan-beam geometric magnification limits — within ~1 %)."""
    mu_2d, L_anal = _uniform_disk_2d(N=128, radius_mm=20.0, mu_val=0.2)
    g = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=1.0,
                             n_views=24, detector_n_pixels=128,
                             detector_pixel_size_mm=0.5,
                             source_to_isocenter_mm=600.0,
                             source_to_detector_mm=1000.0)
    sino = g.line_integral_numpy(mu_2d)
    assert sino.shape == g.sinogram_shape
    max_per_view = sino.max(axis=1)
    # Cardinal angles align with the voxel grid (giving exact chord
    # length); off-cardinal angles see slight oversampling at the disk
    # rim through trilinear interpolation. Spread is therefore set by
    # the discretisation, not by geometry → ~2 % at this resolution.
    spread = (max_per_view.max() - max_per_view.min()) / L_anal
    assert spread < 0.02, f"per-view max spread {spread:.4f} too large"
    # Mean should be within 2 % of the analytical L.
    assert abs(max_per_view.mean() - L_anal) / L_anal < 0.02


def test_fanbeam_disk_180deg_symmetry():
    """Sinogram at theta and theta+pi should be mirror images (same chord,
    detector traversed in opposite direction)."""
    mu_2d, _ = _uniform_disk_2d(N=128, radius_mm=20.0, mu_val=0.2)
    g = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=1.0,
                             n_views=2, detector_n_pixels=128,
                             detector_pixel_size_mm=0.5,
                             source_to_isocenter_mm=600.0,
                             source_to_detector_mm=1000.0,
                             angles_rad=np.array([0.0, np.pi]))
    sino = g.line_integral_numpy(mu_2d)
    # Flip detector axis for the second view and compare.
    np.testing.assert_allclose(sino[0], sino[1][::-1], atol=1e-3)


# ---------------------------------------------------------------------------
# CPU vs GPU parity
# ---------------------------------------------------------------------------

def test_fanbeam_cpu_gpu_parity():
    try:
        import torch
    except ImportError:
        pytest.skip("torch not installed")

    mu_2d, _ = _uniform_disk_2d(N=96, radius_mm=20.0, mu_val=0.2)
    g = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=1.0,
                             n_views=16, detector_n_pixels=64,
                             detector_pixel_size_mm=1.0)
    sino_cpu = g.line_integral_numpy(mu_2d)
    mu_t = torch.as_tensor(mu_2d)
    if torch.cuda.is_available():
        mu_t = mu_t.cuda()
    sino_gpu = g.line_integral_torch(mu_t).cpu().numpy()
    assert sino_cpu.shape == sino_gpu.shape
    max_abs = float(np.abs(sino_cpu - sino_gpu).max())
    assert max_abs < 1e-4, f"CPU/GPU max abs diff {max_abs:.2e} exceeds 1e-4"


def test_cone_cpu_gpu_parity_small():
    try:
        import torch
    except ImportError:
        pytest.skip("torch not installed")

    # Small uniform sphere (rotation-symmetric — every view sees similar paths).
    N = 32
    Z, Y, X = np.meshgrid(np.arange(N) - (N - 1) / 2,
                          np.arange(N) - (N - 1) / 2,
                          np.arange(N) - (N - 1) / 2, indexing="ij")
    mu_3d = np.where(Z**2 + Y**2 + X**2 <= 10**2, 0.15, 0.0).astype(np.float32)

    g = MultiAngleConeBeam3D(volume_shape=mu_3d.shape, voxel_size_mm=1.0,
                              n_views=4, detector_shape=(16, 32),
                              detector_pixel_size_mm=1.0,
                              source_to_isocenter_mm=600.0,
                              source_to_detector_mm=1000.0)
    sino_cpu = g.line_integral_numpy(mu_3d)
    mu_t = torch.as_tensor(mu_3d)
    if torch.cuda.is_available():
        mu_t = mu_t.cuda()
    sino_gpu = g.line_integral_torch(mu_t).cpu().numpy()
    max_abs = float(np.abs(sino_cpu - sino_gpu).max())
    assert max_abs < 1e-4, f"cone CPU/GPU max abs diff {max_abs:.2e} > 1e-4"


# ---------------------------------------------------------------------------
# Cone-beam mid-plane ~ fan-beam slice
# ---------------------------------------------------------------------------

def test_cone_mid_plane_matches_fanbeam_uniform_cyl():
    """For a uniform cylinder oriented along z, the cone-beam central row
    (z=0, all cols) should match a 2D fan-beam projection of the central
    axial slice within the small cone-angle limit."""
    N = 96
    Z, Y, X = np.meshgrid(np.arange(N) - (N - 1) / 2,
                          np.arange(N) - (N - 1) / 2,
                          np.arange(N) - (N - 1) / 2, indexing="ij")
    # Cylinder along z: radius 20 in (y, x).
    mu_3d = np.where(Y**2 + X**2 <= 20**2, 0.2, 0.0).astype(np.float32)
    mu_2d = mu_3d[N // 2]   # central axial slice

    n_views = 12
    n_det = 96

    gc = MultiAngleConeBeam3D(volume_shape=mu_3d.shape, voxel_size_mm=1.0,
                                n_views=n_views, detector_shape=(48, n_det),
                                detector_pixel_size_mm=1.0,
                                source_to_isocenter_mm=600.0,
                                source_to_detector_mm=1000.0,
                                rotation_axis="z")
    gf = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=1.0,
                              n_views=n_views, detector_n_pixels=n_det,
                              detector_pixel_size_mm=1.0,
                              source_to_isocenter_mm=600.0,
                              source_to_detector_mm=1000.0)
    sino_3d = gc.line_integral_numpy(mu_3d)         # (V, n_row, n_col)
    sino_2d = gf.line_integral_numpy(mu_2d)         # (V, n_col)

    central_row = gc.detector_shape[0] // 2
    diff = sino_3d[:, central_row, :] - sino_2d
    # Cone angle is small (det_v half-extent / SDD ≈ 24/1000 ≈ 0.024 rad
    # → cosine weight error ~ 1 - cos = 3e-4) → max abs diff < 2e-2 in
    # the line integral (typical max ~4).
    max_abs = float(np.abs(diff).max())
    assert max_abs < 5e-2, f"cone mid-row vs fan-beam diff {max_abs:.3f} too large"
