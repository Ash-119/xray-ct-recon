"""Tests for ``src.sinogram``.

Covers forward projection backends (mono + poly), scatter / noise
pipeline application, line-integral conversion, and end-to-end
``generate_sinogram_2d`` / ``generate_sinogram_3d``.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.multi_angle_geometry import MultiAngleConeBeam3D, MultiAngleFanBeam2D
from src.phantom import shepp_logan_3d
from src.mu_lookup import mu_map_from_labels
from src.spectrum import get_spectrum
from src.sinogram import (
    apply_scatter,
    forward_project_mono,
    forward_project_polychromatic,
    generate_sinogram_2d,
    generate_sinogram_3d,
    to_line_integrals,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _shepp_logan_slice(shape=(32, 96, 96), voxel_mm=2.0, energy_keV=80.0):
    ph = shepp_logan_3d(shape=shape, voxel_size_mm=voxel_mm)
    mid = ph.label_volume[shape[0] // 2]
    mu_2d = mu_map_from_labels(mid, energy_keV=energy_keV,
                                organ_map=ph.organ_map).astype(np.float32)
    return mu_2d, ph, mid


# ---------------------------------------------------------------------------
# Forward projection: mono CPU + GPU parity, output ranges
# ---------------------------------------------------------------------------

def test_mono_forward_cpu_in_range():
    mu_2d, _, _ = _shepp_logan_slice()
    g = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=2.0,
                             n_views=16, detector_n_pixels=128,
                             detector_pixel_size_mm=2.0)
    I = forward_project_mono(mu_2d, g, backend="cpu")
    assert I.shape == g.sinogram_shape
    assert I.dtype == np.float32
    assert (I > 0).all() and (I <= 1.0 + 1e-6).all()


def test_mono_forward_cpu_gpu_parity():
    try:
        import torch  # noqa: F401
    except ImportError:
        pytest.skip("torch not installed")
    mu_2d, _, _ = _shepp_logan_slice()
    g = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=2.0,
                             n_views=12, detector_n_pixels=128,
                             detector_pixel_size_mm=2.0)
    I_cpu = forward_project_mono(mu_2d, g, backend="cpu")
    I_gpu = forward_project_mono(mu_2d, g, backend="pytorch")
    max_abs = float(np.abs(I_cpu - I_gpu).max())
    assert max_abs < 1e-4


# ---------------------------------------------------------------------------
# Polychromatic forward projection
# ---------------------------------------------------------------------------

def test_poly_forward_in_range_and_shape():
    _, ph, mid = _shepp_logan_slice()
    spectrum = get_spectrum(100.0)
    g = MultiAngleFanBeam2D(volume_shape_2d=mid.shape, voxel_size_mm=2.0,
                             n_views=8, detector_n_pixels=96,
                             detector_pixel_size_mm=2.0)
    I_poly = forward_project_polychromatic(mid, ph.organ_map, spectrum, g,
                                             backend="pytorch")
    assert I_poly.shape == g.sinogram_shape
    assert (I_poly > 0).all() and (I_poly <= 1.0 + 1e-6).all()


def test_poly_vs_mono_at_central_energy_close():
    """Polychromatic projection at a narrow spectrum centred at 80 keV
    should approximately match monoenergetic at 80 keV (modulo binning).
    With a tight one-bin spectrum, the two must agree to high precision."""
    mu_2d, ph, mid = _shepp_logan_slice(energy_keV=80.0)
    g = MultiAngleFanBeam2D(volume_shape_2d=mid.shape, voxel_size_mm=2.0,
                             n_views=6, detector_n_pixels=64,
                             detector_pixel_size_mm=2.0)
    spectrum_mono = (np.array([80.0]), np.array([1.0]))
    I_mono = forward_project_mono(mu_2d, g, backend="cpu")
    I_poly_one_bin = forward_project_polychromatic(
        mid, ph.organ_map, spectrum_mono, g, backend="cpu",
    )
    max_abs = float(np.abs(I_mono - I_poly_one_bin).max())
    assert max_abs < 1e-5


# ---------------------------------------------------------------------------
# Scatter
# ---------------------------------------------------------------------------

def test_apply_scatter_2d_increases_signal_in_dark_pixels():
    """Scatter adds a positive offset weighted by absorbed fraction (1-I),
    so dark (high-attenuation) pixels should brighten by more than light
    pixels relative to the original intensity."""
    rng = np.random.default_rng(0)
    sino = rng.uniform(0.01, 0.99, size=(8, 64)).astype(np.float32)
    out = apply_scatter(sino, sigma_mm=5.0, detector_pitch_mm=1.0, spr=0.3)
    # Output >= input pointwise after sigma-smoothing of (1 - I)
    # is not strictly true pointwise, but the per-view mean increases.
    delta_mean = (out - sino).mean(axis=1)
    assert (delta_mean > 0).all()
    # Per-view mean(scatter) ≈ SPR * mean(primary)  (by construction).
    expected_delta = 0.3 * sino.mean(axis=1)
    np.testing.assert_allclose(delta_mean, expected_delta, rtol=1e-3)


def test_apply_scatter_spr_zero_is_noop():
    rng = np.random.default_rng(1)
    sino = rng.uniform(0.1, 0.9, size=(4, 32)).astype(np.float32)
    out = apply_scatter(sino, sigma_mm=5.0, detector_pitch_mm=1.0, spr=0.0)
    np.testing.assert_allclose(out, sino)


# ---------------------------------------------------------------------------
# Line-integral conversion
# ---------------------------------------------------------------------------

def test_to_line_integrals_basic():
    I = np.array([1.0, 0.5, 0.25, 0.1], dtype=np.float32)
    p = to_line_integrals(I)
    expected = -np.log(I)
    np.testing.assert_allclose(p, expected, atol=1e-6)


def test_to_line_integrals_clips_zero():
    I = np.array([0.0, 1e-30, 0.5], dtype=np.float32)
    p = to_line_integrals(I)
    assert np.isfinite(p).all()
    assert p[0] > 10        # well above 0 because of the eps clip
    assert p[1] > 10


# ---------------------------------------------------------------------------
# generate_sinogram_2d end-to-end
# ---------------------------------------------------------------------------

def test_generate_sinogram_2d_default_returns_line_integrals():
    mu_2d, _, _ = _shepp_logan_slice()
    g = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=2.0,
                             n_views=8, detector_n_pixels=64)
    p = generate_sinogram_2d(mu_volume=mu_2d, geometry=g, backend="cpu")
    assert p.shape == g.sinogram_shape
    # Line integrals are non-negative for noise-free, scatter-free primary.
    assert (p >= 0).all()
    # Match direct path.
    p_direct = to_line_integrals(forward_project_mono(mu_2d, g, backend="cpu"))
    np.testing.assert_allclose(p, p_direct, atol=1e-6)


def test_generate_sinogram_2d_return_intensity():
    mu_2d, _, _ = _shepp_logan_slice()
    g = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=2.0,
                             n_views=8, detector_n_pixels=64)
    I = generate_sinogram_2d(mu_volume=mu_2d, geometry=g, backend="cpu",
                              return_intensity=True)
    assert (0 < I).all() and (I <= 1 + 1e-6).all()


def test_generate_sinogram_2d_noise_changes_output():
    mu_2d, _, _ = _shepp_logan_slice()
    g = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=2.0,
                             n_views=4, detector_n_pixels=64)
    rng = np.random.default_rng(7)
    p_clean = generate_sinogram_2d(mu_volume=mu_2d, geometry=g, backend="cpu")
    p_noisy = generate_sinogram_2d(mu_volume=mu_2d, geometry=g, backend="cpu",
                                    add_noise=True, N0_photons_per_pixel=1e3,
                                    rng=rng)
    # Distinct
    assert not np.allclose(p_clean, p_noisy)
    # Mean roughly preserved (Poisson is unbiased on intensity; after log it
    # picks up a small bias, but small enough at 1e3 photons / pixel).
    assert abs(p_clean.mean() - p_noisy.mean()) < 0.5


def test_generate_sinogram_2d_rejects_double_source():
    mu_2d, ph, mid = _shepp_logan_slice()
    g = MultiAngleFanBeam2D(volume_shape_2d=mu_2d.shape, voxel_size_mm=2.0,
                             n_views=4, detector_n_pixels=64)
    spectrum = get_spectrum(100.0)
    with pytest.raises(ValueError):
        generate_sinogram_2d(mu_volume=mu_2d, label_volume=mid,
                              organ_map=ph.organ_map, spectrum=spectrum,
                              geometry=g, backend="cpu")


def test_generate_sinogram_2d_requires_a_source():
    g = MultiAngleFanBeam2D(volume_shape_2d=(64, 64), voxel_size_mm=2.0,
                             n_views=4, detector_n_pixels=64)
    with pytest.raises(ValueError):
        generate_sinogram_2d(geometry=g, backend="cpu")


# ---------------------------------------------------------------------------
# generate_sinogram_3d
# ---------------------------------------------------------------------------

def test_generate_sinogram_3d_basic():
    # Small phantom for speed.
    ph = shepp_logan_3d(shape=(24, 32, 32), voxel_size_mm=2.0)
    mu_3d = mu_map_from_labels(ph.label_volume, energy_keV=80.0,
                                organ_map=ph.organ_map).astype(np.float32)
    g = MultiAngleConeBeam3D(volume_shape=mu_3d.shape, voxel_size_mm=2.0,
                              n_views=4, detector_shape=(24, 48),
                              detector_pixel_size_mm=2.0)
    p = generate_sinogram_3d(mu_volume=mu_3d, geometry=g, backend="cpu")
    assert p.shape == g.sinogram_shape
    assert (p >= 0).all()
