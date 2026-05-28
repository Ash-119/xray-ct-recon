"""Tests for ``src.metrics``."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.metrics import cnr, fwhm_line_profile, psnr, ssim


# ---------------------------------------------------------------------------
# PSNR
# ---------------------------------------------------------------------------

def test_psnr_identity_returns_inf():
    img = np.random.default_rng(0).random((32, 32)).astype(np.float32)
    assert math.isinf(psnr(img, img))


def test_psnr_finite_for_noisy_input():
    rng = np.random.default_rng(1)
    gt = np.full((32, 32), 0.2, dtype=np.float32)
    noisy = gt + rng.normal(0.0, 0.02, size=gt.shape).astype(np.float32)
    p = psnr(noisy, gt)
    assert math.isfinite(p)
    assert 15.0 < p < 35.0    # noise σ = 0.02 on 0.2 range gives ~20-25 dB


def test_psnr_uses_explicit_data_range():
    gt = np.zeros((16, 16), dtype=np.float32)
    rec = gt.copy(); rec[0, 0] = 1.0
    # MSE = 1/256, sqrt = 1/16. PSNR vs data_range=2 = 20 log10(2 * 16) = 30.10
    p = psnr(rec, gt, data_range=2.0)
    assert p == pytest.approx(30.103, abs=1e-2)


def test_psnr_shape_mismatch_raises():
    with pytest.raises(ValueError):
        psnr(np.zeros((4, 4)), np.zeros((4, 5)))


# ---------------------------------------------------------------------------
# SSIM
# ---------------------------------------------------------------------------

def test_ssim_identity_is_one():
    img = np.random.default_rng(0).random((64, 64)).astype(np.float32)
    s = ssim(img, img)
    assert s == pytest.approx(1.0, abs=1e-6)


def test_ssim_drops_under_noise_but_stays_positive():
    rng = np.random.default_rng(2)
    gt = np.zeros((64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    gt[((yy - 32) ** 2 + (xx - 32) ** 2) <= 12 ** 2] = 0.3
    noisy = gt + rng.normal(0.0, 0.05, size=gt.shape).astype(np.float32)
    s = ssim(noisy, gt)
    assert 0.0 < s < 1.0


# ---------------------------------------------------------------------------
# CNR
# ---------------------------------------------------------------------------

def test_cnr_known_contrast():
    """Signal at 0.5 ± noise σ vs background at 0.0 ± same σ:
    CNR ≈ 0.5 / σ = 0.5 / 0.05 = 10.
    """
    rng = np.random.default_rng(3)
    img = np.zeros((64, 64), dtype=np.float32)
    sig_mask = np.zeros_like(img, dtype=bool)
    bg_mask  = np.zeros_like(img, dtype=bool)
    sig_mask[16:32, 16:32] = True
    bg_mask[40:56, 40:56] = True
    img[sig_mask] = 0.5
    img += rng.normal(0.0, 0.05, size=img.shape).astype(np.float32)
    c = cnr(img, sig_mask, bg_mask)
    # σ noise is the only thing in the background; mean(signal) - mean(bg) ≈ 0.5.
    assert 6.0 < c < 14.0, f"CNR {c:.2f} not in expected band 6-14 for σ=0.05"


def test_cnr_zero_std_returns_inf():
    img = np.zeros((8, 8), dtype=np.float32)
    img[:4] = 0.2
    sig_mask = np.zeros_like(img, dtype=bool); sig_mask[:4] = True
    bg_mask  = np.zeros_like(img, dtype=bool); bg_mask[4:] = True
    assert math.isinf(cnr(img, sig_mask, bg_mask))


# ---------------------------------------------------------------------------
# FWHM along line profile
# ---------------------------------------------------------------------------

def test_fwhm_gaussian_recovered_within_5pct():
    """1-D Gaussian with σ = 4 px → analytic FWHM = 2·sqrt(2·ln 2)·σ
    ≈ 9.42 px. We embed the Gaussian on a 2-D row at y = 32,
    sample the row horizontally, and check the measured FWHM
    matches the analytic value within 5 %.
    """
    sigma = 4.0
    fwhm_true = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma   # ≈ 9.4205
    img = np.zeros((64, 128), dtype=np.float32)
    xs = np.arange(128, dtype=np.float64)
    img[32, :] = np.exp(-((xs - 64.0) ** 2) / (2.0 * sigma ** 2))

    fwhm_px = fwhm_line_profile(img, p_start=(32.0, 0.0), p_end=(32.0, 127.0),
                                 n_samples=512, step_mm=1.0, baseline="edges")
    assert abs(fwhm_px - fwhm_true) / fwhm_true < 0.05, (
        f"FWHM = {fwhm_px:.3f}, expected {fwhm_true:.3f} within 5 %"
    )


def test_fwhm_step_mm_scales_output():
    """Same Gaussian, but ``step_mm = 0.25`` → FWHM should drop 4×."""
    sigma = 4.0
    fwhm_true_px = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma
    img = np.zeros((64, 128), dtype=np.float32)
    xs = np.arange(128, dtype=np.float64)
    img[32, :] = np.exp(-((xs - 64.0) ** 2) / (2.0 * sigma ** 2))
    fwhm_mm = fwhm_line_profile(
        img, p_start=(32.0, 0.0), p_end=(32.0, 127.0),
        n_samples=512, step_mm=0.25, baseline="edges",
    )
    assert abs(fwhm_mm - fwhm_true_px * 0.25) / (fwhm_true_px * 0.25) < 0.05


def test_fwhm_no_peak_returns_nan():
    """Flat profile → no half-max crossing → NaN."""
    img = np.full((32, 32), 0.5, dtype=np.float32)
    f = fwhm_line_profile(img, p_start=(16.0, 0.0), p_end=(16.0, 31.0))
    assert math.isnan(f)
