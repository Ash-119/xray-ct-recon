"""Tests for ``src.fbp_2d``.

Centred on rebinning / FBP correctness for fan-beam 2D. The history of
this module includes a sign error on γ in the rebinning formula that
**passed** disk and centered-ball tests (those are rotation-invariant
or rotation-equivariant, so any β formula that picks a valid fan ray
at the same t gives the right value), but **failed** on asymmetric
phantoms. The regression test below uses an analytic 2-disk
asymmetric phantom so this class of bug cannot pass silently again.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.fbp_2d import (
    _resolve_parallel_grid,
    fbp_2d,
    filter_parallel_sinogram,
    parallel_back_project,
    rebin_fan_to_parallel,
)
from src.multi_angle_geometry import MultiAngleFanBeam2D
from src.sinogram import generate_sinogram_2d


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _disk_phantom(N=256, R=80, mu=0.2):
    """Centred uniform disk; analytic parallel sino is mu * chord_cm."""
    y_idx, x_idx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    yc, xc = (N - 1) / 2, (N - 1) / 2
    mask = (y_idx - yc) ** 2 + (x_idx - xc) ** 2 <= R ** 2
    return np.where(mask, mu, 0.0).astype(np.float32)


def _two_disk_asymmetric(N=256):
    """Two off-centre disks at different (y, x); built in OUR convention
    (``meshgrid(..., indexing='ij')`` so ``arr[i, j]`` is at (y=i, x=j))."""
    y_idx, x_idx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    yc_img, xc_img = (N - 1) / 2, (N - 1) / 2
    y_w = y_idx - yc_img
    x_w = x_idx - xc_img
    disks = [(+40.0, +30.0, 20.0, 0.2),
             (-30.0, -50.0, 15.0, 0.3)]
    mu = np.zeros((N, N), dtype=np.float32)
    for (yc, xc, R, mu_v) in disks:
        mu[(y_w - yc) ** 2 + (x_w - xc) ** 2 <= R ** 2] = mu_v
    return mu, disks


def _analytic_parallel_sino_two_disks(disks, par_angles, t_coords):
    """Analytic parallel sinogram for sum of uniform disks in OUR
    convention: t = x cos θ + y sin θ (so a disk centred at (yc, xc)
    has its sinogram centred at t = xc cos θ + yc sin θ)."""
    V, N_par = par_angles.shape[0], t_coords.shape[0]
    p = np.zeros((V, N_par), dtype=np.float32)
    for i, theta in enumerate(par_angles):
        c, s = np.cos(theta), np.sin(theta)
        for (yc, xc, R, mu_v) in disks:
            d_c = xc * c + yc * s
            delta = t_coords - d_c
            in_disk = np.abs(delta) <= R
            ch = np.zeros_like(delta)
            ch[in_disk] = 2.0 * np.sqrt(R ** 2 - delta[in_disk] ** 2)
            p[i] += mu_v * ch * 0.1   # cm-domain
    return p


# ---------------------------------------------------------------------------
# Rebinning: analytic ground-truth (catches the γ-sign rebinning bug)
# ---------------------------------------------------------------------------

def test_rebin_against_analytic_asymmetric_phantom():
    """REGRESSION: a sign error on γ in the rebin β formula still
    reconstructs symmetric phantoms correctly because they are rotation-
    invariant, but fails on asymmetric phantoms with large RMS at off-
    centre t. This test uses a 2-disk asymmetric phantom whose parallel
    sinogram has a closed form, and asserts the rebinned sino agrees
    to within a few percent of the analytic ground truth.

    The pre-fix code (β = θ - π/2 - γ) failed this with rel rms ~31 %;
    the fixed code (β = θ - π/2 + γ) achieves ~2 %.
    """
    mu, disks = _two_disk_asymmetric(N=256)
    g = MultiAngleFanBeam2D(
        volume_shape_2d=mu.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=512, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    fan_sino = generate_sinogram_2d(mu_volume=mu, geometry=g, backend="pytorch")
    par_t, par_angles, par_pitch = rebin_fan_to_parallel(fan_sino, g)
    par_mine = par_t.cpu().numpy()

    N_par = par_mine.shape[1]
    t_coords = (np.arange(N_par) - (N_par - 1) / 2.0) * par_pitch
    analytic = _analytic_parallel_sino_two_disks(disks, par_angles, t_coords)

    rel_rms = (
        float(np.sqrt(((par_mine - analytic) ** 2).mean()))
        / float(np.sqrt((analytic ** 2).mean()))
    )
    # 5 % gives headroom over the observed 2.1 %; if it ever creeps above
    # 5 %, something has regressed in either rebinning or forward.
    assert rel_rms < 0.05, (
        f"rebin vs analytic 2-disk asymmetric: rel rms = {rel_rms:.4f} "
        f"(threshold 0.05). The pre-fix code (β = θ - π/2 - γ) gave "
        f"~0.31 here, so a failure suggests the rebinning γ sign has "
        f"regressed or the forward projector has changed."
    )


# ---------------------------------------------------------------------------
# Filter shape + sanity
# ---------------------------------------------------------------------------

def test_filter_ramp_shape_at_dc():
    """The frequency-domain Ram-Lak filter must have value 0 at DC and
    a positive monotonic ramp away from DC (reference doc gotcha #5:
    DC = 0 is what makes FBP unbiased to the per-projection mean)."""
    import torch
    from src.fbp_2d import _make_filter
    n_pad = 256
    H = _make_filter(n_pad, "ram-lak", device="cpu", dtype=torch.float32)
    # DC bin is bin 0 in fftfreq ordering.
    assert H[0].item() == 0.0
    # The first half (positive freqs) should be monotonically increasing.
    half = H[: n_pad // 2 + 1].cpu().numpy()
    assert np.all(np.diff(half) > 0), "Ram-Lak ramp not monotonic on positive freqs"


# ---------------------------------------------------------------------------
# Disk reconstruction (regression on symmetric case)
# ---------------------------------------------------------------------------

def test_fbp_disk_psnr():
    """Centred uniform disk should reconstruct cleanly under Ram-Lak FBP.
    Centre value within 5 % of the true mu; PSNR above 20 dB."""
    from skimage.metrics import structural_similarity   # noqa: F401 (sanity)
    mu = _disk_phantom(N=256, R=80, mu=0.2)
    g = MultiAngleFanBeam2D(
        volume_shape_2d=mu.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=512, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    p = generate_sinogram_2d(mu_volume=mu, geometry=g, backend="pytorch")
    recon = fbp_2d(p, g, output_shape=mu.shape, output_voxel_size_mm=1.0,
                    filter="ram-lak")

    N = mu.shape[0]
    centre = float(recon[N // 2 - 3:N // 2 + 3, N // 2 - 3:N // 2 + 3].mean())
    assert abs(centre - 0.2) / 0.2 < 0.05, (
        f"disk centre recon = {centre:.4f}, expected 0.2 within 5 %"
    )
    mse = float(((recon - mu) ** 2).mean())
    psnr = 20.0 * np.log10(mu.max() / np.sqrt(max(mse, 1e-30)))
    assert psnr > 20.0, f"disk PSNR = {psnr:.2f} dB, expected > 20 dB"


# ---------------------------------------------------------------------------
# Asymmetric ball position test (catches mirror/rotation in pipeline)
# ---------------------------------------------------------------------------

def test_fbp_asymmetric_ball_position():
    """A bright ball planted in the upper-right of the phantom must
    reconstruct in the upper-right of the recon. Pre-rebinning-fix this
    passed (only the central ray matters for a single point), but the
    test is kept here as a fast direction-only sanity check that runs
    even if the more demanding analytic-asymmetric test is skipped."""
    N = 256
    y_idx, x_idx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    yc, xc = (N - 1) / 2, (N - 1) / 2
    mu = np.where((y_idx - yc) ** 2 + (x_idx - xc) ** 2 <= 80 ** 2,
                   0.18, 0.0).astype(np.float32)
    ball_yc, ball_xc = yc + 50.0, xc + 60.0   # upper-right in our convention
    mu[((y_idx - ball_yc) ** 2 + (x_idx - ball_xc) ** 2) <= 15 ** 2] = 0.40

    g = MultiAngleFanBeam2D(
        volume_shape_2d=mu.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=512, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    p = generate_sinogram_2d(mu_volume=mu, geometry=g, backend="pytorch")
    recon = fbp_2d(p, g, output_shape=mu.shape, output_voxel_size_mm=1.0,
                    filter="hamming")

    # Centre-of-mass of the bright (above-bone-rim) region inside the
    # supporting disk. Argmax-on-recon is fragile because FBP leaves
    # sub-pixel noise inside flat regions, so the brightest single pixel
    # can wander a few voxels off the geometric centre even when the
    # disk-shaped bright region is correctly positioned. Centre-of-mass
    # over a small window around the planted location is robust.
    bright_thr = 0.30                       # well above brain (0.18) and bone (lower than 0.40)
    bright = (recon > bright_thr) & (
        (y_idx - ball_yc) ** 2 + (x_idx - ball_xc) ** 2 < (25) ** 2
    )
    assert bright.sum() > 50, (
        f"could not find planted ball (only {int(bright.sum())} bright pixels)"
    )
    com_y = float((recon[bright] * y_idx[bright]).sum() / recon[bright].sum())
    com_x = float((recon[bright] * x_idx[bright]).sum() / recon[bright].sum())
    # Centre-of-mass should sit very near the geometric centre of the ball.
    assert abs(com_y - ball_yc) < 3, (
        f"ball y centre-of-mass = {com_y:.2f}, target = {ball_yc:.2f}"
    )
    assert abs(com_x - ball_xc) < 3, (
        f"ball x centre-of-mass = {com_x:.2f}, target = {ball_xc:.2f}"
    )
