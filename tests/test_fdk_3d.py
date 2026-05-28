"""Tests for ``src.fdk_3d``.

Five tests guard the FDK pipeline against the classes of bug that the
2-D FBP work surfaced (pitch scaling, geometry sign errors, mirror /
rotation in back projection):

1. ``test_fdk_midplane_matches_2d_fbp`` — the central axial slice of a
   uniform-cylinder FDK recon must agree with the 2-D fan-beam FBP of
   the same slice. This catches the pitch-scaling class of bug
   (filtering at detector pitch rather than iso-plane pitch made the
   recon come out SAD/SDD × too weak; the central plane of FDK is
   geometrically a fan-beam slice so the two algorithms must agree
   there up to a small numerical residual).
2. ``test_fdk_sl_psnr_3d`` — modest 3-D Shepp-Logan-like phantom of
   centred ellipsoids. PSNR > 20 dB. Catches gross filter / weight
   errors that pass a uniform cylinder test by symmetry but fail on
   sharper feature edges.
3. ``test_fdk_asymmetric_ball_position`` — a bright ball planted off-
   centre in 3-D. The reconstructed bright-region centre-of-mass must
   land at the planted (z, y, x) coords within ~2 voxels. Catches
   mirror / rotation / axial-swap bugs in back projection.
4. ``test_fdk_cone_artefact_smooth`` — uniform cylinder. The mean recon
   value should be roughly flat across the central axial slab; we
   expect mild attenuation at large |z| from the cone artefact, but
   not catastrophic dropout. Catches the regression where FDK fully
   breaks off-axis.
5. ``test_fdk_cpu_vs_gpu_parity`` — small CPU and CUDA runs of the
   same problem must agree to within ~1e-3 max abs. Catches device-
   specific numeric divergence (e.g. dtype mismatch, non-deterministic
   gather order, accidental float64 on one path).
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.fbp_2d import fbp_2d
from src.fdk_3d import fdk_3d
from src.multi_angle_geometry import MultiAngleConeBeam3D, MultiAngleFanBeam2D
from src.sinogram import generate_sinogram_2d, generate_sinogram_3d


_HAVE_CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _uniform_cylinder(N: int = 64, R: float = 20.0,
                      half_height: float = 22.0, mu: float = 0.2):
    """Uniform-mu cylinder along z, centred in (Nz=Ny=Nx=N) volume."""
    z, y, x = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    zc = yc = xc = (N - 1) / 2.0
    mask = (((y - yc) ** 2 + (x - xc) ** 2) <= R ** 2) & (np.abs(z - zc) <= half_height)
    return np.where(mask, mu, 0.0).astype(np.float32)


def _sl_like_3d(N: int = 64):
    """Three centred ellipsoids of decreasing size & contrast. Crude
    Shepp-Logan stand-in for 3-D; cheap and avoids needing a tomopy /
    skimage 3-D SL phantom."""
    z, y, x = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    zc = yc = xc = (N - 1) / 2.0
    az, ay, ax = z - zc, y - yc, x - xc
    mu = np.zeros((N, N, N), dtype=np.float32)
    # Big head ellipsoid.
    mu[(az / 28) ** 2 + (ay / 22) ** 2 + (ax / 24) ** 2 <= 1] = 0.20
    # Brain inset.
    mu[(az / 22) ** 2 + (ay / 17) ** 2 + (ax / 19) ** 2 <= 1] = 0.18
    # Small bright lesion off-centre.
    mu[((az + 0) / 6) ** 2 + ((ay - 6) / 6) ** 2 + ((ax + 8) / 6) ** 2 <= 1] = 0.35
    return mu


def _make_cone_geometry(N: int, n_views: int = 90, det_n: int = 96):
    return MultiAngleConeBeam3D(
        volume_shape=(N, N, N), voxel_size_mm=1.0,
        n_views=n_views, detector_shape=(det_n, det_n),
        detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=900.0,
        rotation_axis="z",
    )


# ---------------------------------------------------------------------------
# 1) Mid-plane FDK ≈ 2-D FBP of same slice
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="3-D forward projection is too slow on CPU")
def test_fdk_midplane_matches_2d_fbp():
    """Central plane (z=0) of a uniform-cylinder FDK recon must agree
    with the 2-D fan-beam FBP of the same axial slice.

    REGRESSION: filtering at the wrong pitch (detector_pitch instead of
    iso-plane equivalent detector_pitch × SAD/SDD) makes the FDK recon
    come out scaled by SAD/SDD vs the 2-D FBP, e.g. ratio 0.65 for
    SAD=600, SDD=900. This test fails fast on that class of bug.
    """
    torch.cuda.empty_cache()
    N = 64
    mu = _uniform_cylinder(N=N, R=18.0, half_height=20.0, mu=0.2)
    mid = N // 2

    # 3-D FDK.
    g3 = _make_cone_geometry(N=N, n_views=90, det_n=96)
    sino3 = generate_sinogram_3d(mu_volume=mu, geometry=g3,
                                  backend="pytorch", view_chunk=20)
    recon3 = fdk_3d(sino3, g3, output_shape=(N, N, N),
                    output_voxel_size_mm=1.0, filter="ram-lak")
    slice3d = recon3[mid]                                        # (Ny, Nx)

    # 2-D fan-beam FBP of the same axial slice.
    g2 = MultiAngleFanBeam2D(
        volume_shape_2d=(N, N), voxel_size_mm=1.0,
        n_views=90, detector_n_pixels=96, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=900.0,
    )
    sino2 = generate_sinogram_2d(mu_volume=mu[mid], geometry=g2,
                                  backend="pytorch")
    recon2 = fbp_2d(sino2, g2, output_shape=(N, N),
                    output_voxel_size_mm=1.0, filter="ram-lak")

    # Compare centre patches: both should ≈ 0.2 (phantom mu).
    c3 = float(slice3d[N//2-3:N//2+3, N//2-3:N//2+3].mean())
    c2 = float(recon2[N//2-3:N//2+3, N//2-3:N//2+3].mean())
    assert abs(c3 - 0.2) / 0.2 < 0.05, (
        f"FDK mid-plane centre = {c3:.4f}, expected ≈ 0.2 within 5%. "
        f"(2-D FBP gives {c2:.4f}.) Pitch scaling bug?"
    )
    # Pixel-wise relative RMS over a centred disk of the slice.
    y_idx, x_idx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    disk = ((y_idx - N/2) ** 2 + (x_idx - N/2) ** 2) <= (N * 0.35) ** 2
    rrms = float(np.sqrt(((slice3d[disk] - recon2[disk]) ** 2).mean())
                 / np.sqrt(((recon2[disk]) ** 2).mean() + 1e-12))
    assert rrms < 0.10, (
        f"FDK mid-plane vs 2-D FBP rel RMS over centred disk = {rrms:.3f}; "
        f"threshold 0.10. Pre-fix code gave ~0.35 here."
    )
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 2) PSNR > 20 dB on 3-D SL-like phantom
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="3-D forward projection is too slow on CPU")
def test_fdk_sl_psnr_3d():
    """3-D SL-like phantom recon PSNR over a centred sphere mask
    should clear 20 dB with a Hamming-windowed filter (suppresses
    noise on the small lesion's hard edges)."""
    torch.cuda.empty_cache()
    N = 64
    mu = _sl_like_3d(N=N)
    g = _make_cone_geometry(N=N, n_views=180, det_n=96)
    sino = generate_sinogram_3d(mu_volume=mu, geometry=g,
                                 backend="pytorch", view_chunk=20)
    recon = fdk_3d(sino, g, output_shape=(N, N, N),
                    output_voxel_size_mm=1.0, filter="hamming")

    z, y, x = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    c = (N - 1) / 2.0
    central_sphere = ((z - c) ** 2 + (y - c) ** 2 + (x - c) ** 2) <= (N * 0.30) ** 2
    mse = float(((recon[central_sphere] - mu[central_sphere]) ** 2).mean())
    psnr = 20.0 * np.log10(float(mu.max()) / np.sqrt(max(mse, 1e-30)))
    assert psnr > 20.0, (
        f"SL-3D recon PSNR over central sphere = {psnr:.2f} dB; "
        f"threshold 20 dB."
    )
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 3) Asymmetric ball: COM ends up where we planted it
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="3-D forward projection is too slow on CPU")
def test_fdk_asymmetric_ball_position():
    """Bright ball planted at (z=+10, y=+12, x=-8) inside a soft host
    sphere. After FDK, the brightest region's COM (z, y, x) must sit
    within ~2.5 voxels of the planted position. This catches
    mirror/rotation/axial-swap bugs in back projection that a centred
    phantom misses.
    """
    torch.cuda.empty_cache()
    N = 64
    z, y, x = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    c = (N - 1) / 2.0
    mu = np.zeros((N, N, N), dtype=np.float32)
    # Host sphere (soft tissue-ish).
    mu[((z - c) ** 2 + (y - c) ** 2 + (x - c) ** 2) <= 22 ** 2] = 0.18
    # Bright ball off-centre.
    bz, by, bx = c + 10.0, c + 12.0, c - 8.0
    ball = ((z - bz) ** 2 + (y - by) ** 2 + (x - bx) ** 2) <= 4.5 ** 2
    mu[ball] = 0.40

    g = _make_cone_geometry(N=N, n_views=120, det_n=96)
    sino = generate_sinogram_3d(mu_volume=mu, geometry=g,
                                 backend="pytorch", view_chunk=20)
    recon = fdk_3d(sino, g, output_shape=(N, N, N),
                    output_voxel_size_mm=1.0, filter="hamming")

    # Bright region: a window around the planted ball, threshold above
    # host tissue level (0.18).
    bright_thr = 0.30
    window = ((z - bz) ** 2 + (y - by) ** 2 + (x - bx) ** 2) <= 8 ** 2
    bright = (recon > bright_thr) & window
    assert bright.sum() > 50, (
        f"could not find planted ball: only {int(bright.sum())} bright voxels"
    )
    w = recon[bright]
    com_z = float((w * z[bright]).sum() / w.sum())
    com_y = float((w * y[bright]).sum() / w.sum())
    com_x = float((w * x[bright]).sum() / w.sum())
    assert abs(com_z - bz) < 2.5, f"ball z COM = {com_z:.2f}, planted {bz:.2f}"
    assert abs(com_y - by) < 2.5, f"ball y COM = {com_y:.2f}, planted {by:.2f}"
    assert abs(com_x - bx) < 2.5, f"ball x COM = {com_x:.2f}, planted {bx:.2f}"
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 4) Cone artefact: smooth axial dropoff (no catastrophic blowup)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="3-D forward projection is too slow on CPU")
def test_fdk_cone_artefact_smooth():
    """Tall uniform cylinder reconstructed by FDK. The mean recon
    value inside the in-plane disk should remain close to phantom mu
    in the central axial slab, and the FDK cone artefact at large |z|
    should show as a *smooth attenuation* (typically 5-15 %), not a
    catastrophic ringing or blowup. This catches the regression where
    FDK works on the central slice but the back-projection geometry
    is wrong at off-central z.
    """
    torch.cuda.empty_cache()
    N = 64
    mu_val = 0.2
    mu = _uniform_cylinder(N=N, R=18.0, half_height=24.0, mu=mu_val)
    g = _make_cone_geometry(N=N, n_views=120, det_n=96)
    sino = generate_sinogram_3d(mu_volume=mu, geometry=g,
                                 backend="pytorch", view_chunk=20)
    recon = fdk_3d(sino, g, output_shape=(N, N, N),
                    output_voxel_size_mm=1.0, filter="ram-lak")

    # In-plane disk mask at each slice.
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    disk = ((y - (N-1)/2.0) ** 2 + (x - (N-1)/2.0) ** 2) <= 14 ** 2

    # Axial profile of the mean recon value inside the disk.
    zc = N // 2
    means = np.array([recon[k][disk].mean() for k in range(N)])

    # Central slab (z within ±8 of centre) must be within 8 % of phantom mu.
    centre_mean = float(means[zc - 8: zc + 9].mean())
    assert abs(centre_mean - mu_val) / mu_val < 0.08, (
        f"central slab mean = {centre_mean:.4f}, expected {mu_val} ± 8 %"
    )

    # Off-centre (still inside the cylinder axially): must remain
    # within 25 % of mu — FDK cone artefact is a known mild dropoff,
    # but a regression with broken off-central geometry blows past this.
    off = float(means[zc - 18: zc - 12].mean())
    assert abs(off - mu_val) / mu_val < 0.25, (
        f"off-central slab mean = {off:.4f}, expected within 25 % of {mu_val}; "
        f"FDK cone artefact should be a smooth ≤15 % dropoff, not catastrophic"
    )

    # Monotonic-ish: the dropoff toward edges should be small in *change*
    # per slice; sharp jumps indicate broken back projection.
    diffs = np.abs(np.diff(means[zc - 18: zc + 19]))
    assert float(diffs.max()) < 0.05, (
        f"max slice-to-slice |Δ mean| inside cylinder = {diffs.max():.4f}; "
        f"FDK axial profile should be smooth (sharp jumps indicate "
        f"geometry / interpolation regression)"
    )
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 5) CPU vs GPU parity
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="parity test needs both CPU and CUDA")
def test_fdk_cpu_vs_gpu_parity():
    """Same problem reconstructed on CPU and CUDA must agree to within
    a small absolute tolerance. Catches device-specific numeric drift
    (dtype, non-deterministic ops, accidental float64 on one path).
    Small N keeps the CPU path tractable.
    """
    torch.cuda.empty_cache()
    N = 32
    mu = _uniform_cylinder(N=N, R=10.0, half_height=12.0, mu=0.2)
    g = MultiAngleConeBeam3D(
        volume_shape=(N, N, N), voxel_size_mm=1.0,
        n_views=60, detector_shape=(48, 48), detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=900.0,
        rotation_axis="z",
    )
    # Generate sino on GPU then reuse for both — we are testing the
    # reconstruction path's device parity, not the forward projector's.
    sino = generate_sinogram_3d(mu_volume=mu, geometry=g,
                                 backend="pytorch", view_chunk=20)
    recon_gpu = fdk_3d(sino, g, output_shape=(N, N, N),
                       output_voxel_size_mm=1.0, filter="ram-lak",
                       backend="pytorch", device="cuda")
    recon_cpu = fdk_3d(sino, g, output_shape=(N, N, N),
                       output_voxel_size_mm=1.0, filter="ram-lak",
                       backend="cpu")
    max_abs = float(np.abs(recon_gpu - recon_cpu).max())
    assert max_abs < 1e-3, (
        f"CPU vs GPU FDK max abs diff = {max_abs:.3e}; threshold 1e-3"
    )
    torch.cuda.empty_cache()
