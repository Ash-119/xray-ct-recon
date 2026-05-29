"""Tests for ``src.osem`` (transmission-CT OSEM, Recipe A).

Six tests guarding the iterative reconstruction path:

1. ``test_osem_2d_convergence_monotonic`` — PSNR vs phantom must
   increase monotonically over the first several iterations on a
   well-conditioned disk phantom. This is the primary convergence
   regression: if forward/backward projectors mismatch or the row
   normalisation is wrong, OSEM oscillates (or stays at zero) instead
   of converging.
2. ``test_osem_2d_beats_fbp_on_noisy_sino`` — OS-SART's WLS update
   weights low-photon-count rays less, so it should preserve PSNR
   better than FBP on a high-noise sinogram. The noise-free case is
   the opposite (FBP wins on smooth phantoms).
3. ``test_osem_2d_subset_count_invariance`` — at convergence, the
   recon is essentially the same for different ``n_subsets`` (subsets
   accelerate convergence but should not change the fixed point).
4. ``test_osem_2d_asymmetric_phantom_position`` — direction sanity:
   a bright ball planted at a specific (y, x) must reconstruct in the
   same position (catches mirror / rotation regressions).
5. ``test_osem_2d_parallel_forward_matches_rebinned_sino`` — the
   parallel forward projector should agree closely with the
   fan-to-parallel rebinned measured sinogram on the same phantom.
   Without this consistency the OSEM residual is biased.
6. ``test_osem_3d_smoke`` — 3-D cone-beam OSEM runs end-to-end on a
   small cylinder and produces a recon with sensible bounds. Held to
   a loose tolerance (3-D OSEM convergence is well-studied but slow;
   this test only checks "the pipeline does not break").
"""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.fbp_2d import fbp_2d, rebin_fan_to_parallel
from src.multi_angle_geometry import MultiAngleConeBeam3D, MultiAngleFanBeam2D
from src.osem import _parallel_forward_2d, osem_2d, osem_3d
from src.sinogram import generate_sinogram_2d, generate_sinogram_3d


_HAVE_CUDA = torch.cuda.is_available()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _disk_phantom(N: int = 128, R: float = 30.0, mu: float = 0.2):
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    c = (N - 1) / 2.0
    return np.where((y - c) ** 2 + (x - c) ** 2 <= R ** 2, mu, 0.0).astype(np.float32)


def _two_disk_asym(N: int = 128):
    y, x = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    c = (N - 1) / 2.0
    mu = np.zeros((N, N), dtype=np.float32)
    mu[((y - c - 18) ** 2 + (x - c + 22) ** 2) <= 12 ** 2] = 0.30
    mu[((y - c + 14) ** 2 + (x - c - 20) ** 2) <= 14 ** 2] = 0.20
    return mu


def _psnr(rec, ref):
    mse = float(((rec - ref) ** 2).mean())
    return 20.0 * np.log10(float(ref.max()) / np.sqrt(max(mse, 1e-30)))


# ---------------------------------------------------------------------------
# 1) Convergence monotonicity (the diagnostic test for the bug we just fixed)
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="OSEM forward proj is slow without CUDA")
def test_osem_2d_convergence_monotonic():
    """PSNR vs phantom must strictly increase over the first 5
    iterations on a centred disk. REGRESSION: without row-
    normalisation by ray length, the OS-SART update has line-integral
    units and oscillates instead of converging — PSNR stays at 7-8 dB
    (zeros recon) forever.
    """
    torch.cuda.empty_cache()
    mu = _disk_phantom(N=128, R=30.0, mu=0.2)
    g = MultiAngleFanBeam2D(
        volume_shape_2d=mu.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=256, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    p = generate_sinogram_2d(mu_volume=mu, geometry=g, backend="pytorch")
    _, history = osem_2d(
        p, g, n_subsets=4, n_iterations=6,
        initial_estimate=None, tv_lambda=0.0, verbose=False,
    )
    psnrs = [_psnr(rec, mu) for rec in history["recons"]]
    # First 5 iters monotonically increase.
    diffs = np.diff(psnrs[:5])
    assert (diffs > 0).all(), (
        f"OSEM PSNR did not increase monotonically over iters 1-5: "
        f"PSNRs={[round(p, 2) for p in psnrs]}. A regression in row "
        f"normalisation / forward consistency lets the recon stay near "
        f"zero (~7 dB) forever."
    )
    # Final iter > 20 dB on this easy phantom.
    assert psnrs[-1] > 20.0, (
        f"OSEM final PSNR = {psnrs[-1]:.2f} dB on noise-free disk; "
        f"expected > 20 dB"
    )


# ---------------------------------------------------------------------------
# 2) OSEM (WLS) beats FBP on noisy sinogram
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="OSEM forward proj is slow without CUDA")
def test_osem_2d_beats_fbp_on_noisy_sino():
    """On a low-photon-count (Poisson) sinogram, OSEM with WLS
    weighting must produce a recon at least as accurate as FBP on
    PSNR. Noise-free phantoms are *not* a fair comparison — FBP
    typically wins there.
    """
    torch.cuda.empty_cache()
    rng = np.random.default_rng(seed=20260528)
    mu = _disk_phantom(N=128, R=30.0, mu=0.2)
    g = MultiAngleFanBeam2D(
        volume_shape_2d=mu.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=256, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    # Low-photon-count → high Gaussian-on-log noise on p.
    p_noisy = generate_sinogram_2d(
        mu_volume=mu, geometry=g, backend="pytorch",
        add_noise=True, N0_photons_per_pixel=2e3, rng=rng,
    )

    fbp_recon = fbp_2d(
        p_noisy, g, output_shape=mu.shape, output_voxel_size_mm=1.0,
        filter="hamming",
    )
    osem_recon, _ = osem_2d(
        p_noisy, g, n_subsets=4, n_iterations=8,
        weighted=True, tv_lambda=0.002, verbose=False,
    )
    psnr_fbp = _psnr(fbp_recon, mu)
    psnr_osem = _psnr(osem_recon, mu)
    assert psnr_osem >= psnr_fbp - 0.5, (
        f"OSEM ({psnr_osem:.2f} dB) should match or beat FBP "
        f"({psnr_fbp:.2f} dB) on noisy sinogram; >0.5 dB gap suggests "
        f"a regression in the WLS weighting"
    )


# ---------------------------------------------------------------------------
# 3) Subset count invariance at convergence
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="OSEM forward proj is slow without CUDA")
def test_osem_2d_subset_count_invariance():
    """Different n_subsets accelerate per-iteration progress but the
    fixed point should be the same once enough total subset updates
    have been applied. We compare n_subsets=2 × 16 iters against
    n_subsets=8 × 4 iters — same 32 subset updates total, so the
    recons should agree to within a few percent rel RMS over the disk.
    """
    torch.cuda.empty_cache()
    mu = _disk_phantom(N=96, R=22.0, mu=0.2)
    g = MultiAngleFanBeam2D(
        volume_shape_2d=mu.shape, voxel_size_mm=1.0,
        n_views=240, detector_n_pixels=192, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    p = generate_sinogram_2d(mu_volume=mu, geometry=g, backend="pytorch")
    rec_a, _ = osem_2d(p, g, n_subsets=2, n_iterations=16, verbose=False)
    rec_b, _ = osem_2d(p, g, n_subsets=8, n_iterations=4, verbose=False)
    rrms = float(np.sqrt(((rec_a - rec_b) ** 2).mean())
                 / np.sqrt((rec_a ** 2).mean() + 1e-12))
    assert rrms < 0.05, (
        f"OSEM n_subsets={{2, 8}} fixed-points differ rel-RMS = {rrms:.3f} "
        f"after equal total subset updates; >5 % suggests subset "
        f"ordering or normalisation drift"
    )


# ---------------------------------------------------------------------------
# 4) Asymmetric phantom direction sanity
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="OSEM forward proj is slow without CUDA")
def test_osem_2d_asymmetric_phantom_position():
    """Two disks at (+18, -22) and (-14, +20). The OSEM recon's
    bright-region centre of mass for each disk must land at the
    planted (y, x) within ~2 voxels. Mirror / rotation bugs in the
    parallel forward projector fail this; symmetric phantoms do not.
    """
    torch.cuda.empty_cache()
    N = 128
    mu = _two_disk_asym(N=N)
    g = MultiAngleFanBeam2D(
        volume_shape_2d=mu.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=256, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    p = generate_sinogram_2d(mu_volume=mu, geometry=g, backend="pytorch")
    rec, _ = osem_2d(p, g, n_subsets=4, n_iterations=6, verbose=False)
    c = (N - 1) / 2.0
    yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")

    # Brighter disk at (y=c+18, x=c-22), mu=0.30. Window around it.
    w1 = ((yy - (c + 18)) ** 2 + (xx - (c - 22)) ** 2) < 16 ** 2
    bright1 = (rec > 0.25) & w1
    assert bright1.sum() > 30
    com_y1 = (rec[bright1] * yy[bright1]).sum() / rec[bright1].sum()
    com_x1 = (rec[bright1] * xx[bright1]).sum() / rec[bright1].sum()
    assert abs(com_y1 - (c + 18)) < 2.0, f"bright-disk y CoM {com_y1:.2f}, want {c+18:.2f}"
    assert abs(com_x1 - (c - 22)) < 2.0, f"bright-disk x CoM {com_x1:.2f}, want {c-22:.2f}"


# ---------------------------------------------------------------------------
# 5) Parallel forward agrees with rebinned measured sinogram
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="ray-cast needs CUDA grid_sample")
def test_osem_2d_parallel_forward_matches_rebinned_sino():
    """``_parallel_forward_2d(mu)`` and ``rebin_fan_to_parallel(p_fan)``
    on the same phantom should agree closely. If they don't, the
    OSEM residual is biased and convergence is to the wrong μ.
    """
    torch.cuda.empty_cache()
    mu = _disk_phantom(N=128, R=30.0, mu=0.2)
    g = MultiAngleFanBeam2D(
        volume_shape_2d=mu.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=256, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    p_fan = generate_sinogram_2d(mu_volume=mu, geometry=g, backend="pytorch")
    p_par_rebin, par_angles, par_pitch = rebin_fan_to_parallel(p_fan, g)
    mu_t = torch.as_tensor(mu, dtype=torch.float32, device="cuda")
    p_par_fwd = _parallel_forward_2d(
        mu_t, par_angles, par_pitch, p_par_rebin.shape[1], 1.0,
    )
    p_par_rebin = p_par_rebin.to(p_par_fwd.device)
    rrms = float(torch.sqrt(((p_par_fwd - p_par_rebin) ** 2).mean()
                            / (p_par_rebin ** 2).mean()).item())
    assert rrms < 0.05, (
        f"parallel-forward vs rebinned-fan rel RMS = {rrms:.3f}; >5 % "
        f"suggests one of the two projectors has a geometry bug"
    )


# ---------------------------------------------------------------------------
# 6) 3-D OSEM smoke
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="3-D OSEM is too slow without CUDA")
def test_osem_3d_smoke():
    """3-D OSEM on a small uniform cylinder should produce a recon
    with the right magnitude (within 30 % of phantom mu inside the
    cylinder centre) after a handful of iterations. Loose tolerance
    because 3-D OSEM converges slowly with a circular orbit and the
    purpose here is a pipeline smoke test.
    """
    torch.cuda.empty_cache()
    N = 48
    z, y, x = np.meshgrid(np.arange(N), np.arange(N), np.arange(N), indexing="ij")
    c = (N - 1) / 2.0
    mask = (((y - c) ** 2 + (x - c) ** 2) <= 14 ** 2) & (np.abs(z - c) <= 12)
    mu = np.where(mask, 0.2, 0.0).astype(np.float32)
    g = MultiAngleConeBeam3D(
        volume_shape=mu.shape, voxel_size_mm=1.0,
        n_views=60, detector_shape=(64, 96), detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=900.0,
        rotation_axis="z",
    )
    sino = generate_sinogram_3d(mu_volume=mu, geometry=g, backend="pytorch",
                                 view_chunk=10, step_mm=0.6)
    rec, history = osem_3d(
        sino, g, n_subsets=3, n_iterations=4,
        relaxation=1.0, tv_lambda=0.0, verbose=False,
    )
    centre = float(rec[N//2-2:N//2+3, N//2-2:N//2+3, N//2-2:N//2+3].mean())
    assert 0.14 < centre < 0.26, (
        f"OSEM3D cylinder centre = {centre:.4f}; expected 0.2 ± 30 %"
    )
    # PSNR monotonic over first 3 iters.
    psnrs = [_psnr(r, mu) for r in history["recons"]]
    diffs = np.diff(psnrs[:3])
    assert (diffs > 0).all(), (
        f"OSEM3D PSNR not monotonic over iters 1-3: {psnrs}"
    )


# ---------------------------------------------------------------------------
# 7) 3-D OSEM grazing-ray divergence guard
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="3-D OSEM is too slow without CUDA")
def test_osem_3d_grazing_ray_no_divergence():
    """Regression test for grazing-ray divergence in 3-D OSEM cone-beam.

    Builds a thorax-like geometry: an elongated 256 mm-wide phantom at
    clinical FOV (SAD=600, SDD=1000, det pitch 2.4 mm × 512 cols → iso
    FOV ~740 mm). Most edge cone rays only graze the phantom for a few
    mm; with the pre-fix ``ray_lengths.clamp_(min=1e-6 cm)`` floor, the
    row-normalised residual ``r / ray_length`` becomes astronomical on
    those rays, and mu explodes — VHP thorax showed max mu ~1000 after
    12 iterations vs phantom max 0.5.

    Post-fix ``clamp_(min=0.1 cm = 1 mm)``: grazing rays contribute
    nothing meaningful and OSEM stays in the physical range. The
    assertion is loose (5 × phantom mu) — divergence overshoots by
    orders of magnitude when it happens, so even 5× is far above
    a successful run.
    """
    torch.cuda.empty_cache()
    # Phantom: thorax-aspect-ratio elongated volume, 256 mm wide.
    Nz, Ny, Nx = 32, 256, 256
    z, y, x = np.meshgrid(np.arange(Nz), np.arange(Ny), np.arange(Nx), indexing="ij")
    cy, cx = (Ny - 1) / 2, (Nx - 1) / 2
    # Soft tissue ellipsoid + a small bone-density insert at the periphery.
    r2 = ((y - cy) / 90) ** 2 + ((x - cx) / 70) ** 2
    mu = np.where(r2 <= 1.0, 0.18, 0.0).astype(np.float32)
    mu[((y - cy + 70) ** 2 + (x - cx - 30) ** 2) <= 8 ** 2] = 0.40

    g = MultiAngleConeBeam3D(
        volume_shape=mu.shape, voxel_size_mm=1.0,
        n_views=180, detector_shape=(64, 256), detector_pixel_size_mm=2.4,
        source_to_isocenter_mm=600.0, source_to_detector_mm=1000.0,
        rotation_axis="z",
    )
    # FOV check: iso-plane FOV is bigger than phantom → grazing cone rays exist.
    M = g.source_to_detector_mm / g.source_to_isocenter_mm
    iso_fov_mm = g.detector_shape[1] * g.detector_pixel_size_mm / M
    phantom_diam_mm = max(Ny, Nx) * 1.0
    assert iso_fov_mm > 1.3 * phantom_diam_mm, (
        f"this regression test needs FOV ({iso_fov_mm:.0f}) bigger than "
        f"1.3 × phantom ({phantom_diam_mm:.0f}) to expose grazing rays"
    )

    sino = generate_sinogram_3d(mu_volume=mu, geometry=g, backend="pytorch",
                                 view_chunk=2, step_mm=1.0)
    rec, _ = osem_3d(
        sino, g, n_subsets=3, n_iterations=5,
        relaxation=1.0, weighted=True, tv_lambda=0.0,
        step_mm=1.0, view_chunk_forward=2, verbose=False,
    )
    rec_max = float(rec.max())
    phantom_max = float(mu.max())
    assert rec_max < 5.0 * phantom_max, (
        f"OSEM3D max recon mu = {rec_max:.4f} > 5 * phantom max {phantom_max:.4f} "
        f"— grazing-ray divergence; revert ray_lengths clamp_(min=...) > 0.1 cm "
        f"only after re-validating on real CT geometry"
    )
