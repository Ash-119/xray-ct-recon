"""
Quantum noise (Poisson photon counting) and scatter approximations.

# Shared module - source of truth: xray-projection-sim/src/noise.py

This module post-processes a noise-free projection (``I/I0`` in (0, 1])
to add the two dominant statistical / physical effects that govern image
quality in projection X-ray imaging:

    1. Quantum noise from finite photon counts (Poisson statistics)
    2. Scatter from non-primary photon paths (two analytical models)

The projection itself (Beer-Lambert primary) is computed by
``physics.project_single_energy`` or ``project_polychromatic``; the
output of those functions is the input to the functions here.

Physics
-------
**Transmission Poisson** (X-ray): A flat-field detector pixel sees on
average ``N0`` photons per exposure. After passing through the patient,
the expected detected count is ``N0 * I/I0`` (with `I/I0` the
attenuation factor from Beer-Lambert). Counts are Poisson distributed:

    N_detected ~ Poisson(N0 * I/I0)
    I_noisy / I0 = N_detected / N0

so that ``E[I_noisy/I0] = I/I0`` and ``Var[I_noisy/I0] = (I/I0) / N0``.
The pixel-level SNR is therefore ``sqrt(N0 * I/I0)``, i.e. it grows like
``sqrt(N0)`` — doubling dose only improves SNR by ~41%. This is the
fundamental dose-image-quality trade-off in X-ray imaging.

**Scatter** (X-ray): photons that Compton-scatter inside the patient
typically arrive at the detector with reduced energy and from a
different direction than the primary ray. The collected signal at each
pixel is

    I_total = I_primary + I_scatter

The scatter-to-primary ratio (SPR = I_scatter / I_primary) is the
standard summary metric; typical clinical values are 0.1-1.0 depending
on body part and beam geometry. We provide two analytic approximations:

    - Constant scatter background: I_scatter is flat across the detector,
      set so that ``mean(I_scatter) == SPR * mean(I_primary)``.
    - Boone-style Gaussian convolution: scatter is generated from the
      *absorbed* fraction ``1 - I_primary`` (more attenuation -> more
      scatter), then spatially smoothed by a Gaussian of width sigma_mm.
      Magnitude is calibrated to the requested SPR.

PET <-> X-ray bridge
--------------------
The Poisson primitive is shared. PET reconstruction sees
``N_LOR ~ Poisson(forward_project(activity_volume) * sensitivity)``;
diagnostic X-ray sees ``N_det ~ Poisson(N0 * exp(-line_integral_mu))``.
The two differ only in what goes inside the Poisson rate:
   - PET: activity directly (emission)
   - X-ray: transmission through attenuation
Variance-stabilising and noise-aware reconstruction techniques (e.g.
weighted least-squares, ML-EM) carry over identically.

Scatter has no PET analogue at this level: PET ``randoms`` and
``scatters`` corrections handle different physics (coincidence
mis-matching), but the noise model is still Poisson.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Quantum noise: transmission Poisson
# ---------------------------------------------------------------------------

def add_poisson_noise(I_normalized: np.ndarray,
                       N0_photons_per_pixel: float,
                       rng: Optional[np.random.Generator] = None
                       ) -> np.ndarray:
    """
    Apply transmission Poisson noise to a normalized projection.

    Model:
        N_det ~ Poisson(N0 * I_normalized)
        I_noisy = N_det / N0

    Parameters
    ----------
    I_normalized : ndarray
        Noise-free I/I0 projection in (0, 1].
    N0_photons_per_pixel : float
        Expected photon count per detector pixel under no attenuation.
        Larger N0 -> lower noise. Clinical chest X-rays typically use
        N0 ~ 1e5 - 1e6 per pixel.
    rng : np.random.Generator, optional
        Random generator for reproducibility. Defaults to a fresh
        ``np.random.default_rng()``.

    Returns
    -------
    I_noisy : ndarray, same shape and dtype family as ``I_normalized``
        Realised noisy I/I0. Note this can exceed 1 by chance (Poisson
        outcome > N0) — by design we do NOT clip it; callers that need
        physical values should `np.clip` themselves.
    """
    if N0_photons_per_pixel <= 0:
        raise ValueError(f"N0 must be > 0, got {N0_photons_per_pixel}")
    rng = rng if rng is not None else np.random.default_rng()
    expected_counts = np.asarray(I_normalized, dtype=np.float64) * N0_photons_per_pixel
    # Poisson(lambda) supports lambda=0 (returns 0) so no need to clip.
    noisy_counts = rng.poisson(np.clip(expected_counts, 0.0, None))
    return (noisy_counts.astype(np.float32) / N0_photons_per_pixel)


# ---------------------------------------------------------------------------
# Scatter model 1: constant SPR background
# ---------------------------------------------------------------------------

def add_scatter_constant_spr(I_primary: np.ndarray,
                              spr: float = 0.3) -> np.ndarray:
    """
    Add a flat scatter background calibrated to the requested SPR.

    The scatter signal is constant across the detector:

        I_scatter = spr * mean(I_primary)        (uniform field)
        I_total   = I_primary + I_scatter

    This is the crudest physically-motivated scatter model: it correctly
    captures the fact that scatter washes out dark regions (high-
    attenuation regions get brighter -> reduced contrast) but has no
    spatial structure of its own.

    Parameters
    ----------
    I_primary : ndarray
        Noise-free Beer-Lambert primary projection.
    spr : float
        Scatter-to-primary ratio. SPR=0 returns the primary unchanged.
        SPR=1.0 means as much scattered as primary signal on average.
    """
    if spr < 0:
        raise ValueError(f"spr must be >= 0, got {spr}")
    if spr == 0:
        return I_primary.copy()
    return I_primary + spr * float(np.mean(I_primary))


# ---------------------------------------------------------------------------
# Scatter model 2: Boone-style Gaussian convolution
# ---------------------------------------------------------------------------

def add_scatter_gaussian_kernel(I_primary: np.ndarray,
                                  sigma_mm: float,
                                  voxel_size_mm,
                                  spr: float = 0.3) -> np.ndarray:
    """
    Boone-style Gaussian-kernel scatter approximation.

    Scatter is modelled as a spatially low-frequency component generated
    from the absorbed fraction ``(1 - I_primary)``, then smoothed by a
    2D Gaussian of width ``sigma_mm``. Magnitude is calibrated so that

        mean(I_scatter) == spr * mean(I_primary)

    Parameters
    ----------
    I_primary : ndarray, 2-D
        Noise-free Beer-Lambert primary projection.
    sigma_mm : float
        Gaussian kernel standard deviation in mm. Typical clinical
        values are 10-50 mm depending on geometry.
    voxel_size_mm : float or tuple of 2 floats
        Detector pixel pitch in mm. Scalar -> isotropic. Tuple ->
        (row, col) pitches.
    spr : float
        Target scatter-to-primary ratio.

    Returns
    -------
    I_total : ndarray, same shape as I_primary
        Primary + scatter.

    Reference: Boone & Seibert, "An accurate method for computer-
    generating tungsten anode x-ray spectra..." (1986) and follow-ups
    used a Gaussian kernel as a tractable analytic approximation for the
    spatial form of clinical scatter. We adopt the same primitive here
    for pedagogy; it is not calibrated for absolute dosimetry.
    """
    from scipy.ndimage import gaussian_filter

    if spr < 0:
        raise ValueError(f"spr must be >= 0, got {spr}")
    if sigma_mm <= 0:
        raise ValueError(f"sigma_mm must be > 0, got {sigma_mm}")
    if I_primary.ndim != 2:
        raise ValueError(
            f"I_primary must be 2-D for Gaussian scatter; got {I_primary.ndim}-D"
        )

    if np.isscalar(voxel_size_mm):
        vs = (float(voxel_size_mm), float(voxel_size_mm))
    else:
        vs = tuple(float(v) for v in voxel_size_mm)
        if len(vs) != 2:
            raise ValueError("voxel_size_mm must be scalar or length-2 sequence")
    sigma_pix = (sigma_mm / vs[0], sigma_mm / vs[1])

    # Source: absorbed fraction (more attenuation -> more scatter generation)
    source = 1.0 - np.asarray(I_primary, dtype=np.float64)
    scatter_shape = gaussian_filter(source, sigma_pix)

    # Calibrate so that mean(scatter) = spr * mean(primary)
    if scatter_shape.mean() < 1e-12:
        return np.asarray(I_primary, dtype=np.float32).copy()
    scatter = spr * float(np.mean(I_primary)) * scatter_shape / scatter_shape.mean()
    return (np.asarray(I_primary, dtype=np.float32)
            + scatter.astype(np.float32))


# ---------------------------------------------------------------------------
# Quick SNR / CNR helpers
# ---------------------------------------------------------------------------

def per_pixel_snr_theoretical(I_normalized: np.ndarray,
                               N0_photons_per_pixel: float) -> np.ndarray:
    """Theoretical pixel-level SNR for transmission Poisson:

        SNR(x) = sqrt(N0 * I(x))

    which is also ``E[N_det(x)] / sqrt(Var[N_det(x)])``.
    """
    return np.sqrt(N0_photons_per_pixel * np.clip(I_normalized, 0.0, None))


def cnr(I: np.ndarray, target_mask: np.ndarray,
        bg_mask: np.ndarray) -> float:
    """Contrast-to-noise ratio between two ROIs.

        CNR = |mean(target) - mean(bg)| / std(bg)

    Both masks should be boolean arrays the same shape as ``I``.
    """
    if I.shape != target_mask.shape or I.shape != bg_mask.shape:
        raise ValueError("I, target_mask, bg_mask must have the same shape")
    if not target_mask.any() or not bg_mask.any():
        raise ValueError("masks must contain at least one True element each")
    mt = float(I[target_mask].mean())
    mb = float(I[bg_mask].mean())
    sb = float(I[bg_mask].std())
    if sb == 0:
        return float("inf")
    return abs(mt - mb) / sb
