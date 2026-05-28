"""
Reconstruction quality metrics.

Each metric is intended for evaluating a 2-D / 3-D recon ``r`` against
a known ground-truth phantom ``g`` or characterising a property of the
recon alone (CNR, FWHM).

Functions
---------
- :func:`psnr` — peak signal-to-noise ratio
- :func:`ssim` — structural similarity index (via scikit-image)
- :func:`cnr` — contrast-to-noise ratio for a signal vs background ROI
- :func:`fwhm_line_profile` — full-width-at-half-maximum of an edge or
  point response sampled along a line; a robust spatial-resolution
  proxy that does not require the full MTF.

All metrics return Python floats (numpy scalars cast). PSNR is in dB,
SSIM is unitless in [-1, 1], CNR is unitless, FWHM is in the same
length units as the line-step (mm if ``step_mm`` is passed).
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Peak signal-to-noise ratio
# ---------------------------------------------------------------------------

def psnr(recon: np.ndarray,
         ground_truth: np.ndarray,
         data_range: Optional[float] = None) -> float:
    """Peak signal-to-noise ratio in dB::

        PSNR = 20 * log10(data_range / RMSE)

    Parameters
    ----------
    recon, ground_truth : ndarray
        Same shape. PSNR is computed over all voxels.
    data_range : float, optional
        Dynamic range used for the peak. Default = ``ground_truth.max()``.

    Returns
    -------
    float
        +∞ if MSE is exactly zero (identical inputs).
    """
    if recon.shape != ground_truth.shape:
        raise ValueError(
            f"shape mismatch: recon {recon.shape}, gt {ground_truth.shape}"
        )
    if data_range is None:
        data_range = float(ground_truth.max())
    mse = float(np.mean((recon - ground_truth) ** 2))
    if mse == 0.0:
        return float("inf")
    return 20.0 * float(np.log10(data_range / np.sqrt(mse)))


# ---------------------------------------------------------------------------
# Structural similarity (delegates to scikit-image)
# ---------------------------------------------------------------------------

def ssim(recon: np.ndarray,
         ground_truth: np.ndarray,
         data_range: Optional[float] = None) -> float:
    """Structural similarity index (Wang et al. 2004) over the whole
    image / volume.

    Uses ``skimage.metrics.structural_similarity``. Returns a scalar
    in ``[-1, 1]``; 1.0 = identical.
    """
    from skimage.metrics import structural_similarity
    if recon.shape != ground_truth.shape:
        raise ValueError(
            f"shape mismatch: recon {recon.shape}, gt {ground_truth.shape}"
        )
    if data_range is None:
        data_range = float(ground_truth.max() - ground_truth.min())
    return float(structural_similarity(
        ground_truth.astype(np.float32),
        recon.astype(np.float32),
        data_range=float(data_range),
    ))


# ---------------------------------------------------------------------------
# Contrast-to-noise ratio
# ---------------------------------------------------------------------------

def cnr(image: np.ndarray,
        signal_mask: np.ndarray,
        background_mask: np.ndarray) -> float:
    """Contrast-to-noise ratio between two regions of interest::

        CNR = |mean(signal) - mean(background)| / std(background)

    Measures how well a low-contrast structure is distinguishable from
    its surroundings under noise. Higher = easier to spot.

    Parameters
    ----------
    image : ndarray
        Reconstructed image / slice.
    signal_mask, background_mask : ndarray of bool, same shape as image
        ROI masks. ``std(background)`` is computed over the background
        voxels only.
    """
    if image.shape != signal_mask.shape or image.shape != background_mask.shape:
        raise ValueError("image, signal_mask, background_mask must share shape")
    sig = image[signal_mask.astype(bool)]
    bg = image[background_mask.astype(bool)]
    if sig.size == 0 or bg.size == 0:
        raise ValueError("ROI mask is empty (no voxels selected)")
    bg_std = float(bg.std())
    if bg_std == 0.0:
        return float("inf")
    return float(abs(sig.mean() - bg.mean()) / bg_std)


# ---------------------------------------------------------------------------
# FWHM along a line profile
# ---------------------------------------------------------------------------

def fwhm_line_profile(image: np.ndarray,
                       p_start: Tuple[float, float],
                       p_end: Tuple[float, float],
                       n_samples: int = 200,
                       step_mm: float = 1.0,
                       baseline: str = "edges") -> float:
    """Full-width-at-half-maximum of a 1-D profile sampled along a line.

    Samples ``image`` at ``n_samples`` evenly spaced points between
    ``p_start`` and ``p_end`` (image-pixel coordinates ``(y, x)``;
    bilinear interpolation). The baseline (taken from the profile's
    edges or its minimum) is subtracted; the FWHM is the distance
    between the two half-maximum crossings, returned in the units
    implied by ``step_mm``.

    Robust to noise via the half-max threshold (works on smoothed
    rod profiles or edge step responses).

    Parameters
    ----------
    image : 2-D ndarray
    p_start, p_end : (y, x) tuples, pixel coordinates (sub-pixel
        allowed). The line is sampled at integer-then-bilinear pixels.
    n_samples : int, default 200
    step_mm : float
        Physical length per pixel of the line (≈ voxel pitch). The
        return value is ``n_half_max_crossings_pixels × step_mm``.
    baseline : {'edges', 'min'}
        ``'edges'``: baseline = mean of first 5 % and last 5 % of
        the profile (good for centred peaks on flat background).
        ``'min'``: baseline = profile minimum (use when the rod sits
        on a strong gradient).

    Returns
    -------
    float
        FWHM in the same length units as ``step_mm``. Returns ``nan``
        if no clean half-max crossing pair is found.
    """
    p_start = np.asarray(p_start, dtype=np.float64)
    p_end = np.asarray(p_end, dtype=np.float64)
    if image.ndim != 2:
        raise ValueError(f"image must be 2-D; got shape {image.shape}")

    ts = np.linspace(0.0, 1.0, int(n_samples))
    ys = p_start[0] + ts * (p_end[0] - p_start[0])
    xs = p_start[1] + ts * (p_end[1] - p_start[1])

    # Bilinear sample.
    y0 = np.floor(ys).astype(int)
    x0 = np.floor(xs).astype(int)
    fy = ys - y0
    fx = xs - x0
    Ny, Nx = image.shape
    y0c = np.clip(y0, 0, Ny - 1); y1c = np.clip(y0 + 1, 0, Ny - 1)
    x0c = np.clip(x0, 0, Nx - 1); x1c = np.clip(x0 + 1, 0, Nx - 1)
    prof = (image[y0c, x0c] * (1 - fy) * (1 - fx)
             + image[y0c, x1c] * (1 - fy) * fx
             + image[y1c, x0c] * fy * (1 - fx)
             + image[y1c, x1c] * fy * fx).astype(np.float64)

    if baseline == "edges":
        n_edge = max(1, int(0.05 * n_samples))
        bl = float(np.concatenate([prof[:n_edge], prof[-n_edge:]]).mean())
    elif baseline == "min":
        bl = float(prof.min())
    else:
        raise ValueError(f"baseline must be 'edges' or 'min'; got {baseline!r}")

    peak = float(prof.max())
    if peak <= bl:
        return float("nan")
    half = 0.5 * (peak + bl)

    above = prof >= half
    if not above.any():
        return float("nan")
    first = int(np.argmax(above))
    last = len(above) - 1 - int(np.argmax(above[::-1]))
    if first >= last:
        return float("nan")

    # Sub-sample interpolation for the two crossings.
    def _interp_crossing(i_lo: int, i_hi: int) -> float:
        a = prof[i_lo]; b = prof[i_hi]
        if b == a:
            return float(i_lo)
        return i_lo + (half - a) / (b - a)

    left_x = _interp_crossing(first - 1, first) if first > 0 else float(first)
    right_x = _interp_crossing(last, last + 1) if last < len(prof) - 1 else float(last)

    # Convert sample-index distance to physical length:
    # samples span p_start..p_end which is dist_px = ||p_end - p_start|| pixels
    # spanned in (n_samples - 1) steps. Length per sample = dist_px / (n_samples - 1).
    dist_px = float(np.linalg.norm(p_end - p_start))
    length_per_sample_px = dist_px / (n_samples - 1)
    width_px = (right_x - left_x) * length_per_sample_px
    return float(width_px * step_mm)
