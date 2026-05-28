"""
2D fan-beam filtered back projection (FBP).

Two-step approach: **fan-to-parallel rebinning, then parallel-beam FBP**.
This keeps the spectral analysis clean (the Fourier-slice theorem
applies cleanly to parallel rays) and lets us reuse the standard
ramp / windowed-ramp filter library. It also matches the recommended
path in reference_for_xray_ct.md §3.

Pipeline
--------
1. **Rebin** the fan-beam sinogram ``P_F(β, γ)`` of shape
   ``(n_fan_views, n_det)`` to a parallel-beam sinogram ``P_P(θ, t)``
   of shape ``(n_par_views, n_par_pixels)``. The mapping comes from
   requiring the source (at radius SAD, angle β) to lie on the
   parallel ray ``x cos θ + y sin θ = t``, which gives

       SAD · cos(β − θ) = t.

   Using ``arccos(t/SAD) = π/2 − arcsin(t/SAD) = π/2 − γ`` with
   γ = arcsin(t/SAD):

       β − θ = ± (π/2 − γ),                 # two redundant branches

   and we pick the ``−`` branch (negative side of t/SAD):

       γ  = arcsin(t / SAD)             # fan angle from central ray (equispaced)
       β  = (θ − π/2 + γ) mod 2π        # source position carrying this ray
       u  = SDD · tan(γ)                # detector lateral offset (equispaced flat panel)
       β_idx = β · n_fan_views / (2π)
       u_idx = u / fan_pitch + (n_det − 1)/2

   Bilinear interpolation in the ``(β_idx, u_idx)`` plane, with
   periodic wrap of β (the fan sweep is cyclic). The conjugate
   ``β = θ + π/2 − γ`` reaches the same parallel ray from the
   opposite source position (β shifted by π + 2γ); the redundant
   pair was validated by an analytic 2-disk asymmetric phantom (both
   branches agree to ~2 % relative RMS, set by forward-projector
   sampling noise).

   Detector convention: ``MultiAngleFanBeam2D`` uses an **equispaced
   flat panel**, so pixels lie on a straight line at SDD from source
   with uniform mm pitch. The mapping ``u = SDD tan γ`` is the
   relationship between fan angle γ and lateral pixel offset u for
   that geometry.

2. **Filter** each parallel projection with a one-sided ramp:

       q(θ, t) = ℱ⁻¹{ |ω| · 𝒲(ω) · ℱ{p(θ, ·)}(ω) }

   where 𝒲 is one of ``ram-lak`` (= 1), ``shepp-logan``, ``hamming``,
   ``cosine``, ``hann``. The filter is constructed in the frequency
   domain via ``torch.fft.fftfreq`` (so DC has |ω| = 0 — the mean of
   each projection is naturally removed, as the analytical FBP
   prescription requires). Sinograms are zero-padded to
   ``next_pow2(2 · n_par_pixels)`` before the FFT to avoid the
   circular-convolution wrap-around.

3. **Back-project** the filtered parallel projections onto the
   reconstruction grid:

       f(x, y) ≈ (π / n_par_views) · Σ_θ q(θ, x cos θ + y sin θ)

   The angle loop is fully vectorised — see reference_for_xray_ct.md
   gotcha #1 (Python-looping over angles costs ~7× via kernel-launch
   overhead). Output values are **not clamped to ≥ 0**: filtered back
   projection naturally produces small negatives at sharp edges
   (Gibbs / Ram-Lak), and clamping introduces a bias that masks bad
   geometry. See reference gotcha #5.

References
----------
- Kak & Slaney, *Principles of Computerized Tomographic Imaging*,
  Chapter 3 (Fourier slice theorem and parallel-beam FBP).
- Buzug, *Computed Tomography*, §5.3 (fan-to-parallel rebinning) and
  §5.5 (analytical filter design).
- Ramachandran & Lakshminarayanan, *Three-dimensional reconstruction
  from radiographs and electron micrographs*, Proc. Natl. Acad. Sci.
  USA 68(9):2236, 1971 (the original "ram-lak" filter).

Simplifying assumptions
-----------------------
- Circular orbit, equiangular fan-beam — matches ``MultiAngleFanBeam2D``.
- No beam-hardening correction (the input sinogram is treated as if
  it were monoenergetic).
- No scatter correction at the reconstruction stage (scatter is
  treated as part of the forward model in ``sinogram.py``).
- No iterative refinement — this is analytical FBP only.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .multi_angle_geometry import MultiAngleFanBeam2D


_FILTER_NAMES = ("ram-lak", "shepp-logan", "hamming", "cosine", "hann")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _next_pow2(n: int) -> int:
    """Smallest power of two ≥ n."""
    return 1 << (int(n) - 1).bit_length()


def _make_filter(n_pad: int, name: str, device, dtype):
    """Construct the frequency-domain ramp/windowed-ramp filter of length n_pad.

    Returns a (n_pad,) tensor of real non-negative multipliers. DC is
    forced to 0 (it carries no useful image-domain information after the
    inverse Radon transform — the analytical ramp is |ω|).
    """
    import torch
    f = torch.fft.fftfreq(n_pad, device=device, dtype=dtype)       # in [-0.5, 0.5)
    abs_f = torch.abs(f)
    # The pure ramp |f|; DC = 0.
    ramp = abs_f.clone()
    if name == "ram-lak":
        win = torch.ones_like(abs_f)
    elif name == "shepp-logan":
        # sinc(f / 2 f_max) with f_max = 0.5 → sinc(f). torch.sinc is the
        # normalised sinc (sin πx)/(πx) which is what we want.
        win = torch.sinc(f)
    elif name == "cosine":
        # cos(π f / (2 f_max)) with f_max = 0.5 → cos(π |f|)
        win = torch.cos(np.pi * abs_f)
    elif name == "hamming":
        # 0.54 + 0.46 cos(π |f| / f_max) with f_max = 0.5
        win = 0.54 + 0.46 * torch.cos(2.0 * np.pi * abs_f)
    elif name == "hann":
        # 0.5 (1 + cos(π |f| / f_max))
        win = 0.5 * (1.0 + torch.cos(2.0 * np.pi * abs_f))
    else:
        raise ValueError(
            f"Unknown filter name {name!r}; expected one of {_FILTER_NAMES}"
        )
    return ramp * win


# ---------------------------------------------------------------------------
# Fan → parallel rebinning
# ---------------------------------------------------------------------------

def _resolve_parallel_grid(
    fan_geom: MultiAngleFanBeam2D,
    n_par_views: Optional[int],
    n_par_pixels: Optional[int],
    par_pixel_pitch_mm: Optional[float],
) -> Tuple[int, int, float, np.ndarray]:
    """Decide the parallel sinogram grid based on fan-beam parameters.

    Defaults:
      - n_par_views = n_fan_views (same angular sampling density over
        the [0, π) parallel sweep)
      - n_par_pixels = n_det
      - par_pixel_pitch_mm chosen so that the parallel grid spans
        **exactly** the fan-beam FOV at the iso plane:
              t_max = SAD · sin(atan(u_max / SDD))
              par_pitch = 2 t_max / (n_par_pixels − 1)

        The naive small-angle pitch ``fan_pitch · SAD/SDD`` is ~1.05·
        the true value for a clinical SDD=800 mm geometry, giving a
        parallel grid that runs ~5 % beyond the valid fan FOV. The
        outer ring is then zero-filled (no fan data exists there),
        producing an **abrupt step at the sinogram boundary** that the
        Ram-Lak filter amplifies into severe ring artifacts at the
        recon edge. Using the exact mapping aligns the parallel
        boundary with the fan FOV so the rebinned sino tapers
        smoothly to zero across the phantom support.
    """
    if n_par_views is None:
        n_par_views = int(fan_geom.n_views)
    if n_par_pixels is None:
        n_par_pixels = int(fan_geom.detector_n_pixels)
    if par_pixel_pitch_mm is None:
        u_max = (fan_geom.detector_n_pixels - 1) / 2.0 * fan_geom.detector_pixel_size_mm
        gamma_max = float(np.arctan(u_max / fan_geom.source_to_detector_mm))
        t_max = float(fan_geom.source_to_isocenter_mm * np.sin(gamma_max))
        par_pixel_pitch_mm = float(2.0 * t_max / max(int(n_par_pixels) - 1, 1))
    par_angles = np.linspace(0.0, np.pi, int(n_par_views), endpoint=False)
    return int(n_par_views), int(n_par_pixels), float(par_pixel_pitch_mm), par_angles


def rebin_fan_to_parallel(
    fan_sinogram: "np.ndarray | torch.Tensor",
    fan_geometry: MultiAngleFanBeam2D,
    n_par_views: Optional[int] = None,
    n_par_pixels: Optional[int] = None,
    par_pixel_pitch_mm: Optional[float] = None,
    device=None,
) -> Tuple["torch.Tensor", np.ndarray, float]:
    """Rebin a fan-beam sinogram to parallel-beam via 2-D bilinear interp.

    Returns
    -------
    parallel_sino : torch.Tensor, shape (n_par_views, n_par_pixels)
        Returned on the same device as ``fan_sinogram`` (or ``device``
        if specified). Always returned as a torch tensor — the rebinning
        kernel is GPU-friendly and the downstream filter/back-project
        steps consume torch tensors.
    par_angles_rad : ndarray, shape (n_par_views,)
        The parallel-beam view angles in [0, π).
    par_pixel_pitch_mm : float
        Detector pixel pitch in the parallel-beam frame (iso plane).
    """
    import torch

    SAD = fan_geometry.source_to_isocenter_mm
    SDD = fan_geometry.source_to_detector_mm
    V_fan = fan_geometry.n_views
    N_det = fan_geometry.detector_n_pixels
    fan_pitch = fan_geometry.detector_pixel_size_mm

    fan_t = torch.as_tensor(fan_sinogram, dtype=torch.float32)
    if device is not None:
        fan_t = fan_t.to(device)
    dev = fan_t.device

    if fan_t.shape != fan_geometry.sinogram_shape:
        raise ValueError(
            f"fan_sinogram shape {tuple(fan_t.shape)} != "
            f"geometry.sinogram_shape {fan_geometry.sinogram_shape}"
        )

    V_par, N_par, par_pitch, par_angles = _resolve_parallel_grid(
        fan_geometry, n_par_views, n_par_pixels, par_pixel_pitch_mm,
    )

    par_angles_t = torch.as_tensor(par_angles, dtype=torch.float32, device=dev)
    # t coords (centred) at the iso plane.
    t_coords = (torch.arange(N_par, device=dev, dtype=torch.float32)
                 - (N_par - 1) / 2.0) * par_pitch                  # (N_par,)

    # γ and β for every (θ, t) — broadcast to (V_par, N_par).
    theta = par_angles_t[:, None]                                  # (V_par, 1)
    t = t_coords[None, :]                                          # (1, N_par)

    # γ = asin(t / SAD); SAD must dominate t for valid rays.
    sin_g = t / SAD
    # Guard out-of-range (|t| > SAD has no real fan-beam analogue):
    valid = sin_g.abs() <= 1.0
    sin_g = sin_g.clamp(-1.0, 1.0)
    gamma = torch.asin(sin_g)                                      # (V_par, N_par)
    # Fan-to-parallel rebinning geometry:
    # A source at angle β lies on the parallel ray (θ, t) iff
    #   SAD * cos(β - θ) = t
    # Using arccos(t/SAD) = π/2 - asin(t/SAD) = π/2 - γ:
    #   β - θ = -(π/2 - γ)   →   β = θ - π/2 + γ        (this branch)
    # The redundant conjugate β = θ + π/2 - γ gives the same parallel
    # ray from the opposite source position (β shifted by π + 2γ).
    beta = (theta - 0.5 * np.pi + gamma) % (2.0 * np.pi)           # wrap to [0, 2π)

    # Map β to fan-view fractional index (linspace 0..2π, endpoint=False).
    beta_idx = beta * (V_fan / (2.0 * np.pi))                      # in [0, V_fan)
    # Map γ to detector u and then to fractional detector index.
    u = SDD * torch.tan(gamma)                                     # (V_par, N_par)
    u_idx = u / fan_pitch + (N_det - 1) / 2.0

    # Validity: detector range only (γ is already restricted above).
    valid = valid & (u_idx >= 0) & (u_idx <= N_det - 1)

    # 2-D bilinear with periodic wrap in β and zero outside detector.
    v_lo = torch.floor(beta_idx).long() % V_fan
    v_hi = (v_lo + 1) % V_fan
    w_v = beta_idx - torch.floor(beta_idx)

    u_c = u_idx.clamp(0, N_det - 1)
    u_lo = torch.floor(u_c).long()
    u_hi = torch.clamp(u_lo + 1, 0, N_det - 1)
    w_u = u_c - u_lo.float()

    # fan_t[v, u] gather across (V_par, N_par) → (V_par, N_par).
    val_ll = fan_t[v_lo, u_lo]
    val_lh = fan_t[v_lo, u_hi]
    val_hl = fan_t[v_hi, u_lo]
    val_hh = fan_t[v_hi, u_hi]
    par_sino = (val_ll * (1 - w_v) * (1 - w_u)
                 + val_lh * (1 - w_v) * w_u
                 + val_hl * w_v * (1 - w_u)
                 + val_hh * w_v * w_u)
    par_sino = par_sino * valid.to(par_sino.dtype)
    return par_sino, par_angles, par_pitch


# ---------------------------------------------------------------------------
# Ramp filter
# ---------------------------------------------------------------------------

def filter_parallel_sinogram(
    parallel_sino: "torch.Tensor",
    par_pixel_pitch_mm: float,
    filter: str = "ram-lak",
) -> "torch.Tensor":
    """Apply a frequency-domain ramp (× window) filter row-by-row.

    The output has the same shape as the input. The filter is
    constructed at ``next_pow2(2·n_par_pixels)`` length to keep the
    FFT convolution non-cyclic, then the result is cropped back.
    """
    import torch
    if parallel_sino.ndim != 2:
        raise ValueError("parallel_sino must be 2-D (n_views, n_t)")
    V, N_t = parallel_sino.shape
    n_pad = _next_pow2(2 * N_t)

    sino = parallel_sino.to(torch.float32)
    # Pad each row to n_pad with zeros (last axis).
    padded = torch.nn.functional.pad(sino, (0, n_pad - N_t))
    spectrum = torch.fft.fft(padded, dim=-1)

    H = _make_filter(n_pad, filter, parallel_sino.device, torch.float32)
    # Scale by 1/pitch so the discrete ramp matches the continuous |ω|.
    # torch.fftfreq returns cycles/sample; dividing by pitch gives
    # cycles/length. Our mu is in cm^-1 (NIST convention), so the
    # filter must use cycles/cm. Hence multiply pitch_mm by 0.1 (the
    # _MM_TO_CM factor used by geometry.py: the line-integral kernel
    # already absorbs this on the forward side, so the inverse must
    # match to recover mu in cm^-1).
    _MM_TO_CM = 0.1
    H = H / float(par_pixel_pitch_mm * _MM_TO_CM)

    filt_spectrum = spectrum * H
    filt = torch.fft.ifft(filt_spectrum, dim=-1).real
    return filt[..., :N_t].contiguous()


# ---------------------------------------------------------------------------
# Parallel back projection
# ---------------------------------------------------------------------------

def parallel_back_project(
    filtered: "torch.Tensor",
    par_angles_rad: np.ndarray,
    par_pixel_pitch_mm: float,
    output_shape: Tuple[int, int],
    output_voxel_size_mm: Union[float, Tuple[float, float]] = None,
) -> "torch.Tensor":
    """Discrete parallel-beam back projection (fully vectorised).

        f(x, y) ≈ (π / n_par_views) · Σ_a q(θ_a, x cos θ_a + y sin θ_a)

    The (H, W, A) sample index tensor is built once and gathered into
    the filtered sinogram in a single broadcast operation. No Python
    loop over angles (reference doc gotcha #1).

    Parameters
    ----------
    filtered : (V_par, N_par) torch tensor
    par_angles_rad : (V_par,) ndarray
    par_pixel_pitch_mm : float
    output_shape : (Ny, Nx)
    output_voxel_size_mm : scalar or (dy, dx). Default = par_pixel_pitch_mm
        (isotropic, matches the iso-plane sampling pitch of the
        rebinned sinogram).
    """
    import torch
    V, N_t = filtered.shape
    if par_angles_rad.shape[0] != V:
        raise ValueError("par_angles_rad length must equal sinogram view dim")
    Ny, Nx = int(output_shape[0]), int(output_shape[1])
    if output_voxel_size_mm is None:
        dy = dx = float(par_pixel_pitch_mm)
    elif np.isscalar(output_voxel_size_mm):
        dy = dx = float(output_voxel_size_mm)
    else:
        dy, dx = (float(v) for v in output_voxel_size_mm)

    dev = filtered.device
    dtype = filtered.dtype

    # Centred pixel coordinates (mm).
    yv = (torch.arange(Ny, device=dev, dtype=dtype) - (Ny - 1) / 2.0) * dy
    xv = (torch.arange(Nx, device=dev, dtype=dtype) - (Nx - 1) / 2.0) * dx

    angles_t = torch.as_tensor(par_angles_rad, device=dev, dtype=dtype)
    cos_a = torch.cos(angles_t)                                    # (V,)
    sin_a = torch.sin(angles_t)                                    # (V,)

    # t = x cos θ + y sin θ, shape (Ny, Nx, V).
    t_phys = xv[None, :, None] * cos_a[None, None, :] + yv[:, None, None] * sin_a[None, None, :]
    t_idx = t_phys / par_pixel_pitch_mm + (N_t - 1) / 2.0

    valid = (t_idx >= 0) & (t_idx <= N_t - 1)
    t_c = t_idx.clamp(0, N_t - 1)
    idx_lo = torch.floor(t_c).long()
    idx_hi = (idx_lo + 1).clamp(0, N_t - 1)
    w_hi = t_c - idx_lo.float()

    angle_idx = torch.arange(V, device=dev).expand(Ny, Nx, V)
    vals_lo = filtered[angle_idx, idx_lo]
    vals_hi = filtered[angle_idx, idx_hi]
    vals = vals_lo * (1.0 - w_hi) + vals_hi * w_hi
    vals = vals * valid.to(dtype)

    # Sum over angles, scale by π / V. (NOT clipped to ≥ 0 — see gotcha #5.)
    return vals.sum(dim=-1) * (float(np.pi) / V)


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def fbp_2d(
    fan_sinogram_p: np.ndarray,
    fan_geometry: MultiAngleFanBeam2D,
    output_shape: Tuple[int, int],
    output_voxel_size_mm: Union[float, Tuple[float, float], None] = None,
    filter: str = "ram-lak",
    n_par_views: Optional[int] = None,
    n_par_pixels: Optional[int] = None,
    par_pixel_pitch_mm: Optional[float] = None,
    backend: str = "pytorch",
    device=None,
    return_intermediate: bool = False,
):
    """One-shot 2-D fan-beam filtered back projection.

    Parameters
    ----------
    fan_sinogram_p : ndarray, shape ``fan_geometry.sinogram_shape``
        Fan-beam sinogram in the **line-integral domain**
        ``p = -ln(I/I0)`` (the standard output of ``sinogram.py``).
    fan_geometry : MultiAngleFanBeam2D
    output_shape : (Ny, Nx)
    output_voxel_size_mm : optional, defaults to the iso-plane parallel
        pitch (so output pixels match the detector resolution at iso).
    filter : one of ``'ram-lak'``, ``'shepp-logan'``, ``'hamming'``,
        ``'cosine'``, ``'hann'``.
    n_par_views, n_par_pixels, par_pixel_pitch_mm : rebinning grid
        overrides. Defaults follow ``_resolve_parallel_grid``.
    backend : ``'pytorch'`` (default; CUDA if available else CPU torch)
        or ``'cpu'`` (forces a torch CPU tensor; still uses the same
        numerical code path — pytorch's CPU FFT/gather are used).
    return_intermediate : if True, returns a dict with the parallel
        sinogram and the filtered sinogram in addition to the recon.

    Returns
    -------
    recon : ndarray, shape ``output_shape``, dtype float32.
        The reconstructed attenuation map. Values are **not clipped**
        to be ≥ 0; FBP naturally produces small negatives at edges.
    """
    import torch
    if filter not in _FILTER_NAMES:
        raise ValueError(
            f"Unknown filter {filter!r}; expected one of {_FILTER_NAMES}"
        )
    if backend == "pytorch":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
    elif backend == "cpu":
        device = "cpu"
    else:
        raise ValueError(f"Unknown backend {backend!r}; expected 'cpu' or 'pytorch'.")

    par_sino, par_angles, par_pitch = rebin_fan_to_parallel(
        fan_sinogram_p, fan_geometry,
        n_par_views=n_par_views, n_par_pixels=n_par_pixels,
        par_pixel_pitch_mm=par_pixel_pitch_mm, device=device,
    )
    filtered = filter_parallel_sinogram(par_sino, par_pitch, filter=filter)
    recon_t = parallel_back_project(
        filtered, par_angles, par_pitch,
        output_shape, output_voxel_size_mm,
    )
    recon = recon_t.detach().cpu().numpy().astype(np.float32)

    if return_intermediate:
        return {
            "recon": recon,
            "parallel_sino": par_sino.detach().cpu().numpy(),
            "parallel_angles_rad": par_angles,
            "parallel_pixel_pitch_mm": par_pitch,
            "filtered_sino": filtered.detach().cpu().numpy(),
        }
    return recon
