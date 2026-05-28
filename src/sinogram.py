"""
Sinogram generation for fan-beam (2D) and cone-beam (3D) CT geometries.

A *sinogram* is the stack of detector readings collected across all views
of a CT scan, in the natural pre-reconstruction form. We support two
output domains:

- Intensity domain ``I / I0`` in (0, 1] (the raw transmission ratio).
- Line-integral domain ``p = -ln(I / I0)`` (the standard input to FBP,
  FDK, OSEM). This is the default.

Pipelines composed here
-----------------------
1. Forward projection: monoenergetic, or polychromatic (summing
   ``w_i exp(-A_i mu)`` across bins via ``spectrum.get_spectrum``).
2. Optional scatter: Boone-style Gaussian smoothing of the absorbed
   fraction on the detector, applied per view (we do **not** smear
   across the view axis — scatter is intrinsically per-acquisition).
3. Optional quantum noise: transmission Poisson on the intensity, with
   per-pixel mean ``N0 * I/I0``.
4. Optional log transform: ``-ln(clip(I, eps, None))``.

The line-integral output is the noise-free quantity any reconstruction
algorithm assumes. With ``add_noise=True``, the log-transformed signal
is no longer Poisson but approximately heteroscedastic Gaussian with
variance ``1/N_i`` (see reference_for_xray_ct.md §3): high-dose CT
tolerates this; low-dose CT requires a transmission-aware iterative
reconstruction (the OSEM stage will revisit this).

Simplifying assumptions
-----------------------
- Detector quantum efficiency = 100 % (``N0`` is the effective absorbed
  count, not the incident).
- Per-view scatter is independent across views (no inter-view correlation).
- Scatter magnitude is set to the requested SPR at *each view's* mean
  primary intensity, not a global SPR for the whole sinogram.
- No detector blur (MTF), no electronic readout noise, no
  scatter-energy down-shift.

References
----------
- Boone & Seibert, "An accurate method for computer-generating tungsten
  anode x-ray spectra...", Med. Phys. 13, 1986 (Gaussian-kernel scatter
  primitive).
- Andersen & Kak, "SART", *Ultrasonic Imaging* 1984 (log-transform → linear
  iterative recon path, see reference_for_xray_ct.md §3).
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .multi_angle_geometry import MultiAngleConeBeam3D, MultiAngleFanBeam2D
from .mu_lookup import mu
from .noise import add_poisson_noise
from .physics import _resolve_torch_device


# Clip floor on intensity before -log to avoid -inf when a pixel sees zero
# transmission. 1e-9 corresponds to a line integral cap of about 20.7,
# i.e. about 200 cm of water at 100 keV — well beyond any clinical path.
_EPS_INTENSITY = 1e-9


# ---------------------------------------------------------------------------
# Monoenergetic forward projection
# ---------------------------------------------------------------------------

def forward_project_mono(
    mu_volume: np.ndarray,
    geometry: Union[MultiAngleFanBeam2D, MultiAngleConeBeam3D],
    backend: str = "pytorch",
    device=None,
    step_mm: Optional[float] = None,
    view_chunk: Optional[int] = None,
) -> np.ndarray:
    """
    Monoenergetic forward projection → ``I / I0`` sinogram.

    Parameters
    ----------
    mu_volume : ndarray
        Linear attenuation coefficient at the energy of interest (cm^-1).
        Shape must match ``geometry.volume_shape_2d`` (fan-beam) or
        ``geometry.volume_shape`` (cone-beam).
    geometry : MultiAngleFanBeam2D | MultiAngleConeBeam3D
    backend : {'cpu', 'pytorch'}
    device  : torch.device or str, optional (pytorch backend only)
    step_mm : float, optional
        Ray-sampling step. Default = ``0.5 * min(voxel_size)``.

    Returns
    -------
    intensity : ndarray, shape = geometry.sinogram_shape
        ``I / I0`` in (0, 1].
    """
    if backend == "cpu":
        line_int = geometry.line_integral_numpy(
            np.asarray(mu_volume, dtype=np.float32), step_mm
        )
    elif backend == "pytorch":
        import torch
        dev = _resolve_torch_device(device)
        mu_t = torch.as_tensor(mu_volume, dtype=torch.float32, device=dev)
        line_int = geometry.line_integral_torch(
            mu_t, step_mm, view_chunk=view_chunk
        ).detach().cpu().numpy()
    else:
        raise ValueError(f"Unknown backend {backend!r}; expected 'cpu' or 'pytorch'.")
    return np.exp(-line_int).astype(np.float32)


# ---------------------------------------------------------------------------
# Polychromatic forward projection
# ---------------------------------------------------------------------------

def forward_project_polychromatic(
    label_volume: np.ndarray,
    organ_map: dict,
    spectrum: Tuple[np.ndarray, np.ndarray],
    geometry: Union[MultiAngleFanBeam2D, MultiAngleConeBeam3D],
    backend: str = "pytorch",
    device=None,
    step_mm: Optional[float] = None,
    view_chunk: Optional[int] = None,
) -> np.ndarray:
    """
    Polychromatic forward projection → effective ``I / I0`` sinogram.

        I_eff / I0 = sum_i w_i * exp(- integral mu(E_i) ds )

    This is the "weighted sum of exponentials", not "exponential of the
    weighted sum" — the order is physically essential and produces the
    beam-hardening signature (effective µ drops with thickness).

    The PyTorch backend builds the ``(n_bins, *volume)`` µ stack via
    fancy indexing into a small ``(n_bins, n_labels)`` table, then casts
    all bins across all views in a single ``_ray_cast_torch`` call
    leveraging the leading bin batch dim. The fan-beam variant adds the
    Nz=2 wrapping internally.
    """
    energies, weights = spectrum
    energies = np.asarray(energies, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if energies.shape != weights.shape:
        raise ValueError("spectrum energies and weights must have equal shape")

    max_label = int(label_volume.max())
    mu_table = np.zeros((len(energies), max_label + 1), dtype=np.float32)
    for label, material in organ_map.items():
        if 0 <= label <= max_label:
            mu_table[:, label] = mu(material, energies)

    if backend == "pytorch":
        import torch
        dev = _resolve_torch_device(device)
        label_t = torch.as_tensor(label_volume.astype(np.int64), device=dev)
        mu_table_t = torch.as_tensor(mu_table, dtype=torch.float32, device=dev)
        weights_t = torch.as_tensor(weights, dtype=torch.float32, device=dev)
        mu_stack = mu_table_t[:, label_t]
        # mu_stack shape: (n_bins, *volume_shape) — leading bin axis is the
        # batch dim handled by _ray_cast_torch.
        line_int_stack = geometry.line_integral_torch(
            mu_stack, step_mm, view_chunk=view_chunk
        )
        # line_int_stack shape: (n_bins, *sinogram_shape)
        I_stack = torch.exp(-line_int_stack)
        w_shape = (-1,) + (1,) * (I_stack.dim() - 1)
        I_eff = (weights_t.view(*w_shape) * I_stack).sum(dim=0)
        return I_eff.detach().cpu().numpy().astype(np.float32)

    if backend != "cpu":
        raise ValueError(f"Unknown backend {backend!r}; expected 'cpu' or 'pytorch'.")

    # CPU: loop over bins (numpy mu lookup is O(N voxels) per bin).
    I_eff = None
    for i, w in enumerate(weights):
        if w <= 0:
            continue
        mu_vol = mu_table[i][label_volume].astype(np.float32, copy=False)
        line_int = geometry.line_integral_numpy(mu_vol, step_mm)
        I_bin = np.exp(-line_int)
        contrib = w * I_bin
        I_eff = contrib if I_eff is None else (I_eff + contrib)
    return I_eff.astype(np.float32)


# ---------------------------------------------------------------------------
# Scatter (per-view application)
# ---------------------------------------------------------------------------

def apply_scatter(I_sinogram: np.ndarray,
                   sigma_mm: float,
                   detector_pitch_mm: Union[float, Tuple[float, float]],
                   spr: float = 0.0) -> np.ndarray:
    """
    Boone-style Gaussian-kernel scatter applied independently per view.

    The 2-D sinogram ``(n_views, n_det)`` is treated as ``n_views``
    independent 1-D detector readings; the 3-D sinogram
    ``(n_views, n_row, n_col)`` is treated as ``n_views`` independent
    2-D detector images. Within each view, scatter is generated from
    the absorbed fraction ``1 - I_view``, smoothed by a Gaussian of
    width ``sigma_mm`` (in pixel units = ``sigma_mm / pitch``), and
    scaled so its mean equals ``spr * mean(I_view)``.

    Parameters
    ----------
    I_sinogram : ndarray
        Primary intensity sinogram (in [0, 1]).
    sigma_mm : float
        Gaussian standard deviation in mm.
    detector_pitch_mm : float or (row_pitch_mm, col_pitch_mm)
        Detector pixel pitch. For 2D sinogram, scalar = 1D pitch.
        For 3D sinogram, length-2 tuple.
    spr : float
        Target scatter-to-primary ratio per view.

    Returns
    -------
    I_total : ndarray, same shape as input. I_primary + I_scatter.
    """
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    if spr < 0:
        raise ValueError(f"spr must be >= 0, got {spr}")
    if spr == 0:
        return I_sinogram.astype(np.float32, copy=True)
    if sigma_mm <= 0:
        raise ValueError(f"sigma_mm must be > 0, got {sigma_mm}")

    out = I_sinogram.astype(np.float32, copy=True)

    if I_sinogram.ndim == 2:
        if not np.isscalar(detector_pitch_mm):
            raise ValueError("2-D sinogram needs scalar detector_pitch_mm")
        sigma_pix = float(sigma_mm) / float(detector_pitch_mm)
        for v in range(I_sinogram.shape[0]):
            prim = I_sinogram[v].astype(np.float64)
            mean_prim = float(prim.mean())
            shape_v = gaussian_filter1d(1.0 - prim, sigma=sigma_pix)
            mean_shape = float(shape_v.mean())
            if mean_shape < 1e-12 or mean_prim < 1e-12:
                continue
            scatter = spr * mean_prim * shape_v / mean_shape
            out[v] = (prim + scatter).astype(np.float32)
        return out

    if I_sinogram.ndim == 3:
        if np.isscalar(detector_pitch_mm):
            pitch_r = pitch_c = float(detector_pitch_mm)
        else:
            pitch_r, pitch_c = (float(p) for p in detector_pitch_mm)
        sigma_pix = (sigma_mm / pitch_r, sigma_mm / pitch_c)
        for v in range(I_sinogram.shape[0]):
            prim = I_sinogram[v].astype(np.float64)
            mean_prim = float(prim.mean())
            shape_v = gaussian_filter(1.0 - prim, sigma=sigma_pix)
            mean_shape = float(shape_v.mean())
            if mean_shape < 1e-12 or mean_prim < 1e-12:
                continue
            scatter = spr * mean_prim * shape_v / mean_shape
            out[v] = (prim + scatter).astype(np.float32)
        return out

    raise ValueError(f"sinogram ndim must be 2 (fan-beam) or 3 (cone-beam), got {I_sinogram.ndim}")


# ---------------------------------------------------------------------------
# Line-integral conversion
# ---------------------------------------------------------------------------

def to_line_integrals(I_sinogram: np.ndarray,
                       eps: float = _EPS_INTENSITY) -> np.ndarray:
    """``p = -ln(clip(I, eps, None))``. Negative samples (Poisson outcomes
    above the no-attenuation mean) are not clipped to 1 — let the upstream
    reconstruction decide. The sole guard is against ``log(0)``."""
    I_clipped = np.clip(np.asarray(I_sinogram, dtype=np.float32),
                        eps, None)
    return -np.log(I_clipped).astype(np.float32)


# ---------------------------------------------------------------------------
# High-level entry points (compose forward projection + scatter + noise)
# ---------------------------------------------------------------------------

def generate_sinogram_2d(
    *,
    mu_volume: Optional[np.ndarray] = None,
    label_volume: Optional[np.ndarray] = None,
    organ_map: Optional[dict] = None,
    spectrum: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    geometry: MultiAngleFanBeam2D,
    add_scatter: bool = False,
    scatter_sigma_mm: float = 5.0,
    scatter_spr: float = 0.2,
    add_noise: bool = False,
    N0_photons_per_pixel: float = 1e5,
    rng: Optional[np.random.Generator] = None,
    return_intensity: bool = False,
    backend: str = "pytorch",
    device=None,
    step_mm: Optional[float] = None,
    view_chunk: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a 2D fan-beam sinogram.

    Exactly one of:
      - ``mu_volume`` (monoenergetic, direct µ map)
      - ``label_volume`` + ``organ_map`` + ``spectrum`` (polychromatic)

    must be provided. Optional scatter and noise are applied **in the
    intensity domain** before optionally taking the log. The default
    return is line integrals ``p = -ln(I)`` because that is what the
    reconstruction stages consume.
    """
    if (mu_volume is None) == (label_volume is None):
        raise ValueError("Provide exactly one of mu_volume (mono) or "
                         "label_volume+organ_map+spectrum (poly).")

    if mu_volume is not None:
        I = forward_project_mono(mu_volume, geometry, backend=backend,
                                  device=device, step_mm=step_mm,
                                  view_chunk=view_chunk)
    else:
        if organ_map is None or spectrum is None:
            raise ValueError("label_volume requires both organ_map and spectrum")
        I = forward_project_polychromatic(
            label_volume, organ_map, spectrum, geometry,
            backend=backend, device=device, step_mm=step_mm,
            view_chunk=view_chunk,
        )

    if add_scatter and scatter_spr > 0:
        I = apply_scatter(I, sigma_mm=scatter_sigma_mm,
                           detector_pitch_mm=geometry.detector_pixel_size_mm,
                           spr=scatter_spr)
    if add_noise:
        I = add_poisson_noise(I, N0_photons_per_pixel=N0_photons_per_pixel, rng=rng)

    if return_intensity:
        return I.astype(np.float32)
    return to_line_integrals(I)


def generate_sinogram_3d(
    *,
    mu_volume: Optional[np.ndarray] = None,
    label_volume: Optional[np.ndarray] = None,
    organ_map: Optional[dict] = None,
    spectrum: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    geometry: MultiAngleConeBeam3D,
    add_scatter: bool = False,
    scatter_sigma_mm: float = 5.0,
    scatter_spr: float = 0.2,
    add_noise: bool = False,
    N0_photons_per_pixel: float = 1e5,
    rng: Optional[np.random.Generator] = None,
    return_intensity: bool = False,
    backend: str = "pytorch",
    device=None,
    step_mm: Optional[float] = None,
    view_chunk: Optional[int] = None,
) -> np.ndarray:
    """3D cone-beam (CBCT) sinogram. Same options and semantics as
    ``generate_sinogram_2d``. ``view_chunk`` controls how many views
    are processed per GPU kernel call (default = all at once; reduce
    for memory-constrained runs)."""
    if (mu_volume is None) == (label_volume is None):
        raise ValueError("Provide exactly one of mu_volume (mono) or "
                         "label_volume+organ_map+spectrum (poly).")

    if mu_volume is not None:
        I = forward_project_mono(mu_volume, geometry, backend=backend,
                                  device=device, step_mm=step_mm,
                                  view_chunk=view_chunk)
    else:
        if organ_map is None or spectrum is None:
            raise ValueError("label_volume requires both organ_map and spectrum")
        I = forward_project_polychromatic(
            label_volume, organ_map, spectrum, geometry,
            backend=backend, device=device, step_mm=step_mm,
            view_chunk=view_chunk,
        )

    if add_scatter and scatter_spr > 0:
        I = apply_scatter(I, sigma_mm=scatter_sigma_mm,
                           detector_pitch_mm=geometry.detector_pixel_size_mm,
                           spr=scatter_spr)
    if add_noise:
        I = add_poisson_noise(I, N0_photons_per_pixel=N0_photons_per_pixel, rng=rng)

    if return_intensity:
        return I.astype(np.float32)
    return to_line_integrals(I)
