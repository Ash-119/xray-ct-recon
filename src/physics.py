"""
Beer-Lambert forward projection.

# Shared module - source of truth: xray-projection-sim/src/physics.py

The Beer-Lambert law for X-ray transmission through inhomogeneous matter:

    I(detector) = I0 * exp( -integral over ray of mu(s) ds )

where ``mu`` is the linear attenuation coefficient (1/cm) at the photon
energy of interest, and the integral is taken along the geometric ray from
source to detector pixel. This module evaluates the right-hand side given
a voxelized ``mu`` map and a ``Geometry`` instance.

Two backends:
    backend='cpu'      — numpy / scipy.ndimage
    backend='pytorch'  — torch tensors, auto-detects CUDA; falls back to
                          CPU tensor if no GPU is available.

The CPU and GPU paths produce numerically identical results to within
floating-point precision (parity test in tests/test_beer_lambert.py).

Physics
-------
Beer-Lambert: I/I0 = exp(-L)  with  L = sum_i mu_i ds_i
   - mu is in 1/cm; ds in cm; L is dimensionless.
   - Output I/I0 is in (0, 1] (well, very close to 0 for thick high-Z paths).

PET <-> X-ray bridge
--------------------
PET attenuation correction reuses this same primitive:
   - In PET we forward-project a 511 keV mu map along each line-of-response
     (LOR) and the resulting attenuation factor (exp(-L)) is applied as a
     correction to the measured coincidence counts.
   - In diagnostic X-ray we forward-project the same primitive at each
     bin of a polychromatic spectrum (see notebook 03) and accumulate.
   - The mu-vs-energy curve differs (~0.10 cm^-1 at 511 keV vs ~0.18 at
     100 keV for soft tissue), but the integral is the same operation.

Multi-view extension hook
-------------------------
The PyTorch ray-cast kernel in geometry.py uses ellipsis-style array ops
and handles arbitrary leading batch dimensions. To extend to N-view
projections for CT-style acquisitions, write a `MultiAngleGeometry`
whose `line_integral_torch` returns a tensor with shape
(Nview, Ny_det, Nx_det) instead of (Ny_det, Nx_det).
`project_single_energy` will pass this through unchanged.
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np


# Module-level latch so the "no CUDA, falling back to CPU" warning fires
# only once per process even if many tests / cells trigger backend='pytorch'.
_TORCH_NO_CUDA_WARNED = False


def project_single_energy(mu_volume: np.ndarray,
                          geometry,
                          backend: str = "cpu",
                          step_mm: Optional[float] = None,
                          device=None) -> np.ndarray:
    """
    Beer-Lambert single-energy forward projection.

        I = I0 * exp( - integral over voxels of mu * path_length )

    Parameters
    ----------
    mu_volume : ndarray, shape (Nz, Ny, Nx), float
        Linear attenuation coefficient at the energy of interest (1/cm).
        Build this from a label volume via ``mu_lookup.mu_map_from_labels``.
    geometry : Geometry
        ``ParallelBeamGeometry`` or ``PointSourceGeometry`` (or any future
        subclass that implements ``line_integral_numpy`` and
        ``line_integral_torch``).
    backend : {"cpu", "pytorch"}
        Compute backend.
    step_mm : float, optional
        Ray-sampling step in mm. Default = half the smallest voxel size
        (2x oversampling). Ignored by axis-aligned ``ParallelBeamGeometry``.
    device : torch.device or str, optional
        Only used when backend='pytorch'. If None, picks 'cuda' when
        available else 'cpu'.

    Returns
    -------
    intensity : ndarray, shape == geometry.detector_shape
        I / I0 in (0, 1]. Always returned as numpy regardless of backend.
    """
    if backend == "cpu":
        return _project_numpy(mu_volume, geometry, step_mm)
    if backend == "pytorch":
        return _project_torch(mu_volume, geometry, step_mm, device)
    raise ValueError(f"Unknown backend {backend!r}; expected 'cpu' or 'pytorch'.")


# ---------------------------------------------------------------------------
# numpy backend
# ---------------------------------------------------------------------------

def _project_numpy(mu_volume, geometry, step_mm):
    line_int = geometry.line_integral_numpy(mu_volume, step_mm)
    # exp(-L); clip to avoid overflow on huge L (e.g. all-bone thick slab).
    return np.exp(-line_int)


# ---------------------------------------------------------------------------
# PyTorch backend
# ---------------------------------------------------------------------------

def _resolve_torch_device(device):
    """Resolve a torch device, with one-time fallback warning."""
    import torch
    global _TORCH_NO_CUDA_WARNED
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if not _TORCH_NO_CUDA_WARNED:
        warnings.warn(
            "physics.project_single_energy(backend='pytorch'): "
            "CUDA not available; PyTorch backend running on CPU tensor "
            "(slower than backend='cpu' for axis-aligned cases). "
            "Set backend='cpu' to silence."
        )
        _TORCH_NO_CUDA_WARNED = True
    return torch.device("cpu")


def _project_torch(mu_volume, geometry, step_mm, device):
    import torch
    dev = _resolve_torch_device(device)
    mu_t = torch.as_tensor(mu_volume, dtype=torch.float32, device=dev)
    line_int = geometry.line_integral_torch(mu_t, step_mm)
    intensity = torch.exp(-line_int)
    return intensity.detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Polychromatic projection
# ---------------------------------------------------------------------------

def project_polychromatic(label_volume: np.ndarray,
                          spectrum: tuple,
                          geometry,
                          organ_map: dict,
                          backend: str = "cpu",
                          step_mm: Optional[float] = None,
                          device=None) -> np.ndarray:
    """
    Polychromatic Beer-Lambert forward projection.

    For each energy bin E_i with weight w_i, we compute

        I_i / I0 = exp( - integral mu(E_i) ds )

    and accumulate

        I_eff / I0 = sum_i  w_i * (I_i / I0).

    **This is not the same as ``exp(-sum_i w_i * line_integral)``** — the
    weighted sum of exponentials, not the exponential of the weighted sum.
    The order of operations is physically essential: high-energy photons
    preferentially survive thick absorbers, so the effective transmission
    is dominated by the harder photons after a thick path. That's beam
    hardening (the same physical origin as cupping artifacts in CT).

    Parameters
    ----------
    label_volume : ndarray, integer dtype
        Voxelized phantom labels.
    spectrum : tuple of (energies_keV, weights)
        Output of ``spectrum.get_spectrum(kVp)``. Weights must sum to ~1.
    geometry : Geometry
        Parallel-beam or point-source geometry. Both line_integral_*
        methods are expected to accept a leading n_bins batch dim on
        their mu_tensor argument (already supported by current
        implementations after the Stage 4 refactor).
    organ_map : dict
        ``{label_int: material_key}`` mapping for mu lookups.
    backend : {"cpu", "pytorch"}
        CPU backend loops over bins (numpy mu lookup per bin).
        PyTorch backend builds the full ``(n_bins, Nz, Ny, Nx)`` mu stack
        on the device via fancy indexing into a small ``(n_bins, n_labels)``
        mu table, then projects all bins in one batched kernel call.

    Returns
    -------
    intensity : ndarray, shape == geometry.detector_shape
        Effective I/I0 after summing weighted contributions over the bins.
    """
    energies, weights = spectrum
    energies = np.asarray(energies, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if energies.shape != weights.shape:
        raise ValueError("spectrum energies and weights must have equal shape")

    # Pre-compute (n_bins, max_label+1) mu table once.
    from .mu_lookup import mu
    max_label = int(label_volume.max())
    mu_table = np.zeros((len(energies), max_label + 1), dtype=np.float32)
    for label, material in organ_map.items():
        if label > max_label or label < 0:
            continue
        mu_table[:, label] = mu(material, energies)

    if backend == "cpu":
        return _polychromatic_numpy(label_volume, mu_table, weights, geometry, step_mm)
    if backend == "pytorch":
        return _polychromatic_torch(label_volume, mu_table, weights, geometry, step_mm, device)
    raise ValueError(f"Unknown backend {backend!r}; expected 'cpu' or 'pytorch'.")


def _polychromatic_numpy(label_volume, mu_table, weights, geometry, step_mm):
    """CPU: loop over bins. The vectorised alternative (build full mu_stack
    in numpy) wastes RAM with no speed gain — numpy reductions on a
    (n_bins, Nz, Ny, Nx) tensor are not noticeably faster than per-bin
    on commodity hardware."""
    I_eff = None
    for i, w in enumerate(weights):
        if w <= 0:
            continue
        mu_vol = mu_table[i][label_volume].astype(np.float32, copy=False)
        line_int = geometry.line_integral_numpy(mu_vol, step_mm)
        I_bin = np.exp(-line_int)
        contrib = w * I_bin
        I_eff = contrib if I_eff is None else (I_eff + contrib)
    return I_eff


def _polychromatic_torch(label_volume, mu_table, weights, geometry, step_mm, device):
    """GPU: build mu_stack on device via mu_table[label_volume], then batch
    the line integral across n_bins in one kernel call.

    Memory: float32 mu_stack uses ``n_bins * volume_bytes``. For 20-bin
    Digimouse this is 20 * 313 MB = 6.3 GB — fits on 12+ GB GPUs.
    """
    import torch
    dev = _resolve_torch_device(device)

    label_t = torch.as_tensor(label_volume.astype(np.int64), device=dev)
    mu_table_t = torch.as_tensor(mu_table, dtype=torch.float32, device=dev)
    weights_t = torch.as_tensor(weights, dtype=torch.float32, device=dev)

    # mu_stack[i, z, y, x] = mu_table[i, label_volume[z, y, x]]
    mu_stack = mu_table_t[:, label_t]  # (n_bins, Nz, Ny, Nx)

    line_int_stack = geometry.line_integral_torch(mu_stack, step_mm)
    # shape: (n_bins, *detector_shape)

    I_stack = torch.exp(-line_int_stack)
    # Reshape weights for broadcasting across detector dims.
    w_shape = (-1,) + (1,) * (I_stack.dim() - 1)
    I_eff = (weights_t.view(*w_shape) * I_stack).sum(dim=0)
    return I_eff.detach().cpu().numpy()
