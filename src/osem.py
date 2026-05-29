"""
OSEM iterative reconstruction for transmission CT (X-ray).

This is the **transmission**-CT adaptation of OSEM (Hudson & Larkin
1994). It is NOT a direct copy of the multiplicative PET OSEM update
(Lange-Carson 1984 §3 distinguishes the two):

- PET measurements are Poisson counts on emission activity; the
  ML-EM update is a multiplicative ratio ``A^T (y / A x) / A^T(1)``.
- X-ray measurements are intensities ``I = I_0 exp(-A μ)`` with Poisson
  on the photon count; after the log transform ``p = -ln(I/I_0)`` the
  noise on ``p`` is heteroscedastic Gaussian (variance ≈ 1/N), so the
  appropriate update is **weighted least-squares**, not a ratio.

This module implements **Recipe A from reference_for_xray_ct.md §3**:
work directly in line-integral space and use the **doubly-normalised
OS-SART** update of Andersen & Kak 1984. For a subset ``s`` of views::

    μ ← μ + λ · A^T_s ( W_s (p_s − A_s μ) / r_s ) / ( A^T_s W_s )

with

- ``A`` the forward projector, ``A^T`` the back projector,
- ``W_s`` a diagonal weight matrix (``W_ii = exp(−p_i) ∝ N_i`` for
  proper WLS, ``W = I`` for plain OS-SART),
- ``r_s = A_s 1`` the row-sum = ray length through the volume.
  Dividing the residual by ``r_s`` converts the line-integral
  residual (units of μ × cm) into a per-unit-length residual (units
  of μ) — without this step the additive update has the wrong units
  and oscillates between zero and a large positive value rather than
  converging.
- ``A^T_s W_s`` the column-sum = per-voxel sensitivity.
- ``λ`` a relaxation parameter ≤ 1.

The non-negativity constraint ``μ ≥ 0`` is enforced after each subset
update.

Subset ordering uses the **interleaved scheme**
``subset_s = views[s::n_subsets]`` (reference doc gotcha #2). This is
strictly better than contiguous subsets for the same convergence rate.

For 2-D fan-beam we rebin the measured sinogram to parallel ONCE at
the start, then iterate entirely in parallel space (forward = parallel
projection, backward = parallel back projection from ``fbp_2d``). For
3-D cone-beam we use the cone-beam forward (``line_integral_torch``)
and a simple unweighted back-projector adapted from ``fdk_back_project``
(no ``(SAD/s)²`` weight — that weight is part of the FDK analytic
inverse, not the matched adjoint OSEM needs).

References
----------
- Hudson & Larkin, "Accelerated image reconstruction using ordered
  subsets of projection data", IEEE TMI 13(4):601-609, 1994.
- Lange & Carson, "EM Reconstruction Algorithms for Emission and
  Transmission Tomography", J. Comp. Asst. Tomography 8(2):306-316,
  1984. §3 distinguishes emission vs transmission EM updates.
- Andersen & Kak, "Simultaneous algebraic reconstruction technique
  (SART)", Ultrason. Imaging 6(1):81-94, 1984.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .fbp_2d import parallel_back_project, rebin_fan_to_parallel
from .geometry import _ray_cast_torch
from .multi_angle_geometry import MultiAngleConeBeam3D, MultiAngleFanBeam2D


# ---------------------------------------------------------------------------
# Subset assignment
# ---------------------------------------------------------------------------

def _interleaved_subsets(n_views: int, n_subsets: int) -> list:
    """Return ``n_subsets`` arrays of view indices.

    Subset ``s`` gets views ``[s, s+n_subsets, s+2*n_subsets, ...]``.
    This interleaved scheme is strictly better than the contiguous
    scheme (see reference_for_xray_ct.md gotcha #2): consecutive
    subset updates see angles spread evenly around the orbit.
    """
    if n_subsets < 1 or n_subsets > n_views:
        raise ValueError(
            f"n_subsets must be in [1, n_views={n_views}]; got {n_subsets}"
        )
    return [np.arange(s, n_views, n_subsets) for s in range(n_subsets)]


# ---------------------------------------------------------------------------
# 2-D OSEM: parallel forward projector
# ---------------------------------------------------------------------------

def _parallel_forward_2d(mu_2d, par_angles_rad, par_pixel_pitch_mm,
                          n_par_pixels: int,
                          voxel_size_mm,
                          step_mm: Optional[float] = None):
    """Parallel-beam forward projection.

    For each parallel angle θ and detector offset t::

        p(θ, t) = ∫ μ(t cos θ - s sin θ, t sin θ + s cos θ) ds

    Implementation: construct a ``(V, N_par, 3)`` tensor of ray starts,
    directions, and lengths in (z, y, x) world coordinates, then call
    ``_ray_cast_torch`` with the existing z-doubled wrapping (Nz = 2)
    used by ``MultiAngleFanBeam2D``. All angles and detector pixels
    are batched in a single kernel call.
    """
    import torch
    par_angles_rad = np.asarray(par_angles_rad, dtype=np.float64)
    V = par_angles_rad.shape[0]
    N_par = int(n_par_pixels)
    pitch = float(par_pixel_pitch_mm)

    Ny, Nx = mu_2d.shape[-2:]
    if np.isscalar(voxel_size_mm):
        dy = dx = float(voxel_size_mm)
    else:
        dy, dx = (float(v) for v in voxel_size_mm)
    dz_dummy = max(dy, dx)

    # Ray length: span the full volume diagonal, with safety margin.
    diag_mm = float(np.sqrt((Ny * dy) ** 2 + (Nx * dx) ** 2))
    L_half_mm = 0.6 * diag_mm                              # 20 % margin

    t_offsets = (np.arange(N_par) - (N_par - 1) / 2.0) * pitch   # (N_par,)
    cos_a = np.cos(par_angles_rad)                               # (V,)
    sin_a = np.sin(par_angles_rad)                               # (V,)

    # For each (v, n): start = (t cos θ + L sin θ, t sin θ - L cos θ),
    # direction = (-sin θ, cos θ), length = 2 L.
    # In (z, y, x): z = 0, y = t sin θ - L cos θ, x = t cos θ + L sin θ.
    # dir = (0, cos θ, -sin θ).
    starts = np.zeros((V, N_par, 3), dtype=np.float64)
    starts[..., 1] = t_offsets[None, :] * sin_a[:, None] - L_half_mm * cos_a[:, None]
    starts[..., 2] = t_offsets[None, :] * cos_a[:, None] + L_half_mm * sin_a[:, None]

    dirs = np.zeros((V, N_par, 3), dtype=np.float64)
    dirs[..., 1] = cos_a[:, None] * np.ones_like(t_offsets)[None, :]
    dirs[..., 2] = -sin_a[:, None] * np.ones_like(t_offsets)[None, :]
    # already unit norm

    lens = np.full((V, N_par), 2.0 * L_half_mm, dtype=np.float64)

    # Wrap the 2-D mu as a Nz=2 z-stack so _ray_cast_torch accepts it
    # (same trick MultiAngleFanBeam2D uses).
    if mu_2d.ndim == 2:
        mu_3d = mu_2d.unsqueeze(0).expand(2, -1, -1).contiguous()
    else:
        mu_3d = mu_2d   # already wrapped
    voxel_3d = (dz_dummy, dy, dx)
    volume_3d = (2, Ny, Nx)

    return _ray_cast_torch(mu_3d, starts, dirs, lens,
                            voxel_3d, volume_3d, step_mm)


# ---------------------------------------------------------------------------
# 2-D OSEM: total-variation smoothing step
# ---------------------------------------------------------------------------

def _tv_grad_step_2d(mu, lam: float, eps: float = 1e-6):
    """One gradient-descent step of a smooth isotropic TV penalty.

    TV(μ) = Σ √(|∇μ|² + ε); minimising it shrinks small wiggles
    while preserving edges. The gradient is
    ``-div(∇μ / √(|∇μ|² + ε))``; one step of ``μ ← μ - λ ∇TV``
    yields ``μ ← μ + λ · div(∇μ / mag)`` (signs cancel).
    """
    import torch
    # Forward differences with zero-extended boundary.
    dy = torch.zeros_like(mu)
    dx = torch.zeros_like(mu)
    dy[:-1, :] = mu[1:, :] - mu[:-1, :]
    dx[:, :-1] = mu[:, 1:] - mu[:, :-1]
    mag = torch.sqrt(dy ** 2 + dx ** 2 + eps)
    ny = dy / mag
    nx = dx / mag
    # Divergence (backward differences, matching adjoint of fwd diff).
    div = torch.zeros_like(mu)
    div[1:, :]  += ny[1:, :]  - ny[:-1, :]
    div[:, 1:]  += nx[:, 1:]  - nx[:, :-1]
    return (mu + lam * div).clamp_min(0)


# ---------------------------------------------------------------------------
# 2-D OSEM: high-level entry point
# ---------------------------------------------------------------------------

def osem_2d(
    sinogram_2d: np.ndarray,
    geometry: MultiAngleFanBeam2D,
    n_subsets: int = 4,
    n_iterations: int = 10,
    initial_estimate: Optional[np.ndarray] = None,
    tv_lambda: float = 0.0,
    weighted: bool = False,
    relaxation: float = 1.0,
    device=None,
    verbose: bool = True,
) -> Tuple[np.ndarray, dict]:
    """OSEM iterative reconstruction for 2-D fan-beam transmission CT.

    Implements Recipe A from reference_for_xray_ct.md §3: work in
    line-integral space (after fan-to-parallel rebinning) and apply
    OS-SART updates per subset of parallel views::

        μ ← μ + relaxation · (A^T_s (W_s r_s)) / (A^T_s W_s + ε)

    where ``r_s = p_s - A_s μ``, ``A`` is the parallel forward
    projector, ``A^T`` is the parallel back projector (no ramp filter),
    and ``W_s = diag(exp(-p_s))`` when ``weighted=True`` (≈ ``N/N_0``
    photon-count weights, suitable for low-dose CT).

    Parameters
    ----------
    sinogram_2d : ndarray, shape (n_views, n_det_pixels)
        Measured fan-beam line integrals ``p = -ln(I/I_0)`` from
        ``src.sinogram.generate_sinogram_2d``.
    geometry : MultiAngleFanBeam2D
    n_subsets : int, default 4
        Number of ordered subsets. Accelerates convergence by ≈ n_subsets
        per iteration vs plain ML-EM/SART.
    n_iterations : int, default 10
        Number of full passes over all subsets.
    initial_estimate : ndarray (Ny, Nx) or None
        Starting point. Default = zeros.
    tv_lambda : float, default 0.0
        TV regularisation strength. 0 disables. Typical 0.001–0.01.
    weighted : bool, default False
        If True, applies Poisson-count weighting per ray (Recipe A's
        WLS). False = uniform weights = plain OS-SART.
    relaxation : float, default 1.0
        Per-subset relaxation parameter ≤ 1. 1.0 is most aggressive.
    device : torch device or str, optional
        Default = ``cuda`` if available else ``cpu``.
    verbose : bool, default True
        Print per-iteration summary.

    Returns
    -------
    recon : ndarray (Ny, Nx) float32
    history : dict with keys
        ``'iter'`` (list of iteration indices, 1-based),
        ``'recons'`` (list of per-iter recon snapshots, numpy arrays).
    """
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    Ny, Nx = geometry.volume_shape_2d
    voxel = geometry.voxel_size_mm

    # 1) Rebin once to parallel.
    p_par, par_angles, par_pitch = rebin_fan_to_parallel(sinogram_2d, geometry)
    p_par = p_par.to(device)                                # (V_par, N_par)
    V_par, N_par = p_par.shape

    # 2) Subsets (interleaved).
    subsets = _interleaved_subsets(V_par, n_subsets)

    # 3) Row-normalisation factor — ray length through volume per ray.
    #    Computed once over all views (A 1 evaluated on the unit image);
    #    subset slices into this. Without this division the OS-SART
    #    update has line-integral units (μ·cm) and oscillates with the
    #    non-negativity clamp instead of converging.
    ones_img = torch.ones((Ny, Nx), device=device, dtype=torch.float32)
    ray_lengths = _parallel_forward_2d(
        ones_img, par_angles, par_pitch, N_par, voxel,
    ).clamp_(min=1e-6)                                      # (V_par, N_par)

    # 4) Per-subset weight tensors (Recipe A WLS) and sensitivity images
    #    A^T W_s 1 used as the denominator.
    W_subsets = []
    sens_subsets = []
    for idx in subsets:
        if weighted:
            # w_i ∝ N_i / N_0 = exp(-p_i). Clamp to (eps, 1] for stability.
            w = torch.exp(-p_par[idx]).clamp_(min=1e-6, max=1.0)
        else:
            w = torch.ones((len(idx), N_par), device=device, dtype=p_par.dtype)
        W_subsets.append(w)
        sens = parallel_back_project(
            w, par_angles[idx], par_pitch,
            output_shape=(Ny, Nx),
            output_voxel_size_mm=voxel,
        )
        sens_subsets.append(sens)

    # 4) Initialise mu.
    if initial_estimate is None:
        mu = torch.zeros((Ny, Nx), dtype=torch.float32, device=device)
    else:
        mu = torch.as_tensor(initial_estimate, dtype=torch.float32, device=device)
        if mu.shape != (Ny, Nx):
            raise ValueError(
                f"initial_estimate shape {tuple(mu.shape)} != {(Ny, Nx)}"
            )

    history = {"iter": [], "recons": []}

    # 5) Iterate.
    for it in range(n_iterations):
        for s_idx, (idx, W, sens) in enumerate(
            zip(subsets, W_subsets, sens_subsets)
        ):
            p_est = _parallel_forward_2d(
                mu, par_angles[idx], par_pitch, N_par, voxel,
            )                                                 # (len(idx), N_par)
            residual = p_par[idx] - p_est
            # Doubly-normalised OS-SART update (Andersen-Kak):
            # row-normalise residual by ray length (units μ·cm → μ),
            # then column-normalise by sensitivity.
            num = parallel_back_project(
                W * residual / ray_lengths[idx],
                par_angles[idx], par_pitch,
                output_shape=(Ny, Nx), output_voxel_size_mm=voxel,
            )
            mu = mu + relaxation * num / (sens + 1e-8)
            mu = mu.clamp_min(0.0)

        if tv_lambda > 0.0:
            mu = _tv_grad_step_2d(mu, lam=tv_lambda)

        history["iter"].append(it + 1)
        history["recons"].append(mu.detach().cpu().numpy().astype(np.float32).copy())

        if verbose:
            print(f"  OSEM iter {it+1:2d}/{n_iterations}: "
                  f"mu range [{float(mu.min()):.4f}, {float(mu.max()):.4f}]")

    return mu.detach().cpu().numpy().astype(np.float32), history


# ---------------------------------------------------------------------------
# 3-D OSEM: simple cone back-projector (no FDK weight, no π/V factor —
# the OSEM ratio absorbs constant factors via the sensitivity term).
# ---------------------------------------------------------------------------

def _simple_cone_back_project(sinogram, geometry: MultiAngleConeBeam3D,
                                output_shape, output_voxel_size_mm,
                                view_subset_idx=None):
    """Unweighted cone-beam back projection.

    Same per-view loop and bilinear gather as ``fdk_3d.fdk_back_project``,
    but with the ``(SAD/s)²`` weight set to 1 and no ``π/V`` final
    scaling. The FDK weight is part of the *analytic* inverse formula;
    OSEM only needs an approximate adjoint of the forward projector,
    so a plain ray-sum back-projection is the right tool.
    """
    import torch
    if view_subset_idx is not None:
        subset_idx = np.asarray(view_subset_idx, dtype=np.int64)
    else:
        subset_idx = np.arange(sinogram.shape[0], dtype=np.int64)

    Nz, Ny, Nx = (int(s) for s in output_shape)
    if np.isscalar(output_voxel_size_mm):
        dz = dy = dx = float(output_voxel_size_mm)
    else:
        dz, dy, dx = (float(v) for v in output_voxel_size_mm)

    SAD = geometry.source_to_isocenter_mm
    SDD = geometry.source_to_detector_mm
    pitch = geometry.detector_pixel_size_mm
    n_row, n_col = geometry.detector_shape

    dev = sinogram.device
    dtype = sinogram.dtype

    zv = (torch.arange(Nz, device=dev, dtype=dtype) - (Nz - 1) / 2.0) * dz
    yv = (torch.arange(Ny, device=dev, dtype=dtype) - (Ny - 1) / 2.0) * dy
    xv = (torch.arange(Nx, device=dev, dtype=dtype) - (Nx - 1) / 2.0) * dx

    # rotation_axis -> axial axis index in (Nz, Ny, Nx).
    if geometry.rotation_axis == "z":
        axial_idx, hy_idx, hx_idx = 0, 1, 2
    else:  # 'y'
        axial_idx, hy_idx, hx_idx = 1, 0, 2

    def broadcast(vec, axis):
        shape = [1, 1, 1]; shape[axis] = -1
        return vec.view(*shape)

    axis_vecs = [zv, yv, xv]
    axial_3d = broadcast(axis_vecs[axial_idx], axial_idx)
    hy_3d = broadcast(axis_vecs[hy_idx], hy_idx)
    hx_3d = broadcast(axis_vecs[hx_idx], hx_idx)

    angles = torch.as_tensor(geometry.angles_rad, dtype=dtype, device=dev)
    cos_b = torch.cos(angles)
    sin_b = torch.sin(angles)

    recon = torch.zeros((Nz, Ny, Nx), dtype=dtype, device=dev)

    for k, vi in enumerate(subset_idx):
        cb = cos_b[int(vi)]
        sb = sin_b[int(vi)]
        s_2d = SAD - hx_3d * cb - hy_3d * sb
        u_phys = SDD * (-hx_3d * sb + hy_3d * cb) / s_2d
        v_phys = SDD * axial_3d / s_2d
        u_idx = u_phys / pitch + (n_col - 1) / 2.0
        v_idx = v_phys / pitch + (n_row - 1) / 2.0
        u_idx = u_idx.expand(Nz, Ny, Nx).contiguous()
        v_idx = v_idx.expand(Nz, Ny, Nx).contiguous()

        valid = (s_2d > 1e-6).expand(Nz, Ny, Nx) \
                & (u_idx >= 0) & (u_idx <= n_col - 1) \
                & (v_idx >= 0) & (v_idx <= n_row - 1)
        u_c = u_idx.clamp(0, n_col - 1)
        v_c = v_idx.clamp(0, n_row - 1)
        u_lo = torch.floor(u_c).long(); v_lo = torch.floor(v_c).long()
        u_hi = (u_lo + 1).clamp(0, n_col - 1)
        v_hi = (v_lo + 1).clamp(0, n_row - 1)
        wu = u_c - u_lo.float()
        wv = v_c - v_lo.float()

        proj = sinogram[int(vi)]
        val = (proj[v_lo, u_lo] * (1 - wv) * (1 - wu)
                + proj[v_lo, u_hi] * (1 - wv) * wu
                + proj[v_hi, u_lo] * wv * (1 - wu)
                + proj[v_hi, u_hi] * wv * wu)
        recon = recon + val * valid.to(dtype)
    return recon


def _tv_grad_step_3d(mu, lam: float, eps: float = 1e-6):
    """3-D analogue of :func:`_tv_grad_step_2d`."""
    import torch
    dz = torch.zeros_like(mu); dy = torch.zeros_like(mu); dx = torch.zeros_like(mu)
    dz[:-1, :, :] = mu[1:, :, :] - mu[:-1, :, :]
    dy[:, :-1, :] = mu[:, 1:, :] - mu[:, :-1, :]
    dx[:, :, :-1] = mu[:, :, 1:] - mu[:, :, :-1]
    mag = torch.sqrt(dz ** 2 + dy ** 2 + dx ** 2 + eps)
    nz = dz / mag; ny = dy / mag; nx = dx / mag
    div = torch.zeros_like(mu)
    div[1:, :, :] += nz[1:, :, :] - nz[:-1, :, :]
    div[:, 1:, :] += ny[:, 1:, :] - ny[:, :-1, :]
    div[:, :, 1:] += nx[:, :, 1:] - nx[:, :, :-1]
    return (mu + lam * div).clamp_min(0)


# ---------------------------------------------------------------------------
# 3-D OSEM: high-level entry point
# ---------------------------------------------------------------------------

def osem_3d(
    cone_sinogram: np.ndarray,
    geometry: MultiAngleConeBeam3D,
    n_subsets: int = 4,
    n_iterations: int = 6,
    initial_estimate: Optional[np.ndarray] = None,
    tv_lambda: float = 0.0,
    weighted: bool = False,
    relaxation: float = 1.0,
    step_mm: Optional[float] = None,
    view_chunk_forward: Optional[int] = None,
    device=None,
    verbose: bool = True,
) -> Tuple[np.ndarray, dict]:
    """OSEM iterative reconstruction for 3-D cone-beam transmission CT.

    Same Recipe A (line-integral OS-SART) as :func:`osem_2d`, lifted
    into 3-D cone geometry. Forward = cone-beam line integrals
    (``MultiAngleConeBeam3D.line_integral_torch``). Backward =
    :func:`_simple_cone_back_project` — same gather as FDK but with
    the FDK ``(SAD/s)²`` weight set to 1 (that weight belongs to the
    analytic FDK inverse, not the OSEM adjoint).
    """
    import torch
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    Nz, Ny, Nx = geometry.volume_shape
    voxel = geometry.voxel_size_mm

    sino = torch.as_tensor(cone_sinogram, dtype=torch.float32, device=device)
    V = sino.shape[0]
    subsets = _interleaved_subsets(V, n_subsets)

    # Row-normalisation factor — cone-beam ray length through the volume
    # (forward projection of ones). Required for OS-SART unit consistency
    # (line-integral residual μ·cm → per-unit-length residual μ); same
    # role as in :func:`osem_2d`.
    ones_vol = torch.ones((Nz, Ny, Nx), device=device, dtype=torch.float32)
    # ray_lengths clamp floor = 0.1 cm (= 1 mm). In cone-beam geometry,
    # grazing rays at the edge of the detector intersect the volume for
    # only a few microns. The original 1e-6 cm floor (~1e-5 mm) meant
    # dividing the row residual by such a tiny length produced an
    # astronomical update on the few voxels the grazing ray touched,
    # causing divergence (e.g. VHP thorax with clinical FOV: mu blew up
    # to >1000 after 12 iterations vs phantom max ~0.5). A 0.1 cm floor
    # enforces the physical interpretation that rays traversing less
    # than 1 mm of the volume are effectively grazing and should not
    # contribute meaningfully to the update. This does not affect 2-D
    # parallel-beam OSEM above (rebinned parallel rays are full volume
    # diameters, ~30 cm, far above the floor).
    ray_lengths = geometry.line_integral_torch(
        ones_vol, step_mm=step_mm, view_chunk=view_chunk_forward,
    ).clamp_(min=0.1)                                        # (V, n_row, n_col)
    del ones_vol

    # Per-subset sensitivity = back projection of W_s 1.
    sens_subsets = []
    W_subsets = []
    for idx in subsets:
        if weighted:
            w = torch.exp(-sino[idx]).clamp_(min=1e-6, max=1.0)
        else:
            w = torch.ones((len(idx), *geometry.detector_shape),
                            device=device, dtype=sino.dtype)
        # The simple BP expects a sinogram-shaped tensor (V, n_row, n_col)
        # AND a subset index array. We build a per-subset zero tensor
        # with w placed at the subset positions, then back-project only
        # those views (so the operator is exactly A^T_s W_s 1).
        full_w = torch.zeros_like(sino)
        full_w[idx] = w
        sens = _simple_cone_back_project(
            full_w, geometry, (Nz, Ny, Nx), voxel, view_subset_idx=idx,
        )
        sens_subsets.append(sens)
        W_subsets.append(w)
    del full_w

    if initial_estimate is None:
        mu = torch.zeros((Nz, Ny, Nx), dtype=torch.float32, device=device)
    else:
        mu = torch.as_tensor(initial_estimate, dtype=torch.float32,
                              device=device).clone()
        if mu.shape != (Nz, Ny, Nx):
            raise ValueError(
                f"initial_estimate shape {tuple(mu.shape)} != {(Nz, Ny, Nx)}"
            )

    history = {"iter": [], "recons": []}

    for it in range(n_iterations):
        for s_idx, (idx, W, sens) in enumerate(
            zip(subsets, W_subsets, sens_subsets)
        ):
            # Subset-only forward projection. Build a sub-geometry that
            # shares everything but the angle vector.
            sub_geom = MultiAngleConeBeam3D(
                volume_shape=geometry.volume_shape,
                voxel_size_mm=geometry.voxel_size_mm,
                detector_shape=geometry.detector_shape,
                detector_pixel_size_mm=geometry.detector_pixel_size_mm,
                source_to_isocenter_mm=geometry.source_to_isocenter_mm,
                source_to_detector_mm=geometry.source_to_detector_mm,
                angles_rad=geometry.angles_rad[idx],
                rotation_axis=geometry.rotation_axis,
            )
            p_est = sub_geom.line_integral_torch(
                mu, step_mm=step_mm, view_chunk=view_chunk_forward,
            )
            residual = sino[idx] - p_est
            # Row-normalise by ray length, then place weighted result
            # into a full-shaped tensor for the simple BP.
            r_full = torch.zeros_like(sino)
            r_full[idx] = W * residual / ray_lengths[idx]
            num = _simple_cone_back_project(
                r_full, geometry, (Nz, Ny, Nx), voxel, view_subset_idx=idx,
            )
            mu = mu + relaxation * num / (sens + 1e-8)
            mu = mu.clamp_min(0.0)

        if tv_lambda > 0.0:
            mu = _tv_grad_step_3d(mu, lam=tv_lambda)

        history["iter"].append(it + 1)
        history["recons"].append(mu.detach().cpu().numpy().astype(np.float32).copy())
        if verbose:
            print(f"  OSEM3D iter {it+1:2d}/{n_iterations}: "
                  f"mu range [{float(mu.min()):.4f}, {float(mu.max()):.4f}]")
    return mu.detach().cpu().numpy().astype(np.float32), history
