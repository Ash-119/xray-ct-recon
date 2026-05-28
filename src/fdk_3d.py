"""
3D cone-beam reconstruction by the Feldkamp-Davis-Kress (FDK) algorithm.

FDK is a heuristic extension of 2-D fan-beam FBP to 3-D cone-beam
geometry. It is **exact** on the central plane (where the cone angle
is zero so the geometry reduces to a fan-beam slice) and progressively
inaccurate away from the central plane — the classical "cone-beam
artefact" of FDK is the slow loss of axial sharpness with increasing
|z|. For modest cone angles (~10° or less) the residual error is
small enough that FDK remains the workhorse algorithm for circular-
orbit cone-beam CT.

Pipeline
--------
For each source view β with cone-beam projection ``p_β(u, v)`` (rows
v = axial, cols u = fan direction):

1. **Cosine weighting** — pre-multiply each detector pixel by

       w(u, v) = SDD / sqrt(SDD² + u² + v²)

   This corrects for the geometric obliquity of cone rays relative to
   the central ray (the cone ray has a longer chord across the same
   in-plane region than the central ray).

2. **Ramp filter along the fan (u) direction only** — apply the
   standard 1-D ramp filter (or a windowed variant) to each axial
   row v independently. The filter is identical to the 2-D FBP
   filter (``src/fbp_2d.py``), reused here for the in-plane direction.
   The axial (v) direction is NOT filtered — that is the central
   approximation of FDK.

3. **Weighted back projection** — for each voxel (a, h_x, h_y) at
   axial coord ``a`` and in-plane coords (h_x, h_y), the source at
   angle β projects the voxel onto the detector at

       s = SAD - h_x cos β - h_y sin β        (source-to-voxel in-plane depth)
       u(β) = SDD · (-h_x sin β + h_y cos β) / s
       v(β) = SDD · a / s

   The back projection sums the (cosine-weighted, ramp-filtered)
   value at that pixel with the inverse-square distance weight:

       f(a, h_x, h_y) ≈ (π/V) · Σ_β  (SAD/s)² · q_β(u(β), v(β)).

The ``(SAD/s)²`` factor reflects that voxels closer to the source
(smaller s) are spanned by more rays per detector pixel and therefore
need a smaller weight per ray to avoid over-counting.

Rotation-axis convention
------------------------
The ``MultiAngleConeBeam3D`` class supports two orbits:
- ``rotation_axis='z'``: source orbits the xy-plane; axial = z, in-plane
  coords = (x, y).  ← clinical default.
- ``rotation_axis='y'``: source orbits the xz-plane; axial = y, in-plane
  coords = (x, z). Useful when the phantom's anatomical long axis is
  stored along y (Digimouse).

FDK is implemented to handle either case by selecting which world axis
plays the role of axial vs in-plane h_y.

Simplifying assumptions
-----------------------
- Single circular orbit, no helical scan.
- Equispaced flat detector (consistent with the forward geometry).
- No beam-hardening correction (sinogram is assumed monoenergetic /
  pre-corrected line integrals).
- No motion correction.

Reference
---------
Feldkamp, Davis & Kress, "Practical cone-beam algorithm",
JOSA A 1(6):612-619, 1984.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .fbp_2d import filter_parallel_sinogram
from .multi_angle_geometry import MultiAngleConeBeam3D


_FILTER_NAMES = ("ram-lak", "shepp-logan", "hamming", "cosine", "hann")


# ---------------------------------------------------------------------------
# Cosine pre-weighting
# ---------------------------------------------------------------------------

def cosine_weight(cone_sinogram, geometry: MultiAngleConeBeam3D):
    """Apply the per-pixel cosine weight ``SDD / sqrt(SDD² + u² + v²)``.

    The weight depends only on detector pixel coords (u, v) and is the
    same for every view, so it is computed once and broadcast across
    the view axis.

    Parameters
    ----------
    cone_sinogram : torch.Tensor, shape (V, n_row, n_col)
    geometry      : MultiAngleConeBeam3D
    Returns torch.Tensor of the same shape.
    """
    import torch

    if cone_sinogram.shape[1:] != geometry.detector_shape:
        raise ValueError(
            f"cone_sinogram det shape {cone_sinogram.shape[1:]} != "
            f"geometry.detector_shape {geometry.detector_shape}"
        )
    n_row, n_col = geometry.detector_shape
    pitch = geometry.detector_pixel_size_mm
    SDD = geometry.source_to_detector_mm

    dev = cone_sinogram.device
    dtype = cone_sinogram.dtype
    u_offsets = (torch.arange(n_col, device=dev, dtype=dtype)
                  - (n_col - 1) / 2.0) * pitch                  # (n_col,)
    v_offsets = (torch.arange(n_row, device=dev, dtype=dtype)
                  - (n_row - 1) / 2.0) * pitch                  # (n_row,)
    w = SDD / torch.sqrt(SDD ** 2 + u_offsets[None, :] ** 2
                          + v_offsets[:, None] ** 2)             # (n_row, n_col)
    return cone_sinogram * w[None, :, :]


# ---------------------------------------------------------------------------
# Ramp filter along u direction only
# ---------------------------------------------------------------------------

def filter_cone_sinogram_rows(cone_sinogram, geometry: MultiAngleConeBeam3D,
                                filter: str = "ram-lak"):
    """Apply the 1-D ramp (or windowed-ramp) filter to each axial row.

    The cone-beam sinogram has shape (V, n_row, n_col). The fan
    direction is u (columns); the axial direction is v (rows). FDK
    requires the ramp filter to operate **along u, independently for
    each (view, v_row)** — the axial direction is left unfiltered (this
    is the core approximation that distinguishes FDK from an exact
    cone-beam inversion).

    Pitch convention
    ----------------
    The ramp filter's frequency unit is ``cycles / length`` and must be
    expressed in the same length scale that the back projector
    accumulates in. The FDK back projection lives on the **iso-plane**
    (world) coordinates, but the detector samples u live on the
    **detector plane**, which is magnified relative to iso by SDD/SAD.
    To compensate, we must filter at the iso-plane equivalent pitch:

        par_pixel_pitch_iso = detector_pixel_size_mm × (SAD / SDD)

    This is exactly the same iso-plane equivalent pitch used in
    ``fbp_2d.rebin_fan_to_parallel``. Without this correction the
    reconstructed mu values come out scaled by SAD/SDD (e.g. 0.667× for
    SAD=600, SDD=900), matching 2D FBP only by coincidence at SAD/SDD=1.

    We reuse ``filter_parallel_sinogram`` from ``fbp_2d.py``, treating
    each axial row as if it were one view of a 2-D sinogram. We reshape
    to (V·n_row, n_col), filter at iso-plane pitch, and reshape back.
    """
    if filter not in _FILTER_NAMES:
        raise ValueError(f"Unknown filter {filter!r}; expected one of {_FILTER_NAMES}")
    V, n_row, n_col = cone_sinogram.shape
    flat = cone_sinogram.reshape(V * n_row, n_col).contiguous()
    # Iso-plane equivalent pitch — see docstring above.
    pitch = (geometry.detector_pixel_size_mm
              * geometry.source_to_isocenter_mm
              / geometry.source_to_detector_mm)
    filt_flat = filter_parallel_sinogram(flat, par_pixel_pitch_mm=pitch,
                                          filter=filter)
    return filt_flat.reshape(V, n_row, n_col)


# ---------------------------------------------------------------------------
# Weighted back projection
# ---------------------------------------------------------------------------

def _axes_for_rotation(rotation_axis: str):
    """Return (axial_idx, h_y_idx, h_x_idx) in (z=0, y=1, x=2) ordering.

    Examples
    --------
    rotation_axis='z': axial=z (idx 0), h_y=y (idx 1), h_x=x (idx 2).
    rotation_axis='y': axial=y (idx 1), h_y=z (idx 0), h_x=x (idx 2).
    """
    if rotation_axis == "z":
        return 0, 1, 2
    if rotation_axis == "y":
        return 1, 0, 2
    raise ValueError(f"unsupported rotation_axis {rotation_axis!r}")


def fdk_back_project(filtered_sinogram, geometry: MultiAngleConeBeam3D,
                      output_shape: Tuple[int, int, int],
                      output_voxel_size_mm: Union[float, Tuple[float, float, float]],
                      view_chunk: Optional[int] = None):
    """Weighted FDK back projection (the heart of the algorithm).

    Implementation: per-view loop in Python (acceptable because each
    iteration is GPU-heavy: a per-voxel gather + multiply + add over
    the entire volume). For each view β we compute the detector look-up
    coordinates (u_idx, v_idx) for every voxel, bilinearly interpolate
    the filtered sinogram, multiply by the per-voxel inverse-square
    distance weight ``(SAD/s)²``, and accumulate into the recon.

    ``view_chunk`` is currently unused — included in the signature for
    forward-compatibility with a batched-view variant if memory budget
    on very high-res 3-D recons forces a multi-view kernel.
    """
    import torch

    if filtered_sinogram.shape != geometry.sinogram_shape:
        raise ValueError(
            f"filtered_sinogram shape {tuple(filtered_sinogram.shape)} != "
            f"geometry.sinogram_shape {geometry.sinogram_shape}"
        )

    Nz, Ny, Nx = (int(s) for s in output_shape)
    if np.isscalar(output_voxel_size_mm):
        dz = dy = dx = float(output_voxel_size_mm)
    else:
        dz, dy, dx = (float(v) for v in output_voxel_size_mm)

    SAD = geometry.source_to_isocenter_mm
    SDD = geometry.source_to_detector_mm
    pitch = geometry.detector_pixel_size_mm
    n_row, n_col = geometry.detector_shape
    V = geometry.n_views

    dev = filtered_sinogram.device
    dtype = filtered_sinogram.dtype

    # World coordinates (centred) for the three axes.
    zv = (torch.arange(Nz, device=dev, dtype=dtype) - (Nz - 1) / 2.0) * dz
    yv = (torch.arange(Ny, device=dev, dtype=dtype) - (Ny - 1) / 2.0) * dy
    xv = (torch.arange(Nx, device=dev, dtype=dtype) - (Nx - 1) / 2.0) * dx

    axial_idx, hy_idx, hx_idx = _axes_for_rotation(geometry.rotation_axis)
    axis_vecs = [zv, yv, xv]
    axial_vec = axis_vecs[axial_idx]                              # axial coord per voxel
    hy_vec = axis_vecs[hy_idx]
    hx_vec = axis_vecs[hx_idx]

    # Broadcast helpers: in (Nz, Ny, Nx) layout, the axial vector goes
    # along axis `axial_idx` and similarly for h_x, h_y.
    def broadcast(vec, axis_in_volume):
        shape = [1, 1, 1]
        shape[axis_in_volume] = -1
        return vec.view(*shape)

    axial_3d = broadcast(axial_vec, axial_idx)                    # (Nz, 1, 1) etc
    hy_3d = broadcast(hy_vec, hy_idx)
    hx_3d = broadcast(hx_vec, hx_idx)

    angles = torch.as_tensor(geometry.angles_rad, dtype=dtype, device=dev)
    cos_b = torch.cos(angles)
    sin_b = torch.sin(angles)

    recon = torch.zeros((Nz, Ny, Nx), dtype=dtype, device=dev)

    # Per-view back projection. Each iteration:
    #   s = SAD - h_x cos β - h_y sin β             (per (h_x, h_y) voxel)
    #   u_phys = SDD * (-h_x sin β + h_y cos β) / s
    #   v_phys = SDD * a / s                         (per (a, h_x, h_y) voxel)
    #   weight = (SAD/s)^2
    #   recon += weight * bilinear(filtered[v_idx, u_idx])
    for vi in range(V):
        cb = cos_b[vi]
        sb = sin_b[vi]

        # 2-D fields over (h_y, h_x) — broadcast along axial later.
        s_2d = SAD - hx_3d * cb - hy_3d * sb                      # broadcastable to (Nz, Ny, Nx)
        u_phys = SDD * (-hx_3d * sb + hy_3d * cb) / s_2d
        # weight depends only on (h_x, h_y) — broadcast over axial.
        weight = (SAD / s_2d) ** 2

        v_phys = SDD * axial_3d / s_2d                            # (Nz, Ny, Nx) effective

        # Detector indices.
        u_idx = u_phys / pitch + (n_col - 1) / 2.0                # (..., Ny, Nx)
        v_idx = v_phys / pitch + (n_row - 1) / 2.0                # (Nz, Ny, Nx)

        # All three of (s_2d, u_phys, weight, u_idx) currently still have
        # the 2-D (Ny, Nx) layout broadcast over Nz (via the axial=1 dim).
        # Expand to (Nz, Ny, Nx).
        u_idx = u_idx.expand(Nz, Ny, Nx).contiguous()
        v_idx = v_idx.expand(Nz, Ny, Nx).contiguous()
        weight = weight.expand(Nz, Ny, Nx)

        # Validity inside detector + in front of source.
        valid = (s_2d > 1e-6).expand(Nz, Ny, Nx) \
                & (u_idx >= 0) & (u_idx <= n_col - 1) \
                & (v_idx >= 0) & (v_idx <= n_row - 1)

        u_c = u_idx.clamp(0, n_col - 1)
        v_c = v_idx.clamp(0, n_row - 1)
        u_lo = torch.floor(u_c).long()
        v_lo = torch.floor(v_c).long()
        u_hi = (u_lo + 1).clamp(0, n_col - 1)
        v_hi = (v_lo + 1).clamp(0, n_row - 1)
        wu = u_c - u_lo.float()
        wv = v_c - v_lo.float()

        proj = filtered_sinogram[vi]                              # (n_row, n_col)
        val_ll = proj[v_lo, u_lo]
        val_lh = proj[v_lo, u_hi]
        val_hl = proj[v_hi, u_lo]
        val_hh = proj[v_hi, u_hi]
        val = (val_ll * (1 - wv) * (1 - wu)
                + val_lh * (1 - wv) * wu
                + val_hl * wv * (1 - wu)
                + val_hh * wv * wu)

        recon = recon + weight * val * valid.to(dtype)

    recon = recon * (float(np.pi) / V)
    return recon


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------

def fdk_3d(
    cone_sinogram: np.ndarray,
    geometry: MultiAngleConeBeam3D,
    output_shape: Optional[Tuple[int, int, int]] = None,
    output_voxel_size_mm: Union[float, Tuple[float, float, float], None] = None,
    filter: str = "ram-lak",
    backend: str = "pytorch",
    device=None,
    view_chunk: Optional[int] = None,
    return_intermediate: bool = False,
):
    """One-shot 3-D cone-beam FDK reconstruction.

    Parameters
    ----------
    cone_sinogram : ndarray, shape = geometry.sinogram_shape
        Line-integral sinogram ``p = -ln(I/I_0)`` from
        ``src.sinogram.generate_sinogram_3d`` or equivalent.
    geometry : MultiAngleConeBeam3D
    output_shape : (Nz, Ny, Nx). Defaults to ``geometry.volume_shape``.
    output_voxel_size_mm : default to ``geometry.voxel_size_mm``.
    filter : one of ``ram-lak``, ``shepp-logan``, ``cosine``,
        ``hamming``, ``hann``.
    backend : ``pytorch`` (default) or ``cpu``. Both run the same code;
        ``cpu`` forces a CPU tensor.
    device : torch device or str.
    view_chunk : forward-compatibility hook; currently unused.
    return_intermediate : if True returns a dict with the weighted /
        filtered sinograms in addition to the recon.

    Returns
    -------
    recon : ndarray, shape == output_shape, dtype float32
        Reconstructed linear attenuation (cm^-1). Values are not
        clipped to ≥ 0 — FBP / FDK naturally produce small negatives
        at hard edges (Gibbs ringing) and the user can clip downstream
        if a non-negative recon is required.
    """
    import torch

    if filter not in _FILTER_NAMES:
        raise ValueError(f"Unknown filter {filter!r}; expected one of {_FILTER_NAMES}")
    if backend == "pytorch":
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
    elif backend == "cpu":
        device = "cpu"
    else:
        raise ValueError(f"Unknown backend {backend!r}; expected 'cpu' or 'pytorch'.")

    if output_shape is None:
        output_shape = geometry.volume_shape
    if output_voxel_size_mm is None:
        output_voxel_size_mm = geometry.voxel_size_mm

    sino_t = torch.as_tensor(cone_sinogram, dtype=torch.float32, device=device)

    # 1) Cosine weighting.
    weighted = cosine_weight(sino_t, geometry)
    # 2) Ramp filter along the fan (u) direction, per (view, axial row).
    filtered = filter_cone_sinogram_rows(weighted, geometry, filter=filter)
    # 3) Weighted back projection.
    recon_t = fdk_back_project(filtered, geometry, output_shape,
                                output_voxel_size_mm, view_chunk=view_chunk)
    recon = recon_t.detach().cpu().numpy().astype(np.float32)

    if return_intermediate:
        return {
            "recon": recon,
            "weighted_sino": weighted.detach().cpu().numpy(),
            "filtered_sino": filtered.detach().cpu().numpy(),
        }
    return recon
