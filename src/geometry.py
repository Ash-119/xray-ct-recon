"""
Projection geometries for X-ray simulation.

# Shared module - source of truth: xray-projection-sim/src/geometry.py

Two concrete geometries:

    ParallelBeamGeometry(volume_shape, voxel_size_mm, axis='AP', ...)
        Axis-aligned parallel beam (a flat parallel slab of photons travelling
        along one of the volume's coordinate axes). Line integral simplifies
        to ``mu_volume.sum(axis=proj_axis) * ds_cm`` — O(N) with no
        interpolation. Used for the Beer-Lambert demos in notebook 02.

    PointSourceGeometry(volume_shape, voxel_size_mm, source_position_mm,
                       detector_center_mm, detector_shape,
                       detector_pixel_size_mm, ...)
        Point X-ray source + flat-panel detector. Each detector pixel
        defines a ray from source to that pixel; samples are taken along
        the ray at uniform mm intervals and trilinearly interpolated from
        ``mu_volume``. The ray-casting kernel (`_ray_cast_*`) accepts ray
        tensors with arbitrary leading batch dimensions so multi-view
        extensions can wrap a multi-angle geometry on top with no
        kernel rewrite.

Both classes expose the same two-method line-integral API:

    line_integral_numpy(mu_volume, step_mm=None) -> ndarray
    line_integral_torch(mu_tensor,  step_mm=None) -> torch.Tensor

`physics.project_single_energy` then dispatches on backend only.

Coordinate convention
---------------------
- Volume axes are (z, y, x) following the rest of this project.
- All positional inputs are in mm, expressed in a volume-centered frame
  where the volume's geometric center is at the origin.
- voxel-index conversion:  idx = pos_mm / voxel_size_mm + (shape - 1) / 2
- mu is in 1/cm; voxel size in mm; line integrals carry a factor of 0.1
  to convert mm of path to cm.

PET <-> X-ray bridge
--------------------
The same line-integral primitive solves both PET attenuation correction
(monochromatic 511 keV, integral = mu(511) * path) and diagnostic X-ray
forward projection (a sum over polychromatic energy bins, each bin solved
identically). The ray casting code does not assume an emission/transmission
direction; it just sums mu * ds along a geometric ray.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

_MM_TO_CM = 0.1


# ---------------------------------------------------------------------------
# Common base
# ---------------------------------------------------------------------------

class Geometry:
    """Common interface for projection geometries.

    Subclasses implement the two `line_integral_*` methods. The returned
    array is the *dimensionless* line integral

        L = integral( mu(s) ds )      [1/cm * cm = unitless]

    which `physics.project_single_energy` then turns into ``I/I0 = exp(-L)``.
    """

    volume_shape: tuple[int, int, int]
    voxel_size_mm: tuple[float, float, float]
    detector_shape: tuple[int, int]
    detector_pixel_size_mm: float

    def line_integral_numpy(self, mu_volume: np.ndarray,
                            step_mm: Optional[float] = None) -> np.ndarray:
        raise NotImplementedError

    def line_integral_torch(self, mu_tensor, step_mm: Optional[float] = None):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Parallel beam: axis-aligned shortcut
# ---------------------------------------------------------------------------

class ParallelBeamGeometry(Geometry):
    """Parallel beam projecting along one volume axis.

    axis maps to a volume axis index as:
        'AP' / 'PA' (anterior-posterior)  -> axis 1 (y)
        'lateral' / 'LR'                  -> axis 2 (x)
        'IS' / 'SI' (inferior-superior)   -> axis 0 (z)

    Since rays are axis-aligned and uniformly spaced, the line integral
    collapses to a single sum along the projection axis. No interpolation,
    no ray casting overhead. The remaining (detector) axes are the
    volume's other two axes in (z, y, x) ordering — e.g. for axis='AP'
    the detector is shape ``(Nz, Nx)``.
    """

    _AXIS_MAP = {
        "AP": 1, "PA": 1,
        "lateral": 2, "LR": 2,
        "IS": 0, "SI": 0,
    }

    def __init__(self,
                 volume_shape: tuple[int, int, int],
                 voxel_size_mm,
                 axis: str = "AP",
                 detector_shape: Optional[tuple[int, int]] = None,
                 detector_pixel_size_mm: Optional[float] = None):
        if axis not in self._AXIS_MAP:
            raise ValueError(
                f"axis must be one of {list(self._AXIS_MAP)}, got {axis!r}"
            )
        self.volume_shape = tuple(volume_shape)
        if np.isscalar(voxel_size_mm):
            voxel_size_mm = (float(voxel_size_mm),) * 3
        self.voxel_size_mm = tuple(float(v) for v in voxel_size_mm)
        self.axis = axis
        self.proj_axis = self._AXIS_MAP[axis]

        non_proj = [i for i in range(3) if i != self.proj_axis]
        if detector_shape is None:
            detector_shape = tuple(self.volume_shape[i] for i in non_proj)
        if detector_pixel_size_mm is None:
            # Use the first non-projection axis voxel size as default
            detector_pixel_size_mm = self.voxel_size_mm[non_proj[0]]
        self.detector_shape = tuple(detector_shape)
        self.detector_pixel_size_mm = float(detector_pixel_size_mm)

        # Pre-compute path length per voxel along projection axis, in cm.
        self._ds_cm = self.voxel_size_mm[self.proj_axis] * _MM_TO_CM

    # --- line-integral API -------------------------------------------------

    def line_integral_numpy(self, mu_volume: np.ndarray,
                            step_mm: Optional[float] = None) -> np.ndarray:
        # step_mm is irrelevant for axis-aligned; each sum step IS one voxel.
        # Accept arbitrary leading batch dims on mu (e.g. polychromatic
        # (n_bins, Nz, Ny, Nx) stack); the projection axis is always
        # relative to the trailing 3 dims via negative indexing.
        if mu_volume.shape[-3:] != self.volume_shape:
            raise ValueError(
                f"mu_volume.shape[-3:] {mu_volume.shape[-3:]} != "
                f"geometry.volume_shape {self.volume_shape}"
            )
        return mu_volume.sum(axis=self.proj_axis - 3) * self._ds_cm

    def line_integral_torch(self, mu_tensor, step_mm: Optional[float] = None):
        # Same shortcut on torch tensors. Stays on whatever device the
        # input tensor is on. Supports leading batch dims (polychromatic).
        if tuple(mu_tensor.shape[-3:]) != self.volume_shape:
            raise ValueError(
                f"mu_tensor.shape[-3:] {tuple(mu_tensor.shape[-3:])} != "
                f"geometry.volume_shape {self.volume_shape}"
            )
        return mu_tensor.sum(dim=self.proj_axis - 3) * self._ds_cm


# ---------------------------------------------------------------------------
# Point source: ray-cast kernel + geometry wrapper
# ---------------------------------------------------------------------------

def _ray_sample_positions_numpy(starts_mm: np.ndarray,
                                 directions: np.ndarray,
                                 lengths_mm: np.ndarray,
                                 n_samples: int) -> np.ndarray:
    """Midpoint-rule sample positions along each ray.

    starts_mm/directions/lengths_mm: arbitrary leading batch dims, last
    axis = 3 (or scalar for lengths).

    Returns positions in mm with shape ``(..., n_samples, 3)``.
    """
    t_mid = (np.arange(n_samples, dtype=np.float64) + 0.5) / n_samples
    # positions = starts + t * direction * length
    return (starts_mm[..., None, :]
            + t_mid[None, ..., None] * directions[..., None, :] * lengths_mm[..., None, None])


def _ray_cast_numpy(mu_volume: np.ndarray,
                    starts_mm: np.ndarray,
                    directions: np.ndarray,
                    lengths_mm: np.ndarray,
                    voxel_size_mm,
                    volume_shape,
                    step_mm: Optional[float] = None) -> np.ndarray:
    """
    Numpy ray-cast kernel.

    ``mu_volume`` may be 3-D ``(Nz, Ny, Nx)`` or 4-D ``(N_bins, Nz, Ny, Nx)``
    (polychromatic stack). Ray params may have arbitrary leading batch
    dims for multi-view extensions. Returns line integral with shape
    ``(*mu_batch_dims, *ray_batch_dims)``.

    Uses trilinear interpolation via scipy.ndimage.map_coordinates and
    midpoint-rule integration with uniform mm spacing. For 4-D mu we
    loop over the bin axis (scipy has no batched interpolation primitive).
    """
    if mu_volume.ndim == 4:
        outs = [
            _ray_cast_numpy(mu_volume[i], starts_mm, directions, lengths_mm,
                             voxel_size_mm, volume_shape, step_mm)
            for i in range(mu_volume.shape[0])
        ]
        return np.stack(outs, axis=0)

    from scipy.ndimage import map_coordinates

    voxel_size = np.asarray(voxel_size_mm, dtype=np.float64)
    if step_mm is None:
        step_mm = float(voxel_size.min()) * 0.5  # 2x oversample

    max_len = float(lengths_mm.max())
    n_samples = max(1, int(np.ceil(max_len / step_mm)))

    positions_mm = _ray_sample_positions_numpy(
        starts_mm, directions, lengths_mm, n_samples
    )

    vol_center = (np.asarray(volume_shape, dtype=np.float64) - 1.0) / 2.0
    positions_idx = positions_mm / voxel_size + vol_center

    leading = positions_idx.shape[:-2]
    flat = positions_idx.reshape(-1, n_samples, 3)
    coords = flat.transpose(2, 0, 1)
    sampled = map_coordinates(mu_volume, coords, order=1,
                              mode="constant", cval=0.0)
    sampled = sampled.reshape(*leading, n_samples)

    ds_cm = lengths_mm / n_samples * _MM_TO_CM
    line_int = sampled.sum(axis=-1) * ds_cm
    return line_int


def _ray_cast_torch(mu_tensor,
                    starts_mm,
                    directions,
                    lengths_mm,
                    voxel_size_mm,
                    volume_shape,
                    step_mm: Optional[float] = None):
    """
    PyTorch ray-cast kernel.

    Mirrors `_ray_cast_numpy`. Uses ``torch.nn.functional.grid_sample`` for
    trilinear interpolation; the standard PyTorch primitive for
    spatial-transformer sampling and efficient on CUDA.

    Batch-friendly along two independent axes:
      - mu_tensor:    3-D (Nz, Ny, Nx) for single volume, OR
                      4-D (N_bins, Nz, Ny, Nx) for polychromatic stacks
      - ray batch dims (starts/dirs/lens): arbitrary leading shape, e.g.
                      (Ny_det, Nx_det, 3) single view OR
                      (Nview, Ny_det, Nx_det, 3) batched multi-view

    Output shape: ``(*mu_batch_dims, *ray_batch_dims)``.
    """
    import torch
    import torch.nn.functional as F

    device = mu_tensor.device
    dtype = torch.float32

    starts = torch.as_tensor(starts_mm, dtype=dtype, device=device)
    dirs = torch.as_tensor(directions, dtype=dtype, device=device)
    lens = torch.as_tensor(lengths_mm, dtype=dtype, device=device)
    voxel = torch.as_tensor(voxel_size_mm, dtype=dtype, device=device)
    shape_t = torch.as_tensor(volume_shape, dtype=dtype, device=device)
    vol_center = (shape_t - 1.0) / 2.0

    if step_mm is None:
        step_mm = float(voxel.min().item()) * 0.5
    max_len = float(lens.max().item())
    n_samples = max(1, int(np.ceil(max_len / step_mm)))

    t_mid = (torch.arange(n_samples, device=device, dtype=dtype) + 0.5) / n_samples
    positions_mm = (starts[..., None, :]
                    + t_mid[None, ..., None] * dirs[..., None, :] * lens[..., None, None])
    positions_idx = positions_mm / voxel + vol_center
    normalized = 2.0 * positions_idx / (shape_t - 1.0) - 1.0
    grid = normalized.flip(dims=(-1,))  # (z, y, x) -> (x, y, z) for grid_sample

    ray_leading = grid.shape[:-2]
    H_out_total = int(np.prod(ray_leading))
    grid_5d = (grid
               .reshape(H_out_total, n_samples, 3)
               .permute(1, 0, 2)        # (n_samples, H_out_total, 3)
               .unsqueeze(0)            # (1, n_samples, H_out_total, 3)
               .unsqueeze(2))           # (1, n_samples, 1, H_out_total, 3)

    # Pack mu into (N_b, 1, Nz, Ny, Nx). 3-D inputs become N_b=1.
    mu_batch = mu_tensor.shape[:-3]
    N_b = int(np.prod(mu_batch)) if mu_batch else 1
    nz_, ny_, nx_ = mu_tensor.shape[-3:]
    mu_5d = mu_tensor.reshape(N_b, 1, nz_, ny_, nx_)
    grid_5d_exp = grid_5d.expand(N_b, -1, -1, -1, -1)  # zero-copy broadcast

    sampled = F.grid_sample(mu_5d, grid_5d_exp, mode="bilinear",
                             padding_mode="zeros", align_corners=True)
    # sampled: (N_b, 1, n_samples, 1, H_out_total)
    sampled = sampled[:, 0, :, 0, :]                       # (N_b, n_samples, H_out_total)
    sampled = sampled.permute(0, 2, 1).reshape(N_b, *ray_leading, n_samples)

    ds_cm = lens / n_samples * _MM_TO_CM                   # shape == ray_leading
    line_int = sampled.sum(dim=-1) * ds_cm                 # broadcasts: (N_b, *ray_leading)

    # Restore the original mu batch shape.
    line_int = line_int.reshape(*mu_batch, *ray_leading)
    return line_int


class PointSourceGeometry(Geometry):
    """
    Point X-ray source + flat-panel detector.

    Geometry is defined in mm in a volume-centered frame:
      - source_position_mm: where the X-ray source point sits
      - detector_center_mm: center of the flat detector panel
      - detector_pixel_size_mm: pixel pitch (assumed square)
      - detector_shape: (Ny_det, Nx_det) i.e. (rows, cols)

    The detector panel is, by default, oriented so its outward normal
    points back toward the source. The in-plane axes (det_u, det_v) are
    chosen as the global +x and +z directions projected into the detector
    plane (Gram-Schmidt). Override by passing ``detector_u`` and
    ``detector_v`` explicitly if you need a tilted panel.
    """

    def __init__(self,
                 volume_shape: tuple[int, int, int],
                 voxel_size_mm,
                 source_position_mm,
                 detector_center_mm,
                 detector_shape: tuple[int, int],
                 detector_pixel_size_mm: float,
                 detector_u: Optional[np.ndarray] = None,
                 detector_v: Optional[np.ndarray] = None):
        self.volume_shape = tuple(volume_shape)
        if np.isscalar(voxel_size_mm):
            voxel_size_mm = (float(voxel_size_mm),) * 3
        self.voxel_size_mm = tuple(float(v) for v in voxel_size_mm)
        self.detector_shape = tuple(detector_shape)
        self.detector_pixel_size_mm = float(detector_pixel_size_mm)
        self.source_position_mm = np.asarray(source_position_mm, dtype=np.float64)  # (z, y, x)
        self.detector_center_mm = np.asarray(detector_center_mm, dtype=np.float64)

        # Compute detector orientation if not given.
        if detector_u is None or detector_v is None:
            normal = self.detector_center_mm - self.source_position_mm
            n_norm = np.linalg.norm(normal)
            if n_norm < 1e-9:
                raise ValueError("source_position == detector_center: undefined geometry")
            normal = normal / n_norm
            # Choose det_u as projection of +x (volume frame) into the plane.
            x_axis = np.array([0.0, 0.0, 1.0])  # (z, y, x) order -> +x is last component
            det_u = x_axis - np.dot(x_axis, normal) * normal
            if np.linalg.norm(det_u) < 1e-6:
                # +x parallel to normal: fall back to +y
                y_axis = np.array([0.0, 1.0, 0.0])
                det_u = y_axis - np.dot(y_axis, normal) * normal
            det_u = det_u / np.linalg.norm(det_u)
            # det_v = normal x det_u  (right-handed)
            det_v = np.cross(normal, det_u)
            det_v = det_v / np.linalg.norm(det_v)
            self.det_u = det_u
            self.det_v = det_v
        else:
            self.det_u = np.asarray(detector_u, dtype=np.float64)
            self.det_v = np.asarray(detector_v, dtype=np.float64)

    def get_ray_batch(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (starts_mm, directions, lengths_mm) one ray per detector pixel.

        starts:     (Ny_det, Nx_det, 3) in mm, in volume-centered frame
        directions: (Ny_det, Nx_det, 3) unit vectors
        lengths:    (Ny_det, Nx_det) in mm  (= source-to-pixel distance)

        These shapes are the single-view layout. A multi-angle wrapper
        can return a leading view dim — the ray-cast kernel handles
        arbitrary leading dims.
        """
        ny_det, nx_det = self.detector_shape
        dp = self.detector_pixel_size_mm
        u_range = (np.arange(nx_det) - (nx_det - 1) / 2.0) * dp  # along det_u
        v_range = (np.arange(ny_det) - (ny_det - 1) / 2.0) * dp  # along det_v

        det_pos = (self.detector_center_mm[None, None, :]
                   + u_range[None, :, None] * self.det_u[None, None, :]
                   + v_range[:, None, None] * self.det_v[None, None, :])  # (Ny_det, Nx_det, 3)

        starts = np.broadcast_to(self.source_position_mm, det_pos.shape).copy()
        deltas = det_pos - starts
        lengths = np.linalg.norm(deltas, axis=-1)
        directions = deltas / lengths[..., None]
        return starts, directions, lengths

    # --- line-integral API -------------------------------------------------

    def line_integral_numpy(self, mu_volume: np.ndarray,
                            step_mm: Optional[float] = None) -> np.ndarray:
        starts, dirs, lens = self.get_ray_batch()
        return _ray_cast_numpy(mu_volume, starts, dirs, lens,
                                self.voxel_size_mm, self.volume_shape, step_mm)

    def line_integral_torch(self, mu_tensor, step_mm: Optional[float] = None):
        starts, dirs, lens = self.get_ray_batch()
        return _ray_cast_torch(mu_tensor, starts, dirs, lens,
                                self.voxel_size_mm, self.volume_shape, step_mm)
