"""
Multi-angle projection geometries for CT and CBCT reconstruction.

This module defines two geometries that drive forward projection across
many source positions (one per "view" / "angle"), producing the input
sinogram that any reconstruction algorithm (FBP, FDK, OSEM) consumes.

Geometries
----------
``MultiAngleFanBeam2D``
    Slice-by-slice 2D fan-beam scan. A 1-D detector and a single point
    source orbit a single phantom slice in the xy plane. Produces a
    sinogram of shape ``(n_views, n_det_pixels)``. Typical clinical CT
    helical / sequential acquisitions reduce to this when reconstructing
    one axial slice at a time after fan-to-parallel rebinning.

``MultiAngleConeBeam3D``
    Full 3D CBCT scan. A 2-D flat-panel detector and a point source orbit
    the volume. Produces a sinogram of shape
    ``(n_views, n_det_row, n_det_col)``. Reconstructed by FDK
    (Feldkamp, Davis & Kress 1984) or by iterative methods.

Both classes:
    - Default to ``angles = linspace(0, 2π, n_views, endpoint=False)``
      with ``n_views = 360``. The endpoint-exclusive convention is
      required for forward / inverse consistency (see
      reference_for_xray_ct.md gotcha #12). Users may pass an explicit
      ``angles_rad`` vector to override.
    - Reuse the ellipsis-batched ray-cast kernel ``_ray_cast_torch`` /
      ``_ray_cast_numpy`` from ``geometry.py`` with ``n_views`` placed as
      the leading batch dimension of the ray tensors, so all views are
      cast in a single kernel call on the GPU. **No Python loop over
      angles is used** (reference doc gotcha #1: such loops cost roughly
      7× via GPU kernel launch overhead).

Coordinate convention
---------------------
- World frame is (z, y, x), mm, centred on the volume's geometric centre
  (consistent with ``geometry.py``).
- Default rotation axis is ``z`` (clinical convention: source orbits the
  axial / xy plane; ``z`` is the slice-stacking axis / inferior-superior
  axis). The cone-beam class also supports ``rotation_axis='y'`` for
  phantoms whose long anatomical axis lies along ``y`` (e.g. the
  Digimouse atlas as stored).
- At angle ``θ = 0`` the source sits on the +x side; at θ = π/2 it sits
  on the +y side (rotation_axis='z') or +z side (rotation_axis='y').
- ``source_to_isocenter_mm`` (SAD) and ``source_to_detector_mm`` (SDD)
  default to clinical values 600 / 1000 mm. The detector is positioned
  on the opposite side of the isocenter from the source at distance
  ``SDD - SAD``.

Simplifying assumptions
-----------------------
- Circular orbit only (no helical, no offset / wobble).
- Detector panel is flat, square pixels, normal pointed back at source.
- Point source (no focal-spot size).
- Geometry is rigid: no per-view jitter, no thermal drift.
- Beam is monoenergetic at the geometry level; polychromatic effects are
  handled by ``sinogram.py`` via the energy-bin batch dimension on the
  ``mu`` tensor.

References
----------
- Kak & Slaney, *Principles of Computerized Tomographic Imaging*,
  Chapter 3 (fan-beam geometry and parallel rebinning).
- Feldkamp, Davis & Kress, "Practical cone-beam algorithm", JOSA A
  1(6):612-619, 1984.
- Buzug, *Computed Tomography: From Photon Statistics to Modern Cone-
  Beam CT*, §3.7 (fan-beam geometry), §6.3 (cone-beam geometry).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .geometry import _MM_TO_CM, _ray_cast_numpy, _ray_cast_torch

DEFAULT_N_VIEWS = 360


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_angles(n_views: int,
                  angles_rad: Optional[np.ndarray]) -> np.ndarray:
    """Resolve the angle vector. Default = ``linspace(0, 2π, n_views, endpoint=False)``."""
    if angles_rad is not None:
        a = np.asarray(angles_rad, dtype=np.float64)
        if a.ndim != 1:
            raise ValueError("angles_rad must be a 1-D array")
        return a
    if n_views <= 0:
        raise ValueError(f"n_views must be > 0, got {n_views}")
    return np.linspace(0.0, 2.0 * np.pi, int(n_views), endpoint=False)


# ---------------------------------------------------------------------------
# 2D fan-beam (slice-by-slice CT)
# ---------------------------------------------------------------------------

class MultiAngleFanBeam2D:
    """
    Equiangular 2D fan-beam multi-angle geometry.

    The 2D phantom slice lies in the world xy-plane at z=0. The source
    orbits a circle of radius ``source_to_isocenter_mm`` in the xy-plane.
    A 1-D detector of ``detector_n_pixels`` × ``detector_pixel_size_mm``
    rides on the opposite side of the isocenter at distance
    ``source_to_detector_mm - source_to_isocenter_mm``.

    For a view at angle θ (counter-clockwise from +x):

        source       = ( 0,  SAD sin θ,  SAD cos θ )    in (z, y, x)
        det_center   = ( 0, -DI  sin θ, -DI  cos θ )    DI = SDD - SAD
        det_u (cols) = ( 0,  cos θ,    -sin θ )         in-plane tangent
        pixel i      = det_center + ((i - (N_det-1)/2) * pitch) * det_u

    Implementation: the 2-D slice is internally wrapped as a
    ``(Nz=2, Ny, Nx)`` volume with two identical z-slices so that
    ``_ray_cast_torch`` (which requires ``shape ≥ 2`` in every spatial
    dimension for ``grid_sample`` normalisation) can be reused unchanged.
    All rays have ``z=0``, so they sample the slice value via z-bilinear
    interpolation at the midpoint between the two duplicated slices.
    """

    def __init__(self,
                 volume_shape_2d: tuple[int, int],
                 voxel_size_mm,
                 n_views: int = DEFAULT_N_VIEWS,
                 detector_n_pixels: int = 512,
                 detector_pixel_size_mm: float = 1.0,
                 source_to_isocenter_mm: float = 600.0,
                 source_to_detector_mm: float = 1000.0,
                 angles_rad: Optional[np.ndarray] = None):
        Ny, Nx = int(volume_shape_2d[0]), int(volume_shape_2d[1])
        self.volume_shape_2d = (Ny, Nx)

        if np.isscalar(voxel_size_mm):
            dy = dx = float(voxel_size_mm)
        else:
            dy, dx = (float(v) for v in voxel_size_mm)
        # Dummy z-spacing chosen so that step_mm default (= voxel.min()/2)
        # is governed by the in-plane voxel pitch, not by a tiny / huge dz.
        dz_dummy = max(dy, dx)
        self.voxel_size_mm = (dy, dx)
        self._volume_shape_3d = (2, Ny, Nx)
        self._voxel_size_3d = (dz_dummy, dy, dx)

        self.detector_n_pixels = int(detector_n_pixels)
        self.detector_pixel_size_mm = float(detector_pixel_size_mm)
        self.source_to_isocenter_mm = float(source_to_isocenter_mm)
        self.source_to_detector_mm = float(source_to_detector_mm)
        if self.source_to_detector_mm <= self.source_to_isocenter_mm:
            raise ValueError(
                "source_to_detector_mm must be > source_to_isocenter_mm "
                f"(got SDD={self.source_to_detector_mm}, SAD={self.source_to_isocenter_mm})"
            )

        self.angles_rad = _make_angles(n_views, angles_rad)
        self.n_views = len(self.angles_rad)

    # ----- convenience -----------------------------------------------------
    @property
    def sinogram_shape(self) -> tuple[int, int]:
        """Sinogram shape: ``(n_views, n_det_pixels)``."""
        return (self.n_views, self.detector_n_pixels)

    # ----- ray batch -------------------------------------------------------
    def get_ray_batch(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Batched ray parameters for all views in one shot.

        Returns
        -------
        starts     : ndarray, (n_views, n_det_pixels, 3)  in (z, y, x), mm
        directions : ndarray, (n_views, n_det_pixels, 3)  unit vectors
        lengths    : ndarray, (n_views, n_det_pixels)     in mm
        """
        SAD = self.source_to_isocenter_mm
        SDD = self.source_to_detector_mm
        DI = SDD - SAD
        Ndet = self.detector_n_pixels
        dp = self.detector_pixel_size_mm

        cos_t = np.cos(self.angles_rad)             # (V,)
        sin_t = np.sin(self.angles_rad)             # (V,)

        src = np.zeros((self.n_views, 3), dtype=np.float64)
        src[:, 1] = SAD * sin_t                     # y
        src[:, 2] = SAD * cos_t                     # x

        det_c = np.zeros((self.n_views, 3), dtype=np.float64)
        det_c[:, 1] = -DI * sin_t
        det_c[:, 2] = -DI * cos_t

        det_u = np.zeros((self.n_views, 3), dtype=np.float64)
        det_u[:, 1] = cos_t
        det_u[:, 2] = -sin_t

        u_offsets = (np.arange(Ndet) - (Ndet - 1) / 2.0) * dp     # (Ndet,)

        pix_pos = (det_c[:, None, :]
                   + u_offsets[None, :, None] * det_u[:, None, :])  # (V, Ndet, 3)

        starts = np.broadcast_to(src[:, None, :], pix_pos.shape).copy()
        deltas = pix_pos - starts
        lengths = np.linalg.norm(deltas, axis=-1)
        directions = deltas / lengths[..., None]
        return starts, directions, lengths

    # ----- 2D->3D wrapping -------------------------------------------------
    def _wrap_2d_to_3d_numpy(self, mu_2d: np.ndarray) -> np.ndarray:
        if mu_2d.shape[-2:] != self.volume_shape_2d:
            raise ValueError(
                f"mu.shape[-2:] {mu_2d.shape[-2:]} != volume_shape_2d "
                f"{self.volume_shape_2d}"
            )
        # Identical-slice z-doubling. Leading batch dims (e.g. n_bins for
        # polychromatic stacks) are preserved.
        return np.repeat(mu_2d[..., None, :, :], 2, axis=-3)

    def _wrap_2d_to_3d_torch(self, mu_2d):
        import torch
        if tuple(mu_2d.shape[-2:]) != self.volume_shape_2d:
            raise ValueError(
                f"mu.shape[-2:] {tuple(mu_2d.shape[-2:])} != "
                f"volume_shape_2d {self.volume_shape_2d}"
            )
        # unsqueeze then repeat (contiguous to avoid surprises in
        # downstream reshape inside _ray_cast_torch).
        return mu_2d.unsqueeze(-3).repeat_interleave(2, dim=-3).contiguous()

    # ----- line-integral API ----------------------------------------------
    def line_integral_numpy(self, mu_2d: np.ndarray,
                             step_mm: Optional[float] = None) -> np.ndarray:
        """Line integrals for all views, numpy backend. Returns (n_views, n_det_pixels)."""
        mu_3d = self._wrap_2d_to_3d_numpy(np.asarray(mu_2d, dtype=np.float32))
        starts, dirs, lens = self.get_ray_batch()
        return _ray_cast_numpy(mu_3d, starts, dirs, lens,
                                self._voxel_size_3d, self._volume_shape_3d,
                                step_mm)

    def line_integral_torch(self, mu_2d,
                             step_mm: Optional[float] = None,
                             view_chunk: Optional[int] = None):
        """Line integrals for all views, torch backend. Same output shape.

        ``view_chunk``: optional integer — process views in batches of
        that many to reduce peak GPU memory (default = all in one
        kernel call). See the 3-D class for the motivating regime."""
        import torch
        mu_3d = self._wrap_2d_to_3d_torch(mu_2d)
        starts, dirs, lens = self.get_ray_batch()
        if view_chunk is None or view_chunk >= self.n_views:
            return _ray_cast_torch(mu_3d, starts, dirs, lens,
                                    self._voxel_size_3d,
                                    self._volume_shape_3d, step_mm)
        chunks = []
        for v0 in range(0, self.n_views, int(view_chunk)):
            v1 = min(v0 + int(view_chunk), self.n_views)
            chunk = _ray_cast_torch(
                mu_3d,
                starts[v0:v1], dirs[v0:v1], lens[v0:v1],
                self._voxel_size_3d, self._volume_shape_3d, step_mm,
            )
            chunks.append(chunk)
        # Ray leading dims are (n_views, n_det_pixels). View axis is -2.
        return torch.cat(chunks, dim=-2)


# ---------------------------------------------------------------------------
# 3D cone-beam (CBCT / Feldkamp scan)
# ---------------------------------------------------------------------------

_ROTATION_AXES = {
    "z": (1.0, 0.0, 0.0),   # rotation about +z; source orbits xy-plane (clinical default)
    "y": (0.0, 1.0, 0.0),   # rotation about +y; source orbits xz-plane (body-axis scans)
}


class MultiAngleConeBeam3D:
    """
    Equiangular 3D cone-beam multi-angle geometry (CBCT).

    A point source orbits the isocenter on a circle of radius
    ``source_to_isocenter_mm``. A flat 2-D detector (``n_det_row``,
    ``n_det_col``) sits opposite the source at distance
    ``source_to_detector_mm - source_to_isocenter_mm``. Default
    rotation axis is +z (clinical axial scan); ``rotation_axis='y'`` is
    provided for body-axis scans of phantoms whose anatomy is stored with
    the long axis along y (e.g. the Digimouse atlas as loaded).

    For ``rotation_axis='z'`` and view angle θ:

        source       = ( 0,  SAD sin θ,  SAD cos θ )     in (z, y, x)
        det_center   = ( 0, -DI  sin θ, -DI  cos θ )     DI = SDD - SAD
        det_u (cols) = ( 0,  cos θ,    -sin θ )          in xy plane, fan direction
        det_v (rows) = (+1,  0,         0       )        along +z, axial direction

    For ``rotation_axis='y'`` the orbit is in the xz-plane and the row
    direction is +y:

        source       = ( SAD sin θ,  0,  SAD cos θ )
        det_center   = (-DI  sin θ,  0, -DI  cos θ )
        det_u (cols) = ( cos θ,      0, -sin θ      )
        det_v (rows) = ( 0,         +1,  0          )

    The sinogram for a CBCT scan is the stack of 2-D detector images,
    shape ``(n_views, n_det_row, n_det_col)``.
    """

    def __init__(self,
                 volume_shape: tuple[int, int, int],
                 voxel_size_mm,
                 n_views: int = DEFAULT_N_VIEWS,
                 detector_shape: tuple[int, int] = (256, 256),
                 detector_pixel_size_mm: float = 1.0,
                 source_to_isocenter_mm: float = 600.0,
                 source_to_detector_mm: float = 1000.0,
                 angles_rad: Optional[np.ndarray] = None,
                 rotation_axis: str = "z"):
        Nz, Ny, Nx = (int(v) for v in volume_shape)
        self.volume_shape = (Nz, Ny, Nx)

        if np.isscalar(voxel_size_mm):
            voxel_size_mm = (float(voxel_size_mm),) * 3
        self.voxel_size_mm = tuple(float(v) for v in voxel_size_mm)

        self.detector_shape = (int(detector_shape[0]), int(detector_shape[1]))
        self.detector_pixel_size_mm = float(detector_pixel_size_mm)
        self.source_to_isocenter_mm = float(source_to_isocenter_mm)
        self.source_to_detector_mm = float(source_to_detector_mm)
        if self.source_to_detector_mm <= self.source_to_isocenter_mm:
            raise ValueError(
                "source_to_detector_mm must be > source_to_isocenter_mm "
                f"(got SDD={self.source_to_detector_mm}, SAD={self.source_to_isocenter_mm})"
            )
        if rotation_axis not in _ROTATION_AXES:
            raise ValueError(
                f"rotation_axis must be one of {list(_ROTATION_AXES)}, got {rotation_axis!r}"
            )
        self.rotation_axis = rotation_axis

        self.angles_rad = _make_angles(n_views, angles_rad)
        self.n_views = len(self.angles_rad)

    # ----- convenience -----------------------------------------------------
    @property
    def sinogram_shape(self) -> tuple[int, int, int]:
        """Sinogram shape ``(n_views, n_det_row, n_det_col)``."""
        return (self.n_views, *self.detector_shape)

    # ----- ray batch -------------------------------------------------------
    def get_ray_batch(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Batched rays for all views.

        Returns
        -------
        starts     : ndarray, (n_views, n_det_row, n_det_col, 3)
        directions : ndarray, same shape, unit
        lengths    : ndarray, (n_views, n_det_row, n_det_col)
        """
        SAD = self.source_to_isocenter_mm
        SDD = self.source_to_detector_mm
        DI = SDD - SAD
        n_row, n_col = self.detector_shape
        dp = self.detector_pixel_size_mm
        V = self.n_views

        cos_t = np.cos(self.angles_rad)
        sin_t = np.sin(self.angles_rad)

        src = np.zeros((V, 3), dtype=np.float64)
        det_c = np.zeros((V, 3), dtype=np.float64)
        u_axis = np.zeros((V, 3), dtype=np.float64)
        v_axis = np.zeros((V, 3), dtype=np.float64)

        if self.rotation_axis == "z":
            src[:, 1] = SAD * sin_t
            src[:, 2] = SAD * cos_t
            det_c[:, 1] = -DI * sin_t
            det_c[:, 2] = -DI * cos_t
            u_axis[:, 1] = cos_t
            u_axis[:, 2] = -sin_t
            v_axis[:, 0] = 1.0
        else:  # rotation_axis == 'y'
            src[:, 0] = SAD * sin_t
            src[:, 2] = SAD * cos_t
            det_c[:, 0] = -DI * sin_t
            det_c[:, 2] = -DI * cos_t
            u_axis[:, 0] = cos_t
            u_axis[:, 2] = -sin_t
            v_axis[:, 1] = 1.0

        u_offsets = (np.arange(n_col) - (n_col - 1) / 2.0) * dp     # (n_col,)
        v_offsets = (np.arange(n_row) - (n_row - 1) / 2.0) * dp     # (n_row,)

        pix_pos = (det_c[:, None, None, :]
                   + v_offsets[None, :, None, None] * v_axis[:, None, None, :]
                   + u_offsets[None, None, :, None] * u_axis[:, None, None, :])

        starts = np.broadcast_to(src[:, None, None, :], pix_pos.shape).copy()
        deltas = pix_pos - starts
        lengths = np.linalg.norm(deltas, axis=-1)
        directions = deltas / lengths[..., None]
        return starts, directions, lengths

    # ----- line-integral API ----------------------------------------------
    def line_integral_numpy(self, mu_volume: np.ndarray,
                             step_mm: Optional[float] = None) -> np.ndarray:
        if mu_volume.shape[-3:] != self.volume_shape:
            raise ValueError(
                f"mu.shape[-3:] {mu_volume.shape[-3:]} != "
                f"volume_shape {self.volume_shape}"
            )
        starts, dirs, lens = self.get_ray_batch()
        return _ray_cast_numpy(mu_volume, starts, dirs, lens,
                                self.voxel_size_mm, self.volume_shape, step_mm)

    def line_integral_torch(self, mu_tensor,
                             step_mm: Optional[float] = None,
                             view_chunk: Optional[int] = None):
        """
        Line integrals for all views, torch backend.

        For 3-D cone-beam the ray-position tensor materialised inside
        ``_ray_cast_torch`` scales as ``n_views × n_det_row × n_det_col
        × n_samples × 3`` floats and can exceed GPU memory at high
        resolution / many views (e.g. 360 views × 256 × 128 detector ×
        2500 samples ≈ 350 GB). Pass ``view_chunk=N`` to process views
        in batches of N and concatenate the results along the view
        axis; the per-chunk allocation is then ``N / n_views`` smaller.
        Set ``view_chunk=None`` (default) to keep the original one-shot
        behaviour.
        """
        import torch
        if tuple(mu_tensor.shape[-3:]) != self.volume_shape:
            raise ValueError(
                f"mu.shape[-3:] {tuple(mu_tensor.shape[-3:])} != "
                f"volume_shape {self.volume_shape}"
            )
        starts, dirs, lens = self.get_ray_batch()
        if view_chunk is None or view_chunk >= self.n_views:
            return _ray_cast_torch(mu_tensor, starts, dirs, lens,
                                    self.voxel_size_mm, self.volume_shape,
                                    step_mm)
        chunks = []
        for v0 in range(0, self.n_views, int(view_chunk)):
            v1 = min(v0 + int(view_chunk), self.n_views)
            chunk = _ray_cast_torch(
                mu_tensor,
                starts[v0:v1], dirs[v0:v1], lens[v0:v1],
                self.voxel_size_mm, self.volume_shape, step_mm,
            )
            chunks.append(chunk)
        # Output shape: (*mu_batch_dims, n_views, n_det_row, n_det_col).
        # The view axis is the first one of ray_leading, i.e. -3.
        return torch.cat(chunks, dim=-3)
