"""
Automatic cone-beam scan geometry configuration.

Replaces hand-tuned ``MultiAngleConeBeam3D`` parameters with a single
helper that derives SAD, SDD, detector shape, detector pitch, and
``n_views`` from the volume to be imaged plus a scanner-class preset.

Rationale — every parameter is *physics-driven*, not guessed:

1. **SAD / SDD (machine class)** come from a ``scanner_type`` preset.
   These are industry-typical values, not arbitrary numbers:

   - ``preclinical`` desktop small-animal CBCT (xRAD SmART class):
     SAD ≈ 200-300 mm, SDD ≈ 350-500 mm. We use (200, 400).
   - ``clinical`` helical / cone-beam human CT
     (Siemens Somatom, GE Revolution class): SAD ≈ 540-650 mm,
     SDD ≈ 940-1100 mm. We use (600, 1000).

2. **Detector size** must capture the object's silhouette at the widest
   projection angle (transaxial) and the full axial extent, projected
   to the detector plane with magnification ``M = SDD/SAD`` and padded
   by ``coverage_margin``. As the object rotates, its in-plane
   silhouette width peaks at the **diagonal** of its in-plane bounding
   box, so the transaxial detector requirement uses
   :math:`\\sqrt{W_a^2 + W_b^2}` rather than ``max(W_a, W_b)``.

3. **Detector pixel size** ``= voxel_size_transaxial_min × M``. With
   this pitch the detector's iso-plane equivalent pitch (``pitch / M``)
   matches the finest transaxial voxel: detector sampling is not
   coarser than the recon grid.

4. **n_views (Nyquist)** ``≥ π/2 × n_detector_cols`` (Kak & Slaney
   §3.2; the parallel-rebinned fan-beam inherits the same bound). We
   round up to the nearest multiple of 30 for interpretability.

Rotation-axis handling
----------------------
Volumes are stored as ``(Nz, Ny, Nx)``. Which world axis is "axial"
(= rotation axis) depends on the phantom's anatomical convention:

- ``rotation_axis='z'`` — source orbits the xy-plane. Axial = z;
  transaxial = (x, y). This is the clinical default.
- ``rotation_axis='y'`` — source orbits the xz-plane. Axial = y;
  transaxial = (x, z). Use this for phantoms whose long anatomical
  axis is stored along y, e.g. the Digimouse atlas (Ny = 992,
  Nx = 380, Nz = 208).

The detector ROW axis (``det_v`` in
``MultiAngleConeBeam3D``) is the axial axis, so detector_rows is sized
from the rotation-axis extent and detector_cols from the transaxial
diagonal. Setting ``rotation_axis`` correctly is the difference
between "covers head to tail" and "truncates the head".

Limitations
-----------
A circular cone-beam orbit cannot satisfy Tuy's completeness condition
off the central plane. The further a voxel is from z = 0 (in the
axial direction), the larger its cone angle becomes, and the worse
FDK's smooth-attenuation artefact gets. This helper picks **coverage
over quality**: long objects (mouse head-to-tail, full thorax) are
fully imaged but the extreme slices will look soft. Truly long-object
scans should use helical CT, not a single circular orbit.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import numpy as np

from .multi_angle_geometry import MultiAngleConeBeam3D


# (SAD_mm, SDD_mm) preset per scanner class. Values reflect typical
# industry parameters (preclinical desktop CBCT vs clinical CT).
_SCANNER_PRESETS = {
    "preclinical": (200.0, 400.0),
    "clinical":    (600.0, 1000.0),
}


def _next_even(x: float) -> int:
    """Round x UP to the next even positive integer (>= 2)."""
    n = int(math.ceil(x))
    if n < 2:
        return 2
    return n + (n % 2)


def _roundup_to_multiple(x: float, m: int) -> int:
    """Round x UP to the next multiple of m."""
    return int(math.ceil(x / m)) * m


def suggest_cone_beam_geometry(
    volume_shape: Tuple[int, int, int],
    voxel_size_mm: Union[float, Tuple[float, float, float]],
    scanner_type: str = "preclinical",
    rotation_axis: str = "z",
    n_views: Optional[int] = None,
    coverage_margin: float = 1.15,
    angles_rad: Optional[np.ndarray] = None,
    verbose: bool = True,
) -> MultiAngleConeBeam3D:
    """
    Build a ``MultiAngleConeBeam3D`` auto-sized from object dimensions.

    See module docstring for the four decision rules (SAD/SDD preset,
    detector silhouette coverage, Nyquist-matched detector pitch,
    Nyquist-rate n_views).

    Parameters
    ----------
    volume_shape : (Nz, Ny, Nx)
        Voxel count along each axis.
    voxel_size_mm : float or (vz, vy, vx)
        Voxel pitch. Scalar → isotropic.
    scanner_type : {'preclinical', 'clinical'}, default 'preclinical'
        Selects the SAD/SDD preset.
    rotation_axis : {'z', 'y'}, default 'z'
        Which world axis is the rotation (=axial) axis. Use 'y' for
        long-axis-stored phantoms like Digimouse.
    n_views : int, optional
        If None, picks the smallest multiple of 30 that satisfies
        Nyquist: ``ceil(pi/2 * detector_cols)``.
    coverage_margin : float, default 1.15
        Detector covers ``ideal_silhouette × this``. 1.15 = 15 %
        safety pad. Must be > 1.0.
    angles_rad : array, optional
        Override the angle vector (otherwise
        ``linspace(0, 2pi, n_views, endpoint=False)``).
    verbose : bool, default True
        Print the full parameter summary when True.

    Returns
    -------
    MultiAngleConeBeam3D
        Configured geometry. A ``scan_config_summary`` attribute on
        the returned object holds the same text as the verbose
        printout, for downstream code paths that need to inspect it.

    Examples
    --------
    >>> from src.scan_config import suggest_cone_beam_geometry
    >>> g = suggest_cone_beam_geometry(
    ...     volume_shape=(208, 992, 380), voxel_size_mm=0.1,
    ...     scanner_type='preclinical', rotation_axis='y',
    ...     verbose=False,
    ... )
    >>> g.detector_shape[0] * g.detector_pixel_size_mm > 992 * 0.1 * (400/200) * 1.15
    True
    """
    if scanner_type not in _SCANNER_PRESETS:
        raise ValueError(
            f"scanner_type {scanner_type!r} not in {list(_SCANNER_PRESETS)}"
        )
    if rotation_axis not in ("z", "y"):
        raise ValueError(
            f"rotation_axis must be 'z' or 'y', got {rotation_axis!r}"
        )
    if coverage_margin <= 1.0:
        raise ValueError(
            f"coverage_margin must be > 1.0 (no margin = guaranteed "
            f"truncation); got {coverage_margin}"
        )

    Nz, Ny, Nx = (int(s) for s in volume_shape)
    if np.isscalar(voxel_size_mm):
        vz = vy = vx = float(voxel_size_mm)
    else:
        vz, vy, vx = (float(v) for v in voxel_size_mm)

    # 1) SAD / SDD from preset.
    SAD, SDD = _SCANNER_PRESETS[scanner_type]
    M = SDD / SAD

    # 2) Which world axis is axial; the other two are transaxial.
    if rotation_axis == "z":
        axial_mm = Nz * vz
        Wa_mm, Wb_mm = Nx * vx, Ny * vy
        v_transaxial_min = min(vx, vy)
    else:  # 'y'
        axial_mm = Ny * vy
        Wa_mm, Wb_mm = Nx * vx, Nz * vz
        v_transaxial_min = min(vx, vz)

    transaxial_diag_mm = math.sqrt(Wa_mm ** 2 + Wb_mm ** 2)

    # 3) Detector pitch = transaxial voxel × magnification.
    det_pixel_size_mm = v_transaxial_min * M

    # 4) Detector dimensions from silhouette × M × margin / pitch.
    needed_rows = axial_mm * M * coverage_margin / det_pixel_size_mm
    needed_cols = transaxial_diag_mm * M * coverage_margin / det_pixel_size_mm
    det_rows = _next_even(needed_rows)
    det_cols = _next_even(needed_cols)

    # 5) n_views from Nyquist, rounded UP to next multiple of 30.
    nyquist_bound = math.ceil(math.pi / 2.0 * det_cols)
    if n_views is None:
        n_views_resolved = _roundup_to_multiple(nyquist_bound, 30)
    else:
        n_views_resolved = int(n_views)
        if n_views_resolved <= 0:
            raise ValueError(f"n_views must be > 0, got {n_views}")

    summary = (
        f"suggest_cone_beam_geometry  "
        f"(scanner='{scanner_type}', rotation_axis='{rotation_axis}')\n"
        f"  volume               : shape={volume_shape}, "
        f"voxel=({vz:g}, {vy:g}, {vx:g}) mm\n"
        f"  -> axial length    H = {axial_mm:.2f} mm  "
        f"(rotation-axis extent)\n"
        f"  -> transaxial diag W = {transaxial_diag_mm:.2f} mm  "
        f"(sqrt of in-plane bbox)\n"
        f"  SAD / SDD            : {SAD:.0f} / {SDD:.0f} mm   "
        f"(M = SDD/SAD = {M:.3f}x)\n"
        f"  detector pitch       : {det_pixel_size_mm:.4f} mm  "
        f"(= v_transaxial_min * M)\n"
        f"  detector rows (axial)    = {det_rows}   "
        f"(>= {needed_rows:.1f}, H*M*{coverage_margin}/pitch)\n"
        f"  detector cols (transax.) = {det_cols}   "
        f"(>= {needed_cols:.1f}, W*M*{coverage_margin}/pitch)\n"
        f"  n_views              : {n_views_resolved}   "
        f"(Nyquist bound = ceil(pi/2 * det_cols) = {nyquist_bound})\n"
    )
    if verbose:
        print(summary)

    geom = MultiAngleConeBeam3D(
        volume_shape=volume_shape,
        voxel_size_mm=voxel_size_mm,
        n_views=n_views_resolved,
        detector_shape=(det_rows, det_cols),
        detector_pixel_size_mm=det_pixel_size_mm,
        source_to_isocenter_mm=SAD,
        source_to_detector_mm=SDD,
        angles_rad=angles_rad,
        rotation_axis=rotation_axis,
    )
    geom.scan_config_summary = summary
    return geom
