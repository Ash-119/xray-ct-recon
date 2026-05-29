"""Digitally reconstructed radiograph (DRR) from a 3-D mu volume.

A DRR is the **forward** half of CT: simulate a single (or a handful of)
X-ray exposure(s) through a 3-D linear-attenuation volume, producing a
2-D detector image that looks like a clinical chest / abdomen film.
Unlike CT reconstruction, there is no axial truncation constraint and
no orbit — one source position, one detector.

The same Beer-Lambert primitive that powers ``sinogram.py`` is reused
here through the ``MultiAngleConeBeam3D`` geometry with ``n_views=1``
(or N for the multi-angle helper). The only new physics is an optional
**water-bone basis decomposition** so a pre-computed mu volume can be
forward-projected polychromatically without needing the original
material-label volume (which we do not have for the VHP DICOM series).

Polychromatic DRR via 2-basis decomposition
-------------------------------------------
A mu volume loaded at one reference energy ``E_ref`` carries no spectral
information per voxel — to forward-project at multiple energies we need
to know each voxel's mu(E) curve. The simplest physically defensible
model is bilinear water-bone:

    if mu_voxel(E_ref) <= mu_water(E_ref):
        rho_w = mu_voxel(E_ref) / mu_water(E_ref)    # in [0, 1]
        rho_b = 0
    else:
        rho_w = 1
        rho_b = (mu_voxel(E_ref) - mu_water(E_ref))
                / (mu_bone(E_ref) - mu_water(E_ref))

then at any other energy

    mu_voxel(E) = rho_w * mu_water(E) + rho_b * mu_bone(E).

Forward-project ``rho_w`` and ``rho_b`` once (two line-integral images
``A_w`` and ``A_b``). For each spectrum bin ``E_i`` with weight ``w_i``:

    I_eff = sum_i w_i * exp(-A_w * mu_water(E_i) - A_b * mu_bone(E_i)).

Cost: 2 line-integral calls regardless of bin count; the bin loop is on
the small 2-D detector image, not on the volume. This matches the
``forward_project_polychromatic`` strategy in ``sinogram.py`` (which
loops over bin-stacked mu volumes via the leading batch dim), restricted
to two basis volumes.

Caveats
-------
- Bilinear water-bone is a teaching model. Contrast-enhanced regions,
  iodine, and metal are *not* captured by two basis materials. For
  bone-vs-iodine separation a third basis would be needed.
- The decomposition uses mu_lookup, which already accounts for K-edges
  on calcium (bone) — so the spectrum effect is qualitatively correct
  for tungsten / aluminium-filtered tubes at 80-120 kVp.
- DRR is a single-pass forward-only operation, so no iterative noise
  injection. Quantum noise can be applied to the detector image
  externally if desired.

PET <-> X-ray bridge
--------------------
PET attenuation correction is a DRR at 511 keV from a mono mu_511 map.
Diagnostic X-ray DRR is the polychromatic analogue: same ray-cast
primitive, evaluated at every spectrum bin and weighted.
"""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np

from .multi_angle_geometry import MultiAngleConeBeam3D
from .mu_lookup import mu as mu_lookup
from .physics import _resolve_torch_device
from .spectrum import get_spectrum


# Floor on intensity before log: same convention as sinogram.py.
_EPS_INTENSITY = 1e-9


# ---------------------------------------------------------------------------
# Auto-sized detector
# ---------------------------------------------------------------------------

def _suggest_detector(volume_shape: Tuple[int, int, int],
                       voxel_size_mm: Tuple[float, float, float],
                       magnification: float,
                       rotation_axis: str,
                       margin: float = 1.10,
                       pitch_override: Optional[float] = None
                       ) -> Tuple[Tuple[int, int], float]:
    """Pick a detector shape + pitch that covers any silhouette of the volume.

    The transverse extent (det cols) must cover the worst-case projected
    diagonal across the in-plane bounding box; the axial extent (det rows)
    must cover the rotation-axis length. If ``pitch_override`` is given
    (user-provided ``detector_pixel_size_mm``) the shape is sized from
    *that* pitch; otherwise pitch defaults to ``M * voxel.min()`` clamped
    to a sensible minimum so whole-body DRRs do not blow up. Both shape
    dimensions are rounded up to even integers.
    """
    Nz, Ny, Nx = volume_shape
    vz, vy, vx = voxel_size_mm
    if rotation_axis == "z":
        # det_u (cols) spans the (y, x) diagonal; det_v (rows) spans z.
        L_axial = Nz * vz
        D_in = float(np.hypot(Ny * vy, Nx * vx))
    elif rotation_axis == "y":
        L_axial = Ny * vy
        D_in = float(np.hypot(Nz * vz, Nx * vx))
    else:
        raise ValueError(f"unsupported rotation_axis={rotation_axis!r}")

    if pitch_override is not None:
        pitch = float(pitch_override)
    else:
        v_min = min(vz, vy, vx)
        pitch = magnification * v_min
        # Clamp pitch to keep the auto-detector tractable. Real clinical
        # flat-panel pixel sizes are 0.1-0.5 mm; 0.5 mm * M = 0.83 mm is
        # a sensible lower bound for teaching demos with mm-scale voxels.
        pitch = max(pitch, magnification * 0.5)

    n_cols = int(np.ceil(magnification * D_in * margin / pitch))
    n_rows = int(np.ceil(magnification * L_axial * margin / pitch))
    n_cols += n_cols % 2
    n_rows += n_rows % 2
    return (n_rows, n_cols), pitch


# ---------------------------------------------------------------------------
# Water-bone basis decomposition
# ---------------------------------------------------------------------------

def _decompose_water_bone(volume_mu: np.ndarray,
                            reference_energy_keV: float
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """Split mu(E_ref) into (rho_water, rho_bone) basis volumes.

    See module docstring for the bilinear rule. ``rho_water`` is in [0, 1],
    ``rho_bone`` is in [0, ~few] for cortical bone. Returns two float32
    arrays of the same shape as ``volume_mu``.
    """
    mu_w = float(mu_lookup("water", reference_energy_keV))
    mu_b = float(mu_lookup("bone_cortical", reference_energy_keV))
    if mu_b <= mu_w:
        raise ValueError(
            f"mu_bone({reference_energy_keV} keV)={mu_b:.3f} not greater "
            f"than mu_water={mu_w:.3f} — basis decomposition ill-defined"
        )

    mu = np.asarray(volume_mu, dtype=np.float32)
    below = mu <= mu_w
    rho_w = np.where(below, mu / mu_w, 1.0).astype(np.float32)
    rho_b = np.where(below, 0.0, (mu - mu_w) / (mu_b - mu_w)).astype(np.float32)
    # Clamp tiny negatives that can arise from float32 round-trip.
    np.maximum(rho_w, 0.0, out=rho_w)
    np.maximum(rho_b, 0.0, out=rho_b)
    return rho_w, rho_b


# ---------------------------------------------------------------------------
# DRR core
# ---------------------------------------------------------------------------

def _build_single_view_geometry(
    volume_shape: Tuple[int, int, int],
    voxel_size_mm,
    projection_angle_rad: Union[float, np.ndarray],
    source_to_isocenter_mm: float,
    source_to_detector_mm: float,
    detector_shape: Optional[Tuple[int, int]],
    detector_pixel_size_mm: Optional[float],
    rotation_axis: str,
) -> MultiAngleConeBeam3D:
    """Pack the (possibly auto-sized) detector + custom angle vector into
    a ``MultiAngleConeBeam3D``."""
    if np.isscalar(voxel_size_mm):
        vsize = (float(voxel_size_mm),) * 3
    else:
        vsize = tuple(float(v) for v in voxel_size_mm)

    M = source_to_detector_mm / source_to_isocenter_mm

    if detector_shape is None or detector_pixel_size_mm is None:
        auto_shape, auto_pitch = _suggest_detector(
            volume_shape, vsize, M, rotation_axis,
            pitch_override=detector_pixel_size_mm,
        )
        if detector_shape is None:
            detector_shape = auto_shape
        if detector_pixel_size_mm is None:
            detector_pixel_size_mm = auto_pitch

    angles = np.atleast_1d(np.asarray(projection_angle_rad, dtype=np.float64))
    return MultiAngleConeBeam3D(
        volume_shape=volume_shape,
        voxel_size_mm=vsize,
        detector_shape=tuple(int(s) for s in detector_shape),
        detector_pixel_size_mm=float(detector_pixel_size_mm),
        source_to_isocenter_mm=float(source_to_isocenter_mm),
        source_to_detector_mm=float(source_to_detector_mm),
        angles_rad=angles,
        rotation_axis=rotation_axis,
    )


def _line_integral_mono(
    volume_mu: np.ndarray,
    geometry: MultiAngleConeBeam3D,
    *,
    backend: str,
    device,
    step_mm: Optional[float],
    view_chunk: Optional[int],
) -> np.ndarray:
    """Single forward projection of one mu volume → ``(V, n_row, n_col)``."""
    if backend == "cpu":
        return geometry.line_integral_numpy(
            np.asarray(volume_mu, dtype=np.float32), step_mm,
        )
    if backend == "pytorch":
        import torch
        dev = _resolve_torch_device(device)
        mu_t = torch.as_tensor(volume_mu, dtype=torch.float32, device=dev)
        line_int = geometry.line_integral_torch(
            mu_t, step_mm, view_chunk=view_chunk,
        )
        return line_int.detach().cpu().numpy()
    raise ValueError(f"Unknown backend {backend!r}; expected 'cpu' or 'pytorch'.")


def render_drr(
    volume_mu: np.ndarray,
    voxel_size_mm,
    *,
    source_to_isocenter_mm: float = 600.0,
    source_to_detector_mm: float = 1000.0,
    detector_shape: Optional[Tuple[int, int]] = None,
    detector_pixel_size_mm: Optional[float] = None,
    projection_angle_rad: float = 0.0,
    rotation_axis: str = "z",
    reference_energy_keV: float = 80.0,
    kvp: float = 80.0,
    polychromatic: bool = True,
    return_intensity: bool = False,
    backend: str = "pytorch",
    device=None,
    step_mm: Optional[float] = None,
    view_chunk: Optional[int] = None,
) -> np.ndarray:
    """Render a single 2-D digitally reconstructed radiograph (DRR).

    Parameters
    ----------
    volume_mu : ndarray, shape (Nz, Ny, Nx), float32
        Linear attenuation coefficient (1/cm) at ``reference_energy_keV``.
        Build this from a CT load (``vhp_loader``), a label volume
        (``mu_map_from_labels``), or a synthetic phantom.
    voxel_size_mm : float or (vz, vy, vx)
    source_to_isocenter_mm, source_to_detector_mm : float
        Clinical CBCT defaults 600 / 1000 mm (M = 1.667x).
    detector_shape, detector_pixel_size_mm
        Optional override. ``None`` triggers auto-sizing by
        ``_suggest_detector``: pitch = M * voxel.min() (clamped),
        shape covers the worst-case projected silhouette with 10 % margin.
    projection_angle_rad : float
        Single source-position angle. ``0`` = source on +x → AP (front-back)
        for the clinical ``rotation_axis='z'``; ``pi/2`` = source on +y →
        lateral. To render many angles efficiently use
        ``render_drrs_multi_angle``.
    rotation_axis : {'z', 'y'}
        Same convention as ``MultiAngleConeBeam3D``.
    reference_energy_keV : float
        Energy at which ``volume_mu`` was prepared; used for water-bone
        decomposition when ``polychromatic=True``.
    kvp : float
        Tube peak voltage for the polychromatic spectrum
        (``spectrum.get_spectrum``). Ignored when ``polychromatic=False``.
    polychromatic : bool
        ``True`` → bilinear water-bone decomposition + spectrum-weighted
        sum of bin exponentials (see module docstring).
        ``False`` → monoenergetic Beer-Lambert at ``reference_energy_keV``.
    return_intensity : bool
        ``False`` (default) → line integrals ``p = -ln(I/I0)`` (linear in
        the attenuating path, scientific convention).
        ``True`` → transmission ratio ``I/I0`` in (0, 1] (matches the raw
        intensity a clinical detector would read).
    backend, device, step_mm, view_chunk
        Forwarded to the geometry's ``line_integral_*``. Defaults pick
        CUDA if available.

    Returns
    -------
    drr : ndarray, shape ``(n_det_row, n_det_col)``, float32
        Single 2-D detector image.
    """
    if volume_mu.ndim != 3:
        raise ValueError(f"volume_mu must be 3-D, got shape {volume_mu.shape}")

    geom = _build_single_view_geometry(
        volume_shape=volume_mu.shape,
        voxel_size_mm=voxel_size_mm,
        projection_angle_rad=projection_angle_rad,
        source_to_isocenter_mm=source_to_isocenter_mm,
        source_to_detector_mm=source_to_detector_mm,
        detector_shape=detector_shape,
        detector_pixel_size_mm=detector_pixel_size_mm,
        rotation_axis=rotation_axis,
    )

    if not polychromatic:
        line_int = _line_integral_mono(
            volume_mu, geom,
            backend=backend, device=device,
            step_mm=step_mm, view_chunk=view_chunk,
        )[0]                                # (n_row, n_col)
        if return_intensity:
            return np.exp(-line_int).astype(np.float32)
        return line_int.astype(np.float32)

    # Polychromatic via water-bone basis.
    rho_w, rho_b = _decompose_water_bone(volume_mu, reference_energy_keV)
    A_w = _line_integral_mono(
        rho_w, geom, backend=backend, device=device,
        step_mm=step_mm, view_chunk=view_chunk,
    )[0]                                    # cm of water-equivalent (rho * ds)
    A_b = _line_integral_mono(
        rho_b, geom, backend=backend, device=device,
        step_mm=step_mm, view_chunk=view_chunk,
    )[0]                                    # cm of bone-equivalent
    # Note: line integrals come out in mm (rho_* is dimensionless, ds in
    # mm via the geometry kernel), but mu_lookup returns 1/cm. The
    # existing sinogram pipeline handles this via the kernel returning
    # values already in 1/cm * mm = cm-equivalent units when mu is in
    # 1/cm — see geometry._MM_TO_CM. So A_w here is dimensionally
    # "cm of water"; mu_water in 1/cm; product is dimensionless.

    energies, weights = get_spectrum(kvp)
    mu_w_bins = mu_lookup("water", energies)            # (n_bins,) 1/cm
    mu_b_bins = mu_lookup("bone_cortical", energies)    # (n_bins,) 1/cm

    # Vectorised bin sum: T_i shape (n_bins, n_row, n_col).
    A_w_b = A_w[None, :, :]                              # (1, R, C)
    A_b_b = A_b[None, :, :]
    mu_w_v = mu_w_bins.astype(np.float32)[:, None, None]
    mu_b_v = mu_b_bins.astype(np.float32)[:, None, None]
    w_v = weights.astype(np.float32)[:, None, None]
    I_eff = (w_v * np.exp(-A_w_b * mu_w_v - A_b_b * mu_b_v)).sum(axis=0)
    I_eff = I_eff.astype(np.float32)

    if return_intensity:
        return I_eff
    return (-np.log(np.clip(I_eff, _EPS_INTENSITY, None))).astype(np.float32)


def render_drrs_multi_angle(
    volume_mu: np.ndarray,
    voxel_size_mm,
    *,
    projection_angles_rad: np.ndarray,
    source_to_isocenter_mm: float = 600.0,
    source_to_detector_mm: float = 1000.0,
    detector_shape: Optional[Tuple[int, int]] = None,
    detector_pixel_size_mm: Optional[float] = None,
    rotation_axis: str = "z",
    reference_energy_keV: float = 80.0,
    kvp: float = 80.0,
    polychromatic: bool = True,
    return_intensity: bool = False,
    backend: str = "pytorch",
    device=None,
    step_mm: Optional[float] = None,
    view_chunk: Optional[int] = None,
) -> np.ndarray:
    """Render a stack of DRRs at multiple source-position angles.

    Same semantics as ``render_drr`` but takes a 1-D array of angles and
    returns shape ``(n_angles, n_det_row, n_det_col)``. All views share
    the same detector (auto-sized once from the volume bounding box), so
    the geometry's batched ray-cast handles them in one kernel call
    (or chunked via ``view_chunk``).
    """
    angles = np.atleast_1d(np.asarray(projection_angles_rad, dtype=np.float64))
    geom = _build_single_view_geometry(
        volume_shape=volume_mu.shape,
        voxel_size_mm=voxel_size_mm,
        projection_angle_rad=angles,
        source_to_isocenter_mm=source_to_isocenter_mm,
        source_to_detector_mm=source_to_detector_mm,
        detector_shape=detector_shape,
        detector_pixel_size_mm=detector_pixel_size_mm,
        rotation_axis=rotation_axis,
    )

    if not polychromatic:
        line_int = _line_integral_mono(
            volume_mu, geom, backend=backend, device=device,
            step_mm=step_mm, view_chunk=view_chunk,
        )                                   # (V, n_row, n_col)
        if return_intensity:
            return np.exp(-line_int).astype(np.float32)
        return line_int.astype(np.float32)

    rho_w, rho_b = _decompose_water_bone(volume_mu, reference_energy_keV)
    A_w = _line_integral_mono(rho_w, geom, backend=backend, device=device,
                                step_mm=step_mm, view_chunk=view_chunk)
    A_b = _line_integral_mono(rho_b, geom, backend=backend, device=device,
                                step_mm=step_mm, view_chunk=view_chunk)
    energies, weights = get_spectrum(kvp)
    mu_w_bins = mu_lookup("water", energies)
    mu_b_bins = mu_lookup("bone_cortical", energies)
    A_w_b = A_w[None, ...]                              # (1, V, R, C)
    A_b_b = A_b[None, ...]
    mu_w_v = mu_w_bins.astype(np.float32)[:, None, None, None]
    mu_b_v = mu_b_bins.astype(np.float32)[:, None, None, None]
    w_v = weights.astype(np.float32)[:, None, None, None]
    I_eff = (w_v * np.exp(-A_w_b * mu_w_v - A_b_b * mu_b_v)).sum(axis=0)
    I_eff = I_eff.astype(np.float32)

    if return_intensity:
        return I_eff
    return (-np.log(np.clip(I_eff, _EPS_INTENSITY, None))).astype(np.float32)
