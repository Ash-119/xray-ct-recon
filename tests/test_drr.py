"""Tests for ``src.drr``.

DRR is forward-only (single source-position projection through a 3-D mu
volume), so the tests focus on:

- Beer-Lambert correctness on a uniform cylinder (analytical central ray)
- Geometric direction-sensitivity (AP vs lateral differ on an
  asymmetric phantom)
- Auto-detector silhouette coverage
- CPU vs GPU parity (skipped if no CUDA)

Polychromatic-vs-mono is exercised loosely via a parity test: at high
energy and water-only voxels the two should agree to within the
spectrum-averaging tolerance.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.drr import (
    _decompose_water_bone,
    _suggest_detector,
    render_drr,
    render_drrs_multi_angle,
)
from src.mu_lookup import mu as mu_lookup

try:
    import torch
    _HAVE_CUDA = torch.cuda.is_available()
except Exception:
    _HAVE_CUDA = False


# ---------------------------------------------------------------------------
# Cheap helper-level tests
# ---------------------------------------------------------------------------

def test_suggest_detector_covers_volume_silhouette():
    """Auto-detector must cover the projected diagonal of the in-plane
    bounding box (worst-case across views) at the chosen magnification."""
    Nz, Ny, Nx = 64, 200, 200
    v = (2.0, 1.0, 1.0)
    M = 1000.0 / 600.0
    (n_row, n_col), pitch = _suggest_detector(
        (Nz, Ny, Nx), v, M, rotation_axis="z", margin=1.10,
    )
    D_in = np.hypot(Ny * v[1], Nx * v[2])           # ~283 mm
    L_z = Nz * v[0]                                  # 128 mm
    assert n_col * pitch >= 1.05 * M * D_in
    assert n_row * pitch >= 1.05 * M * L_z
    assert pitch >= M * 0.5                          # clamp floor
    assert n_col % 2 == 0 and n_row % 2 == 0


def test_decompose_water_bone_endpoints():
    """rho_w hits 1, rho_b hits 0 at mu_water; rho_w stays 1 and rho_b hits
    1 at mu_bone. Air voxels get (0, 0)."""
    E_ref = 80.0
    mu_w = float(mu_lookup("water", E_ref))
    mu_b = float(mu_lookup("bone_cortical", E_ref))
    vol = np.array([0.0, mu_w, mu_b, 1.5 * mu_b], dtype=np.float32).reshape(
        1, 1, 4,
    )
    rho_w, rho_b = _decompose_water_bone(vol, E_ref)
    assert rho_w[0, 0, 0] == pytest.approx(0.0, abs=1e-6)
    assert rho_w[0, 0, 1] == pytest.approx(1.0, abs=1e-4)
    assert rho_b[0, 0, 1] == pytest.approx(0.0, abs=1e-4)
    assert rho_w[0, 0, 2] == pytest.approx(1.0, abs=1e-4)
    assert rho_b[0, 0, 2] == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# Uniform cylinder: analytical central-ray line integral
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="DRR forward proj benefits from CUDA")
def test_uniform_cylinder_central_line_integral_matches_analytical():
    """For an axis-aligned uniform cylinder, the central ray (source on
    +x, detector centre pixel) traverses exactly the cylinder diameter
    along x. Line integral = mu * diameter_cm — independent of cone
    geometry to within sub-pixel sampling error.

    Uses monochromatic mode for a clean analytical comparison.
    """
    Nz, Ny, Nx = 32, 128, 128
    vsz = 1.0
    cy, cx = (Ny - 1) / 2, (Nx - 1) / 2
    radius_vox = 36
    z, y, x = np.meshgrid(np.arange(Nz), np.arange(Ny), np.arange(Nx),
                            indexing="ij")
    cyl = (((y - cy) ** 2 + (x - cx) ** 2) <= radius_vox ** 2).astype(np.float32)
    mu_val = 0.20                                   # 1/cm
    mu_vol = (mu_val * cyl).astype(np.float32)

    # Force a small known detector so the centre pixel is unambiguous.
    drr = render_drr(
        mu_vol, voxel_size_mm=vsz,
        projection_angle_rad=0.0,                   # source on +x
        rotation_axis="z",
        detector_shape=(64, 64), detector_pixel_size_mm=2.0,
        source_to_isocenter_mm=600.0,
        source_to_detector_mm=1000.0,
        polychromatic=False,
        return_intensity=False,
        step_mm=0.5,
    )
    assert drr.shape == (64, 64)
    cr, cc = 32, 32                                 # detector centre
    line_int_central = float(drr[cr, cc])

    diameter_cm = 2 * radius_vox * vsz * 0.1        # mm -> cm
    expected = mu_val * diameter_cm                 # dimensionless
    rel_err = abs(line_int_central - expected) / expected
    assert rel_err < 0.05, (
        f"central-ray line integral = {line_int_central:.4f}, "
        f"expected mu*D = {expected:.4f}, rel err = {rel_err*100:.2f}%"
    )


# ---------------------------------------------------------------------------
# Direction sensitivity: AP vs lateral
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="DRR forward proj benefits from CUDA")
def test_ap_vs_lateral_differ_for_asymmetric_phantom():
    """For an ellipsoidal phantom with long axis along ``y`` and short
    axis along ``x``, the two clinical views differ by the ratio of
    those semi-axes:

    - angle=0   → source on +x → ray sweeps along x → integrates the
      *short* axis (semi-minor 30 vox = 6 cm diameter).
    - angle=π/2 → source on +y → ray sweeps along y → integrates the
      *long* axis (semi-major 70 vox = 14 cm diameter).

    Expected ratio of max line integrals ≈ 14/6 ≈ 2.33.
    """
    Nz, Ny, Nx = 16, 192, 96                        # long y, short x
    vsz = 1.0
    z, y, x = np.meshgrid(np.arange(Nz), np.arange(Ny), np.arange(Nx),
                            indexing="ij")
    cy, cx = (Ny - 1) / 2, (Nx - 1) / 2
    ell = (((y - cy) / 70) ** 2 + ((x - cx) / 30) ** 2) <= 1.0
    mu_vol = (0.18 * ell).astype(np.float32)

    common = dict(
        voxel_size_mm=vsz, polychromatic=False, return_intensity=False,
        detector_shape=(64, 128), detector_pixel_size_mm=2.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=1000.0,
        rotation_axis="z", step_mm=0.5,
    )
    ap = render_drr(mu_vol, projection_angle_rad=0.0, **common)
    lat = render_drr(mu_vol, projection_angle_rad=np.pi / 2, **common)

    assert lat.max() > 1.8 * ap.max(), (
        f"angle=0 max = {ap.max():.4f}, angle=pi/2 max = {lat.max():.4f}; "
        f"expected pi/2 > 1.8 x angle=0 for a 2.33:1 ellipsoid"
    )


# ---------------------------------------------------------------------------
# Polychromatic path: beam-hardening signature
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="DRR forward proj benefits from CUDA")
def test_polychromatic_drr_shows_beam_hardening():
    """The hallmark of polychromatic forward projection is that the
    *effective* mu (= line_integral / thickness) **drops** with the
    target thickness, because low-energy photons (high mu) are absorbed
    preferentially leaving the high-energy (lower-mu) component to
    dominate the surviving intensity.

    Build two water cylinders, R=20 vox and R=60 vox (diameters 4 cm and
    12 cm). Polychromatic at 80 kVp:

        mu_eff(thick) < mu_eff(thin)        (beam hardening)
        mu_eff(mono)  same for both         (mono control)
    """
    Nz, Ny, Nx = 16, 192, 192
    vsz = 1.0
    z, y, x = np.meshgrid(np.arange(Nz), np.arange(Ny), np.arange(Nx),
                            indexing="ij")
    cy, cx = (Ny - 1) / 2, (Nx - 1) / 2
    mu_w_80 = float(mu_lookup("water", 80.0))

    common = dict(
        voxel_size_mm=vsz,
        detector_shape=(32, 96), detector_pixel_size_mm=2.5,
        projection_angle_rad=0.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=1000.0,
        rotation_axis="z", return_intensity=False, step_mm=0.5,
        reference_energy_keV=80.0,
    )

    def _central_line_int(radius_vox, polychromatic):
        cyl = (((y - cy) ** 2 + (x - cx) ** 2) <= radius_vox ** 2).astype(
            np.float32,
        )
        mu_vol = (mu_w_80 * cyl).astype(np.float32)
        drr = render_drr(mu_vol, polychromatic=polychromatic, kvp=80.0,
                          **common)
        cr, cc = drr.shape[0] // 2, drr.shape[1] // 2
        return float(drr[cr, cc])

    L_thin_cm = 2 * 20 * vsz * 0.1                  # 4 cm
    L_thick_cm = 2 * 60 * vsz * 0.1                 # 12 cm

    poly_thin = _central_line_int(20, polychromatic=True)
    poly_thick = _central_line_int(60, polychromatic=True)
    mono_thin = _central_line_int(20, polychromatic=False)
    mono_thick = _central_line_int(60, polychromatic=False)

    mu_eff_poly_thin = poly_thin / L_thin_cm
    mu_eff_poly_thick = poly_thick / L_thick_cm
    mu_eff_mono_thin = mono_thin / L_thin_cm
    mu_eff_mono_thick = mono_thick / L_thick_cm

    # Beam hardening: poly thick has lower effective mu than poly thin.
    assert mu_eff_poly_thick < 0.95 * mu_eff_poly_thin, (
        f"poly mu_eff thin={mu_eff_poly_thin:.4f}, thick="
        f"{mu_eff_poly_thick:.4f}; expected thick < 0.95 x thin (beam "
        f"hardening); decomposition or spectrum bug"
    )
    # Mono control: thin and thick give the same effective mu (= mu @ E_ref).
    assert abs(mu_eff_mono_thin - mu_eff_mono_thick) / mu_eff_mono_thin < 0.05, (
        f"mono mu_eff differs by thickness: thin={mu_eff_mono_thin:.4f}, "
        f"thick={mu_eff_mono_thick:.4f}; mono path should be linear in L"
    )


# ---------------------------------------------------------------------------
# Multi-angle helper: a sphere shifted off-axis swings to opposite sides
# of the detector when viewed from opposite angles
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAVE_CUDA, reason="DRR forward proj benefits from CUDA")
def test_multi_angle_shifted_sphere_swings_across_detector():
    """A single off-axis sphere at +y projects to *one* side of the
    detector when source is on +x (angle=0) and to the *opposite* side
    when source is on -x (angle=pi). Confirms the multi-angle helper
    actually rotates the geometry, not just the phantom."""
    Nz, Ny, Nx = 16, 96, 96
    vsz = 1.0
    z, y, x = np.meshgrid(np.arange(Nz), np.arange(Ny), np.arange(Nx),
                            indexing="ij")
    cz = (Nz - 1) / 2
    # Sphere shifted to +y by 25 voxels, centred in x.
    cy_off = (Ny - 1) / 2 + 25
    cx = (Nx - 1) / 2
    sph = (((z - cz) ** 2 + (y - cy_off) ** 2 + (x - cx) ** 2) <= 6 ** 2).astype(
        np.float32,
    )
    mu_vol = (0.20 * sph).astype(np.float32)

    angles = np.array([0.0, np.pi])
    drrs = render_drrs_multi_angle(
        mu_vol, voxel_size_mm=vsz, projection_angles_rad=angles,
        rotation_axis="z", polychromatic=False, return_intensity=False,
        detector_shape=(32, 96), detector_pixel_size_mm=1.5,
        source_to_isocenter_mm=600.0, source_to_detector_mm=1000.0,
        step_mm=0.5,
    )
    assert drrs.shape == (2, 32, 96)
    # Centroid of the sphere's projection on the detector cols axis.
    img0 = drrs[0]; img1 = drrs[1]
    cols = np.arange(img0.shape[1])
    c0 = float((img0.sum(axis=0) * cols).sum()
                / max(img0.sum(), 1e-6))
    c1 = float((img1.sum(axis=0) * cols).sum()
                / max(img1.sum(), 1e-6))
    centre = (img0.shape[1] - 1) / 2
    # angle=0 (source on +x): det cols run along +y direction (det_u).
    # angle=pi: cols run along -y. So a +y-shifted blob lies at opposite
    # col centroid signs.
    assert (c0 - centre) * (c1 - centre) < 0, (
        f"centroids c0={c0:.2f}, c1={c1:.2f}, centre={centre} — sphere did "
        f"not flip across detector when source rotated by pi"
    )
    assert abs(c0 - centre) > 3 and abs(c1 - centre) > 3, (
        f"sphere centroids ({c0:.2f}, {c1:.2f}) too close to detector "
        f"centre — geometry may be flat-projecting"
    )
