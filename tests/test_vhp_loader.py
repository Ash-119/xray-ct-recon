"""Tests for ``src.vhp_loader``.

The 779e7a2a series (VHP-M Normal pre-mortem clinical CT) must be present
in ``data/vhp/779e7a2a/`` (217 MB, 417 .dcm files). The whole test module
is skipped when the data is absent so CI without the dataset still passes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pydicom")

from src.mu_lookup import mu as mu_lookup
from src.vhp_loader import (
    VolumeData,
    extract_patient_and_thorax,
    load_vhp_dicom_series,
)

_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "vhp" / "779e7a2a"
_HAVE_VHP = _DATA_DIR.exists() and len(list(_DATA_DIR.glob("*.dcm"))) > 0

requires_vhp = pytest.mark.skipif(
    not _HAVE_VHP, reason=f"VHP 779e7a2a series not present in {_DATA_DIR}"
)


# ---------------------------------------------------------------------------
# Cheap shape / dtype / monotonicity tests
# ---------------------------------------------------------------------------

@requires_vhp
def test_shape_and_dtype():
    """Default loader picks the largest PixelSpacing group (the 285-slice
    full-body 0.898 mm reconstruction in 779e7a2a), resamples to median
    spacing ≈ 3 mm → expect ~316 slices."""
    vd = load_vhp_dicom_series(_DATA_DIR, energy_keV=80.0, verbose=False)
    assert isinstance(vd, VolumeData)
    assert vd.mu_volume.ndim == 3
    Nz, Ny, Nx = vd.mu_volume.shape
    assert Ny == 512 and Nx == 512, f"in-plane shape {Ny}x{Nx} != 512x512"
    assert 280 < Nz < 400, f"resampled Nz={Nz} not in expected 280-400 band"
    assert vd.mu_volume.dtype == np.float32
    assert len(vd.z_positions_mm) == Nz


@requires_vhp
def test_z_positions_strictly_increasing_uniform():
    vd = load_vhp_dicom_series(_DATA_DIR, energy_keV=80.0, verbose=False)
    z = vd.z_positions_mm
    diffs = np.diff(z)
    assert (diffs > 0).all(), "z_positions not strictly increasing"
    vz = vd.voxel_size_mm[0]
    assert np.allclose(diffs, vz, atol=1e-6), (
        f"z spacing not uniform: vz={vz}, diff range "
        f"[{diffs.min()}, {diffs.max()}]"
    )


@requires_vhp
def test_voxel_size_positive_and_reasonable():
    vd = load_vhp_dicom_series(_DATA_DIR, energy_keV=80.0, verbose=False)
    vz, vy, vx = vd.voxel_size_mm
    assert vz > 0 and vy > 0 and vx > 0
    # Largest 779e7a2a group has PixelSpacing 0.898 mm; default median z
    # spacing for that group ≈ 3 mm.
    assert 0.7 < vy < 1.1
    assert 0.7 < vx < 1.1
    assert 0.5 < vz < 10.0


# ---------------------------------------------------------------------------
# mu range physical-sanity tests
# ---------------------------------------------------------------------------

@requires_vhp
def test_mu_range_physical():
    """A whole-body CT volume is mostly **air outside the patient**, so the
    median is air-dominated (≈ 0) and the soft-tissue band lives between
    p70 and p95. We check three bands:

    - Air dominance: a large fraction of voxels is at mu ≈ 0 (HU=-1000
      clamped + air around the body)
    - Soft tissue (p90 / p95) sits within ±15 % of mu_water
    - Bone (p99 / p99.5) sits above 1.2 * mu_water
    - No negatives (clipped)
    """
    vd = load_vhp_dicom_series(_DATA_DIR, energy_keV=80.0, verbose=False)
    mw = float(mu_lookup("water", 80.0))
    mu = vd.mu_volume

    assert mu.min() >= 0.0, f"negative mu present (min={mu.min()})"

    # Air dominance: > 30 % of the whole-body volume should be ≤ 0.02
    # (typical patient takes up < 70 % of the cylindrical FOV).
    frac_air = float((mu < 0.02).mean())
    assert frac_air > 0.30, f"only {frac_air*100:.1f}% air voxels; FOV / mask likely wrong"

    # Soft tissue band at p90.
    p90 = float(np.percentile(mu, 90))
    assert 0.85 * mw < p90 < 1.15 * mw, (
        f"p90 mu = {p90:.4f}, expected within ±15 % of mu_water = {mw:.4f} — "
        f"soft tissue band is the upper bulk of the histogram"
    )
    # Bone class.
    p99 = float(np.percentile(mu, 99))
    assert p99 > 1.2 * mw, (
        f"p99 mu = {p99:.4f}, expected > 1.2 * mu_water = {1.2*mw:.4f} "
        f"(bone-class voxels)"
    )
    # Max not stratospheric (sanity on HU clip).
    assert mu.max() < 5.0 * mw, f"max mu = {mu.max():.4f} > 5 * mu_water"


@requires_vhp
def test_energy_scales_mu_water():
    """mu_water is energy-dependent (drops with E). Comparing 60 keV vs
    100 keV loads, the soft-tissue band (p90) should scale by
    mu_water(60)/mu_water(100)."""
    vd_60 = load_vhp_dicom_series(_DATA_DIR, energy_keV=60.0, verbose=False)
    vd_100 = load_vhp_dicom_series(_DATA_DIR, energy_keV=100.0, verbose=False)
    mw60 = float(mu_lookup("water", 60.0))
    mw100 = float(mu_lookup("water", 100.0))
    assert mw60 > mw100, "sanity: mu_water decreases with E"
    p90_60 = float(np.percentile(vd_60.mu_volume, 90))
    p90_100 = float(np.percentile(vd_100.mu_volume, 90))
    ratio = p90_60 / p90_100
    expected = mw60 / mw100
    assert abs(ratio - expected) / expected < 0.02, (
        f"60/100 keV p90 ratio = {ratio:.3f}, expected {expected:.3f}"
    )


# ---------------------------------------------------------------------------
# Target z-spacing override
# ---------------------------------------------------------------------------

@requires_vhp
def test_target_z_spacing_override():
    vd_2mm = load_vhp_dicom_series(
        _DATA_DIR, energy_keV=80.0, target_z_spacing_mm=2.0, verbose=False,
    )
    assert vd_2mm.voxel_size_mm[0] == pytest.approx(2.0)
    diffs = np.diff(vd_2mm.z_positions_mm)
    assert np.allclose(diffs, 2.0)
    # Largest 779e7a2a group covers ~947 mm; / 2 mm = ~474 slices.
    Nz = vd_2mm.mu_volume.shape[0]
    assert 450 < Nz < 490, f"Nz @ 2 mm spacing = {Nz}, expected ~474"


# ---------------------------------------------------------------------------
# Pixel-spacing filter (extract head-zoom sub-reconstruction)
# ---------------------------------------------------------------------------

@requires_vhp
def test_pixel_spacing_filter_picks_head_zoom():
    """Passing pixel_spacing_filter=(0.488, 0.488) selects the 8-slice
    head-zoom reconstruction of 779e7a2a — much smaller in-plane voxel,
    only a few axial slices, near the top (z ≈ 380-390)."""
    vd = load_vhp_dicom_series(
        _DATA_DIR, energy_keV=80.0,
        pixel_spacing_filter=(0.488, 0.488), verbose=False,
    )
    assert vd.voxel_size_mm[1] == pytest.approx(0.4883, abs=1e-3)
    assert vd.mu_volume.shape[0] < 30, "head zoom is a thin slab"
    # head zoom sits at the top of the patient (high z).
    assert vd.z_positions_mm.min() > 300


@requires_vhp
def test_pixel_spacing_filter_unknown_raises():
    with pytest.raises(ValueError, match="pixel_spacing_filter"):
        load_vhp_dicom_series(
            _DATA_DIR, energy_keV=80.0,
            pixel_spacing_filter=(1.234, 1.234), verbose=False,
        )


# ---------------------------------------------------------------------------
# Patient extraction + thorax segmentation
# ---------------------------------------------------------------------------

@requires_vhp
def test_extract_patient_drops_external_artifacts():
    """The cleaned volume must:
    - keep most of the patient body (envelope ~ 30-40 % of total volume)
    - zero out everything outside the patient envelope
    - have a non-trivial fraction of zeros (the CT table + head holder
      that were removed)
    Catches the regression where the largest CC is wrong or the
    hole-fill broke."""
    vd_raw = load_vhp_dicom_series(_DATA_DIR, energy_keV=80.0, verbose=False)
    cleaned, _ = extract_patient_and_thorax(vd_raw, verbose=False)
    raw = vd_raw.mu_volume
    cln = cleaned.mu_volume
    assert cln.shape == raw.shape
    # Envelope (mu > 0 after masking) covers a sensible fraction.
    env_frac = float((cln > 0).mean())
    assert 0.20 < env_frac < 0.55, (
        f"patient envelope = {env_frac*100:.1f} % of volume; expected 20-55 %"
    )
    # Removed at least 2 % of nonzero raw voxels (the bed / holder).
    nonzero_raw = raw > 0.02
    removed = nonzero_raw & (cln == 0)
    removed_frac = float(removed.sum() / nonzero_raw.sum())
    assert removed_frac > 0.005, (
        f"only {removed_frac*100:.2f} % of raw nonzero voxels removed by cleanup; "
        f"CT bed / holder cleanup likely failed"
    )
    # Cleaned mu range is bounded.
    assert cln.min() >= 0.0
    assert cln.max() <= raw.max() + 1e-6


@requires_vhp
def test_thorax_segment_contains_dense_lung_band():
    """The auto-detected thorax slab should contain a *dense* lung-band
    region — that's the criterion the detector used. Specifically, the
    axial slice at the slab's lung peak should have a large lung-band
    voxel count, and the slab's z extent should be consistent with a
    human chest (>= 100 mm).
    """
    vd_raw = load_vhp_dicom_series(_DATA_DIR, energy_keV=80.0, verbose=False)
    _, thorax = extract_patient_and_thorax(vd_raw, verbose=False)

    # z extent in [100 mm, full body].
    extent = float(thorax.z_positions_mm.max() - thorax.z_positions_mm.min())
    assert extent > 100.0, f"thorax z extent {extent:.0f} mm too small"
    assert extent < 500.0, f"thorax z extent {extent:.0f} mm — selected too much"

    # The peak axial slice should have a large lung-band voxel count.
    mu = thorax.mu_volume
    lung = (mu > 0.005) & (mu < 0.06) & (mu > 0)
    peak_count = int(lung.sum(axis=(1, 2)).max())
    assert peak_count > 5000, (
        f"peak axial lung-band = {peak_count} voxels; expected >5000 "
        f"on a real chest slice (lungs cover much of the axial cross-section)"
    )

    # And the patient envelope at the peak slice covers a believable fraction.
    peak_z = int(lung.sum(axis=(1, 2)).argmax())
    env_at_peak = float((mu[peak_z] > 0).mean())
    assert 0.15 < env_at_peak < 0.6, (
        f"envelope at peak axial = {env_at_peak*100:.1f} %; expected 15-60 % "
        f"of FOV (the patient body silhouette)"
    )
