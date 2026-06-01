"""Tests for ``src.streamlit_pipeline`` (Stage 6.5 backend).

We do not test the Streamlit UI itself (that needs a real browser).
These tests cover the pipeline functions on synthetic phantoms only;
Digimouse and VHP loaders are skipped when their source data is absent
(typical CI environment).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.streamlit_pipeline import (
    PHANTOM_CHOICES,
    PHANTOM_LOADERS,
    SPECTRUM_CHOICES,
    load_phantom_2d,
    make_results_zip,
    run_reconstruction,
)


# All phantom names that don't require external datasets.
_SYNTHETIC = [
    "Shepp-Logan (analytic 2D)",
    "Derenzo (resolution test)",
    "Uniform disk (sanity check)",
]


def test_registry_matches_ui_choices():
    """Every UI choice has a backing loader."""
    for name in PHANTOM_CHOICES:
        assert name in PHANTOM_LOADERS, f"{name!r} listed but unregistered"


@pytest.mark.parametrize("name", _SYNTHETIC)
def test_load_synthetic_phantom_2d(name):
    p = load_phantom_2d(name)
    assert p["label_2d"].ndim == 2
    assert p["label_2d"].shape == (256, 256)
    assert len(p["voxel_size_mm_2d"]) == 2
    assert isinstance(p["organ_map"], dict)
    # At least two labels (air + tissue) for any meaningful phantom.
    assert len(np.unique(p["label_2d"])) >= 2


@pytest.mark.parametrize("name", _SYNTHETIC)
def test_fbp_runs_and_psnr_reasonable(name):
    """Noise-free FBP at moderate views should give a sensible PSNR.

    Thresholds are intentionally loose (>15 dB) because Hamming-filtered
    FBP on a coarsely-sampled fan beam at 120 views is not pristine;
    the goal is to catch *catastrophic* regressions, not to lock in a
    fragile absolute number.
    """
    result = run_reconstruction(
        phantom_name=name,
        spectrum_choice="Monochromatic 80 keV",
        n_views=120, n0_choice="noise-free",
        method="FBP", fbp_filter="hamming",
    )
    assert result["recon"].shape == result["phantom"].shape
    assert result["recon"].dtype == np.float32
    assert not np.isnan(result["recon"]).any()
    assert result["metrics"]["psnr_db"] > 15.0, (
        f"{name} FBP noise-free PSNR = "
        f"{result['metrics']['psnr_db']:.2f} dB (<15)"
    )


@pytest.mark.parametrize("name", _SYNTHETIC)
def test_osem_runs_and_does_not_diverge(name):
    """OSEM at standard dose should converge to a recon in the physical
    range — max recon mu within an order of magnitude of phantom mu."""
    result = run_reconstruction(
        phantom_name=name,
        spectrum_choice="Monochromatic 80 keV",
        n_views=120, n0_choice="1e5 (standard)",
        method="OSEM",
        osem_iterations=5, osem_subsets=4, osem_tv=0.0,
    )
    recon = result["recon"]
    assert not np.isnan(recon).any()
    assert not np.isinf(recon).any()
    assert recon.max() < 5.0 * result["phantom"].max() + 0.1, (
        f"{name} OSEM diverged: max recon = {recon.max():.3f}, "
        f"phantom max = {result['phantom'].max():.3f}"
    )


def test_polychromatic_path_on_label_phantom():
    """Polychromatic forward proj on a label phantom should produce a
    sensible recon (real spectrum-weighted Beer-Lambert, not a fallback).
    """
    result = run_reconstruction(
        phantom_name="Shepp-Logan (analytic 2D)",
        spectrum_choice="Polychromatic 80 kVp",
        n_views=180, n0_choice="noise-free",
        method="FBP", fbp_filter="hamming",
    )
    recon = result["recon"]
    assert not np.isnan(recon).any()
    assert recon.max() > 0.0
    # Effective energy for poly 80 kVp is ~55 keV (mean E after Al filter);
    # mu_water there is much higher than at 80 keV (~0.22 vs ~0.18).
    assert result["effective_energy_keV"] < 80.0


def test_low_dose_osem_runs():
    """Stress test: very low dose (1e3) + OSEM should still produce a
    finite recon (noisy, but neither NaN nor divergent)."""
    result = run_reconstruction(
        phantom_name="Uniform disk (sanity check)",
        spectrum_choice="Monochromatic 80 keV",
        n_views=180, n0_choice="1e3 (very low-dose)",
        method="OSEM",
        osem_iterations=5, osem_subsets=4, osem_tv=0.001,
    )
    recon = result["recon"]
    assert not np.isnan(recon).any()
    assert recon.max() < 10.0 * result["phantom"].max() + 0.1


# ---------------------------------------------------------------------------
# Data-dependent tests (skipped when atlases are absent)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parent.parent
_HAVE_DIGIMOUSE = (_REPO_ROOT / "data" / "digimouse" / "atlas_380x992x208.hdr").exists()
_HAVE_VHP = (_REPO_ROOT / "data" / "vhp" / "779e7a2a").exists()


@pytest.mark.skipif(not _HAVE_DIGIMOUSE, reason="Digimouse atlas not present")
def test_digimouse_2d_loads_and_recons():
    result = run_reconstruction(
        phantom_name="Digimouse mid-slice (preclinical 2D)",
        spectrum_choice="Monochromatic 80 keV",
        n_views=180, n0_choice="noise-free",
        method="FBP", fbp_filter="hamming",
    )
    assert not np.isnan(result["recon"]).any()


@pytest.mark.skipif(not _HAVE_VHP, reason="VHP 779e7a2a series not present")
def test_vhp_thorax_2d_loads_and_recons():
    """Forward + recon on the cached thorax mid-slice. Build of the cache
    happens on the first call; subsequent calls just load the .npz."""
    result = run_reconstruction(
        phantom_name="VHP thorax mid-slice (clinical 2D)",
        spectrum_choice="Monochromatic 80 keV",
        n_views=180, n0_choice="1e4 (low-dose)",
        method="OSEM",
        osem_iterations=5, osem_subsets=4, osem_tv=0.0,
    )
    recon = result["recon"]
    assert not np.isnan(recon).any()
    assert recon.shape[0] == 512 and recon.shape[1] == 512


# ---------------------------------------------------------------------------
# Results-zip bundle
# ---------------------------------------------------------------------------

def _quick_result_for_zip():
    """Cheap FBP run on Shepp-Logan, used as input to the zip tests."""
    return run_reconstruction(
        phantom_name="Shepp-Logan (analytic 2D)",
        spectrum_choice="Monochromatic 80 keV",
        n_views=60, n0_choice="noise-free",
        method="FBP", fbp_filter="hamming",
    )


def test_make_results_zip_contains_expected_entries():
    """The zip must contain all the files documented in the user-facing
    download description; missing entries would silently break the
    deliverable for users."""
    import io
    import zipfile

    result = _quick_result_for_zip()
    zip_bytes = make_results_zip(result)
    assert isinstance(zip_bytes, (bytes, bytearray))
    assert len(zip_bytes) > 1024, "zip suspiciously small"

    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
    expected = {
        "phantom.npy",
        "sinogram.npy",
        "reconstruction.npy",
        "residual.npy",
        "phantom.dcm",
        "reconstruction.dcm",
        "reconstruction_display.png",
        "metadata.json",
        "README.txt",
    }
    missing = expected - names
    assert not missing, f"missing entries in zip: {missing}"


def test_make_results_zip_dicom_files_loadable():
    """The two DCMs in the zip must be readable by pydicom and must
    contain the same shape as the npy arrays they mirror. Also confirms
    the study UID is shared between the two (they belong to one study,
    different series)."""
    import io
    import zipfile

    import pydicom

    result = _quick_result_for_zip()
    zip_bytes = make_results_zip(result)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        phantom_dcm = pydicom.dcmread(io.BytesIO(zf.read("phantom.dcm")))
        recon_dcm = pydicom.dcmread(io.BytesIO(zf.read("reconstruction.dcm")))

    # Shape parity with the .npy arrays in the bundle.
    Ny, Nx = result["phantom"].shape
    assert (int(phantom_dcm.Rows), int(phantom_dcm.Columns)) == (Ny, Nx)
    assert (int(recon_dcm.Rows), int(recon_dcm.Columns)) == (Ny, Nx)

    # Both reference the same DICOM study but separate series.
    assert phantom_dcm.StudyInstanceUID == recon_dcm.StudyInstanceUID
    assert phantom_dcm.SeriesInstanceUID != recon_dcm.SeriesInstanceUID

    # Pixel spacing matches the run's voxel size.
    vy, vx = result["voxel_size_mm"]
    assert [float(v) for v in phantom_dcm.PixelSpacing] == pytest.approx(
        [vy, vx], abs=1e-6,
    )

    # SeriesDescription reflects the phantom name + method.
    assert result["phantom_name"] in str(phantom_dcm.SeriesDescription)
    assert result["method"] in str(recon_dcm.SeriesDescription)


def test_make_results_zip_metadata_round_trip():
    """metadata.json must parse as JSON and carry the run parameters +
    metrics so a downloaded bundle is self-describing without the app."""
    import io
    import json
    import zipfile

    result = run_reconstruction(
        phantom_name="Uniform disk (sanity check)",
        spectrum_choice="Monochromatic 80 keV",
        n_views=60, n0_choice="1e4 (low-dose)",
        method="OSEM",
        osem_iterations=2, osem_subsets=2, osem_tv=0.0,
    )
    zip_bytes = make_results_zip(result)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        # README is plain text — must decode without errors.
        readme = zf.read("README.txt").decode("utf-8")
        # phantom.npy must be a parseable numpy array.
        phantom_arr = np.load(io.BytesIO(zf.read("phantom.npy")))

    assert meta["phantom_name"] == result["phantom_name"]
    assert meta["method"] == "OSEM"
    assert meta["osem_iterations"] == 2
    assert "psnr_db" in meta["metrics"]
    assert "ssim" in meta["metrics"]
    assert "timestamp_utc" in meta
    assert "1/cm" in readme                                  # units doc
    assert "origin='lower'" in readme                        # axis convention
    assert phantom_arr.shape == result["phantom"].shape
