"""Backend integration layer for the Stage 6.5 Streamlit demo app.

Glue: wraps the existing phantom / forward / reconstruction / metrics
modules into a single ``run_reconstruction()`` entry point that the
Streamlit UI calls per "Run" button press. **No new algorithms are
introduced here**; the module is purely composition of existing pieces:

- ``phantom.shepp_logan_3d`` / ``derenzo_3d`` / ``load_digimouse`` /
  ``vhp_loader``                                             — phantoms
- ``mu_lookup.mu_map_from_labels`` / ``spectrum.get_spectrum``  — physics
- ``multi_angle_geometry.MultiAngleFanBeam2D``              — geometry
- ``sinogram.generate_sinogram_2d``                         — forward
- ``fbp_2d.fbp_2d`` / ``osem.osem_2d``                       — inverse
- ``metrics.psnr`` / ``metrics.ssim``                       — quality

Design notes:
- 2-D only. 3-D recon (~minutes per run) breaks the interactive
  experience.
- Mid-axial slices for Digimouse and VHP thorax are **cached to
  ``results/intermediate/*.npz``** on first call (DICOM / ANALYZE
  parsing is too slow to run per click). The cache files are gitignored.
- Polychromatic path is real (label phantoms): ``generate_sinogram_2d``
  weights the per-bin exponential sums. For the VHP mu-only phantom we
  fall back to **monoenergetic at the spectrum's mean energy** — VHP
  has no per-voxel material label, so true poly would require a
  water-bone basis decomposition (which is out of scope for the demo;
  see ``src/drr.py`` for that path).
- Both FBP and OSEM run on a fan-beam geometry sized to cover the
  phantom's worst-case projected diagonal with a 10% margin.
"""
from __future__ import annotations

import datetime
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .fbp_2d import fbp_2d
from .metrics import psnr, ssim
from .multi_angle_geometry import MultiAngleFanBeam2D
from .mu_lookup import mu as mu_lookup
from .mu_lookup import mu_map_from_labels
from .osem import osem_2d
from .phantom import derenzo_3d, load_digimouse, shepp_logan_3d
from .sinogram import generate_sinogram_2d
from .spectrum import get_spectrum, mean_energy_keV


_REPO_ROOT = Path(__file__).resolve().parent.parent
_CACHE_DIR = _REPO_ROOT / "results" / "intermediate"
_VHP_DATA_DIR = _REPO_ROOT / "data" / "vhp" / "779e7a2a"


# ---------------------------------------------------------------------------
# UI choice registries (consumed by app.py)
# ---------------------------------------------------------------------------

PHANTOM_CHOICES = [
    "Shepp-Logan (analytic 2D)",
    "Derenzo (resolution test)",
    "Uniform disk (sanity check)",
    "Digimouse mid-slice (preclinical 2D)",
    "VHP thorax mid-slice (clinical 2D)",
]

SPECTRUM_CHOICES = [
    "Monochromatic 60 keV",
    "Monochromatic 80 keV",
    "Polychromatic 80 kVp",
    "Polychromatic 120 kVp",
]

FBP_FILTERS = ["ram-lak", "hann", "hamming", "shepp-logan", "cosine"]

N0_CHOICES = [
    "noise-free",
    "1e5 (standard)",
    "1e4 (low-dose)",
    "1e3 (very low-dose)",
]

TV_CHOICES = ["0 (no TV)", "0.0005", "0.001", "0.002", "0.005"]


def _spectrum_meta(choice: str) -> dict:
    """Parse ``spectrum_choice`` into ``{'mono': E}`` xor ``{'poly': kvp}``."""
    table = {
        "Monochromatic 60 keV":   {"mono": 60.0},
        "Monochromatic 80 keV":   {"mono": 80.0},
        "Polychromatic 80 kVp":   {"poly": 80.0},
        "Polychromatic 120 kVp":  {"poly": 120.0},
    }
    if choice not in table:
        raise ValueError(f"unknown spectrum_choice {choice!r}")
    return table[choice]


def _n0_to_float(choice: str) -> Optional[float]:
    if choice == "noise-free":
        return None
    head = choice.split()[0]
    return float(head)


def _tv_choice_to_float(choice: str) -> float:
    if choice.startswith("0 "):
        return 0.0
    return float(choice)


# ---------------------------------------------------------------------------
# 2-D phantom loaders
# ---------------------------------------------------------------------------

def _load_shepp_logan_2d() -> dict:
    """Mid-slice of a 9-slice 3-D Shepp-Logan (slice 4 is exactly z=0,
    where the ellipsoid cross-section equals the 2-D template)."""
    ph = shepp_logan_3d(shape=(9, 256, 256), voxel_size_mm=0.25)
    return {
        "name": "shepp_logan",
        "label_2d": ph.label_volume[4].astype(np.int8),
        "voxel_size_mm_2d": (ph.voxel_size_mm[1], ph.voxel_size_mm[2]),
        "organ_map": dict(ph.organ_map),
    }


def _load_derenzo_2d() -> dict:
    """Derenzo is built as a 2-D template then extruded — any slice works."""
    ph = derenzo_3d(shape=(2, 256, 256), voxel_size_mm=0.25)
    return {
        "name": "derenzo",
        "label_2d": ph.label_volume[0].astype(np.int8),
        "voxel_size_mm_2d": (ph.voxel_size_mm[1], ph.voxel_size_mm[2]),
        "organ_map": dict(ph.organ_map),
    }


def _load_uniform_disk_2d() -> dict:
    Ny = Nx = 256
    voxel = 0.5
    y, x = np.meshgrid(np.arange(Ny), np.arange(Nx), indexing="ij")
    cy, cx = (Ny - 1) / 2, (Nx - 1) / 2
    disk = ((y - cy) ** 2 + (x - cx) ** 2) <= 100 ** 2
    label_2d = disk.astype(np.int8)
    organ_map = {0: "air", 1: "water"}
    return {
        "name": "uniform_disk",
        "label_2d": label_2d,
        "voxel_size_mm_2d": (voxel, voxel),
        "organ_map": organ_map,
    }


def _load_digimouse_2d() -> dict:
    cache = _CACHE_DIR / "cache_digimouse_2d.npz"
    if not cache.exists():
        _build_digimouse_2d_cache(cache)
    data = np.load(cache, allow_pickle=False)
    organ_map_raw = json.loads(str(data["organ_map_json"]))
    organ_map = {int(k): v for k, v in organ_map_raw.items()}
    # Flip y at load so ``imshow(origin='lower')`` shows the head at the
    # top (the Digimouse atlas stores y=0 at the head end; without this
    # flip the mouse appears upside-down in the demo).
    label_2d = data["label_2d"][::-1].copy().astype(np.uint8)
    return {
        "name": "digimouse",
        "label_2d": label_2d,
        "voxel_size_mm_2d": tuple(float(v) for v in data["voxel_size_mm_2d"]),
        "organ_map": organ_map,
    }


def _build_digimouse_2d_cache(out: Path) -> None:
    ph = load_digimouse(downsample=2)
    z_mid = ph.label_volume.shape[0] // 2
    label_2d = ph.label_volume[z_mid].astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        label_2d=label_2d,
        voxel_size_mm_2d=np.array(
            [ph.voxel_size_mm[1], ph.voxel_size_mm[2]], dtype=np.float64,
        ),
        organ_map_json=np.array(json.dumps(ph.organ_map)),
    )


def _load_vhp_thorax_2d() -> dict:
    cache = _CACHE_DIR / "cache_vhp_thorax_2d.npz"
    if not cache.exists():
        _build_vhp_thorax_2d_cache(cache)
    data = np.load(cache)
    # DICOM HFS stores y increasing toward the posterior. With
    # ``imshow(origin='lower')`` the un-flipped slice would put anterior
    # at the bottom — the opposite of the radiological convention.
    # Flip y so the anterior is at the top.
    mu_2d = data["mu_2d"][::-1].copy().astype(np.float32)
    return {
        "name": "vhp_thorax",
        "mu_2d": mu_2d,
        "voxel_size_mm_2d": tuple(float(v) for v in data["voxel_size_mm_2d"]),
        "ref_energy_keV": float(data["ref_energy_keV"]),
    }


def _build_vhp_thorax_2d_cache(out: Path) -> None:
    from .vhp_loader import (
        extract_patient_and_thorax,
        load_vhp_dicom_series,
    )
    vd_raw = load_vhp_dicom_series(_VHP_DATA_DIR, energy_keV=80.0, verbose=False)
    _, thorax = extract_patient_and_thorax(vd_raw, verbose=False)
    z_mid = thorax.mu_volume.shape[0] // 2
    mu_2d = thorax.mu_volume[z_mid].astype(np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        mu_2d=mu_2d,
        voxel_size_mm_2d=np.array(
            [thorax.voxel_size_mm[1], thorax.voxel_size_mm[2]], dtype=np.float64,
        ),
        ref_energy_keV=np.array(80.0),
    )


PHANTOM_LOADERS = {
    "Shepp-Logan (analytic 2D)": _load_shepp_logan_2d,
    "Derenzo (resolution test)": _load_derenzo_2d,
    "Uniform disk (sanity check)": _load_uniform_disk_2d,
    "Digimouse mid-slice (preclinical 2D)": _load_digimouse_2d,
    "VHP thorax mid-slice (clinical 2D)": _load_vhp_thorax_2d,
}


def load_phantom_2d(name: str) -> dict:
    """Dispatch to the registered loader. See ``PHANTOM_CHOICES`` for keys."""
    if name not in PHANTOM_LOADERS:
        raise ValueError(
            f"unknown phantom {name!r}; choose one of {list(PHANTOM_LOADERS)}"
        )
    return PHANTOM_LOADERS[name]()


# ---------------------------------------------------------------------------
# Build mu_2d at the chosen effective energy
# ---------------------------------------------------------------------------

def _build_mu_2d(phantom: dict, effective_energy_keV: float) -> np.ndarray:
    """For label-based phantoms (most of them) look mu(E) up per label.
    For VHP (mu-only) the stored map is at ``ref_energy_keV``; rescale
    by the water mu(E) ratio as a first-order energy interpolation."""
    if "label_2d" in phantom:
        return mu_map_from_labels(
            phantom["label_2d"], effective_energy_keV, phantom["organ_map"],
        ).astype(np.float32)
    # VHP fallback (mu-only).
    ref_e = phantom["ref_energy_keV"]
    ratio = float(mu_lookup("water", effective_energy_keV)
                   / mu_lookup("water", ref_e))
    return (phantom["mu_2d"] * ratio).astype(np.float32)


# ---------------------------------------------------------------------------
# Fan-beam geometry sizing
# ---------------------------------------------------------------------------

def _build_fan_geometry(
    volume_shape_2d: Tuple[int, int],
    voxel_size_mm_2d: Tuple[float, float],
    n_views: int,
) -> MultiAngleFanBeam2D:
    Ny, Nx = volume_shape_2d
    vy, vx = voxel_size_mm_2d
    SAD, SDD = 600.0, 1000.0
    M = SDD / SAD
    D_in = float(np.hypot(Ny * vy, Nx * vx))             # worst-case
    det_pitch = max(M * min(vy, vx), 0.4)                # mm; clamp tiny
    n_det = int(np.ceil(M * D_in * 1.10 / det_pitch))
    n_det += n_det % 2                                    # round to even
    return MultiAngleFanBeam2D(
        volume_shape_2d=(int(Ny), int(Nx)),
        voxel_size_mm=(float(vy), float(vx)),
        n_views=int(n_views),
        detector_n_pixels=int(n_det),
        detector_pixel_size_mm=float(det_pitch),
        source_to_isocenter_mm=SAD,
        source_to_detector_mm=SDD,
    )


# ---------------------------------------------------------------------------
# End-to-end pipeline (the function app.py calls per "Run" click)
# ---------------------------------------------------------------------------

def run_reconstruction(
    *,
    phantom_name: str,
    spectrum_choice: str,
    n_views: int,
    n0_choice: str,
    method: str,
    fbp_filter: str = "hamming",
    osem_iterations: int = 12,
    osem_subsets: int = 4,
    osem_tv: float = 0.0,
    seed: int = 0,
) -> dict:
    """End-to-end CT pipeline for the Streamlit demo.

    1. Load (or build + cache) the 2-D phantom.
    2. Compute mu_2d at the spectrum's effective energy
       (monochromatic E directly, or spectrum mean energy for poly).
    3. Build a fan-beam geometry whose detector covers the worst-case
       projected diagonal.
    4. Forward-project to a sinogram:
         - Label phantom + poly  → real polychromatic per-bin exp sum.
         - Otherwise            → mono Beer-Lambert at effective E.
       Optional Poisson noise at N0 photons/pixel.
    5. Reconstruct with FBP (chosen filter) or OSEM (chosen iters /
       subsets / TV).
    6. Compute PSNR + SSIM against the GT mu_2d.

    Returns a dict; see ``RUN_RECONSTRUCTION_RETURN`` below for keys.
    """
    phantom = load_phantom_2d(phantom_name)
    spec = _spectrum_meta(spectrum_choice)
    is_poly = "poly" in spec

    if is_poly:
        kvp = spec["poly"]
        effective_E = float(mean_energy_keV(kvp))
        spectrum_tuple = get_spectrum(kvp)
    else:
        effective_E = spec["mono"]
        spectrum_tuple = None

    mu_2d = _build_mu_2d(phantom, effective_E)
    geom = _build_fan_geometry(mu_2d.shape, phantom["voxel_size_mm_2d"], n_views)

    n0 = _n0_to_float(n0_choice)
    add_noise = n0 is not None
    rng = np.random.default_rng(seed)
    n0_for_call = n0 if n0 is not None else 1e5    # value ignored when add_noise=False

    # Forward projection. step_mm = voxel.min() (1 sample per in-plane
    # voxel) keeps the position tensor manageable; view_chunk=10 on the
    # poly path further caps the per-chunk allocation since the bin
    # batch (~20 spectrum bins) multiplies memory 20x — at default
    # step_mm = voxel/2 + n_views=180 + det~400 + bins=20 the position
    # tensor exceeds 20 GB on a consumer GPU.
    vmin = float(min(phantom["voxel_size_mm_2d"]))
    step_mm = vmin
    if is_poly and "label_2d" in phantom:
        sino = generate_sinogram_2d(
            label_volume=phantom["label_2d"],
            organ_map=phantom["organ_map"],
            spectrum=spectrum_tuple,
            geometry=geom,
            add_noise=add_noise,
            N0_photons_per_pixel=n0_for_call,
            rng=rng,
            return_intensity=False,
            step_mm=step_mm,
            view_chunk=10,
        )
    else:
        sino = generate_sinogram_2d(
            mu_volume=mu_2d,
            geometry=geom,
            add_noise=add_noise,
            N0_photons_per_pixel=n0_for_call,
            rng=rng,
            return_intensity=False,
            step_mm=step_mm,
        )

    # Reconstruction.
    t0 = time.perf_counter()
    if method == "FBP":
        recon = fbp_2d(
            sino, geom, output_shape=mu_2d.shape,
            output_voxel_size_mm=phantom["voxel_size_mm_2d"],
            filter=fbp_filter,
        )
    elif method == "OSEM":
        recon, _ = osem_2d(
            sino, geom,
            n_subsets=osem_subsets,
            n_iterations=osem_iterations,
            weighted=True,
            tv_lambda=osem_tv,
            verbose=False,
        )
    else:
        raise ValueError(f"unknown method {method!r}")
    elapsed = time.perf_counter() - t0

    recon = np.asarray(recon, dtype=np.float32)
    if recon.shape != mu_2d.shape:
        raise RuntimeError(
            f"recon shape {recon.shape} != phantom shape {mu_2d.shape}"
        )

    psnr_val = float(psnr(recon, mu_2d))
    ssim_val = float(ssim(recon, mu_2d))

    return {
        "phantom_name": phantom["name"],
        "phantom": mu_2d,
        "sinogram": sino.astype(np.float32),
        "recon": recon,
        "metrics": {
            "psnr_db": psnr_val,
            "ssim": ssim_val,
            "elapsed_s": float(elapsed),
        },
        "voxel_size_mm": phantom["voxel_size_mm_2d"],
        "spectrum_choice": spectrum_choice,
        "effective_energy_keV": float(effective_E),
        "n_views": int(n_views),
        "n0_choice": n0_choice,
        "method": method,
        "fbp_filter": fbp_filter if method == "FBP" else None,
        "osem_iterations": osem_iterations if method == "OSEM" else None,
        "osem_subsets": osem_subsets if method == "OSEM" else None,
        "osem_tv": osem_tv if method == "OSEM" else None,
    }


# ---------------------------------------------------------------------------
# Results bundle (zip) — for the download button
# ---------------------------------------------------------------------------

def _array_to_npy_bytes(arr: np.ndarray) -> bytes:
    """Serialize a numpy array to .npy file bytes (memory only, no temp file)."""
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr))
    return buf.getvalue()


def _recon_display_png_bytes(result: dict) -> bytes:
    """Render the reconstruction as a standalone PNG for the zip."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    phantom = result["phantom"]
    recon = result["recon"]
    vy, vx = result["voxel_size_mm"]
    vmax = float(np.percentile(phantom, 99.5)) if phantom.max() > 0 else 1.0

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(
        recon, cmap="gray", origin="lower", aspect=vy / vx,
        vmin=0.0, vmax=vmax,
    )
    title = (
        f"{result.get('phantom_name', 'reconstruction')}  "
        f"({result.get('method', 'recon')})\n"
        f"PSNR = {result['metrics']['psnr_db']:.2f} dB  |  "
        f"SSIM = {result['metrics']['ssim']:.3f}"
    )
    ax.set_title(title)
    ax.axis("off")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _zip_readme(result: dict) -> str:
    Ny, Nx = result["phantom"].shape
    vy, vx = result["voxel_size_mm"]
    n_v, n_d = result["sinogram"].shape
    return (
        "xray-ct-recon — Streamlit demo (Stage 6.5) results bundle\n"
        "==========================================================\n\n"
        "Files\n"
        "-----\n"
        f"phantom.npy                — ground-truth mu map (1/cm).\n"
        f"                             shape = ({Ny}, {Nx}), float32.\n"
        f"sinogram.npy               — simulated fan-beam line integrals\n"
        f"                             p = -ln(I/I0), dimensionless.\n"
        f"                             shape = ({n_v}, {n_d}), float32.\n"
        f"reconstruction.npy         — reconstructed mu map (1/cm), same\n"
        f"                             shape as phantom. FBP may have\n"
        f"                             small negatives at edges; OSEM is\n"
        f"                             clipped >= 0 internally.\n"
        f"residual.npy               — reconstruction - phantom (1/cm).\n"
        f"phantom.dcm                — same image as phantom.npy in DICOM\n"
        f"                             format. HU-rescaled with mu_water\n"
        f"                             = 0.184 1/cm (water -> HU = 0, air\n"
        f"                             -> HU = -1000). Open with 3D\n"
        f"                             Slicer / RadiAnt / Horos / OHIF.\n"
        f"reconstruction.dcm         — same as reconstruction.npy in DICOM\n"
        f"                             format. Same HU rescale; suitable\n"
        f"                             for clinical viewers' default\n"
        f"                             soft-tissue window (W=400, L=40).\n"
        f"reconstruction_display.png — standalone PNG render of the\n"
        f"                             reconstruction (origin='lower').\n"
        f"metadata.json              — all sidebar parameters + measured\n"
        f"                             PSNR / SSIM / recon time, plus the\n"
        f"                             timestamp and shapes.\n\n"
        "Conventions\n"
        "-----------\n"
        f"All 2-D arrays use NumPy (row, col) = (y, x) order, voxel size\n"
        f"vy = {vy:.4f} mm, vx = {vx:.4f} mm. Display in the app uses\n"
        f"matplotlib origin='lower', i.e. row 0 is at the bottom of the\n"
        f"image. For Digimouse and VHP thorax slices the loader flips the\n"
        f"y axis at load time so that the head (Digimouse) / anterior\n"
        f"(VHP) ends up at the top of the displayed image.\n\n"
        "Units\n"
        "-----\n"
        f"mu: 1/cm. Sinogram line integrals: dimensionless (mu * path\n"
        f"length in cm integrated along each ray).\n\n"
        "Reproduce\n"
        "---------\n"
        f"Open the repo's Streamlit app (`streamlit run app.py`) and set\n"
        f"the sidebar parameters listed in metadata.json. The forward and\n"
        f"reverse pipelines are deterministic given the same seed.\n"
    )


def _result_metadata(result: dict) -> dict:
    """Pull the JSON-serializable fields out of a run_reconstruction result."""
    return {
        "phantom_name": result["phantom_name"],
        "spectrum_choice": result["spectrum_choice"],
        "effective_energy_keV": result["effective_energy_keV"],
        "n_views": result["n_views"],
        "n0_choice": result["n0_choice"],
        "method": result["method"],
        "fbp_filter": result.get("fbp_filter"),
        "osem_iterations": result.get("osem_iterations"),
        "osem_subsets": result.get("osem_subsets"),
        "osem_tv": result.get("osem_tv"),
        "voxel_size_mm": [float(v) for v in result["voxel_size_mm"]],
        "phantom_shape": list(result["phantom"].shape),
        "sinogram_shape": list(result["sinogram"].shape),
        "metrics": {k: float(v) for k, v in result["metrics"].items()},
    }


def make_results_zip(result: dict, metadata: Optional[dict] = None) -> bytes:
    """Bundle a finished reconstruction into a downloadable zip.

    Contents (file names match what the Streamlit "Download results" button
    produces):

    - ``phantom.npy``, ``sinogram.npy``, ``reconstruction.npy``,
      ``residual.npy`` — raw arrays (NumPy .npy format).
    - ``phantom.dcm``, ``reconstruction.dcm`` — same images as DICOM
      (HU-rescaled, single slice, mu_water = 0.184) for clinical viewers.
    - ``reconstruction_display.png`` — single-pane recon render.
    - ``metadata.json`` — all sidebar params + metrics + timestamp.
    - ``README.txt`` — describes contents, units, axis conventions.

    Parameters
    ----------
    result : dict
        Output of ``run_reconstruction``.
    metadata : dict, optional
        Extra metadata to merge into ``metadata.json``. Defaults to the
        parameter+metrics dict derived from ``result``.
    """
    from .dicom_export import array_to_dicom, save_dicom_bytes
    from pydicom.uid import generate_uid

    residual = (result["recon"] - result["phantom"]).astype(np.float32)

    meta = _result_metadata(result)
    if metadata:
        meta.update(metadata)
    meta["timestamp_utc"] = (
        datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )

    # Phantom and reconstruction share a Study UID so a viewer groups
    # them under one "study" but keeps separate series so they can be
    # swapped between in Slicer / RadiAnt.
    study_uid = generate_uid()
    voxel_size_mm = tuple(result["voxel_size_mm"])
    # DICOM SpecificCharacterSet defaults to ISO_IR 100 (Latin-1). The
    # em-dash and similar punctuation are not Latin-1 encodable and would
    # be silently replaced — keep series descriptions ASCII-only.
    phantom_ds = array_to_dicom(
        result["phantom"], voxel_size_mm,
        series_description=f"Phantom (ground truth) - {result['phantom_name']}",
        study_instance_uid=study_uid,
    )
    method = result["method"]
    recon_ds = array_to_dicom(
        result["recon"], voxel_size_mm,
        series_description=f"Reconstruction ({method}) - {result['phantom_name']}",
        study_instance_uid=study_uid,
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("phantom.npy", _array_to_npy_bytes(result["phantom"]))
        zf.writestr("sinogram.npy", _array_to_npy_bytes(result["sinogram"]))
        zf.writestr("reconstruction.npy", _array_to_npy_bytes(result["recon"]))
        zf.writestr("residual.npy", _array_to_npy_bytes(residual))
        zf.writestr("phantom.dcm", save_dicom_bytes(phantom_ds))
        zf.writestr("reconstruction.dcm", save_dicom_bytes(recon_ds))
        zf.writestr("reconstruction_display.png", _recon_display_png_bytes(result))
        zf.writestr("metadata.json", json.dumps(meta, indent=2, sort_keys=True))
        zf.writestr("README.txt", _zip_readme(result))
    return buf.getvalue()
