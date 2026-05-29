"""Stage 6.4 figure generation script.

Re-runs the DRR cells from `notebooks/06_vhp_demo.ipynb` and saves the
two main figures to `results/figures/`. Notebook stays the source of
truth for documentation; this script is the unattended path so figures
can be regenerated without a Jupyter kernel.
"""
from __future__ import annotations

import os, sys, time
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.vhp_loader import load_vhp_dicom_series, extract_patient_and_thorax
from src.drr import render_drr, render_drrs_multi_angle


def main() -> None:
    fig_dir = REPO_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    data_dir = REPO_ROOT / "data" / "vhp" / "779e7a2a"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device   : {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""),
          flush=True)
    if device == "cuda":
        torch.cuda.empty_cache()

    print("[1/4] Loading VHP cleaned volume...", flush=True)
    vd_raw = load_vhp_dicom_series(data_dir, energy_keV=80.0, verbose=False)
    print(f"      raw shape={vd_raw.mu_volume.shape}, voxel="
          f"{tuple(round(v, 3) for v in vd_raw.voxel_size_mm)} mm", flush=True)
    cleaned, _ = extract_patient_and_thorax(vd_raw, verbose=False)
    print(f"      cleaned shape={cleaned.mu_volume.shape}, "
          f"non-zero={(cleaned.mu_volume > 0).mean()*100:.1f}%", flush=True)
    del vd_raw
    if device == "cuda":
        torch.cuda.empty_cache()

    drr_kwargs = dict(
        voxel_size_mm=cleaned.voxel_size_mm,
        rotation_axis="z",
        source_to_isocenter_mm=600.0,
        source_to_detector_mm=1000.0,
        reference_energy_keV=80.0,
        kvp=80.0,
        polychromatic=True,
        return_intensity=False,
        # detector_pixel_size_mm=4.0 keeps the auto-sized detector at
        # ~298 x 434 = 130 K pixels for the 945-mm volume; step_mm=2.5
        # caps per-ray samples at ~460. Transient ray-position tensor:
        # 130K * 460 * 12 bytes ~ 0.7 GB; intermediate normalisation
        # ops triple this peak, comfortably under the 16 GB consumer
        # GPU budget. Finer pitch (2.5 mm) blows up to 12+ GB transient.
        detector_pixel_size_mm=4.0,
        step_mm=2.5,
        view_chunk=1,
    )

    # VHP DICOM-HFS storage: numpy (z, y, x) = patient (sup, post, left).
    # angle=pi/2 -> source on +y (patient back) -> ray sweeps along the
    # AP axis -> PA/AP clinical view. angle=0 -> source on +x (patient
    # left) -> ray sweeps along LR -> lateral clinical view.
    print("[2/4] AP / PA DRR (angle = pi/2)...", flush=True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    drr_ap = render_drr(cleaned.mu_volume, projection_angle_rad=np.pi / 2,
                          **drr_kwargs)
    t_ap = time.perf_counter() - t0
    print(f"      shape={drr_ap.shape}, range=[{drr_ap.min():.2f}, "
          f"{drr_ap.max():.2f}], t={t_ap:.1f} s", flush=True)

    print("[3/4] Lateral DRR (angle = 0)...", flush=True)
    t0 = time.perf_counter()
    drr_lat = render_drr(cleaned.mu_volume, projection_angle_rad=0.0,
                          **drr_kwargs)
    t_lat = time.perf_counter() - t0
    if device == "cuda":
        peak1 = torch.cuda.max_memory_allocated() / 1e9
    print(f"      shape={drr_lat.shape}, range=[{drr_lat.min():.2f}, "
          f"{drr_lat.max():.2f}], t={t_lat:.1f} s, GPU peak {peak1:.2f} GB",
          flush=True)

    # Main AP + lateral figure.
    # origin='lower' is required for radiological head-up display: the
    # detector v-axis is +z (det_v = (1,0,0) in MultiAngleConeBeam3D
    # with rotation_axis='z'), so row 0 = most-negative z-offset = inferior
    # = feet. Matplotlib's default origin='upper' would put feet at the
    # top of the image; 'lower' places row 0 at the bottom and the
    # superior end at the top, matching the DICOM HFS convention.
    vmax = float(max(drr_ap.max(), drr_lat.max()))
    fig, axes = plt.subplots(1, 2, figsize=(11, 11))
    axes[0].imshow(drr_ap, cmap="gray_r", origin="lower",
                    aspect="equal", vmin=0, vmax=vmax)
    axes[0].set_title("AP / PA DRR\n(source angle = pi/2, source on +y)\n"
                       "clavicle (top) -> upper thigh (bottom)")
    axes[0].axis("off")
    axes[1].imshow(drr_lat, cmap="gray_r", origin="lower",
                    aspect="equal", vmin=0, vmax=vmax)
    axes[1].set_title("Lateral DRR\n(source angle = 0, source on +x)\n"
                       "spine in centre column, ribs cross-sectioned")
    axes[1].axis("off")
    plt.tight_layout()
    out_main = fig_dir / "06_vhp_full_body_drr.png"
    plt.savefig(out_main, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"      saved {out_main.relative_to(REPO_ROOT)}", flush=True)

    # Multi-angle.
    print("[4/4] 8-angle DRR montage...", flush=True)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    angles = np.linspace(0.0, np.pi, 8, endpoint=False)
    t0 = time.perf_counter()
    drrs_multi = render_drrs_multi_angle(
        cleaned.mu_volume, voxel_size_mm=cleaned.voxel_size_mm,
        projection_angles_rad=angles,
        rotation_axis="z",
        source_to_isocenter_mm=600.0, source_to_detector_mm=1000.0,
        reference_energy_keV=80.0, kvp=80.0, polychromatic=True,
        return_intensity=False,
        detector_pixel_size_mm=4.0, step_mm=2.5, view_chunk=1,
    )
    t_multi = time.perf_counter() - t0
    if device == "cuda":
        peak2 = torch.cuda.max_memory_allocated() / 1e9
    print(f"      shape={drrs_multi.shape}, t={t_multi:.1f} s, "
          f"GPU peak {peak2:.2f} GB", flush=True)

    vmax_m = float(drrs_multi.max())
    # hspace=0.35 (vs default 0.2) + per-axis pad=12 prevents the bottom
    # row's images from clipping into the top row's angle labels.
    fig, axes = plt.subplots(2, 4, figsize=(16, 12),
                              gridspec_kw={"hspace": 0.35})
    for i, ax in enumerate(axes.flat):
        ax.imshow(drrs_multi[i], cmap="gray_r", origin="lower",
                   aspect="equal", vmin=0, vmax=vmax_m)
        ax.set_title(f"angle = {np.degrees(angles[i]):.0f}°", pad=12)
        ax.axis("off")
    plt.suptitle("Eight-angle DRR montage — what each CBCT view sees",
                  fontsize=14, y=1.02)
    out_multi = fig_dir / "06_vhp_drr_multi_angle.png"
    plt.savefig(out_multi, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"      saved {out_multi.relative_to(REPO_ROOT)}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
