"""
One-off generator for notebooks/01_multi_angle_projection.ipynb.

Authors the notebook source as readable Python (markdown + code cells)
rather than escaped JSON. Run this script to (re)build the .ipynb file;
the notebook is then executed separately via nbconvert.
"""
import json
import textwrap
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "01_multi_angle_projection.ipynb"


def md(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": textwrap.dedent(src).strip().splitlines(keepends=True),
    }


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": textwrap.dedent(src).strip().splitlines(keepends=True),
    }


cells = [
    md(r"""
    # Notebook 01 — Multi-angle projection and sinogram generation

    Before any reconstruction can happen, we need a **sinogram**: the
    stack of detector readings collected as the X-ray source and
    detector orbit the patient. This notebook builds that pipeline from
    scratch.

    Coverage:

    1. Fan-beam **2-D geometry**, Shepp-Logan central slice → 360-view sinogram
    2. Same geometry on a Digimouse central axial slice
    3. **3-D cone-beam geometry** (CBCT) → 3-D sinogram on a downsampled
       Digimouse volume; we visualise three views and the row/column
       structure that FDK / iterative methods will later consume
    4. The effect of **scatter and quantum noise** on the sinogram

    No reconstruction yet — that starts in Notebook 02 (2-D FBP).

    ## Why this matters

    The forward model in CT is

    $$
    p_\theta(u) \;=\; -\ln \frac{I_\theta(u)}{I_0}
                 \;=\; \int_L \mu(s)\,ds
    $$

    where $L$ is the ray from the source at angle $\theta$ to detector
    pixel $u$. Each row of the sinogram (one $\theta$) is one
    projection; the full sinogram is the input to every reconstruction
    algorithm — analytical (FBP, FDK) or iterative (OSEM). Getting the
    forward physics right is therefore a hard prerequisite for
    everything that follows.
    """),

    code(r"""
    import sys, time
    from pathlib import Path

    import numpy as np
    import matplotlib.pyplot as plt
    import torch

    REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    sys.path.insert(0, str(REPO_ROOT))

    from src.phantom import shepp_logan_3d, load_digimouse
    from src.mu_lookup import mu_map_from_labels
    from src.spectrum import get_spectrum
    from src.multi_angle_geometry import MultiAngleFanBeam2D, MultiAngleConeBeam3D
    from src.sinogram import (
        forward_project_mono,
        forward_project_polychromatic,
        generate_sinogram_2d,
        generate_sinogram_3d,
    )

    FIG_DIR = REPO_ROOT / "results" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch    : {torch.__version__}")
    print(f"device   : {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))
    """),

    md(r"""
    ## Geometry conventions used here

    Both ``MultiAngleFanBeam2D`` and ``MultiAngleConeBeam3D`` use the
    same rotation convention. Stating it explicitly so that the
    reconstruction stage uses a matching forward / back-projection
    pair (reference doc gotcha #12: forward and inverse must agree on
    `endpoint` and angle direction or sinograms emerge sub-pixel
    rotated).

    - **Angle range**: `linspace(0, 2π, n_views, endpoint=False)`. With
      the default `n_views=360` this is 360 evenly-spaced views across
      a full rotation, no duplicate at θ = 2π.
    - **0° source position**: source sits at `(z=0, y=0, x=+SAD)` —
      i.e. on the **+x axis**, right side of the volume when looking
      down the z-axis. The detector centre sits opposite at `x = −DI`
      where `DI = SDD − SAD`.
    - **Rotation direction**: counter-clockwise viewed from +z looking
      toward the origin (right-hand rule). So at θ = 90° the source
      sits on the **+y axis**; at θ = 180° on the **−x axis**.
    - **Cone-beam rotation axis**: `rotation_axis='z'` by default
      (source orbits the xy-plane, clinical convention). The Digimouse
      cone-beam demo below sets `rotation_axis='y'` because the atlas
      stores the body long axis along y.
    - **Why 0° and 180° projections of a symmetric phantom are not
      pixel-identical**: the source and detector both translate during
      rotation (rotating gantry), so the source-to-pixel mapping at
      0° and 180° is a mirror about the central ray, not the
      identity. For a centred symmetric phantom you should expect
      `sinogram[0]` and `flip(sinogram[180°])` to agree to within
      sub-percent. (`tests/test_multi_angle_geometry.py
      ::test_fanbeam_disk_180deg_symmetry` enforces ``atol=1e-3``.)

    ## 1. Fan-beam 2-D — Shepp-Logan central slice

    We start with the simplest CT geometry: a single point source and a
    1-D detector rotate together in a single plane, with the patient
    slice fixed in between. Each view is one row of the sinogram.

    Geometry choice mirrors a typical clinical scanner — source-to-axis
    distance (SAD) = 600 mm, source-to-detector distance (SDD) = 1000
    mm, 360 views over a full rotation. The phantom is the central
    axial slice of a 3-D Shepp-Logan at 1 mm voxel pitch.
    """),

    code(r"""
    # Build a 256x256 Shepp-Logan slice at 1 mm voxel pitch.
    ph_sl = shepp_logan_3d(shape=(96, 256, 256), voxel_size_mm=1.0)
    mid_axial_idx = ph_sl.shape[0] // 2
    sl_label_2d = ph_sl.label_volume[mid_axial_idx]
    sl_mu_2d = mu_map_from_labels(
        sl_label_2d, energy_keV=80.0, organ_map=ph_sl.organ_map
    ).astype(np.float32)

    geom_sl = MultiAngleFanBeam2D(
        volume_shape_2d=sl_mu_2d.shape,
        voxel_size_mm=(ph_sl.voxel_size_mm[1], ph_sl.voxel_size_mm[2]),
        n_views=360,
        detector_n_pixels=384,
        detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0,
        source_to_detector_mm=1000.0,
    )
    print(f"Shepp-Logan slice  : shape={sl_mu_2d.shape}, voxel={ph_sl.voxel_size_mm[1:]} mm")
    print(f"Geometry           : n_views={geom_sl.n_views}, "
          f"det={geom_sl.detector_n_pixels} px @ {geom_sl.detector_pixel_size_mm} mm")
    print(f"SAD={geom_sl.source_to_isocenter_mm} mm, SDD={geom_sl.source_to_detector_mm} mm")
    print(f"Sinogram shape     : {geom_sl.sinogram_shape}")
    """),

    md(r"""
    ### Phantom and individual projections at θ = 0°, 90°, 180°

    Three single views illustrate how the same phantom appears at
    different rotation angles. At θ = 0° the source is on the +x side;
    at 90° on the +y; at 180° on the −x. The detector readings
    (intensity transmission $I/I_0$) reveal the bone shadow rotating
    with the source.
    """),

    code(r"""
    # Compute the full sinogram (will reuse single views from it).
    sino_sl_clean_p = generate_sinogram_2d(
        mu_volume=sl_mu_2d, geometry=geom_sl, backend="pytorch",
    )                                      # (360, 384) line integrals
    sino_sl_clean_I = generate_sinogram_2d(
        mu_volume=sl_mu_2d, geometry=geom_sl, backend="pytorch",
        return_intensity=True,
    )                                      # (360, 384) intensities I/I0

    # Pick three views at 0°, 90°, 180° (their indices in a 360-view sweep).
    pick_angles_deg = [0, 90, 180]
    pick_idx = [int(round(a / 360.0 * geom_sl.n_views)) for a in pick_angles_deg]

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.5),
                              gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    axes[0].imshow(sl_mu_2d, cmap="gray", origin="lower")
    axes[0].set_title("Phantom (µ @ 80 keV)")
    axes[0].set_xlabel("x [vox]"); axes[0].set_ylabel("y [vox]")
    for ax, theta, idx in zip(axes[1:], pick_angles_deg, pick_idx):
        ax.plot(sino_sl_clean_I[idx], color="k")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Detector reading @ θ = {theta}°")
        ax.set_xlabel("detector pixel"); ax.set_ylabel("$I/I_0$")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_shepp_logan_three_views.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    ### Full sinogram

    Stacking all 360 views row by row gives the sinogram. The classic
    sinusoidal traces are the projections of off-centre dense features
    (in Shepp-Logan: bone-rim, internal high-contrast ellipses). A
    point at (y, x) in the image traces a sine wave through the
    sinogram with amplitude $\sqrt{y^2+x^2}$ — hence "sinogram".
    """),

    code(r"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].imshow(sino_sl_clean_I, cmap="gray", aspect="auto",
                    origin="lower", extent=[0, geom_sl.detector_n_pixels,
                                              0, 360])
    axes[0].set_title("Sinogram — intensity ($I/I_0$)")
    axes[0].set_xlabel("detector pixel"); axes[0].set_ylabel("view angle [°]")
    im = axes[1].imshow(sino_sl_clean_p, cmap="hot", aspect="auto",
                         origin="lower", extent=[0, geom_sl.detector_n_pixels,
                                                   0, 360])
    axes[1].set_title("Sinogram — line integrals $p=-\\ln(I/I_0)$")
    axes[1].set_xlabel("detector pixel"); axes[1].set_ylabel("view angle [°]")
    plt.colorbar(im, ax=axes[1], fraction=0.04, pad=0.02, label="$p$ [cm$^{-1}\\cdot$cm]")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_shepp_logan_sinogram.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    ## 2. Fan-beam 2-D — Digimouse central axial slice

    A real anatomical slice from the Digimouse atlas (chest region).
    The body cross-section is no longer rotation-symmetric, so the
    sinogram lacks the symmetry that Shepp-Logan accidentally has —
    each anatomical feature traces its own sine wave.
    """),

    code(r"""
    ph_dm = load_digimouse(downsample=2)        # 0.2 mm voxel, ~10M voxels
    # Pick a slice through the chest (Digimouse y-axis is body length;
    # rotation_axis='y' means each y-index is a separate axial cross-section).
    y_chest = ph_dm.shape[1] // 2 - 30          # near the heart
    dm_label_2d = ph_dm.label_volume[:, y_chest, :]      # shape (Nz, Nx)
    dm_mu_2d = mu_map_from_labels(
        dm_label_2d, energy_keV=80.0, organ_map=ph_dm.organ_map,
    ).astype(np.float32)
    # Inflated-lung correction (label 21 in Digimouse) for visual realism.
    LUNG_LABEL = 21
    LUNG_SCALE = 0.26 / 1.05
    dm_mu_2d[dm_label_2d == LUNG_LABEL] *= LUNG_SCALE

    print(f"Digimouse slice    : shape={dm_mu_2d.shape}, voxel={ph_dm.voxel_size_mm[0]}/{ph_dm.voxel_size_mm[2]} mm")
    print(f"µ range            : [{dm_mu_2d.min():.3f}, {dm_mu_2d.max():.3f}] cm^-1")

    # Geometry sized to the slice (small mouse → small detector).
    geom_dm = MultiAngleFanBeam2D(
        volume_shape_2d=dm_mu_2d.shape,
        voxel_size_mm=(ph_dm.voxel_size_mm[0], ph_dm.voxel_size_mm[2]),
        n_views=360,
        detector_n_pixels=192,
        detector_pixel_size_mm=0.4,
        source_to_isocenter_mm=300.0,
        source_to_detector_mm=500.0,
    )
    sino_dm_clean_p = generate_sinogram_2d(
        mu_volume=dm_mu_2d, geometry=geom_dm, backend="pytorch",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].imshow(dm_mu_2d, cmap="gray", origin="lower",
                    aspect=ph_dm.voxel_size_mm[0] / ph_dm.voxel_size_mm[2])
    axes[0].set_title("Digimouse chest µ-map (slice)")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("z")
    im = axes[1].imshow(sino_dm_clean_p, cmap="hot", aspect="auto",
                         origin="lower", extent=[0, geom_dm.detector_n_pixels,
                                                   0, 360])
    axes[1].set_title("Digimouse sinogram (line integrals)")
    axes[1].set_xlabel("detector pixel"); axes[1].set_ylabel("view angle [°]")
    plt.colorbar(im, ax=axes[1], fraction=0.04, pad=0.02, label="$p$")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_digimouse_2d_sinogram.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    ## 3. Cone-beam 3-D (CBCT) — Digimouse volume

    Real CT scanners use a **2-D flat-panel detector**, so each view is
    a full radiograph (a 2-D image), not a 1-D scan line. The resulting
    sinogram is 3-D, of shape ``(n_views, n_det_row, n_det_col)``. We
    rotate around the Digimouse's long axis (y) so each row of the
    detector corresponds to a different body level (head ↔ tail).

    We downsample Digimouse aggressively (factor 4 → 0.4 mm voxel) and
    use a coarse detector to keep the ray-cast tensor on-GPU. The
    qualitative structure is unaffected.
    """),

    code(r"""
    ph_dm3d = load_digimouse(downsample=2)      # 0.2 mm voxel, ~10M voxels
    dm3d_label = ph_dm3d.label_volume
    dm3d_mu = mu_map_from_labels(
        dm3d_label, energy_keV=80.0, organ_map=ph_dm3d.organ_map,
    ).astype(np.float32)
    dm3d_mu[dm3d_label == LUNG_LABEL] *= LUNG_SCALE
    print(f"Digimouse 3-D      : shape={dm3d_mu.shape}, voxel={ph_dm3d.voxel_size_mm} mm")

    # Micro-CT-scale geometry (the Digimouse atlas is ~100 mm long). High
    # detector resolution gives clear spine / rib visibility; view_chunk
    # caps the GPU memory budget for the ray-position tensor.
    geom_dm3d = MultiAngleConeBeam3D(
        volume_shape=dm3d_mu.shape,
        voxel_size_mm=ph_dm3d.voxel_size_mm,
        n_views=360,
        detector_shape=(384, 192),      # rows along body axis, cols across
        detector_pixel_size_mm=0.3,
        source_to_isocenter_mm=200.0,
        source_to_detector_mm=300.0,
        rotation_axis="y",              # Digimouse long body axis is +y
    )
    print(f"Cone-beam geometry : {geom_dm3d.sinogram_shape}")

    t0 = time.perf_counter()
    # view_chunk processes views in batches to bound peak GPU memory.
    sino_dm3d_p = generate_sinogram_3d(
        mu_volume=dm3d_mu, geometry=geom_dm3d, backend="pytorch",
        view_chunk=10, step_mm=0.3,
    )
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    print(f"Cone-beam projection time: {time.perf_counter() - t0:.2f} s")
    """),

    md(r"""
    ### Three CBCT views: how the volume "unfolds"

    Each view is a 2-D radiograph (a full chest X-ray, essentially) at
    one source position. AP (θ = 0°), Lateral (θ = 90°), and PA (θ =
    180°) all show the same anatomy projected from different
    directions.
    """),

    code(r"""
    fig, axes = plt.subplots(1, 3, figsize=(13, 5))
    for ax, theta in zip(axes, [0, 90, 180]):
        idx = int(round(theta / 360.0 * geom_dm3d.n_views))
        im = ax.imshow(sino_dm3d_p[idx], cmap="gray", origin="lower",
                        aspect="auto")
        ax.set_title(f"CBCT view @ θ = {theta}°")
        ax.set_xlabel("det col (fan)"); ax.set_ylabel("det row (axial)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_digimouse_3d_three_views.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    ### A sinogram "stack" view

    Plotting the same detector column across all views, stacked
    vertically, recovers the classic sinogram appearance — one for
    every detector row. The choice of detector row is a choice of which
    axial body slice we are looking at.
    """),

    code(r"""
    # Pick a few detector rows that cut through different body levels.
    n_row = geom_dm3d.detector_shape[0]
    row_choices = [int(0.3 * n_row), int(0.5 * n_row), int(0.7 * n_row)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, r in zip(axes, row_choices):
        im = ax.imshow(sino_dm3d_p[:, r, :], cmap="hot", aspect="auto",
                        origin="lower",
                        extent=[0, geom_dm3d.detector_shape[1], 0, 360])
        ax.set_title(f"Sinogram at det_row = {r} (of {n_row})")
        ax.set_xlabel("detector col"); ax.set_ylabel("view angle [°]")
        plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_digimouse_3d_sinogram_stacks.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    ## 4. Effect of scatter + Poisson noise

    A "clean" sinogram is the noise-free, scatter-free output of the
    forward physics. Real CT acquisitions include:

    - **Quantum (Poisson) noise**: photon counting variance with mean
      $N_0 \cdot I/I_0$, so log-transformed noise has variance
      $\approx 1/N$. Low-dose CT operates at $N_0 \sim 10^3$ to
      $10^4$ per pixel; standard chest CT is closer to $10^5$.
    - **Scatter**: photons that Compton-scatter inside the patient
      land on the detector at unintended positions, adding a soft
      spatial offset. We model it with a Boone-style Gaussian-kernel
      approximation calibrated to a scatter-to-primary ratio (SPR) of
      ~0.2 per view.

    Both effects degrade the sinogram and, downstream, the
    reconstructed image. The OSEM stage will be designed to be aware
    of the Poisson statistics and recover better than FBP in the
    low-dose regime.
    """),

    code(r"""
    rng = np.random.default_rng(seed=42)
    sino_sl_noisy_p = generate_sinogram_2d(
        mu_volume=sl_mu_2d, geometry=geom_sl, backend="pytorch",
        add_scatter=True, scatter_sigma_mm=5.0, scatter_spr=0.2,
        add_noise=True, N0_photons_per_pixel=1e4,    # low-ish dose for visibility
        rng=rng,
    )

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    im0 = axes[0].imshow(sino_sl_clean_p, cmap="hot", aspect="auto",
                          origin="lower", extent=[0, geom_sl.detector_n_pixels, 0, 360])
    axes[0].set_title("Clean sinogram")
    plt.colorbar(im0, ax=axes[0], fraction=0.04, pad=0.02)

    im1 = axes[1].imshow(sino_sl_noisy_p, cmap="hot", aspect="auto",
                          origin="lower", extent=[0, geom_sl.detector_n_pixels, 0, 360])
    axes[1].set_title("With scatter (SPR=0.2) + Poisson noise ($N_0=10^4$)")
    plt.colorbar(im1, ax=axes[1], fraction=0.04, pad=0.02)

    im2 = axes[2].imshow(sino_sl_noisy_p - sino_sl_clean_p, cmap="seismic",
                          aspect="auto", origin="lower",
                          extent=[0, geom_sl.detector_n_pixels, 0, 360],
                          vmin=-0.5, vmax=0.5)
    axes[2].set_title("Noisy − clean (residual)")
    plt.colorbar(im2, ax=axes[2], fraction=0.04, pad=0.02)
    for ax in axes:
        ax.set_xlabel("detector pixel"); ax.set_ylabel("view angle [°]")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_clean_vs_noisy_sinogram.png", dpi=140, bbox_inches="tight")
    plt.show()

    print(f"Clean   p range : [{sino_sl_clean_p.min():.3f}, {sino_sl_clean_p.max():.3f}]")
    print(f"Noisy   p range : [{sino_sl_noisy_p.min():.3f}, {sino_sl_noisy_p.max():.3f}]")
    print(f"Residual std    : {(sino_sl_noisy_p - sino_sl_clean_p).std():.4f}")
    print("Note: residual values can be negative — Poisson outcomes above the")
    print("no-attenuation mean give I > 1 → -log(I) < 0. This is expected and")
    print("must NOT be clipped before reconstruction.")
    """),

    md(r"""
    ## Summary

    - We can now generate **2-D fan-beam** and **3-D cone-beam**
      sinograms for any of the available phantoms, with a clean
      numerical pipeline (mono / poly / +scatter / +noise) and a CUDA
      backend that batches all views in a single ray-cast call.
    - Sinograms in the line-integral domain $p = -\ln(I/I_0)$ are the
      direct input to every reconstruction method we will implement.
    - Noise and scatter visibly perturb the sinogram; reconstruction
      methods differ in how robustly they handle these perturbations
      (FBP filters them in; OSEM models them).

    Next: Notebook 02 implements **2-D fan-beam FBP** with a
    hand-rolled Ram-Lak filter and reconstructs these sinograms.
    """),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}


NB_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {NB_PATH}")
