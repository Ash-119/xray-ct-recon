"""
One-off generator for notebooks/03_fdk_3d_demo.ipynb.

Authors the notebook source as readable Python (markdown + code cells)
rather than escaped JSON. Run with ``python notebooks/_build_notebook_03.py``
to (re)generate the .ipynb, then execute the .ipynb via Jupyter / VS Code
to populate the cell outputs.
"""
import json
import textwrap
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "03_fdk_3d_demo.ipynb"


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
    # Notebook 03 — 3D cone-beam Feldkamp-Davis-Kress (FDK)

    Notebook 02 reconstructed a single axial slice with parallel-beam
    FBP after fan-to-parallel rebinning. This notebook generalises to
    full 3-D **cone-beam** geometry — a single point source and a 2-D
    flat detector orbit the volume, yielding a sinogram of shape
    ``(n_views, n_det_row, n_det_col)``. The algorithm is the classical
    **Feldkamp-Davis-Kress (1984)** heuristic, which reuses the 2-D FBP
    pipeline with two additions:

    1. a per-pixel **cosine weight** that corrects for the cone ray
       being geometrically longer than the central ray,
    2. a **weighted back projection** that follows each cone ray back
       into the volume with an inverse-square distance factor.

    The ramp filter is reused unchanged from Stage 2, applied along the
    detector's **fan direction only**. The axial direction is *not*
    filtered — that is the famous "FDK approximation" and the source of
    the cone-beam artefact away from the central plane.

    Coverage:

    1. From 2-D FBP to 3-D FDK (theory)
    2. Cosine weight visualised on a real sinogram
    3. Filtered sinogram along the fan direction
    4. Mid-plane FDK ≈ 2-D FBP (validation)
    5. Cone artefact: axial profile of a uniform cylinder
    6. Digimouse 3-D recon at full resolution (tri-planar slices)
    """),

    md(r"""
    ## 1. From 2-D FBP to 3-D FDK

    ### 2-D fan-beam FBP, restated

    For a 2-D fan-beam scan we (Stage 2):

    - Rebinned ``p_fan(β, u) → p_par(θ, t)`` using
      $\beta = \theta - \pi/2 + \gamma$ and $u = \text{SDD}\,\tan\gamma$
      where $\gamma$ is the fan angle and $t = \text{SAD}\sin\gamma$ is
      the iso-plane intercept.
    - Filtered each parallel projection in the frequency domain with
      the ramp $|\omega|$ (or a windowed variant) at the **iso-plane
      equivalent pitch** $\text{pitch}_{\text{iso}} =
      \text{pitch}_{\text{det}} \cdot \text{SAD}/\text{SDD}$.
    - Back-projected onto the image grid:
      $f(x, y) \approx (\pi/V)\sum_\theta q(\theta, x\cos\theta + y\sin\theta)$.

    ### 3-D cone-beam acquisition

    In 3-D the detector becomes a 2-D panel with columns ``u`` (fan
    direction) and rows ``v`` (axial direction). For a source position
    $\beta$:

    $$
    \text{source}(\beta) = (0,\;\text{SAD}\sin\beta,\;\text{SAD}\cos\beta)
    \quad \text{(rotation\_axis='z')}
    $$

    A cone ray from the source through detector pixel $(u, v)$ is
    parametrised by

    $$
    \cos\theta_{\text{cone}} = \frac{\text{SDD}}{\sqrt{\text{SDD}^2 + u^2 + v^2}}.
    $$

    The cone angle is zero only for the central ray $(u, v) = (0, 0)$.

    ### Feldkamp's three steps

    Feldkamp et al. (1984) noticed that if we treat each axial row of
    the detector as a "slightly tilted fan-beam scan" and apply 2-D
    FBP per row, the result is exact on the central plane and a good
    approximation elsewhere as long as the cone angle stays modest
    ($\lesssim 10^\circ$). Three steps:

    **Step 1 — Cosine weight.** The cone ray is longer than the central
    ray by exactly $\sqrt{\text{SDD}^2 + u^2 + v^2}/\text{SDD}$. The
    measured line integral therefore overcounts attenuation by that
    factor. Pre-multiply by

    $$
    w(u, v) = \frac{\text{SDD}}{\sqrt{\text{SDD}^2 + u^2 + v^2}}
    $$

    so that what enters the filter is "as if" measured along a normal-
    incidence ray. This is the FDK analogue of the cosine factor in 2-D
    fan-beam FBP, lifted into 3-D.

    **Step 2 — Ramp filter along the fan direction only.** Independently
    for each (view, axial row), apply the same 1-D ramp filter we used
    in 2-D FBP. The axial direction is *not* filtered. This is the
    central FDK approximation: rigorously, an exact 3-D inversion would
    require a 2-D ramp that depends on the orbit and the local cone
    angle. FDK ignores that and just reuses the in-plane 1-D filter,
    incurring the cone-beam artefact at large $|v|$.

    Pitch convention (same as 2-D!): filter at the iso-plane equivalent
    pitch $\text{pitch}_{\text{det}} \cdot \text{SAD}/\text{SDD}$. The
    ramp's frequency unit is cycles/length and must be expressed in the
    coordinate the back projector accumulates in (iso, world), not the
    coordinate the detector samples in (magnified by SDD/SAD). Filtering
    at detector pitch produces a recon scaled by exactly SAD/SDD.

    **Step 3 — Weighted back projection.** For each voxel
    $(a, h_x, h_y)$ with axial coord $a$ and in-plane coords
    $(h_x, h_y)$, the source at angle $\beta$ projects the voxel onto
    the detector at

    $$
    s = \text{SAD} - h_x\cos\beta - h_y\sin\beta,
    \quad
    u(\beta) = \text{SDD}\,\frac{-h_x\sin\beta + h_y\cos\beta}{s},
    \quad
    v(\beta) = \text{SDD}\,\frac{a}{s}.
    $$

    Sample the filtered sinogram at $(u(\beta), v(\beta))$ by bilinear
    interpolation, multiply by the inverse-square distance weight
    $(\text{SAD}/s)^2$, and accumulate:

    $$
    \boxed{\;
    f(a, h_x, h_y) \;\approx\; \frac{\pi}{V}\sum_\beta\,
    \biggl(\frac{\text{SAD}}{s(\beta, h_x, h_y)}\biggr)^{\!2}
    q_\beta\!\bigl(u(\beta), v(\beta)\bigr).
    \;}
    $$

    The $(\text{SAD}/s)^2$ factor reflects that voxels closer to the
    source are spanned by more rays per detector pixel, so each ray
    must contribute less to avoid over-counting.
    """),

    code(r"""
    import os, sys, time
    # Reduce CUDA allocator fragmentation before importing torch — this
    # notebook chains forward proj + FDK on a 10M-voxel Digimouse atlas
    # which is sensitive to fragmented free blocks on consumer GPUs.
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    import torch

    REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    sys.path.insert(0, str(REPO_ROOT))

    from src.phantom import shepp_logan_3d, load_digimouse, digimouse_inflated_lung_mu_map
    from src.mu_lookup import mu_map_from_labels
    from src.multi_angle_geometry import MultiAngleFanBeam2D, MultiAngleConeBeam3D
    from src.sinogram import generate_sinogram_2d, generate_sinogram_3d
    from src.fbp_2d import fbp_2d
    from src.fdk_3d import (
        cosine_weight,
        filter_cone_sinogram_rows,
        fdk_back_project,
        fdk_3d,
    )
    from src.scan_config import suggest_cone_beam_geometry

    FIG_DIR = REPO_ROOT / "results" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch    : {torch.__version__}")
    print(f"device   : {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    """),

    md(r"""
    ## 2. Build a 3-D cone-beam sinogram

    We start with a centred-Shepp-Logan 3-D phantom to keep things
    interpretable. A small mid-cone geometry (SDD/SAD = 1.5, modest
    cone angle) gives us room to see the FDK pipeline working without
    being overwhelmed by axial blur.
    """),

    code(r"""
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Compact 3-D Shepp-Logan style phantom for fast iteration.
    ph = shepp_logan_3d(shape=(96, 192, 192), voxel_size_mm=0.6)
    mu_vol = mu_map_from_labels(ph.label_volume, energy_keV=80.0,
                                 organ_map=ph.organ_map).astype(np.float32)
    print(f"Phantom     : shape={mu_vol.shape}, voxel=(0.6 mm)^3, "
          f"mu range [{mu_vol.min():.3f}, {mu_vol.max():.3f}]")

    geom = MultiAngleConeBeam3D(
        volume_shape=mu_vol.shape,
        voxel_size_mm=0.6,
        n_views=180,
        detector_shape=(128, 256),       # rows = axial, cols = fan
        detector_pixel_size_mm=0.8,
        source_to_isocenter_mm=600.0,
        source_to_detector_mm=900.0,
        rotation_axis="z",
    )
    print(f"Geometry    : SAD={geom.source_to_isocenter_mm} mm, "
          f"SDD={geom.source_to_detector_mm} mm  (mag = {geom.source_to_detector_mm/geom.source_to_isocenter_mm:.2f}x)")
    print(f"Detector    : {geom.detector_shape}, pitch={geom.detector_pixel_size_mm} mm")
    print(f"Sino shape  : {geom.sinogram_shape}")

    # step_mm=0.6 = 1 voxel cap; default would be voxel/2 which makes
    # the per-chunk ray-position tensor blow up beyond the 16 GB consumer
    # GPU budget on long (SDD=900 mm) cone rays.
    t0 = time.perf_counter()
    cone_sino = generate_sinogram_3d(mu_volume=mu_vol, geometry=geom,
                                      backend="pytorch", view_chunk=10,
                                      step_mm=0.6)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    print(f"Forward proj: {time.perf_counter() - t0:.2f} s, "
          f"sino range = [{float(cone_sino.min()):.3f}, {float(cone_sino.max()):.3f}]")
    """),

    md(r"""
    ## 3. The three FDK steps, visualised on a real sinogram

    For one view (pick θ = 90° as the lateral) we show the cone-beam
    detector image, the cosine-weighted version, and the ramp-filtered
    version. Watch:

    - **Cosine weight** is darker at the corners (longer cone rays)
      than at the centre (central ray). The detector's centre row /
      column is roughly unchanged (the weight there is ≈ 1).
    - **Ramp filtering along fan only** sharpens horizontal edges
      while leaving vertical (axial) edges untouched. The classic
      negative-undershoot fringes appear next to each peak, just like
      in the 2-D FBP step-by-step (Notebook 02).
    """),

    code(r"""
    sino_t = torch.as_tensor(cone_sino, dtype=torch.float32, device=DEVICE)
    weighted = cosine_weight(sino_t, geom)
    filtered = filter_cone_sinogram_rows(weighted, geom, filter="ram-lak")

    view_idx = geom.n_views // 4   # θ = π/2 (lateral)
    raw_img = sino_t[view_idx].cpu().numpy()
    w_img = weighted[view_idx].cpu().numpy()
    f_img = filtered[view_idx].cpu().numpy()
    # Snapshot numerical summaries before releasing GPU tensors.
    w_min, w_max = float(weighted.min()), float(weighted.max())
    f_min, f_max = float(filtered.min()), float(filtered.max())
    del sino_t, weighted, filtered
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    vmax = float(np.percentile(raw_img, 99))
    im0 = axes[0].imshow(raw_img, cmap="gray", origin="lower",
                          aspect="auto", vmin=0, vmax=vmax)
    axes[0].set_title(f"(1) Raw cone projection p(β={view_idx*360/geom.n_views:.0f}°, u, v)")
    axes[0].set_xlabel("col u (fan)"); axes[0].set_ylabel("row v (axial)")
    plt.colorbar(im0, ax=axes[0], fraction=0.04, pad=0.02)

    im1 = axes[1].imshow(w_img, cmap="gray", origin="lower",
                          aspect="auto", vmin=0, vmax=vmax)
    axes[1].set_title("(2) After cosine weight w(u, v)")
    axes[1].set_xlabel("col u (fan)"); axes[1].set_ylabel("row v (axial)")
    plt.colorbar(im1, ax=axes[1], fraction=0.04, pad=0.02)

    f_lim = float(np.percentile(np.abs(f_img), 99))
    im2 = axes[2].imshow(f_img, cmap="seismic", origin="lower",
                          aspect="auto", vmin=-f_lim, vmax=f_lim)
    axes[2].set_title("(3) After ramp along u only (per row v)")
    axes[2].set_xlabel("col u (fan)"); axes[2].set_ylabel("row v (axial)")
    plt.colorbar(im2, ax=axes[2], fraction=0.04, pad=0.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_fdk_step_by_step.png", dpi=140, bbox_inches="tight")
    plt.show()

    print(f"weighted sino range: [{w_min:.3f}, {w_max:.3f}]   (cosine pre-weight)")
    print(f"filtered range     : [{f_min:.3f}, {f_max:.3f}]   "
          f"(signed — expected for ramp filter)")
    """),

    md(r"""
    ## 4. Mid-plane FDK ≈ 2-D FBP (the primary validation)

    On the **central axial plane** ($z = 0$), the cone angle is zero,
    so the geometry reduces to a stack of 2-D fan beams. FDK's recon
    of that slice must agree with 2-D fan-beam FBP of the same slice
    up to small numerical residuals (interpolation order, filter
    pitch). This is the **first thing to check** on any new FDK
    pipeline — if it fails, every other test will fail too.

    **Bug history:** filtering the cone sinogram at the detector pitch
    (instead of the iso-plane equivalent
    $\text{pitch}_{\text{det}} \times \text{SAD}/\text{SDD}$) produces
    a recon scaled by exactly SAD/SDD (≈ 0.667× here). The disk-centred
    cylinder test would still look correct *visually* but the absolute
    mu values would be 33 % too low, and mid-plane vs 2-D FBP would
    diverge by exactly the same ratio. Caught precisely by this
    comparison.
    """),

    code(r"""
    # 3-D FDK (we already have cone_sino).
    t0 = time.perf_counter()
    recon3d = fdk_3d(cone_sino, geom, output_shape=mu_vol.shape,
                     output_voxel_size_mm=0.6, filter="ram-lak")
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    print(f"FDK recon time: {time.perf_counter() - t0:.2f} s")
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    mid_z = mu_vol.shape[0] // 2
    fdk_mid = recon3d[mid_z]

    # 2-D fan-beam FBP of the same slice.
    geom2d = MultiAngleFanBeam2D(
        volume_shape_2d=mu_vol.shape[1:], voxel_size_mm=0.6,
        n_views=geom.n_views, detector_n_pixels=geom.detector_shape[1],
        detector_pixel_size_mm=geom.detector_pixel_size_mm,
        source_to_isocenter_mm=geom.source_to_isocenter_mm,
        source_to_detector_mm=geom.source_to_detector_mm,
    )
    sino2d = generate_sinogram_2d(mu_volume=mu_vol[mid_z], geometry=geom2d,
                                   backend="pytorch")
    fbp_mid = fbp_2d(sino2d, geom2d, output_shape=mu_vol.shape[1:],
                      output_voxel_size_mm=0.6, filter="ram-lak")

    # Axial slice shows (Ny, Nx). Aspect = voxel_y / voxel_x (here both
    # 0.6 mm so 1.0, but set explicitly to guard against anisotropic
    # voxels in future geometries).
    vy, vx = geom.voxel_size_mm[1], geom.voxel_size_mm[2]
    asp_ax = vy / vx
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    dr = float(mu_vol[mid_z].max())
    im0 = axes[0].imshow(fbp_mid, cmap="gray", origin="lower", vmin=0, vmax=dr,
                          aspect=asp_ax)
    axes[0].set_title("2-D fan-beam FBP\n(mid-plane slice)")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    plt.colorbar(im0, ax=axes[0], fraction=0.045, pad=0.02)

    im1 = axes[1].imshow(fdk_mid, cmap="gray", origin="lower", vmin=0, vmax=dr,
                          aspect=asp_ax)
    axes[1].set_title("3-D FDK central plane")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    plt.colorbar(im1, ax=axes[1], fraction=0.045, pad=0.02)

    diff = fdk_mid - fbp_mid
    dlim = float(np.percentile(np.abs(diff), 99))
    im2 = axes[2].imshow(diff, cmap="seismic", origin="lower",
                          vmin=-dlim, vmax=dlim, aspect=asp_ax)
    axes[2].set_title(f"FDK − FBP residual\nrange ±{dlim:.4f}")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    plt.colorbar(im2, ax=axes[2], fraction=0.045, pad=0.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_midplane_vs_fbp.png", dpi=140, bbox_inches="tight")
    plt.show()

    # Quantitative summary inside a central disk.
    Ny, Nx = mu_vol.shape[1:]
    yy, xx = np.meshgrid(np.arange(Ny), np.arange(Nx), indexing="ij")
    disk = ((yy - (Ny-1)/2) ** 2 + (xx - (Nx-1)/2) ** 2) <= (min(Ny, Nx) * 0.35) ** 2
    rrms = float(np.sqrt(((fdk_mid[disk] - fbp_mid[disk]) ** 2).mean())
                 / np.sqrt(((fbp_mid[disk]) ** 2).mean() + 1e-12))
    print(f"FDK vs 2-D FBP, mid-plane rel-RMS inside centred disk = {rrms*100:.2f} %")
    print(f"(test threshold is 10 %; >10 % suggests pitch / geometry regression)")
    """),

    md(r"""
    ## 5. The cone-beam artefact: smooth axial dropoff

    Off the central plane, FDK is *approximate*: a ray that hits the
    detector at axial row $v \ne 0$ has a non-zero cone angle, and the
    1-D ramp filter (which only knows about $u$) does not fully
    deconvolve it. The classical signature is a **smooth attenuation
    of intensity** away from $z = 0$, growing roughly as $|z|^2 /
    \text{SAD}^2$ for a circular orbit.

    To see this directly we reconstruct a tall uniform cylinder and
    plot the mean mu inside the in-plane disk **as a function of $z$**.
    The shape should be a gentle bowl — flat near $z = 0$, falling
    off by ~5–15 % near the edges. A sharp jump or a value that
    blows up indicates the back-projection geometry is wrong off-axis,
    not a real FDK artefact.
    """),

    code(r"""
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    Ncyl = 96
    z, y, x = np.meshgrid(np.arange(Ncyl), np.arange(Ncyl), np.arange(Ncyl), indexing="ij")
    zc = yc = xc = (Ncyl - 1) / 2.0
    mu_cyl_val = 0.20
    cyl_mask = (((y - yc) ** 2 + (x - xc) ** 2) <= 28 ** 2) & (np.abs(z - zc) <= 36)
    mu_cyl = np.where(cyl_mask, mu_cyl_val, 0.0).astype(np.float32)

    g_cyl = MultiAngleConeBeam3D(
        volume_shape=mu_cyl.shape, voxel_size_mm=1.0,
        n_views=180, detector_shape=(128, 192), detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=900.0,
        rotation_axis="z",
    )
    sino_cyl = generate_sinogram_3d(mu_volume=mu_cyl, geometry=g_cyl,
                                     backend="pytorch", view_chunk=10,
                                     step_mm=1.0)
    recon_cyl = fdk_3d(sino_cyl, g_cyl, output_shape=mu_cyl.shape,
                        output_voxel_size_mm=1.0, filter="ram-lak")
    del sino_cyl
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    yy, xx = np.meshgrid(np.arange(Ncyl), np.arange(Ncyl), indexing="ij")
    in_disk = ((yy - yc) ** 2 + (xx - xc) ** 2) <= 26 ** 2
    profile = np.array([recon_cyl[k][in_disk].mean() for k in range(Ncyl)])
    z_mm = np.arange(Ncyl) - zc

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Sagittal shows (Nz, Ny). Aspect = voxel_z / voxel_y. Cylinder uses
    # isotropic 1.0 mm voxel here, so 1.0; set explicitly for clarity.
    vz_cyl, vy_cyl = g_cyl.voxel_size_mm[0], g_cyl.voxel_size_mm[1]
    asp_sag_cyl = vz_cyl / vy_cyl
    sag_slice = recon_cyl[:, :, Ncyl // 2]
    im0 = axes[0].imshow(sag_slice, cmap="gray", origin="lower",
                          vmin=0, vmax=1.2 * mu_cyl_val, aspect=asp_sag_cyl)
    axes[0].set_title("FDK recon — sagittal slice\n(uniform cylinder)")
    axes[0].set_xlabel("y [vox]"); axes[0].set_ylabel("z [vox]")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.02)

    axes[1].plot(z_mm, profile, color="C0", label="FDK mean in-disk mu(z)")
    axes[1].axhline(mu_cyl_val, color="k", lw=0.8, alpha=0.4, label="phantom mu")
    axes[1].axvspan(-36, 36, color="C2", alpha=0.10, label="cylinder support")
    axes[1].set_xlabel("z [mm]"); axes[1].set_ylabel("mean recon mu  [1/cm]")
    axes[1].set_title("Axial profile: smooth FDK cone-beam dropoff")
    axes[1].legend(loc="lower center"); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_cone_artefact_profile.png", dpi=140, bbox_inches="tight")
    plt.show()

    # Edge slab must stay INSIDE the cylinder support (|z-zc| <= 36 vox)
    # to reflect cone-beam attenuation rather than the cylinder ending.
    centre = float(profile[Ncyl//2 - 4: Ncyl//2 + 5].mean())
    edge = float(profile[Ncyl//2 - 30: Ncyl//2 - 22].mean())     # z ≈ -22..-30 vox
    print(f"Centre slab mean (|z|<5)   : {centre:.4f}  (phantom mu = {mu_cyl_val})")
    print(f"Edge slab mean  (|z|=22-30): {edge:.4f}   -> "
          f"{(1 - edge/mu_cyl_val)*100:.1f} % cone-beam dropoff inside cylinder")
    """),

    md(r"""
    The bowl shape is the FDK signature: a smooth axial attenuation
    that grows with $|z|$ but never collapses. Iterative methods
    (Stage 4: OSEM) or true 3-D inversions (Katsevich, BPF) recover
    intensity off-axis at higher computational cost.
    """),

    md(r"""
    ## 6. Real anatomy: Digimouse 3-D FDK with auto-configured geometry

    Up to now we have been hand-picking ``MultiAngleConeBeam3D``
    parameters (detector_shape, SAD, SDD, n_views) and tuning them
    until things ran. That is bug-prone: a too-small detector
    silently truncates the head/tail of a long object, under-sampling
    n_views produces angular aliasing, and a "nice round" SAD/SDD
    might bear no relation to a real scanner.

    The function ``src.scan_config.suggest_cone_beam_geometry``
    replaces the guesswork with **four physics-driven rules**:

    1. **SAD / SDD** from a ``scanner_type`` preset
       (``preclinical`` ≈ desktop small-animal CBCT; ``clinical`` ≈
       human helical CT). These are industry-typical values, not
       arbitrary choices.
    2. **Detector size** covers the object's largest projected
       silhouette ($\sqrt{W^2+D^2}$ transaxial, $H$ axial), multiplied
       by the magnification $M = \text{SDD}/\text{SAD}$ and padded by
       a coverage margin. This rule directly fixes the Digimouse
       head/tail truncation that plagued the earlier hand-tuned
       geometry (a detector of 384×192 simply did not cover the
       ~99 mm long mouse magnified 2× to ~198 mm).
    3. **Detector pixel size** equals the transaxial voxel size
       multiplied by $M$. The detector's iso-plane equivalent pitch
       is therefore the voxel size — Nyquist-matched at the object.
    4. **n_views** satisfies the parallel-beam Nyquist bound
       $\geq \tfrac{\pi}{2} N_\text{cols}$, rounded up to the next
       multiple of 30.

    The Digimouse atlas long axis is stored along $y$, so the call
    passes ``rotation_axis='y'``. We use Digimouse at downsample=2
    (0.2 mm voxel) for the demo: at this resolution the auto-config
    produces a detector and view count that fit comfortably on a 16
    GB consumer GPU in about half a minute. At full resolution
    (downsample=1) the auto-configured detector grows to ~1140×500
    pixels and ~810 views, which doubles or triples the budget; the
    FDK algorithm itself does not care, but the demo is more
    interactive at downsample=2.

    > **Tuy completeness.** A single circular cone-beam orbit only
    > sees every direction in the central plane; off-axis voxels see
    > a tilted cone and lose information. FDK absorbs that loss as a
    > smooth attenuation that grows with $|z|$ (the cone-beam
    > artefact of §5). Covering a longer object exposes more voxels
    > to large cone angles, so the auto-configured geometry below
    > shows **more** axial softening at the body extremes than the
    > old truncated geometry. The trade-off is honest: complete
    > coverage and a documented artefact beats a clean-looking but
    > silently cropped recon. Truly long objects (full thorax,
    > head-to-tail) are imaged with **helical CT** in clinical
    > practice; circular CBCT is a working approximation.
    """),

    code(r"""
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    ph_dm = load_digimouse(downsample=2)        # 0.2 mm voxel, ~10M voxels
    label_dm = ph_dm.label_volume
    mu_dm = digimouse_inflated_lung_mu_map(
        label_dm, energy_keV=80.0, organ_map=ph_dm.organ_map,
    ).astype(np.float32)
    print(f"Digimouse mu : shape={mu_dm.shape}, voxel={ph_dm.voxel_size_mm} mm, "
          f"mu range [{mu_dm.min():.3f}, {mu_dm.max():.3f}]\n")

    # All geometry parameters derived from the object size + scanner class.
    # rotation_axis='y' tells the helper that the long axis (Ny=496) is
    # the rotation/axial axis; the detector rows therefore size to cover
    # the full mouse length, fixing the prior axial truncation.
    geom_dm = suggest_cone_beam_geometry(
        volume_shape=mu_dm.shape,
        voxel_size_mm=ph_dm.voxel_size_mm,
        scanner_type="preclinical",
        rotation_axis="y",
    )

    # view_chunk=1 + step_mm=0.4 keeps the per-chunk ray-position tensor
    # under the 16 GB consumer-GPU budget for the auto-configured
    # detector (572 × 250 at ds=2, large enough that view_chunk=2 would
    # peak ~16 GB).
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    sino_dm = generate_sinogram_3d(mu_volume=mu_dm, geometry=geom_dm,
                                    backend="pytorch", view_chunk=1,
                                    step_mm=0.4)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t_fwd = time.perf_counter() - t0
    peak_fwd = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else float("nan")
    print(f"Cone fwd proj: {t_fwd:.2f} s   (GPU peak {peak_fwd:.2f} GB)")
    """),

    code(r"""
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    recon_dm = fdk_3d(sino_dm, geom_dm, output_shape=mu_dm.shape,
                       output_voxel_size_mm=ph_dm.voxel_size_mm,
                       filter="hamming")        # Hamming softens hard label edges
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t_fdk = time.perf_counter() - t0
    peak_fdk = torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else float("nan")
    print(f"FDK recon    : {t_fdk:.2f} s   (GPU peak {peak_fdk:.2f} GB)")
    print(f"TOTAL fwd+FDK: {t_fwd + t_fdk:.2f} s")
    print(f"Recon range  : [{recon_dm.min():.4f}, {recon_dm.max():.4f}] 1/cm "
          f"(phantom range was [{mu_dm.min():.3f}, {mu_dm.max():.3f}])")
    # Free GPU for plotting.
    del sino_dm
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    """),

    md(r"""
    ### Tri-planar slices: axial / coronal / sagittal

    For a quick visual integrity check we show the central three
    orthogonal slices of the recon side-by-side with the same three
    slices of the phantom. Bone (spine, ribs, skull) should appear at
    the same coordinates with similar contrast. Cone-beam smoothing
    is most visible on out-of-plane bone edges at the extremes of $y$.
    """),

    code(r"""
    Nz, Ny, Nx = mu_dm.shape
    cz, cy, cx = Nz // 2, Ny // 2, Nx // 2
    dr = float(np.percentile(mu_dm, 99.5))      # bone-rim percentile

    # Aspect = (vertical-axis voxel size) / (horizontal-axis voxel size)
    # for each ortho slice. Digimouse voxels are isotropic (0.1 mm in
    # all three axes) so all ratios collapse to 1.0; computing from the
    # geometry's voxel_size means anisotropic phantoms display correctly
    # without any code change here.
    vz, vy_dm, vx_dm = geom_dm.voxel_size_mm           # (z, y, x) per geometry convention
    asp_axial    = vy_dm / vx_dm    # rows = y, cols = x
    asp_coronal  = vz   / vx_dm    # rows = z, cols = x
    asp_sagittal = vz   / vy_dm    # rows = z, cols = y

    fig, axes = plt.subplots(2, 3, figsize=(16, 12))
    titles_top = [
        f"Phantom — axial (z={cz})",
        f"Phantom — coronal (y={cy})",
        f"Phantom — sagittal (x={cx})",
    ]
    titles_bot = ["FDK recon — axial", "FDK recon — coronal", "FDK recon — sagittal"]
    slices_ph = [mu_dm[cz], mu_dm[:, cy, :], mu_dm[:, :, cx]]
    slices_rc = [recon_dm[cz], recon_dm[:, cy, :], recon_dm[:, :, cx]]
    aspects   = [asp_axial, asp_coronal, asp_sagittal]

    for col in range(3):
        axes[0, col].imshow(slices_ph[col], cmap="gray", origin="lower",
                             vmin=0, vmax=dr, aspect=aspects[col])
        axes[0, col].set_title(titles_top[col])
        axes[0, col].set_xticks([]); axes[0, col].set_yticks([])
        axes[1, col].imshow(slices_rc[col], cmap="gray", origin="lower",
                             vmin=0, vmax=dr, aspect=aspects[col])
        axes[1, col].set_title(titles_bot[col])
        axes[1, col].set_xticks([]); axes[1, col].set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_digimouse_fdk_triplanar.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    Reading the tri-planar:

    - **Axial (top-down)** shows the central body cross-section — spine
      ring + rib pair + soft tissue. The recon should preserve the bone
      ring's position and rough shape; intensity inside soft tissue
      will look noisier due to ramp-filter edge ringing on hard labels.
    - **Coronal (front-back)** shows the body length along $y$. The
      spine should appear as a long high-intensity strip; off-centre
      vertebrae will be slightly softened by the cone-beam artefact.
    - **Sagittal (side)** is the long-axis sideview; ribs cross-section
      as paired dots and the body cavity is visible as a darker region.

    If anatomy is mirrored, rotated, offset, or appears as solid
    black/white, stop and inspect — that indicates a convention bug
    earlier in the pipeline. In our pipeline these tests pass
    (Stage-2 direction test + Stage-3 ``test_fdk_asymmetric_ball_position``).
    """),

    md(r"""
    ### Honest cone-artefact quantification

    Now that the auto-configured detector covers the full mouse
    length, we can read off the cone-beam artefact directly: at every
    axial position $y$, how much does the FDK recon attenuate inside
    the body silhouette relative to the phantom? The body silhouette
    is "phantom voxels above a soft-tissue threshold" — that masks
    out air outside the body and lets us compute a meaningful ratio
    of mean recon mu over mean phantom mu per slice. A flat profile
    at 1.0 would be perfect; an FDK with circular orbit gives a
    smooth bowl-shaped dropoff toward the body extremes.
    """),

    code(r"""
    # Per-axial-slice mean recon / mean phantom, inside a body-tissue
    # silhouette (phantom mu > 0.02 cm^-1 ~ above adipose / lung).
    body_mask = mu_dm > 0.02
    ratios = np.zeros(Ny, dtype=np.float32)
    y_mm = (np.arange(Ny) - (Ny - 1) / 2.0) * vy_dm     # axial mm from mid-plane
    for j in range(Ny):
        ph_slab = mu_dm[:, j, :][body_mask[:, j, :]]
        rc_slab = recon_dm[:, j, :][body_mask[:, j, :]]
        if ph_slab.size > 50:
            ratios[j] = rc_slab.mean() / max(ph_slab.mean(), 1e-6)
        else:
            ratios[j] = np.nan

    # Summarise: central +- 10 mm and +- 30 mm bands.
    centre_mask = np.abs(y_mm) < 10.0
    band30_mask = (np.abs(y_mm) > 20.0) & (np.abs(y_mm) < 35.0)
    centre_ratio = float(np.nanmean(ratios[centre_mask]))
    band30_ratio = float(np.nanmean(ratios[band30_mask]))

    fig, ax = plt.subplots(1, 1, figsize=(10, 4))
    valid = ~np.isnan(ratios)
    ax.plot(y_mm[valid], ratios[valid], color="C0",
             label="recon-in-body / phantom-in-body")
    ax.axhline(1.0, color="k", lw=0.6, alpha=0.5)
    ax.axvspan(-10, 10, alpha=0.10, color="C2", label="central ±10 mm")
    ax.axvspan(-35, -20, alpha=0.10, color="C3", label="extreme ±20-35 mm")
    ax.axvspan(20, 35, alpha=0.10, color="C3")
    ax.set_xlabel("axial position y [mm from mid-plane]")
    ax.set_ylabel("FDK / phantom intensity ratio")
    ax.set_title("Cone-beam attenuation along Digimouse long axis\n"
                  "(auto-configured geometry, full mouse coverage)")
    ax.legend(loc="lower center"); ax.grid(alpha=0.3); ax.set_ylim(0, 1.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_digimouse_cone_profile.png", dpi=140, bbox_inches="tight")
    plt.show()

    print(f"central |y|<10 mm   mean ratio : {centre_ratio:.3f}   "
          f"(perfect = 1.0)")
    print(f"extreme |y|=20-35 mm mean ratio: {band30_ratio:.3f}   "
          f"(cone-artefact dropoff = {(1-band30_ratio)*100:.1f} %)")
    """),

    md(r"""
    Two things to read off the plot honestly:

    - The central plateau sits very close to 1.0 — at $|y| < 10$ mm
      the FDK intensity matches phantom on a per-slice basis (modulo
      ringing). This is the regime where the FDK approximation is
      effectively exact.
    - At $|y| \approx 30$ mm (more than half-way out to the body
      extremes) the ratio falls a few tens of percent. This is the
      classical FDK cone-beam attenuation. The dropoff is **smooth**
      — the algorithm has not broken, it is just operating outside
      the regime where a single circular orbit can recover full
      directional coverage.
    - The extremes near $|y| > 40$ mm sit on noisy ratios because the
      body silhouette there is small (head, tail) and the
      denominator is dominated by a handful of voxels.

    The earlier hand-tuned demo (Stage 3 commit) hid this by
    truncating the long axis — it visually looked clean because the
    artefact region had been amputated. Stage 3.5's lesson:
    auto-config picks coverage over an aesthetically clean recon,
    and surfaces the algorithm's real behaviour.
    """),

    md(r"""
    ## Summary

    - **FDK is 2-D FBP per detector row** plus a cosine pre-weight and
      a $(\text{SAD}/s)^2$ post-weight in back projection. The 1-D
      ramp filter from Stage 2 is reused unchanged, applied along the
      fan direction only.
    - The filter must be applied at the **iso-plane equivalent pitch**
      ($\text{pitch}_{\text{det}} \times \text{SAD}/\text{SDD}$).
      Filtering at detector pitch silently scales the recon by
      SAD/SDD; this bug was caught here by the mid-plane vs 2-D FBP
      comparison and locked down by
      ``tests/test_fdk_3d.py::test_fdk_midplane_matches_2d_fbp``.
    - The **cone-beam artefact** appears as a smooth axial attenuation
      growing with $|z|$. On our uniform-cylinder test the central
      slab matches phantom mu within ~5 %; the edges show a few-percent
      dropoff. No catastrophic blowup.
    - Digimouse recon uses ``suggest_cone_beam_geometry`` to derive
      detector size, pitch, SAD/SDD, and n_views from object
      dimensions and the Nyquist criterion (Stage 3.5). The resulting
      detector covers the full mouse head-to-tail; the trade-off is a
      smooth FDK cone-attenuation at the body extremes, quantified
      above (central ≈ 1.0, $|y|=20$–35 mm down by tens of percent).

    Next: Notebook 04 builds **OSEM iterative reconstruction**, which
    closes the gap on low-count / sparse-view scans where FDK's noise
    amplification (from the ramp filter) and cone artefact become
    limiting.
    """),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {NB_PATH}")
