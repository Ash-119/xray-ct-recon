"""
One-off generator for notebooks/04_osem_iterative.ipynb.
"""
import json
import textwrap
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "04_osem_iterative.ipynb"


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
    # Notebook 04 — OSEM iterative reconstruction (transmission CT)

    Notebooks 02 and 03 covered the **analytic** reconstruction
    methods (FBP and FDK). Those are exact under noise-free assumptions
    and very fast, but they have two structural weaknesses:

    1. **No statistical model** — every ray is treated equally,
       including low-photon-count rays whose log-residuals are
       dominated by noise. At low dose the ramp filter amplifies
       this noise.
    2. **No prior** — there is no mechanism to inject smoothness
       (e.g. via a TV prior), so noisy data produce noisy recons.

    This notebook implements the **iterative** family — OSEM
    (Ordered Subset Expectation Maximisation), adapted from emission
    PET to **transmission** X-ray CT per
    ``reference_for_xray_ct.md §3 Recipe A``.

    Coverage:

    1. Derivation: PET ML-EM → CT OS-SART (the key reformulation)
    2. Iteration-by-iteration visualisation
    3. **Noise-robustness comparison vs FBP** (the headline demo)
    4. TV regularisation on/off

    > **Why this matters.** OSEM is the practical workhorse for
    > low-dose clinical CT, micro-CT, and PET — the latter because
    > the algorithm was *invented* in 1994 for emission tomography
    > (Hudson & Larkin). My PhD work and the supporting PET project
    > in this portfolio use exactly this update, so the iterative
    > backbone here is shared with that codebase; only the noise
    > model and adjoint differ.
    """),

    md(r"""
    ## 1. From PET ML-EM to CT OS-SART

    ### PET (emission): the multiplicative ML-EM update

    For emission tomography the measurement model is

    $$
    y_i \;=\; \sum_j a_{ij}\, \lambda_j \;+\; s_i, \qquad
    y_i \sim \text{Poisson}\!\left(\bar{y}_i\right),
    $$

    where $\lambda \geq 0$ is the unknown activity and $a_{ij}$ is the
    intersection length of ray $i$ with voxel $j$. Maximising the
    Poisson likelihood gives the **ML-EM update** (Shepp-Vardi 1982):

    $$
    \lambda_j^{(k+1)} \;=\; \frac{\lambda_j^{(k)}}{\sum_i a_{ij}}\,
                            \sum_i a_{ij}\, \frac{y_i}{\sum_{k'} a_{ik'} \lambda_{k'}^{(k)} + s_i}.
    $$

    The update is **multiplicative**: a ratio of measured-to-predicted
    counts, back-projected and normalised by sensitivity. **OSEM**
    (Hudson & Larkin 1994) accelerates this by applying the same ratio
    update over **ordered subsets** of projection angles per iteration.

    ### X-ray CT (transmission): why the multiplicative update is wrong

    The forward model is now **exponential**:

    $$
    I_i \;=\; I_0\, e^{-\sum_j a_{ij} \mu_j}, \qquad N_i \sim \text{Poisson}(I_i),
    $$

    where $\mu \geq 0$ is the unknown linear attenuation coefficient
    (units 1/cm). After the log transform $p_i = -\ln(N_i / I_0)$,
    the noise on $p$ is **not Poisson** — it is heteroscedastic
    Gaussian with variance approximately $1/N_i$. Plugging $p$ into
    the PET multiplicative formula would silently use the wrong noise
    model.

    Two recipes (per ``reference_for_xray_ct.md §3``):

    - **Recipe A** (this notebook): work in line-integral space.
      Treat $p = -\ln(N/I_0)$ as the linear measurement of $A\mu$
      and run a weighted-least-squares iterative update. This is the
      OS-SART of Andersen & Kak (1984).
    - **Recipe B**: stay in count space and use the Lange-Carson
      (1984) transmission EM update — a Newton-like additive step on
      the log-likelihood. Best for low-dose but more complex.

    ### OS-SART update (Recipe A)

    For a subset $s$ of views, with row-sum $r_i = \sum_j a_{ij}$
    (= ray length through the volume) and column-sum $c_j = \sum_i a_{ij}$
    (= per-voxel sensitivity over the subset), the update is

    $$
    \boxed{\;
    \mu_j^{(k+1)} \;=\; \mu_j^{(k)} \;+\; \lambda\,
       \frac{\sum_{i \in s} a_{ij}\, W_i\, (p_i - \sum_{k'} a_{ik'} \mu_{k'}^{(k)}) / r_i}
            {c_j^{(W)}},
    \quad\quad \mu_j \leftarrow \max(\mu_j, 0).
    \;}
    $$

    The **row normalisation by $r_i$** converts the line-integral
    residual (units $\mu \cdot \text{cm}$) into a per-unit-length
    residual (units $\mu$), so the additive update has the correct
    units. **Without this normalisation the update is too large by
    the chord length through the volume**, oscillates with the
    non-negativity clamp, and the recon stays near zero forever — a
    failure mode we hit during this stage's debugging.

    $W_i$ is an optional WLS weight. Setting $W_i = e^{-p_i}$ (≈ the
    photon-count ratio $N_i / N_0$) gives proper variance weighting:
    rays with few photons (high $p$, so $e^{-p}$ small) contribute
    less to the update. $W_i = 1$ reduces to plain SART.

    $\lambda \leq 1$ is a relaxation parameter (1.0 = aggressive,
    0.5 = conservative). Non-negativity is enforced after each
    subset update.
    """),

    code(r"""
    import sys, time, os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    import torch

    REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    sys.path.insert(0, str(REPO_ROOT))

    from src.phantom import shepp_logan_3d
    from src.mu_lookup import mu_map_from_labels
    from src.multi_angle_geometry import MultiAngleFanBeam2D
    from src.sinogram import generate_sinogram_2d
    from src.fbp_2d import fbp_2d
    from src.osem import osem_2d

    FIG_DIR = REPO_ROOT / "results" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch  : {torch.__version__}")
    print(f"device : {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))
    """),

    md(r"""
    ## 2. Iteration-by-iteration visualisation

    On a Shepp-Logan slice we run OSEM and snapshot the recon at each
    iteration. The image starts at zero and progressively fills in:
    early iterations recover the high-contrast features (skull
    outline, hemisphere split), later iterations refine the
    low-contrast tissue boundaries. The right-hand panel tracks PSNR
    against the phantom.
    """),

    code(r"""
    ph = shepp_logan_3d(shape=(64, 256, 256), voxel_size_mm=1.0)
    mu_sl = mu_map_from_labels(ph.label_volume[32], energy_keV=80.0,
                                organ_map=ph.organ_map).astype(np.float32)
    geom = MultiAngleFanBeam2D(
        volume_shape_2d=mu_sl.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=512, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    p_fan_clean = generate_sinogram_2d(mu_volume=mu_sl, geometry=geom,
                                        backend="pytorch")

    osem_recon, hist = osem_2d(
        p_fan_clean, geom, n_subsets=4, n_iterations=8,
        tv_lambda=0.0, weighted=False, verbose=False,
    )
    psnrs = [20.0 * np.log10(mu_sl.max()
              / np.sqrt(max(((rec - mu_sl) ** 2).mean(), 1e-30)))
             for rec in hist["recons"]]
    print("PSNR per iter:", [round(p, 2) for p in psnrs])

    show_iters = [1, 2, 4, 8]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4),
                              gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 1.3]))
    dr = float(mu_sl.max())
    for ax, it in zip(axes[:4], show_iters):
        rec = hist["recons"][it - 1]
        ax.imshow(rec, cmap="gray", origin="lower", vmin=0, vmax=dr,
                   aspect=1.0)
        ax.set_title(f"iter {it}\nPSNR = {psnrs[it-1]:.2f} dB")
        ax.set_xticks([]); ax.set_yticks([])
    axes[4].plot(hist["iter"], psnrs, "o-", color="C0")
    axes[4].set_xlabel("iteration"); axes[4].set_ylabel("PSNR vs phantom [dB]")
    axes[4].set_title("OSEM convergence"); axes[4].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_osem_iterations.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    The PSNR curve is **strictly monotonic** over these 8 iterations —
    the convergence-monotonicity test (``test_osem_2d_convergence_monotonic``)
    locks that property in. A regression that violates row
    normalisation would leave the recon near zero (~7 dB) forever;
    that failure mode was caught during this stage's smoke test
    before reaching the notebook.
    """),

    md(r"""
    ## 3. The headline comparison — FBP vs OSEM on a noisy sinogram

    Low-dose CT is where iterative methods earn their keep. We
    re-acquire the Shepp-Logan sinogram with **Poisson noise at
    $N_0 = 5\times10^{3}$ photons/pixel** (about an order of magnitude
    lower than clinical), reconstruct with each method, and report
    PSNR plus visual quality.

    - FBP uses a **Hamming**-windowed ramp — the standard low-noise
      choice. Ram-Lak would amplify noise even more.
    - OSEM uses **WLS weighting** (``weighted=True``, $W_i = e^{-p_i}$)
      so high-attenuation low-count rays contribute less, plus mild
      TV regularisation (``tv_lambda = 0.002``) to suppress residual
      streaks. 10 iterations of 4 subsets.
    """),

    code(r"""
    rng = np.random.default_rng(seed=20260528)
    p_fan_noisy = generate_sinogram_2d(
        mu_volume=mu_sl, geometry=geom, backend="pytorch",
        add_noise=True, N0_photons_per_pixel=5e3, rng=rng,
    )

    fbp_noisy = fbp_2d(p_fan_noisy, geom, output_shape=mu_sl.shape,
                       output_voxel_size_mm=1.0, filter="hamming")
    osem_noisy, _ = osem_2d(
        p_fan_noisy, geom, n_subsets=4, n_iterations=10,
        weighted=True, tv_lambda=0.002, verbose=False,
    )

    def psnr(rec, ref):
        mse = float(((rec - ref) ** 2).mean())
        return 20.0 * np.log10(float(ref.max()) / np.sqrt(max(mse, 1e-30)))

    psnr_fbp = psnr(fbp_noisy, mu_sl)
    psnr_osem = psnr(osem_noisy, mu_sl)
    print(f"FBP  (Hamming)               PSNR = {psnr_fbp:.2f} dB")
    print(f"OSEM (WLS + TV, 10 iter)     PSNR = {psnr_osem:.2f} dB")
    print(f"OSEM improvement             {psnr_osem - psnr_fbp:+.2f} dB")

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    dr = float(mu_sl.max())
    axes[0, 0].imshow(mu_sl, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=1.0)
    axes[0, 0].set_title("Phantom (ground truth)")
    axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])
    axes[0, 1].imshow(fbp_noisy, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=1.0)
    axes[0, 1].set_title(f"FBP (Hamming)\nPSNR = {psnr_fbp:.2f} dB")
    axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])
    axes[0, 2].imshow(osem_noisy, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=1.0)
    axes[0, 2].set_title(f"OSEM (WLS+TV)\nPSNR = {psnr_osem:.2f} dB")
    axes[0, 2].set_xticks([]); axes[0, 2].set_yticks([])

    # Residuals (signed) — colourmap shows where each method errs.
    fbp_err = fbp_noisy - mu_sl
    osem_err = osem_noisy - mu_sl
    elim = float(np.percentile(np.abs(np.concatenate([fbp_err.ravel(), osem_err.ravel()])), 99))
    axes[1, 0].axis("off")
    axes[1, 1].imshow(fbp_err, cmap="seismic", origin="lower", vmin=-elim, vmax=elim, aspect=1.0)
    axes[1, 1].set_title(f"FBP residual (±{elim:.3f})")
    axes[1, 1].set_xticks([]); axes[1, 1].set_yticks([])
    axes[1, 2].imshow(osem_err, cmap="seismic", origin="lower", vmin=-elim, vmax=elim, aspect=1.0)
    axes[1, 2].set_title(f"OSEM residual (±{elim:.3f})")
    axes[1, 2].set_xticks([]); axes[1, 2].set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_fbp_vs_osem_noisy.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    Reading the comparison:

    - **FBP** preserves edges (bone, brain hemispheres) but the
      ramp filter visibly amplifies high-frequency noise; the
      residual is a high-frequency hash all over the interior. PSNR
      sits in the high teens / low 20s for this dose.
    - **OSEM (WLS + TV)** suppresses the random hash without
      blurring the major edges. The residual is concentrated at
      hard contrast transitions (bone rim) — the systematic part
      that any low-pass smoothing struggles with. PSNR is usually
      2-5 dB better than FBP at this dose.

    The trade-off is computational: FBP is one filter+backproject
    pass (sub-second); OSEM is N_iter × n_subsets forward+backward
    passes (seconds to tens of seconds for 2-D).
    """),

    md(r"""
    ## 4. TV regularisation on / off

    The OSEM update by itself is data-fit only — every residual is
    treated as signal. With noisy data this means the algorithm
    eventually starts fitting noise (the classical "semi-convergence"
    of iterative methods: PSNR rises, then falls). A **TV prior**

    $$
    \mathrm{TV}(\mu) \;=\; \sum_j \sqrt{|\nabla \mu|_j^2 + \varepsilon}
    $$

    suppresses small wiggles while preserving sharp edges. We apply a
    smooth-isotropic-TV gradient-descent step after each iteration
    when ``tv_lambda > 0``. Below: $\lambda = 0$ (data-fit only) vs
    $\lambda = 0.005$ (mild) vs $\lambda = 0.02$ (strong) on the
    same noisy sinogram.
    """),

    code(r"""
    osem_no_tv, _   = osem_2d(p_fan_noisy, geom, n_subsets=4, n_iterations=10,
                              weighted=True, tv_lambda=0.0,   verbose=False)
    osem_tv_mild, _ = osem_2d(p_fan_noisy, geom, n_subsets=4, n_iterations=10,
                              weighted=True, tv_lambda=0.005, verbose=False)
    osem_tv_strong, _ = osem_2d(p_fan_noisy, geom, n_subsets=4, n_iterations=10,
                                weighted=True, tv_lambda=0.02, verbose=False)
    psnr_no_tv = psnr(osem_no_tv, mu_sl)
    psnr_mild  = psnr(osem_tv_mild, mu_sl)
    psnr_strong = psnr(osem_tv_strong, mu_sl)

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    dr = float(mu_sl.max())
    panels = [
        ("Phantom (truth)",       mu_sl,           None),
        (f"OSEM tv=0\n{psnr_no_tv:.2f} dB",            osem_no_tv,     psnr_no_tv),
        (f"OSEM tv=0.005\n{psnr_mild:.2f} dB",         osem_tv_mild,   psnr_mild),
        (f"OSEM tv=0.02 (strong)\n{psnr_strong:.2f} dB", osem_tv_strong, psnr_strong),
    ]
    for ax, (t, img, _) in zip(axes, panels):
        ax.imshow(img, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=1.0)
        ax.set_title(t); ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_osem_tv_compare.png", dpi=140, bbox_inches="tight")
    plt.show()

    print(f"OSEM tv=0       PSNR = {psnr_no_tv:.2f} dB")
    print(f"OSEM tv=0.005   PSNR = {psnr_mild:.2f} dB   (Δ = {psnr_mild - psnr_no_tv:+.2f})")
    print(f"OSEM tv=0.02    PSNR = {psnr_strong:.2f} dB   (Δ = {psnr_strong - psnr_no_tv:+.2f})")
    """),

    md(r"""
    Reading the trade-off honestly:

    - **Visual quality vs PSNR can disagree.** On hard-edge
      label-volume phantoms like Shepp-Logan, TV slightly *lowers*
      PSNR because it cannot help but soften the (unrealistically)
      sharp label boundaries. The visual interior is cleaner but
      the residual at edges grows.
    - On **real anatomy** with mild edges (parenchyma, soft tissue,
      cone-beam-blurred bone), TV typically improves PSNR *and*
      visual quality at moderate $\lambda$.
    - **Too large** $\lambda$ over-smooths small features — the
      lesion contrast drops, fine vessels disappear. Visible at
      $\lambda = 0.02$ above: brain hemisphere outlines start to
      bleed.
    - The right choice depends on the data and the task; clinical
      workflows pick $\lambda$ via cross-validation on held-out
      projections or task-based observer studies.
    """),

    md(r"""
    ## Summary

    - **PET ML-EM is multiplicative** (ratio of measured to predicted
      counts) because emission counts are Poisson on the linear
      forward model. **CT is transmission**: counts are Poisson on
      $I_0 e^{-A\mu}$, the log transform $p = -\ln(N/I_0)$ gives
      heteroscedastic Gaussian noise, and the appropriate update
      is **additive OS-SART** (Recipe A) — *not* a copy of the PET
      ratio update.
    - The OS-SART update must row-normalise the residual by ray
      length through the volume; otherwise it has line-integral
      units and oscillates against the non-negativity clamp.
    - On a noise-free Shepp-Logan slice OSEM converges
      monotonically to PSNR comparable to FBP. On low-dose noisy
      data OSEM (WLS + TV) outperforms windowed FBP by 2-5 dB while
      keeping edges sharp.
    - TV regularisation suppresses high-frequency noise while
      preserving edges; the strength $\lambda$ trades resolution for
      noise. Both the data-fit and TV terms are implemented in
      ``src.osem``.

    Next: Notebook 05 introduces **reconstruction quality metrics**
    (PSNR, SSIM, CNR, MTF) and uses them to compare FBP / FDK / OSEM
    head-to-head across multiple phantoms and dose levels.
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
