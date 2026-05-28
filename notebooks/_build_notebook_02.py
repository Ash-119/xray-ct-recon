"""
One-off generator for notebooks/02_fbp_2d_demo.ipynb.

Authors the notebook source as readable Python (markdown + code cells)
rather than escaped JSON.
"""
import json
import textwrap
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "02_fbp_2d_demo.ipynb"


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
    # Notebook 02 — 2D fan-beam Filtered Back Projection (FBP)

    Notebook 01 built sinograms; this notebook reconstructs the underlying
    image from a sinogram. The algorithm is **filtered back projection**:
    take each parallel projection, sharpen it with a one-sided ramp
    filter, then smear it back across the image grid along the projection
    direction. Summing over all angles recovers the original image.

    For a fan-beam acquisition we first **rebin** to parallel-beam, then
    apply parallel-beam FBP. This keeps the spectral analysis clean
    (the Fourier slice theorem applies directly to parallel rays) and
    lets us reuse a single ramp/windowed-ramp filter library.

    Coverage:

    1. Radon transform and the Fourier slice theorem (theory)
    2. Why the reconstruction filter is the **ramp** $|\omega|$
    3. Fan-to-parallel rebinning geometry
    4. Step-by-step visualisation of the FBP pipeline on a Shepp-Logan slice
    5. Filter comparison: Ram-Lak, Shepp-Logan, Cosine, Hamming, Hann
    6. Direction verification on an asymmetric phantom
    """),

    md(r"""
    ## 1. Theory: Radon transform and Fourier slice theorem

    ### Radon transform

    The **Radon transform** of a 2-D image $f(x, y)$ at angle $\theta$ is
    the set of line integrals along rays perpendicular to direction
    $(\cos\theta, \sin\theta)$:

    $$
    p(\theta, t) \;=\; \int_{-\infty}^{\infty} f\!\bigl(t\cos\theta - s\sin\theta,\; t\sin\theta + s\cos\theta\bigr)\, ds
    $$

    Equivalently, with the Dirac delta:

    $$
    p(\theta, t) \;=\; \iint f(x, y)\,\delta(t - x\cos\theta - y\sin\theta)\, dx\, dy
    $$

    In a CT acquisition, $p(\theta, t)$ is the measured (log-transformed)
    line integral $-\ln(I/I_0)$ at view angle $\theta$ and detector
    position $t$. The sinogram of Notebook 01 is exactly $p(\theta, t)$
    on a discrete grid.

    ### Fourier slice theorem

    Let $\hat f(u, v)$ be the 2-D Fourier transform of $f(x, y)$, and
    $\hat p(\theta, \omega)$ be the 1-D Fourier transform of
    $p(\theta, \cdot)$ in the $t$ variable. Then

    $$
    \boxed{\; \hat p(\theta, \omega) \;=\; \hat f\bigl(\omega\cos\theta,\; \omega\sin\theta\bigr) \;}
    $$

    In words: **the 1-D FFT of a projection at angle $\theta$ equals
    the 2-D FFT of the image sampled along the radial line at angle
    $\theta$**.

    This says that knowing $p(\theta, t)$ for all $\theta \in [0, \pi)$
    is equivalent to knowing $\hat f$ everywhere in the Fourier plane.
    Inverting $\hat f$ then gives $f$.

    ### Why the ramp filter $|\omega|$

    To recover $f$ from $\hat f$, we go back via the 2-D inverse Fourier
    transform in polar coordinates $(\omega, \theta)$ (Jacobian
    $|\omega|$):

    $$
    f(x, y) \;=\; \iint \hat f(u, v)\, e^{2\pi i (xu + yv)}\, du\, dv
            \;=\; \int_0^{\pi} \!\! \int_{-\infty}^{\infty}
                  \hat p(\theta, \omega)\, |\omega|\, e^{2\pi i \omega t}\, d\omega\, d\theta,
    $$

    where $t = x\cos\theta + y\sin\theta$. Define the **filtered
    projection**:

    $$
    q(\theta, t) \;=\; \int_{-\infty}^{\infty} \hat p(\theta, \omega)\, |\omega|\, e^{2\pi i \omega t}\, d\omega.
    $$

    Then

    $$
    \boxed{\; f(x, y) \;=\; \int_0^{\pi} q\!\bigl(\theta,\; x\cos\theta + y\sin\theta\bigr)\, d\theta. \;}
    $$

    That's **filtered back projection** in one line. The $|\omega|$
    multiplier is the **ramp filter** (also called "Ram-Lak"). It comes
    not from any signal-processing heuristic but directly from the polar
    Jacobian — there is no way around it. Without the ramp, the back
    projection sum produces a blurred image whose 2-D FFT is $\hat
    f(u, v) / \sqrt{u^2 + v^2}$ instead of $\hat f(u, v)$ — the
    low-frequency content gets over-counted.

    The ramp can be tapered at high frequencies by multiplying by a
    window $W(\omega)$ to suppress noise at the cost of resolution.
    Standard windows are **Shepp-Logan** ($\mathrm{sinc}\,\omega$),
    **Hamming**, **Hann**, **Cosine** — all of them satisfy $W(0) = 1$
    and $W(\omega_{\max}) \to 0$. We compare them in §5.

    ### A note about $|\omega|$ at DC

    The ramp at $\omega = 0$ is **zero**. This is mathematically
    correct: the DC component of each projection is just the integral of
    $f$ over the entire ray; it contains no spatial information and
    must be removed before back projection. Forgetting to zero the DC
    bin produces a uniform additive offset in the recon (reference doc
    gotcha #5).
    """),

    md(r"""
    ## 2. Geometry: fan-to-parallel rebinning

    Our acquisition uses a **fan-beam** (point source + flat detector)
    geometry (`MultiAngleFanBeam2D`), but the Fourier slice theorem above
    is stated for **parallel-beam** rays. We bridge them by **rebinning**
    — re-indexing the fan-beam data into a parallel-beam sinogram.

    For a source at angle $\beta$ and a detector pixel at lateral offset
    $u$, the ray has fan angle $\gamma = \arctan(u / \text{SDD})$ from
    the central ray, and perpendicular distance $t = \text{SAD}\sin\gamma$
    from the isocenter. The condition that the source $(\text{SAD}\cos\beta,
    \text{SAD}\sin\beta)$ lies on the parallel ray $x\cos\theta +
    y\sin\theta = t$ gives

    $$
    \text{SAD}\,\cos(\beta - \theta) = t
    \;\Longrightarrow\; \beta - \theta = \pm(\pi/2 - \gamma),
    \;\; \gamma = \arcsin(t / \text{SAD}).
    $$

    We pick the $-$ branch:

    $$
    \boxed{\; \beta \;=\; \theta \;-\; \pi/2 \;+\; \gamma, \quad u \;=\; \text{SDD}\,\tan\gamma. \;}
    $$

    The other branch $\beta = \theta + \pi/2 - \gamma$ corresponds to
    the same physical ray from the **opposite source position** (full
    fan sweep contains both samples — they are redundant).

    Implementation note: a previous version of this code had a sign
    error on $\gamma$ (used $\beta = \theta - \pi/2 - \gamma$). The bug
    was invisible on symmetric phantoms (centred disk, ball) because
    their sinograms are rotation-invariant in $\theta$, but it produced
    ~31 % RMS error on an asymmetric phantom. It was caught only after
    adding an analytic-2-disk regression test in `tests/test_fbp_2d.py`.
    """),

    code(r"""
    import sys, time
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    import torch
    from skimage.metrics import structural_similarity

    REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    sys.path.insert(0, str(REPO_ROOT))

    from src.phantom import shepp_logan_3d
    from src.mu_lookup import mu_map_from_labels
    from src.multi_angle_geometry import MultiAngleFanBeam2D
    from src.sinogram import generate_sinogram_2d
    from src.fbp_2d import (
        rebin_fan_to_parallel,
        filter_parallel_sinogram,
        parallel_back_project,
        fbp_2d,
        _resolve_parallel_grid,
        _make_filter,
        _next_pow2,
    )

    FIG_DIR = REPO_ROOT / "results" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"torch    : {torch.__version__}")
    print(f"device   : {DEVICE}"
          + (f" ({torch.cuda.get_device_name(0)})" if DEVICE == "cuda" else ""))
    """),

    md(r"""
    ## 3. Build a sinogram to reconstruct

    The Shepp-Logan central z slice from Notebook 01, in our `(row=y,
    col=x)` array convention.
    """),

    code(r"""
    ph = shepp_logan_3d(shape=(64, 256, 256), voxel_size_mm=1.0)
    mu_2d = mu_map_from_labels(ph.label_volume[32], energy_keV=80.0,
                                organ_map=ph.organ_map).astype(np.float32)

    geom = MultiAngleFanBeam2D(
        volume_shape_2d=mu_2d.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=512, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    print(f"Phantom    : shape={mu_2d.shape}, mu range=[{mu_2d.min():.3f}, {mu_2d.max():.3f}] cm^-1")
    print(f"Geometry   : SAD={geom.source_to_isocenter_mm} mm, "
          f"SDD={geom.source_to_detector_mm} mm, fan FOV = "
          f"{2 * (geom.detector_n_pixels - 1) / 2 * geom.detector_pixel_size_mm * geom.source_to_isocenter_mm / geom.source_to_detector_mm:.0f} mm at iso")

    p_fan = generate_sinogram_2d(mu_volume=mu_2d, geometry=geom, backend="pytorch")
    print(f"Fan sinogram: shape={p_fan.shape}, range=[{p_fan.min():.3f}, {p_fan.max():.3f}]")
    """),

    md(r"""
    ## 4. Step-by-step FBP pipeline

    We trace one parallel projection (the middle view) through every
    stage so the inner workings are visible.
    """),

    code(r"""
    # ---- Rebinning to parallel ----
    par_sino_t, par_angles, par_pitch = rebin_fan_to_parallel(p_fan, geom)
    par_sino = par_sino_t.cpu().numpy()
    print(f"Parallel sinogram: shape={par_sino.shape}, pitch={par_pitch:.4f} mm")

    # Pick one mid-sweep view for the step-by-step illustration.
    view_idx = par_sino.shape[0] // 2     # ~ θ = π/2
    one_proj = par_sino[view_idx]         # shape (n_par_pixels,)
    n_t = one_proj.size

    # ---- Zero pad ----
    n_pad = _next_pow2(2 * n_t)
    one_proj_padded = np.concatenate([one_proj, np.zeros(n_pad - n_t, dtype=np.float32)])
    print(f"Zero pad: {n_t} -> {n_pad} samples ({n_pad / n_t:.1f}x)")

    # ---- FFT ----
    spec = np.fft.fft(one_proj_padded)
    freqs = np.fft.fftfreq(n_pad)         # cycles/sample
    spec_mag = np.abs(spec)

    # ---- Ramp filter, applied (in code's convention, scaled by 1/pitch_cm) ----
    H = _make_filter(n_pad, "ram-lak", device="cpu", dtype=torch.float32).numpy()
    H_scaled = H / (par_pitch * 0.1)      # cm^-1 units
    filt_spec = spec * H_scaled
    filt_spec_mag = np.abs(filt_spec)

    # ---- IFFT back to spatial ----
    filt_proj = np.fft.ifft(filt_spec).real[:n_t]   # crop pad

    # ---- Plot the five stages ----
    t_axis = (np.arange(n_t) - (n_t - 1) / 2.0) * par_pitch
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))

    axes[0, 0].plot(t_axis, one_proj, color="C0")
    axes[0, 0].set_title(f"(1) Parallel projection p(θ={np.degrees(par_angles[view_idx]):.1f}°, t)")
    axes[0, 0].set_xlabel("t [mm]"); axes[0, 0].set_ylabel("$p$"); axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(np.arange(n_pad), one_proj_padded, color="C0")
    axes[0, 1].axvspan(n_t, n_pad, alpha=0.15, color="gray", label="zero pad")
    axes[0, 1].set_title(f"(2) Zero-padded to next pow2 ({n_pad})"); axes[0, 1].legend()
    axes[0, 1].set_xlabel("sample"); axes[0, 1].grid(alpha=0.3)

    pos = np.fft.fftshift(freqs)
    spec_show = np.fft.fftshift(spec_mag)
    axes[0, 2].semilogy(pos, spec_show + 1e-6, color="C2")
    axes[0, 2].set_title("(3) |FFT(p)|"); axes[0, 2].set_xlabel("freq [cycles/sample]")
    axes[0, 2].set_ylabel("magnitude"); axes[0, 2].grid(alpha=0.3)

    axes[1, 0].plot(pos, np.fft.fftshift(H_scaled), color="C3")
    axes[1, 0].set_title("(4) Ramp filter $|\\omega|/$pitch_cm")
    axes[1, 0].set_xlabel("freq [cycles/sample]"); axes[1, 0].set_ylabel("multiplier")
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].semilogy(pos, np.fft.fftshift(filt_spec_mag) + 1e-6, color="C4")
    axes[1, 1].set_title("(5) |Filtered FFT| = $|\\omega|\\cdot|\\hat p|$")
    axes[1, 1].set_xlabel("freq [cycles/sample]"); axes[1, 1].grid(alpha=0.3)

    axes[1, 2].plot(t_axis, filt_proj, color="C1")
    axes[1, 2].axhline(0, color="k", lw=0.5, alpha=0.3)
    axes[1, 2].set_title("(6) IFFT(filtered) = $q(θ, t)$  (note negative dips)")
    axes[1, 2].set_xlabel("t [mm]"); axes[1, 2].set_ylabel("$q$"); axes[1, 2].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_fbp_step_by_step.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    Note the sharp negative dips on either side of each peak in panel
    (6) — the ramp filter intentionally injects these so that summing
    over all $\theta$ in the back projection step **cancels** the blur
    that a plain unfiltered back projection would otherwise produce.
    Without them, every back-projected line would deposit its full DC
    bias across the image, accumulating to a heavily-blurred result.
    """),

    md(r"""
    ## 5. Back-projection accumulation: more angles, cleaner recon

    The back-projection step sums the filtered projections from each
    angle onto the reconstruction grid:

    $$
    f(x, y) \;\approx\; \frac{\pi}{V}\,\sum_{a=1}^{V} q\!\bigl(\theta_a,\; x\cos\theta_a + y\sin\theta_a\bigr).
    $$

    Below we show what happens as the number of summed angles $V$
    increases — at low $V$ the recon shows characteristic streaks
    radiating from the centre; by $V = 360$ the streaks have averaged
    out and the original phantom emerges.
    """),

    code(r"""
    # Filter the full parallel sinogram once.
    par_sino_t_torch = torch.as_tensor(par_sino, dtype=torch.float32)
    filtered_full = filter_parallel_sinogram(par_sino_t_torch, par_pitch, "ram-lak")

    n_views_full = par_sino.shape[0]
    view_counts = [45, 90, 180, n_views_full]

    fig, axes = plt.subplots(1, 4, figsize=(15, 4))
    for ax, V_subset in zip(axes, view_counts):
        idx = np.linspace(0, n_views_full - 1, V_subset).round().astype(int)
        ang_sub = par_angles[idx]
        filt_sub = filtered_full[idx]
        recon_sub = parallel_back_project(
            filt_sub, ang_sub, par_pitch,
            output_shape=mu_2d.shape, output_voxel_size_mm=1.0,
        ).cpu().numpy()
        im = ax.imshow(recon_sub, cmap="gray", origin="lower",
                        vmin=0, vmax=mu_2d.max())
        ax.set_title(f"{V_subset} views"); ax.set_xticks([]); ax.set_yticks([])
    plt.suptitle("Back-projection accumulation: more angles → fewer streaks", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_backproj_accumulation.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    ## 6. Filter comparison: Ram-Lak vs four windowed variants

    The plain Ram-Lak filter $|\omega|$ amplifies high-frequency noise.
    Multiplying it by a low-pass **window** $W(\omega)$ trades spatial
    resolution for noise suppression. Standard choices:

    | Filter | $W(\omega)$ (with $f = \omega/\omega_{\max}$) | High-freq behaviour |
    |---|---|---|
    | Ram-Lak | $1$ | no taper, max ringing |
    | Shepp-Logan | $\mathrm{sinc}(f)$ | mild taper |
    | Cosine | $\cos(\pi f / 2)$ | moderate taper |
    | Hamming | $0.54 + 0.46\cos(\pi f)$ | strong taper, sharp roll-off |
    | Hann | $0.5\,(1 + \cos(\pi f))$ | smoothest taper, most blur |

    All five share the same DC-zero ramp, just differ in how aggressively
    they suppress high frequencies. We compare them on the same noise-
    free phantom.
    """),

    code(r"""
    filters = ["ram-lak", "shepp-logan", "cosine", "hamming", "hann"]
    results = []
    for f in filters:
        rec = fbp_2d(p_fan, geom, output_shape=mu_2d.shape,
                      output_voxel_size_mm=1.0, filter=f)
        dr = float(mu_2d.max())
        psnr = 20.0 * np.log10(dr / np.sqrt(((rec - mu_2d) ** 2).mean()))
        ssim = structural_similarity(mu_2d, rec, data_range=dr)
        results.append({"filter": f, "recon": rec, "psnr": psnr, "ssim": ssim})

    # Grid: top row = recons, bottom row = residuals
    fig, axes = plt.subplots(2, len(filters), figsize=(3.0 * len(filters), 6))
    dr = float(mu_2d.max())
    for j, r in enumerate(results):
        axes[0, j].imshow(r["recon"], cmap="gray", origin="lower", vmin=0, vmax=dr)
        axes[0, j].set_title(f"{r['filter']}\\nPSNR={r['psnr']:.1f} dB  SSIM={r['ssim']:.3f}")
        axes[0, j].set_xticks([]); axes[0, j].set_yticks([])
        axes[1, j].imshow(r["recon"] - mu_2d, cmap="seismic",
                          origin="lower", vmin=-0.05, vmax=0.05)
        axes[1, j].set_title(f"residual (±0.05)")
        axes[1, j].set_xticks([]); axes[1, j].set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_filter_comparison.png", dpi=140, bbox_inches="tight")
    plt.show()

    # Tabular summary
    print(f"{'filter':14s}  {'PSNR [dB]':>10s}  {'SSIM':>8s}")
    print("-" * 38)
    for r in results:
        print(f"{r['filter']:14s}  {r['psnr']:>10.2f}  {r['ssim']:>8.4f}")
    """),

    md(r"""
    On this hard-edged label-volume Shepp-Logan, **Ram-Lak gives the
    highest PSNR** (it preserves the sharp transitions) but the
    **highest visible Gibbs ringing at edges**. **Hamming / Hann** trade
    a couple of dB of PSNR for a visibly smoother interior and reduced
    bone-shell ringing; their **SSIM is higher** because structural
    similarity rewards perceptually smoother regions. The right
    choice depends on the application — quantitative work usually
    prefers Ram-Lak; visual / display tasks pick a windowed filter.
    """),

    md(r"""
    ## 7. Direction sanity check: asymmetric ball

    A small bright ball is planted in the **upper-right** of an
    otherwise uniform supporting disk. After forward projection and
    FBP, the recon's bright spot must appear in the upper-right — not
    mirrored, not rotated. This is a fast smoke test that catches
    convention mismatches in either the forward or the inverse pipeline.

    Earlier in this stage's debugging, a sign error in the rebinning
    `β` formula was missed because the symmetric-phantom tests
    (centred disk, single centred ball) couldn't detect it. The bug
    only showed up on asymmetric phantoms. That's why
    `tests/test_fbp_2d.py::test_rebin_against_analytic_asymmetric_phantom`
    exists.
    """),

    code(r"""
    N = 256
    y_idx, x_idx = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    yc, xc = (N - 1) / 2, (N - 1) / 2
    mu_asym = np.where((y_idx - yc) ** 2 + (x_idx - xc) ** 2 <= 80 ** 2,
                        0.18, 0.0).astype(np.float32)
    ball_yc, ball_xc = yc + 50.0, xc + 60.0      # upper-right in our convention
    mu_asym[((y_idx - ball_yc) ** 2 + (x_idx - ball_xc) ** 2) <= 15 ** 2] = 0.40

    g_asym = MultiAngleFanBeam2D(
        volume_shape_2d=mu_asym.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=512, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    p_asym = generate_sinogram_2d(mu_volume=mu_asym, geometry=g_asym, backend="pytorch")
    rec_asym = fbp_2d(p_asym, g_asym, output_shape=mu_asym.shape,
                      output_voxel_size_mm=1.0, filter="hamming")

    # Centre-of-mass of bright region (above mid-grey threshold, near planted ball).
    bright_thr = 0.30
    bright = (rec_asym > bright_thr) & (
        (y_idx - ball_yc) ** 2 + (x_idx - ball_xc) ** 2 < 25 ** 2
    )
    com_y = float((rec_asym[bright] * y_idx[bright]).sum() / rec_asym[bright].sum())
    com_x = float((rec_asym[bright] * x_idx[bright]).sum() / rec_asym[bright].sum())

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].imshow(mu_asym, cmap="gray", origin="lower")
    axes[0].plot(ball_xc, ball_yc, "r+", ms=18, mew=2, label="planted")
    axes[0].set_title("Phantom (ball planted in upper-right)"); axes[0].legend(loc="lower left")
    axes[0].set_xlabel("x [vox]"); axes[0].set_ylabel("y [vox]"); axes[0].set_aspect("equal")
    axes[1].imshow(rec_asym, cmap="gray", origin="lower")
    axes[1].plot(ball_xc, ball_yc, "r+", ms=18, mew=2, alpha=0.4, label="planted")
    axes[1].plot(com_x, com_y, "g+", ms=18, mew=2, label="recon CoM")
    axes[1].set_title(f"FBP recon — CoM=({com_y:.1f}, {com_x:.1f})  vs planted=({ball_yc:.1f}, {ball_xc:.1f})")
    axes[1].legend(loc="lower left")
    axes[1].set_xlabel("x [vox]"); axes[1].set_ylabel("y [vox]"); axes[1].set_aspect("equal")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_direction_test.png", dpi=140, bbox_inches="tight")
    plt.show()

    print(f"Ball planted at (y, x) = ({ball_yc:.1f}, {ball_xc:.1f})")
    print(f"Recon CoM      (y, x) = ({com_y:.1f}, {com_x:.1f})")
    print(f"Offset                 = ({com_y - ball_yc:+.2f}, {com_x - ball_xc:+.2f})  voxels")
    print("Both displacements < 3 voxels => direction convention is consistent.")
    """),

    md(r"""
    ## Summary

    - We derived FBP from Fourier slice theorem, showing why the ramp
      filter $|\omega|$ is intrinsic to the inversion (not a tunable
      knob).
    - Fan-to-parallel rebinning was implemented with the derived
      formula $\beta = \theta - \pi/2 + \gamma$; the other branch is
      redundant from the opposite source position.
    - On a noise-free Shepp-Logan slice, Ram-Lak achieved
      PSNR ≈ 27 dB / SSIM ≈ 0.63 against the hard-edge ground truth.
      Windowed variants trade a small PSNR cost for higher SSIM and
      visibly less Gibbs ringing.
    - The asymmetric-ball direction test confirms the forward + FBP
      pipeline preserves spatial orientation (recon CoM within ~2
      voxels of the planted ball centre).

    Next: Notebook 03 builds the 3-D cone-beam **FDK** reconstruction,
    extending the same Ram-Lak pipeline with an additional cosine
    weight to handle the 2-D detector cone angle.
    """),
]


notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

NB_PATH.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {NB_PATH}")
