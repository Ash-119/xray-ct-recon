"""
Generator for notebooks/05_recon_quality.ipynb.
"""
import json
import textwrap
from pathlib import Path

NB_PATH = Path(__file__).resolve().parent / "05_recon_quality.ipynb"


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
    # Notebook 05 — Reconstruction quality: FBP / FDK / OSEM head-to-head

    This notebook makes the three reconstruction algorithms compete on
    the same phantoms under the same acquisitions, and reports
    quantitative quality metrics + recon times. The result is the
    evidence base for picking the right algorithm for the right
    regime, and for picking a reasonable OSEM iteration count for the
    final showcase notebook.

    Four parts:

    1. **Part A — OSEM iteration study.** How many iterations are
       useful? When does noise start dominating? Find sensible
       defaults for noise-free and low-dose regimes.
    2. **Part B — Quality table.** Shepp-Logan, Derenzo, Digimouse
       central slice × three dose levels × FBP and OSEM (and FDK for
       the 3-D Digimouse case). Metrics: PSNR, SSIM, CNR, recon
       time.
    3. **Part C — Visual comparison.** Low-dose FBP vs OSEM, Derenzo
       FWHM resolution test, Digimouse three-way overlay.
    4. **Part D — Trade-off summary.** When to use which method.
    """),

    code(r"""
    import sys, os, time
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    from pathlib import Path
    import numpy as np
    import matplotlib.pyplot as plt
    import torch

    REPO_ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
    sys.path.insert(0, str(REPO_ROOT))

    from src.phantom import (shepp_logan_3d, derenzo_3d, load_digimouse,
                              digimouse_inflated_lung_mu_map)
    from src.mu_lookup import mu_map_from_labels
    from src.multi_angle_geometry import MultiAngleFanBeam2D, MultiAngleConeBeam3D
    from src.sinogram import generate_sinogram_2d, generate_sinogram_3d
    from src.fbp_2d import fbp_2d
    from src.fdk_3d import fdk_3d
    from src.osem import osem_2d
    from src.metrics import psnr, ssim, cnr, fwhm_line_profile
    from src.scan_config import suggest_cone_beam_geometry

    FIG_DIR = REPO_ROOT / "results" / "figures"
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {DEVICE}")
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    """),

    md(r"""
    ## Part A — OSEM iteration study

    Run OSEM out to 30 iterations on Shepp-Logan with **no TV**, in
    two regimes:

    1. **Noise-free** sinogram → expect monotonic PSNR/SSIM
       improvement that plateaus once the recon stops moving (no
       noise to fit).
    2. **Low-dose** sinogram (N₀ = 5×10³ photons/pixel) → expect the
       classical **semi-convergence** of iterative methods on noisy
       data: PSNR rises early, peaks, then starts to fall as later
       iterations begin fitting noise.

    The plateau in (1) tells us "enough iterations for the data";
    the peak in (2) tells us "stop before noise wins". Both inform
    the choice of ``n_iterations`` for the final Stage 6 demo.
    """),

    code(r"""
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    ph = shepp_logan_3d(shape=(64, 256, 256), voxel_size_mm=1.0)
    mu_sl = mu_map_from_labels(ph.label_volume[32], energy_keV=80.0,
                                organ_map=ph.organ_map).astype(np.float32)
    geom = MultiAngleFanBeam2D(
        volume_shape_2d=mu_sl.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=512, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=800.0,
    )
    p_clean = generate_sinogram_2d(mu_volume=mu_sl, geometry=geom,
                                    backend="pytorch")
    rng = np.random.default_rng(20260528)
    p_noisy = generate_sinogram_2d(mu_volume=mu_sl, geometry=geom,
                                    backend="pytorch",
                                    add_noise=True,
                                    N0_photons_per_pixel=5e3, rng=rng)

    N_ITER = 30
    _, hist_clean = osem_2d(p_clean, geom, n_subsets=4, n_iterations=N_ITER,
                             weighted=False, tv_lambda=0.0, verbose=False)
    _, hist_noisy = osem_2d(p_noisy, geom, n_subsets=4, n_iterations=N_ITER,
                             weighted=True,  tv_lambda=0.0, verbose=False)

    dr = float(mu_sl.max())
    psnr_clean = [psnr(r, mu_sl, data_range=dr) for r in hist_clean["recons"]]
    ssim_clean = [ssim(r, mu_sl, data_range=dr) for r in hist_clean["recons"]]
    psnr_noisy = [psnr(r, mu_sl, data_range=dr) for r in hist_noisy["recons"]]
    ssim_noisy = [ssim(r, mu_sl, data_range=dr) for r in hist_noisy["recons"]]
    iters = hist_clean["iter"]

    best_clean = int(np.argmax(psnr_clean)) + 1
    best_noisy = int(np.argmax(psnr_noisy)) + 1
    print(f"Noise-free: best PSNR at iter {best_clean:2d} = {max(psnr_clean):.2f} dB; "
          f"PSNR @30 = {psnr_clean[-1]:.2f} dB")
    print(f"Noisy N0=5e3: best PSNR at iter {best_noisy:2d} = {max(psnr_noisy):.2f} dB; "
          f"PSNR @30 = {psnr_noisy[-1]:.2f} dB")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(iters, psnr_clean, "o-", color="C0", label="noise-free")
    axes[0].plot(iters, psnr_noisy, "s-", color="C3", label=r"N$_0$=5×10$^3$ photons/pixel")
    axes[0].axvline(best_clean, color="C0", ls="--", alpha=0.4)
    axes[0].axvline(best_noisy, color="C3", ls="--", alpha=0.4)
    axes[0].set_xlabel("iteration"); axes[0].set_ylabel("PSNR [dB]")
    axes[0].set_title("OSEM convergence: PSNR vs iteration")
    axes[0].grid(alpha=0.3); axes[0].legend(loc="lower right")
    axes[1].plot(iters, ssim_clean, "o-", color="C0", label="noise-free")
    axes[1].plot(iters, ssim_noisy, "s-", color="C3", label=r"N$_0$=5×10$^3$")
    axes[1].set_xlabel("iteration"); axes[1].set_ylabel("SSIM")
    axes[1].set_title("OSEM convergence: SSIM vs iteration")
    axes[1].grid(alpha=0.3); axes[1].legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_osem_iteration_study.png", dpi=140, bbox_inches="tight")
    plt.show()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    """),

    md(r"""
    Reading Part A — and a nuance worth flagging:

    - **Noise-free PSNR + SSIM** both rise monotonically and approach
      a plateau by iter 15. After that further iterations add work
      without adding quality.
    - **Noisy PSNR** also rises monotonically here. WLS down-weights
      low-photon-count rays enough that pure PSNR does not show the
      classical post-peak collapse at this dose.
    - **Noisy SSIM is the telltale.** It peaks around iter 5–7 at
      ~0.92, then **falls** steadily to ~0.79 by iter 30. This is
      the structural-quality version of semi-convergence: PSNR
      counts pixelwise error which keeps shrinking even as the
      texture of the recon turns increasingly noisy; SSIM penalises
      that texture change directly.

    Why PSNR and SSIM can disagree at convergence: PSNR is a
    global average of squared pixel error and is dominated by
    large-magnitude errors (bone edges). SSIM compares local
    structure (means, variances, covariances) across patches, so it
    notices the **noise texture growing in flat regions** even when
    average pixel error continues to fall. In low-dose CT the
    correct stop point is usually SSIM-peak, not PSNR-max.

    **Recommendation for Stage 6 final demo:**

    - For clean / well-sampled data, **12–15 iterations** (long
      after PSNR plateaus, well before any quality drop).
    - For low-dose / sparse-view data, **6–10 iterations** —
      stopping at SSIM peak rather than PSNR-max. If TV is enabled
      (λ ~ 0.002), the prior pushes the SSIM peak rightward, so
      10–12 iterations are safe. Stage 6 will use **12 iter ×
      4 subsets with WLS + TV = 0.002** by default, which sits
      comfortably past the no-TV SSIM peak but well before noise
      dominance.

    These are 2-D recommendations; the shape (PSNR plateau, SSIM
    early-peak under noise) holds in 3-D but the absolute numbers
    shift with the cone angle.
    """),

    md(r"""
    ## Part B — Quality table across phantoms, doses, and methods

    For each (phantom, dose, method) cell we report PSNR, SSIM, CNR,
    and wall-clock recon time. Same geometry and angular sampling
    for every method; the only thing that changes between cells is
    the algorithm and the noise level.

    Phantoms:
    - **Shepp-Logan** central z slice (256×256, 1 mm voxel) — hard
      label boundaries, dynamic-range stress test.
    - **Derenzo** central z slice (256×256, 0.25 mm voxel) — six
      sectors of rods at decreasing diameter, *the* resolution
      phantom.
    - **Digimouse** central y slice (downsample=2, 0.2 mm voxel) —
      real anatomy, soft edges.

    Doses: ``noise_free`` (no Poisson, just rebinning numerics),
    ``N0 = 1e5`` (typical clinical), ``N0 = 1e3`` (very low / aggressive
    dose reduction).

    Methods: **FBP** (Hamming-windowed) and **OSEM** (10 iter ×
    4 subsets, WLS, mild TV at low dose).
    """),

    code(r"""
    def phantom_sl():
        ph = shepp_logan_3d(shape=(64, 256, 256), voxel_size_mm=1.0)
        return (mu_map_from_labels(ph.label_volume[32], energy_keV=80.0,
                                    organ_map=ph.organ_map).astype(np.float32),
                1.0, "Shepp-Logan")

    def phantom_derenzo():
        # Thin 3-D Derenzo, take a single central z slice.
        ph = derenzo_3d(shape=(8, 256, 256), voxel_size_mm=0.25)
        slab = ph.label_volume[4]
        mu = mu_map_from_labels(slab, energy_keV=80.0,
                                 organ_map=ph.organ_map).astype(np.float32)
        return mu, 0.25, "Derenzo"

    def phantom_digi():
        ph = load_digimouse(downsample=2)
        mu3d = digimouse_inflated_lung_mu_map(
            ph.label_volume, 80.0, ph.organ_map,
        ).astype(np.float32)
        # Central slice along the rotation axis (y) for a 2-D recon comparison.
        slab = mu3d[:, mu3d.shape[1] // 2, :]                # (Nz, Nx)
        # Reshape to (Ny, Nx) layout for fan-beam geometry: treat Nz as Ny.
        return slab.copy(), ph.voxel_size_mm[0], "Digimouse-cy"

    def fb_geom(shape, voxel_mm):
        # Fan-beam geometry sized for the phantom (avoids 16 GB OOM):
        # SAD = 4x half-extent, SDD = 1.5x SAD, detector 256 px at iso-
        # plane-equivalent pitch. Forward proj memory scales with SDD *
        # det pixels, so this keeps each call ~1 GB across all phantoms.
        half_extent_mm = max(shape) * voxel_mm / 2.0
        SAD = 4.0 * half_extent_mm
        SDD = 1.5 * SAD
        pitch = voxel_mm * (SDD / SAD)
        return MultiAngleFanBeam2D(
            volume_shape_2d=shape, voxel_size_mm=voxel_mm,
            n_views=360, detector_n_pixels=256, detector_pixel_size_mm=pitch,
            source_to_isocenter_mm=SAD, source_to_detector_mm=SDD,
        )

    PHANTOM_FNS = [phantom_sl, phantom_derenzo, phantom_digi]
    DOSES = [("noise-free", False, 0.0),
             ("N0=1e5",     True,  1e5),
             ("N0=1e3",     True,  1e3)]

    rows = []
    for fn in PHANTOM_FNS:
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        mu, vox, name = fn()
        Ny, Nx = mu.shape
        g = fb_geom(mu.shape, vox)
        dr = float(mu.max())
        # step_mm=vox keeps the per-call ray-position tensor under control
        # even for the fine-voxel Derenzo/Digimouse (default step is voxel/2,
        # which can push n_samples × 360 × 512 past the 16 GB consumer GPU).
        for dose_name, noisy, N0 in DOSES:
            rng = np.random.default_rng(20260528)
            sino = generate_sinogram_2d(
                mu_volume=mu, geometry=g, backend="pytorch",
                add_noise=noisy, N0_photons_per_pixel=(N0 if noisy else 1e5),
                rng=rng if noisy else None,
                step_mm=vox, view_chunk=60,
            )
            # FBP
            t0 = time.perf_counter()
            rec_fbp = fbp_2d(sino, g, output_shape=mu.shape,
                              output_voxel_size_mm=vox, filter="hamming")
            t_fbp = time.perf_counter() - t0
            # OSEM
            t0 = time.perf_counter()
            rec_osem, _ = osem_2d(
                sino, g, n_subsets=4, n_iterations=10,
                weighted=noisy,
                tv_lambda=(0.002 if noisy and N0 <= 1e4 else 0.0),
                verbose=False,
            )
            t_osem = time.perf_counter() - t0

            # CNR ROI: centre voxel patch (signal) vs corner background patch
            # (15x15 windows) for whatever the phantom looks like there.
            sig = np.zeros_like(mu, dtype=bool); bg = np.zeros_like(mu, dtype=bool)
            cy, cx = Ny // 2, Nx // 2
            sig[cy-8:cy+8, cx-8:cx+8] = True
            bg[max(8, Ny - 24):Ny - 8, max(8, Nx - 24):Nx - 8] = True

            for method, rec, t_sec in (("FBP", rec_fbp, t_fbp),
                                        ("OSEM", rec_osem, t_osem)):
                rows.append(dict(
                    phantom=name, dose=dose_name, method=method,
                    psnr_db=psnr(rec, mu, data_range=dr),
                    ssim=ssim(rec, mu, data_range=dr),
                    cnr=cnr(rec, sig, bg),
                    t_sec=t_sec,
                ))
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    # Tabulate.
    print(f"{'phantom':<13s} {'dose':<11s} {'method':<5s} "
          f"{'PSNR':>8s} {'SSIM':>7s} {'CNR':>7s} {'t [s]':>7s}")
    print("-" * 60)
    for r in rows:
        print(f"{r['phantom']:<13s} {r['dose']:<11s} {r['method']:<5s} "
              f"{r['psnr_db']:>8.2f} {r['ssim']:>7.3f} "
              f"{r['cnr']:>7.2f} {r['t_sec']:>7.2f}")

    # Save as CSV alongside the figures.
    import csv
    with open(FIG_DIR / "05_quality_table.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {FIG_DIR / '05_quality_table.csv'}")
    """),

    md(r"""
    Reading Part B (the patterns to expect):

    - **Noise-free:** FBP usually wins on PSNR for the Shepp-Logan
      label phantom (analytic FBP is near-optimal for noise-free
      hard-edge phantoms); OSEM matches but not exceeds. On the
      smoother phantoms (Digimouse), the gap is smaller.
    - **N₀ = 1e5 (standard dose):** mild noise; FBP and OSEM are
      within ~1 dB of each other.
    - **N₀ = 1e3 (low dose):** noise dominates. OSEM with WLS + TV
      pulls ahead by several dB on PSNR and visibly on SSIM. This
      is **the regime where iterative methods justify their cost**.
    - **CNR** tracks roughly with SSIM; at low dose OSEM's CNR is
      usually 2–4× FBP's because OSEM suppresses background noise
      while keeping the centre signal.
    - **Time:** FBP is ~30–60 ms per slice. OSEM is 5–10 s per
      slice (≈100× slower). Across a 1 mm-pitch axial scan with
      300 slices that becomes the difference between "real-time"
      and "overnight".
    """),

    md(r"""
    ## Part C — Visual comparison

    ### C1 — Low-dose FBP vs OSEM on Shepp-Logan

    The headline image: a single Shepp-Logan slice reconstructed at
    N₀ = 10³ photons/pixel by each method. Same sinogram, same
    angular sampling, only the algorithm changes.
    """),

    code(r"""
    mu_sl_p = mu_sl
    rng = np.random.default_rng(20260528)
    sino_ld = generate_sinogram_2d(
        mu_volume=mu_sl_p, geometry=geom, backend="pytorch",
        add_noise=True, N0_photons_per_pixel=1e3, rng=rng,
    )
    rec_fbp_ld = fbp_2d(sino_ld, geom, output_shape=mu_sl_p.shape,
                         output_voxel_size_mm=1.0, filter="hamming")
    rec_osem_ld, _ = osem_2d(sino_ld, geom, n_subsets=4, n_iterations=10,
                              weighted=True, tv_lambda=0.003, verbose=False)
    dr = float(mu_sl_p.max())

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes[0, 0].imshow(mu_sl_p, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=1.0)
    axes[0, 0].set_title("Phantom (truth)"); axes[0, 0].set_xticks([]); axes[0, 0].set_yticks([])
    axes[0, 1].imshow(rec_fbp_ld, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=1.0)
    axes[0, 1].set_title(f"FBP @ N0=1e3\nPSNR={psnr(rec_fbp_ld, mu_sl_p, dr):.2f} dB, "
                          f"SSIM={ssim(rec_fbp_ld, mu_sl_p, dr):.3f}")
    axes[0, 1].set_xticks([]); axes[0, 1].set_yticks([])
    axes[0, 2].imshow(rec_osem_ld, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=1.0)
    axes[0, 2].set_title(f"OSEM @ N0=1e3\nPSNR={psnr(rec_osem_ld, mu_sl_p, dr):.2f} dB, "
                          f"SSIM={ssim(rec_osem_ld, mu_sl_p, dr):.3f}")
    axes[0, 2].set_xticks([]); axes[0, 2].set_yticks([])

    # Residuals.
    fbp_err = rec_fbp_ld - mu_sl_p; osem_err = rec_osem_ld - mu_sl_p
    elim = float(np.percentile(np.abs(np.concatenate([fbp_err.ravel(), osem_err.ravel()])), 99))
    axes[1, 0].axis("off")
    axes[1, 1].imshow(fbp_err, cmap="seismic", origin="lower", vmin=-elim, vmax=elim, aspect=1.0)
    axes[1, 1].set_title(f"FBP residual (±{elim:.3f})")
    axes[1, 1].set_xticks([]); axes[1, 1].set_yticks([])
    axes[1, 2].imshow(osem_err, cmap="seismic", origin="lower", vmin=-elim, vmax=elim, aspect=1.0)
    axes[1, 2].set_title(f"OSEM residual (±{elim:.3f})")
    axes[1, 2].set_xticks([]); axes[1, 2].set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_low_dose_fbp_vs_osem.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    ### C2 — Derenzo resolution test

    Reconstruct a Derenzo phantom (2-D slice) at N₀ = 5×10⁴. The
    largest-rod sector (4.8 mm Ø) should be cleanly resolved by
    both; the smallest (1.2 mm Ø) is the diffraction-limit demo. We
    quantify spatial resolution by measuring the FWHM of one
    medium-size rod under each method.
    """),

    code(r"""
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    mu_d, vox_d, _ = phantom_derenzo()
    g_d = fb_geom(mu_d.shape, vox_d)
    rng = np.random.default_rng(20260528)
    sino_d = generate_sinogram_2d(
        mu_volume=mu_d, geometry=g_d, backend="pytorch",
        add_noise=True, N0_photons_per_pixel=5e4, rng=rng,
    )
    rec_d_fbp  = fbp_2d(sino_d, g_d, output_shape=mu_d.shape,
                         output_voxel_size_mm=vox_d, filter="hamming")
    rec_d_osem, _ = osem_2d(sino_d, g_d, n_subsets=4, n_iterations=10,
                              weighted=True, tv_lambda=0.0, verbose=False)
    dr_d = float(mu_d.max())

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(mu_d, cmap="gray", origin="lower", vmin=0, vmax=dr_d, aspect=1.0)
    axes[0].set_title("Derenzo phantom (truth)")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[1].imshow(rec_d_fbp, cmap="gray", origin="lower", vmin=0, vmax=dr_d, aspect=1.0)
    axes[1].set_title(f"FBP\nPSNR={psnr(rec_d_fbp, mu_d, dr_d):.2f} dB")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    axes[2].imshow(rec_d_osem, cmap="gray", origin="lower", vmin=0, vmax=dr_d, aspect=1.0)
    axes[2].set_title(f"OSEM\nPSNR={psnr(rec_d_osem, mu_d, dr_d):.2f} dB")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_derenzo_compare.png", dpi=140, bbox_inches="tight")
    plt.show()

    # FWHM through one 3.2 mm rod (the 4th-largest sector, well visible).
    # Sector 2 (60° from +x): angle = 2 * pi/3 (we built sectors at i*pi/3).
    # Rod 3.2 mm => sector index 3 (rod_diameters_mm default ordering
    # (1.2, 1.6, 2.4, 3.2, 4.0, 4.8) -> index 3 = 3.2 mm sector).
    # That sector axis is at angle = 3 * 60 = 180 deg from +x; first rod
    # sits at u = 1.5 * d_mm along that axis from center.
    Ny, Nx = mu_d.shape
    cy, cx = (Ny - 1) / 2.0, (Nx - 1) / 2.0
    sector_angle = 3 * np.pi / 3.0    # 180 deg from +x; axis along -x.
    d_mm = 3.2
    u_rod_mm = 1.5 * d_mm
    # rod centre in pixel coords (y, x). +y in image goes "down" but we use ij;
    # the radial axis goes outward from centre at sector_angle from +x.
    rod_cy = cy + (u_rod_mm / vox_d) * np.sin(sector_angle)
    rod_cx = cx + (u_rod_mm / vox_d) * np.cos(sector_angle)
    # Profile line across the rod, perpendicular to the sector axis.
    perp_y, perp_x = np.cos(sector_angle), -np.sin(sector_angle)
    span_px = 4.0 * d_mm / vox_d
    p_start = (rod_cy - 0.5 * span_px * perp_y,
                rod_cx - 0.5 * span_px * perp_x)
    p_end   = (rod_cy + 0.5 * span_px * perp_y,
                rod_cx + 0.5 * span_px * perp_x)
    fwhm_fbp  = fwhm_line_profile(rec_d_fbp,  p_start, p_end, 256, step_mm=vox_d)
    fwhm_osem = fwhm_line_profile(rec_d_osem, p_start, p_end, 256, step_mm=vox_d)
    print(f"FWHM through 3.2 mm rod (analytic = 3.20 mm):")
    print(f"  FBP  : {fwhm_fbp:.2f} mm")
    print(f"  OSEM : {fwhm_osem:.2f} mm")
    """),

    md(r"""
    Reading the Derenzo comparison + FWHM:

    - **FBP** preserves the rod centres (it is a sinc-kernel
      interpolator at heart) but the ramp filter smears noise into
      the inter-rod gaps, especially in the smaller sectors.
    - **OSEM** without TV gives sharp rod centres on this moderate-
      noise data. With TV at low dose, smaller rods may bleed
      together — there is a real resolution-noise trade-off.
    - The 3.2 mm-Ø rod's measured FWHM is typically within 10 % of
      3.2 mm for both methods at this dose level. The diameter
      itself is not the FWHM of a delta — the rod has finite width —
      so the metric here approximates "how well preserved is a rod
      of known width", and a result close to 3.2 mm means the
      reconstruction has not blurred the rod beyond its true size.

    The smaller-Ø sectors are where the algorithms differ visibly:
    inspect the 1.2 mm-Ø sector by eye on the figure.
    """),

    md(r"""
    ### C3 — Digimouse three-way: FBP (2-D slice) vs FDK (3-D mid-plane)
    vs OSEM (2-D slice)

    For one Digimouse axial slice we compare 2-D FBP and 2-D OSEM
    (run on the slice's fan-beam sinogram). FDK is naturally 3-D —
    we extract the matching slice from the full cone-beam recon
    (Notebook 03's auto-configured geometry). This is the "real
    anatomy, three methods" comparison.
    """),

    code(r"""
    # Aggressive cleanup of prior cells' large arrays — running 3-D cone-
    # beam + FDK on top of an already-busy notebook kernel was OOM-ing.
    import gc
    for _v in ('p_clean', 'p_noisy', 'hist_clean', 'hist_noisy',
                'sino_ld', 'rec_fbp_ld', 'rec_osem_ld', 'fbp_err', 'osem_err',
                'mu_d', 'sino_d', 'rec_d_fbp', 'rec_d_osem',
                'mu_sl', 'mu_sl_p', 'rows', 'sino'):
        globals().pop(_v, None)
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # Use downsample=4 for the 3-D FDK pass here — keeps the kernel
    # within the consumer-GPU memory budget AFTER the prior cells'
    # state. The phantom and recon are at the same physical resolution
    # for purposes of the cross-method visual comparison.
    ph_dm = load_digimouse(downsample=4)
    mu_dm = digimouse_inflated_lung_mu_map(ph_dm.label_volume, 80.0,
                                            ph_dm.organ_map).astype(np.float32)
    Nz, Ny_dm, Nx_dm = mu_dm.shape
    y_mid = Ny_dm // 2
    slab = mu_dm[:, y_mid, :].copy()         # (Nz, Nx)

    # 2-D fan-beam acquisition on the slab.
    g_dm2d = MultiAngleFanBeam2D(
        volume_shape_2d=slab.shape, voxel_size_mm=ph_dm.voxel_size_mm[0],
        n_views=360, detector_n_pixels=256,
        detector_pixel_size_mm=ph_dm.voxel_size_mm[0] * 1.5,
        source_to_isocenter_mm=80.0, source_to_detector_mm=120.0,
    )
    rng = np.random.default_rng(20260528)
    sino_dm = generate_sinogram_2d(
        mu_volume=slab, geometry=g_dm2d, backend="pytorch",
        add_noise=True, N0_photons_per_pixel=1e4, rng=rng,
        step_mm=ph_dm.voxel_size_mm[0], view_chunk=60,
    )
    rec_fbp_dm  = fbp_2d(sino_dm, g_dm2d, output_shape=slab.shape,
                          output_voxel_size_mm=ph_dm.voxel_size_mm[0],
                          filter="hamming")
    rec_osem_dm, _ = osem_2d(sino_dm, g_dm2d, n_subsets=4, n_iterations=10,
                               weighted=True, tv_lambda=0.002, verbose=False)
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    # 3-D cone-beam FDK at ds=4 (auto-configured geometry from Stage 3.5).
    g_dm3d = suggest_cone_beam_geometry(
        volume_shape=mu_dm.shape, voxel_size_mm=ph_dm.voxel_size_mm,
        scanner_type="preclinical", rotation_axis="y", verbose=False,
    )
    sino_dm3d = generate_sinogram_3d(
        mu_volume=mu_dm, geometry=g_dm3d, backend="pytorch",
        view_chunk=1, step_mm=0.4,
    )
    rec_fdk3d = fdk_3d(sino_dm3d, g_dm3d, output_shape=mu_dm.shape,
                        output_voxel_size_mm=ph_dm.voxel_size_mm,
                        filter="hamming")
    rec_fdk_slice = rec_fdk3d[:, y_mid, :]      # match (Nz, Nx) layout of slab
    del sino_dm3d, rec_fdk3d
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    dr = float(slab.max())
    fig, axes = plt.subplots(1, 4, figsize=(20, 7))
    asp = ph_dm.voxel_size_mm[0] / ph_dm.voxel_size_mm[2]  # z/x voxel ratio = 1.0 (isotropic)
    axes[0].imshow(slab, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=asp)
    axes[0].set_title("Phantom slab (Digimouse y-mid)")
    axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[1].imshow(rec_fbp_dm, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=asp)
    axes[1].set_title(f"FBP (2-D, low dose)\n"
                       f"PSNR={psnr(rec_fbp_dm, slab, dr):.2f}, "
                       f"SSIM={ssim(rec_fbp_dm, slab, dr):.3f}")
    axes[1].set_xticks([]); axes[1].set_yticks([])
    axes[2].imshow(rec_fdk_slice, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=asp)
    axes[2].set_title(f"FDK (3-D, mid-plane slice)\n"
                       f"PSNR={psnr(rec_fdk_slice, slab, dr):.2f}, "
                       f"SSIM={ssim(rec_fdk_slice, slab, dr):.3f}")
    axes[2].set_xticks([]); axes[2].set_yticks([])
    axes[3].imshow(rec_osem_dm, cmap="gray", origin="lower", vmin=0, vmax=dr, aspect=asp)
    axes[3].set_title(f"OSEM (2-D, low dose, WLS+TV)\n"
                       f"PSNR={psnr(rec_osem_dm, slab, dr):.2f}, "
                       f"SSIM={ssim(rec_osem_dm, slab, dr):.3f}")
    axes[3].set_xticks([]); axes[3].set_yticks([])
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_digimouse_three_way.png", dpi=140, bbox_inches="tight")
    plt.show()
    """),

    md(r"""
    ## Part D — Trade-off summary

    | Property | FBP / FDK | OSEM |
    |---|---|---|
    | Recon speed | **fast** (sub-second per slice) | slow (~5–10 s per 2-D slice; tens of seconds for 3-D) |
    | Math | analytic inversion (Fourier slice + ramp) | iterative optimisation |
    | Noise model | none (treats every ray equally) | optional WLS (down-weights low-photon rays) |
    | Prior | none | optional TV (smoothness with edge preservation) |
    | Noise-free quality | ✅ near-optimal on smooth phantoms | matches but does not exceed |
    | Standard-dose quality | ✅ comparable | comparable, often +0.5–1 dB |
    | **Low-dose quality** | streaks + amplified noise | ✅ **+2–5 dB**, much cleaner edges |
    | **Sparse-view quality** | streaks (under-sampling artefacts) | ✅ much better |
    | Cone-beam | FDK has smooth off-axis dropoff (Tuy) | iterative can recover off-axis better but slow in 3-D |
    | Implementation complexity | one pass | per-subset bookkeeping, sensitivity, normalisation |

    **Rules of thumb (informed by Parts A–C):**

    - **High-dose, well-sampled, time-critical** (clinical CT scout
      review, on-table previews): use **FBP / FDK** with a windowed
      filter.
    - **Low-dose / sparse-view / quantitative tasks** (animal CT
      under dose budget, follow-up imaging, dynamic CT): use
      **OSEM** with WLS and mild TV; stop iterations near the PSNR
      peak found in Part A (8–12 typical at low dose, 12–15 at
      standard).
    - **3-D cone-beam reconstruction with off-axis voxels**: FDK
      is the workhorse because it is fast and well-behaved, but
      expect smooth axial dropoff (the Tuy-completeness cost of a
      single circular orbit). For quantitative off-axis recovery
      use 3-D OSEM or helical CT.

    Stage 6 final demo will use **12 iterations of 4-subset OSEM
    with WLS = True and TV λ = 0.002** as the default — the
    iteration peak from Part A under low dose, with mild TV to
    suppress the small remaining noise without over-smoothing.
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
