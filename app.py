"""Streamlit interactive demo for Stage 6.5.

Launch with:

    streamlit run app.py

The app lets a user pick a 2-D phantom, an X-ray spectrum, a number of
projection angles, and a photon-dose level, then choose FBP or OSEM as
the reconstruction algorithm and click *Run reconstruction* to
forward-simulate the acquisition and invert it. All algorithms are
imported from the existing ``src/`` modules — see
``src/streamlit_pipeline.py`` for the glue layer.

Things to try in the app:

- Lower **N0** (photon dose) and run FBP at low dose → watch the streak
  noise dominate.
- Switch to **OSEM** + low dose → the data-fidelity term suppresses
  most of the noise without the streak amplification.
- Drop **views** to 90 with FBP → angular under-sampling streaks appear.
- Switch the **filter** (Ramp vs Hamming vs Cosine) on Shepp-Logan →
  ringing trade-off visible on the sharp ellipse edges.
- Drag the **Single-view explorer** angle slider to watch the source
  orbit the phantom and see the corresponding detector readout.
"""
from __future__ import annotations

import datetime
import io
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st


_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.streamlit_pipeline import (
    FBP_FILTERS,
    N0_CHOICES,
    PHANTOM_CHOICES,
    SPECTRUM_CHOICES,
    TV_CHOICES,
    _tv_choice_to_float,
    make_results_zip,
    run_reconstruction,
)


st.set_page_config(
    page_title="X-ray CT Reconstruction Demo",
    layout="wide",
)

st.title("X-ray CT Reconstruction Demo")
st.markdown(
    """
Interactive playground for **2-D fan-beam CT reconstruction**.
All algorithms come from the
[`xray-ct-recon`](https://github.com/) Stage 1-5 implementation
(FBP, OSEM, Beer-Lambert forward model, NIST µ tables); this app is
just a thin GUI on top.

Pick a phantom, a spectrum, an angle / dose budget, and a method, then
hit **Run reconstruction**. The four-panel result shows ground truth,
the simulated noisy sinogram, the reconstruction, and the residual.
"""
)

# ---------------------------------------------------------------------------
# Sidebar — parameter selection
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Acquisition")
    phantom_name = st.selectbox(
        "Phantom", PHANTOM_CHOICES, index=0,
        help=(
            "Mid-axial slices for Digimouse / VHP — these are cached "
            "on first selection (~30-60 s), then instant on subsequent runs."
        ),
    )
    spectrum_choice = st.selectbox(
        "X-ray spectrum", SPECTRUM_CHOICES, index=1,
        help=(
            "Mono = single energy. Poly = realistic tungsten / 2.5 mm Al "
            "spectrum at the chosen kVp; produces beam hardening on the "
            "label phantoms. VHP (mu-only) falls back to mono at the "
            "spectrum's mean energy."
        ),
    )
    n_views = st.slider("Projection angles (views)", 60, 720, 360, step=30)
    n0_choice = st.select_slider(
        "Photon dose N0 / detector pixel",
        options=N0_CHOICES, value="1e5 (standard)",
        help=(
            "Transmission Poisson noise level. 'noise-free' bypasses the "
            "noise step; lower N0 = more noise (and more FBP streaks)."
        ),
    )

    st.divider()
    st.header("Reconstruction")
    method = st.radio("Method", ["FBP", "OSEM"], horizontal=True)
    if method == "FBP":
        fbp_filter = st.selectbox(
            "Filter", FBP_FILTERS,
            index=FBP_FILTERS.index("hamming"),
        )
        osem_iterations = 12
        osem_subsets = 4
        osem_tv = 0.0
    else:
        fbp_filter = "hamming"
        osem_iterations = st.slider("Iterations", 1, 30, 12)
        osem_subsets = st.slider("Subsets", 1, 8, 4)
        tv_choice = st.select_slider(
            "TV regularisation strength",
            options=TV_CHOICES, value="0 (no TV)",
            help=(
                "0 = no spatial prior (sharpest, OSEM looks like its data "
                "term wants). Higher = stronger TV smoothing."
            ),
        )
        osem_tv = _tv_choice_to_float(tv_choice)

    st.divider()
    run_clicked = st.button(
        "Run reconstruction", type="primary", use_container_width=True,
    )

    st.divider()
    st.header("Single-view explorer")
    st.markdown(
        "Drag the slider live to rotate the source around the phantom and "
        "see the corresponding detector readout — plucked from the last "
        "sinogram (no extra forward projection). **Run reconstruction "
        "first.**"
    )
    explorer_angle = st.slider(
        "Source angle (degrees)", 0, 359, 0, key="explorer_angle",
    )

    st.divider()
    st.markdown("**Server control**")
    st.caption(
        "Click below to stop the Streamlit server. You can then "
        "safely close the browser tab."
    )
    if st.button("🛑 Shutdown server", type="secondary"):
        st.success("Server shutting down... close this tab.")
        import os, signal, time
        time.sleep(0.5)             # let the success banner render
        os.kill(os.getpid(), signal.SIGTERM)


# ---------------------------------------------------------------------------
# Helpers — rendered figures are cached as PNG bytes in session_state so
# that re-runs triggered by the explorer slider don't re-rasterise the
# (expensive) 4-panel main figure.
# ---------------------------------------------------------------------------

def _build_main_panel_png(result: dict) -> bytes:
    phantom = result["phantom"]
    sino = result["sinogram"]
    recon = result["recon"]
    residual = recon - phantom

    vmax = float(np.percentile(phantom, 99.5)) if phantom.max() > 0 else 1.0
    rlim = float(np.percentile(np.abs(residual), 99.5))
    if rlim == 0:
        rlim = 1e-3
    vy, vx = result["voxel_size_mm"]
    asp_img = vy / vx

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    im0 = axes[0].imshow(
        phantom, cmap="gray", origin="lower", aspect=asp_img,
        vmin=0.0, vmax=vmax,
    )
    axes[0].set_title("Ground truth\n(mu, 1/cm)")
    axes[0].axis("off")
    plt.colorbar(im0, ax=axes[0], fraction=0.045, pad=0.02)

    sino_lim = float(np.percentile(sino, 99.5))
    im1 = axes[1].imshow(
        sino, cmap="gray", origin="lower", aspect="auto",
        vmin=0.0, vmax=sino_lim,
    )
    axes[1].set_title(
        f"Sinogram (-ln I/I0)\n{sino.shape[0]} views x {sino.shape[1]} dets"
    )
    axes[1].set_xlabel("detector pixel")
    axes[1].set_ylabel("view")
    plt.colorbar(im1, ax=axes[1], fraction=0.045, pad=0.02)

    im2 = axes[2].imshow(
        recon, cmap="gray", origin="lower", aspect=asp_img,
        vmin=0.0, vmax=vmax,
    )
    axes[2].set_title(f"Reconstruction\n({result['method']})")
    axes[2].axis("off")
    plt.colorbar(im2, ax=axes[2], fraction=0.045, pad=0.02)

    im3 = axes[3].imshow(
        residual, cmap="RdBu_r", origin="lower", aspect=asp_img,
        vmin=-rlim, vmax=rlim,
    )
    axes[3].set_title(f"Residual (recon - GT)\nrange +-{rlim:.3f}")
    axes[3].axis("off")
    plt.colorbar(im3, ax=axes[3], fraction=0.045, pad=0.02)

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def _build_explorer_figure(result: dict, angle_deg: float):
    """Two-panel explorer figure: (left) phantom with rotating source +
    detector overlay, (right) detector readout at the chosen angle.

    Geometric SAD/SDD are rescaled to *display* radii so the source +
    detector + phantom all fit in one viewport (the real values are
    600 / 1000 mm — far larger than the phantom). Angular relationships
    and magnification ratio (1.67x) are preserved.
    """
    phantom = result["phantom"]
    sino = result["sinogram"]
    n_views = sino.shape[0]
    idx = int(round(angle_deg / 360.0 * n_views)) % n_views
    actual_angle = 360.0 * idx / n_views
    theta = np.radians(actual_angle)
    cos_t, sin_t = float(np.cos(theta)), float(np.sin(theta))

    Ny, Nx = phantom.shape
    vy, vx = result["voxel_size_mm"]
    half_y = 0.5 * Ny * vy
    half_x = 0.5 * Nx * vx
    extent = [-half_x, half_x, -half_y, half_y]
    phantom_radius_mm = max(half_y, half_x)
    # Display radii. Real SAD/SDD = 600/1000 → magnification 1.667; we
    # keep that ratio so the detector spans M x phantom_diameter.
    M = 1000.0 / 600.0
    src_dist = 1.6 * phantom_radius_mm
    det_dist = src_dist / M                 # ~0.96 * phantom_radius
    det_width = 2.4 * phantom_radius_mm
    n_rays_draw = 7

    # Source position. multi_angle_geometry convention:
    # source = (z=0, y=SAD*sin θ, x=SAD*cos θ). For 2-D plotting:
    # x_disp = cos θ, y_disp = sin θ direction (right at θ=0).
    src_x = src_dist * cos_t
    src_y = src_dist * sin_t
    # Detector centre on the opposite side.
    det_cx = -det_dist * cos_t
    det_cy = -det_dist * sin_t
    # Detector u-axis: u = (-sin θ, cos θ) in (x, y) so column offsets
    # sweep tangentially in the plane.
    ux, uy = -sin_t, cos_t
    u_pos = np.linspace(-det_width / 2.0, det_width / 2.0, n_rays_draw)
    det_xs = det_cx + u_pos * ux
    det_ys = det_cy + u_pos * uy

    vmax = float(np.percentile(phantom, 99.5)) if phantom.max() > 0 else 1.0

    # figsize (11, 4.4) at dpi 100 keeps the explorer rasterisation
    # comfortably under 200 ms per slider tick on RTX-class CPUs;
    # going larger pushes the per-tick savefig past the perceptual
    # responsiveness threshold.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    # Left: phantom + source / detector / rays overlay.
    ax = axes[0]
    ax.imshow(
        phantom, cmap="gray", origin="lower", extent=extent,
        vmin=0.0, vmax=vmax, interpolation="nearest",
    )
    # Rays first so the source / detector markers draw on top.
    for dx, dy in zip(det_xs, det_ys):
        ax.plot([src_x, dx], [src_y, dy], color="#ff9933",
                 lw=0.7, alpha=0.65)
    # Detector as a thick line between its two ends.
    det_end1_x = det_cx + (det_width / 2.0) * ux
    det_end1_y = det_cy + (det_width / 2.0) * uy
    det_end2_x = det_cx - (det_width / 2.0) * ux
    det_end2_y = det_cy - (det_width / 2.0) * uy
    ax.plot([det_end1_x, det_end2_x], [det_end1_y, det_end2_y],
             color="#22cc22", lw=3.0, solid_capstyle="round",
             label="detector")
    # Source as a red star.
    ax.plot([src_x], [src_y], marker="*", markersize=20,
             color="#ee2222", markeredgecolor="white",
             markeredgewidth=1.2, linestyle="None", label="source")
    # Iso-centre cross.
    ax.plot([0], [0], marker="+", markersize=10, color="#cccccc",
             markeredgewidth=1.5, linestyle="None")

    view_extent = 1.15 * src_dist
    ax.set_xlim(-view_extent, view_extent)
    ax.set_ylim(-view_extent, view_extent)
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(
        f"Source at {actual_angle:.1f}° (view {idx}/{n_views})\n"
        f"red star = source, green bar = detector, orange = rays"
    )

    # Right: 1-D detector readout for this view.
    row = sino[idx]
    ax2 = axes[1]
    ax2.plot(row, color="C0", lw=1.2)
    ax2.axhline(0, color="k", lw=0.4, alpha=0.4)
    ax2.set_xlabel("detector pixel")
    ax2.set_ylabel("line integral (-ln I/I0)")
    ax2.set_title(
        f"Detector readout (row {idx})\n"
        f"= one slice of the {n_views}-view sinogram"
    )
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, len(row) - 1)

    plt.tight_layout()
    return fig, actual_angle, idx


# ---------------------------------------------------------------------------
# Run-reconstruction trigger — re-build cached PNG + zip
# ---------------------------------------------------------------------------

if run_clicked:
    spinner_msg = (
        f"Reconstructing **{phantom_name}** with **{method}** "
        f"({n_views} views, {n0_choice})…"
    )
    with st.spinner(spinner_msg):
        try:
            result = run_reconstruction(
                phantom_name=phantom_name,
                spectrum_choice=spectrum_choice,
                n_views=n_views,
                n0_choice=n0_choice,
                method=method,
                fbp_filter=fbp_filter,
                osem_iterations=osem_iterations,
                osem_subsets=osem_subsets,
                osem_tv=osem_tv,
            )
        except FileNotFoundError as e:
            st.error(
                "Phantom data missing — Digimouse / VHP atlases are not "
                "shipped with the repo; see ``data/*/README.md`` to "
                f"obtain them.\n\nUnderlying error: {e}"
            )
            st.stop()
        # Cache the main panel PNG so explorer slider re-runs don't pay
        # for a matplotlib rasterisation each tick.
        st.session_state["main_panel_png"] = _build_main_panel_png(result)
        # Pre-build the download zip once per run.
        st.session_state["zip_bytes"] = make_results_zip(result)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        phantom_short = result["phantom_name"]
        st.session_state["zip_name"] = (
            f"ct_recon_{phantom_short}_{method}_{ts}.zip"
        )
    st.session_state["last_result"] = result


# ---------------------------------------------------------------------------
# Main panel — always reads from session_state
# ---------------------------------------------------------------------------

result = st.session_state.get("last_result")
if result is None:
    st.info(
        "← Choose acquisition and reconstruction parameters in the sidebar, "
        "then click **Run reconstruction**."
    )
else:
    # Display cached PNG (cheap on slider re-runs).
    main_png = st.session_state.get("main_panel_png")
    if main_png is not None:
        st.image(main_png, use_container_width=True)

    # Metrics + summary.
    m = result["metrics"]
    cols = st.columns(3)
    cols[0].metric("PSNR (dB)", f"{m['psnr_db']:.2f}")
    cols[1].metric("SSIM", f"{m['ssim']:.3f}")
    cols[2].metric("Recon time (s)", f"{m['elapsed_s']:.2f}")

    summary_bits = [
        f"**phantom**: {result['phantom_name']}",
        f"**spectrum**: {result['spectrum_choice']} "
        f"(effective E = {result['effective_energy_keV']:.1f} keV)",
        f"**views**: {result['n_views']}",
        f"**dose**: {result['n0_choice']}",
        f"**method**: {result['method']}",
    ]
    if result["method"] == "FBP":
        summary_bits.append(f"**filter**: {result['fbp_filter']}")
    else:
        summary_bits.append(
            f"**OSEM**: {result['osem_iterations']} iter, "
            f"{result['osem_subsets']} subsets, "
            f"TV = {result['osem_tv']}"
        )
    st.caption(" | ".join(summary_bits))

    # ----- Download section --------------------------------------------------
    st.divider()
    st.subheader("Download results")
    zip_bytes = st.session_state.get("zip_bytes")
    zip_name = st.session_state.get("zip_name", "ct_recon_results.zip")
    if zip_bytes is not None:
        dl_cols = st.columns([2, 1])
        dl_cols[0].markdown(
            f"**Bundle** — phantom + sinogram + reconstruction + "
            f"residual (.npy), reconstruction_display.png, metadata.json, "
            f"README.txt. **{len(zip_bytes) / 1024:.0f} KB**."
        )
        dl_cols[1].download_button(
            label="Download .zip",
            data=zip_bytes,
            file_name=zip_name,
            mime="application/zip",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Single-view explorer — re-renders on every slider tick (no button)
# ---------------------------------------------------------------------------

if result is not None:
    st.divider()
    st.subheader("Single-view explorer")
    explorer_fig, actual_angle, idx = _build_explorer_figure(result, explorer_angle)
    st.pyplot(explorer_fig)
    plt.close(explorer_fig)
    st.caption(
        f"Slider request: {explorer_angle}° -> nearest sinogram row "
        f"{idx}/{result['sinogram'].shape[0]} (true angle "
        f"{actual_angle:.1f}°). Geometry overlay is schematic — source "
        f"and detector distances are scaled so all three fit one viewport; "
        f"the angular relationships and the 1.67x magnification ratio match "
        f"the physical 600 / 1000 mm SAD / SDD."
    )
