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
"""
from __future__ import annotations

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
        "Drag the slider and re-render to see what each X-ray "
        "projection looks like from different source angles — this is "
        "what the detector records before reconstruction. The view is "
        "plucked from the last computed sinogram (no extra forward "
        "projection), so **Run reconstruction first**."
    )
    explorer_angle = st.slider(
        "Source angle (degrees)", 0, 359, 0, key="explorer_angle",
    )
    explorer_clicked = st.button(
        "Render this view", use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Main panel — display latest run from session_state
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
    st.session_state["last_result"] = result

result = st.session_state.get("last_result")
if result is None:
    st.info(
        "← Choose acquisition and reconstruction parameters in the sidebar, "
        "then click **Run reconstruction**."
    )
else:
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
    st.pyplot(fig)
    plt.close(fig)

    # Metrics + run summary.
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


# ---------------------------------------------------------------------------
# Single-view explorer (sidebar slider + this section)
# ---------------------------------------------------------------------------

if explorer_clicked:
    if result is None:
        st.warning(
            "Run a reconstruction first — angle exploration plucks "
            "from the last sinogram."
        )
    else:
        sino = result["sinogram"]
        n_views = sino.shape[0]
        # Geometry uses angles_rad = linspace(0, 2pi, n_views,
        # endpoint=False), so angle_deg = 360 * idx / n_views.
        idx = int(round(explorer_angle / 360.0 * n_views)) % n_views
        actual_angle = 360.0 * idx / n_views
        st.session_state["explorer_result"] = {
            "phantom": result["phantom"],
            "sinogram": sino,
            "row_idx": idx,
            "angle_deg": actual_angle,
            "voxel_size_mm": result["voxel_size_mm"],
            "phantom_name": result["phantom_name"],
            "n_views": n_views,
        }

exp = st.session_state.get("explorer_result")
if exp is not None:
    st.divider()
    st.subheader(
        f"Single-view explorer — source angle "
        f"{exp['angle_deg']:.1f}° (sinogram row {exp['row_idx']} / "
        f"{exp['n_views']})"
    )
    sino_exp = exp["sinogram"]
    row = sino_exp[exp["row_idx"]]
    vy, vx = exp["voxel_size_mm"]
    asp_img = vy / vx
    phantom_exp = exp["phantom"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].imshow(
        phantom_exp, cmap="gray", origin="lower", aspect=asp_img,
        vmin=0.0,
        vmax=float(np.percentile(phantom_exp, 99.5)) or 1.0,
    )
    axes[0].set_title(f"Phantom (reference)\n{exp['phantom_name']}")
    axes[0].axis("off")

    axes[1].plot(row, color="C0", lw=1.2)
    axes[1].axhline(0, color="k", lw=0.4, alpha=0.4)
    axes[1].set_xlabel("detector pixel")
    axes[1].set_ylabel("line integral (-ln I/I0)")
    axes[1].set_title(
        f"Detector readout at {exp['angle_deg']:.1f}°\n"
        f"(one row of the {exp['n_views']}-view sinogram)"
    )
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
