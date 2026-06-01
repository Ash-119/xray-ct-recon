# xray-ct-recon

> *A from-scratch implementation of analytical and iterative X-ray CT
> reconstruction — 2-D fan-beam FBP, 3-D cone-beam FDK, and OSEM —
> validated on synthetic phantoms and demonstrated on a real human CT
> series. Includes a Streamlit interactive demo and DICOM export.*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests: 106 passing](https://img.shields.io/badge/tests-106%20passing-brightgreen.svg)](#tests)

---

## Overview

This repository implements the **inverse** half of X-ray CT — taking a
sinogram of line integrals and recovering the underlying linear
attenuation map. Three reconstruction families are covered end to end:

- **Filtered Back-Projection (FBP)** — 2-D fan-beam, hand-rolled ramp
  filter (Ram-Lak / Hann / Hamming / Shepp-Logan / cosine), fan-to-
  parallel rebinning, weighted back projection.
- **Feldkamp-Davis-Kress (FDK)** — 3-D circular cone-beam, with
  cosine-pre-weight, in-fan ramp filter, and the (SAD/s)² distance-
  weighted back projection. The classical cone-beam artefact is
  characterised quantitatively on a Digimouse atlas at clinical
  cone-angle.
- **OSEM** — transmission iterative reconstruction in line-integral
  space (Recipe A of `reference_for_xray_ct.md` §3): OS-SART updates
  with optional Poisson-count weighting and isotropic TV regularisation.
  Both 2-D and 3-D variants are provided. The 3-D variant carries a
  grazing-ray clamp to prevent divergence on clinical cone-beam
  geometries.

The forward physics (Beer-Lambert line integration, polychromatic
spectra, Poisson quantum noise, NIST attenuation tables) is delegated
to the sibling project `xray-projection-sim` and re-exposed through
`src/sinogram.py` so the same primitives drive every test sinogram in
this repo.

Phantoms covered:

- Shepp-Logan 2-D / 3-D
- Derenzo resolution test
- Stepped cylinder (Beer-Lambert validation)
- USC Digimouse murine atlas (full 3-D, 0.1 mm voxel)
- Visible Human Project adult thorax (series `779e7a2a`, 285-slice
  full-body CT, segmented to the lung-band slab for cone-beam recon
  and to the whole cleaned envelope for digitally reconstructed
  radiographs)

What this repo deliberately does **not** cover:

- Helical / spiral CT — circular cone-beam only.
- Photon-counting / spectral CT.
- Iterative metal-artefact reduction, beam-hardening correction in the
  reconstruction loop. Beam hardening is *modelled in the forward
  pass*; corrections are future work.
- Full PACS / DIMSE integration. The DICOM export is a minimum-viable
  CT Image Storage IOD readable by 3D Slicer, RadiAnt, Horos, OHIF.

---

## Reconstruction methods

### Filtered Back-Projection (FBP, 2-D fan-beam)

Fan-beam sinograms are rebinned to a parallel-beam grid
(γ-sign convention checked by `test_fbp_2d.py::test_direction`), each
parallel projection is convolved with a ramp filter at the
**iso-plane equivalent pitch** (`pitch_det × SAD/SDD`, a subtle but
catastrophic-if-wrong factor), and the result is back-projected onto
the image grid with a (SAD / source-to-voxel) weight.

Step-by-step visualisation (sinogram → cosine-weight → filtered →
recon) and a filter comparison are in
[`notebooks/02_fbp_2d_demo.ipynb`](notebooks/02_fbp_2d_demo.ipynb):

![FBP step-by-step](results/figures/02_fbp_step_by_step.png)

### Feldkamp-Davis-Kress (FDK, 3-D cone-beam)

Each detector row is treated as a slightly tilted fan-beam scan. Three
steps: (1) cosine pre-weight `w(u,v) = SDD/√(SDD² + u² + v²)`,
(2) ramp filter along the fan direction only, (3) inverse-square back
projection. The mid-plane FDK recon matches a 2-D FBP of the same
slice to within ≈1 % relative RMS — an end-to-end regression that
caught a 33 % filter-pitch bug during development.

Geometry can be hand-picked or auto-configured by
`src.scan_config.suggest_cone_beam_geometry`, which sizes detector,
pitch, and view count from the volume's projected silhouette,
Nyquist (`n_views ≥ ⌈π/2 × n_cols⌉`), and a chosen scanner class
(`preclinical` ≈ desktop CBCT, `clinical` ≈ human helical CT).

The classical cone-beam attenuation off-mid-plane is quantified on
the full Digimouse atlas:

![Digimouse FDK tri-planar](results/figures/03_digimouse_fdk_triplanar.png)
![Digimouse FDK axial profile](results/figures/03_digimouse_cone_profile.png)

### Ordered Subset Expectation Maximisation (OSEM, iterative)

Transmission OSEM operates in the *line-integral* domain
`p = -ln(I/I0)`, *not* the emission ML-EM domain — this matters
because emission ML-EM's product / count-of-LOR form does not extend
directly to transmission CT. The implementation here follows the
**Recipe A** of `reference_for_xray_ct.md` §3: after fan-to-parallel
rebinning, apply OS-SART updates per subset of parallel views,

`μ ← μ + relaxation · (Aᵀₛ Wₛ rₛ) / (Aᵀₛ Wₛ 1 + ε)`

with `rₛ = pₛ − Aₛ μ`, `Aᵀ` the parallel back-projector (no ramp),
and `Wₛ = diag(exp(−pₛ))` ≈ N/N₀ photon-count weights when
`weighted=True`. Optional isotropic TV with proximal soft thresholding
between iterations.

The 3-D variant inherits the same scheme over cone-beam geometry. A
grazing-ray fix (`ray_lengths.clamp_(min=0.1 cm)` in `osem_3d`)
prevents divergence on clinical-FOV CBCT, where edge detector rays
barely intersect the volume and the un-clamped row normalisation
divides by ~10⁻⁵ cm path lengths — see
[`tests/test_osem.py::test_osem_3d_grazing_ray_no_divergence`](tests/test_osem.py)
for the regression.

OSEM and FBP at matched dose on Shepp-Logan:

![OSEM vs FBP, low dose](results/figures/04_fbp_vs_osem_noisy.png)
![OSEM iteration sweep](results/figures/04_osem_iterations.png)
![OSEM TV sweep](results/figures/04_osem_tv_compare.png)

---

## Phantoms

| Phantom | Modality | Source | Used in |
|---|---|---|---|
| Shepp-Logan 2-D / 3-D | analytic ellipses | Shepp & Logan 1974 | every notebook |
| Derenzo | resolution rods | hand-coded | nb 04, app |
| Stepped cylinder | Beer-Lambert | hand-coded | nb 01 |
| Digimouse | mouse atlas | USC Biomedical Imaging Group, Dogdas et al. 2007 | nb 03, 05, app |
| VHP thorax (`779e7a2a`) | adult human CT, 945 mm | NLM Visible Human Project (M, normal pre-mortem), NCI Imaging Data Commons DICOM version | nb 06, app |

The VHP series is loaded from `data/vhp/779e7a2a/` (217 MB of DICOM,
not committed). `src/vhp_loader.py` parses the 39-series ZIP, picks the
largest PixelSpacing group (285 axial slices, 0.898 mm in-plane, 3 mm
nominal axial pitch resampled), converts HU to µ at the requested
energy, and runs a 3-D connected-component clean-up to remove the CT
table and head holder while preserving the patient envelope. The
auto-segmented thorax slab covers approximately the lung-apex to
diaphragm range (~85 axial slices).

---

## Reconstruction quality benchmark

[`notebooks/05_recon_quality.ipynb`](notebooks/05_recon_quality.ipynb)
sweeps three phantoms × three dose levels × two reconstruction methods,
recording PSNR / SSIM / CNR / runtime. The full table is at
[`results/figures/05_quality_table.csv`](results/figures/05_quality_table.csv);
key numbers below:

| Phantom | Dose | Method | PSNR (dB) | SSIM | Recon time (s) |
|---|---|---|---:|---:|---:|
| Shepp-Logan | noise-free | FBP  | **22.83** | 0.558 | 0.06 |
| Shepp-Logan | noise-free | OSEM | 22.08 | **0.857** | 0.55 |
| Shepp-Logan | N₀=10⁵ | FBP | 22.81 | 0.537 | 0.01 |
| Shepp-Logan | N₀=10⁵ | OSEM | **25.60** | **0.950** | 0.45 |
| Shepp-Logan | N₀=10³ | FBP | 20.80 | 0.196 | 0.01 |
| Shepp-Logan | N₀=10³ | OSEM | **25.27** | **0.871** | 0.46 |
| Derenzo | noise-free | FBP  | **19.98** | 0.578 | 0.02 |
| Derenzo | noise-free | OSEM | 19.16 | **0.624** | 0.49 |
| Derenzo | N₀=10³ | FBP  | 18.33 | 0.385 | 0.01 |
| Derenzo | N₀=10³ | OSEM | **18.87** | **0.642** | 0.45 |
| Digimouse | N₀=10⁵ | FBP  | **27.16** | 0.689 | 0.01 |
| Digimouse | N₀=10⁵ | OSEM | 26.01 | **0.888** | 0.32 |
| Digimouse | N₀=10³ | FBP  | 22.19 | 0.249 | 0.01 |
| Digimouse | N₀=10³ | OSEM | **24.90** | **0.735** | 0.32 |

Honest readings:

- **At noise-free or clinically standard dose, FBP is competitive with
  OSEM in PSNR** — there is no noise to suppress, so the data-fidelity
  term has nothing to do. OSEM still wins on SSIM because of its
  non-negativity prior + edge-aware ringing absence.
- **At low dose (N₀ = 10³ photons / pixel) OSEM clearly wins both**
  metrics on the smooth phantoms (Shepp-Logan, Digimouse). The
  data-weighting term downweights low-count rays and the resulting
  estimate is markedly cleaner than the streak-amplified FBP image.
- **Derenzo (high-contrast bone rods) is the hardest case for OSEM**:
  the weighted-LSQR update biases against the bone peaks (max µ ≈ 1)
  so the absolute PSNR gain over FBP is small (~0.5 dB), but the SSIM
  gain is large (+0.26) — visually the OSEM image is clearly cleaner.

Per-method low-dose comparison:

![Low-dose FBP vs OSEM](results/figures/05_low_dose_fbp_vs_osem.png)

Three-way phantom × dose Digimouse sweep:

![Digimouse three-way](results/figures/05_digimouse_three_way.png)

---

## Visible Human Project demonstration

[`notebooks/06_vhp_demo.ipynb`](notebooks/06_vhp_demo.ipynb) puts the
toolchain to work on a real human CT series. Two complementary uses of
the same Beer-Lambert + multi-angle-geometry stack:

**Thorax cone-beam reconstruction** at clinical CBCT geometry
(SAD = 600 mm, SDD = 1000 mm, 360 views, 2-D fan-beam slice-by-slice
for low-dose comparison and 3-D cone-beam for the slab). 4×3 figure
shows ground-truth slab / FDK clean (PSNR 25.6 dB) / FDK at
N₀ = 10⁴ (PSNR 21.4 dB) / OSEM 12 iter at N₀ = 10⁴ (PSNR 28.8 dB,
SSIM 0.81) along the rows and axial / coronal / sagittal slices along
the columns:

![VHP thorax reconstruction](results/figures/06_vhp_thorax_recon.png)

**Full-body DRRs.** A DRR is the forward half of CT — one source
position, one detector exposure, one 2-D image that looks like a
clinical X-ray film. Unlike CT reconstruction, DRR has no orbit and
no axial-truncation constraint, so the *entire* 945-mm VHP cleaned
volume (clavicle to upper thigh) maps to a single image. Polychromatic
80 kVp DRR is rendered via bilinear water-bone basis decomposition
(see `src/drr.py`):

![VHP AP + Lateral DRR](results/figures/06_vhp_full_body_drr.png)

Eight-angle DRR montage covering half an orbit — the angular content a
real CBCT scan would collect:

![VHP eight-angle DRR](results/figures/06_vhp_drr_multi_angle.png)

---

## Interactive demo (Streamlit)

`app.py` exposes the full forward + inverse stack as a Streamlit GUI:
pick one of five 2-D phantoms (Shepp-Logan, Derenzo, uniform disk,
Digimouse mid-slice, VHP thorax mid-slice), pick a spectrum (mono /
poly), a view count, and a photon dose, then choose FBP or OSEM with
filter / iteration / TV parameters and hit *Run reconstruction*.

```bash
pip install -r requirements.txt
streamlit run app.py
# or on Windows, double-click run_ct_app.bat
```

Features:

- Live angle-explorer slider with a rotating-source visualisation
  (red star = source, green bar = detector, orange rays = sample
  ray paths through the phantom) plus the corresponding 1-D detector
  readout extracted from the cached sinogram. No extra forward
  projection — sub-200 ms median tick.
- Single-click results bundle: download a 9-file zip containing
  `phantom.npy`, `sinogram.npy`, `reconstruction.npy`, `residual.npy`,
  `phantom.dcm`, `reconstruction.dcm`, `reconstruction_display.png`,
  `metadata.json`, `README.txt`. The two DCMs are valid CT Image
  Storage IOD files (HU-rescaled, shared StudyInstanceUID, separate
  series) and open directly in 3D Slicer / RadiAnt / Horos / OHIF.
- In-sidebar shutdown button (sends SIGTERM to the Streamlit process)
  so the user can stop the server cleanly without going back to the
  terminal.

The first VHP / Digimouse selection takes ~30-60 seconds because the
2-D mid-slice is parsed from DICOM / ANALYZE and cached to
`results/intermediate/*.npz`. Subsequent loads are instant.

---

## Installation

### Prerequisites

- Python 3.10 or newer
- A working `pip` installation
- (Optional) NVIDIA GPU with CUDA-capable PyTorch wheel for the
  PyTorch backend. The CPU path runs everything correctly but is
  slow on the 3-D paths.

### Setup

```bash
git clone https://github.com/Ash-119/xray-ct-recon.git
cd xray-ct-recon

# (Recommended) virtual environment
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

For GPU acceleration, install the PyTorch wheel matching your CUDA
driver — see the sibling project [`xray-projection-sim`'s GPU setup
section](../xray-projection-sim/README.md#gpu-setup-optional) for the
exact incantation per CUDA version. PyPI's default `pip install torch`
is CPU-only.

### Optional datasets

The Digimouse atlas and the VHP DICOM series are **not** redistributed
because of their licences. Both are needed only if you want to run the
real-data notebooks / app phantoms; the synthetic-phantom paths work
without them.

- **Digimouse**: download from the
  [USC Biomedical Imaging Group](https://neuroimage.usc.edu/neuro/Digimouse)
  and place `atlas_380x992x208.{hdr,img}` under `data/digimouse/`.
- **VHP series 779e7a2a**: see the download script in
  `scripts/` for retrieving the 39-series ZIP from NCI Imaging Data
  Commons and extracting only series `779e7a2a`. Place the 417
  `.dcm` files under `data/vhp/779e7a2a/`.

Both data folders are gitignored.

### Tests

```bash
pytest
```

Runs **106 tests** across the geometry kernels, FBP / FDK / OSEM, the
sinogram pipeline, scan-config heuristics, VHP loader, DRR module, the
DICOM exporter, and the Streamlit pipeline. Tests that require the
Digimouse atlas or the VHP series are auto-skipped when the data is
absent, so a clean clone passes without any optional download.

---

## Repository structure

```
xray-ct-recon/
├── README.md                          # this file
├── LICENSE                            # MIT
├── requirements.txt
├── app.py                             # Streamlit demo entry point
├── run_ct_app.bat                     # Windows launcher (double-click)
├── data/
│   ├── digimouse/                     # atlas .hdr/.img — user must provide
│   └── vhp/779e7a2a/                  # DICOM series — user must provide
├── src/
│   ├── mu_lookup.py                   # NIST attenuation tables (forwarded)
│   ├── phantom.py                     # SL / Derenzo / cylinder / Digimouse
│   ├── spectrum.py                    # tungsten 80 / 100 / 120 kVp
│   ├── noise.py                       # Poisson + scatter primitives
│   ├── physics.py                     # Beer-Lambert single-energy
│   ├── geometry.py                    # parallel / point-source + ray-cast
│   ├── multi_angle_geometry.py        # 2-D fan-beam + 3-D cone-beam orbits
│   ├── sinogram.py                    # forward proj + spectrum + noise
│   ├── scan_config.py                 # auto cone-beam geometry suggestion
│   ├── fbp_2d.py                      # 2-D fan-beam FBP
│   ├── fdk_3d.py                      # 3-D cone-beam FDK
│   ├── osem.py                        # 2-D and 3-D OSEM
│   ├── metrics.py                     # PSNR / SSIM / CNR / FWHM
│   ├── vhp_loader.py                  # VHP DICOM → mu volume + cleanup
│   ├── drr.py                         # full-body DRR (forward only)
│   ├── dicom_export.py                # 2-D mu → CT IOD DICOM
│   └── streamlit_pipeline.py          # app backend glue
├── tests/                             # 106 pytest tests
├── notebooks/                         # 01..06 stage-by-stage walkthrough
├── scripts/                           # NIST fetcher, benchmarks, smoke tests
└── results/
    ├── figures/                       # 02_..06_ committed PNGs
    └── intermediate/                  # .npy caches (gitignored)
```

| Notebook | Topic |
|---|---|
| `01_multi_angle_projection.ipynb` | 2-D / 3-D multi-angle forward projection geometry |
| `02_fbp_2d_demo.ipynb` | FBP step-by-step + filter comparison |
| `03_fdk_3d_demo.ipynb` | Cone-beam FDK + cone-artefact characterisation |
| `04_osem_iterative.ipynb` | Transmission OSEM + iteration / TV sweeps |
| `05_recon_quality.ipynb` | PSNR / SSIM / CNR benchmark (table above) |
| `06_vhp_demo.ipynb` | VHP thorax recon + full-body DRR |

---

## Limitations and simplifying assumptions

The toolchain is designed for **physics clarity and reproducibility**,
not clinical deployment. Concrete simplifications:

**Geometry**
- Single-revolution circular cone-beam only. No helical / spiral, no
  offset / wobble, no per-view jitter, no thermal drift. The detector
  is flat with square pixels and normal-incidence onto the source.
- The VHP demo reconstructs only the **thorax slab** (~85 slices) from
  the 285-slice series, not the full 945 mm volume. This is a coverage
  decision driven by the FDK cone-beam dropoff at the body extremes
  for a single circular orbit (Tuy completeness); the same volume in a
  helical scan would not face this limitation. The full-body DRR is
  not affected and uses the entire cleaned envelope.

**Detector**
- No MTF, no scintillator blur, no electronic readout noise, no
  detector quantum efficiency model. `N₀` is treated as the effective
  absorbed-photon count per pixel.

**Spectrum and scatter**
- Polychromatic spectra are generated from a Kramers + Al filter +
  tungsten K-line model (not a calibrated TASMICS / IPEM catalogue) —
  good for relative comparisons, not dosimetry. Scatter is a Boone-
  style Gaussian smoothing of the absorbed fraction; it captures
  spatial blur but does not track the energy redistribution of
  Compton-scattered photons.

**Reconstruction**
- No iterative beam-hardening correction, no metal-artefact reduction.
  The forward model does include beam hardening, so polychromatic
  recons exhibit the classical cupping; correction is future work.
- OSEM uses ordered subsets but does not optimise the per-subset
  ordering scheme (interleaved bit-reversal) for ill-conditioned
  geometries.

**Interactive app**
- The Streamlit app operates on 2-D mid-slices for interactivity.
  3-D recons (the VHP thorax slab and Digimouse cone-beam paths) run
  as batch scripts / notebooks, not in the app.
- The DICOM export is a **single-slice** CT Image Storage IOD. A
  multi-slice volume export (consistent SeriesInstanceUID and
  SliceLocation per slice) is future work.
- The polychromatic path on the VHP mu-only phantom falls back to
  monochromatic projection at the spectrum's mean energy, because we
  do not have per-voxel material labels for that volume. Label-based
  phantoms use the real per-bin Beer-Lambert sum.

---

## Phantom-specific notes

**VHP series 779e7a2a.** The series ships 39 sub-reconstructions; the
loader picks the largest-PixelSpacing group (285 axial slices, 0.898 mm
in-plane, ~3 mm axial). The patient cleanup uses a 3-D connected-
component pass + hole fill at a 0.08 1/cm µ threshold to drop the CT
table and head holder while keeping the patient envelope. Coverage is
clavicle to upper thigh; no head, no lower legs (a property of the
original acquisition, not of the cleanup). The auto-detected thorax
slab (~85 slices) is the region where lung-band voxels are densest.

**Digimouse.** Long axis is stored along `y`, so cone-beam scans pass
`rotation_axis='y'`. The atlas's "skin" label (1) covers both the skin
surface and any unsegmented soft tissue interior; assigning
`soft_tissue` to label 1 is consistent with the upstream convention.
ICRU-44 lung density (1.05 g/cm³) is tissue density, not the inflated
organ — `phantom.digimouse_inflated_lung_mu_map` applies a 0.26/1.05
correction so cone-beam recons of the chest look correct.

---

## Development process and AI collaboration

This project was developed in close collaboration with
**Claude Code** (Anthropic's AI coding assistant). Roles split as
follows.

The author's contributions:

- **Project design**: stage boundaries (Stage 0..6.5), API surfaces,
  validation strategy, acceptance criteria per stage.
- **Algorithmic decisions**: choice of reconstruction recipe
  (line-integral OS-SART weighted LS vs ML-EM), regularisation
  (isotropic TV with proximal soft thresholding), grazing-ray clamp,
  fan-to-parallel rebinning grid, FDK filter pitch convention.
- **Verification**: mid-plane FDK vs 2-D FBP equality (caught a 33 %
  filter-pitch bug), OSEM grazing-ray divergence diagnosis on VHP
  cone-beam (caught the µ-blowup to 10³ × phantom at iter 12), VHP
  cleanup µ-threshold tuning (caught the bed-removal trap at
  thresholds below 0.07), DICOM round-trip HU rescaling sanity.
- **Documentation**: this README, the stage-by-stage notebook
  narratives, the limitation enumeration, the reference list.

Claude Code's contributions:

- **Implementation**: generating code under specified API design,
  module structure, and physics requirements.
- **Testing**: writing the 106 unit tests, identifying edge cases
  (γ-sign in fan-parallel rebinning, grazing-ray divergence on
  clinical-FOV CBCT, FBP edge-negative survival through HU rescale).
- **Debugging assistance**: tracking down implementation bugs
  (filter-pitch, DRR display orientation, VHP loader axis flip
  required for radiological display convention).

All design decisions, physics validation, and final acceptance
criteria were made by the author. Claude Code did not make autonomous
technical decisions beyond what was specified per stage. Every stage
gate (Stage 0 environment / Stage 1 forward / Stage 2 FBP / Stage 3
FDK / Stage 4 OSEM / Stage 5 quality benchmark / Stage 6 VHP +
Streamlit) was explicitly validated against analytical solutions,
published references, or regression tests before being committed.

---

## References

- **Feldkamp, Davis, Kress** (1984), *Practical cone-beam algorithm*,
  JOSA A 1(6):612-619.
- **Kak & Slaney** (1988), *Principles of Computerized Tomographic
  Imaging*, IEEE Press / SIAM (in print + open access).
- **Hudson & Larkin** (1994), *Accelerated image reconstruction using
  ordered subsets of projection data*, IEEE Trans. Med. Imag.
  13(4):601-609.
- **Shepp & Logan** (1974), *The Fourier reconstruction of a head
  section*, IEEE Trans. Nucl. Sci. 21(3):21-43.
- **Buzug** (2008), *Computed Tomography: From Photon Statistics to
  Modern Cone-Beam CT*, Springer.
- **Andersen & Kak** (1984), *Simultaneous Algebraic Reconstruction
  Technique (SART): A superior implementation of the ART algorithm*,
  Ultrasonic Imaging 6(1):81-94.
- **Boone & Seibert** (1986), *An accurate method for computer-
  generating tungsten anode x-ray spectra from 30 to 140 kV*,
  Med. Phys. 13.
- **Dogdas et al.** (2007), *Digimouse: a 3-D whole-body mouse atlas
  from CT and cryosection data*, Phys. Med. Biol. 52(3):577-587. USC
  Biomedical Imaging Group.
- **NIST XCOM**: Berger et al., *XCOM: Photon Cross Sections
  Database*, NIST Standard Reference Database 8 (XGAM),
  [https://physics.nist.gov/PhysRefData/XrayMassCoef/](https://physics.nist.gov/PhysRefData/XrayMassCoef/).
- **ICRU Report 44** (1989), *Tissue Substitutes in Radiation
  Dosimetry and Measurement*.
- **NLM Visible Human Project**, U.S. National Library of Medicine,
  [https://www.nlm.nih.gov/research/visible/visible_human.html](https://www.nlm.nih.gov/research/visible/visible_human.html).
- **NCI Imaging Data Commons**, DICOM redistribution of the VHP CT
  series used here ([https://imaging.datacommons.cancer.gov](https://imaging.datacommons.cancer.gov)).
- **3D Slicer** (Fedorov et al. 2012, *Magn Reson Imaging*
  30(9):1323-41) — DICOM viewer used to verify the exporter output.

---

## License

[MIT](LICENSE). Third-party data (Digimouse atlas, VHP DICOM series)
retain their own licences — see the respective source pages.

---

## Author

**Ash Hsu** — MS student, Medical Imaging.
