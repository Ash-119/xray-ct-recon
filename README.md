# X-ray CT / CBCT Reconstruction

> *A from-scratch implementation of analytical and iterative X-ray
> reconstruction — 2D fan-beam FBP, 3D cone-beam FDK, and OSEM — with
> end-to-end physics validation on synthetic and real CT volumes.*

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

---

## Status

Work in progress. See `notebooks/` for a stage-by-stage walkthrough; this
README will be filled in fully when the implementation reaches the
benchmark stage.

## Interactive demo

```bash
pip install -r requirements.txt
streamlit run app.py
```

Pick a phantom (Shepp-Logan, Derenzo, Digimouse mid-slice, VHP thorax
mid-slice, or a uniform disk), an X-ray spectrum (mono or
polychromatic), a view count, and a photon-dose level, then choose
FBP or OSEM. See `src/streamlit_pipeline.py` for the backend glue and
`tests/test_streamlit_pipeline.py` for the regression coverage. On
first launch with Digimouse or VHP the 2-D mid-slice is parsed and
cached to `results/intermediate/*.npz` (~30-60 s); subsequent loads
are instant.

## Algorithms (planned)

- **2D fan-beam FBP** with a hand-rolled Ram-Lak filter
- **3D cone-beam FDK** (Feldkamp-Davis-Kress)
- **OSEM** iterative reconstruction for transmission CT, with optional TV
  regularisation
- **Quality metrics**: PSNR, SSIM, CNR, FWHM

## Phantoms supported

Shepp-Logan 2D/3D, Derenzo (resolution test), Digimouse atlas, Visible
Human Project CT.

## Sinogram-generation benchmark (Stage 1)

CPU vs GPU forward-projection times on RTX 5070 Ti (cu128, PyTorch
2.11) for the fan-beam and cone-beam geometries built in Stage 1.

| Workload                                          | CPU [ms]  | GPU [ms] | Speedup | Notes |
|---------------------------------------------------|----------:|---------:|--------:|-------|
| Shepp-Logan 2-D fan-beam (256×256, 360 views)     |    37 498 |    111   | **339×** | Compute-bound; standard FBP regime |
| Digimouse 2-D mid-slice (downsample=2, 360 views) |    41 482 |  9 931   | 4.2× | Fine voxels (0.2 mm) → default step\_mm = 0.1 mm → 5 000 samples / ray; bandwidth-bound, GPU advantage narrows |
| Digimouse 3-D cone-beam (downsample=8, 60 views)  |    11 270 |    62    | **183×** | Cone-beam ray casting (point source + 2-D detector) — the regime where GPU dominates |

A Shepp-Logan 3-D cone-beam case is intentionally omitted from the
CPU baseline: `scipy.ndimage.map_coordinates` materialises a position
tensor proportional to `n_rays × n_samples × 24 B`, which exceeds
typical system RAM at the resolutions where the GPU advantage is
worth measuring. The Digimouse 3-D entry above covers the same
cone-beam regime.

Reproduce with `python scripts/benchmark_sinogram.py`.

## Project structure

```
xray-ct-recon/
├── src/                  # reconstruction core
├── data/                 # NIST tables (committed); Digimouse / VHP (not committed, see READMEs)
├── notebooks/            # 01-06 walkthroughs
├── tests/                # pytest suite
└── results/figures/      # generated PNGs (committed for README)
```

## License

MIT — see [LICENSE](LICENSE).
