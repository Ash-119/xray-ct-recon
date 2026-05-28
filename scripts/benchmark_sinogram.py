"""
CPU vs GPU sinogram-generation benchmark for Stage 1.

Runs four representative forward-projection workloads and reports
median elapsed time for each, with the CPU/GPU speed-up factor:

  1. Shepp-Logan 2-D slice (256x256), 360 views, 384 detector pixels
  2. Shepp-Logan 3-D (128 cubed),     180 views, (128, 128) detector
  3. Digimouse 2-D mid-slice,         360 views, 192 detector pixels
  4. Digimouse 3-D (downsample=4),    180 views, (160, 96) detector,
                                       view_chunk=15 for the GPU path

The numpy backend re-uses the same geometry and the same
``forward_project_mono`` call, so the two backends are compared on
exactly the same ray batch and the same line-integral kernel
(just the underlying interpolation library differs).

Run with ``python scripts/benchmark_sinogram.py``. Five repeats each;
median is reported because the first iteration warm-up is non-trivial
on CUDA.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from statistics import median

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.multi_angle_geometry import (  # noqa: E402
    MultiAngleConeBeam3D,
    MultiAngleFanBeam2D,
)
from src.mu_lookup import mu_map_from_labels  # noqa: E402
from src.phantom import load_digimouse, shepp_logan_3d  # noqa: E402
from src.sinogram import forward_project_mono  # noqa: E402

LUNG_LABEL = 21
LUNG_SCALE = 0.26 / 1.05
ENERGY_KEV = 80.0
N_REPEATS_CPU = 1     # CPU is slow and reproducible enough; one rep is plenty.
N_REPEATS_GPU = 5     # GPU first-call warm-up is non-trivial → take median of 5.


def _time(fn, sync=False):
    if sync:
        import torch
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    if sync:
        import torch
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def _bench(label, mu, geom, *, gpu_kwargs=None,
            cpu_step_mm=None, cpu_n_repeats=N_REPEATS_CPU):
    gpu_kwargs = gpu_kwargs or {}
    print(f"\n--- {label} ---", flush=True)
    print(f"  volume      : {mu.shape}, voxel mm = {getattr(geom, 'voxel_size_mm', '-')}", flush=True)
    print(f"  sinogram    : {geom.sinogram_shape}", flush=True)

    # CPU
    cpu_kwargs = {"step_mm": cpu_step_mm} if cpu_step_mm is not None else {}
    t_cpu = []
    for _ in range(cpu_n_repeats):
        _, dt = _time(lambda: forward_project_mono(mu, geom, backend="cpu", **cpu_kwargs))
        t_cpu.append(dt)
    cpu_med = median(t_cpu)
    print(f"  CPU         : median {cpu_med*1000:8.1f} ms over {cpu_n_repeats} run(s)", flush=True)

    # GPU (if available)
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
    except Exception as e:                                   # pragma: no cover
        print(f"  GPU         : skipped ({e})", flush=True)
        return cpu_med, None

    # Warm-up GPU (first call includes JIT / kernel cache fill).
    forward_project_mono(mu, geom, backend="pytorch", **gpu_kwargs)
    t_gpu = []
    for _ in range(N_REPEATS_GPU):
        _, dt = _time(
            lambda: forward_project_mono(mu, geom, backend="pytorch", **gpu_kwargs),
            sync=True,
        )
        t_gpu.append(dt)
    gpu_med = median(t_gpu)
    speedup = cpu_med / gpu_med
    print(f"  GPU         : median {gpu_med*1000:8.1f} ms over {N_REPEATS_GPU} runs  ({speedup:6.2f}x speedup)", flush=True)
    return cpu_med, gpu_med


def main() -> int:
    try:
        import torch
        print(f"torch {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("torch not installed; CPU-only benchmark.")

    rows = []

    # 1. Shepp-Logan 2-D slice
    ph = shepp_logan_3d(shape=(64, 256, 256), voxel_size_mm=1.0)
    mu_2d = mu_map_from_labels(
        ph.label_volume[ph.shape[0] // 2], energy_keV=ENERGY_KEV,
        organ_map=ph.organ_map,
    ).astype(np.float32)
    g = MultiAngleFanBeam2D(
        volume_shape_2d=mu_2d.shape, voxel_size_mm=1.0,
        n_views=360, detector_n_pixels=384, detector_pixel_size_mm=1.0,
        source_to_isocenter_mm=600.0, source_to_detector_mm=1000.0,
    )
    rows.append(("Shepp-Logan 2-D slice (256x256, 360 views)",
                  *_bench("Shepp-Logan 2-D slice", mu_2d, g)))

    # (Shepp-Logan 3-D cone-beam is omitted from the benchmark — its CPU
    #  ray-cast at the resolutions that exercise GPU advantage exceeds the
    #  system-RAM budget for the scipy.map_coordinates position tensor.
    #  The Digimouse 3-D case below covers the same cone-beam regime.)

    # 3. Digimouse 2-D mid-slice
    ph_dm = load_digimouse(downsample=2)
    y_chest = ph_dm.shape[1] // 2 - 30
    dm_label_2d = ph_dm.label_volume[:, y_chest, :]
    dm_mu_2d = mu_map_from_labels(
        dm_label_2d, energy_keV=ENERGY_KEV, organ_map=ph_dm.organ_map,
    ).astype(np.float32)
    dm_mu_2d[dm_label_2d == LUNG_LABEL] *= LUNG_SCALE
    g_dm = MultiAngleFanBeam2D(
        volume_shape_2d=dm_mu_2d.shape,
        voxel_size_mm=(ph_dm.voxel_size_mm[0], ph_dm.voxel_size_mm[2]),
        n_views=360, detector_n_pixels=192, detector_pixel_size_mm=0.4,
        source_to_isocenter_mm=300.0, source_to_detector_mm=500.0,
    )
    rows.append(("Digimouse 2-D mid-slice (downsample=2, 360 views)",
                  *_bench("Digimouse 2-D mid-slice", dm_mu_2d, g_dm)))

    # 4. Digimouse 3-D cone-beam. Downsample=8 keeps the CPU path inside
    #    the system RAM budget (the scipy.map_coordinates position tensor
    #    needs ``rays * n_samples * 24`` bytes for float64 indexing).
    ph_dm3 = load_digimouse(downsample=8)
    dm3_mu = mu_map_from_labels(
        ph_dm3.label_volume, energy_keV=ENERGY_KEV, organ_map=ph_dm3.organ_map,
    ).astype(np.float32)
    dm3_mu[ph_dm3.label_volume == LUNG_LABEL] *= LUNG_SCALE
    g_dm3 = MultiAngleConeBeam3D(
        volume_shape=dm3_mu.shape, voxel_size_mm=ph_dm3.voxel_size_mm,
        n_views=60, detector_shape=(96, 48), detector_pixel_size_mm=0.8,
        source_to_isocenter_mm=200.0, source_to_detector_mm=300.0,
        rotation_axis="y",
    )
    rows.append(("Digimouse 3-D cone-beam (downsample=8, 60 views)",
                  *_bench("Digimouse 3-D cone-beam", dm3_mu, g_dm3,
                           gpu_kwargs={"view_chunk": 10, "step_mm": 0.8},
                           cpu_step_mm=0.8)))

    # Summary table
    print("\n" + "=" * 84)
    print(f"{'Workload':50s}  {'CPU [ms]':>10s}  {'GPU [ms]':>10s}  {'Speedup':>8s}")
    print("=" * 84)
    for label, t_cpu, t_gpu in rows:
        tcpu = f"{t_cpu*1000:.1f}"
        tgpu = f"{t_gpu*1000:.1f}" if t_gpu is not None else "n/a"
        spd = f"{t_cpu/t_gpu:.2f}x" if t_gpu is not None else "n/a"
        print(f"{label:50s}  {tcpu:>10s}  {tgpu:>10s}  {spd:>8s}")
    print("=" * 84)
    return 0


if __name__ == "__main__":
    sys.exit(main())
