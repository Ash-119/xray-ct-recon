"""
Loader for Visible Human Project DICOM CT series.

Reads a directory of .dcm files belonging to ONE CT series, sorts the
slices by their patient-space z-coordinate (``ImagePositionPatient[2]``),
converts the stored pixel values to Hounsfield units, and then to linear
attenuation coefficients ``mu`` (1/cm) at a chosen photon energy.

HU → mu conversion
------------------
The DICOM intensity is rescaled to HU using the per-slice tags

    HU = pixel * RescaleSlope + RescaleIntercept

(typical clinical CT: slope=1, intercept=-1024). HU then maps to mu by
the standard clinical convention

    mu = mu_water(E) * (1 + HU / 1000)

with mu(air) ≈ 0 (HU=-1000) and mu(cortical bone) ≈ 2 * mu_water
(HU ≈ +1000). We clamp at zero — a small fraction of HU values from
real CT sit just below -1000 due to noise / partial volume; we treat
those as air.

Non-uniform z spacing
---------------------
Real CT series often have interleaved or multi-acquisition spacing
(VHP 779e7a2a, for example, has slice spacing varying between 1, 3, and
6 mm across the series). 3-D reconstruction algorithms require a
uniform voxel grid, so this loader **resamples axially** to a chosen
uniform spacing via linear interpolation. The default is the input
median spacing, which preserves most z-detail without inflating Nz.
Pass ``target_z_spacing_mm`` to override.

Multi-reconstruction series
---------------------------
A single clinical CT acquisition often produces multiple reconstructions
at different in-plane FOVs / zooms — e.g. one full-body 460 mm-FOV
reconstruction plus zoomed head, neck, and chest reconstructions at
finer pitch. All these slices share one SeriesInstanceUID but have
**different ``PixelSpacing`` values**. VHP 779e7a2a contains 4 such
sub-reconstructions; 285 of its 417 slices belong to the full-body
0.898 mm baseline, the rest are zoom views of specific body regions.

Because mixing reconstructions with different FOVs into one volume
needs 2-D resampling of every slice, this loader defaults to the
**largest** sub-reconstruction (most slices) and warns when smaller
groups are present. Pass ``pixel_spacing_filter`` to pick a specific
group (e.g. ``(0.488, 0.488)`` to extract the 8-slice head zoom).

Anonymity / licensing
---------------------
VHP data is in the NIH/NLM public domain; the IDC mirror at
``s3://idc-open-data/`` is anonymous-readable. See
``data/vhp/README.md`` for citation / licence details.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

from .mu_lookup import mu as mu_lookup


@dataclass
class VolumeData:
    """3-D CT volume with HU-to-mu conversion applied.

    Attributes
    ----------
    mu_volume : ndarray (Nz, Ny, Nx) float32
        Linear attenuation coefficient in 1/cm at the chosen ``energy_keV``.
    voxel_size_mm : (vz, vy, vx) tuple of floats
        Voxel pitch in mm. After resampling, ``vz`` matches the target
        z-spacing (uniform).
    z_positions_mm : ndarray (Nz,) float64
        Patient-space z coordinate of each output slice (uniform grid).
    source_dir : pathlib.Path
        Directory the DICOMs were loaded from.
    energy_keV : float
        Photon energy used for the HU→mu conversion.
    """
    mu_volume: np.ndarray
    voxel_size_mm: Tuple[float, float, float]
    z_positions_mm: np.ndarray
    source_dir: Path
    energy_keV: float


def _read_one_slice(path: Path):
    """Return (z_mm, hu_slice, pixel_spacing, slice_thickness, header).

    Reads the full pixel array and applies RescaleSlope / RescaleIntercept
    to produce a Hounsfield unit slice.
    """
    import pydicom
    ds = pydicom.dcmread(str(path))
    ipp = ds.get("ImagePositionPatient")
    if ipp is None or len(ipp) != 3:
        raise ValueError(f"{path.name}: missing ImagePositionPatient")
    z_mm = float(ipp[2])
    slope = float(ds.get("RescaleSlope", 1.0))
    intercept = float(ds.get("RescaleIntercept", 0.0))
    pixels = ds.pixel_array.astype(np.float32)
    hu = pixels * slope + intercept
    pix_spacing = ds.get("PixelSpacing")
    if pix_spacing is None or len(pix_spacing) != 2:
        raise ValueError(f"{path.name}: missing PixelSpacing")
    px = (float(pix_spacing[0]), float(pix_spacing[1]))
    th = float(ds.get("SliceThickness", 1.0))
    return z_mm, hu, px, th


def _resample_axial_linear(volume: np.ndarray,
                            z_in: np.ndarray,
                            z_out: np.ndarray) -> np.ndarray:
    """Linear interpolation of a (Nz, Ny, Nx) volume to new z grid.

    ``z_in`` must be strictly monotonically increasing. ``z_out`` may
    sample any values within ``[z_in.min(), z_in.max()]``; out-of-range
    points are clamped to the nearest endpoint.
    """
    if not np.all(np.diff(z_in) > 0):
        raise ValueError("z_in must be strictly increasing")
    z_clip = np.clip(z_out, z_in.min(), z_in.max())
    idx_hi = np.searchsorted(z_in, z_clip, side="right")
    idx_hi = np.clip(idx_hi, 1, len(z_in) - 1)
    idx_lo = idx_hi - 1
    z_lo = z_in[idx_lo]; z_hi = z_in[idx_hi]
    span = z_hi - z_lo
    w = np.where(span > 0, (z_clip - z_lo) / span, 0.0).astype(np.float32)
    # Build output by broadcasting.
    out = ((1.0 - w)[:, None, None] * volume[idx_lo]
            + w[:, None, None] * volume[idx_hi])
    return out.astype(np.float32)


def load_vhp_dicom_series(
    dicom_dir: Union[str, Path],
    energy_keV: float = 80.0,
    target_z_spacing_mm: Optional[float] = None,
    hu_clip: Tuple[float, float] = (-1024.0, 3071.0),
    pixel_spacing_filter: Optional[Tuple[float, float]] = None,
    verbose: bool = True,
) -> VolumeData:
    """Load one DICOM series → uniform-grid mu volume.

    Parameters
    ----------
    dicom_dir : path-like
        Directory containing .dcm files of a single series. Sub-directories
        are not recursed; place a series's files directly in this dir.
    energy_keV : float, default 80.0
        Photon energy for the HU → mu conversion. 80 keV is a good
        effective-energy proxy for a ~120 kVp clinical CT spectrum.
    target_z_spacing_mm : float or None
        Output uniform z spacing in mm. If None, defaults to the median
        of the input slice-to-slice spacings (rounded to 2 dp). VHP
        779e7a2a defaults to ~3 mm under this rule.
    hu_clip : (lo, hi)
        HU value range. Pixels outside this range are clamped before
        the HU→mu conversion. Default (-1024, 3071) is the safe storage
        range of 12-bit signed CT data.
    pixel_spacing_filter : (vy, vx) or None
        When the series contains multiple sub-reconstructions at
        different FOVs, restrict loading to the slices whose
        PixelSpacing rounds to this value. ``None`` (default) selects
        the largest sub-reconstruction (most slices), which is the
        right choice for full-body coverage on VHP 779e7a2a.
    verbose : bool, default True
        Print a summary of detected PixelSpacing groups + the chosen
        slice count / z range.

    Returns
    -------
    VolumeData
    """
    dicom_dir = Path(dicom_dir)
    paths = sorted(dicom_dir.glob("*.dcm"))
    if not paths:
        raise FileNotFoundError(f"no .dcm files in {dicom_dir}")

    # 1) Read all headers + pixels.
    all_slices = []
    for p in paths:
        z_mm, hu, px, th = _read_one_slice(p)
        all_slices.append((z_mm, hu, (round(px[0], 4), round(px[1], 4)), th))

    # 2) Detect PixelSpacing sub-groups. Real clinical CT series often
    #    bundle multiple reconstructions (different FOV / zoom) under one
    #    SeriesInstanceUID; their slices have different PixelSpacing.
    from collections import Counter
    group_counts = Counter(t[2] for t in all_slices)
    if pixel_spacing_filter is not None:
        # Match by tolerance to absorb 3-dp vs 4-dp call-site rounding.
        chosen = None
        for k in group_counts:
            if (abs(k[0] - pixel_spacing_filter[0]) < 5e-3
                and abs(k[1] - pixel_spacing_filter[1]) < 5e-3):
                chosen = k; break
        if chosen is None:
            raise ValueError(
                f"pixel_spacing_filter {pixel_spacing_filter} not present in "
                f"series (tolerance 5e-3). Available groups: {dict(group_counts)}"
            )
    else:
        chosen = group_counts.most_common(1)[0][0]
    chosen_slices = [t for t in all_slices if t[2] == chosen]
    chosen_slices.sort(key=lambda t: t[0])

    if verbose:
        print(f"VHP loader: {len(all_slices)} slices across "
              f"{len(group_counts)} PixelSpacing group(s)")
        for k, c in group_counts.most_common():
            tag = " <- chosen" if k == chosen else ""
            print(f"   {str(k):<20}  {c:>4} slices{tag}")
        if pixel_spacing_filter is None and len(group_counts) > 1:
            print("   (loader defaulted to largest group; "
                  "use pixel_spacing_filter=(...) to override)")

    px_y, px_x = chosen
    slices = [(z, hu) for (z, hu, _, _) in chosen_slices]

    z_in = np.array([z for z, _ in slices], dtype=np.float64)
    hu_volume = np.stack([h for _, h in slices], axis=0)        # (Nz, Ny, Nx)

    # 2) Clip HU + convert to mu.
    hu_volume = np.clip(hu_volume, hu_clip[0], hu_clip[1])
    mu_water = float(mu_lookup("water", energy_keV))
    mu_volume = (mu_water * (1.0 + hu_volume / 1000.0)).astype(np.float32)
    mu_volume = np.clip(mu_volume, 0.0, None)                   # no negative mu

    # 3) Resample axially to uniform grid.
    diffs = np.diff(z_in)
    if not np.all(diffs > 0):
        raise ValueError("z_in not strictly increasing after sort (duplicate slices?)")
    if target_z_spacing_mm is None:
        target_z_spacing_mm = float(np.round(np.median(diffs), 2))
    n_out = int(np.floor((z_in[-1] - z_in[0]) / target_z_spacing_mm)) + 1
    z_out = z_in[0] + np.arange(n_out, dtype=np.float64) * target_z_spacing_mm
    mu_resampled = _resample_axial_linear(mu_volume, z_in, z_out)

    voxel_size = (float(target_z_spacing_mm), float(px_y), float(px_x))
    return VolumeData(
        mu_volume=mu_resampled,
        voxel_size_mm=voxel_size,
        z_positions_mm=z_out,
        source_dir=dicom_dir,
        energy_keV=float(energy_keV),
    )
