"""
3D phantoms for X-ray projection simulation.

# Shared module - source of truth: xray-projection-sim/src/phantom.py

Provides four phantom loaders, each returning a ``Phantom`` dataclass with
a label volume (uint8/int8), voxel size in mm, and an organ map keyed on
the integer labels:

    shepp_logan_3d(shape, voxel_size_mm)
        3D extrusion of the classic Shepp-Logan brain ellipses. Labels:
        bone (skull), brain, blood (bright inclusions), adipose (low-density
        inclusions).
    derenzo_3d(shape, rod_diameters_mm, voxel_size_mm)
        Resolution-test cylinder with six 60-degree sectors of cylindrical
        rods on a triangular lattice. Useful for visual resolution checks
        and contrast-to-noise studies (notebook 04).
    stepped_cylinder(shape, materials, voxel_size_mm)
        Cylinder along z, axially divided into len(materials) equal-thickness
        slabs. Each slab is one of the requested materials. Designed so that
        line integrals along perpendicular rays have a known analytic value
        (notebook 02 uses this for Beer-Lambert validation).
    load_digimouse(hdr_path, img_path, downsample)
        USC Digimouse whole-mouse atlas (ANALYZE 7.5 format). The atlas is
        NOT shipped with the repo; see data/digimouse/README.md for how to
        obtain it.

Axis convention
---------------
All label volumes are stored as ``(Nz, Ny, Nx)``. For Digimouse this matches
the X-fastest byte order of the .img file (reshape ``(nz, ny, nx)``). Voxel
size is reported as ``(dz, dy, dx)`` in mm.

Helper
------
    center_volume(vol)
        Shift the volume so its non-zero bounding box is centered on the
        volume's geometric center. Pads with zeros at the trailing edge;
        does not wrap around.

PET <-> X-ray bridge
--------------------
A label volume + organ map + per-material attenuation table is exactly the
input one would prepare for a PET attenuation-correction map mu(E=511 keV).
This simulator evaluates mu at diagnostic X-ray energies instead; the
upstream data structure is identical.

Simplifying assumptions
-----------------------
- Shepp-Logan 3D extrudes each 2D ellipse into a 3D ellipsoid with z-axis
  semi-axis = mean(a, b). This is not Toft (1996)'s modified 3D phantom;
  it is sufficient for projection demos but not for CT artifact studies.
- Derenzo rods are perfect cylinders with no partial-volume / antialiasing.
- Stepped cylinder is uniform per axial slab (single material per z-band).
- Digimouse organ-to-material mapping uses substitutions where ICRU-44
  has no direct match; see DIGIMOUSE_ORGAN_MAP docstring for the full list
  of substitutions and their rationale.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Phantom data class
# ---------------------------------------------------------------------------

@dataclass
class Phantom:
    """Voxelized phantom with per-label material assignment."""
    label_volume: np.ndarray            # shape (Nz, Ny, Nx), integer dtype
    voxel_size_mm: tuple[float, float, float]  # (dz, dy, dx)
    organ_map: dict                     # {label_int: material_key}
    name: str = ""

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.label_volume.shape)

    @property
    def extent_mm(self) -> tuple[float, float, float]:
        """Physical extent (z, y, x) in mm."""
        return tuple(s * v for s, v in zip(self.shape, self.voxel_size_mm))


# ---------------------------------------------------------------------------
# Shepp-Logan 3D
# ---------------------------------------------------------------------------

# Classic Shepp-Logan 2D ellipses in normalized [-1, 1] coordinates.
# Tuple: (xc, yc, semi_a, semi_b, theta_deg, intensity)
_SHEPP_LOGAN_2D = [
    ( 0.0,   0.0,    0.69,   0.92,   90.0,  1.0),    # outer skull
    ( 0.0,  -0.0184, 0.6624, 0.874,  90.0, -0.8),    # main brain bulk
    ( 0.22,  0.0,    0.31,   0.11,   72.0, -0.2),    # right low-density region
    (-0.22,  0.0,    0.41,   0.16,  108.0, -0.2),    # left low-density region
    ( 0.0,   0.35,   0.21,   0.25,   90.0,  0.1),    # top inclusion
    ( 0.0,   0.1,    0.046,  0.046,   0.0,  0.1),    # small inclusion
    ( 0.0,  -0.1,    0.046,  0.046,   0.0,  0.1),
    (-0.08, -0.605,  0.046,  0.023,   0.0,  0.1),
    ( 0.0,  -0.606,  0.023,  0.023,   0.0,  0.1),
    ( 0.06, -0.605,  0.023,  0.046,   0.0,  0.1),
]

# Default Shepp-Logan organ map: lump ellipses into four material classes.
SHEPP_LOGAN_ORGAN_MAP = {
    0: "air",            # background
    1: "bone_cortical",  # outer skull (intensity 1.0)
    2: "brain",          # main brain bulk (the -0.8 inner ellipse)
    3: "blood",          # bright inclusions (intensity +0.1, hyperdense)
    4: "adipose",        # low-density inclusions (intensity -0.2)
}


def _label_from_sl_intensity(intensity: float) -> int:
    """Map a Shepp-Logan ellipse intensity to a coarse organ-class label."""
    if intensity >= 1.0:
        return 1   # bone (skull)
    if intensity < -0.5:
        return 2   # brain (main bulk)
    if intensity > 0:
        return 3   # blood (small bright inclusions)
    return 4       # adipose (low-density inclusions)


def shepp_logan_3d(shape: tuple[int, int, int] = (256, 256, 256),
                   voxel_size_mm: float = 0.25) -> Phantom:
    """
    Build a 3D Shepp-Logan label volume.

    Implementation note: this is **true 3D ellipsoid geometry** (each
    ellipsoid is bounded in z by the mask ``(x/a)^2 + (y/b)^2 + (z/c)^2
    <= 1``), NOT a 2D extrusion. However, the per-ellipsoid parameters are
    taken from the classic 2D Shepp-Logan brain phantom and the z semi-axis
    is set to ``c = mean(a, b)``. This is *not* the published 3D variant
    by Toft (1996), which uses a different set of ellipsoids with
    independently chosen 3D centers and axes. For projection / Beer-Lambert
    sanity tests this is sufficient; for spherical-symmetric testing or
    realistic 3D CT artifact studies, use a published 3D phantom (Toft 1996
    or one of the modified 3D Shepp-Logans).

    Ellipsoids are written in order so later ones overwrite earlier ones,
    which preserves the classic compositional layering (skull outer ->
    brain inner -> inclusions inside brain).

    Parameters
    ----------
    shape : (Nz, Ny, Nx)
        Voxel grid size. Default 256^3 gives a 64 mm head-sized cube at
        0.25 mm voxel size; this resolution is needed for the small
        internal ellipsoids (down to ~2 mm semi-axis) to render without
        visible mosaicing.
    voxel_size_mm : float
        Isotropic voxel size in mm. Default 0.25 mm pairs with the 256^3
        default shape to keep total physical extent at 64 mm.

    Returns
    -------
    Phantom
        ``label_volume`` is int8 with labels 0..4 per SHEPP_LOGAN_ORGAN_MAP.
    """
    nz, ny, nx = shape
    vol = np.zeros(shape, dtype=np.int8)

    # Normalized voxel-center grids in [-1, 1].
    z = (np.arange(nz) - (nz - 1) / 2.0) / (nz / 2.0)
    y = (np.arange(ny) - (ny - 1) / 2.0) / (ny / 2.0)
    x = (np.arange(nx) - (nx - 1) / 2.0) / (nx / 2.0)
    Z, Y, X = np.meshgrid(z, y, x, indexing="ij")

    for (cx, cy, a, b, theta, intensity) in _SHEPP_LOGAN_2D:
        th = np.deg2rad(theta)
        Xr = (X - cx) * np.cos(th) + (Y - cy) * np.sin(th)
        Yr = -(X - cx) * np.sin(th) + (Y - cy) * np.cos(th)
        c = (a + b) / 2.0  # z semi-axis (mean of in-plane axes)
        mask = (Xr / a) ** 2 + (Yr / b) ** 2 + (Z / c) ** 2 <= 1.0
        vol[mask] = _label_from_sl_intensity(intensity)

    return Phantom(
        label_volume=vol,
        voxel_size_mm=(voxel_size_mm, voxel_size_mm, voxel_size_mm),
        organ_map=dict(SHEPP_LOGAN_ORGAN_MAP),
        name="shepp_logan_3d",
    )


# ---------------------------------------------------------------------------
# Derenzo 3D
# ---------------------------------------------------------------------------

def derenzo_3d(shape: tuple[int, int, int] = (64, 256, 256),
               rod_diameters_mm: tuple[float, ...] = (1.2, 1.6, 2.4, 3.2, 4.0, 4.8),
               voxel_size_mm: float = 0.25,
               outer_radius_mm: float | None = None,
               background_material: str = "soft_tissue",
               rod_material: str = "bone_cortical") -> Phantom:
    """
    Build a 3D Derenzo resolution phantom.

    Six 60-degree sectors, each containing rods of one diameter on a
    triangular lattice. Rods extend the full z extent. Useful for
    resolution / CNR demonstrations (notebook 04).

    Geometry
    --------
    Sector i (i = 0..5) is centered at angle i*60 degrees. Within a sector
    the rod centers sit on a triangular lattice with center-to-center
    spacing ``2*d`` (i.e. edge-to-edge spacing equals one rod diameter,
    which is the convention for resolution test phantoms).

    Parameters
    ----------
    shape : (Nz, Ny, Nx)
        Voxel grid size. Default is short-z, big-xy because the phantom is
        axisymmetric along z.
    rod_diameters_mm : sequence of 6 floats
        Rod diameter assigned to each sector, in mm.
    voxel_size_mm : float
        Isotropic voxel size.
    outer_radius_mm : float, optional
        Outer cylindrical radius. Defaults to 90 percent of the smaller
        in-plane half-extent.
    background_material, rod_material : str
        Material keys for the soft-tissue background and the rods.

    Returns
    -------
    Phantom
        Labels: 0 = air, 1 = background, 2 = rod.
    """
    nz, ny, nx = shape
    if outer_radius_mm is None:
        outer_radius_mm = min(nx, ny) * voxel_size_mm / 2.0 * 0.9

    # In-plane coordinate grids in mm, centered on the volume center.
    y_mm = (np.arange(ny) - (ny - 1) / 2.0) * voxel_size_mm
    x_mm = (np.arange(nx) - (nx - 1) / 2.0) * voxel_size_mm
    Y, X = np.meshgrid(y_mm, x_mm, indexing="ij")
    R = np.sqrt(X * X + Y * Y)

    # Build the 2D template first (cross-section), then extrude along z.
    slice2d = np.zeros((ny, nx), dtype=np.int8)
    slice2d[R <= outer_radius_mm] = 1  # background

    if len(rod_diameters_mm) != 6:
        raise ValueError("Derenzo phantom expects exactly 6 rod diameters "
                         "(one per 60-degree sector).")

    for sector_idx, d in enumerate(rod_diameters_mm):
        # Sector axis: outward from origin at angle = sector_idx * 60 degrees.
        sector_angle = sector_idx * np.pi / 3.0
        wedge_half = np.pi / 6.0  # 30 degrees half-width
        cs, sn = np.cos(sector_angle), np.sin(sector_angle)

        # Triangular lattice in local (u, v) coordinates:
        #   u : radial (outward along sector bisector)
        #   v : perpendicular within the sector wedge
        # Row spacing = sqrt(3) * d  (equilateral triangle height)
        # First row starts at u = 1.5*d to leave gap around origin.
        row_spacing = np.sqrt(3.0) * d
        u_start = 1.5 * d

        for row in range(120):  # safety bound; broken by radius check below
            u = u_start + row * row_spacing
            v_max = u * np.tan(wedge_half) - d / 2.0
            # Stop if this row leaves the cylinder.
            corner = np.sqrt(u ** 2 + (v_max + d / 2.0) ** 2)
            if corner > outer_radius_mm:
                break
            if v_max < 0:
                continue

            # Alternate rows: even -> v in {0, +/-2d, +/-4d, ...}
            #                 odd  -> v in {+/-d, +/-3d, ...}
            if row % 2 == 0:
                m_max = int(np.floor(v_max / (2.0 * d)))
                vs = [2.0 * d * m for m in range(-m_max, m_max + 1)]
            else:
                m_max = int(np.floor((v_max + d) / (2.0 * d)))
                vs = [d * (2 * m + 1) for m in range(-m_max, m_max)]

            for v in vs:
                if abs(v) > v_max + 1e-9:
                    continue
                xr = u * cs - v * sn
                yr = u * sn + v * cs
                rod_mask = (X - xr) ** 2 + (Y - yr) ** 2 <= (d / 2.0) ** 2
                slice2d[rod_mask] = 2

    # Extrude in z.
    vol = np.broadcast_to(slice2d[None, :, :], shape).copy()

    organ_map = {0: "air", 1: background_material, 2: rod_material}
    return Phantom(
        label_volume=vol,
        voxel_size_mm=(voxel_size_mm, voxel_size_mm, voxel_size_mm),
        organ_map=organ_map,
        name="derenzo_3d",
    )


# ---------------------------------------------------------------------------
# Stepped cylinder (Beer-Lambert validation)
# ---------------------------------------------------------------------------

def stepped_cylinder(shape: tuple[int, int, int] = (180, 96, 96),
                     materials: tuple[str, ...] = ("soft_tissue", "muscle", "bone_cortical"),
                     voxel_size_mm: float = 0.5,
                     cylinder_radius_mm: float | None = None) -> Phantom:
    """
    Cylinder along z, partitioned into len(materials) equal-thickness axial
    slabs of distinct materials.

    Beer-Lambert validation use
    ---------------------------
    Project orthogonally to the cylinder axis (e.g. along x or y). Each row
    of detector pixels sits at a fixed z, so its ray passes through exactly
    one slab. The line integral is

        path_length(y) * mu_slab(z)

    where ``path_length(y) = 2*sqrt(R^2 - y^2)`` for a parallel beam through
    a circular cylinder. This gives a closed-form expected projection
    against which the simulator can be checked.

    Parameters
    ----------
    shape : (Nz, Ny, Nx)
        Voxel grid; default makes the z-axis longer so slabs are visible.
    materials : sequence of str
        Material key per slab from low z to high z. Label i+1 is assigned
        to slab i; label 0 is air outside the cylinder.
    voxel_size_mm : float
        Isotropic voxel size.
    cylinder_radius_mm : float, optional
        Cylinder radius. Defaults to 70 percent of the smaller in-plane
        half-extent.

    Returns
    -------
    Phantom
        Labels 0 (outside) and 1..N (one per slab).
    """
    nz, ny, nx = shape
    if cylinder_radius_mm is None:
        cylinder_radius_mm = min(nx, ny) * voxel_size_mm / 2.0 * 0.7

    y_mm = (np.arange(ny) - (ny - 1) / 2.0) * voxel_size_mm
    x_mm = (np.arange(nx) - (nx - 1) / 2.0) * voxel_size_mm
    Y, X = np.meshgrid(y_mm, x_mm, indexing="ij")
    cyl_mask = (X * X + Y * Y) <= cylinder_radius_mm ** 2  # shape (ny, nx)

    vol = np.zeros(shape, dtype=np.int8)
    organ_map: dict = {0: "air"}
    n_slabs = len(materials)
    for i, mat in enumerate(materials):
        label = i + 1
        organ_map[label] = mat
        z_start = (i * nz) // n_slabs
        z_end = ((i + 1) * nz) // n_slabs if i < n_slabs - 1 else nz
        vol[z_start:z_end, cyl_mask] = label

    return Phantom(
        label_volume=vol,
        voxel_size_mm=(voxel_size_mm, voxel_size_mm, voxel_size_mm),
        organ_map=organ_map,
        name="stepped_cylinder",
    )


# ---------------------------------------------------------------------------
# Digimouse atlas loader
# ---------------------------------------------------------------------------

DIGIMOUSE_ORGAN_MAP = {
    # Label -> NIST material key. Organ identifications come from the
    # atlas_380x992x208.txt shipped with the Digimouse atlas (USC).
    # See docstring below for substitution rationale per organ.
    0:  "air",           # background
    1:  "soft_tissue",   # skin
    2:  "bone_cortical", # skeleton
    3:  "soft_tissue",   # eye
    4:  "brain",         # medulla
    5:  "brain",         # cerebellum
    6:  "brain",         # olfactory bulbs
    7:  "brain",         # external cerebrum
    8:  "brain",         # striatum
    9:  "muscle",        # heart (cardiac muscle -> ICRU-44 muscle)
    10: "brain",         # rest of the brain
    11: "muscle",        # masseter muscles (skeletal muscle -> ICRU-44 muscle)
    12: "soft_tissue",   # lachrymal glands
    13: "soft_tissue",   # bladder
    14: "soft_tissue",   # testis (NIST has it, lumped to soft_tissue)
    15: "soft_tissue",   # stomach
    16: "soft_tissue",   # spleen
    17: "soft_tissue",   # pancreas
    18: "soft_tissue",   # liver
    19: "soft_tissue",   # kidneys
    20: "soft_tissue",   # adrenal glands
    21: "lung",          # lungs (direct ICRU-44 match)
}
"""
DIGIMOUSE_ORGAN_MAP -- Digimouse label to NIST material key.

Organ identifications copied verbatim from the
``atlas_380x992x208.txt`` legend shipped with the Digimouse atlas
(USC Biomedical Imaging Group, atlas v0.5). Several organs have no direct
ICRU-44 / NIST XCOM entry, so we substitute the nearest available material.

   Label  Digimouse organ      Mapped to        Why this substitution
   -----  -------------------  ---------------  --------------------------------
     0    background           air              direct
     1    skin                 soft_tissue      ICRU-44 has no "skin"; the
                                                  composition is close to soft
                                                  tissue (~70 % water + ~25 %
                                                  protein), so mu/rho differs
                                                  by < 3 % at 100 keV
     2    skeleton             bone_cortical    cortical and trabecular bone
                                                  lumped to cortical; this
                                                  over-attenuates trabecular
                                                  regions (known limitation)
     3    eye                  soft_tissue      eye_lens (rho 1.07) is close to
                                                  soft tissue (1.06); the lens
                                                  region is sub-mm and does
                                                  not noticeably affect WBI
                                                  projection contrast
     4    medulla              brain            ICRU-44 "brain" is grey/white
                                                  matter as a whole; subregions
                                                  differ < 2 % in mu/rho
     5    cerebellum           brain            ditto
     6    olfactory bulbs      brain            ditto
     7    external cerebrum    brain            ditto
     8    striatum             brain            ditto
     9    heart                muscle           NIST has no "heart"; cardiac
                                                  muscle is striated, so the
                                                  ICRU-44 muscle entry is the
                                                  physically correct fallback
    10    rest of the brain    brain            same as 4-8
    11    masseter muscles     muscle           direct (ICRU-44 muscle is
                                                  skeletal muscle composition)
    12    lachrymal glands     soft_tissue      no NIST entry; aqueous
                                                  secretory gland ~ soft tissue
    13    bladder              soft_tissue      fluid-filled sac; no ICRU-44
                                                  "urine"; soft tissue is close
                                                  (mostly water)
    14    testis               soft_tissue      NIST has it but density 1.04 is
                                                  close to soft tissue 1.06;
                                                  lumped for simplicity
    15    stomach              soft_tissue      no NIST entry; soft tissue
                                                  approx (stomach contents
                                                  vary, lumen volume small)
    16    spleen               soft_tissue      no NIST entry; blood-rich but
                                                  density ~ soft tissue
    17    pancreas             soft_tissue      no NIST entry
    18    liver                soft_tissue      no NIST entry; liver rho 1.06
                                                  matches soft tissue closely
    19    kidneys              soft_tissue      no NIST entry
    20    adrenal glands       soft_tissue      no NIST entry
    21    lungs                lung             direct match (ICRU-44)

Known caveat: the ICRU-44 lung density is 1.05 g/cm^3 (tissue density,
not inflated lung). For a faithful chest X-ray simulation the lung should
be re-scaled by air fraction (~0.26 effective). This is documented as a
limitation; revisit when extending to higher-fidelity phantoms.
"""


def load_digimouse(hdr_path: Path | str | None = None,
                   img_path: Path | str | None = None,
                   downsample: int = 1) -> Phantom:
    """
    Load the USC Digimouse atlas from ANALYZE 7.5 format.

    The .img file is raw little-endian uint8 voxels in X-fastest order; we
    reshape to (Nz, Ny, Nx) so axis 0 is the slowest-varying (z).

    Header fields (ANALYZE 7.5):
        byte 40, '<8h'  -> dims;   dims[1..3] = nx, ny, nz
        byte 70, '<h'   -> datatype code (must be 2 = uint8)
        byte 76, '<8f'  -> pixdim; pixdim[1..3] = dx, dy, dz (mm)
                          NOTE: standard ANALYZE puts pixdim at offset 76
                          (pixdim[0] is a flag/dims-count). Reading from
                          offset 80 indexed by [1..3] silently shifts dz
                          to an undefined field that may be zero.

    Expected for Digimouse v0.5: nx=380, ny=992, nz=208, voxel=(0.1,0.1,0.1) mm,
    file size 380 * 992 * 208 = 78,407,680 bytes.

    Parameters
    ----------
    hdr_path, img_path : path-like or None
        If None, defaults to
        ``data/digimouse/atlas_380x992x208.{hdr,img}`` under the repo root.
    downsample : int, default 1
        Integer downsample factor on each axis (nearest-neighbour slicing).
        Use 2 or 4 for faster visualization.

    Returns
    -------
    Phantom
        ``label_volume`` is uint8 with shape (Nz/d, Ny/d, Nx/d) after
        downsampling; voxel size is scaled accordingly.
    """
    default_dir = _REPO_ROOT / "data" / "digimouse"
    if hdr_path is None:
        hdr_path = default_dir / "atlas_380x992x208.hdr"
    if img_path is None:
        img_path = default_dir / "atlas_380x992x208.img"
    hdr_path = Path(hdr_path)
    img_path = Path(img_path)

    if not hdr_path.exists():
        raise FileNotFoundError(
            f"Digimouse .hdr not found: {hdr_path}\n"
            f"See data/digimouse/README.md for how to obtain the atlas."
        )
    if not img_path.exists():
        raise FileNotFoundError(
            f"Digimouse .img not found: {img_path}\n"
            f"See data/digimouse/README.md for how to obtain the atlas."
        )

    header = hdr_path.read_bytes()
    if len(header) < 348:
        raise ValueError(f"ANALYZE header too short: {len(header)} bytes (expected >=348)")

    dims = struct.unpack_from("<8h", header, 40)
    nx, ny, nz = dims[1], dims[2], dims[3]

    datatype = struct.unpack_from("<h", header, 70)[0]
    if datatype != 2:
        raise ValueError(
            f"Unexpected ANALYZE datatype code {datatype} (expected 2 = uint8). "
            "This loader is restricted to uint8 Digimouse files."
        )

    pixdim = struct.unpack_from("<8f", header, 76)
    dx, dy, dz = pixdim[1], pixdim[2], pixdim[3]

    raw = img_path.read_bytes()
    expected = nx * ny * nz
    if len(raw) != expected:
        raise ValueError(
            f"Digimouse .img size mismatch: file is {len(raw)} bytes, header "
            f"implies nx*ny*nz = {nx}*{ny}*{nz} = {expected}."
        )

    # X-fastest in memory -> (nz, ny, nx) after reshape.
    vol = np.frombuffer(raw, dtype=np.uint8).reshape((nz, ny, nx)).copy()
    voxel = (float(dz), float(dy), float(dx))

    if downsample > 1:
        vol = vol[::downsample, ::downsample, ::downsample].copy()
        voxel = tuple(v * downsample for v in voxel)

    return Phantom(
        label_volume=vol,
        voxel_size_mm=voxel,
        organ_map=dict(DIGIMOUSE_ORGAN_MAP),
        name="digimouse",
    )


# ---------------------------------------------------------------------------
# center_volume
# ---------------------------------------------------------------------------

def digimouse_inflated_lung_mu_map(label_vol: np.ndarray,
                                    energy_keV: float,
                                    organ_map: dict,
                                    lung_density_scale: float = 0.26 / 1.05
                                    ) -> np.ndarray:
    """
    Build a mu map for Digimouse with the inflated-lung correction.

    ICRU-44 "lung" entry uses lung *tissue* density 1.05 g/cm^3 — i.e.
    the density of the lung parenchyma itself, not the inflated organ.
    Living lung is ~75 % air by volume, so the effective density for
    chest-X-ray simulation is closer to ~0.26 g/cm^3 (a textbook
    approximation: 0.25 * 1.05 ~= 0.26).

    Since linear attenuation scales linearly with mass density at fixed
    composition (``mu = (mu/rho) * rho``), we can correct for inflation
    by multiplying mu values inside the lung voxels by
    ``lung_density_scale = inflated / tissue = 0.26 / 1.05 ~= 0.247``.

    Parameters
    ----------
    label_vol : ndarray (integer dtype)
        Digimouse label volume.
    energy_keV : float
        Photon energy for the mu lookup.
    organ_map : dict
        Digimouse label -> NIST material map (typically DIGIMOUSE_ORGAN_MAP).
    lung_density_scale : float, default 0.26/1.05
        Multiplier applied to mu values in lung voxels (label 21).
        Set to 1.0 to disable correction; set to 0.0 to make lung fully
        transparent (lower bound).

    Returns
    -------
    mu_vol : ndarray, float32, shape == label_vol.shape
        Linear attenuation coefficient (1/cm) at the given energy, with
        lung correction applied. Non-lung voxels are unchanged.
    """
    from .mu_lookup import mu_map_from_labels
    mu_vol = mu_map_from_labels(label_vol, energy_keV, organ_map).astype(
        np.float32, copy=True
    )
    LUNG_LABEL = 21  # Digimouse atlas convention
    mu_vol[label_vol == LUNG_LABEL] *= float(lung_density_scale)
    return mu_vol


def center_volume(vol: np.ndarray) -> np.ndarray:
    """
    Shift ``vol`` so the bounding box of its non-zero voxels is centered on
    the volume's geometric center.

    Implementation is a shift-and-pad (NOT ``np.roll``): voxels that would
    wrap around the boundary are dropped, i.e. the region outside the
    shifted bbox is zero-filled. Same dtype and shape as input.
    """
    nonzero = np.argwhere(vol > 0)
    if nonzero.size == 0:
        return vol.copy()
    bbox_min = nonzero.min(axis=0)
    bbox_max = nonzero.max(axis=0)
    bbox_center = (bbox_min + bbox_max) / 2.0
    target_center = (np.array(vol.shape, dtype=np.float64) - 1.0) / 2.0
    shift = np.round(target_center - bbox_center).astype(int)

    out = np.zeros_like(vol)
    src_slices, dst_slices = [], []
    for axis, s in enumerate(shift):
        n = vol.shape[axis]
        if s >= 0:
            src_slices.append(slice(0, max(0, n - s)))
            dst_slices.append(slice(min(n, s), n))
        else:
            src_slices.append(slice(min(n, -s), n))
            dst_slices.append(slice(0, max(0, n + s)))
    out[tuple(dst_slices)] = vol[tuple(src_slices)]
    return out
