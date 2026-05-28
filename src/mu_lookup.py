"""
Linear attenuation coefficient lookup with log-log interpolation.

# Shared module - source of truth: xray-projection-sim/src/mu_lookup.py

Physics
-------
The linear attenuation coefficient mu (1/cm) of a material at photon energy E is

    mu(E) = (mu/rho)(E) * rho

where (mu/rho)(E) is the mass attenuation coefficient (cm^2/g) and rho the
bulk density (g/cm^3). Both come from NIST XCOM tables shipped under
``data/nist_xcom/<material>.csv``.

We interpolate (mu/rho) in log-log space because over moderate energy ranges
photoelectric absorption gives (mu/rho) ~ E^(-n) with n ~ 3, which is a
straight line in log-log. K-edges introduce discontinuities; the CSV
preserves both below- and above-edge rows. At lookup time we drop the
*below*-side value at each duplicate so that queries at or above the edge
return the post-edge attenuation (the physically active K-shell).

PET <-> X-ray
-------------
The same table serves PET 511 keV attenuation correction (a single energy
query) and diagnostic X-ray (queried bin-by-bin across a polychromatic
spectrum in src/physics.py).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.interpolate import interp1d

_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "nist_xcom"
_CACHE: dict[str, dict] = {}


def _csv_path(material: str) -> Path:
    return _DATA_DIR / f"{material}.csv"


def _strip_k_edge_lower_side(energy: np.ndarray, mu_rho: np.ndarray,
                              mu_en_rho: np.ndarray
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop the smaller-(mu/rho) row at each duplicate energy (= below-K side)."""
    keep = np.ones(len(energy), dtype=bool)
    i = 0
    while i < len(energy) - 1:
        if energy[i] == energy[i + 1]:
            drop = i if mu_rho[i] < mu_rho[i + 1] else i + 1
            keep[drop] = False
            i += 2
        else:
            i += 1
    return energy[keep], mu_rho[keep], mu_en_rho[keep]


def load_mu_table(material: str) -> dict:
    """
    Load the NIST XCOM table for ``material`` from
    ``data/nist_xcom/<material>.csv``.

    Returns
    -------
    dict
        Keys: ``energy_MeV``, ``mu_over_rho``, ``mu_en_over_rho``
        (all 1-D ndarrays, sorted ascending, K-edge below-side rows removed)
        and ``density_g_cm3`` (float).

    Notes
    -----
    First call for a given material parses the CSV and caches the result in a
    module-level dict; later calls are O(1).
    """
    if material in _CACHE:
        return _CACHE[material]

    path = _csv_path(material)
    if not path.exists():
        raise FileNotFoundError(
            f"NIST attenuation CSV not found: {path}\n"
            f"Run:  python scripts/download_nist_attenuation.py"
        )

    density: float | None = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            if "density_g_cm3:" in line:
                density = float(line.split(":", 1)[1].strip())
    if density is None:
        raise ValueError(f"Could not parse density from header of {path}")

    data = np.loadtxt(path, delimiter=",", comments="#")
    e, mr, mer = _strip_k_edge_lower_side(data[:, 0], data[:, 1], data[:, 2])

    table = {
        "energy_MeV": e,
        "mu_over_rho": mr,
        "mu_en_over_rho": mer,
        "density_g_cm3": density,
    }
    _CACHE[material] = table
    return table


def mu(material: str, energy_keV) -> float | np.ndarray:
    """
    Linear attenuation coefficient mu (1/cm) at the given photon energy.

    Formula:  mu(E) = (mu/rho)(E) * rho
    Units:    E in keV; rho in g/cm^3; mu/rho in cm^2/g; mu in 1/cm

    Parameters
    ----------
    material : str
        Material key matching a CSV file in data/nist_xcom/.
    energy_keV : float or array-like
        Photon energy in keV. Must lie within the table range
        (NIST XCOM covers ~1 keV to 20 MeV); ValueError otherwise.

    Returns
    -------
    float or ndarray
        Linear attenuation coefficient (1/cm). Scalar in, scalar out.
    """
    table = load_mu_table(material)
    is_scalar = np.isscalar(energy_keV)
    e_keV = np.atleast_1d(energy_keV).astype(np.float64)
    e_MeV = e_keV * 1e-3

    e_grid = table["energy_MeV"]
    if e_MeV.min() < e_grid.min() or e_MeV.max() > e_grid.max():
        raise ValueError(
            f"Energy out of NIST table range for {material}: "
            f"requested [{e_MeV.min()*1000:.3f}, {e_MeV.max()*1000:.3f}] keV, "
            f"table covers [{e_grid.min()*1000:.3f}, {e_grid.max()*1000:.3f}] keV."
        )

    log_e_grid = np.log(e_grid)
    log_mu_rho_grid = np.log(table["mu_over_rho"])
    f = interp1d(log_e_grid, log_mu_rho_grid, kind="linear", assume_sorted=True)
    mu_rho_at_E = np.exp(f(np.log(e_MeV)))
    mu_at_E = mu_rho_at_E * table["density_g_cm3"]

    return float(mu_at_E[0]) if is_scalar else mu_at_E


def mu_map_from_labels(label_vol: np.ndarray, energy_keV: float,
                        organ_map: dict) -> np.ndarray:
    """
    Convert a label volume into a linear-attenuation map (1/cm) at one energy.

    Parameters
    ----------
    label_vol : ndarray, integer dtype
        Voxelized label volume.
    energy_keV : float
        Photon energy at which to evaluate mu for each label's material.
    organ_map : dict[int, str]
        Mapping from label integer to material key (e.g. {1: "soft_tissue"}).
        Labels in the volume not present in the map are left as zero
        (interpretation: vacuum / not attenuating).

    Returns
    -------
    ndarray, float32, same shape as label_vol
        Linear attenuation coefficient at each voxel (1/cm).
    """
    out = np.zeros(label_vol.shape, dtype=np.float32)
    for label_int, material in organ_map.items():
        mask = label_vol == label_int
        if not mask.any():
            continue
        out[mask] = float(mu(material, energy_keV))
    return out
