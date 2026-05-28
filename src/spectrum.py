"""
Diagnostic X-ray energy spectra for polychromatic projection.

# Shared module - source of truth: xray-projection-sim/src/spectrum.py

This module provides photon-fluence spectra for typical diagnostic X-ray
tubes (tungsten anode, 2.5 mm Al filtration) at three reference kVp values
(80, 100, 120 kVp). Spectra at intermediate kVp are obtained by linear
interpolation of the bin-wise weight vector.

Model
-----
The reference spectra are NOT taken from a tabulated catalogue (e.g.
IPEM Report 78, Cranley 1997, TASMICS) - those are protected by licence
or distributed only in numerical form. Instead we generate them on the
fly from a transparent textbook physics model:

    1. Bremsstrahlung continuum (Kramers' law):
           I_brem(E) ~ Z * (E_max - E)   for E < E_max  (= kVp)
       Z = 74 for tungsten (constant prefactor, cancels by normalization).

    2. Inherent + added Al filter (default 2.5 mm Al at full filtration):
           T_filter(E) = exp( -mu_Al(E) * t_cm )

    3. Tungsten characteristic K-shell lines (K_alpha2 57.98, K_alpha1
       59.32, K_beta1 67.24 keV) added as discrete spikes with empirical
       weights relative to the continuum peak.

The resulting weights are normalized so sum(weights) == 1, i.e. they are
photon-fluence probabilities (not energy fluence).

Caveat: this model is good enough for teaching beam-hardening behaviour
qualitatively (correct peak energy, K-edge, slope), but is NOT
calibrated for absolute dosimetry. For dosimetry-grade work, replace the
internal tables with a catalogued spectrum (TASMICS, etc.).

PET <-> X-ray bridge
--------------------
PET is monochromatic at 511 keV - no spectrum needed. Diagnostic X-ray
is the polychromatic case. The forward model in `physics.py` is the
*same* primitive (line integral of mu, then exp), just evaluated
bin-by-bin and weighted. Beam hardening (effective mu drops with
thickness) is a direct consequence of doing this energy-by-energy
instead of with a single effective mu.
"""
from __future__ import annotations

import warnings

import numpy as np


# Common energy grid for all reference spectra (covers 15..130 keV in 20 bins).
# Using a shared grid means weight vectors across reference kVp values are
# directly aligned for linear interpolation.
N_BINS = 20
_E_MIN_KEV = 15.0
_E_MAX_KEV = 130.0
_E_EDGES = np.linspace(_E_MIN_KEV, _E_MAX_KEV, N_BINS + 1)
ENERGIES_KEV = ((_E_EDGES[:-1] + _E_EDGES[1:]) / 2).copy()


# Tungsten K-shell characteristic line energies (keV) and relative weights
# (fraction of bremsstrahlung continuum peak intensity added at that line).
# Empirical values consistent with measured tungsten spectra at 100-120 kVp.
_W_K_LINES = [
    (57.98, 0.05),  # K-alpha2
    (59.32, 0.10),  # K-alpha1 (main)
    (67.24, 0.05),  # K-beta1
]


def _kramers_bremsstrahlung(energy_keV: np.ndarray, kVp: float) -> np.ndarray:
    """Kramers' law intensity ~ (kVp - E) for E < kVp, else 0."""
    return np.maximum(0.0, kVp - energy_keV)


def _al_filter_transmission(energy_keV: np.ndarray, thickness_mm: float) -> np.ndarray:
    """Beer-Lambert transmission through an Al filter of given thickness."""
    from .mu_lookup import mu
    t_cm = thickness_mm * 0.1
    return np.exp(-mu("aluminum", energy_keV) * t_cm)


def _compute_reference_spectrum(kVp: float,
                                 filter_thickness_mm: float = 2.5
                                 ) -> np.ndarray:
    """
    Compute weight vector on the shared ENERGIES_KEV grid for one reference kVp.
    """
    intensity = _kramers_bremsstrahlung(ENERGIES_KEV, kVp)
    intensity *= _al_filter_transmission(ENERGIES_KEV, filter_thickness_mm)
    # Zero bins at or above kVp (no photons there).
    intensity[ENERGIES_KEV >= kVp] = 0.0

    # Add tungsten K-shell characteristic lines.
    if intensity.max() > 0:
        peak = intensity.max()
        for E_char, rel_weight in _W_K_LINES:
            if E_char >= kVp:
                continue
            idx = int(np.argmin(np.abs(ENERGIES_KEV - E_char)))
            intensity[idx] += rel_weight * peak

    s = intensity.sum()
    if s == 0:
        raise ValueError(f"Empty spectrum at kVp={kVp}; check parameters.")
    return intensity / s


# Pre-compute the three reference spectra at module load.
_REF_KVP = (80.0, 100.0, 120.0)
REFERENCE_SPECTRA: dict[float, np.ndarray] = {
    kvp: _compute_reference_spectrum(kvp) for kvp in _REF_KVP
}


def get_spectrum(kVp: float, n_bins: int = N_BINS
                 ) -> tuple[np.ndarray, np.ndarray]:
    """
    Photon-fluence spectrum for a tungsten X-ray tube, 2.5 mm Al filtered.

    Returns
    -------
    energies_keV : ndarray, shape (n_bins,)
        Bin-center energies in keV. Same grid for every kVp in [80, 120].
    weights : ndarray, shape (n_bins,)
        Photon-fluence probability per bin; ``weights.sum() == 1``.

    Parameters
    ----------
    kVp : float
        Tube peak voltage (kV). Reference spectra are tabulated at 80,
        100, 120 kVp; intermediate values are linearly interpolated on
        the weight vector. Outside [80, 120] a warning is raised and the
        nearer endpoint is returned (quick-and-dirty extrapolation).
    n_bins : int
        Must equal ``spectrum.N_BINS`` (20). Other bin counts are not
        supported because the reference spectra are tabulated on a fixed
        grid and resampling would alter the photon-fluence normalisation
        in a way this teaching code does not handle correctly.

    Notes
    -----
    Linear interpolation of normalised weight vectors:
    ``weights(90) == 0.5 * weights(80) + 0.5 * weights(100)``. The
    result is automatically still a valid probability distribution
    (non-negative, sums to 1) because each component is.
    """
    if n_bins != N_BINS:
        raise ValueError(
            f"n_bins must equal spectrum.N_BINS ({N_BINS}); got {n_bins}."
        )

    if kVp < _REF_KVP[0] - 1e-6 or kVp > _REF_KVP[-1] + 1e-6:
        warnings.warn(
            f"kVp={kVp} outside the [{_REF_KVP[0]}, {_REF_KVP[-1]}] range "
            f"covered by tabulated reference spectra; clamping to nearest."
        )
        kVp = max(_REF_KVP[0], min(_REF_KVP[-1], kVp))

    # Locate the bracketing pair of reference kVp values.
    if kVp <= _REF_KVP[1]:
        lo, hi = _REF_KVP[0], _REF_KVP[1]
    else:
        lo, hi = _REF_KVP[1], _REF_KVP[2]
    t = (kVp - lo) / (hi - lo) if hi > lo else 0.0
    weights = (1.0 - t) * REFERENCE_SPECTRA[lo] + t * REFERENCE_SPECTRA[hi]

    return ENERGIES_KEV.copy(), weights


def mean_energy_keV(kVp: float) -> float:
    """Photon-fluence-weighted mean energy of the spectrum (keV)."""
    energies, weights = get_spectrum(kVp)
    return float((energies * weights).sum())


def hvl_estimate_mm_al(kVp: float, n_iter: int = 40) -> float:
    """Half-value layer in mm of aluminium for the given kVp spectrum.

    Computed numerically: the Al thickness t for which weighted
    transmission through Al equals 0.5. Useful as a sanity check on
    spectrum "hardness" (typical clinical HVL: 80 kVp ~ 3 mm Al,
    100 kVp ~ 4 mm, 120 kVp ~ 5 mm).
    """
    from .mu_lookup import mu
    energies, weights = get_spectrum(kVp)
    mu_al = mu("aluminum", energies)
    # Bisect on transmission == 0.5 over t in [0, 20] mm.
    lo, hi = 0.0, 20.0
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        T = float((weights * np.exp(-mu_al * mid * 0.1)).sum())
        if T > 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
