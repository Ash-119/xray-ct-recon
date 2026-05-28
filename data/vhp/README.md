# Visible Human Project CT (not committed)

The Visible Human Project (VHP) CT dataset is **not** redistributed in this
repo. It is provided by the U.S. National Library of Medicine (NLM) and is
freely available for research use after agreeing to the NLM license.

This dataset is used by `notebooks/06_real_human_ct.ipynb` to demonstrate
the reconstruction pipeline on a real human CT volume (as opposed to the
synthetic Shepp-Logan / Derenzo / Digimouse phantoms used elsewhere).

## How to obtain

Project page:
  https://www.nlm.nih.gov/research/visible/visible_human.html

Direct dataset access (NLM Data Discovery / FTP, registration required):
  https://www.nlm.nih.gov/databases/download/vhp.html

Both the Visible Male and Visible Female CT volumes are usable. The male
dataset is most commonly cited (1mm slice spacing, 0.94 × 0.94 mm in-plane
for the standard thorax slabs).

## What to place here

The notebook expects a NIfTI volume (preferred) or a DICOM series:

Preferred — single NIfTI volume:
```
data/vhp/vhp_male_thorax.nii.gz       # e.g. thorax slab, ~50-200 slices
```

Alternative — DICOM series:
```
data/vhp/dicom/                        # folder of .dcm files
```

`src/vhp_loader.py` (added in Stage 6) will handle either format and convert
Hounsfield Units to linear attenuation coefficient `µ` at the chosen
reconstruction energy.

## Hounsfield Unit → µ conversion

```
µ(E) = µ_water(E) * (1 + HU / 1000)
```

`µ_water(E)` is taken from the NIST XCOM table in `data/nist_xcom/water.csv`
via `src/mu_lookup.py::mu("water", E_keV)`.

## File size

A full Visible Male CT volume is several GB. A thorax slab subset suitable
for a CBCT demo is typically 50-200 MB. Either way, **do not commit it**:
`data/vhp/*.dcm`, `*.nii`, and `*.nii.gz` are excluded by `.gitignore`.
