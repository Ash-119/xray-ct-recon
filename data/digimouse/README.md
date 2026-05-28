# Digimouse atlas (not committed)

The Digimouse whole-body mouse atlas is **not** redistributed in this repo
due to its licensing. You must download it yourself.

## How to obtain

Source: USC Biomedical Imaging Group — http://neuroimage.usc.edu/Digimouse.html

Place the two files in this directory:

```
data/digimouse/atlas_380x992x208.img   # raw uint8 voxel volume
data/digimouse/atlas_380x992x208.hdr   # ANALYZE 7.5 header
```

These filenames are referenced from `src/phantom.py::load_digimouse`. Adjust
the path argument if you saved them under a different name.

## File format (for sanity-checking)

- Format: ANALYZE 7.5, little-endian, dtype uint8
- Dimensions: nx=380, ny=992, nz=208 (X-fastest in memory)
- Voxel size: 0.1 mm isotropic
- Expected file size: 380 × 992 × 208 = 78,407,680 bytes

## Organ label → material mapping

See `DIGIMOUSE_ORGAN_MAP` in `src/phantom.py`. Some labels are mapped to
approximate substitute materials because ICRU-44 does not provide a direct
entry — these substitutions are documented in code comments and in the
project README's Limitations section.

## Why this is .gitignore'd

`data/digimouse/*.img` and `data/digimouse/*.hdr` are excluded by
`.gitignore` because (a) ~75 MB binary, (b) license redistribution.
