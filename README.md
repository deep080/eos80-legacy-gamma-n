# eos80-legacy-gamma-n

Neutral density `gamma_n` (Jackett & McDougall, 1997) in **pure Python/NumPy** —
a drop-in replacement for the TEOS-10 MATLAB function `eos80_legacy_gamma_n`.
No MATLAB installation, MATLAB engine, or license is required.

The package contains the complete port of the EOS-80 legacy `gamma_n` toolbox
(version 3.05.10) and its bundled global reference look-up table.

## Install

Directly from GitHub (no MATLAB needed):

```bash
pip install git+https://github.com/deep080/eos80-legacy-gamma-n.git
```

From a downloaded copy of this repository (folder or zip containing `pyproject.toml`):

```bash
pip install .
```

For editable development use: `pip install -e .`.

Optional `gsw` dependency, only for `gamma_n_from_SA_CT` (TEOS-10 inputs):

```bash
pip install "eos80-legacy-gamma-n[teos10] @ git+https://github.com/deep080/eos80-legacy-gamma-n.git"
# or, from a local copy:  pip install ".[teos10]"
```

## Usage

EOS-80 inputs (identical signature to the MATLAB function):

```python
import numpy as np
from eos80_legacy_gamma_n import gamma_n

SP  = np.array([35.066, 34.851, 34.579])  # Practical Salinity [unitless]
t   = np.array([12.25, 10.54, 2.78])      # in-situ temperature (ITS-90) [deg C]
p   = np.array([1.0, 291.0, 1647.0])      # sea pressure [dbar]
lon = 187.317                             # degrees east (0..360 or -180..180)
lat = -41.6667                            # degrees north (-90..90)

g = gamma_n(SP, t, p, lon, lat)           # neutral density [kg m^-3], shape of SP
```

`SP` and `t` must have the same shape; `p`, `lon` and `lat` may be scalars or
arrays of the same shape. Values outside `0 <= SP <= 42`, `-2.5 <= t <= 40 °C`,
`0 <= p <= 10000 dbar`, `-80 <= lat <= 64` (or over land) return `NaN`.
Negative longitudes are converted to 0..360 automatically.

If your data are already in TEOS-10 variables (Absolute Salinity `SA` and
Conservative Temperature `CT`) use the convenience wrapper, which converts
them to `SP` and in-situ `t` with `gsw` before calling `gamma_n`:

```python
from eos80_legacy_gamma_n import gamma_n_from_SA_CT
g = gamma_n_from_SA_CT(SA, CT, p, lon, lat)
```

> **Note:** `gamma_n(SP, t, p, lon, lat)` expects *in-situ* temperature `t`.
> Passing `CT` directly as `t` reproduces what `ts.ipynb` previously computed
> through MATLAB, but is not strictly EOS-80-consistent; prefer
> `gamma_n_from_SA_CT` for new work.

## Running the built-in check / tests

```bash
python -m eos80_legacy_gamma_n           # EOS-80 check values + 24-point gamma_n profile
python -m unittest discover -s tests     # automated test suite
```

The 24 reference values shipped with `eos80_legacy_gamma_n_check_function.m`
are reproduced exactly (max difference `0.0` kg m^-3; the toolbox's tolerance
is `1e-6`).

## Accuracy and compatibility

Validated against MATLAB R2026a running the original `eos80_legacy_gamma_n`
on **1,636,735 samples** (all inputs from `ts.ipynb` plus global random,
extrapolation, Panama-barrier and domain-edge cases):

- Maximum absolute difference: **3e-13 kg m^-3** (floating-point precision).
- Identical `NaN` patterns, zero mismatches.
- Faster than MATLAB (e.g. ~59 s vs ~79 s for a 1000×1000 TS grid).

To stay bit-compatible with the MATLAB original, the port deliberately mirrors
its scalar-pressure indexing quirk in `eos80_legacy_sigma`, and chunks inputs
in blocks of 1,000,000 samples (`eos80_legacy_gamma_n.core._CHUNK`), which
matches MATLAB's batching on the notebook's TS grids.

To regenerate the bundled `.npz` look-up table from the original MATLAB
`eos80_legacy_gamma_n_data.mat`:

```python
from eos80_legacy_gamma_n import build_data_file
build_data_file(r"path\to\eos80_legacy_gamma_n_data.mat")
```

## Sharing this package

Everything needed lives in this folder:

```
pyproject.toml
README.md
NOTICE.md
eos80_legacy_gamma_n/
    __init__.py
    __main__.py
    core.py
    eos80_legacy_gamma_n_data.npz
tests/
    test_gamma_n.py
```

- **GitHub (this repository):** `pip install git+https://github.com/deep080/eos80-legacy-gamma-n.git`.
- **Zip / copy:** zip these files (with `pyproject.toml` at the archive root)
  and send it; the recipient runs `pip install <archive>.zip`.
- **Wheel / PyPI:** `pip wheel --no-deps . -w dist` builds a wheel; upload with
  `twine upload dist/*` if you want `pip install eos80-legacy-gamma-n` from
  PyPI (choose a free package name and check the TEOS-10 terms first — see
  `NOTICE.md`).

See `NOTICE.md` for attribution to the original TEOS-10 authors and references.
