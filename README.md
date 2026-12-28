# pca_healpix

Utilities for principal-component analysis of multi-frequency HEALPix maps and for comparing PCA components with astrophysical foreground models.

## Citation

If you use this package in research, please cite the associated preprint:

> Elena de la Hoz, Alan Kogut, David T. Chuss, Danielle Sponseller, and Dylan A. Wolf, “Probing the AME and PAH Connection via Multi-Frequency PCA,” arXiv:2612.15811 [astro-ph.GA] (2026). [arXiv](https://arxiv.org/abs/2612.15811)

The repository also includes this citation in [`CITATION.cff`](CITATION.cff).


## Installation

The package requires Python 3.10 or newer:

```bash
python -m pip install .
```

For development, install the package in editable mode:

```bash
python -m pip install -e .
```

## Quick start

Maps are supplied as an array with shape `(n_frequency, n_pixel)`. Frequencies are in GHz and `valid_mask` is a boolean array with the same shape as `maps`.

```python
import numpy as np

from pca_healpix import MapDataset, PCAConfig, fit_pca

maps = np.asarray([...])             # shape: (n_frequency, n_pixel)
freqs = np.asarray([...])            # GHz
valid = np.isfinite(maps)

dataset = MapDataset(
    maps=maps,
    freqs_GHz=freqs,
    valid_mask=valid,
)

result = fit_pca(dataset, PCAConfig(n_components=3))
```

See the docstrings in `dataset.py`, `config.py`, `fit.py`, and `results.py` for input conventions and result fields.

## Tutorial

The repository includes a small end-to-end notebook at [`examples/tutorial_pysm_pca.ipynb`](examples/tutorial_pysm_pca.ipynb), with the equivalent runnable script at [`examples/tutorial_pysm_pca.py`](examples/tutorial_pysm_pca.py). It generates noiseless `nside=64` PySM `s1` synchrotron and `d1` thermal-dust intensity maps at Haslam 408 MHz, the five WMAP bands, and the nine Planck frequencies, fits eight PCA components, plots the eigenvalues/eigenvectors and component maps, and compares the result with a parametric model used.

## Optional external data

The repository does not distribute the Planck or PySM data files. They are downloaded only if a model that needs them is used.

Files are placed in the project `data/` directory:

- `emissivity.txt` for the SpDust/AME model
- `COM_CompMap_Synchrotron-commander_0256_R2.00.fits` for the Galprop synchrotron model

You can download them explicitly:

```python
from pca_healpix import get_galprop_file, get_spdust_file

get_spdust_file()
get_galprop_file()
```

The files are also downloaded lazily when the corresponding model is evaluated. To require local files and prevent network access, use `download=False` with the data helpers.

The data sources are:

- Planck PR2 Commander products: <https://irsa.ipac.caltech.edu/data/Planck/release_2/ancillary-data/HFI_Products.html>
- PySM/SpDust emissivity table: <https://portal.nersc.gov/project/cmb/pysm-data/pysm_2/emissivity.txt>

Please follow the source projects' attribution and citation requirements when using those data.


## License

The code is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE).

