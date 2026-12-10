from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import Request, urlopen


SP_DUST_URL = "https://portal.nersc.gov/project/cmb/pysm-data/pysm_2/emissivity.txt"
GALPROP_URL = (
    "https://irsa.ipac.caltech.edu/data/Planck/release_2/all-sky-maps/"
    "maps/component-maps/foregrounds/"
    "COM_CompMap_Synchrotron-commander_0256_R2.00.fits"
)
GALPROP_FILENAME = "COM_CompMap_Synchrotron-commander_0256_R2.00.fits"

DATA_DIR = Path(__file__).parent.parent.parent / "data"


def _download(path: Path, url: str) -> Path:
    """Download *url* to *path* atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            request = Request(url, headers={"User-Agent": "pca_healpix data downloader"})
            with urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, temporary)

        os.replace(temporary_path, path)
        return path
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def get_data_file(
    filename: str,
    url: str,
    *,
    source_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    download: bool = True,
) -> Path:
    """Find or download one of the package's optional data files.

    Parameters
    ----------
    filename, url:
        File name and authoritative download URL.
    source_dir:
        Optional checkout-local directory to search first.
    data_dir:
        Optional directory for downloaded data.  If omitted, ``DATA_DIR`` is
        used.
    download:
        If false, never access the network and raise ``FileNotFoundError`` if
        the file is unavailable locally.
    """
    if data_dir is not None:
        target_dir = Path(data_dir).expanduser()
        candidates = [target_dir / filename]
    else:
        candidates = []
        if source_dir is not None:
            candidates.append(Path(source_dir).expanduser() / filename)
        target_dir = DATA_DIR
        candidates.append(target_dir / filename)

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    target_dir.mkdir(parents=True, exist_ok=True)
    target = candidates[0] if data_dir is not None else target_dir / filename
    if not download:
        raise FileNotFoundError(
            f"Required data file {filename!r} was not found. "
            f"Download it from {url} or enable downloading."
        )

    return _download(target, url)


def get_spdust_file(
    *,
    source_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    download: bool = True,
) -> Path:
    """Find or download the SpDust emissivity table."""
    return get_data_file(
        "emissivity.txt",
        SP_DUST_URL,
        source_dir=source_dir,
        data_dir=data_dir,
        download=download,
    )


def get_galprop_file(
    *,
    filename: str = GALPROP_FILENAME,
    source_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    download: bool = True,
) -> Path:
    """Find or download the Planck Commander synchrotron template."""
    url = GALPROP_URL.rsplit("/", 1)[0] + "/" + filename
    return get_data_file(
        filename,
        url,
        source_dir=source_dir,
        data_dir=data_dir,
        download=download,
    )
