from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np


NormalizeMode = Literal["rms_per_map", "custom"]
InterpMode = Literal["linear_logfreq", "spline_logfreq"]
FitMethod = Literal["svd", "iterative_masked_ls"]
SkyPartition = dict[str, np.ndarray]

@dataclass(slots=True)
class PCAConfig:
    """Configuration for the HEALPix iterative PCA model."""

    n_components: int 
    step_size_eta: float = 1.0
    convergence_tol_frac: float = 1e-4
    max_iter: int = 100
    init_common_sky_min_frac: float = 0.05
    residual_mask_frac: float = 0.01
    normalize_mode: NormalizeMode = "rms_per_map"
    interp_mode: InterpMode = "linear_logfreq"
    fit_method: FitMethod = "svd"
    dtype: str = "float64"
    random_seed: int | None = None
    remove_mean: bool = False
    scale_back_weights: bool = False 
    clusters: SkyPartition | None = None 
    

    def __post_init__(self) -> None:
        if self.n_components <= 0:
            raise ValueError("n_components must be > 0.")
        if not (0.0 < self.step_size_eta <= 1.0):
            raise ValueError("step_size_eta must satisfy 0 < eta <= 1.")
        if self.convergence_tol_frac <= 0:
            raise ValueError("convergence_tol_frac must be > 0.")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be > 0.")
        if not (0.0 <= self.init_common_sky_min_frac <= 1.0):
            raise ValueError("init_common_sky_min_frac must be in [0, 1].")
        if not (0.0 <= self.residual_mask_frac < 1.0):
            raise ValueError("residual_mask_frac must be in [0, 1).")
        if self.fit_method not in ("svd", "iterative_masked_ls"):
            raise ValueError("fit_method must be 'svd' or 'iterative_masked_ls'.")
        if self.clusters is not None:
            if not isinstance(self.clusters, dict) or not all(
                isinstance(v, np.ndarray) for v in self.clusters.values()
            ):
                raise ValueError("clusters must be a dict[str, np.ndarray] of pixel indices.")