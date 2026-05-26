from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import re

import healpy as hp
import numpy as np


def _coerce_path_with_npz_suffix(path: str | Path) -> Path:
    resolved = Path(path)
    if resolved.suffix != ".npz":
        resolved = resolved.with_suffix(".npz")
    return resolved


def _coerce_pickled_mapping(value: np.ndarray | dict[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    return value.item()


def _slugify_cluster_name(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return slug or "cluster"


@dataclass(slots=True)
class HealpixPCAResult:
    """Fitted matrices and artifacts from iterative HEALPix PCA."""

    freqs_GHz: np.ndarray
    M: np.ndarray
    S: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    singular_values: np.ndarray
    norm_per_freq: np.ndarray
    reconstruction: np.ndarray
    residuals: np.ndarray
    cost_history: list[float] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False
    final_masks: np.ndarray | None = None
    fit_metrics: dict[str, Any] = field(default_factory=dict)
    map_weights: np.ndarray | None = None  # NEW: 1D (N_nu) or 2D (N_pix, N_nu) / (N_nu, N_pix)

    @classmethod
    def from_npz(cls, npz_path: str | Path) -> HealpixPCAResult:
        with np.load(npz_path, allow_pickle=True) as d:
            data = {k: d[k] for k in d.files}

        result_type = str(data.get("result_type", np.asarray("healpix")).item())
        if result_type != "healpix":
            raise ValueError(
                f"{npz_path} stores a '{result_type}' result. "
                "Use load_pca_result_npz() or the matching result class instead."
            )
        return cls._from_dict(data, prefix="")

    def to_npz(self, npz_path: str | Path, compressed: bool = True) -> None:
        npz_path = _coerce_path_with_npz_suffix(npz_path)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        save_dict = self._to_dict(prefix="")

        if compressed:
            np.savez_compressed(npz_path, **save_dict)
        else:
            np.savez(npz_path, **save_dict)

    def with_full_sky_layout(
        self,
        pixel_indices: np.ndarray,
        n_pix_full: int,
        unseen: float = hp.UNSEEN,
    ) -> HealpixPCAResult:
        pixel_indices = np.asarray(pixel_indices, dtype=int)
        n_components = self.M.shape[1]
        n_freq = self.freqs_GHz.size

        M_full = np.full((n_pix_full, n_components), unseen, dtype=self.M.dtype)
        M_full[pixel_indices] = self.M

        reconstruction_full = np.full((n_freq, n_pix_full), unseen, dtype=self.reconstruction.dtype)
        reconstruction_full[:, pixel_indices] = self.reconstruction

        residuals_full = np.full((n_freq, n_pix_full), unseen, dtype=self.residuals.dtype)
        residuals_full[:, pixel_indices] = self.residuals

        if self.final_masks is None:
            final_masks_full = None
        else:
            final_masks_full = np.zeros((n_freq, n_pix_full), dtype=bool)
            final_masks_full[:, pixel_indices] = self.final_masks[:, pixel_indices] if self.final_masks.shape[1] == n_pix_full else self.final_masks

        if self.S.ndim == 3:
            S_full = np.full((self.S.shape[0], self.S.shape[1], n_pix_full), np.nan, dtype=self.S.dtype)
            S_full[:, :, pixel_indices] = self.S
        else:
            S_full = self.S.copy()

        # Process map_weights
        map_weights_full = None
        if self.map_weights is not None:
            if self.map_weights.ndim == 1:
                map_weights_full = self.map_weights.copy()
            else:
                # 2D weights: Figure out if shape is (N_pix, N_nu) or (N_nu, N_pix)
                map_weights_full = np.full_like(self.map_weights, unseen, shape=
                    (n_pix_full, n_freq) if self.map_weights.shape[0] == len(pixel_indices) else (n_freq, n_pix_full)
                )
                if self.map_weights.shape[0] == len(pixel_indices):
                    map_weights_full[pixel_indices, :] = self.map_weights
                else:
                    map_weights_full[:, pixel_indices] = self.map_weights

        return HealpixPCAResult(
            freqs_GHz=self.freqs_GHz,
            M=M_full,
            S=S_full,
            eigenvalues=self.eigenvalues.copy(),
            eigenvectors=self.eigenvectors.copy(),
            singular_values=self.singular_values.copy(),
            norm_per_freq=self.norm_per_freq.copy(),
            reconstruction=reconstruction_full,
            residuals=residuals_full,
            cost_history=list(self.cost_history),
            n_iter=self.n_iter,
            converged=self.converged,
            final_masks=final_masks_full,
            fit_metrics=dict(self.fit_metrics),
            map_weights=map_weights_full,
        )

    def _to_dict(self, prefix: str) -> dict[str, Any]:
        p = prefix
        data: dict[str, Any] = {
            f"{p}result_type": np.asarray("healpix"),
            f"{p}freqs_GHz": self.freqs_GHz,
            f"{p}M": self.M,
            f"{p}S": self.S,
            f"{p}eigenvalues": self.eigenvalues,
            f"{p}eigenvectors": self.eigenvectors,
            f"{p}singular_values": self.singular_values,
            f"{p}norm_per_freq": self.norm_per_freq,
            f"{p}reconstruction": self.reconstruction,
            f"{p}residuals": self.residuals,
            f"{p}cost_history": np.asarray(self.cost_history, dtype=float),
            f"{p}n_iter": np.asarray(self.n_iter),
            f"{p}converged": np.asarray(self.converged),
        }
        if self.final_masks is not None:
            data[f"{p}final_masks"] = self.final_masks
        if self.fit_metrics:
            data[f"{p}fit_metrics"] = np.array(self.fit_metrics)
        if self.map_weights is not None:
            data[f"{p}map_weights"] = self.map_weights
        return data

    @classmethod
    def _from_dict(cls, data: dict[str, Any], prefix: str) -> HealpixPCAResult:
        p = prefix
        return cls(
            freqs_GHz=data[f"{p}freqs_GHz"],
            M=data[f"{p}M"],
            S=data[f"{p}S"],
            eigenvalues=data[f"{p}eigenvalues"],
            eigenvectors=data[f"{p}eigenvectors"],
            singular_values=data[f"{p}singular_values"],
            norm_per_freq=data[f"{p}norm_per_freq"],
            reconstruction=data[f"{p}reconstruction"],
            residuals=data[f"{p}residuals"],
            cost_history=data[f"{p}cost_history"].tolist() if f"{p}cost_history" in data else [],
            n_iter=int(data[f"{p}n_iter"]) if f"{p}n_iter" in data else 0,
            converged=bool(data[f"{p}converged"]) if f"{p}converged" in data else False,
            final_masks=data.get(f"{p}final_masks"),
            fit_metrics=_coerce_pickled_mapping(data.get(f"{p}fit_metrics")),
            map_weights=data.get(f"{p}map_weights"),
        )

@dataclass(slots=True)
class MaskedPCAResult:
    """
    PCA results for a sky partitioned by identical frequency-mask patterns.

    Each case stores an independent PCA fit for the pixels sharing the same
    valid-frequency combination. Full-sky arrays are assembled lazily from the
    per-case payloads when requested.
    """

    freqs_GHz: np.ndarray
    n_pix_full: int
    case_results: dict[str, HealpixPCAResult] | None = None
    case_training_indices: dict[str, np.ndarray] | None = None
    case_frequency_masks: dict[str, np.ndarray] | None = None
    cost_history: list[float] = field(default_factory=list)
    n_iter: int = 0
    converged: bool = False
    fit_metrics: dict[str, Any] = field(default_factory=dict)
    _case_names: tuple[str, ...] = field(default_factory=tuple, repr=False)
    _M_cache: np.ndarray | None = field(default=None, repr=False)
    _reconstruction_cache: np.ndarray | None = field(default=None, repr=False)
    _residuals_cache: np.ndarray | None = field(default=None, repr=False)
    _final_masks_cache: np.ndarray | None = field(default=None, repr=False)
    _map_weights_cache: np.ndarray | None = field(default=None, repr=False)
    _S_cache: np.ndarray | None = field(default=None, repr=False)
    _eigenvalues_cache: np.ndarray | None = field(default=None, repr=False)
    _singular_values_cache: np.ndarray | None = field(default=None, repr=False)
    _eigenvectors_cache: np.ndarray | None = field(default=None, repr=False)
    _norm_per_freq_cache: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        payloads = (self.case_results, self.case_training_indices, self.case_frequency_masks)
        if any(value is None for value in payloads) and not all(value is None for value in payloads):
            raise ValueError("case_results, case_training_indices, and case_frequency_masks must either all be set or all be None.")
        if self.case_results is not None:
            names = set(self.case_results)
            if names != set(self.case_training_indices):
                raise ValueError("case_results and case_training_indices must contain the same case names.")
            if names != set(self.case_frequency_masks):
                raise ValueError("case_results and case_frequency_masks must contain the same case names.")
            self._case_names = tuple(self.case_results.keys()) if not self._case_names else tuple(self._case_names)
        elif not self._case_names:
            self._case_names = tuple()

    @property
    def case_names(self) -> list[str]:
        if self.case_results is not None:
            return list(self.case_results.keys())
        return list(self._case_names)

    @property
    def n_cases(self) -> int:
        return len(self.case_names)

    @property
    def has_case_payloads(self) -> bool:
        return (
            self.case_results is not None
            and self.case_training_indices is not None
            and self.case_frequency_masks is not None
        )

    def get_S(self, case_name: str) -> np.ndarray:
        return self._require_case_results()[case_name].S

    def get_eigenvalues(self, case_name: str) -> np.ndarray:
        return self._require_case_results()[case_name].eigenvalues

    def get_training_indices(self, case_name: str) -> np.ndarray:
        return self._require_case_training_indices()[case_name]

    def with_full_sky_layout(
        self,
        pixel_indices: np.ndarray,
        n_pix_full: int,
    ) -> MaskedPCAResult:
        """
        Return a copy of the masked result lifted to a larger full-sky layout.

        `pixel_indices` maps the local pixel positions used by this result into
        the target full-sky pixel indices.
        """
        pixel_indices = np.asarray(pixel_indices, dtype=int)
        case_training_indices_full = {
            case_name: pixel_indices[np.asarray(local_idx, dtype=int)]
            for case_name, local_idx in self._require_case_training_indices().items()
        }
        return MaskedPCAResult(
            freqs_GHz=self.freqs_GHz,
            n_pix_full=n_pix_full,
            case_results=self._require_case_results(),
            case_training_indices=case_training_indices_full,
            case_frequency_masks={
                name: np.asarray(mask, dtype=bool).copy()
                for name, mask in self._require_case_frequency_masks().items()
            },
            cost_history=list(self.cost_history),
            n_iter=self.n_iter,
            converged=self.converged,
            fit_metrics=dict(self.fit_metrics),
            _case_names=tuple(self.case_names),
        )

    @property
    def M(self) -> np.ndarray:
        if self._M_cache is None:
            self.assemble_full_sky()
        return self._M_cache

    @property
    def reconstruction(self) -> np.ndarray:
        if self._reconstruction_cache is None:
            self.assemble_full_sky()
        return self._reconstruction_cache

    @property
    def residuals(self) -> np.ndarray:
        if self._residuals_cache is None:
            self.assemble_full_sky()
        return self._residuals_cache

    @property
    def final_masks(self) -> np.ndarray:
        if self._final_masks_cache is None:
            self.assemble_full_sky()
        return self._final_masks_cache

    @property
    def S(self) -> np.ndarray:
        if self._S_cache is None:
            self.assemble_full_sky()
        return self._S_cache

    @property
    def eigenvalues(self) -> np.ndarray:
        if self._eigenvalues_cache is None:
            self.stack_case_spectra()
        return self._eigenvalues_cache

    @property
    def singular_values(self) -> np.ndarray:
        if self._singular_values_cache is None:
            self.stack_case_spectra()
        return self._singular_values_cache

    @property
    def eigenvectors(self) -> np.ndarray:
        if self._eigenvectors_cache is None:
            self.stack_case_spectra()
        return self._eigenvectors_cache

    @property
    def norm_per_freq(self) -> np.ndarray:
        if self._norm_per_freq_cache is None:
            self.stack_case_spectra()
        return self._norm_per_freq_cache

    @property
    def map_weights(self) -> np.ndarray | None:
        if self._map_weights_cache is None:
            self.assemble_full_sky()
        return self._map_weights_cache

    def assemble_full_sky(self) -> dict[str, np.ndarray]:
        if all(cache is not None for cache in (
            self._M_cache, self._S_cache, self._reconstruction_cache,
            self._residuals_cache, self._final_masks_cache,
        )):
            return {
                "M": self._M_cache, "S": self._S_cache, "reconstruction": self._reconstruction_cache,
                "residuals": self._residuals_cache, "final_masks": self._final_masks_cache, "map_weights": self._map_weights_cache
            }

        case_results = self._require_case_results()
        case_training_indices = self._require_case_training_indices()
        
        first_result = case_results[self.case_names[0]]
        n_components = first_result.M.shape[1]
        dtype = first_result.M.dtype

        M_full = np.full((self.n_pix_full, n_components), hp.UNSEEN, dtype=dtype)
        S_full = np.full((n_components, self.freqs_GHz.size, self.n_pix_full), hp.UNSEEN, dtype=dtype)
        reconstruction = np.full((self.freqs_GHz.size, self.n_pix_full), hp.UNSEEN, dtype=dtype)
        residuals = np.full((self.freqs_GHz.size, self.n_pix_full), hp.UNSEEN, dtype=dtype)
        final_masks = np.zeros((self.freqs_GHz.size, self.n_pix_full), dtype=bool)
        
        # Determine map_weights shape if present
        map_weights = None
        has_weights = first_result.map_weights is not None
        if has_weights:
            if first_result.map_weights.ndim == 1:
                map_weights = first_result.map_weights.copy()
            else:
                is_npix_first = first_result.map_weights.shape[0] not in (self.freqs_GHz.size, 1) # Simple heuristic
                if is_npix_first:
                    map_weights = np.full((self.n_pix_full, self.freqs_GHz.size), hp.UNSEEN, dtype=first_result.map_weights.dtype)
                else:
                    map_weights = np.full((self.freqs_GHz.size, self.n_pix_full), hp.UNSEEN, dtype=first_result.map_weights.dtype)

        for case_name in self.case_names:
            pix_idx = np.asarray(case_training_indices[case_name], dtype=int)
            result = case_results[case_name]
            
            M_full[pix_idx] = result.M[pix_idx] if result.M.shape[0] == self.n_pix_full else result.M
            
            if result.S.ndim == 3:
                S_full[:, :, pix_idx] = result.S[:, :, pix_idx] if result.S.shape[2] == self.n_pix_full else result.S
            else:
                S_full[:, :, pix_idx] = result.S[:, :, None]
                
            reconstruction[:, pix_idx] = result.reconstruction[:, pix_idx] if result.reconstruction.shape[1] == self.n_pix_full else result.reconstruction
            residuals[:, pix_idx] = result.residuals[:, pix_idx] if result.residuals.shape[1] == self.n_pix_full else result.residuals
            
            if result.final_masks is not None:
                final_masks[:, pix_idx] = result.final_masks[:, pix_idx] if result.final_masks.shape[1] == self.n_pix_full else result.final_masks

            if has_weights and result.map_weights is not None and result.map_weights.ndim == 2:
                if map_weights.shape[0] == self.n_pix_full:
                    map_weights[pix_idx, :] = result.map_weights[pix_idx, :] if result.map_weights.shape[0] == self.n_pix_full else result.map_weights
                else:
                    map_weights[:, pix_idx] = result.map_weights[:, pix_idx] if result.map_weights.shape[1] == self.n_pix_full else result.map_weights

        self._M_cache, self._S_cache, self._reconstruction_cache = M_full, S_full, reconstruction
        self._residuals_cache, self._final_masks_cache, self._map_weights_cache = residuals, final_masks, map_weights
        
        return {
            "M": M_full, "S": S_full, "reconstruction": reconstruction,
            "residuals": residuals, "final_masks": final_masks, "map_weights": map_weights
        }

    def stack_case_spectra(self) -> dict[str, np.ndarray]:
        """Stack case-level spectral arrays in case order and cache them."""
        if all(
            cache is not None
            for cache in (
                self._eigenvalues_cache,
                self._singular_values_cache,
                self._eigenvectors_cache,
                self._norm_per_freq_cache,
            )
        ):
            return {
                "eigenvalues": self._eigenvalues_cache,
                "singular_values": self._singular_values_cache,
                "eigenvectors": self._eigenvectors_cache,
                "norm_per_freq": self._norm_per_freq_cache,
            }

        case_results = self._require_case_results()
        ordered_results = [case_results[name] for name in self.case_names]

        self._eigenvalues_cache = np.stack([result.eigenvalues for result in ordered_results])
        self._singular_values_cache = np.stack([result.singular_values for result in ordered_results])
        self._eigenvectors_cache = np.stack([result.eigenvectors for result in ordered_results])
        self._norm_per_freq_cache = np.stack([result.norm_per_freq for result in ordered_results])
        return {
            "eigenvalues": self._eigenvalues_cache,
            "singular_values": self._singular_values_cache,
            "eigenvectors": self._eigenvectors_cache,
            "norm_per_freq": self._norm_per_freq_cache,
        }

    def to_npz(self, npz_path: str | Path, compressed: bool = True) -> None:
        """Save the masked-result payload to a single `.npz` file."""
        npz_path = _coerce_path_with_npz_suffix(npz_path)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        save_dict = self._to_dict(prefix="")

        if compressed:
            np.savez_compressed(npz_path, **save_dict)
        else:
            np.savez(npz_path, **save_dict)

    @classmethod
    def from_npz(cls, npz_path: str | Path) -> MaskedPCAResult:
        """Load a masked-result payload from a `.npz` file."""
        with np.load(npz_path, allow_pickle=True) as d:
            data = {k: d[k] for k in d.files}
        result_type = str(data.get("result_type", np.asarray("healpix")).item())
        if result_type != "masked":
            raise ValueError(
                f"{npz_path} stores a '{result_type}' result. "
                "Use load_pca_result_npz() or the matching result class instead."
            )
        return cls._from_dict(data, prefix="")

    def _to_dict(self, prefix: str) -> dict[str, Any]:
        """Serialise the full masked-result payload to a flat dict."""
        p = prefix
        case_results = self._require_case_results()
        case_training_indices = self._require_case_training_indices()
        case_frequency_masks = self._require_case_frequency_masks()
        data: dict[str, Any] = {
            f"{p}result_type": np.asarray("masked"),
            f"{p}freqs_GHz": self.freqs_GHz,
            f"{p}n_pix_full": np.asarray(self.n_pix_full),
            f"{p}case_names": np.asarray(self.case_names, dtype=object),
            f"{p}cost_history": np.asarray(self.cost_history, dtype=float),
            f"{p}n_iter": np.asarray(self.n_iter),
            f"{p}converged": np.asarray(self.converged),
        }
        if self.fit_metrics:
            data[f"{p}fit_metrics"] = np.array(self.fit_metrics)

        for idx, case_name in enumerate(self.case_names):
            case_prefix = f"{p}case_{idx:04d}__"
            data[f"{case_prefix}name"] = np.asarray(case_name)
            data[f"{case_prefix}training_pixel_indices"] = np.asarray(
                case_training_indices[case_name], dtype=int
            )
            data[f"{case_prefix}frequency_mask"] = np.asarray(case_frequency_masks[case_name], dtype=bool)
            data.update(case_results[case_name]._to_dict(prefix=case_prefix))
        return data

    @classmethod
    def _from_dict(cls, data: dict[str, Any], prefix: str) -> MaskedPCAResult:
        p = prefix
        case_names = [str(name) for name in data[f"{p}case_names"].tolist()]
        case_results: dict[str, HealpixPCAResult] = {}
        case_training_indices: dict[str, np.ndarray] = {}
        case_frequency_masks: dict[str, np.ndarray] = {}

        for idx, case_name in enumerate(case_names):
            case_prefix = f"{p}case_{idx:04d}__"
            resolved_name = (
                str(data[f"{case_prefix}name"].item())
                if f"{case_prefix}name" in data
                else case_name
            )
            case_results[resolved_name] = HealpixPCAResult._from_dict(data, prefix=case_prefix)
            case_training_indices[resolved_name] = np.asarray(
                data[f"{case_prefix}training_pixel_indices"], dtype=int
            )
            case_frequency_masks[resolved_name] = np.asarray(
                data[f"{case_prefix}frequency_mask"], dtype=bool
            )

        return cls(
            freqs_GHz=data[f"{p}freqs_GHz"],
            n_pix_full=int(data[f"{p}n_pix_full"]),
            case_results=case_results,
            case_training_indices=case_training_indices,
            case_frequency_masks=case_frequency_masks,
            cost_history=data[f"{p}cost_history"].tolist() if f"{p}cost_history" in data else [],
            n_iter=int(data[f"{p}n_iter"]) if f"{p}n_iter" in data else 0,
            converged=bool(data[f"{p}converged"]) if f"{p}converged" in data else False,
            fit_metrics=_coerce_pickled_mapping(data.get(f"{p}fit_metrics")),
            _case_names=tuple(case_names),
        )

    def _require_case_results(self) -> dict[str, HealpixPCAResult]:
        if self.case_results is None:
            raise ValueError(
                "Per-case payloads are not available in this object. "
                "Load from a masked-result file to access individual case results."
            )
        return self.case_results

    def _require_case_training_indices(self) -> dict[str, np.ndarray]:
        if self.case_training_indices is None:
            raise ValueError(
                "Case training indices are not available in this object. "
                "Load from a masked-result file to inspect the training pixel sets."
            )
        return self.case_training_indices

    def _require_case_frequency_masks(self) -> dict[str, np.ndarray]:
        if self.case_frequency_masks is None:
            raise ValueError(
                "Case frequency masks are not available in this object. "
                "Load from a masked-result file to inspect the case definitions."
            )
        return self.case_frequency_masks


PCAFitResult = HealpixPCAResult | MaskedPCAResult


def _pca_result_to_dict(result: PCAFitResult, prefix: str) -> dict[str, Any]:
    return result._to_dict(prefix=prefix)


def _pca_result_from_dict(data: dict[str, Any], prefix: str) -> PCAFitResult:
    result_type = str(data.get(f"{prefix}result_type", np.asarray("healpix")).item())
    if result_type == "masked":
        return MaskedPCAResult._from_dict(data, prefix=prefix)
    return HealpixPCAResult._from_dict(data, prefix=prefix)


def load_pca_result_npz(npz_path: str | Path) -> PCAFitResult | ClusteredPCAResult:
    """
    Load any PCA result written by the current code from a `.npz` file.
    """
    npz_path = _coerce_path_with_npz_suffix(npz_path)
    with np.load(npz_path, allow_pickle=True) as f:
        data = {k: f[k] for k in f.files}

    if "cluster_files" in data:
        return ClusteredPCAResult.from_npz(npz_path)
    return _pca_result_from_dict(data, prefix="")


@dataclass(slots=True)
class ClusteredPCAResult:
    """
    PCA results for a sky partitioned into independent clusters.

    Cluster-level results remain the source of truth. Combined full-sky
    maps are assembled lazily from those per-cluster payloads when requested,
    while fixed-shape summaries are stacked in cluster order.
    """

    freqs_GHz: np.ndarray
    n_pix_full: int
    cluster_results: dict[str, PCAFitResult] | None = None
    cluster_indices: dict[str, np.ndarray] | None = None
    fit_metrics: dict[str, Any] = field(default_factory=dict)
    _cluster_names: tuple[str, ...] = field(default_factory=tuple, repr=False)
    _M_cache: np.ndarray | None = field(default=None, repr=False)
    _reconstruction_cache: np.ndarray | None = field(default=None, repr=False)
    _residuals_cache: np.ndarray | None = field(default=None, repr=False)
    _final_masks_cache: np.ndarray | None = field(default=None, repr=False)
    _map_weights_cache: np.ndarray | None = field(default=None, repr=False)
    _S_cache: np.ndarray | None = field(default=None, repr=False)
    _eigenvalues_cache: np.ndarray | None = field(default=None, repr=False)
    _singular_values_cache: np.ndarray | None = field(default=None, repr=False)
    _eigenvectors_cache: np.ndarray | None = field(default=None, repr=False)
    _norm_per_freq_cache: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if (self.cluster_results is None) != (self.cluster_indices is None):
            raise ValueError("cluster_results and cluster_indices must either both be set or both be None.")
        if self.cluster_results is not None and self.cluster_indices is not None:
            if set(self.cluster_results) != set(self.cluster_indices):
                raise ValueError("cluster_results and cluster_indices must contain the same cluster names.")
            if not self._cluster_names:
                self._cluster_names = tuple(self.cluster_results.keys())
            else:
                self._cluster_names = tuple(self._cluster_names)
        elif not self._cluster_names:
            self._cluster_names = tuple()

    @property
    def cluster_names(self) -> list[str]:
        if self.cluster_results is not None:
            return list(self.cluster_results.keys())
        return list(self._cluster_names)

    @property
    def n_clusters(self) -> int:
        return len(self.cluster_names)

    @property
    def has_cluster_payloads(self) -> bool:
        return self.cluster_results is not None and self.cluster_indices is not None

    def get_S(self, cluster_name: str) -> np.ndarray:
        return self._require_cluster_results()[cluster_name].S

    def get_eigenvalues(self, cluster_name: str) -> np.ndarray:
        return self._require_cluster_results()[cluster_name].eigenvalues

    @property
    def M(self) -> np.ndarray:
        if self._M_cache is None:
            self.assemble_full_sky()
        return self._M_cache

    @property
    def reconstruction(self) -> np.ndarray:
        if self._reconstruction_cache is None:
            self.assemble_full_sky()
        return self._reconstruction_cache

    @property
    def residuals(self) -> np.ndarray:
        if self._residuals_cache is None:
            self.assemble_full_sky()
        return self._residuals_cache

    @property
    def final_masks(self) -> np.ndarray:
        if self._final_masks_cache is None:
            self.assemble_full_sky()
        return self._final_masks_cache

    @property
    def S(self) -> np.ndarray:
        if self._S_cache is None:
            self.assemble_full_sky()
        return self._S_cache

    @property
    def eigenvalues(self) -> np.ndarray:
        if self._eigenvalues_cache is None:
            self.stack_cluster_spectra()
        return self._eigenvalues_cache

    @property
    def singular_values(self) -> np.ndarray:
        if self._singular_values_cache is None:
            self.stack_cluster_spectra()
        return self._singular_values_cache

    @property
    def eigenvectors(self) -> np.ndarray:
        if self._eigenvectors_cache is None:
            self.stack_cluster_spectra()
        return self._eigenvectors_cache

    @property
    def norm_per_freq(self) -> np.ndarray:
        if self._norm_per_freq_cache is None:
            self.stack_cluster_spectra()
        return self._norm_per_freq_cache

    @property
    def map_weights(self) -> np.ndarray | None:
        if self._map_weights_cache is None:
            self.assemble_full_sky()
        return self._map_weights_cache

    def assemble_full_sky(self) -> dict[str, np.ndarray]:
        if all(cache is not None for cache in (
            self._M_cache, self._S_cache, self._reconstruction_cache,
            self._residuals_cache, self._final_masks_cache,
        )):
            return {
                "M": self._M_cache, "S": self._S_cache, "reconstruction": self._reconstruction_cache,
                "residuals": self._residuals_cache, "final_masks": self._final_masks_cache, "map_weights": self._map_weights_cache
            }

        cluster_results = self._require_cluster_results()
        cluster_indices = self._require_cluster_indices()
        
        first_result = cluster_results[self.cluster_names[0]]
        n_components = first_result.M.shape[1]
        dtype = first_result.M.dtype

        M_full = np.full((self.n_pix_full, n_components), hp.UNSEEN, dtype=dtype)
        S_full = np.full((n_components, self.freqs_GHz.size, self.n_pix_full), hp.UNSEEN, dtype=dtype)
        reconstruction = np.full((self.freqs_GHz.size, self.n_pix_full), hp.UNSEEN, dtype=dtype)
        residuals = np.full((self.freqs_GHz.size, self.n_pix_full), hp.UNSEEN, dtype=dtype)
        final_masks = np.zeros((self.freqs_GHz.size, self.n_pix_full), dtype=bool)
        
        map_weights = None
        has_weights = hasattr(first_result, "map_weights") and first_result.map_weights is not None
        if has_weights:
            if first_result.map_weights.ndim == 1:
                map_weights = first_result.map_weights.copy()
            else:
                is_npix_first = first_result.map_weights.shape[0] not in (self.freqs_GHz.size, 1)
                if is_npix_first:
                    map_weights = np.full((self.n_pix_full, self.freqs_GHz.size), hp.UNSEEN, dtype=first_result.map_weights.dtype)
                else:
                    map_weights = np.full((self.freqs_GHz.size, self.n_pix_full), hp.UNSEEN, dtype=first_result.map_weights.dtype)

        for cluster_name in self.cluster_names:
            pix_idx = np.asarray(cluster_indices[cluster_name], dtype=int)
            result = cluster_results[cluster_name]
            
            M_full[pix_idx] = result.M
            if result.S.ndim == 3:
                S_full[:, :, pix_idx] = result.S
            else:
                S_full[:, :, pix_idx] = result.S[:, :, None]
            
            reconstruction[:, pix_idx] = result.reconstruction
            residuals[:, pix_idx] = result.residuals
            
            if result.final_masks is not None:
                final_masks[:, pix_idx] = result.final_masks

            if has_weights and result.map_weights is not None and result.map_weights.ndim == 2:
                if map_weights.shape[0] == self.n_pix_full:
                    map_weights[pix_idx, :] = result.map_weights
                else:
                    map_weights[:, pix_idx] = result.map_weights

        self._M_cache, self._S_cache, self._reconstruction_cache = M_full, S_full, reconstruction
        self._residuals_cache, self._final_masks_cache, self._map_weights_cache = residuals, final_masks, map_weights
        
        return {
            "M": M_full, "S": S_full, "reconstruction": reconstruction,
            "residuals": residuals, "final_masks": final_masks, "map_weights": map_weights
        }

    def stack_cluster_spectra(self) -> dict[str, np.ndarray]:
        """
        Stack cluster-level spectral arrays in cluster order and cache them.

        Returns a mapping containing eigenvalues, singular_values,
        eigenvectors, and norm_per_freq.
        """
        if all(
            cache is not None
            for cache in (
                self._eigenvalues_cache,
                self._singular_values_cache,
                self._eigenvectors_cache,
                self._norm_per_freq_cache,
            )
        ):
            return {
                "eigenvalues": self._eigenvalues_cache,
                "singular_values": self._singular_values_cache,
                "eigenvectors": self._eigenvectors_cache,
                "norm_per_freq": self._norm_per_freq_cache,
            }

        cluster_results = self._require_cluster_results()
        ordered_results = [cluster_results[name] for name in self.cluster_names]

        self._eigenvalues_cache = np.stack([result.eigenvalues for result in ordered_results])
        self._singular_values_cache = np.stack([result.singular_values for result in ordered_results])
        self._eigenvectors_cache = np.stack([result.eigenvectors for result in ordered_results])
        self._norm_per_freq_cache = np.stack([result.norm_per_freq for result in ordered_results])
        return {
            "eigenvalues": self._eigenvalues_cache,
            "singular_values": self._singular_values_cache,
            "eigenvectors": self._eigenvectors_cache,
            "norm_per_freq": self._norm_per_freq_cache,
        }

    def to_dir(self, out_dir: str | Path, compressed: bool = True) -> Path:
        """
        Save a clustered result bundle to a directory.

        The directory contains:
          - manifest.npz
          - clusters/<cluster-file>.npz for each cluster
        """
        cluster_results = self._require_cluster_results()
        cluster_indices = self._require_cluster_indices()

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        clusters_dir = out_dir / "clusters"
        clusters_dir.mkdir(parents=True, exist_ok=True)

        cluster_files: list[str] = []
        for idx, cluster_name in enumerate(self.cluster_names):
            filename = f"cluster_{idx:04d}_{_slugify_cluster_name(cluster_name)}.npz"
            cluster_files.append(filename)
            cluster_path = clusters_dir / filename
            cluster_save = {
                "cluster_name": np.asarray(cluster_name),
                "pixel_indices": np.asarray(cluster_indices[cluster_name], dtype=int),
                **_pca_result_to_dict(cluster_results[cluster_name], prefix=""),
            }
            if compressed:
                np.savez_compressed(cluster_path, **cluster_save)
            else:
                np.savez(cluster_path, **cluster_save)

        manifest_path = out_dir / "manifest.npz"
        manifest = {
            "format_version": np.asarray(2),
            "freqs_GHz": self.freqs_GHz,
            "n_pix_full": np.asarray(self.n_pix_full),
            "cluster_names": np.asarray(self.cluster_names),
            "cluster_files": np.asarray(cluster_files),
            "clusters_subdir": np.asarray("clusters"),
        }
        if self.fit_metrics:
            manifest["fit_metrics"] = np.array(self.fit_metrics)

        if compressed:
            np.savez_compressed(manifest_path, **manifest)
        else:
            np.savez(manifest_path, **manifest)
        return out_dir

    @staticmethod
    def manifest_path(out_dir: str | Path) -> Path:
        """Return the manifest path for a clustered-result directory."""
        return Path(out_dir) / "manifest.npz"

    @classmethod
    def cluster_file_map(cls, out_dir: str | Path) -> dict[str, Path]:
        """
        Return the mapping `cluster_name -> cluster_file_path` for a saved bundle.
        """
        out_dir = Path(out_dir)
        with np.load(cls.manifest_path(out_dir), allow_pickle=True) as f:
            manifest = {k: f[k] for k in f.files}

        clusters_subdir = str(manifest["clusters_subdir"].item()) if "clusters_subdir" in manifest else "clusters"
        clusters_dir = out_dir / clusters_subdir
        cluster_names = [str(name) for name in manifest["cluster_names"].tolist()]
        cluster_files = [clusters_dir / str(name) for name in manifest["cluster_files"].tolist()]
        return dict(zip(cluster_names, cluster_files))

    @classmethod
    def load_cluster_result(
        cls,
        out_dir: str | Path,
        cluster_name: str,
        full_sky: bool = True,
    ) -> PCAFitResult:
        """
        Load a single cluster file as a PCA result payload.

        When `full_sky=True` (default), map-like arrays are lifted to the full
        HEALPix sky and filled with `hp.UNSEEN` outside the cluster.
        """
        cluster_map = cls.cluster_file_map(out_dir)
        try:
            cluster_path = cluster_map[cluster_name]
        except KeyError as exc:
            available = ", ".join(cluster_map)
            raise KeyError(f"Unknown cluster {cluster_name!r}. Available clusters: {available}") from exc
        with np.load(cluster_path, allow_pickle=True) as f:
            cluster_data = {k: f[k] for k in f.files}
        cluster_result = _pca_result_from_dict(cluster_data, prefix="")
        if not full_sky:
            return cluster_result

        manifest_path = cls.manifest_path(out_dir)
        with np.load(manifest_path, allow_pickle=True) as f:
            n_pix_full = int(f["n_pix_full"])
        cluster_indices = cls.load_cluster_indices(out_dir, cluster_name)
        return cluster_result.with_full_sky_layout(cluster_indices, n_pix_full)

    @classmethod
    def load_cluster_indices(cls, out_dir: str | Path, cluster_name: str) -> np.ndarray:
        """
        Load only the pixel indices for one cluster from a saved bundle.
        """
        cluster_map = cls.cluster_file_map(out_dir)
        try:
            cluster_path = cluster_map[cluster_name]
        except KeyError as exc:
            available = ", ".join(cluster_map)
            raise KeyError(f"Unknown cluster {cluster_name!r}. Available clusters: {available}") from exc

        with np.load(cluster_path, allow_pickle=True) as f:
            return np.asarray(f["pixel_indices"], dtype=int)

    def to_npz(self, npz_path: str | Path, compressed: bool = True) -> None:
        """
        Save a clustered result manifest and one file per cluster.

        The manifest is stored at `npz_path`, and the cluster files are stored
        in a sibling directory named `<stem>_clusters`.
        """
        manifest_path = _coerce_path_with_npz_suffix(npz_path)
        bundle_dir = manifest_path.parent / f"{manifest_path.stem}_clusters"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        self.to_dir(bundle_dir, compressed=compressed)

        manifest_src = bundle_dir / "manifest.npz"
        with np.load(manifest_src, allow_pickle=True) as f:
            manifest = {k: f[k] for k in f.files}
        manifest["bundle_dir"] = np.asarray(bundle_dir.name)
        if compressed:
            np.savez_compressed(manifest_path, **manifest)
        else:
            np.savez(manifest_path, **manifest)

    @classmethod
    def from_dir(cls, out_dir: str | Path) -> ClusteredPCAResult:
        """Load a clustered result bundle written by to_dir()."""
        out_dir = Path(out_dir)
        manifest_path = out_dir / "manifest.npz"
        with np.load(manifest_path, allow_pickle=True) as f:
            manifest = {k: f[k] for k in f.files}

        return cls._from_manifest_dict(manifest, base_dir=out_dir)

    @classmethod
    def from_npz(cls, npz_path: str | Path) -> ClusteredPCAResult:
        """
        Load a clustered result manifest written by `to_npz()`.
        """
        manifest_path = _coerce_path_with_npz_suffix(npz_path)
        with np.load(manifest_path, allow_pickle=True) as f:
            data = {k: f[k] for k in f.files}

        if "cluster_files" not in data:
            raise ValueError(
                f"{manifest_path} is not a clustered-result manifest written by the current code."
            )

        bundle_dir = manifest_path.parent / str(data["bundle_dir"].item()) if "bundle_dir" in data else manifest_path.parent
        return cls._from_manifest_dict(data, base_dir=bundle_dir)

    @classmethod
    def _from_manifest_dict(
        cls,
        manifest: dict[str, Any],
        base_dir: Path,
    ) -> ClusteredPCAResult:
        cluster_names = manifest["cluster_names"].tolist()
        clusters_subdir = str(manifest["clusters_subdir"].item()) if "clusters_subdir" in manifest else "clusters"
        clusters_dir = base_dir / clusters_subdir

        cluster_results: dict[str, PCAFitResult] = {}
        cluster_indices: dict[str, np.ndarray] = {}

        for cluster_name, cluster_file in zip(cluster_names, manifest["cluster_files"].tolist()):
            cluster_path = clusters_dir / str(cluster_file)
            with np.load(cluster_path, allow_pickle=True) as f:
                cluster_data = {k: f[k] for k in f.files}
            cluster_results[str(cluster_name)] = _pca_result_from_dict(cluster_data, prefix="")
            cluster_indices[str(cluster_name)] = np.asarray(cluster_data["pixel_indices"], dtype=int)

        return cls(
            freqs_GHz=manifest["freqs_GHz"],
            n_pix_full=int(manifest["n_pix_full"]),
            cluster_results=cluster_results,
            cluster_indices=cluster_indices,
            fit_metrics=_coerce_pickled_mapping(manifest.get("fit_metrics")),
            _cluster_names=tuple(str(name) for name in cluster_names),
        )

    def _require_cluster_results(self) -> dict[str, PCAFitResult]:
        if self.cluster_results is None:
            raise ValueError(
                "Per-cluster payloads are not available in this object. "
                "Load from a cluster bundle to access individual cluster results."
            )
        return self.cluster_results

    def _require_cluster_indices(self) -> dict[str, np.ndarray]:
        if self.cluster_indices is None:
            raise ValueError(
                "Cluster indices are not available in this object. "
                "Load from a cluster bundle to reconstruct cluster layouts."
            )
        return self.cluster_indices
