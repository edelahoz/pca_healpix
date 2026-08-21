from __future__ import annotations

import numpy as np
import healpy as hp

from .config import PCAConfig
from .dataset import MapDataset
from .results import HealpixPCAResult
from .results import ClusteredPCAResult
from .results import MaskedPCAResult


def fit_pca(dataset: MapDataset, config: PCAConfig) -> MaskedPCAResult | HealpixPCAResult:
    """
    Fit a rank-truncated PCA model on full-sky or partial-sky HEALPix maps.

    If every valid pixel shares the same frequency mask, this returns a single
    `HealpixPCAResult`. If multiple frequency-mask patterns are present, each
    unique pattern is fit independently and returned as a `MaskedPCAResult`.
    """
    if config.fit_method == "iterative_masked_ls":
        raise NotImplementedError(
            "fit_method='iterative_masked_ls' is reserved for the paper-style solver."
        )
    if config.fit_method != "svd":
        raise ValueError(f"Unsupported fit_method: {config.fit_method!r}")

    if config.n_components > dataset.n_freq:
        raise ValueError("n_components must be <= number of frequency maps (n_freq).")

    dtype = np.dtype(config.dtype)

    # D: (n_pix, n_freq);  mask: (n_pix, n_freq)
    D    = np.asarray(dataset.maps,       dtype=dtype).T
    mask = np.asarray(dataset.valid_mask, dtype=bool ).T
    nc   = config.n_components
    all_freqs = np.arange(dataset.n_freq, dtype=int)
    valid_any = np.any(mask, axis=1)

    if not np.any(valid_any):
        raise ValueError("No unmasked pixels are available for PCA.")

    # Common unmasked pixels — valid at every frequency
    common_unmasked = np.all(mask, axis=1)
    n_common = int(np.count_nonzero(common_unmasked))
    if n_common == 0:
        raise ValueError("No common unmasked pixels across all frequencies.")
    elif n_common / dataset.n_pix < config.init_common_sky_min_frac:
        raise ValueError(
            f"Few common unmasked pixels ({n_common} of {dataset.n_pix}). "
            f"Minimum common sky fraction = {config.init_common_sky_min_frac}."
        )

    # ------------------------------------------------------------------
    # Weights from dataset — already 1/sigma in pixel mode
    # Scalar mode → (n_freq,)
    # Pixel  mode → (n_freq, n_pix)   i.e. w[f, p] = 1/sigma[f,p]
    # ------------------------------------------------------------------
    raw_weights = dataset.effective_map_weights().astype(dtype)
    scale_back_weights = config.scale_back_weights

    common_indices = np.where(common_unmasked)[0]
    if not np.any(valid_any & ~common_unmasked):
        result_local = _fit_frequency_case(
            dataset=dataset,
            D=D,
            mask=mask,
            raw_weights=raw_weights,
            required_freqs=all_freqs,
            training_indices=common_indices,
            dtype=dtype,
            n_components=nc,
            remove_mean=config.remove_mean,
            scale_back_weights=scale_back_weights,
        )
        M_full = np.full((dataset.n_pix, nc), hp.UNSEEN, dtype=dtype)
        M_full[common_indices] = result_local.M

        reconstruction_full = np.full((dataset.n_freq, dataset.n_pix), hp.UNSEEN, dtype=dtype)
        reconstruction_full[:, common_indices] = result_local.reconstruction

        residuals_full = np.full((dataset.n_freq, dataset.n_pix), hp.UNSEEN, dtype=dtype)
        residuals_full[:, common_indices] = result_local.residuals

        final_masks_full = np.zeros((dataset.n_freq, dataset.n_pix), dtype=bool)
        if result_local.final_masks is not None:
            if result_local.final_masks.shape  == final_masks_full.shape:
                final_masks_full = result_local.final_masks
            else:
                final_masks_full[:, common_indices] = result_local.final_masks

        if result_local.S.ndim == 3:
            S_full = np.full((nc, dataset.n_freq, dataset.n_pix), np.nan, dtype=dtype)
            S_full[:, :, common_indices] = result_local.S
        else:
            S_full = result_local.S.copy()

        return HealpixPCAResult(
            freqs_GHz=result_local.freqs_GHz,
            M=M_full,
            S=S_full,
            eigenvalues=result_local.eigenvalues.copy(),
            eigenvectors=result_local.eigenvectors.copy(),
            singular_values=result_local.singular_values.copy(),
            norm_per_freq=result_local.norm_per_freq.copy(),
            reconstruction=reconstruction_full,
            residuals=residuals_full,
            cost_history=list(result_local.cost_history),
            n_iter=result_local.n_iter,
            converged=result_local.converged,
            final_masks=final_masks_full,
            fit_metrics=dict(result_local.fit_metrics),
            map_weights=raw_weights,
        )

    valid_indices = np.where(valid_any)[0]
    unique_combinations, inverse_indices = np.unique(
        mask[valid_indices], axis=0, return_inverse=True
    )

    case_results: dict[str, HealpixPCAResult] = {}
    case_training_indices: dict[str, np.ndarray] = {}
    case_frequency_masks: dict[str, np.ndarray] = {}
    skipped_cases: list[dict[str, object]] = []

    for i, combination in enumerate(unique_combinations):
        required_freqs = np.where(combination)[0]
        if required_freqs.size < nc:
            skipped_cases.append(
                {
                    "frequency_indices": required_freqs.tolist(),
                }
            )
            continue

        training_indices = np.where(np.all(mask[:, required_freqs], axis=1))[0]
        case_name = _mask_case_name(combination)
        case_result = _fit_frequency_case(
            dataset=dataset,
            D=D,
            mask=mask,
            raw_weights=raw_weights,
            required_freqs=required_freqs,
            training_indices=training_indices,
            dtype=dtype,
            n_components=nc,
            remove_mean=config.remove_mean,
            scale_back_weights=scale_back_weights,
        )
        case_results[case_name] = case_result.with_full_sky_layout(training_indices, dataset.n_pix)
        case_training_indices[case_name] = training_indices
        case_frequency_masks[case_name] = np.asarray(combination, dtype=bool)

    if not case_results:
        raise ValueError(
            "No mask cases can support the requested number of components. "
            "Reduce n_components or adjust the masks."
        )

    weighted_mean_evr = _combine_case_metric(
        case_results,
        metric_name="explained_variance_ratio",
        weight_name="n_case_pixels",
        n_components=nc,
    )

    masked_result = MaskedPCAResult(
        freqs_GHz=dataset.freqs_GHz,
        n_pix_full=dataset.n_pix,
        case_results=case_results,
        case_training_indices=case_training_indices,
        case_frequency_masks=case_frequency_masks,
        cost_history=[],
        n_iter=1,
        converged=True,
        fit_metrics={},
    )

    weighted_cost = _compute_weighted_cost(
        D,
        masked_result.reconstruction.T,
        mask,
        np.sqrt(raw_weights),
        dataset.has_pixel_weights,
    )
    masked_result.cost_history = [weighted_cost]
    masked_result.fit_metrics = {
        "weighted_cost": weighted_cost,
        "explained_variance_ratio": weighted_mean_evr,
        "n_common_unmasked_pix": n_common,
        "pixel_weights_used": dataset.has_pixel_weights,
        "n_mask_cases": masked_result.n_cases,
        "partial_sky": True,
        "case_metrics": {
            name: result.fit_metrics for name, result in case_results.items()
        },
    }
    if skipped_cases:
        masked_result.fit_metrics["skipped_cases"] = skipped_cases

    return masked_result

def _mask_case_name(mask_row: np.ndarray) -> str:
    freq_ids = np.flatnonzero(mask_row)
    freq_label = "_".join(f"f{idx:02d}" for idx in freq_ids)
    return f"mask_{freq_label}" if freq_label else "mask_empty"


def _combine_case_metric(
    case_results: dict[str, HealpixPCAResult],
    metric_name: str,
    weight_name: str,
    n_components: int,
) -> np.ndarray:
    numerator = np.zeros(n_components, dtype=float)
    total_weight = 0.0
    for result in case_results.values():
        metric = np.asarray(result.fit_metrics.get(metric_name, []), dtype=float)
        weight = float(result.fit_metrics.get(weight_name, 0.0))
        if metric.shape != (n_components,) or weight <= 0.0:
            continue
        numerator += weight * metric
        total_weight += weight
    if total_weight <= 0.0:
        return np.zeros(n_components, dtype=float)
    return numerator / total_weight


def _fit_frequency_case(
    dataset: MapDataset,
    D: np.ndarray,
    mask: np.ndarray,
    raw_weights: np.ndarray,
    required_freqs: np.ndarray,
    training_indices: np.ndarray,
    dtype: np.dtype,
    n_components: int,
    remove_mean: bool,
    scale_back_weights: bool,
) -> HealpixPCAResult:
    """
    Fit one PCA case for a specific frequency-mask combination.

    `training_indices` are the largest set of pixels valid in every 
    required frequency and are used to estimate the spectral basis.
    """
    required_freqs = np.asarray(required_freqs, dtype=int)
    training_indices = np.asarray(training_indices, dtype=int)
    n_freq = dataset.n_freq
    n_pix = training_indices.shape[0]

    if training_indices.size == 0:
        raise ValueError("No training pixels are available for this mask case.")

    D_train = D[training_indices][:, required_freqs].copy()
    if remove_mean:
        D_train -= D_train.mean(axis=0)

    if dataset.has_pixel_weights:
        weights_train = raw_weights[np.ix_(required_freqs, training_indices)].T
        X = D_train * weights_train
    else:
        weights_case = raw_weights[required_freqs]
        if np.any(weights_case <= 0):
            raise ValueError("All effective map weights must be strictly positive.")
        X = D_train * weights_case[None, :]

    _, singular_values_full, Vt = np.linalg.svd(X, full_matrices=False)
    singular_values = singular_values_full[:n_components]
    S_active = Vt[:n_components, :]

    D_case_active = D[training_indices][:, required_freqs]
    mask_case_active = mask[training_indices][:, required_freqs]

    M_case = _lift_M_from_partial_solution(
        D=X,
        mask=mask_case_active,
        S=Vt[:n_components, :],
        n_components=n_components,
        dtype=dtype,
    )
    
    if scale_back_weights and dataset.has_pixel_weights:
        weights_case = raw_weights[np.ix_(required_freqs, training_indices)]
        with np.errstate(divide="ignore", invalid="ignore"):
            S_rescaled = S_active[:, :, None] / weights_case[None, :, :]
        #norm_S = np.linalg.norm(local_S, axis=1, keepdims=True)
        S_active = S_rescaled #/ norm_S

        D_hat_active = np.einsum('pc, cfp -> pf', M_case, S_active)
    elif scale_back_weights:
        S_rescaled = S_active / weights_case[None, :]
        #norm_rescaled_S = np.linalg.norm(S_rescaled, axis=1, keepdims=True)
        S_active = S_rescaled #/ norm_rescaled_S

        D_hat_active = M_case @ S_active
    else:
        D_hat_active = M_case @ S_active

    reconstruction = np.full((n_freq, n_pix), hp.UNSEEN, dtype=dtype)
    reconstruction[required_freqs] = D_hat_active.T

    residuals = np.full((n_freq, n_pix), hp.UNSEEN, dtype=dtype)
    residuals[required_freqs] = (D_case_active - D_hat_active).T

    eigenvectors = np.full((n_components, n_freq), np.nan, dtype=dtype)
    eigenvectors[:, required_freqs] = Vt[:n_components]

    norm_per_freq = np.full(n_freq, np.nan, dtype=dtype)
    for fi in required_freqs:
        valid = dataset.valid_mask[fi, training_indices]
        if np.any(valid):
            vals = dataset.maps[fi, training_indices[valid]].astype(dtype, copy=False)
            norm_per_freq[fi] = np.sqrt(np.mean(vals * vals))

    if scale_back_weights and dataset.has_pixel_weights:
        S_store = np.full((n_components, n_freq, training_indices.size), np.nan, dtype=dtype)
        S_store[:, required_freqs, :] = S_active #/ norm_S
    else:
        S_store = np.full((n_components, n_freq), np.nan, dtype=dtype)
        S_store[:, required_freqs] = S_active


    weighted_cost = _compute_weighted_cost(
        D[training_indices],
        reconstruction.T,
        mask[training_indices],
        (
            np.sqrt(raw_weights[:, training_indices])
            if dataset.has_pixel_weights else
            np.sqrt(raw_weights)
        ),
        dataset.has_pixel_weights,
    )

    fit_metrics = {
        "weighted_cost": weighted_cost,
        "explained_variance_ratio": _explained_variance_ratio(singular_values_full, n_components),
        "n_training_pixels": int(training_indices.size),
        "frequency_indices": required_freqs.tolist(),
        "pixel_weights_used": dataset.has_pixel_weights,
        'scaled_back_weights': scale_back_weights,
    }

    if dataset.has_pixel_weights:
        case_map_weights = raw_weights[:, training_indices]
    else:
        case_map_weights = raw_weights

    return HealpixPCAResult(
        freqs_GHz=dataset.freqs_GHz,
        M=M_case,
        S=S_store,
        eigenvalues=(singular_values * singular_values) / max(1, training_indices.size - 1),
        eigenvectors=eigenvectors,
        singular_values=singular_values,
        norm_per_freq=norm_per_freq,
        reconstruction=reconstruction,
        residuals=residuals,
        cost_history=[weighted_cost],
        n_iter=1,
        converged=True,
        final_masks=dataset.valid_mask.copy(),
        fit_metrics=fit_metrics,
        map_weights=case_map_weights,
    )


def fit_pca_clustered(
    dataset: MapDataset,
    config: PCAConfig,
) -> ClusteredPCAResult:
    """
    Run independent PCA fits on each sky cluster defined in config.clusters.

    For each cluster:
      1. Sub-select pixel indices from the dataset.
      2. Build a sub-MapDataset (maps, masks, pixel_sigma_maps sliced to cluster pixels).
      3. Run fit_pca() on that sub-dataset.
      4. Store HealpixPCAResult in cluster_results dict.

    Then assemble full-sky M, reconstruction, residuals maps by
    writing each cluster's result back to its pixel positions.

    Parameters
    ----------
    dataset : MapDataset
        Full-sky dataset. n_pix must be consistent with pixel indices in config.clusters.
    config : PCAConfig
        Must have config.clusters set (dict[str, np.ndarray]).

    Returns
    -------
    ClusteredPCAResult
    """
    

    if config.clusters is None:
        raise ValueError("config.clusters must be set to use fit_pca_clustered().")

    n_pix_full  = dataset.n_pix

    cluster_results: dict[str, HealpixPCAResult] = {}

    for cluster_name, pix_idx in config.clusters.items():
        pix_idx = np.asarray(pix_idx, dtype=int)
        
        if len(pix_idx) == 0:
            raise ValueError(f"Cluster '{cluster_name}' has no pixels.")

        # --- Slice dataset to this cluster ---
        sub_maps      = dataset.maps[:, pix_idx]           # (n_freq, n_cluster_pix)
        sub_mask      = dataset.valid_mask[:, pix_idx]     # (n_freq, n_cluster_pix)
        sub_sigma     = (
            dataset.pixel_sigma_maps[:, pix_idx]
            if dataset.pixel_sigma_maps is not None else None
        )

        sub_dataset = MapDataset(
            maps=sub_maps,
            freqs_GHz=dataset.freqs_GHz,
            valid_mask=sub_mask,
            map_names=dataset.map_names,
            map_weights=dataset.map_weights,
            pixel_sigma_maps=sub_sigma,
            response_matrices=dataset.response_matrices,
            metadata={**dataset.metadata, "cluster": cluster_name},
        )

        # --- Fit PCA on sub-dataset ---
        result = fit_pca(sub_dataset, config)
        if isinstance(result, MaskedPCAResult):
            raise NotImplementedError(
                "Clustered PCA does not yet support nested MaskedPCAResult payloads."
            )
        cluster_results[cluster_name] = result

    # Aggregate fit_metrics
    agg_metrics = {
        name: res.fit_metrics for name, res in cluster_results.items()
    }

    return ClusteredPCAResult(
        freqs_GHz=dataset.freqs_GHz,
        n_pix_full=n_pix_full,
        cluster_results=cluster_results,
        cluster_indices={name: np.asarray(idx, dtype=int) for name, idx in config.clusters.items()},
        fit_metrics=agg_metrics,
    )

def fit(dataset: MapDataset, config: PCAConfig):
    """Auto-dispatch to clustered or global fit."""
    if config.clusters is not None:
        return fit_pca_clustered(dataset, config)
    return fit_pca(dataset, config)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lift_M_from_partial_solution(
    D: np.ndarray,
    mask: np.ndarray,
    S: np.ndarray,
    n_components: int,
    dtype: np.dtype,
) -> np.ndarray:
    """
    Unweighted least-squares solve for M, one pixel at a time.

    In pixel mode, D should be the *whitened* matrix X = D_orig * sqrt(w),
    and S = Vtc (whitened eigenvectors). No weight inversion needed here
    because the whitening is already baked into D.

    In scalar mode, D is the original data and S is already unwhitened.

    Parameters
    ----------
    D    : (n_pix, n_freq)
    mask : (n_pix, n_freq) bool — True = valid
    S    : (n_components, n_freq)
    """
    n_pix, n_freq = D.shape
    M = np.full((n_pix, n_components), hp.UNSEEN, dtype=dtype)
    for pi in range(n_pix):
        valid_f = mask[pi]
        if not np.any(valid_f):
            continue
        A = S[:, valid_f].T          # (n_valid, n_components)
        b = D[pi, valid_f]           # (n_valid,)
        if np.sum(valid_f) < n_freq:
            A /= np.linalg.norm(A, axis=0)
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        M[pi] = sol
    return M

def _lift_M_from_partial_solution_weights(
    D: np.ndarray,
    mask: np.ndarray,
    S: np.ndarray,
    n_components: int,
    dtype: np.dtype,
    w: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Least-squares solve for M, one pixel at a time.

    Scalar mode (w=None)
        S is the same for every pixel (already unwhitened).
        Solves: min ||S[:,valid].T @ m - D[p,valid]||^2

    Pixel mode (w provided, shape (n_pix, n_freq), values = 1/sigma^2)
        S is unwhitened per pixel using the local sqrt(w[p,:]):
            S_p[:,f] = S[:,f] / sqrt(w[p,f])   for valid f
        Solves: min ||S_p[:,valid].T @ m - D[p,valid]||^2
        Reconstruction is then exact: D_hat[p,f] = M[p,:] @ S_p[:,f]

    Parameters
    ----------
    D    : (n_pix, n_freq)  — original data (not whitened)
    mask : (n_pix, n_freq) bool
    S    : (n_components, n_freq) — Vtc from SVD (whitened eigenvectors)
    w    : (n_pix, n_freq) or None — inverse-variance weights 1/sigma^2

    Returns
    -------
    M     : (n_pix, n_components)
    D_hat : (n_pix, n_freq)  — per-pixel exact reconstruction
    """
    n_pix, n_freq = D.shape
    M     = np.full((n_pix, n_components), hp.UNSEEN, dtype=dtype)
    D_hat = np.zeros((n_pix, n_freq),                 dtype=dtype)

    for pi in range(n_pix):
        valid_f = mask[pi]                          # (n_freq,) bool
        if not np.any(valid_f):
            continue

        if w is not None:
            # Per-pixel unwhitening: S_p = Vtc / sqrt(w[p,:])
            wp        = w[pi, :]                    # (n_freq,)
            #safe_w    = np.where(wp > 0, wp, 1.0)
            #sqrt_wp   = np.sqrt(safe_w)             # (n_freq,)
            # zero out frequencies with no weight so they don't contribute
            #sqrt_wp   = np.where(wp > 0, sqrt_wp, 0.0)

            S_p       = S / wp[None, :]        # (n_components, n_freq)
            S_p = S_p / np.linalg.norm(S_p, axis=1)[:, None]
            A         = S_p[:, valid_f].T           # (n_valid, n_components)
        else:
            # Scalar mode: global S, no per-pixel adjustment
            S_p       = S
            A         = S[:, valid_f].T             # (n_valid, n_components)

        b             = D[pi, valid_f]              # (n_valid,)
        sol, *_       = np.linalg.lstsq(A, b, rcond=None)
        M[pi]         = sol
        D_hat[pi]     = M[pi] @ S_p                 # exact per-pixel reconstruction

    return M, D_hat


def _compute_weighted_cost(
    D: np.ndarray,
    D_hat: np.ndarray,
    mask: np.ndarray,
    weights: np.ndarray,
    pixel_mode: bool,
) -> float:
    """
    Weighted Frobenius residual.

    Scalar mode: weights shape (n_freq,)       → broadcast over pixels
    Pixel  mode: weights shape (n_freq, n_pix) → full element-wise, already 1/sigma^2
                 transposed to (n_pix, n_freq) to match D
    """
    diff = np.where(mask, D - D_hat, 0.0)
    if pixel_mode:
        # weights: (n_freq, n_pix) → transpose to (n_pix, n_freq)
        w = weights.T                           # (n_pix, n_freq)
        return float(np.sum(np.square(diff) * w))
    else:
        return float(np.sum(np.square(diff) * weights[None, :]))


def _explained_variance_ratio(
    singular_values_full: np.ndarray, n_components: int
) -> np.ndarray:
    power = np.square(singular_values_full)
    total = float(np.sum(power))
    if total <= 0:
        return np.zeros(n_components, dtype=float)
    return power[:n_components] / total


def compute_cost(
    D: np.ndarray, M: np.ndarray, S: np.ndarray, mask: np.ndarray
) -> float:
    """Compute masked unweighted Frobenius residual cost."""
    pred = M @ S
    diff = np.where(mask, D - pred, 0.0)
    return float(np.sum(diff * diff))
