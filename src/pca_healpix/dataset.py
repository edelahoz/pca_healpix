from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np


@dataclass(slots=True)
class MapDataset:
    """Container for multi-frequency HEALPix maps and masks."""

    maps: np.ndarray
    freqs_GHz: np.ndarray
    valid_mask: np.ndarray
    map_names: list[str] = field(default_factory=list)
    map_weights: np.ndarray | None = None
    pixel_sigma_maps: np.ndarray | None = None  
    response_matrices: list[Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.maps = np.asarray(self.maps)
        self.freqs_GHz = np.asarray(self.freqs_GHz)
        self.valid_mask = np.asarray(self.valid_mask, dtype=bool)
        if self.map_weights is not None:
            self.map_weights = np.asarray(self.map_weights)
        if self.pixel_sigma_maps is not None:           # ← NEW
            self.pixel_sigma_maps = np.asarray(self.pixel_sigma_maps, dtype=float)
        self.validate()

    @property
    def n_freq(self) -> int:
        return int(self.maps.shape[0])

    @property
    def n_pix(self) -> int:
        return int(self.maps.shape[1])
    
    @property
    def has_pixel_weights(self) -> bool:   
        """True when pixel-level sigma maps are available."""
        return self.pixel_sigma_maps is not None

    def validate(self) -> None:
        if self.maps.ndim != 2:
            raise ValueError("maps must have shape (n_freq, n_pix).")
        if self.freqs_GHz.ndim != 1:
            raise ValueError("freqs_GHz must be 1D.")
        if self.valid_mask.shape != self.maps.shape:
            raise ValueError("valid_mask must match maps shape.")
        if self.freqs_GHz.shape[0] != self.maps.shape[0]:
            raise ValueError("freqs_GHz length must match maps n_freq.")
        if not np.all(np.isfinite(self.freqs_GHz)):
            raise ValueError("freqs_GHz contains non-finite values.")
        if np.any(self.freqs_GHz <= 0):
            raise ValueError("freqs_GHz must be strictly positive.")
        if self.map_weights is not None and self.map_weights.shape != (self.n_freq,):
            raise ValueError("map_weights must have shape (n_freq,).")
        if self.map_names and len(self.map_names) != self.n_freq:
            raise ValueError("map_names length must match n_freq.")
        if self.pixel_sigma_maps is not None:
            if self.pixel_sigma_maps.shape != (self.n_freq, self.n_pix):
                raise ValueError(
                    "pixel_sigma_maps must have shape (n_freq, n_pix), "
                    f"got {self.pixel_sigma_maps.shape}."
                )

    @property
    def pixel_weights(self) -> np.ndarray | None: 
        """
        Per-pixel inverse-std weights 1/sigma, shape (n_freq, n_pix).

        Pixels where sigma is NaN, zero, or negative receive weight 0.
        Returns None if pixel_sigma_maps is not set.
        """
        if self.pixel_sigma_maps is None:
            return None
        bad = ~np.isfinite(self.pixel_sigma_maps) | (self.pixel_sigma_maps <= 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(bad, 0.0, 1.0 / self.pixel_sigma_maps)

    def effective_map_weights(self) -> np.ndarray:   
        """
        Return weights for fitting.

        Two modes depending on whether pixel_sigma_maps is present:

        Pixel mode  (pixel_sigma_maps set)
            Returns shape (n_freq, n_pix): w(f, p) = 1/sigma(f,p)
            multiplied by map_weights[f] if provided. 
            Normalized with euclidean norm.

        Scalar mode (pixel_sigma_maps not set)
            Returns shape (n_freq,): w(f) derived from map_weights.
            Normalized with euclidean norm.
        """
        if self.pixel_sigma_maps is not None:
            # Pixel mode: start from 1/sigma
            w = self.pixel_weights                    # (n_freq, n_pix)
            if self.map_weights is not None:
                # Broadcast per-frequency scalar multiplier
                w = w * self.map_weights[:, None]
            return w

        weights = np.ones(self.n_freq, dtype=float)
        if self.map_weights is not None:
            weights *= self.map_weights
        return weights


    def with_pixel_sigma_maps(self, sigma_maps) -> MapDataset: 
        """
        Return a new MapDataset with pixel_sigma_maps attached.

        Parameters
        ----------
        sigma_maps : SigmaMaps or np.ndarray
            Either a ``weights.SigmaMaps`` object or a raw array of shape
            (n_freq, n_pix).

        Returns
        -------
        MapDataset
            New dataset sharing all fields except pixel_sigma_maps.
        """
        # Accept both SigmaMaps dataclass and raw ndarray
        if hasattr(sigma_maps, "sigma_maps"):
            arr = np.asarray(sigma_maps.sigma_maps, dtype=float)
        else:
            arr = np.asarray(sigma_maps, dtype=float)

        if arr.shape != (self.n_freq, self.n_pix):
            raise ValueError(
                f"sigma_maps shape {arr.shape} does not match "
                f"(n_freq={self.n_freq}, n_pix={self.n_pix})."
            )

        return MapDataset(
            maps=self.maps,
            freqs_GHz=self.freqs_GHz,
            valid_mask=self.valid_mask,
            map_names=list(self.map_names),
            map_weights=self.map_weights,
            pixel_sigma_maps=arr,
            response_matrices=self.response_matrices,
            metadata=dict(self.metadata),
        )
    
    def with_map_weights(self, map_weights: np.ndarray | Iterable[float] | None) -> MapDataset:
        """
        Return a new MapDataset with updated scalar map_weights.

        Parameters
        ----------
        map_weights : np.ndarray, Iterable, or None
            Array of shape (n_freq,) containing the new weights.
            If None, the map weights are cleared.

        Returns
        -------
        MapDataset
            New dataset sharing all fields except the updated map_weights.
        """
        if map_weights is not None:
            new_weights = np.asarray(map_weights, dtype=float)
            if new_weights.shape != (self.n_freq,):
                raise ValueError(
                    f"map_weights shape {new_weights.shape} does not match "
                    f"n_freq={self.n_freq}."
                )
        else:
            new_weights = None

        return MapDataset(
            maps=self.maps,
            freqs_GHz=self.freqs_GHz,
            valid_mask=self.valid_mask,
            map_names=list(self.map_names),
            map_weights=new_weights,
            pixel_sigma_maps=self.pixel_sigma_maps,
            response_matrices=self.response_matrices,
            metadata=dict(self.metadata),
        )
    
    def with_added_map(
        self,
        map_values: np.ndarray,
        freq_GHz: float,
        valid_mask: np.ndarray | None = None,
        map_name: str | None = None,
        map_weight: float | None = None,
        map_uncertainty: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MapDataset:
        """Return a new dataset with one additional frequency map."""
        arr = np.asarray(map_values, dtype=self.maps.dtype)
        if arr.shape != (self.n_pix,):
            raise ValueError(f"map_values must have shape ({self.n_pix},).")

        if valid_mask is None:
            vmask = np.isfinite(arr)
        else:
            vmask = np.asarray(valid_mask, dtype=bool)
            if vmask.shape != (self.n_pix,):
                raise ValueError(f"valid_mask must have shape ({self.n_pix},).")

        new_maps  = np.vstack([self.maps,       arr[None, :]])
        new_mask  = np.vstack([self.valid_mask, vmask[None, :]])
        new_freqs = np.concatenate([self.freqs_GHz, np.asarray([freq_GHz], dtype=float)])

        new_names = list(self.map_names)
        if map_name is not None or self.map_names:
            new_names.append(map_name or f"{freq_GHz:.6g}GHz")

        new_weights = None
        if self.map_weights is not None or map_weight is not None:
            base = self.map_weights if self.map_weights is not None else np.ones(self.n_freq, dtype=float)
            w = 1.0 if map_weight is None else float(map_weight)
            new_weights = np.concatenate([base, np.asarray([w], dtype=float)])


        new_metadata = dict(self.metadata)
        if metadata:
            new_metadata.update(metadata)

        # pixel_sigma_maps are dropped when adding a single band without
        # a corresponding sigma map; the caller should rebuild them.
        return MapDataset(
            maps=new_maps,
            freqs_GHz=new_freqs,
            valid_mask=new_mask,
            map_names=new_names,
            map_weights=new_weights,
            pixel_sigma_maps=None,
            response_matrices=self.response_matrices,
            metadata=new_metadata,
        )

    def merge(
        self,
        other: MapDataset,
        deduplicate: str = "error",
        rtol: float = 0.0,
        atol: float = 0.0,
        sort_by_freq: bool = True,
    ) -> MapDataset:
        """Merge two datasets and return a new MapDataset."""
        if self.n_pix != other.n_pix:
            raise ValueError("Cannot merge datasets with different n_pix.")
        if deduplicate not in {"error", "keep_first", "keep_last"}:
            raise ValueError("deduplicate must be one of: error, keep_first, keep_last.")

        freqs = np.concatenate([self.freqs_GHz, other.freqs_GHz])
        maps  = np.vstack([self.maps, other.maps])
        masks = np.vstack([self.valid_mask, other.valid_mask])

        names_a = self.map_names  if self.map_names  else [f"{f:.6g}GHz" for f in self.freqs_GHz]
        names_b = other.map_names if other.map_names else [f"{f:.6g}GHz" for f in other.freqs_GHz]
        names = list(names_a) + list(names_b)

        weights = _merge_optional_vector(self.map_weights,       other.map_weights,       self.n_freq, other.n_freq)

        # Merge pixel_sigma_maps if both datasets have them           # ← NEW
        if self.pixel_sigma_maps is not None and other.pixel_sigma_maps is not None:
            merged_sigma = np.vstack([self.pixel_sigma_maps, other.pixel_sigma_maps])
        else:
            if self.pixel_sigma_maps is not None or other.pixel_sigma_maps is not None:
                import warnings
                warnings.warn(
                    "Only one of the two datasets has pixel_sigma_maps. "
                    "pixel_sigma_maps will be dropped from the merged dataset.",
                    UserWarning,
                )
            merged_sigma = None

        keep = np.ones(freqs.shape[0], dtype=bool)
        for i in range(freqs.shape[0]):
            if not keep[i]:
                continue
            for j in range(i + 1, freqs.shape[0]):
                if keep[j] and np.isclose(freqs[i], freqs[j], rtol=rtol, atol=atol):
                    if deduplicate == "error":
                        raise ValueError(f"Duplicate frequency detected: {freqs[i]}.")
                    if deduplicate == "keep_first":
                        keep[j] = False
                    elif deduplicate == "keep_last":
                        keep[i] = False
                        break

        freqs = freqs[keep]
        maps  = maps[keep]
        masks = masks[keep]
        names = [n for n, k in zip(names, keep) if k]
        if weights is not None:
            weights = weights[keep]
        if uncert is not None:
            uncert = uncert[keep]
        if merged_sigma is not None:
            merged_sigma = merged_sigma[keep]

        if sort_by_freq:
            order  = np.argsort(freqs)
            freqs  = freqs[order]
            maps   = maps[order]
            masks  = masks[order]
            names  = [names[idx] for idx in order]
            if weights is not None:
                weights = weights[order]
            if uncert is not None:
                uncert = uncert[order]
            if merged_sigma is not None:
                merged_sigma = merged_sigma[order]

        merged_meta = dict(self.metadata)
        merged_meta.update(other.metadata)

        return MapDataset(
            maps=maps,
            freqs_GHz=freqs,
            valid_mask=masks,
            map_names=names,
            map_weights=weights,
            pixel_sigma_maps=merged_sigma,
            response_matrices=None,
            metadata=merged_meta,
        )

    @classmethod
    def from_processed_maps(
        cls,
        processed_maps: Iterable[Any],
        sort_by_freq: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> MapDataset:
        """Create a dataset from processed map records."""
        records = list(processed_maps)
        if not records:
            raise ValueError("processed_maps is empty.")

        maps, masks, freqs, names = [], [], [], []
        weights: list[float] = []
        uncert:  list[float] = []
        has_weight = False
        has_unc    = False

        for rec in records:
            data = np.asarray(getattr(rec, "map_data", getattr(rec, "processed_map")), dtype=float)
            if data.ndim != 1:
                raise ValueError("Each map_data must be 1D.")
            mask = getattr(rec, "valid_mask", None)
            if mask is None:
                vmask = np.isfinite(data)
            else:
                vmask = np.asarray(mask, dtype=bool)
                if vmask.shape != data.shape:
                    raise ValueError("valid_mask shape must match map_data shape.")

            maps.append(data)
            masks.append(vmask)
            freq = getattr(rec, "freq_GHz", None)
            if freq is None:
                raise ValueError("Processed record must define freq_GHz.")
            freqs.append(float(freq))
            names.append(str(getattr(rec, "name", getattr(rec, "band_name", f"{freqs[-1]:.6g}GHz"))))

            w = getattr(rec, "weight",      None)
            if w is not None:
                has_weight = True

            weights.append(1.0 if w is None else float(w))

        maps_arr  = np.asarray(maps)
        masks_arr = np.asarray(masks, dtype=bool)
        freqs_arr = np.asarray(freqs, dtype=float)

        weight_arr = np.asarray(weights, dtype=float) if has_weight else None

        if sort_by_freq:
            order     = np.argsort(freqs_arr)
            maps_arr  = maps_arr[order]
            masks_arr = masks_arr[order]
            freqs_arr = freqs_arr[order]
            names     = [names[idx] for idx in order]
            if weight_arr is not None:
                weight_arr = weight_arr[order]
            if unc_arr is not None:
                unc_arr = unc_arr[order]

        return cls(
            maps=maps_arr,
            freqs_GHz=freqs_arr,
            valid_mask=masks_arr,
            map_names=names,
            map_weights=weight_arr,
            metadata={} if metadata is None else dict(metadata),
        )


def _merge_optional_vector(
    a: np.ndarray | None,
    b: np.ndarray | None,
    na: int,
    nb: int,
) -> np.ndarray | None:
    if a is None and b is None:
        return None
    va = a if a is not None else np.ones(na, dtype=float)
    vb = b if b is not None else np.ones(nb, dtype=float)
    return np.concatenate([va, vb])