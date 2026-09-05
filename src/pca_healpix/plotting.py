from __future__ import annotations

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import math

from typing import Optional, List
from numpy.typing import NDArray
from pathlib import Path

def _ensure_path_exists(out_path):
    output_file_path = Path(out_path)
    output_file_path.parent.mkdir(parents=True, exist_ok=True)

def plot_eigenvalues(
        eigenvalues: np.ndarray, 
        out_path: str = None, 
        use_clusters: bool = False) -> None:
    
    if use_clusters:
        eigenvalues = np.mean(eigenvalues, axis=0)
        std_eigenvalues = np.std(eigenvalues, axis=0)
    
    x = np.arange(1, eigenvalues.shape[0] + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, eigenvalues, marker="o")
    if use_clusters:
        ax.fill_between(
            x, eigenvalues + std_eigenvalues,
            eigenvalues - std_eigenvalues, alpha=0.1)
    ax.set_yscale("log")
    ax.set_xlabel("Component index")
    ax.set_ylabel("Eigenvalue")
    ax.set_title("PCA Eigenvalues")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if out_path is not None:
        _ensure_path_exists(out_path)
        fig.savefig(out_path, dpi=160)
    return fig, ax


def plot_eigenvectors(
    freqs_GHz: np.ndarray,
    eigenvectors: np.ndarray,
    out_path: str = None,
    masks: np.ndarray = None,
    title=None,
):
    fig, ax = plt.subplots(figsize=(8, 5))
    
    n_components = eigenvectors.shape[0]
    
    if eigenvectors.ndim == 3:
        # Calculate mean and std over the last axis (samples/realizations)
        if masks is None:
            means = np.nanmean(eigenvectors, axis=2)
            stds = np.nanstd(eigenvectors, axis=2)
        else:
            means, stds = np.zeros((n_components, freqs_GHz.size)), np.zeros((n_components, freqs_GHz.size))
            for i, mask in enumerate(masks):
                means[:, i] = np.mean(eigenvectors[:, i, mask==1], axis=1)
                stds[:, i] = np.mean(eigenvectors[:, i, mask==1], axis=1)

        
        for ci in range(n_components):
            # Plot the mean
            p = ax.plot(freqs_GHz, means[ci], marker=".", label=f"PC{ci+1}")
            color = p[0].get_color()
            # Shade the standard deviation region
            ax.fill_between(
                freqs_GHz,
                means[ci] - stds[ci],
                means[ci] + stds[ci],
                color=color,
                alpha=0.2
            )
    else:
        # Standard 2D behavior
        for ci in range(n_components):
            ax.plot(freqs_GHz, eigenvectors[ci], marker=".", label=f"PC{ci+1}")
            
    ax.set_xscale("log")
    ax.set_xlabel("Frequency [GHz]")
    ax.set_ylabel("Amplitude")
    ax.set_title("PCA Eigenvectors vs Frequency" if title is None else title)
    ax.grid(alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    
    if out_path is not None:
        _ensure_path_exists(out_path)
        fig.savefig(out_path, dpi=160)
        
    return fig, ax



def plot_m_components_healpy(
    M: np.ndarray, 
    eigenvalues: Optional[np.ndarray] = None,
    n_cols: int = 3,
    figsize: Optional[tuple] = None,
    cmap: str = "coolwarm",
    norm: str = "hist",
    max_components: Optional[int] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    dpi: int = 150
) -> plt.Figure:
    """
    Plot PCA spatial components in M (n_pix x n_components) as HEALPix maps in a grid.
    
    Parameters
    ----------
    M : np.ndarray
        Array of shape (n_pix, n_components) containing PCA spatial components
    eigenvalues : np.ndarray, optional
        Eigenvalues for each component to display variance percentages
    n_cols : int
        Number of columns in the grid layout
    figsize : tuple, optional
        Figure size (width, height). If None, auto-calculated based on grid size
    cmap : str
        Colormap for the maps
    norm : str
        Normalization method ('hist', 'log', or None)
    max_components : int, optional
        Maximum number of components to plot. If None, plot all
    title : str, optional
        Overall figure title
    save_path : str, optional
        Path to save the figure
    dpi : int
        DPI for saved figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure
        
    Examples
    --------
    >>> fig = plot_m_components_healpy(M, eigenvalues, n_cols=4)
    >>> fig = plot_m_components_healpy(M, max_components=6, save_path='components.png')
    """
    if M.ndim != 2:
        raise ValueError("M must be 2D with shape (n_pix, n_components).")
    
    n_pix, n_components = M.shape
    
    # Validate n_pix corresponds to a valid nside
    nside = hp.npix2nside(n_pix)
    
    # Limit number of components if requested
    if max_components is not None:
        n_components = min(n_components, max_components)
    
    # Calculate percentage if eigenvalues provided
    percentage = None
    if eigenvalues is not None:
        percentage = eigenvalues / eigenvalues.sum() * 100
    
    # Calculate grid dimensions
    n_rows = int(np.ceil(n_components / n_cols))
    
    # Auto-calculate figure size if not provided
    if figsize is None:
        fig_width = 5 * n_cols
        fig_height = 4 * n_rows
        figsize = (fig_width, fig_height)
    
    # Create figure with subplots
    fig = plt.figure(figsize=figsize)
    
    if title is not None:
        fig.suptitle(title, fontsize=16, y=0.98)
    
    # Plot each component
    for ci in range(n_components):
        component_map = np.asarray(M[:, ci], dtype=float)
        
        # Create subplot
        plt.subplot(n_rows, n_cols, ci + 1)
        
        # Create title with or without percentage
        if percentage is not None:
            comp_title = f"Component {ci+1}\n({percentage[ci]:.2f}%)"
        else:
            comp_title = f"Component {ci+1}"
        
        # Plot mollview map
        hp.mollview(
            component_map,
            title=comp_title,
            cmap=cmap,
            norm=norm,
            hold=True,
            sub=(n_rows, n_cols, ci + 1),
            cbar=True,
            notext=True,
        )
        
        # Add graticule for reference
        hp.graticule(verbose=False)
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path is not None:
        _ensure_path_exists(save_path)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig



def plot_freq_maps(
    maps: np.ndarray,
    freqs: np.ndarray,
    n_cols: int = 5,
    figsize: Optional[tuple] = None,
    cmap: str = "coolwarm",
    norm: str = "hist",
    title: Optional[str] = None,
    save_path: Optional[str] = None,
    dpi: int = 150,
    unit: str = "",
    symmetric_scale: bool = False,
    add_graticule: bool = True,
    **plot_kwargs
) -> plt.Figure:
    """
    Plot maps in a grid layout.
    
    Parameters
    ----------
    residuals : np.ndarray
        Array of shape (n_freq, n_pix) containing residual maps
    freqs : np.ndarray
        Array of frequencies in GHz
    n_cols : int
        Number of columns in the grid layout
    figsize : tuple, optional
        Figure size (width, height). If None, auto-calculated based on grid size
    cmap : str
        Colormap for the maps
    norm : str
        Normalization method ('hist', 'log', or None)
    title : str, optional
        Overall figure title
    save_path : str, optional
        Path to save the figure
    dpi : int
        DPI for saved figure
    unit : str
        Unit string to display in titles (e.g., "MJy/sr", "μK")
    symmetric_scale : bool
        If True, use symmetric color scale around zero
    add_graticule : bool
        Whether to add coordinate graticule
    **plot_kwargs
        Additional keyword arguments passed to hp.mollview
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure
        
    Examples
    --------
    >>> fig = plot_residuals_healpy(residuals, freqs, n_cols=5)
    >>> fig = plot_residuals_healpy(
    ...     residuals, freqs, n_cols=5, 
    ...     title='PCA Residuals', unit='MJy/sr'
    ... )
    """
    if maps.ndim == 1:
        # Single map
        maps = maps[np.newaxis, :]
    
    n_freq = len(maps)
    
    if len(freqs) != n_freq:
        raise ValueError(f"Number of frequencies ({len(freqs)}) must match "
                        f"number of residual maps ({n_freq})")
    
    # Validate HEALPix resolution
    n_pix = maps.shape[1] if maps.ndim == 2 else maps.shape[0]
    nside = hp.npix2nside(n_pix)
    
    # Calculate grid dimensions
    n_rows = int(np.ceil(n_freq / n_cols))
    
    # Auto-calculate figure size if not provided
    if figsize is None:
        fig_width = 4 * n_cols
        fig_height = 3.5 * n_rows
        figsize = (fig_width, fig_height)
    
    # Create figure
    fig = plt.figure(figsize=figsize)
    
    if title is not None:
        fig.suptitle(title, fontsize=16, y=0.98)
    
    # Calculate global min/max for symmetric scale if requested
    vmin, vmax = None, None
    if symmetric_scale:
        abs_max = np.max(np.abs(maps[~np.isnan(maps)]))
        vmin, vmax = -abs_max, abs_max
    
    # Default plot kwargs
    default_kwargs = {
        'cmap': cmap,
        'norm': norm,
        'cbar': True,
        'notext': True,
    }
    
    if vmin is not None and vmax is not None:
        default_kwargs['min'] = vmin
        default_kwargs['max'] = vmax
    
    default_kwargs.update(plot_kwargs)
    
    # Plot each map
    for i, (freq, m) in enumerate(zip(freqs, maps)):
        m = np.asarray(m, dtype=float)
        
        # Create subplot
        plt.subplot(n_rows, n_cols, i + 1)
        
        # Create title
        if unit:
            map_title = f"{freq:.1f} GHz\n[{unit}]"
        else:
            map_title = f"{freq:.1f} GHz"
        
        # Plot mollview map
        hp.mollview(
            m,
            title=map_title,
            hold=True,
            sub=(n_rows, n_cols, i + 1),
            **default_kwargs
        )
        
        # Add graticule
        if add_graticule:
            hp.graticule(verbose=False)
    
    fig.tight_layout()
    
    # Save if path provided
    if save_path is not None:
        _ensure_path_exists(save_path)
        fig.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    
    return fig


def plot_residuals_statistics(
    residuals: np.ndarray,
    freqs: np.ndarray,
    figsize: tuple = (12, 8),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot residual statistics (RMS, mean, std) as a function of frequency.
    
    Parameters
    ----------
    residuals : np.ndarray
        Array of shape (n_freq, n_pix) containing residual maps
    freqs : np.ndarray
        Array of frequencies in GHz
    figsize : tuple
        Figure size
    save_path : str, optional
        Path to save the figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure
    """
    n_freq = len(residuals)
    
    # Calculate statistics for each frequency
    rms_vals = np.zeros(n_freq)
    mean_vals = np.zeros(n_freq)
    std_vals = np.zeros(n_freq)
    
    for i, res_map in enumerate(residuals):
        # Exclude UNSEEN pixels
        valid_mask = ~np.isclose(res_map, hp.UNSEEN)
        valid_data = res_map[valid_mask]
        
        rms_vals[i] = np.sqrt(np.mean(valid_data**2))
        mean_vals[i] = np.mean(valid_data)
        std_vals[i] = np.std(valid_data)
    
    # Create figure with subplots
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
    
    # RMS plot
    axes[0].plot(freqs, rms_vals, 'o-', linewidth=2, markersize=6)
    axes[0].set_ylabel('RMS', fontsize=12)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title('Residual Statistics vs Frequency', fontsize=14)
    
    # Mean plot
    axes[1].plot(freqs, mean_vals, 'o-', linewidth=2, markersize=6, color='C1')
    axes[1].axhline(0, color='k', linestyle='--', alpha=0.5)
    axes[1].set_ylabel('Mean', fontsize=12)
    axes[1].grid(True, alpha=0.3)
    
    # Std plot
    axes[2].plot(freqs, std_vals, 'o-', linewidth=2, markersize=6, color='C2')
    axes[2].set_ylabel('Std Dev', fontsize=12)
    axes[2].set_xlabel('Frequency [GHz]', fontsize=12)
    axes[2].grid(True, alpha=0.3)
    
    fig.tight_layout()
    
    if save_path is not None:
        _ensure_path_exists(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Statistics figure saved to: {save_path}")
    
    return fig


def plot_residuals_comparison(
    residuals: np.ndarray,
    original: np.ndarray,
    freqs: np.ndarray,
    n_cols: int = 5,
    max_freq: int = 10,
    figsize: Optional[tuple] = None,
    title: Optional[str] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot side-by-side comparison of original maps and residuals.
    
    Parameters
    ----------
    residuals : np.ndarray
        Array of shape (n_freq, n_pix) containing residual maps
    original : np.ndarray
        Array of shape (n_freq, n_pix) containing original maps
    freqs : np.ndarray
        Array of frequencies in GHz
    n_cols : int
        Number of columns (frequency channels) to show
    max_freq : int
        Maximum number of frequencies to plot
    figsize : tuple, optional
        Figure size
    title : str, optional
        Overall figure title
    save_path : str, optional
        Path to save the figure
        
    Returns
    -------
    fig : matplotlib.figure.Figure
        The created figure
    """
    n_freq = min(len(residuals), max_freq)
    n_rows = 2  # Original and residual
    
    if figsize is None:
        figsize = (4 * n_freq, 8)
    
    fig = plt.figure(figsize=figsize)
    
    if title is not None:
        fig.suptitle(title, fontsize=16, y=0.98)
    
    for i in range(n_freq):
        # Plot original
        plt.subplot(n_rows, n_freq, i + 1)
        hp.mollview(
            original[i],
            title=f"Original\n{freqs[i]:.1f} GHz",
            hold=True,
            sub=(n_rows, n_freq, i + 1),
            cmap='viridis',
            cbar=True,
            notext=True
        )
        hp.graticule(verbose=False)
        
        # Plot residual
        plt.subplot(n_rows, n_freq, n_freq + i + 1)
        hp.mollview(
            residuals[i],
            title=f"Residual\n{freqs[i]:.1f} GHz",
            hold=True,
            sub=(n_rows, n_freq, n_freq + i + 1),
            cmap='coolwarm',
            norm='hist',
            cbar=True,
            notext=True
        )
        hp.graticule(verbose=False)
    
    fig.tight_layout()
    
    if save_path is not None:
        _ensure_path_exists(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison figure saved to: {save_path}")
    
    return fig


def plot_transformation_matrix(
    transformation_matrix: np.ndarray,
    pca_labels: List[str],
    sed_labels: List[str],
    save_path: Optional[str] = None,
) -> plt.Figure:
    n_comp = min(transformation_matrix.shape)
    fig, ax = plt.subplots(figsize=(7.5, 7))
    cax = ax.matshow(transformation_matrix, cmap='RdBu_r', vmin=-1, vmax=1)

    cbar = fig.colorbar(cax, fraction=0.046, pad=0.04)
    cbar.set_label('Mixing Weight (Projection)', rotation=270, labelpad=15)

    ax.set_xticks(np.arange(len(pca_labels[:n_comp])))
    ax.set_yticks(np.arange(len(sed_labels[:n_comp])))
    ax.set_xticklabels(pca_labels[:n_comp])
    ax.set_yticklabels(sed_labels[:n_comp])


    ax.set_xlabel('Eigenvectors', fontsize=12, labelpad=10)
    ax.set_ylabel('Orthonormal base - Moments expansion', fontsize=12, labelpad=10)
    ax.set_title('Transformation Matrix', fontsize=14, pad=20)

    # 5. Loop over data dimensions and create text annotations.
    # This puts the actual numbers inside the colored boxes.
    for i in range(transformation_matrix.shape[0]):
        for j in range(transformation_matrix.shape[1]):
            val = transformation_matrix[i, j]
            # Change text color based on background for readability
            text_color = "white" if abs(val) > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}",
                    ha="center", va="center", color=text_color, fontsize=12, weight='bold')

    fig.tight_layout()
    if save_path is not None:
        _ensure_path_exists(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    return fig, ax

def plot_basis_comparison(
    freqs: np.ndarray,
    eigenvectors: np.ndarray,
    me_basis: np.ndarray,
    pca_labels: List[str],
    sed_labels: List[str],
    ncols: int = 3,
    save_path: Optional[str] = None
) -> plt.Figure:
    n_base = len(eigenvectors)
    nrows = n_base // ncols + (1 if n_base % ncols > 0 else 0)

    d_figsize = {2: (10, 1.5 * 3 * nrows ), 3: (14, 1.5 * 3 * nrows)}
    fig, axes = plt.subplots(nrows, ncols, figsize=d_figsize[ncols])

    ax_flat = axes.flatten()

    for i, eigenvector in enumerate(eigenvectors):
        ax_flat[i].plot(freqs, eigenvector, lw=2, ls="-", label=f'Eigenvector', color=f'C{0}')
        ax_flat[i].plot(freqs, me_basis[i], lw=2, ls="--", label=f'ME base ({sed_labels[i]})', c=f'C{1}')

        ax_flat[i].legend(frameon=False, ncol=1)
        ax_flat[i].set_xscale("log")
        ax_flat[i].set_title(pca_labels[i])
        if i >= (nrows -1) * ncols:
            ax_flat[i].set_xlabel(r'$\nu$ [GHz]', fontsize=12)

    for j in range(i+1, len(ax_flat)):
        ax_flat[j].set_axis_off()

    if save_path is not None:
        _ensure_path_exists(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
    return fig, axes

def plot_map_prediction_residuals(
    maps_true, 
    maps_pred, 
    labels_true=None, 
    labels_pred=None, 
    cmap="coolwarm", 
    norm="hist", 
    norm_diff="hist",
    figsize_per_comp=(15, 4),
    save_path=None
):
    """
    Plots a side-by-side comparison of true maps, predicted maps, and their residuals.
    
    Parameters:
    -----------
    maps_true : list or array of shape (N_comp, N_pix)
        The original data/PCA maps.
    maps_pred : list or array of shape (N_comp, N_pix)
        The predicted models/maps.
    labels_true : list of str, optional
        Titles for the true maps.
    labels_pred : list of str, optional
        Titles for the predicted maps.
    cmap : str, default "coolwarm"
        Colormap for healpy.
    norm : str, default "hist"
        Normalization for healpy (e.g., 'hist', 'minmax').
    figsize_per_comp : tuple, default (15, 4)
        Figure size width and height per row (component).
    save_path : str or Path, optional
        If provided, saves the figure to this path.
        
    Returns:
    --------
    fig, axes : matplotlib figure and axes objects.
    """
    n_comp = len(maps_pred)
    
    if labels_true is None:
        labels_true = [f"True Comp {i+1}" for i in range(n_comp)]
    if labels_pred is None:
        labels_pred = [f"Predicted Comp {i+1}" for i in range(n_comp)]
        
    fig, axes = plt.subplots(n_comp, 3, figsize=(figsize_per_comp[0], figsize_per_comp[1] * n_comp))
    
    # Ensure axes is 2D even if there is only 1 component
    if n_comp == 1:
        axes = np.expand_dims(axes, axis=0)
        
    for idx in range(n_comp):
        m_true = maps_true[idx]
        m_pred = maps_pred[idx]
        residual = m_true - m_pred
        
        unseen_mask = (m_true == hp.UNSEEN) | (m_pred == hp.UNSEEN)
        residual[unseen_mask] = hp.UNSEEN
        
        # 1. True Map
        plt.axes(axes[idx, 0])
        hp.mollview(m_true, title=labels_true[idx], hold=True, norm=norm, cmap=cmap, cbar=True)
        
        # 2. Predicted Map
        plt.axes(axes[idx, 1])
        hp.mollview(m_pred, title=labels_pred[idx], hold=True, norm=norm, cmap=cmap, cbar=True)
        
        # 3. Residual
        plt.axes(axes[idx, 2])
        hp.mollview(residual, title=r"$\Delta$ (True - Pred)", hold=True, norm=norm_diff, cmap=cmap, cbar=True)
        
    # plt.tight_layout() doesn't always play nice with healpy mollview, 
    # but bounding box tight in savefig works well.
    if save_path:
        _ensure_path_exists(save_path)
        fig.savefig(save_path, bbox_inches='tight')
        
    return fig, axes

def plot_ttplot_pca_predicted(maps_true, M_predicted, comp_names=None, cmap='plasma', save_path=None):
    """
    Creates a grid of T-T (scatter) plots comparing true vs predicted maps.
    Maps are unnormalized. A single global colorbar is used for pixel density.
    """
    maps_true = np.asarray(maps_true)
    M_predicted = np.asarray(M_predicted)
    Ncomp, Npix = maps_true.shape
    
    if comp_names is None:
        comp_names = [f"Component {i}" for i in range(Ncomp)]
        
    # Determine grid size (up to 3 columns wide)
    ncols = min(Ncomp, 3)
    nrows = math.ceil(Ncomp / ncols)
    
    # sharex and sharey must be False since components have different physical scales
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.5 * nrows), 
                             sharex=False, sharey=False)
    
    # We need some spacing so the tick labels don't overlap
    fig.subplots_adjust(wspace=0.2, hspace=0.2)
    
    # Flatten axes array for easy iteration, handle case where Ncomp=1
    if Ncomp == 1:
        axes = [axes]
    elif isinstance(axes, np.ndarray):
        axes = axes.flatten()
        
    hexbins = [] # To store the plots so we can sync their color scales later
    
    for i in range(Ncomp):
        ax = axes[i]
        
        # Filter out NaN or standard HEALPix UNSEEN values
        x = maps_true[i]
        y = M_predicted[i]
        valid_mask = (x > -1e29) & (y > -1e29) & np.isfinite(x) & np.isfinite(y)
        x_valid = x[valid_mask]
        y_valid = y[valid_mask]
        
        # Plot the hexbin
        hb = ax.hexbin(x_valid, y_valid, gridsize=100, cmap=cmap, 
                       mincnt=1, bins='log')
        hexbins.append(hb)
        
        # Calculate min/max for the 1:1 reference line
        if len(x_valid) > 0:
            min_val = min(np.min(x_valid), np.min(y_valid))
            max_val = max(np.max(x_valid), np.max(y_valid))
            # Plot 1:1 line (y = x)
            ax.plot([min_val, max_val], [min_val, max_val], 'w--', lw=2, alpha=0.7)
            
            # --- NEW: Calculate Correlation ---
            if len(x_valid) > 1:
                # np.corrcoef returns a 2x2 matrix, we want the off-diagonal element
                corr = np.corrcoef(x_valid, y_valid)[0, 1]
                corr_text = f"r = {corr:.3f}"
            else:
                corr_text = "r = N/A"
        else:
            corr_text = "r = N/A"
        
        # Add labels conditionally
        # y-labels only on the first column (i % ncols == 0)
        if i % ncols == 0:
            ax.set_ylabel("Predicted Map Value")
            
        # x-labels only on the bottom-most subplots 
        # (either it's in the last row, or the spot directly below it is empty)
        if (i + ncols) >= Ncomp:
            ax.set_xlabel("True Map Value")
            
        # Title inside the plot (Top-Left)
        ax.text(0.05, 0.95, f"{comp_names[i]}", transform=ax.transAxes, 
                fontsize=11, fontweight='bold', color='black', 
                verticalalignment='top', #bbox=dict(facecolor='black', alpha=0.5, edgecolor='none')
                )
        
        # --- NEW: Add Correlation text to the plot (Bottom-Right) ---
        ax.text(0.95, 0.05, corr_text, transform=ax.transAxes, 
                fontsize=11, fontweight='bold', color='black', 
                verticalalignment='bottom', horizontalalignment='right',
                #bbox=dict(facecolor='black', alpha=0.5, edgecolor='none')
                )
        
        ax.grid(True, linestyle=':', alpha=0.5)

    # Hide any unused subplots in the grid
    for j in range(Ncomp, len(axes)):
        axes[j].set_visible(False)
        
    # --- GLOBAL COLORBAR LOGIC ---
    # Safely extract all valid min and max color limits from the hexbins
    vmins = [hb.get_clim()[0] for hb in hexbins if hb.get_clim()[0] is not None]
    vmaxs = [hb.get_clim()[1] for hb in hexbins if hb.get_clim()[1] is not None]
    
    if vmins and vmaxs:
        global_vmin = min(vmins)
        global_vmax = max(vmaxs)
        
        # Prevent ValueError if min == max
        if global_vmin >= global_vmax:
            global_vmax = global_vmin + 1
            
        # Force all hexbins to use the exact same color scale
        for hb in hexbins:
            hb.set_clim(vmin=global_vmin, vmax=global_vmax)
    
    # Create one colorbar on the right. 
    active_axes = axes[:Ncomp].tolist() if isinstance(axes, np.ndarray) else axes[:Ncomp]
    cb = fig.colorbar(hexbins[0], ax=active_axes, pad=0.02, aspect=50)
    cb.set_label(r'$N_{pix}$')
        
    if save_path:
        _ensure_path_exists(save_path)
        fig.savefig(save_path, bbox_inches='tight')
    return fig


def plot_fractional_variance_matrix(
    T: NDArray[np.float64], 
    X: NDArray[np.float64],
    pca_labels: List[str],
    sed_labels: List[str],
    save_path: Optional[str] = None,
) -> tuple[plt.Figure, plt.Axes]: # Updated return type hint to match return statement
    """
    Plots the fractional variance matrix with values annotated in each cell.
    
    Parameters:
        T (np.ndarray): The transformation matrix mapping physical components to PCA space.
        X (np.ndarray): The spatial map data for the physical components, potentially containing hp.UNSEEN.
        pca_labels (List[str]): Labels for the Y-axis (PCA modes).
        sed_labels (List[str]): Labels for the X-axis (Physical components).
        save_path (str, optional): Path to save the output figure.
    """
    
    # --- Scientific Context for Data Transformation ---
    # Healpix maps use hp.UNSEEN (~ -1.63e30) to denote missing or masked sky pixels.
    # If these extreme artificial values are included in standard statistical functions, 
    # they will completely dominate the variance. We replace them with NaNs so that 
    # np.nanstd computes the true physical standard deviation using only the valid sky pixels.
    X_valid_pixels = np.where(X == hp.UNSEEN, np.nan, X)
    
    # Calculate the root-mean-square (standard deviation) ignoring the masked (NaN) pixels
    component_rms = np.nanstd(X_valid_pixels, axis=-1)
    
    # Scale transformation matrix by the physical variation of each component
    scaled_T = T * component_rms[np.newaxis, :]

    variance_contribution = scaled_T ** 2
    total_variance_per_mode = np.sum(variance_contribution, axis=1, keepdims=True)
    fractional_variance = variance_contribution / total_variance_per_mode

    n_comp = np.min([len(sed_labels), len(pca_labels)])
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Use 'viridis' or 'Blues' for a 0 to 1 scale. vmin=0, vmax=1 ensures standard scaling.
    cax = ax.matshow(fractional_variance, cmap='Reds', vmin=0, vmax=1)

    # Setup colorbar
    cbar = fig.colorbar(cax, fraction=0.046, pad=0.04)
    cbar.set_label('Fraction of Variance', rotation=270, labelpad=15)

    # Set ticks and labels
    ax.set_xticks(np.arange(n_comp))
    ax.set_yticks(np.arange(n_comp))
    ax.set_xticklabels(sed_labels[:n_comp], rotation=45, ha='left')
    ax.set_yticklabels(pca_labels[:n_comp])

    ax.set_ylabel('PCA Modes (Eigenvectors)', fontsize=12, labelpad=10)
    ax.set_xlabel('Physical Components (Moments Expansion)', fontsize=12, labelpad=10)
    ax.xaxis.set_label_position('top')
    
    ax.set_title('Fractional Variance Contribution per PCA Mode', fontsize=14, pad=20)

    # Loop over data dimensions and create text annotations.
    for i in range(fractional_variance.shape[0]):
        for j in range(fractional_variance.shape[1]):
            val = fractional_variance[i, j]
            
            # Change text color based on background darkness for readability
            text_color = "black" if val < 0.5 else "white"
            
            # Format to scientific notation to clearly see small components
            ax.text(j, i, f"{val:.1e}",
                    ha="center", va="center", color=text_color, fontsize=11, weight='bold')

    fig.tight_layout()
    
    if save_path is not None:
        # Assuming _ensure_path_exists is defined elsewhere in your module
        _ensure_path_exists(save_path)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Figure saved to: {save_path}")
        
    return fig, ax

def plot_residual_histograms(maps_true, maps_pred, component_labels=None, bins=80, remove_monodip=False):
    """
    Plots a polished grid of histograms showing the difference between true and predicted PCA maps.
    Calculates statistics and clips extreme outliers for better visualization.
    """
    n_components = len(maps_true)
    n_cols = 3
    n_rows = int(np.ceil(n_components / n_cols))
    
    # Set up the figure with a clean, white background
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 4.5 * n_rows), facecolor='white', sharey=True)
    axes = np.atleast_1d(axes).flatten() # Ensure iterable even if 1x1
    
    for i in range(n_components):
        ax = axes[i]
        
        # Calculate the residual (Difference)
        if remove_monodip:
            map_t = maps_true[i].copy()
            map_p = maps_pred[i].copy() # Fixed typo: maps_p -> map_p
            
            # Create mask for valid pixels
            valid_mask = (map_t != hp.UNSEEN) & (map_p != hp.UNSEEN) & np.isfinite(map_t) & np.isfinite(map_p)
        
            # Remove dipole (using standard healpy)
            map_t = hp.remove_dipole(map_t, bad=hp.UNSEEN)
            map_p = hp.remove_dipole(map_p, bad=hp.UNSEEN)
            
            # Calculate residual
            residual_map = map_t - map_p # Fixed typo: maps_t -> map_t
            
            # Apply mask to grab only the valid pixels (bypassing the hp.UNSEEN bug)
            valid_pixels = residual_map[valid_mask]
            
        else:
            residual_map = maps_true[i] - maps_pred[i]
            # Standard check if we aren't explicitly dealing with hp.UNSEEN
            valid_pixels = residual_map[np.isfinite(residual_map) & (residual_map != hp.UNSEEN)]
            
        mean_val = np.mean(valid_pixels)
        std_val = np.std(valid_pixels)

        vmin, vmax = np.percentile(valid_pixels, [0.5, 99.5])
        
        ax.hist(
            valid_pixels, 
            bins=bins, 
            range=(vmin, vmax),
            histtype='step',
            color='#348ABD',     # White borders between bins
            linewidth=2,
            alpha=.9, 
            log=True
        )
        
        title = component_labels[i] if component_labels else f"Component {i+1}"
        ax.set_title(f"Residuals: {title}", fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel(r"$\Delta$ (True - Predicted)", fontsize=10)
        if i % n_cols == 0: ax.set_ylabel("Pixel Count", fontsize=10)
        
        # Soft grid behind the data
        ax.grid(True, axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        
        # Center line
        ax.axvline(0, color='#A60628', linestyle='--', linewidth=1.5, alpha=0.8) # Muted red

        stats_text = f"$\\mu = ${mean_val:.2e}\n$\\sigma = ${std_val:.2e}"
        ax.text(
            0.05, 0.95, stats_text, 
            transform=ax.transAxes, 
            fontsize=12,
            verticalalignment='top', 
            horizontalalignment='left',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8, edgecolor='gray', linewidth=0.5)
        )
        
    # Hide any unused subplots
    for j in range(n_components, len(axes)):
        axes[j].set_visible(False)
        
    plt.tight_layout(pad=2.0)
    
    return fig
