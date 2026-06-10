"""
Module for cross-correlating PCA components with astrophysical foreground templates.

Supports reading Planck component separation products and generating PySM3 templates.
"""

from dataclasses import dataclass
from typing import Literal, Optional
from numpy.typing import NDArray
import numpy as np
import healpy as hp
from pathlib import Path
import warnings

import pysm3
import pysm3.units as u



@dataclass
class ForegroundTemplate:
    """Container for a foreground component map."""
    name: str
    map_data: np.ndarray  # HEALPix map (could be IQU)
    frequency: float  # GHz
    unit: str
    nside: int
    component_type: str  # 'synchrotron', 'dust', 'freefree', 'ame', 'cib', 'cmb'
    source: str  # 'pysm3', 'planck_commander', etc.
    metadata: dict = None
    mask: Optional[np.ndarray] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.mask is not None:
            assert hp.get_nside(self.mask) == hp.get_nside(self.map_data), "The resolution of the mask does not match the map_data's nside."


@dataclass
class CrossCorrelationResult:
    """Results from cross-correlation analysis."""
    correlation_matrix: np.ndarray  # (n_pca_components, n_templates)
    pca_component_names: list[str]
    template_names: list[str]
    angular_power_spectra: dict[str, np.ndarray] = None  # (pca_comp, template) -> C_ell
    pixel_correlations: dict[str, float] = None  # (pca_comp, template) -> correlation
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.angular_power_spectra is None:
            self.angular_power_spectra = {}
        if self.pixel_correlations is None:
            self.pixel_correlations = {}


class ForegroundTemplateGenerator:
    """Generate and manage foreground templates from various sources."""
    
    def __init__(self, nside: int = 512, output_unit: str = "MJy/sr"):
        """
        Initialize template generator.
        
        Parameters
        ----------
        nside : int
            HEALPix resolution parameter
        output_unit : str
            Output units for templates ('uK_RJ', 'uK_CMB', 'MJy/sr', etc.)
        """
        self.nside = nside
        self.output_unit = output_unit
        self.templates = {}

    def _downgrade_maps(self, maps: NDArray, nside_out: int, fwhm_in_deg: float, 
                        fwhm_out_deg: float, polarization: bool = False, 
                        lmax: int | None = None, pixwin: bool = True):
        
        nside_in = hp.get_nside(maps[0] if polarization else maps)
        
        if lmax is None:
            lmax = 3 * nside_in - 1

        pl = hp.pixwin(nside_in, pol=polarization)
        gl = hp.gauss_beam(np.deg2rad(fwhm_in_deg), lmax=lmax, pol=polarization) 

        alm = hp.map2alm(maps, lmax=lmax)
        
        if polarization:
            pixwin_list = [pl[0], pl[1], pl[1]]
            
            alm = np.array([hp.almxfl(aX, 1.0 / pwf[:lmax+1]) for aX, pwf in zip(alm, pixwin_list)])
            # gl is (lmax+1, 4)
            alm = np.array([hp.almxfl(aX, 1.0 / gwf) for aX, gwf in zip(alm, gl.T[:3])])
        else:
            alm = hp.almxfl(alm, 1.0 / pl[:lmax+1])
            alm = hp.almxfl(alm, 1.0 / gl)

        return hp.alm2map(alm, nside_out, fwhm=np.deg2rad(fwhm_out_deg), pixwin=pixwin)
        
    def generate_pysm3_template(
        self,
        component: Literal['synchrotron', 'dust', 'freefree', 'ame', 'cmb'],
        frequency: float,
        model_tag: str = None,
        include_polarization: bool = False
    ) -> ForegroundTemplate:
        """
        Generate a template using PySM3.
        
        Parameters
        ----------
        component : str
            Component type: 'synchrotron', 'dust', 'freefree', 'ame', 'cmb'
        frequency : float
            Frequency in GHz
        models : List[str], optional
            PySM3 models (e.g., 's1', 'd1', 'f1', 'a1', 'c1')
            If None, uses defaults: s1, d1, f1, a1
        include_polarization : bool
            Whether to include Q and U maps
            
        Returns
        -------
        ForegroundTemplate
        """
        # Default model tags
        default_models = {
            'synchrotron': 's1',
            'dust': 'd1',
            'freefree': 'f1',
            'ame': 'a1',
        }
        
        if model_tag is None:
            model_tag = default_models.get(component)
            if model_tag is None:
                raise ValueError(f"Unknown component: {component}")
        
        # Create sky model
        sky = pysm3.Sky(nside=self.nside, preset_strings=[model_tag])
        
        # Generate map
        freq = frequency * u.GHz
        
        if include_polarization:
            map_data = sky.get_emission(freq)  # Returns (3, npix) array
            # Convert from (3, npix) to standard unit
            if self.output_unit == "uK_RJ":
                map_data = map_data.to(u.uK_RJ, equivalencies=u.cmb_equivalencies(freq))
            elif self.output_unit == "uK_CMB":
                map_data = map_data.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(freq))
            elif self.output_unit == "MJy/sr":
                map_data = map_data.to(u.MJy / u.sr, equivalencies=u.cmb_equivalencies(freq))
            map_data = map_data.value
        else:
            map_data = sky.get_emission(freq)[0]  # I component only
            if self.output_unit == "uK_RJ":
                map_data = map_data.to(u.uK_RJ, equivalencies=u.cmb_equivalencies(freq))
            elif self.output_unit == "uK_CMB":
                map_data = map_data.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(freq))
            elif self.output_unit == "MJy/sr":
                map_data = map_data.to(u.MJy / u.sr, equivalencies=u.cmb_equivalencies(freq))
            map_data = map_data.value
                
        template = ForegroundTemplate(
            name=f"{component}_{model_tag}_{frequency}GHz",
            map_data=map_data,
            frequency=frequency,
            unit=self.output_unit,
            nside=self.nside,
            component_type=component,
            source=f"pysm3_{model_tag}",
            metadata={'model': model_tag, 'polarization': include_polarization}
        )
        
        self.templates[template.name] = template
        return template
    
    def generate_pysm3_cib(
        self,
        frequency: float,
        model_tag: str = "cib1"
    ) -> ForegroundTemplate:
        """
        Generate CIB template using PySM3.
        
        Parameters
        ----------
        frequency : float
            Frequency in GHz
        model_tag : str
            CIB model: 'cib1' (Planck 2013) 
            
        Returns
        -------
        ForegroundTemplate
        """
        
        # Note: PySM3 CIB models are typically accessed differently
        # For CIB, we might need to use WebSky or specialized models
        # This is a placeholder - adjust based on actual PySM3 CIB access
        
        warnings.warn("CIB generation in PySM3 may require special handling. "
                     "Consider using Planck GNILC CIB maps instead.")
        
        sky = pysm3.Sky(nside=self.nside, preset_strings=[model_tag])
        freq = frequency * u.GHz
        map_data = sky.get_emission(freq)[0]
        
        if self.output_unit == "uK_RJ":
            map_data = map_data.to(u.uK_RJ, equivalencies=u.cmb_equivalencies(freq))
        elif self.output_unit == "uK_CMB":
            map_data = map_data.to(u.uK_CMB, equivalencies=u.cmb_equivalencies(freq))
        elif self.output_unit == "MJy/sr":
                map_data = map_data.to(u.MJy / u.sr, equivalencies=u.cmb_equivalencies(freq))
        map_data = map_data.value
        
        template = ForegroundTemplate(
            name=f"cib_{model_tag}_{frequency}GHz",
            map_data=map_data,
            frequency=frequency,
            unit=self.output_unit,
            nside=self.nside,
            component_type='cib',
            source=f"pysm3_{model_tag}",
            metadata={'model_tag': model_tag}
        )
        
        self.templates[template.name] = template
        return template
    
    def read_planck_commander(
        self,
        filepath: str | Path,
        component: Literal['synchrotron', 'freefree', 'ame', 'dust', 'cmb'],
        frequency: float = None,
        field: int = 0,
        fwhm_in_deg: float = 0,
        fwhm_out_deg: float = 0,
        pixwin: bool = True,
    ) -> ForegroundTemplate:
        """
        Read Planck Commander component separation products.
        
        Parameters
        ----------
        filepath : str or Path
            Path to FITS file
        component : str
            Component type
        frequency : float, optional
            Reference frequency for the component (GHz)
        field : int
            FITS field to read (0=I, 1=Q, 2=U)
            
        Returns
        -------
        ForegroundTemplate
        """
        raise NotImplementedError("Need to be debugged")
        filepath = Path(filepath)
        
        # Read map
        map_data = hp.read_map(str(filepath), field=field, verbose=False)
        nside = hp.npix2nside(len(map_data))
        
        # Upgrade/downgrade resolution if needed
        if nside != self.nside:
            polarization = not (map_data.ndim == 1 )
            map_data = self._downgrade_maps(
                map_data, self.nside, fwhm_in_deg, fwhm_out_deg, 
                polarization, pixwin=pixwin)
        
        # Set default frequencies for Commander components
        default_freqs = {
            'synchrotron': 30.0,
            'freefree': 40.0,
            'ame': 22.8,  # Peak frequency
            'dust': 353.0,
            'cmb': 143.0
        }
        
        if frequency is None:
            frequency = default_freqs.get(component, 100.0)
        
        template = ForegroundTemplate(
            name=f"{component}_commander",
            map_data=map_data,
            frequency=frequency,
            unit="uK_CMB",  # Commander typically outputs in uK_CMB
            nside=self.nside,
            component_type=component,
            source="planck_commander",
            metadata={'filepath': str(filepath), 'field': field}
        )
        
        self.templates[template.name] = template
        return template
    
    def read_planck_gnilc(
        self,
        filepath: str | Path,
        component: Literal['dust', 'cib', 'co'],
        frequency: float,
        field: int = 0,
        fwhm_in_deg: float = 0,
        fwhm_out_deg: float = 0,
        pixwin: bool = True,
    ) -> ForegroundTemplate:
        """
        Read Planck GNILC component separation products.
        
        Parameters
        ----------
        filepath : str or Path
            Path to FITS file
        component : str
            Component type: 'dust', 'cib', 'co'
        frequency : float
            Frequency in GHz
        field : int
            FITS field to read
            
        Returns
        -------
        ForegroundTemplate
        """
        raise NotImplementedError("Need to be debugged")
        filepath = Path(filepath)
        
        map_data = hp.read_map(str(filepath), field=field, verbose=False)
        nside = hp.npix2nside(len(map_data))
        
        if nside != self.nside:
            polarization = not (map_data.ndim == 1 )
            map_data = self._downgrade_maps(
                map_data, self.nside, fwhm_in_deg, fwhm_out_deg, 
                polarization, pixwin=pixwin)
        
        template = ForegroundTemplate(
            name=f"{component}_gnilc_{frequency}GHz",
            map_data=map_data,
            frequency=frequency,
            unit="uK_CMB",  # GNILC typically in uK_CMB or MJy/sr
            nside=self.nside,
            component_type=component,
            source="planck_gnilc",
            metadata={'filepath': str(filepath), 'field': field}
        )
        
        self.templates[template.name] = template
        return template
    
    def read_custom_map(
        self,
        filepath: str | Path,
        component_type: str,
        frequency: float,
        unit: str,
        name: str = None,
        field: int = 0,
        fwhm_in_deg: float = 0, 
        fwhm_out_deg: float = 0,
        pixwin: bool = True,
        mask: Optional[np.ndarray] = None,
        mask_threshold=0.9,
    ) -> ForegroundTemplate:
        """
        Read a custom HEALPix map.
        
        Parameters
        ----------
        filepath : str or Path
            Path to FITS file
        component_type : str
            Type of component
        frequency : float
            Frequency in GHz
        unit : str
            Unit of the map
        name : str, optional
            Name for the template
        field : int
            FITS field to read
            
        Returns
        -------
        ForegroundTemplate
        """
        filepath = Path(filepath)
        
        map_data = hp.read_map(str(filepath), field=field,)
        nside = hp.npix2nside(len(map_data))
        map_data[np.argwhere(np.isnan(map_data))[:,0]] = hp.UNSEEN
        if mask is not None:
            map_data[mask == 0] = hp.UNSEEN
        
        down_mask = mask
        if nside != self.nside:
            polarization = not (map_data.ndim == 1)
            
            map_data = self._downgrade_maps(
                map_data, self.nside, fwhm_in_deg, fwhm_out_deg, 
                polarization, pixwin=pixwin)
            
            if mask is not None:
                mask = self._downgrade_maps(
                    mask, self.nside, fwhm_in_deg, fwhm_out_deg, 
                    polarization=False, pixwin=pixwin)
                down_mask = np.ones(mask.shape, dtype=int)
                down_mask[mask >= mask_threshold] = 1
                down_mask[mask < mask_threshold] = 0

        
        if name is None:
            name = f"{component_type}_{filepath.stem}"
        
        template = ForegroundTemplate(
            name=name,
            map_data=map_data,
            frequency=frequency,
            unit=unit,
            nside=self.nside,
            component_type=component_type,
            source="custom",
            metadata={'filepath': str(filepath), 'field': field},
            mask=down_mask,
        )
        
        self.templates[template.name] = template
        return template
    
    def get_template(self, name: str) -> ForegroundTemplate:
        """Retrieve a template by name."""
        return self.templates.get(name)
    
    def list_templates(self) -> list[str]:
        """List all loaded template names."""
        return list(self.templates.keys())


class PCAForegroundCrossCorrelation:
    """Cross-correlate PCA components with foreground templates."""
    
    def __init__(self, pca_result, mask: np.ndarray = None):
        """
        Initialize cross-correlation analyzer.
        
        Parameters
        ----------
        pca_result : HealpixPCAResult
            PCA analysis result object
        mask : np.ndarray, optional
            Boolean mask for analysis (True = include pixel)
        """
        self.pca_result = pca_result
        self.nside = hp.npix2nside(pca_result.M.shape[0])
        
        if mask is None:
            mask = np.ones(pca_result.M.shape[0], dtype=bool)
            
            # Check for UNSEEN values in M matrix (across all PCA components)
            unseen_in_M = np.any(np.isclose(pca_result.M, hp.UNSEEN), axis=1)
            mask &= ~unseen_in_M



        self.mask = mask
        
        self.templates = []
        
    def add_template(
        self, 
        template: ForegroundTemplate, 
        fwhm_in_deg: float = 0,
        fwhm_out_deg: float = 0,
        pixwin: bool = True
    ):
        """Add a foreground template for cross-correlation."""
        if template.nside != self.nside:
            polarization = not (len(template.map_data) == 1 )
            template.map_data = self._downgrade_maps(
                template.map_data, self.nside, fwhm_in_deg, fwhm_out_deg, 
                polarization, pixwin=pixwin)

            template.nside = self.nside
        
        self.templates.append(template)
    
    def compute_pixel_correlation(
        self,
        pca_component_idx: int,
        template: ForegroundTemplate,
        method: Literal['pearson', 'spearman'] = 'pearson',
    ) -> float:
        """
        Compute pixel-space correlation between PCA component and template.
        
        Parameters
        ----------
        pca_component_idx : int
            Index of PCA component (column of M matrix)
        template : ForegroundTemplate
            Foreground template
        method : str
            Correlation method: 'pearson' or 'spearman'
            
        Returns
        -------
        float
            Correlation coefficient
        """
        # Extract PCA component map
        pca_map = self.pca_result.M[:, pca_component_idx]
        
        # Handle polarization if template has it
        if template.map_data.ndim == 2:
            # Use intensity (Stokes I) only
            template_map = template.map_data[0]
        else:
            template_map = template.map_data
        
        # Apply mask
        mask = self.mask.copy()
        if template.mask is not None:
            mask = mask * template.mask 
        
        pca_masked = pca_map[mask == 1]
        template_masked = template_map[mask == 1]
        
        # Remove mean
        pca_masked = pca_masked - np.mean(pca_masked)
        template_masked = template_masked - np.mean(template_masked)
        
        if method == 'pearson':
            correlation = np.corrcoef(pca_masked, template_masked)[0, 1]
        elif method == 'spearman':
            from scipy.stats import spearmanr
            correlation = spearmanr(pca_masked, template_masked)[0]
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return correlation
    
    def compute_angular_power_spectrum(
        self,
        pca_component_idx: int,
        template: ForegroundTemplate,
        lmax: int = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute cross-power spectrum C_ℓ between PCA component and template.
        
        Parameters
        ----------
        pca_component_idx : int
            Index of PCA component
        template : ForegroundTemplate
            Foreground template
        lmax : int, optional
            Maximum multipole. Default: 3*nside - 1
            
        Returns
        -------
        ells : np.ndarray
            Multipole moments
        cl_cross : np.ndarray
            Cross-power spectrum
        """
        if lmax is None:
            lmax = 3 * self.nside - 1
        
        # Extract maps
        pca_map = self.pca_result.M[:, pca_component_idx].copy()
        
        if template.map_data.ndim == 2:
            template_map = template.map_data[0].copy()
        else:
            template_map = template.map_data.copy()
        
        # Apply mask by setting masked pixels to UNSEEN
        pca_map[~self.mask] = hp.UNSEEN
        template_map[~self.mask] = hp.UNSEEN
        
        # Compute cross-power spectrum
        cl_cross = hp.anafast(pca_map, template_map, lmax=lmax)
        ells = np.arange(len(cl_cross))
        
        return ells, cl_cross
    
    def compute_all_correlations(
        self,
        n_components: int = None,
        include_angular_ps: bool = True,
        lmax: int = None,
        method: str = 'pearson',
        idx_cmb: Optional[int] = None,
    ) -> CrossCorrelationResult:
        """
        Compute all cross-correlations between PCA components and templates.
        
        Parameters
        ----------
        n_components : int, optional
            Number of PCA components to analyze. Default: all
        include_angular_ps : bool
            Whether to compute angular power spectra
        lmax : int, optional
            Maximum multipole for power spectra
        method : str
            Correlation method for pixel correlations
            
        Returns
        -------
        CrossCorrelationResult
        """
        if n_components is None:
            n_components = self.pca_result.M.shape[1]
            if idx_cmb is not None: n_compoents -=1 
        
        n_templates = len(self.templates)
        
        if n_templates == 0:
            raise ValueError("No templates added. Use add_template() first.")
        
        # Initialize correlation matrix
        corr_matrix = np.zeros((n_components, n_templates))
        
        # Component and template names
        if idx_cmb is not None:
            pca_names = [f"PCA_{i+1}" for i in range(n_components + 1) if (idx_cmb != i)]
        else:
            pca_names = [f"PCA_{i+1}" for i in range(n_components)]
        template_names = [t.name for t in self.templates]

        if idx_cmb is None:
            indices = np.arange(n_components)
        else:
            indices = np.delete(np.arange(n_components + 1), idx_cmb)

        # Compute pixel correlations
        pixel_corrs = {}
        for row_i, i in enumerate(indices): 
            for j, template in enumerate(self.templates):
                corr = self.compute_pixel_correlation(i, template, method=method)
                corr_matrix[row_i, j] = corr
                pixel_corrs[f"{pca_names[row_i]}_{template_names[j]}"] = corr
        
        # Compute angular power spectra
        angular_ps = {}
        if include_angular_ps:
            for i in range(n_components):
                for j, template in enumerate(self.templates):
                    ells, cl = self.compute_angular_power_spectrum(i, template, lmax=lmax)
                    angular_ps[f"{pca_names[i]}_{template_names[j]}"] = {
                        'ells': ells,
                        'cl': cl
                    }
        
        result = CrossCorrelationResult(
            correlation_matrix=corr_matrix,
            pca_component_names=pca_names,
            template_names=template_names,
            angular_power_spectra=angular_ps if include_angular_ps else None,
            pixel_correlations=pixel_corrs,
            metadata={
                'n_pca_components': n_components,
                'n_templates': n_templates,
                'method': method,
                'lmax': lmax,
                'n_masked_pixels': np.sum(~self.mask),
                'n_total_pixels': len(self.mask)
            }
        )
        
        return result
    
    def plot_correlation_matrix(
        self,
        result: CrossCorrelationResult,
        figsize: tuple = (10, 8),
        cmap: str = 'RdBu_r',
        vmin: float = -1,
        vmax: float = 1,
        save_path: str = None,
    ):
        """
        Plot correlation matrix as a heatmap.
        
        Parameters
        ----------
        result : CrossCorrelationResult
            Cross-correlation results
        figsize : tuple
            Figure size
        cmap : str
            Colormap
        vmin, vmax : float
            Color scale limits
        save_path : str, optional
            Path to save figure
        """
        import matplotlib.pyplot as plt
        
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(result.correlation_matrix, cmap=cmap, vmin=vmin, vmax=vmax,
                      aspect='auto', interpolation='nearest')
        
        # Set ticks
        ax.set_xticks(np.arange(len(result.template_names)))
        ax.set_yticks(np.arange(len(result.pca_component_names)))
        ax.set_xticklabels(result.template_names, rotation=45, ha='right')
        ax.set_yticklabels(result.pca_component_names)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Correlation Coefficient', rotation=270, labelpad=20)
        
        # Add values in cells
        for i in range(len(result.pca_component_names)):
            for j in range(len(result.template_names)):
                text = ax.text(j, i, f'{result.correlation_matrix[i, j]:.2f}',
                             ha='center', va='center', color='black', fontsize=12)
        
        ax.set_title('Cross correlation PCA Components vs Templates')
        ax.set_xlabel('Templates')
        ax.set_ylabel('PCA Components')
        
        plt.tight_layout()
        
        if save_path:
            try:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            except FileNotFoundError:
                print(f"{save_path} not found. Skipping saving plot.")
        
        return fig, ax
    
    def plot_angular_power_spectra(
        self,
        result: CrossCorrelationResult,
        pca_component_idx: int,
        figsize: tuple = (10, 6),
        save_path: str = None
    ):
        """
        Plot angular power spectra for one PCA component vs all templates.
        
        Parameters
        ----------
        result : CrossCorrelationResult
            Cross-correlation results
        pca_component_idx : int
            Index of PCA component to plot
        figsize : tuple
            Figure size
        save_path : str, optional
            Path to save figure
        """
        import matplotlib.pyplot as plt
        
        if result.angular_power_spectra is None:
            raise ValueError("Angular power spectra not computed.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        pca_name = result.pca_component_names[pca_component_idx]
        
        for template_name in result.template_names:
            key = f"{pca_name}_{template_name}"
            if key in result.angular_power_spectra:
                ps_data = result.angular_power_spectra[key]
                ells = ps_data['ells']
                cl = ps_data['cl']
                
                # Plot ℓ(ℓ+1)C_ℓ/2π
                factor = ells * (ells + 1) / (2 * np.pi)
                ax.plot(ells, cl * factor, label=template_name, alpha=0.7)
        
        ax.set_xlabel(r'Multipole $\ell$')
        ax.set_ylabel(r'$\ell(\ell+1)C_\ell / 2\pi$')
        ax.set_title(f'Cross-Power Spectra: {pca_name} vs Templates')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(loc='best', frameon=False)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            try:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            except FileNotFoundError:
                print(f"{save_path} not found. Skipping saving plot.")
        
        return fig, ax
