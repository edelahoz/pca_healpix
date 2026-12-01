"""
Module for cross-correlating spatial component maps with astrophysical foreground templates.

Supports reading Planck component separation products, generating PySM3 templates,
and analyzing arbitrary 2D component arrays (e.g., PCA results, residual maps).
"""

from dataclasses import dataclass
from typing import Literal, Optional
from numpy.typing import NDArray
import numpy as np
import healpy as hp
from pathlib import Path
import warnings
from scipy.stats import spearmanr
import pysm3
import astropy.units as u
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d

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
class XCorrResult:
    """Results from cross-correlation analysis."""
    component_names: list[str]
    template_names: list[str]
    correlation_matrix: Optional[np.ndarray] = None
    uncertainty_matrix: Optional[np.ndarray] = None
    angular_power_spectra: dict[str, dict] = None 
    pixel_correlations: dict[str, float] = None
    pixel_uncertainties: dict[str, float] = None
    metadata: dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.angular_power_spectra is None:
            self.angular_power_spectra = {}
        if self.pixel_correlations is None:
            self.pixel_correlations = {}
        if self.pixel_uncertainties is None:
            self.pixel_uncertainties = {}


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
        model_tag : str, optional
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
        """Read Planck Commander component separation products."""
        raise NotImplementedError("Need to be debugged")
        filepath = Path(filepath)
        
        # Read map
        map_data = hp.read_map(str(filepath), field=field)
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
        """Read Planck GNILC component separation products."""
        raise NotImplementedError("Need to be debugged")
        filepath = Path(filepath)
        
        map_data = hp.read_map(str(filepath), field=field)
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
        hdu=1,
    ) -> ForegroundTemplate:
        """Read a custom HEALPix map."""
        filepath = Path(filepath)
        
        map_data = hp.read_map(str(filepath), field=field, hdu=hdu)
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

    def create_template_from_array(
        self,
        map_data: np.ndarray,
        name: str,
        component_type: str,
        frequency_ghz: float,
        unit: str,
        fwhm_in_deg: float = 0.0,
        fwhm_out_deg: float = 0.0,
        pixwin: bool = True,
        mask: Optional[np.ndarray] = None,
        mask_threshold: float = 0.9,
    ) -> ForegroundTemplate:
        """
        Creates a ForegroundTemplate directly from an existing numpy array 
        (e.g., a mathematically separated component like uncorrelated AME).
        
        This avoids needing to save and re-load intermediate FITS files. It 
        automatically handles resolution matching (NSIDE downgrading via spherical 
        harmonics) to ensure it matches the generator's target resolution.
        
        Parameters
        ----------
        map_data : np.ndarray
            The HEALPix map array (1D for intensity, 2D for IQU).
        name : str
            A unique identifier for this template (e.g., 'ame_uncorrelated').
        component_type : str
            The physical component type (e.g., 'ame', 'dust').
        frequency_ghz : float
            The reference frequency of the map in GHz.
        unit : str
            The physical units of the map (e.g., 'uK_RJ', 'K_CMB').
        fwhm_in_deg : float, optional
            Original beam FWHM in degrees (for beam convolution during downgrade).
        fwhm_out_deg : float, optional
            Target beam FWHM in degrees.
        pixwin : bool, optional
            Whether to apply the pixel window function during harmonic transforms.
        mask : np.ndarray, optional
            A boolean or binary mask array matching the map's original resolution.
        mask_threshold : float, optional
            Threshold for converting downgraded continuous mask values back to binary.
            
        Returns
        -------
        ForegroundTemplate
            The created template, which is also stored in the generator's template dictionary.
        """
        # Ensure we don't modify the user's original array in memory
        map_array = map_data.copy()
        
        # Determine the current resolution of the input array
        current_nside = hp.npix2nside(map_array.shape[-1])
        
        # Apply the mask by setting masked regions to UNSEEN before any harmonic transforms
        # This prevents masked artifacts from ringing into valid sky regions
        if mask is not None:
            map_array[mask == 0] = hp.UNSEEN
            
        processed_mask = mask
        
        # Adjust resolution if it doesn't match the generator's target nside
        if current_nside != self.nside:
            is_polarized = not (map_array.ndim == 1)
            
            # Downgrade or upgrade the map using the class's built-in spherical harmonic method
            map_array = self._downgrade_maps(
                maps=map_array, 
                nside_out=self.nside, 
                fwhm_in_deg=fwhm_in_deg, 
                fwhm_out_deg=fwhm_out_deg, 
                polarization=is_polarized, 
                pixwin=pixwin
            )
            
            # Handle the mask resolution identically
            if mask is not None:
                downgraded_mask = self._downgrade_maps(
                    maps=mask.astype(float), 
                    nside_out=self.nside, 
                    fwhm_in_deg=fwhm_in_deg, 
                    fwhm_out_deg=fwhm_out_deg, 
                    polarization=False, 
                    pixwin=pixwin
                )
                
                # Re-binarize the mask after spherical harmonic smoothing
                processed_mask = np.zeros_like(downgraded_mask, dtype=int)
                processed_mask[downgraded_mask >= mask_threshold] = 1
                
        # Construct the dataclass container
        template = ForegroundTemplate(
            name=name,
            map_data=map_array,
            frequency=frequency_ghz,
            unit=unit,
            nside=self.nside,
            component_type=component_type,
            source="custom_array",
            metadata={'original_nside': current_nside},
            mask=processed_mask
        )
        
        # Store in the generator's registry so it can be retrieved by MapXCorr
        self.templates[template.name] = template
        return template


class MapXCorr:
    """
    Cross-correlate a generic set of spatial component maps (e.g., PCA modes, 
    residual maps, or difference maps) with astrophysical foreground templates.
    """
    
    def __init__(self, component_maps: np.ndarray, mask: np.ndarray = None, comp_names=None):
        """
        Initialize cross-correlation analyzer.
        
        Parameters
        ----------
        component_maps : np.ndarray
            A 2D array of shape (n_pixels, n_components) containing the maps to be 
            analyzed (e.g., PCA components, difference maps, or residuals).
        mask : np.ndarray, optional
            A base boolean mask for analysis (True = include pixel). This base mask 
            is applied to all components, but additional invalid pixels (UNSEEN or NaN) 
            are dynamically masked out per-component.
        """
        self.component_maps = component_maps
        self.nside = hp.npix2nside(component_maps.shape[0])
        self.comp_names = comp_names
        self.templates = []
        
        n_pixels, n_components = component_maps.shape
        
        if mask is None:
            base_spatial_mask = np.ones(n_pixels, dtype=bool)
        else:
            base_spatial_mask = mask.astype(bool)
            
        self.masks = np.zeros((n_pixels, n_components), dtype=bool)
        
        for comp_idx in range(n_components):
            current_component_map = component_maps[:, comp_idx]
            
            unseen_pixels = np.isclose(current_component_map, hp.UNSEEN)
            nan_pixels = np.isnan(current_component_map)
            invalid_pixels = unseen_pixels | nan_pixels
            
            self.masks[:, comp_idx] = base_spatial_mask & ~invalid_pixels

    def _prepare_for_aps(self, map_data: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Prepares a map for spherical harmonic transformation.
        """
        prepared_map = np.copy(map_data)
        
        # Identify valid pixels (unmasked, seen, and not NaN)
        valid_pixels = (mask == 1) & (map_data != hp.UNSEEN) & ~np.isnan(map_data)
        
        if not np.any(valid_pixels):
            return np.zeros_like(map_data)
            
        # Remove monopole from the valid region
        valid_mean = np.mean(map_data[valid_pixels])
        prepared_map[valid_pixels] = map_data[valid_pixels] - valid_mean
        
        # Nullify invalid regions
        prepared_map[~valid_pixels] = 0.0
        
        return prepared_map

    def _apply_multipole_smoothing(self, spectrum: np.ndarray, nell_window: Optional[int]) -> np.ndarray:
        """Applies a moving average to reduce variance in the power spectrum."""
        if nell_window is None or nell_window < 2:
            return spectrum
        return uniform_filter1d(spectrum, size=nell_window, mode='nearest')
        
    def add_template(
        self, 
        template: ForegroundTemplate, 
        fwhm_in_deg: float = 0,
        fwhm_out_deg: float = 0,
        pixwin: bool = True
    ):
        """Add a foreground template for cross-correlation."""
        if template.nside != self.nside:
            warnings.warn("Template nside does not match component_maps nside. "
                          "Ensure templates are generated at the correct nside.")
        
        self.templates.append(template)
    
    def compute_pixel_correlation(
        self,
        component_idx: int,
        template: ForegroundTemplate,
        method: Literal['pearson', 'spearman'] = 'pearson',
    ) -> float:
        """
        Compute pixel-space correlation between a component map and a template.
        
        Parameters
        ----------
        component_idx : int
            Index of the component (column of component_maps matrix)
        template : ForegroundTemplate
            Foreground template
        method : str
            Correlation method: 'pearson' or 'spearman'
            
        Returns
        -------
        float
            Correlation coefficient
        """
        # Extract component map
        component_map = self.component_maps[:, component_idx]
    
        # Handle polarization:
        if template.map_data.ndim == 2:
            template_map = template.map_data[0]
        else:
            template_map = template.map_data
        
        # Construct the valid-pixel mask using the specific component's mask
        combined_valid_pixels = self.masks[:, component_idx].copy()

        if template.mask is not None:
            combined_valid_pixels &= template.mask.astype(bool)
            
        # Exclude hp.UNSEEN pixels from both maps.
        combined_valid_pixels &= (component_map != hp.UNSEEN)
        combined_valid_pixels &= (template_map != hp.UNSEEN)

        # Exclude NaN values
        combined_valid_pixels &= ~np.isnan(component_map)
        combined_valid_pixels &= ~np.isnan(template_map)
        
        valid_component_pixels = component_map[combined_valid_pixels]
        valid_template_pixels = template_map[combined_valid_pixels]
        
        if len(valid_component_pixels) == 0:
            return np.nan
        
        component_fluctuations = valid_component_pixels - np.mean(valid_component_pixels)
        template_fluctuations = valid_template_pixels - np.mean(valid_template_pixels)
        
        # Compute the correlation coefficient
        if method == 'pearson':
            correlation = np.corrcoef(component_fluctuations, template_fluctuations)[0, 1]
        elif method == 'spearman':
            correlation = spearmanr(component_fluctuations, template_fluctuations)[0]
        else:
            raise ValueError(f"Unknown correlation method: '{method}'. Expected 'pearson' or 'spearman'.")
        
        return float(correlation)
    
    def compute_angular_power_spectrum(
        self,
        component_idx: int,
        template: ForegroundTemplate,
        lmax: int = None,
        nell_window: int = None
    ) -> dict:
        """
        Compute cross-power spectrum C_ell and correlation coefficient r_ell.
        
        Parameters
        ----------
        component_idx : int
            Index of the component map
        template : ForegroundTemplate
            Foreground template
        lmax : int, optional
            Maximum multipole. Default: 3*nside - 1
        nell_window : int, optional
            Window size for smoothing the spectra before calculating r_ell
            
        Returns
        -------
        dict
            Dictionary containing ells, cl_cross, r_ell, and auto spectra.
        """
        if lmax is None:
            lmax = 3 * self.nside - 1
        
        # Extract maps
        comp_map = self.component_maps[:, component_idx]
        temp_map = template.map_data[0] if template.map_data.ndim == 2 else template.map_data
        
        # Combine the component-specific mask with the template mask
        combined_mask = self.masks[:, component_idx].copy()
        if template.mask is not None:
            combined_mask &= template.mask.astype(bool)
            
        # Clean maps for spherical harmonics
        comp_clean = self._prepare_for_aps(comp_map, combined_mask)
        temp_clean = self._prepare_for_aps(temp_map, combined_mask)
        
        # Compute raw power spectra
        cl_auto_comp = hp.anafast(comp_clean, lmax=lmax)
        cl_auto_temp = hp.anafast(temp_clean, lmax=lmax)
        cl_cross = hp.anafast(comp_clean, map2=temp_clean, lmax=lmax)
        
        ells = np.arange(len(cl_cross))
        
        # Smooth the physical variance (spectra) to reduce noise
        cl_auto_comp_sm = self._apply_multipole_smoothing(cl_auto_comp, nell_window)
        cl_auto_temp_sm = self._apply_multipole_smoothing(cl_auto_temp, nell_window)
        cl_cross_sm = self._apply_multipole_smoothing(cl_cross, nell_window)
        
        # Calculate scale-dependent correlation coefficient r_ℓ
        r_ell = np.zeros_like(cl_cross_sm)
        valid_power = (cl_auto_comp_sm > 0) & (cl_auto_temp_sm > 0)
        
        r_ell[valid_power] = cl_cross_sm[valid_power] / np.sqrt(
            cl_auto_comp_sm[valid_power] * cl_auto_temp_sm[valid_power]
        )
        
        return {
            'ells': ells,
            'cl_cross': cl_cross_sm,
            'r_ell': r_ell,
            'cl_auto_comp': cl_auto_comp_sm,
            'cl_auto_temp': cl_auto_temp_sm
        }
    
    def compute_all_correlations(
        self,
        n_components: int = None,
        include_pixel_correlations: bool = True, 
        include_angular_ps: bool = True,
        lmax: int = None,
        nell_window: int = None,
        method: str = 'pearson',
        idx_exclude: Optional[int] = None,
    ) -> XCorrResult:
        """
        Compute all cross-correlations between component maps and templates.
        
        Parameters
        ----------
        n_components : int, optional
            Number of components to analyze. Default: all
        include_angular_ps : bool
            Whether to compute angular power spectra
        lmax : int, optional
            Maximum multipole for power spectra
        method : str
            Correlation method for pixel correlations
        idx_exclude : int, optional
            Index of a component to explicitly ignore (e.g., a known CMB or noise mode)
            
        Returns
        -------
        XCorrResult
        """
        if n_components is None:
            n_components = self.component_maps.shape[1]
            if idx_exclude is not None: 
                n_components -= 1 
        
        n_templates = len(self.templates)
        
        if n_templates == 0:
            raise ValueError("No templates added. Use add_template() first.")
        
        


        # Component and template names
        if idx_exclude is not None:
            if self.comp_names is None:
                comp_names = [f"Comp_{i+1}" for i in range(n_components + 1) if (idx_exclude != i)]
            else:
                comp_names = [name for i, name in enumerate(self.comp_names) if (idx_exclude != i)]
            indices = np.delete(np.arange(n_components + 1), idx_exclude)
        else:
            if self.comp_names is None:
                comp_names = [f"Comp_{i+1}" for i in range(n_components)]
            else:
                comp_names = self.comp_names
            indices = np.arange(n_components)
            
        template_names = [t.name for t in self.templates]

        # Compute pixel correlations
        # Initialize correlation matrix
        corr_matrix = None
        pixel_corrs = {}
        if include_pixel_correlations:
            corr_matrix = np.zeros((len(indices), n_templates)) 
            for row_i, comp_index in enumerate(indices): 
                for j, template in enumerate(self.templates):
                    corr = self.compute_pixel_correlation(comp_index, template, method=method)
                    corr_matrix[row_i, j] = corr
                    pixel_corrs[f"{comp_names[row_i]}_{template_names[j]}"] = corr
        
        # Compute angular power spectra
        angular_ps = {}
        if include_angular_ps:
            for row_i, comp_index in enumerate(indices):
                for j, template in enumerate(self.templates):
                    # Store the complete dictionary returned by the updated method
                    aps_results = self.compute_angular_power_spectrum(
                        comp_index, template, lmax=lmax, nell_window=nell_window
                    )
                    angular_ps[f"{comp_names[row_i]}_{template_names[j]}"] = aps_results
        
        # Calculate the number of masked pixels for each included component
        n_masked_pixels_per_comp = {
            comp_names[row_i]: int(np.sum(~self.masks[:, comp_index]))
            for row_i, comp_index in enumerate(indices)
        }
        
        result = XCorrResult(
            correlation_matrix=corr_matrix,
            component_names=comp_names,
            template_names=template_names,
            angular_power_spectra=angular_ps if include_angular_ps else None,
            pixel_correlations=pixel_corrs,
            metadata={
                'n_components': n_components,
                'n_templates': n_templates,
                'method': method,
                'lmax': lmax,
                'nell_window': nell_window,
                'n_masked_pixels_per_component': n_masked_pixels_per_comp,
                'n_total_pixels': self.component_maps.shape[0]             
            }
        )
        
        return result
    
    def plot_correlation_matrix(
        self,
        result: XCorrResult,
        figsize: tuple = (10, 8),
        cmap: str = 'RdBu_r',
        vmin: float = -1,
        vmax: float = 1,
        save_path: str = None,
        title='',
        ylabel='Components',
        xlabel='Templates',
        xlab_rot=45,
    ):
        """Plot correlation matrix as a heatmap."""
        
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(result.correlation_matrix, cmap=cmap, vmin=vmin, vmax=vmax,
                      aspect='auto', interpolation='nearest')
        
        # Set ticks
        ax.set_xticks(np.arange(len(result.template_names)))
        ax.set_yticks(np.arange(len(result.component_names)))
        ax.set_xticklabels(result.template_names, rotation=xlab_rot, ha='right')
        ax.set_yticklabels(result.component_names)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Correlation Coefficient', rotation=270, labelpad=20)
        
        # Add values in cells
        for i in range(len(result.component_names)):
            for j in range(len(result.template_names)):
                text = ax.text(j, i, f'{result.correlation_matrix[i, j]:.2f}',
                             ha='center', va='center', color='black', fontsize=12)
        
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        
        plt.tight_layout()
        
        if save_path:
            try:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            except FileNotFoundError:
                print(f"{save_path} not found. Skipping saving plot.")
        
        return fig, ax
    
    def plot_angular_power_spectra(
        self,
        result: XCorrResult,
        component_idx: int,
        figsize: tuple = (10, 6),
        save_path: str = None
    ):
        """Plot angular power spectra for one spatial component vs all templates."""
        
        if result.angular_power_spectra is None:
            raise ValueError("Angular power spectra not computed.")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        comp_name = result.component_names[component_idx]
        
        for template_name in result.template_names:
            key = f"{comp_name}_{template_name}"
            if key in result.angular_power_spectra:
                ps_data = result.angular_power_spectra[key]
                ells = ps_data['ells']
                cl = ps_data['cl']
                
                # Plot ℓ(ℓ+1)C_ℓ/2π
                factor = ells * (ells + 1) / (2 * np.pi)
                ax.plot(ells, cl * factor, label=template_name, alpha=0.7)
        
        ax.set_xlabel(r'Multipole $\ell$')
        ax.set_ylabel(r'$\ell(\ell+1)C_\ell / 2\pi$')
        ax.set_title(f'Cross-Power Spectra: {comp_name} vs Templates')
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

    def compute_bootstrap_uncertainty(
        self,
        valid_component_pixels: np.ndarray,
        valid_template_pixels: np.ndarray,
        method: str = 'pearson',
        n_bootstraps: int = 1000
    ) -> tuple[float, float]:
        """
        Estimates the mean correlation coefficient and its 1-sigma uncertainty 
        using empirical bootstrap resampling.
        
        By drawing random samples with replacement from the extracted patch pixels, 
        we simulate the inherent spatial variance of the region. The spread (standard 
        deviation) of the resulting correlation distribution provides a robust statistical 
        uncertainty, accounting for local structures and noise that might bias a single measurement.
        
        Parameters:
        -----------
        valid_component_pixels : np.ndarray
            1D array of valid (unmasked) pixels for the target component map.
        valid_template_pixels : np.ndarray
            1D array of valid (unmasked) pixels for the template map.
        method : str
            Correlation method ('pearson' or 'spearman').
        n_bootstraps : int
            Number of bootstrap iterations.
            
        Returns:
        --------
        mean_correlation : float
            The mean correlation coefficient across all bootstrap iterations.
        uncertainty_1sigma : float
            The standard deviation of the correlation coefficients.
        """
        n_pixels = len(valid_component_pixels)
        bootstrap_correlations = np.zeros(n_bootstraps)
        
        for i in range(n_bootstraps):
            # Resample pixel indices with replacement
            resampled_indices = np.random.choice(n_pixels, size=n_pixels, replace=True)
            
            resampled_component = valid_component_pixels[resampled_indices]
            resampled_template = valid_template_pixels[resampled_indices]
            
            # Remove the mean (fluctuations only)
            comp_fluctuations = resampled_component - np.mean(resampled_component)
            temp_fluctuations = resampled_template - np.mean(resampled_template)
            
            if method == 'pearson':
                # [0, 1] extracts the cross-correlation off-diagonal element
                corr = np.corrcoef(comp_fluctuations, temp_fluctuations)[0, 1]
            else:
                corr = spearmanr(comp_fluctuations, temp_fluctuations)[0]
                
            bootstrap_correlations[i] = corr
            
        mean_correlation = float(np.mean(bootstrap_correlations))
        uncertainty_1sigma = float(np.std(bootstrap_correlations))
        
        return mean_correlation, uncertainty_1sigma

    def compute_gnomonic_correlations(
        self,
        lon, lat, patch_size_deg, 
        region_name: str = "",
        xsize: int = 400,
        method: str = 'pearson',
        n_components: int = None,
        idx_exclude: int = None,
        logs: bool = False,
        n_bootstraps: int = 1000,
    ) -> XCorrResult:
        """
        Compute correlations on the exact flat-sky square patch used by hp.gnomview.
        Includes optional bootstrap uncertainty estimation.
        """
        rot = (lon, lat, 0.0)
        reso = patch_size_deg * 60.0 / xsize

        # Determine components to use
        if n_components is None:
            n_components = self.component_maps.shape[1]
            if idx_exclude is not None: 
                n_components -= 1 

        if idx_exclude is not None:
            comp_names = [name for i, name in enumerate(self.comp_names) if (idx_exclude != i)] if self.comp_names else [f"Comp_{i+1}" for i in range(n_components + 1) if (idx_exclude != i)]
            indices = np.delete(np.arange(n_components + 1), idx_exclude)
        else:
            comp_names = self.comp_names if self.comp_names else [f"Comp_{i+1}" for i in range(n_components)]
            indices = np.arange(n_components)
            
        template_names = [t.name for t in self.templates]

        # Create one figure for the entire region extraction, reuse its ID for all maps, 
        # and clear its axes explicitly after each projection. 
        #  This eliminates using too much memory if called many times.
        projection_fig = plt.figure(figsize=(1, 1))

        # Helper function to silently project a map using hp.gnomview
        def _get_projected_map(spherical_map):
            """
            Projects a HEALPix spherical map onto a 2D flat-sky array.
            """
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                
                # Use the shared figure ID to avoid allocating new memory for every tracer
                projected_2d = hp.gnomview(
                    spherical_map,
                    rot=rot,
                    xsize=xsize,
                    ysize=xsize,
                    reso=reso,
                    return_projected_map=True,
                    fig=projection_fig.number,
                    cbar=False,
                    title=""
                )
                
                # Explicitly clear all axes/artists from the figure to detach 
                # the 2D arrays from matplotlib's backend cache.
                projection_fig.clf()
                
            return projected_2d.flatten()

        if logs: print(f"Projecting templates to flat sky for {region_name}...")
        flat_templates = []
        for t in self.templates:
            t_map = t.map_data[0] if t.map_data.ndim == 2 else t.map_data
            flat_templates.append(_get_projected_map(t_map))

        if logs: print(f"Projecting components to flat sky for {region_name}...")
        flat_components = []
        for idx in indices:
            c_map = self.component_maps[:, idx]
            flat_components.append(_get_projected_map(c_map))

        plt.close(projection_fig)

        # Initialize correlation matrix and uncertainty matrix
        n_templates = len(self.templates)
        corr_matrix = np.zeros((len(indices), n_templates))
        uncert_matrix = np.zeros((len(indices), n_templates))
        pixel_corrs = {}
        pixel_uncerts = {}

        # Compute correlations on the flattened 2D arrays
        for i, comp_flat in enumerate(flat_components):
            for j, temp_flat in enumerate(flat_templates):
                
                # Create validity mask for the 2D projected pixels
                valid = ~np.isnan(comp_flat) & ~np.isnan(temp_flat)
                valid &= ~np.isinf(comp_flat) & ~np.isinf(temp_flat)
                valid &= (comp_flat > -1e29) & (temp_flat > -1e29)
                
                c_valid = comp_flat[valid]
                t_valid = temp_flat[valid]
                
                if len(c_valid) < 2:
                    corr = np.nan
                    uncert = np.nan
                else:
                    if n_bootstraps > 0:
                        corr, uncert = self.compute_bootstrap_uncertainty(
                            c_valid, t_valid, method=method, n_bootstraps=n_bootstraps
                        )
                    else:
                        c_fluc = c_valid - np.mean(c_valid)
                        t_fluc = t_valid - np.mean(t_valid)
                        
                        if method == 'pearson':
                            corr = np.corrcoef(c_fluc, t_fluc)[0, 1]
                        else:
                            corr = spearmanr(c_fluc, t_fluc)[0]
                            
                        uncert = 0.0 # Standard fallback if bootstrap disabled
                        
                corr_matrix[i, j] = float(corr)
                uncert_matrix[i, j] = float(uncert)
                
                key = f"{comp_names[i]}_{template_names[j]}"
                pixel_corrs[key] = float(corr)
                pixel_uncerts[key] = float(uncert)

        # Build and return the result object
        return XCorrResult(
            correlation_matrix=corr_matrix,
            uncertainty_matrix=uncert_matrix,
            component_names=comp_names,
            template_names=template_names,
            angular_power_spectra=None, # Not valid for tiny flat sky patches
            pixel_correlations=pixel_corrs,
            pixel_uncertainties=pixel_uncerts,
            metadata={
                'region': region_name,
                'method': method,
                'xsize': xsize,
                'n_bootstraps': n_bootstraps
            }
        )


    def plot_aps_correlation_coefficient(
        self,
        result: XCorrResult,
        component_idx: int,
        figsize: tuple = (10, 6),
        save_path: str = None
    ):
        """Plot the scale-dependent correlation coefficient (r_ell) vs templates."""
        
        if result.angular_power_spectra is None:
            raise ValueError("Angular power spectra not computed. Set include_angular_ps=True.")
            
        fig, ax = plt.subplots(figsize=figsize)
        comp_name = result.component_names[component_idx]
        
        # Zero-correlation baseline
        ax.axhline(y=0.0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)
        
        for template_name in result.template_names:
            key = f"{comp_name}_{template_name}"
            if key in result.angular_power_spectra:
                ps_data = result.angular_power_spectra[key]
                
                # Plot r_ell
                ax.plot(ps_data['ells'], ps_data['r_ell'], label=template_name, linewidth=1.5)
        
        ax.set_xlabel(r'Multipole $\ell$', fontsize=12)
        ax.set_ylabel(r'Correlation Coefficient $r_\ell$', fontsize=12)
        
        title = f'Harmonic Cross-Correlation ($r_\\ell$): {comp_name} vs Templates'
        if result.metadata.get('nell_window'):
            title += f"\n(Smoothed with $\\Delta\\ell = {result.metadata['nell_window']}$)"
        ax.set_title(title, fontsize=14)
        
        # r_ℓ is mathematically bounded between -1 and +1
        ax.set_ylim(-1.1, 1.1)
        ax.legend(loc='best', frameon=False, fontsize=10)
        ax.grid(True, alpha=0.3, linestyle=':')
        
        plt.tight_layout()
        
        if save_path:
            try:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            except FileNotFoundError:
                print(f"{save_path} not found. Skipping saving plot.")
        
        return fig, ax

    def plot_aps_correlation_grid(
        self,
        result: XCorrResult,
        ncols: int = 3,
        figsize: tuple = (16, 12),
        save_path: str = None,
        legend_cols: int = None,
        n_comps: int = None,
        title: str = None,
    ):
        """
        Plots the scale-dependent correlation coefficient (r_ell) for all components 
        or n_comps if not None vs. physical templates in a grid of subplots.
        """
        if result.angular_power_spectra is None:
            raise ValueError("Angular power spectra not computed. Set include_angular_ps=True.")

        if n_comps is None: n_comps = len(result.component_names)
        nrows = int(np.ceil(n_comps / ncols))
        
        if nrows == 0: 
            nrows = 1
            

        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=figsize, sharex=True, sharey=True)
        
        if n_comps == 1:
            axes_flat = [axes]
        elif nrows == 1 or ncols == 1:
            axes_flat = axes.flatten()
        else:
            axes_flat = axes.flat
            
        if title is None:
            title_str = r'Harmonic Space Cross-Correlation ($r_\ell$): Components vs. Templates'
            nell_window = result.metadata.get('nell_window')
            if nell_window is not None and nell_window > 1:
                title_str += f'\n(Smoothed with $\\Delta\\ell = {nell_window}$)'
        else:
            title_str = title
            
        fig.suptitle(title_str, fontsize=16, y=0.97)
        
        for i in range(nrows * ncols):
            ax = axes_flat[i]
            
            # Remove the empty axes
            if i >= n_comps:
                fig.delaxes(ax)
                continue
                
            comp_name = result.component_names[i]
            
            ax.axhline(y=0.0, color='black', linestyle='--', linewidth=1.2, alpha=0.6)
            
            for template_name in result.template_names:
                key = f"{comp_name}_{template_name}"
                if key in result.angular_power_spectra:
                    ps_data = result.angular_power_spectra[key]
                    ax.plot(ps_data['ells'], ps_data['r_ell'], linewidth=1.5, label=template_name, alpha=0.8)
                    
            ax.set_title(comp_name, fontsize=12)
            ax.grid(True, alpha=0.3, linestyle=':')
            ax.set_ylim(-1.1, 1.1)
            
            if i % ncols == 0:
                ax.set_ylabel(r'Correlation Coefficient, $r_\ell$', fontsize=11)
                
            if (i + ncols) >= n_comps:
                ax.set_xlabel(r'Multipole, $\ell$', fontsize=11)

        # Unified legend 
        handles, labels = axes_flat[0].get_legend_handles_labels()

        if legend_cols is None:
            legend_cols = min(len(result.template_names), 6)
        
        fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 0.94), 
                   ncol=legend_cols, fontsize=12, frameon=False)
                   
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        plt.subplots_adjust(hspace=0.2, wspace=0.1)
        
        if save_path:
            try:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
            except FileNotFoundError:
                print(f"{save_path} not found. Skipping saving plot.")
                
        return fig, axes