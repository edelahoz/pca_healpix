import math
import numpy as np
import scipy.constants as cte
from scipy.interpolate import interp1d
from astropy.io import fits
from pathlib import Path

from .data import get_galprop_file, get_spdust_file

DATA_PATH = Path(__file__).parent.parent.parent / "data"

# =====================================================================
# Helper Functions for Physical SEDs
# =====================================================================

def planck_f(nu, T):
    """Computes the Planck function."""
    x = cte.h * (nu * 1e9) / (cte.k * T)
    return 2 * cte.h * (nu * 1e9) ** 3 / (cte.c ** 2 * np.expm1(x))

def mbb(nu, nu0, beta_d, T):
    """Computes the Modified Black Body (MBB) SED."""
    return (nu / nu0) ** beta_d * planck_f(nu, T) / planck_f(nu0, T)


# --- AME Specific Helpers ---
_SPDUST_INTERP = None
_SPDUST_INTERP_PATH = None

def _get_spdust_interpolator(*, data_dir=None, download=True):
    """Lazily finds, downloads, and loads the SpDust template."""
    global _SPDUST_INTERP, _SPDUST_INTERP_PATH
    file_path = get_spdust_file(
        source_dir=DATA_PATH,
        data_dir=data_dir,
        download=download,
    )
    if _SPDUST_INTERP is None or _SPDUST_INTERP_PATH != file_path:
        
        freq_temp, emiss_temp = np.loadtxt(file_path, unpack=True)
        _SPDUST_INTERP = interp1d(
            np.log(freq_temp), 
            np.log(emiss_temp), 
            bounds_error=False, 
            fill_value=-np.inf
        )
        _SPDUST_INTERP_PATH = file_path
    return _SPDUST_INTERP

def evaluate_spdust_template(nu, *, data_dir=None, download=True):
    """Evaluates the underlying SpDust template at given frequency/frequencies."""
    interp = _get_spdust_interpolator(data_dir=data_dir, download=download)
    log_emiss = interp(np.log(nu))
    return np.exp(log_emiss)

def get_spdust_sed(
    freqs,
    nu_peak,
    nu_ref,
    nu_peak_ref=30.0,
    uds_conv=1.0,
    *,
    data_dir=None,
    download=True,
):
    """Core function to calculate the AME SpDust SED matching PySM3's implementation."""
    freqs = np.asarray(freqs)
    nu_eval = freqs * (nu_peak_ref / nu_peak)
    nu_ref_eval = nu_ref * (nu_peak_ref / nu_peak)
    
    emiss = evaluate_spdust_template(nu_eval, data_dir=data_dir, download=download)
    emiss_ref = evaluate_spdust_template(nu_ref_eval, data_dir=data_dir, download=download)
    
    sed = (emiss / emiss_ref) * (nu_ref / freqs)**2
    return sed * uds_conv

# --- Free-free Specific Helpers ---
def deprecated_get_freefree_sed(freqs, T_e, uds_conv=1.0):
    """
    Computes the physical Free-Free SED for an Emission Measure (EM) of 1 pc cm^-6.
    Uses the Draine 2011 Gaunt factor approximation.
    
    freqs: in GHz
    T_e: electron temperature in K
    """
    freqs = np.asarray(freqs)
    
    # 1. Draine 2011 Free-Free gaunt factor (g_ff)
    term = 5.960 - (np.sqrt(3) / np.pi) * np.log(freqs * (T_e / 10000.0)**-1.5)
    g_ff = np.log(np.exp(term) + np.e)
    
    # 2. Optical depth (tau) for EM = 1 pc cm^-6
    tau = 0.03014 * (T_e ** -1.5) * (freqs ** -2) * g_ff
    
    # 3. Physical intensity: I_nu = B_nu(T_e) * tau
    # planck_f returns SI intensity; multiplying by tau gives the free-free intensity
    return planck_f(freqs, T_e) * tau * uds_conv

def get_freefree_sed(freqs, T_e, uds_conv=1.0):
    """
    Computes the physical Free-Free SED for an Emission Measure (EM) of 1 pc cm^-6.
    Uses the Draine 2011 Gaunt factor approximation.
    
    Returns the SED in units dictated by uds_conv (typically MJy/sr per unit EM).
    
    Parameters:
        freqs: Frequency array in GHz
        T_e: Electron temperature in K
        uds_conv: Unit conversion array (e.g., K_RJ to MJy/sr)
    """
    print("new freefree sed")
    freqs = np.asarray(freqs)
    
    # 1. Calculate Draine 2011 Free-Free gaunt factor (g_ff)
    term = 5.960 - (np.sqrt(3) / np.pi) * np.log(freqs * (T_e / 10000.0)**-1.5)
    g_ff = np.log(np.exp(term) + np.e)
    
    # 2. Calculate Optical depth (tau) for EM = 1 pc cm^-6
    tau = 0.03014 * (T_e ** -1.5) * (freqs ** -2) * g_ff
    
    # 3. Calculate Brightness Temperature (T_b) in the optically thin limit.
    # T_b = T_e * (1 - e^-tau) ≈ T_e * tau
    temperature_brightness_rj = T_e * tau
    
    # 4. Apply unit conversion (K_RJ -> Target Intensity Unit)
    return temperature_brightness_rj * uds_conv

# --- Synchrotron Specific Helpers ---
def get_galprop_template(
        filename="COM_CompMap_Synchrotron-commander_0256_R2.00.fits", 
        alpha_shift=0.26, 
        path_file=None,
        data_dir=None,
        download=True,
        **_
    ):
    file_path = get_galprop_file(
        filename=filename,
        source_dir=path_file or DATA_PATH,
        data_dir=data_dir,
        download=download,
    )
    
    with fits.open(file_path) as hdul:
        nu_data_ghz = hdul[2].data['NU']  
        I_data = hdul[2].data['I']
        
    interp_func = interp1d(np.log10(nu_data_ghz), np.log10(I_data), 
                           kind='linear', fill_value='extrapolate')
    
    def fs(freq_ghz):
        return 10**(interp_func(np.log10(freq_ghz)))
    
    nu_shifted = nu_data_ghz * alpha_shift
    log_I = np.log(I_data)
    log_nu = np.log(nu_shifted)
    
    local_beta = np.gradient(log_I, log_nu) - 2.0
    
    return fs, nu_data_ghz, I_data, (nu_shifted, local_beta)


# =====================================================================
# Base Class
# =====================================================================

class MomentExpansionSED:
    """
    Base class for a physical SED and its Taylor/Moment expansion derivatives.
    """
    def __init__(self, name, uds_conv=1):
        self.name = name
        self.uds_conv = uds_conv

    def _check_max_order(self, n_dev):
        assert n_dev <= self.N_DEV_MAX, f"Moments above order {self.N_DEV_MAX} not available for {self.name}"


    def _compute_terms(self, freqs, **kwargs):
        """Returns a dict: {term_key: (array, label)}"""
        raise NotImplementedError("Subclasses must implement `_compute_terms`.")

    def _compute_coefficient_maps(self, **kwargs):
        """Returns a dict: {term_key: map_array}"""
        raise NotImplementedError("Subclasses must implement `_compute_coefficient_maps`.")

    def get_expansion(self, freqs, terms=None, **kwargs):
        """
        Retrieves the requested SED expansion arrays and labels as dictionaries.
        
        Returns:
            components_dict (dict): {term_key: sed_array}
            labels_dict (dict): {term_key: label_string}
        """
        freqs = np.asarray(freqs)
        n_dev = max((len(s) for s in terms if s != "0"), default=0) 
        self._check_max_order(n_dev)
        term_dict = self._compute_terms(freqs, n_dev=n_dev, **kwargs)
        
        if terms is None:
            terms = list(term_dict.keys())
            
        components = {}
        labels = {}
        
        for t in terms:
            if t not in term_dict:
                valid_keys = list(term_dict.keys())
                raise ValueError(f"Term '{t}' not recognized for {self.name}. Valid terms: {valid_keys}")
            
            components[t] = term_dict[t][0]
            labels[t] = term_dict[t][1]
            
        return components, labels

    def get_coefficient_maps(self, terms, **kwargs):
        """
        Retrieves the physical map combinations for the requested terms as a dictionary.
        
        Returns:
            maps_dict (dict): {term_key: map_array}
        """
        n_dev = max((len(s) for s in terms if s != "0"), default=0) 
        self._check_max_order(n_dev)
        map_dict = self._compute_coefficient_maps(n_dev=n_dev, **kwargs)
        
        if terms is None:
            terms = list(map_dict.keys())
            
        maps = {}
        for t in terms:
            if t not in map_dict:
                valid_keys = list(map_dict.keys())
                raise ValueError(f"Term '{t}' not recognized for {self.name} maps. Valid terms: {valid_keys}")
            maps[t] = map_dict[t]
            
        return maps


# =====================================================================
# Physical Models
# =====================================================================

class MBB(MomentExpansionSED):
    """Modified Black Body Dust Model and its moment expansions."""
    N_DEV_MAX = 3
    
    def __init__(self, name='dust', A_map=None, beta_map=None, T_map=None, nu0=None, uds_conv=1, label=None):
        super().__init__(name, uds_conv=uds_conv)
        assert A_map is not None, "A_map is required"
        assert beta_map is not None, "beta_d_map is required"
        assert T_map is not None, "T_d_map is required"
        assert nu0 is not None, "nu_d is required"

        self.A_map = A_map 
        self.beta_map = beta_map
        self.beta = np.mean(beta_map)
        self.T_map = T_map
        self.T = np.mean(T_map)
        self.nu0 = nu0
        self.label = label


    def _compute_terms(self, freqs, n_dev=2):
        S_0 = mbb(freqs, self.nu0, self.beta, self.T) * self.uds_conv

        if self.label is not None:
            label = self.label
        else:
            label = self.name
        terms = {'0': (S_0, rf"$S_{{{label}}}$")}

        if n_dev >= 1:
            x = cte.h * freqs * 1e9 / (cte.k * self.T)
            x0 = cte.h * self.nu0 * 1e9 / (cte.k * self.T)

            f_x  = x * np.exp(x) / np.expm1(x)
            f_x0 = x0 * np.exp(x0) / np.expm1(x0)

            S_b = np.log(freqs / self.nu0) * S_0
            S_T = S_0 / self.T * (f_x - f_x0)
            
            terms['b'] = (S_b, rf"$S_{{{label},\beta}}$")
            terms['T'] = (S_T, rf"$S_{{{label},T}}$")

        if n_dev >= 2:
            g_x  = f_x * (1 - (x / np.expm1(x)))
            g_x0 = f_x0 * (1 - (x0 / np.expm1(x0)))

            S_bb = np.log(freqs / self.nu0) ** 2 * S_0
            S_bT = np.log(freqs / self.nu0) * S_T
            S_TT = S_T / self.T * (f_x - f_x0) - (S_T / self.T) - (S_0 / self.T ** 2) * (g_x - g_x0)
            
            terms['bb'] = (S_bb, rf"$S_{{{label},\beta^2}}$")
            terms['bT'] = (S_bT, rf"$S_{{{label},\beta T}}$")
            terms['TT'] = (S_TT, rf"$S_{{{label},T^2}}$")
            
        if n_dev >= 3:
            h_x  = x * g_x * (1 - x / np.expm1(x)) 
            h_x0 = x0 * g_x0 * (1 - x0 / np.expm1(x0))
            j_x = x * f_x / np.expm1(x) * (1 + f_x) 
            j_x0 = x0 * f_x0 / np.expm1(x0) * (1 + f_x0)

            S_bbb = np.log(freqs / self.nu0) ** 3 * S_0
            S_bbT = np.log(freqs / self.nu0) ** 2 * S_T
            S_bTT = np.log(freqs / self.nu0) * S_TT
            
            terms['bbb'] = (S_bbb, rf"$S_{{{self.name},\beta^3}}$")
            terms['bbT'] = (S_bbT, rf"$S_{{{self.name},\beta^2 T}}$")
            terms['bTT'] = (S_bTT, rf"$S_{{{self.name},\beta T^2}}$")
            raise NotImplementedError("Missing TTT derivative")

        return terms

    def _compute_coefficient_maps(self, n_dev=1):
        d_b = self.beta_map - self.beta
        d_T = self.T_map - self.T

        coeff = {'0': self.A_map,}
        for n in range(1, n_dev + 1):
            coeff[n * 'b'] = self.A_map * d_b ** n / math.factorial(n)

        if n_dev >= 1:
            coeff['T'] = self.A_map * d_T
        if n_dev >= 2:
            coeff['TT'] = self.A_map * d_T ** 2 / 2.0
            coeff['bT'] = self.A_map * d_b * d_T
        if n_dev >= 3:
            coeff['bbT'] = self.A_map * (d_b**2 * d_T) / 2.0
            coeff['bTT'] = self.A_map * d_b * (d_T**2) / 2.0
            coeff['TTT'] = self.A_map * (d_T**3) / 6.0
        
        return coeff


class PowLaw(MomentExpansionSED):
    """Power Law Model and its moment expansions."""
    N_DEV_MAX = np.inf

    def __init__(self, name='synch', A_map=None, beta_map=None, nu0=None, uds_conv=1):
        super().__init__(name, uds_conv=uds_conv)
        assert A_map is not None, "A_map is required"
        assert beta_map is not None, "beta_map is required"
        assert nu0 is not None, "nu0 is required"
        
        self.A_map = A_map 
        self.beta_map = beta_map
        self.beta = np.mean(beta_map)
        self.nu0 = nu0

    def _compute_terms(self, freqs, n_dev=2):
        S_0 = (freqs / self.nu0) ** self.beta * self.uds_conv
        terms = {'0': (S_0, rf"$S_{{{self.name}}}$")}
        
        for n in range(1, n_dev + 1):
            terms[n * 'b'] = ((np.log(freqs / self.nu0) ** n) * S_0, rf"$S_{{{self.name},\beta^{n}}}$" if n > 1 else rf"$S_{{{self.name},\beta}}$")

            
        return terms

    def _compute_coefficient_maps(self, n_dev=1):
        d_b = self.beta_map - self.beta

        coeff = {'0': self.A_map,}
        for n in range(1, n_dev + 1):
            coeff[n * 'b'] = self.A_map * d_b ** n / math.factorial(n)

        return coeff


class PowLawCurvature(MomentExpansionSED):
    """
    Power law emission model with spectral curvature (log-parabola).
    Expanded with respect to spectral index (beta) and curvature (c).
    """
    N_DEV_MAX = 2
    
    def __init__(self, name='synch_curv', A_map=None, beta_map=None, c_map=None, 
                 nu0=None, nu_c=23.0, uds_conv=1.0):
        super().__init__(name, uds_conv=uds_conv)
        assert A_map is not None, "A_map is required"
        assert beta_map is not None, "beta_map is required"
        assert c_map is not None, "c_map is required"
        assert nu0 is not None, "nu0 is required"
        
        self.A_map = A_map
        self.beta_map = beta_map
        self.c_map = c_map
        
        self.beta = np.mean(beta_map)
        self.c = np.mean(c_map)
        
        self.nu0 = nu0
        self.nu_c = nu_c

    def _compute_terms(self, freqs, n_dev=0):
        freqs = np.asarray(freqs)
        
        log_freq_ratio = np.log(freqs / self.nu0)
        log_curvature = np.log(freqs / self.nu_c)
        
        effective_beta = self.beta + self.c * log_curvature
        S_0 = ((freqs / self.nu0) ** effective_beta) * self.uds_conv
        
        terms = {'0': (S_0, rf"$S_{{{self.name}}}$")}
        
        if n_dev >= 1:
            S_beta = S_0 * log_freq_ratio
            terms['b'] = (S_beta, rf"$S_{{{self.name}, \beta}}$")
            
            S_c = S_0 * log_curvature * log_freq_ratio
            terms['c'] = (S_c, rf"$S_{{{self.name}, c}}$")
            
        if n_dev >= 2:
            terms['bb'] = (S_beta * log_freq_ratio, rf"$S_{{{self.name}, \beta\beta}}$")
            terms['cc'] = (S_c * log_curvature * log_freq_ratio, rf"$S_{{{self.name}, cc}}$")
            terms['bc'] = (S_beta * log_curvature * log_freq_ratio, rf"$S_{{{self.name}, \beta c}}$")

        return terms

    def _compute_coefficient_maps(self, n_dev=0):
        delta_beta = self.beta_map - self.beta
        delta_c = self.c_map - self.c
        
        maps = {'0': self.A_map}
        
        if n_dev >= 1:
            maps['b'] = self.A_map * delta_beta
            maps['c'] = self.A_map * delta_c
            
        if n_dev >= 2:
            maps['bb'] = self.A_map * (delta_beta**2) / 2.0
            maps['cc'] = self.A_map * (delta_c**2) / 2.0
            maps['bc'] = self.A_map * (delta_beta * delta_c) 

        return maps


class BrokenPowerLaw(MomentExpansionSED):
    N_DEV_MAX = 2
    
    def __init__(self, name='synch_bpl', A_map=None, beta_map=None, delta_map=None, 
                 nu0=None, nu_break=None, uds_conv=1.0):
        super().__init__(name, uds_conv=uds_conv)
        assert A_map is not None, "A_map is required"
        assert beta_map is not None, "beta_map is required"
        assert delta_map is not None, "delta_map is required"
        assert nu0 is not None, "nu0 is required"
        assert nu_break is not None, "nu_break is required"
        
        self.A_map = A_map
        self.beta_map = beta_map
        self.delta_map = delta_map  # This is the 'delta_index' from your code
        
        self.beta_0 = np.mean(beta_map) if beta_map is not None else None
        self.delta_0 = np.mean(delta_map) if delta_map is not None else None
        
        self.nu0 = nu0
        self.nu_break = nu_break

    def _compute_terms(self, freqs, n_dev=0):
        freqs = np.asarray(freqs)
        
        S_0 = np.zeros_like(freqs, dtype=float)
        log_factor_beta = np.zeros_like(freqs, dtype=float)
        log_factor_delta = np.zeros_like(freqs, dtype=float)
        
        # Mask for frequencies below and above the break
        low_mask = freqs < self.nu_break
        high_mask = freqs >= self.nu_break
        
        # --- Case 1: Frequencies below the break ---
        low_freqs = freqs[low_mask]
        if len(low_freqs) > 0:
            S_0[low_mask] = (low_freqs / self.nu0) ** (self.beta_0 + self.delta_0)
            
            log_ratio_low = np.log(low_freqs / self.nu0)
            log_factor_beta[low_mask] = log_ratio_low
            log_factor_delta[low_mask] = log_ratio_low

        # --- Case 2: Frequencies above the break ---
        high_freqs = freqs[high_mask]
        if len(high_freqs) > 0:
            flux_at_break = (self.nu_break / self.nu0) ** (self.beta_0 + self.delta_0)
            S_0[high_mask] = flux_at_break * ((high_freqs / self.nu_break) ** self.beta_0)
            
            log_factor_beta[high_mask] = np.log(high_freqs / self.nu0)
            log_factor_delta[high_mask] = np.log(self.nu_break / self.nu0)
            
        # Apply unit conversions
        S_0 *= self.uds_conv
        terms = {'0': (S_0, rf"$S_{{{self.name}}}$")}
        

        if n_dev >= 1:
            S_beta = S_0 * log_factor_beta
            terms['b'] = (S_beta, rf"$S_{{{self.name}, \beta}}$")
            
            S_delta = S_0 * log_factor_delta
            terms['d'] = (S_delta, rf"$S_{{{self.name}, \delta}}$")
            
        if n_dev >= 2:
            terms['bb'] = (S_beta * log_factor_beta, rf"$S_{{{self.name}, \beta\beta}}$")
            terms['dd'] = (S_delta * log_factor_delta, rf"$S_{{{self.name}, \delta\delta}}$")
            terms['bd'] = (S_beta * log_factor_delta, rf"$S_{{{self.name}, \beta\delta}}$")

        return terms

    def _compute_coefficient_maps(self, n_dev=0):
        diff_beta = self.beta_map - self.beta_0
        diff_delta = self.delta_map - self.delta_0
        
        maps = {'0': self.A_map}
        
        if n_dev >= 1:
            maps['b'] = self.A_map * diff_beta
            maps['d'] = self.A_map * diff_delta
            
        if n_dev >= 2:
            maps['bb'] = self.A_map * (diff_beta**2) / 2.0
            maps['dd'] = self.A_map * (diff_delta**2) / 2.0
            maps['bd'] = self.A_map * (diff_beta * diff_delta)

        return maps

class SynchrotronGalprop(MomentExpansionSED):
    N_DEV_MAX = 0
    
    def __init__(self, name='synch_galprop', A_map=None, nu0=None, 
                 alpha_shift=1.0, uds_conv=1.0, **kwargs):
        super().__init__(name, uds_conv=uds_conv)
        assert A_map is not None, "A_map is required"
        
        self.A_map = A_map

        fs_func, _, _, _ = get_galprop_template(alpha_shift=alpha_shift, **kwargs)
        self.fs_func = fs_func

        self.nu0 = nu0
        self.alpha_shift = alpha_shift

    def _compute_terms(self, freqs, n_dev=0):
        freqs = np.asarray(freqs)
        
        fs_target = self.fs_func(freqs / self.alpha_shift)
        fs_ref = self.fs_func(self.nu0 / self.alpha_shift)
        
        factor_1 = (self.nu0 / freqs) ** 2
        factor_2 = fs_target / fs_ref
        
        S_0 = factor_1 * factor_2 * self.uds_conv
        
        terms = {'0': (S_0, rf"$S_{{{self.name}}}$")}
        return terms

    def _compute_coefficient_maps(self, n_dev=0):
        maps = {'0': self.A_map}
        return maps
    
class CMBAnisotropies(MomentExpansionSED):
    """Blackbody Model and its moment expansions."""
    N_DEV_MAX = 3
    
    def __init__(self, name='cmb', T_map_K=None, T_CMB=2.7255, uds_conv=1):
        super().__init__(name, uds_conv=uds_conv)
        assert T_map_K is not None, "T anistropies map is required"
        
        self.T_map_Kelvin = T_map_K
        self.T_CMB = T_CMB

    def _compute_terms(self, freqs, n_dev=2):
        S_0 = planck_f(freqs, self.T_CMB) * self.uds_conv
        terms = {}

        if n_dev >= 1:
            x = cte.h * freqs * 1e9 / (cte.k * self.T_CMB)
            # x e^x / (e^x -1) = - x / (e^{-x}-1)
            f_x = -x  / (np.expm1(-x))
            
            # First derivative w.r.t T (Standard CMB Anisotropy SED)
            S_T = (S_0 / self.T_CMB) * f_x
            terms['T'] = (S_T, rf"$S_{{{self.name},T}}$")

        if n_dev >= 2:
            # x / (e^x - 1) = -x * e^{-x} / (e^{-x}-1)
            x_over_expm1 = - x * np.exp(-x) / np.expm1(-x)

            g_x = f_x * (1 - x_over_expm1)
            
            # Second derivative w.r.t T
            S_TT = (S_T / self.T_CMB) * f_x - (S_T / self.T_CMB) - (S_0 / self.T_CMB**2) * g_x
            terms['TT'] = (S_TT, rf"$S_{{{self.name},T^2}}$")
            
        if n_dev >= 3:
            h_x = x * g_x * (1 - x_over_expm1)
            
            # Third derivative w.r.t T
            S_TTT = (S_TT / self.T_CMB) * f_x - (2 * S_TT / self.T_CMB) - (S_T / self.T_CMB**2) * g_x \
                    + (S_T / self.T_CMB**2) * f_x - (S_T / self.T_CMB**2) * g_x - (S_0 / self.T_CMB**3) * h_x
            terms['TTT'] = (S_TTT, rf"$S_{{{self.name},T^3}}$")

        return terms

    def _compute_coefficient_maps(self, n_dev=1):
        # Convert map to base SI units (Kelvins) so powers scale correctly
        delta_T_kelvin = self.T_map_Kelvin

        coeff = {}
        if n_dev >= 1:
            coeff['T'] = delta_T_kelvin
        if n_dev >= 2:
            coeff['TT'] = (delta_T_kelvin ** 2) / 2.0
        if n_dev >= 3:
            coeff['TTT'] = (delta_T_kelvin ** 3) / 6.0
        
        return coeff

class AMESpDust(MomentExpansionSED):
    """AME SpDust Model matching PySM3's a1 component."""
    N_DEV_MAX = 2  # Updated to support up to 2nd derivative

    def __init__(self, name="ame", uds_conv=1, A_map=None, nu_peak_map=None, nu_ref=None, nu_peak_ref=None):
        super().__init__(name, uds_conv=uds_conv)

        assert A_map is not None, "A_map is required"
        assert nu_peak_map is not None, "nu_peak_map is required"
        assert nu_ref is not None, "nu_ref is required"
        assert nu_peak_ref is not None, "nu_peak_ref is required"
        self.A_map = A_map
        self.nu_peak_map = nu_peak_map
        self.nu_peak = np.mean(self.nu_peak_map)

        self.nu_ref = nu_ref
        self.nu_peak_ref = nu_peak_ref
        self.delta_nu_peak = 0.1

    def _compute_terms(self, freqs, n_dev=1):
        S_0 = get_spdust_sed(
            freqs, 
            nu_peak=self.nu_peak, 
            nu_ref=self.nu_ref, 
            nu_peak_ref=self.nu_peak_ref, 
            uds_conv=self.uds_conv
        )
        terms = {'0': (S_0, rf"$S_{{{self.name}}}$")}
        
        if n_dev >= 1:
            comp_plus = get_spdust_sed(
                freqs, 
                nu_peak=self.nu_peak + self.delta_nu_peak, 
                nu_ref=self.nu_ref, 
                nu_peak_ref=self.nu_peak, 
                uds_conv=self.uds_conv
            )
            comp_minus = get_spdust_sed(
                freqs, 
                nu_peak=self.nu_peak - self.delta_nu_peak, 
                nu_ref=self.nu_ref, 
                nu_peak_ref=self.nu_peak, 
                uds_conv=self.uds_conv
            )
            
            # 1st Derivative (Central Difference)
            S_p = (comp_plus - comp_minus) / (2 * self.delta_nu_peak)
            terms['p'] = (S_p, rf"$S_{{{self.name},\nu}}$")
            
        if n_dev >= 2:
            # 2nd Derivative (Central Difference)
            S_pp = (comp_plus - 2 * S_0 + comp_minus) / (self.delta_nu_peak ** 2)
            terms['pp'] = (S_pp, rf"$S_{{{self.name},\nu\nu}}$")
            
        return terms

    def _compute_coefficient_maps(self, n_dev=1):
        # Taylor expansion offset (delta)
        d_p = self.nu_peak_map - self.nu_peak

        coeff = {'0': self.A_map}
        
        if n_dev >= 1:
            # 1st order Taylor term (removed trailing comma bug)
            coeff['p'] = self.A_map * d_p
            
        if n_dev >= 2:
            # 2nd order Taylor term: (1/2) * f'' * (delta)^2
            coeff['pp'] = self.A_map * 0.5 * (d_p ** 2)
            
        return coeff
    
class FreeFree(MomentExpansionSED):
    """
    Free-Free Model and its moment expansions w.r.t Electron Temperature (T_e).
    """
    N_DEV_MAX = 2

    def __init__(self, name='freefree', EM=None, Te_map=None, uds_conv=1):
        super().__init__(name, uds_conv=uds_conv)
        assert EM is not None, "EM (Emission Measure) is required for Free-Free"
        assert Te_map is not None, "Te_map is required for Free-Free"
        
        self.EM = EM # pc cm^-6
        self.Te_map = Te_map
        self.Te = np.mean(Te_map)

        print("FreeFree class has not been debugged yet")

    def _compute_terms(self, freqs, n_dev=1, delta_Te=100.0):
        S_0 = get_freefree_sed(freqs, self.Te, uds_conv=self.uds_conv)
        terms = {'0': (S_0, rf"$S_{{{self.name}}}$")}
        
        if n_dev >= 1:
            S_plus = get_freefree_sed(freqs, self.Te + delta_Te, uds_conv=self.uds_conv)
            S_minus = get_freefree_sed(freqs, self.Te - delta_Te, uds_conv=self.uds_conv)
            
            S_T = (S_plus - S_minus) / (2 * delta_Te)
            terms['T'] = (S_T, rf"$S_{{{self.name},T_e}}$")
            
        if n_dev >= 2:
            S_TT = (S_plus - 2*S_0 + S_minus) / (delta_Te**2)
            terms['TT'] = (S_TT, rf"$S_{{{self.name},T_e^2}}$")
            
        return terms

    def _compute_coefficient_maps(self, n_dev=1):
        d_Te = self.Te_map - self.Te

        coeff = {'0': self.EM}
        if n_dev >= 1:
            coeff['T'] = self.EM * d_Te
        if n_dev >= 2:
            coeff['TT'] = self.EM * (d_Te ** 2) / 2.0
            
        return coeff

class CommanderLine(MomentExpansionSED):
    """
    Assigns Commander line products to the specific frequency channels they 
    are known to contaminate, matching the Planck 2015 component separation logic.
    """
    N_DEV_MAX = 0
    
    def __init__(self, name, target_channels_ghz, A_map=None, uds_conv=1, channel_ratios=None):
        super().__init__(name, uds_conv=uds_conv)
        assert A_map is not None, f"A_map is required for {self.name}"
        
        self.A_map = A_map
        self.target_channels_ghz = np.atleast_1d(target_channels_ghz)
        
        # If the line affects multiple channels differently (like the X-line)
        if channel_ratios is None:
            self.channel_ratios = np.ones_like(self.target_channels_ghz, dtype=float)
        else:
            self.channel_ratios = np.atleast_1d(channel_ratios)

    def _compute_terms(self, freqs, n_dev=0):
        freqs = np.asarray(freqs)
        S_0 = np.zeros_like(freqs, dtype=float)
        
        # Manually assign the line amplitude to the specified target channels
        for target_freq, ratio in zip(self.target_channels_ghz, self.channel_ratios):
            # Find the exact channel index in your discrete freqs array
            idx_channel = np.argmin(np.abs(freqs - target_freq))
            
            if isinstance(self.uds_conv, np.ndarray):
                S_0[idx_channel] = ratio * self.uds_conv[idx_channel]
            else:
                S_0[idx_channel] = ratio * self.uds_conv
                
        return {'0': (S_0, rf"$S_{{{self.name}}}$")}

    def _compute_coefficient_maps(self, n_dev=0):
        return {'0': self.A_map}



class ThermalSZ(MomentExpansionSED):
    """
    Thermal Sunyaev-Zeldovich (tSZ) effect model.
    
    The tSZ effect describes the spectral distortion of the CMB caused by 
    inverse Compton scattering off hot electrons. The amplitude of this 
    effect is tracked by the dimensionless Compton-y parameter map.
    
    This class models the standard non-relativistic tSZ spectral signature.
    """
    N_DEV_MAX = 0

    def __init__(self, name='tsz', y_map=None, T_CMB=2.7255, uds_conv=1):
        """
        Parameters:
            name (str): Component identifier.
            y_map (np.ndarray): Physical map of the Compton-y parameter.
            uds_conv (float/array): Unit conversion factor (e.g., to MJy/sr or K_RJ).
        """
        super().__init__(name, uds_conv=uds_conv)
        assert y_map is not None, "y_map (Compton-y amplitude) is required for ThermalSZ"
        
        self.y_map = y_map
        self.T_CMB = T_CMB

    def _compute_terms(self, freqs_ghz, n_dev=0):
        """
        Calculates the frequency dependence of the tSZ effect in physical intensity units.
        """
        freqs_hz = freqs_ghz * 1e9
        
        # x = h*nu / k*T
        x = (cte.h * freqs_hz) / (cte.k * self.T_CMB)
        
        # Dimensionless tSZ shape (Delta T / T)
        # coth(x/2) = (e^x + 1) / (e^x - 1) = (1 + e^{-x}) / (1 - e^{-x}))
        coth_half_x = -(1 + np.exp(-x)) / np.expm1(-x)
        spectral_dependence = (x * coth_half_x - 4.0)
        
        # Factors for CMB Intensity temperature derivative shape
        B_nu = planck_f(freqs_ghz, self.T_CMB) 
        # x e^x / (e^x -1) = - x / (e^{-x}-1)
        f_x = -x  / (np.expm1(-x)) 
      
        
        # SED
        # Delta_I = y * (Delta T / T) * (T * dB_nu/dT)
        S_0 = spectral_dependence * (B_nu * f_x) * self.uds_conv
        
        terms = {'0': (S_0, rf"$S_{{{self.name}}}$")}
        
        return terms

    def _compute_coefficient_maps(self, n_dev=0):
        """
        Returns the zero-th moment spatial map (the Compton-y map).
        """
        coeff = {'0': self.y_map}
        return coeff


class TemplatePCA(MomentExpansionSED):
    """
    Data-driven emission model based on multi-frequency templates.
    
    Decomposes the data matrix D (N_pix, N_freqs) such that D = M @ S.
    - S (eigenvectors) represent the SED and its moment expansion derivatives.
    - M (amplitudes) represent the spatial coefficient maps.
    
    If evaluated at frequencies other than the template_freqs, the SED is 
    linearly interpolated. Frequencies outside the template bounds evaluate to 0.
    """
    
    def __init__(self, name='template_pca', template_freqs=None, templates=None, 
                 M=None, S=None, uds_conv=1.0):
        super().__init__(name, uds_conv=uds_conv)
        
        if template_freqs is None:
            raise ValueError("Must provide 'template_freqs' corresponding to the template/S columns.")
        self.template_freqs = np.asarray(template_freqs)

        if M is not None and S is not None:
            self.M = np.asarray(M)  # (N_pix, N_components)
            self.S = np.asarray(S)  # (N_components, N_freqs)
            self.N_DEV_MAX = self.S.shape[0] - 1
            
        elif templates is not None:
            D = np.asarray(templates).T # (N_pix, N_freqs)
            
            # SVD: D = U @ diag(s) @ Vh
            U, s_vals, Vh = np.linalg.svd(D, full_matrices=False)
            
            # Eigenvectors 
            self.S = Vh # (N_components, N_freqs)
            
            # M: PCA component maps 
            self.M = U * s_vals # (N_pix, N_components)
            self.N_DEV_MAX = self.S.shape[0] - 1
            
        else:
            raise ValueError("Must provide either 'templates' OR both 'M' and 'S'.")
            
        if self.template_freqs.shape[0] != self.S.shape[1]:
            raise ValueError(
                f"Length of template_freqs ({self.template_freqs.shape[0]}) must match "
                f"the number of frequency columns in templates/S ({self.S.shape[1]})."
            )
        
        # Enforce physical positivity on the dominant (0th) spectral component.
        if np.sum(self.S[0]) < 0:
            self.S[0] *= -1.0
            self.M[:, 0] *= -1.0

    def _compute_terms(self, freqs, n_dev=0):
        freqs = np.asarray(freqs)
        terms = {}
                
        S_interp = np.zeros((n_dev + 1, len(freqs))) # (n_dev + 1, len(freqs))
        
        # Interpolate each eigenvector to the requested frequencies
        for i in range(n_dev + 1):
            interp_func = interp1d(
                self.template_freqs, 
                self.S[i, :], 
                kind='linear',       
                bounds_error=False,  
                fill_value=0.0       # Assume SED is 0 outside the bounds
            )
            S_interp[i, :] = interp_func(freqs)
        
        # SED (0th order moment / 1st Eigenvector)
        terms['0'] = (S_interp[0] * self.uds_conv, rf"$S_{{{self.name}}}$")
        
        # Higher-order eigenvectors represent orthogonal spectral variations
        for n in range(1, n_dev + 1):
            key = f'p{n}'
            terms[key] = (S_interp[n] * self.uds_conv, rf"$S_{{{self.name}, PCA_{n}}}$")
            
        return terms

    def _compute_coefficient_maps(self, n_dev=0):
        maps = {}
        
        # Base amplitude map (0th principal component map)
        maps['0'] = self.M[:, 0]
        
        # Higher-order spatial variation maps
        for n in range(1, n_dev + 1):
            key = f'p{n}'
            maps[key] = self.M[:, n]
            
        return maps

class FixedTemplateSED(MomentExpansionSED):
    """
    Generic model for emission defined by a fixed SED and a spatial amplitude map.
    """
    N_DEV_MAX = 0
    
    def __init__(self, name, reference_freqs=None, reference_sed=None, 
                 A_map=None, uds_conv=1.0):
        super().__init__(name, uds_conv=uds_conv)
        assert A_map is not None, f"A_map is required for {self.name}"
        assert reference_freqs is not None, f"reference_freqs is required for {self.name}"
        assert reference_sed is not None, f"reference_sed is required for {self.name}"
        
        self.A_map = A_map
        self.reference_freqs = np.asarray(reference_freqs)
        self.reference_sed = np.asarray(reference_sed)

    def _compute_terms(self, freqs, n_dev=0):
        freqs = np.asarray(freqs)
        
        # Interpolate the fixed SED to the requested frequencies
        interp_func = interp1d(
            self.reference_freqs, 
            self.reference_sed, 
            kind='linear', 
            bounds_error=False, 
            fill_value=0.0
        )
        S_0 = interp_func(freqs) * self.uds_conv
        
        return {'0': (S_0, rf"$S_{{{self.name}}}$")}

    def _compute_coefficient_maps(self, n_dev=0):
        return {'0': self.A_map}
