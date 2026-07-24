import numpy as np
from .models import MBB, PowLaw, CMBAnisotropies, AMESpDust

def build_expansion_matrix(sed_components):
    """
    Stacks individual SED derivative arrays into a design matrix A.
    
    Parameters:
        sed_components (list of 1D arrays): e.g., [S_d, S_d_b, S_s, ...]
        
    Returns:
        np.ndarray: Matrix A of shape (N_freqs, N_components)
    """
    return np.column_stack(sed_components)

def orthogonalize_basis(A):
    """
    Performs QR decomposition to get an orthonormal basis.
    
    Parameters:
        A (np.ndarray): Design matrix from moment expansion.
        
    Returns:
        Q (np.ndarray): Orthogonal basis matrix (N_freqs, N_components).
        R (np.ndarray): Upper triangular matrix.
        ortho_base (np.ndarray): Transposed orthogonal basis (N_components, N_freqs).
    """
    Q, R = np.linalg.qr(A)
    return Q, R, Q.T

def predict_pca_components(A, X, S, sigma=1.0, return_transform=False):
    """
    Projects physical sky maps into PCA space.
    
    Parameters:
        A (np.ndarray): Expansion matrix (N_freqs, N_components).
        X (np.ndarray): Physical sky maps/coefficients.
        S (np.ndarray): PCA eigenvectors.
        sigma (float/array): Map weights or noise standard deviation.
        return_transform (bool): If True, returns the transformation tensor T.
    """
    if np.isscalar(sigma):
        sigma = np.full(A.shape[0], sigma)
        
    is_1d = isinstance(sigma, np.ndarray) and sigma.ndim == 1
    
    if not return_transform:
        D_phys = A @ X
        if is_1d:
            D_norm = D_phys / sigma[:,np.newaxis]
        else:
            D_norm = D_phys / sigma
        M_pca = S @ D_norm
        return M_pca
    else:
        if is_1d:
            sigma_inv_diag = np.diag(1.0 / sigma)
            T = S @ sigma_inv_diag @ A
            M_pca = T @ X
        else:
            A_over_sigma = A[:, :, np.newaxis] / sigma[:, np.newaxis, :]
            T = np.einsum('cn, ncp -> c...p', S, A_over_sigma)
            M_pca = np.einsum('cdp, dp -> cp', T, X)
        return M_pca, T
    

def generate_me_basis(
        order_basis, freqs,
        dust_terms=None, A_d_map=None, beta_d_map=None, T_d_map=None, nu_d=None,
        synch_terms=None, A_s_map=None, beta_s_map=None, nu_s=None,
        cmb_terms=None, cmb_map=None,
        uds_conv=1, uds_conv_cmb=1, 
        ff_terms=None, ff_model='powerlaw', A_ff_map=None, 
        beta_ff_map=None, nu_ff=None,
        ame_terms=None, A_a_map=None, nu_a=None,
        nu_peak_map=None, nu_peak_ref=None,
        ame2_terms=None, A_a2_map=None, nu_a2=None,
        nu_peak2_map=None, nu_peak2_ref=None,
    ):
    D_COMPS = {}
    if dust_terms:
        dust = MBB(
            name='d',
            A_map=A_d_map, 
            beta_map=beta_d_map, 
            T_map=T_d_map, 
            nu0=nu_d, 
            uds_conv=uds_conv
        )

        
        dust_comps, dust_labels = dust.get_expansion(freqs, terms=dust_terms)
        dust_maps = dust.get_coefficient_maps(terms=dust_terms)

        D_COMPS["d"] = {
            "comps": dust_comps,
            "labels": dust_labels,
            "maps": dust_maps,
        }

    if synch_terms: 
        synch = PowLaw(
            name='s',
            A_map=A_s_map, 
            beta_map=beta_s_map, 
            nu0=nu_s, 
            uds_conv=uds_conv
        )

        synch_comps, synch_labels = synch.get_expansion(freqs, terms=synch_terms)
        synch_maps = synch.get_coefficient_maps(terms=synch_terms)

        D_COMPS["s"] = {
            "comps": synch_comps,
            "labels": synch_labels,
            "maps": synch_maps,
        }
    if cmb_terms:
        cmb = CMBAnisotropies(
            name='c',
            T_map_K=cmb_map,
            uds_conv=uds_conv_cmb,
        )

        cmb_comps, cmb_labels = cmb.get_expansion(freqs, terms=cmb_terms)
        cmb_maps = cmb.get_coefficient_maps(terms=cmb_terms)

        D_COMPS["c"] = {
            "comps": cmb_comps,
            "labels": cmb_labels,
            "maps": cmb_maps,
        }
    if ff_terms:
        if ff_model == "powerlaw":
            freefree = PowLaw(
                name='ff',
                A_map=A_ff_map, 
                beta_map=beta_ff_map, 
                nu0=nu_ff, 
                uds_conv=uds_conv
            )
        else:
            raise NotImplementedError
        
        ff_comps, ff_labels = freefree.get_expansion(freqs, terms=ff_terms)
        ff_maps = freefree.get_coefficient_maps(terms=ff_terms)

        D_COMPS["f"] = {
            "comps": ff_comps,
            "labels": ff_labels,
            "maps": ff_maps,
        }
    if ame_terms:
        
        ame = AMESpDust(
            name="a", 
            uds_conv=uds_conv, 
            A_map=A_a_map, 
            nu_peak_map=nu_peak_map, 
            nu_ref=nu_a, 
            nu_peak_ref=nu_peak_ref
        )
        ame_comps, ame_labels = ame.get_expansion(freqs, terms=ame_terms)
        ame_maps = ame.get_coefficient_maps(terms=ame_terms)

        D_COMPS["a"] = {
            "comps": ame_comps,
            "labels": ame_labels,
            "maps": ame_maps,
        }
    if ame2_terms:
        ame2 = AMESpDust(
            name="a2", 
            uds_conv=uds_conv, 
            A_map=A_a2_map, 
            nu_peak_map=nu_peak2_map, 
            nu_ref=nu_a2, 
            nu_peak_ref=nu_peak2_ref
        )
        ame2_comps, ame2_labels = ame2.get_expansion(freqs, terms=ame2_terms)
        ame2_maps = ame2.get_coefficient_maps(terms=ame2_terms)
        D_COMPS["a2"] = {"comps": ame2_comps, "labels": ame2_labels, "maps": ame2_maps}


    sed_expansion = []
    sed_labels = []
    maps_expansion = []
    for comp in order_basis:
        comp_name, moment = comp.split("_")
        sed_expansion.append(D_COMPS[comp_name]['comps'][moment])
        sed_labels.append(D_COMPS[comp_name]['labels'][moment])
        maps_expansion.append(D_COMPS[comp_name]['maps'][moment])

    A = build_expansion_matrix(sed_expansion)
    Y = orthogonalize_basis(A)[-1]
    X = np.vstack(maps_expansion)

    return {
        "labels": sed_labels, 
        "mixing_matrix": A,
        "physical_basis": X,
        "orthonormal_basis": Y,
    }
