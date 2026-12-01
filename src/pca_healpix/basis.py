import numpy as np
import healpy as hp
from .models import *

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
        X (np.ndarray): Physical sky maps/coefficients. Shape: (N_components, N_pixels).
        S (np.ndarray): PCA eigenvectors.
        sigma (float/array): Map weights or noise standard deviation.
        return_transform (bool): If True, returns the transformation tensor T.
        
    Returns:
        M_pca (np.ndarray): PCA component maps, preserving hp.UNSEEN for masked pixels.
    """
    unseen_pixel_mask = np.any(X == hp.UNSEEN, axis=0)
    
    X_safe = np.copy(X)
    X_safe[:, unseen_pixel_mask] = 0.0

    if np.isscalar(sigma):
        sigma = np.full(A.shape[0], sigma)
        
    is_1d = isinstance(sigma, np.ndarray) and sigma.ndim == 1
    
    if not return_transform:
        D_phys = A @ X_safe
        if is_1d:
            D_norm = D_phys / sigma[:, np.newaxis]
        else:
            D_norm = D_phys / sigma
            
        M_pca = S @ D_norm
        M_pca[:, unseen_pixel_mask] = hp.UNSEEN
        
        return M_pca
        
    else:
        if is_1d:
            sigma_inv_diag = np.diag(1.0 / sigma)
            T = S @ sigma_inv_diag @ A
            M_pca = T @ X_safe
        else:
            A_over_sigma = A[:, :, np.newaxis] / sigma[:, np.newaxis, :]
            T = np.einsum('cn, ncp -> c...p', S, A_over_sigma)
            M_pca = np.einsum('cdp, dp -> cp', T, X_safe)
            
        M_pca[:, unseen_pixel_mask] = hp.UNSEEN
        
        return M_pca, T
    

def generate_me_basis(
        order_basis, freqs,
        dust_configs=None,
        synch_terms=None, 
        synch_model='powerlaw',     # Options: 'powerlaw', 'curvature', 'broken_powerlaw', 'galprop'
        A_s_map=None, beta_s_map=None, nu_s=None,
        c_s_map=None,nu_c_s=None,
        delta_s_map=None, nu_break_s=None, 
        alpha_shift=1.0,
        cmb_terms=None, cmb_map=None,
        uds_conv=1, uds_conv_cmb=1, 
        ff_terms=None, ff_model='powerlaw', A_ff_map=None, 
        beta_ff_map=None, nu_ff=None, EM_map=None, Te_map=None,
        ame_terms=None, A_a_map=None, nu_a=None,
        nu_peak_map=None, nu_peak_ref=None,
        ame2_terms=None, A_a2_map=None, nu_a2=None,
        nu_peak2_map=None, nu_peak2_ref=None, ame_sum=False,
        co10_terms=None, co10_map=None, 
        co21_terms=None, co21_map=None, 
        co32_terms=None, co32_map=None, 
        xline_terms=None, xline_map=None,
        uds_conv_ml=1, sum_lines=False,
        tsz_terms=None, y_map=None,
        fsm_terms=None, fsm_templates=None, 
        fsm_freqs=None, uds_conv_fsm=1,
        pah_terms=None, pah_map=None, pah_sed=None, 
        pah_freqs=None, uds_conv_pah=1,
        zodi_terms=None, zodi_templates=None, 
        zodi_freqs=None, uds_conv_zodi=1,
    ):
    D_COMPS = {}
    if dust_configs is not None:
        # Loop over as many dust components as the user provides
        for config in dust_configs:
            comp_name = config.get('name', 'd') # e.g., 'd1', 'd2'
            terms = config.get('terms', ['0'])
            label = config.get('label', None)
            
            dust_model = MBB(
                name=comp_name,
                A_map=config['A_map'], 
                beta_map=config['beta_map'], 
                T_map=config['T_map'], 
                nu0=config['nu0'], 
                uds_conv=uds_conv,
                label=label,
            )
            
            dust_comps, dust_labels = dust_model.get_expansion(freqs, terms=terms)
            dust_maps = dust_model.get_coefficient_maps(terms=terms)

            D_COMPS[comp_name] = {
                "comps": dust_comps,
                "labels": dust_labels,
                "maps": dust_maps,
            }

    if synch_terms: 
        # Select the appropriate synchrotron physics model
        if synch_model == 'powerlaw':
            synch = PowLaw(
                name='s',
                A_map=A_s_map, 
                beta_map=beta_s_map, 
                nu0=nu_s, 
                uds_conv=uds_conv
            )
        elif synch_model == 'curvature':
            synch = PowLawCurvature(
                name='s',
                A_map=A_s_map,
                beta_map=beta_s_map,
                c_map=c_s_map,
                nu0=nu_s,
                nu_c=nu_c_s,
                uds_conv=uds_conv
            )
        elif synch_model == 'broken_powerlaw':
            synch = BrokenPowerLaw(
                name='s',
                A_map=A_s_map,
                beta_map=beta_s_map,
                delta_map=delta_s_map,
                nu0=nu_s,
                nu_break=nu_break_s,
                uds_conv=uds_conv
            )
        elif synch_model == 'galprop':
            synch = SynchrotronGalprop(
                name='s',
                A_map=A_s_map,
                nu0=nu_s,
                uds_conv=uds_conv,
                alpha_shift=alpha_shift,
            )
        else:
            raise ValueError(
                f"Unknown synch_model: '{synch_model}'. \
                Available options: 'powerlaw', 'curvature', 'broken_powerlaw', 'galprop'."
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
        elif ff_model == "physical":
            print("FF physical model")
            freefree = FreeFree(
                name='f',
                EM=EM_map, 
                Te_map=Te_map, 
                uds_conv=uds_conv
            )
        else:
            raise ValueError(f"Unknown ff_model: '{ff_model}'. Use 'powerlaw' or 'physical'.")
        
        
        ff_comps, ff_labels = freefree.get_expansion(freqs, terms=ff_terms)
        ff_maps = freefree.get_coefficient_maps(terms=ff_terms)

        D_COMPS["f"] = {
            "comps": ff_comps,
            "labels": ff_labels,
            "maps": ff_maps,
        }

    if ame_sum:
        if ame_terms and ame2_terms:
            print("Combining AME components using PCA")
            
            # 1. Instantiate the two AME models
            ame1 = AMESpDust(
                name="a1", 
                uds_conv=uds_conv, 
                A_map=A_a_map, 
                nu_peak_map=nu_peak_map, 
                nu_ref=nu_a, 
                nu_peak_ref=nu_peak_ref
            )

            ame2 = AMESpDust(
                name="a2", 
                uds_conv=uds_conv, 
                A_map=A_a2_map, 
                nu_peak_map=nu_peak2_map, 
                nu_ref=nu_a2, 
                nu_peak_ref=nu_peak2_ref
            )

            # 2. Get their individual expansions
            ame1_comps, _ = ame1.get_expansion(freqs, terms=ame_terms)
            ame1_maps = ame1.get_coefficient_maps(terms=ame_terms)

            ame2_comps, _ = ame2.get_expansion(freqs, terms=ame2_terms)
            ame2_maps = ame2.get_coefficient_maps(terms=ame2_terms)

            # 3. Create dictionaries to hold the composite results
            composite_ame_comps = {}
            composite_ame_labels = {}
            composite_ame_maps = {}

            # 4. Loop through the requested moments (usually just '0' for AME sum)
            for moment in ame_terms:
                if moment in ame2_terms:
                    active_ame_seds = [ame1_comps[moment], ame2_comps[moment]]
                    active_ame_maps = [ame1_maps[moment], ame2_maps[moment]]
                    
                    # Apply PCA to find the dominant composite vector
                    comp_sed, comp_map = calculate_composite_line_pca(
                        active_ame_seds, 
                        active_ame_maps
                    )
                    
                    composite_ame_comps[moment] = comp_sed
                    composite_ame_maps[moment] = comp_map
                    
                    # Update label logic
                    if moment == '0':
                        composite_ame_labels[moment] = r"$S_{ame, PCA}$"
                    else:
                        composite_ame_labels[moment] = rf"$S_{{ame, PCA, {moment}}}$"
                else:
                    # If ame2 doesn't have this moment, just use ame1
                    composite_ame_comps[moment] = ame1_comps[moment]
                    composite_ame_maps[moment] = ame1_maps[moment]
                    composite_ame_labels[moment] = ame1.get_expansion(freqs, terms=[moment])[1][moment]

            # 5. Store the final composite in the main dictionary
            D_COMPS["a"] = {
                "comps": composite_ame_comps,
                "labels": composite_ame_labels,
                "maps": composite_ame_maps,
            }

    else:
        if ame_terms:
            print("Ame 1")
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
            print("AME 2")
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

    if sum_lines:
        active_line_seds = []
        active_line_maps = []
        if co10_terms:
            co10_model = CommanderLine(name='co10', target_channels_ghz=[100.0], A_map=co10_map, uds_conv=uds_conv_ml)
            co10_comps, _ = co10_model.get_expansion(freqs, terms=co10_terms)
            active_line_seds.append(co10_comps['0'])
            active_line_maps.append(co10_model.get_coefficient_maps(terms=co10_terms)['0'])

        if co21_terms:
            co21_model = CommanderLine(name='co21', target_channels_ghz=[217.0], A_map=co21_map, uds_conv=uds_conv_ml)
            co21_comps, _ = co21_model.get_expansion(freqs, terms=co21_terms)
            active_line_seds.append(co21_comps['0'])
            active_line_maps.append(co21_model.get_coefficient_maps(terms=co21_terms)['0'])

        if co32_terms:
            co32_model = CommanderLine(name='co32', target_channels_ghz=[353.0], A_map=co32_map, uds_conv=uds_conv_ml)
            co32_comps, labels = co32_model.get_expansion(freqs, terms=co32_terms)
            active_line_seds.append(co32_comps['0'])
            active_line_maps.append(co32_model.get_coefficient_maps(terms=co32_terms)['0'])

        if xline_terms:
            xline_model = CommanderLine(
                name='xline', 
                target_channels_ghz=[94.0, 100.0], 
                channel_ratios=[4.5, 1.0], 
                A_map=xline_map, 
                uds_conv=uds_conv_ml
            )
            print(f'channel ratios = {[4.5, 1.0]}')
            xline_comps, _ = xline_model.get_expansion(freqs, terms=xline_terms)
            active_line_seds.append(xline_comps['0'])
            active_line_maps.append(xline_model.get_coefficient_maps(terms=xline_terms)['0'])


        if len(active_line_seds) > 0:
            # Use data-driven PCA to find the best composite line basis
            composite_sed, composite_map = calculate_composite_line_pca(
                active_line_seds, 
                active_line_maps
            )
            
            # Add this dominant mode to your dictionary for the Moment Expansion
            D_COMPS["lines"] = {
                "comps": {"0": composite_sed},
                "labels": {"0": r"$S_{lines, PCA}$"},
                "maps": {"0": composite_map}
            }
    else:
        if co10_terms:
            co10 = CommanderLine(name='co10', target_channels_ghz=[100.0], A_map=co10_map, uds_conv=uds_conv_ml)
            comps, labels = co10.get_expansion(freqs, terms=co10_terms)
            maps = co10.get_coefficient_maps(terms=co10_terms)
            D_COMPS["co10"] = {"comps": comps, "labels": labels, "maps": maps}

        if co21_terms:
            co21 = CommanderLine(name='co21', target_channels_ghz=[217.0], A_map=co21_map, uds_conv=uds_conv_ml)
            comps, labels = co21.get_expansion(freqs, terms=co21_terms)
            maps = co21.get_coefficient_maps(terms=co21_terms)
            D_COMPS["co21"] = {"comps": comps, "labels": labels, "maps": maps}

        if co32_terms:
            co32 = CommanderLine(name='co32', target_channels_ghz=[353.0], A_map=co32_map, uds_conv=uds_conv_ml)
            comps, labels = co32.get_expansion(freqs, terms=co32_terms)
            maps = co32.get_coefficient_maps(terms=co32_terms)
            D_COMPS["co32"] = {"comps": comps, "labels": labels, "maps": maps}

        if xline_terms:
            xline = CommanderLine(
                name='xline', 
                target_channels_ghz=[94.0, 100.0], 
                channel_ratios=[1.0, 1.0], 
                A_map=xline_map, 
                uds_conv=uds_conv_ml
            )
            comps, labels = xline.get_expansion(freqs, terms=xline_terms)
            maps = xline.get_coefficient_maps(terms=xline_terms)
            D_COMPS["xline"] = {"comps": comps, "labels": labels, "maps": maps}

    if tsz_terms:
        tsz = ThermalSZ(
            name='tsz',
            y_map=y_map,              # Provide your Compton-y parameter map
            uds_conv=uds_conv_cmb     # Usually shares the CMB unit conversion
        )

        tsz_comps, tsz_labels = tsz.get_expansion(freqs, terms=tsz_terms)
        tsz_maps = tsz.get_coefficient_maps(terms=tsz_terms)

        D_COMPS["tsz"] = {
            "comps": tsz_comps,
            "labels": tsz_labels,
            "maps": tsz_maps,
        }

    if fsm_terms and fsm_templates is not None:
        fsm = TemplatePCA(
            name='fsm',
            templates=fsm_templates,  
            template_freqs=fsm_freqs,
            uds_conv=uds_conv_fsm
        )

        fsm_comps, fsm_labels = fsm.get_expansion(freqs, terms=fsm_terms)
        fsm_maps = fsm.get_coefficient_maps(terms=fsm_terms)

        D_COMPS["fsm"] = {
            "comps": fsm_comps,
            "labels": fsm_labels,
            "maps": fsm_maps,
        }
    if zodi_terms and zodi_templates is not None:
            zodi = TemplatePCA(
                name='zodi',
                templates=zodi_templates,  
                template_freqs=zodi_freqs,
                uds_conv=uds_conv_zodi,
            )
    
            zodi_comps, zodi_labels = zodi.get_expansion(freqs, terms=zodi_terms)
            zodi_maps = zodi.get_coefficient_maps(terms=zodi_terms)
    
            D_COMPS["zodi"] = {
                "comps": zodi_comps,
                "labels": zodi_labels,
                "maps": zodi_maps,
            }

    if pah_terms and pah_sed is not None and pah_freqs is not None:
        pah_model = FixedTemplateSED(
            name='pah',
            reference_freqs=pah_freqs,
            reference_sed=pah_sed,
            A_map=pah_map,
            uds_conv=uds_conv_pah
        )

        pah_comps, pah_labels = pah_model.get_expansion(freqs, terms=pah_terms)
        pah_maps = pah_model.get_coefficient_maps(terms=pah_terms)

        D_COMPS["pah"] = {
            "comps": pah_comps,
            "labels": pah_labels,
            "maps": pah_maps,
        }


    sed_expansion = []
    sed_labels = []
    maps_expansion = []
    for comp in order_basis:
        comp_name, moment = comp.rsplit("_", 1)
        sed_expansion.append(D_COMPS[comp_name]['comps'][moment])
        sed_labels.append(D_COMPS[comp_name]['labels'][moment])
        maps_expansion.append(D_COMPS[comp_name]['maps'][moment])

    A = build_expansion_matrix(sed_expansion)
    R, Q = orthogonalize_basis(A)[1:]
    X = np.vstack(maps_expansion)

    return {
        "labels": sed_labels, 
        "mixing_matrix": A,
        "physical_amplitudes": X,
        "orthonormal_amplitudes": R @ X,
        "orthonormal_basis": Q,
    }



def calculate_composite_line_pca(list_of_seds, list_of_maps):
    """
    Combines individual molecular line models and performs a Principal Component 
    Analysis (via SVD) to extract the dominant composite line map and its SED.
    
    Scientifically, this assumes that while different molecular transitions 
    (e.g., CO 1-0 vs 3-2) have slightly different morphologies due to excitation 
    conditions, they are largely co-spatial. The 1st principal component captures 
    this shared molecular cloud morphology, and the 1st eigenvector captures 
    the data-driven line ratios (SED).
    
    Parameters:
        list_of_seds (list of 1D arrays): SED vectors for each line (N_freqs).
        list_of_maps (list of 1D arrays): Unrolled spatial maps for each line (N_pixels).
        
    Returns:
        composite_sed (np.ndarray): The 1st eigenvector scaled by variance.
        composite_map (np.ndarray): The 1st principal component spatial map.
    """
    n_freqs = len(list_of_seds[0])
    n_pixels = len(list_of_maps[0])
    
    # 1. Build the total physical line emission matrix (N_freqs, N_pixels)
    total_line_emission = np.zeros((n_freqs, n_pixels))
    
    for sed, spatial_map in zip(list_of_seds, list_of_maps):
        # Outer product: distributes the line's SED across its spatial footprint
        total_line_emission += np.outer(sed, spatial_map)
        
    # 2. Perform Singular Value Decomposition (Uncentered PCA)
    # We use uncentered SVD here rather than strict PCA (mean-subtracted) 
    # because we want to model the absolute physical emission, not just the variance.
    U, S, Vh = np.linalg.svd(total_line_emission, full_matrices=False)
    
    # 3. Extract the dominant Rank-1 approximation
    # U[:, 0] is the spectral eigenvector (the composite SED)
    # Vh[0, :] is the spatial principal component (the composite map)
    # S[0] is the singular value (scaling amplitude)
    
    composite_sed = U[:, 0] * S[0]
    composite_map = Vh[0, :]
    
    # 4. Enforce physical positivity (SVD eigenvectors have arbitrary signs)
    # Molecular line emission should generally be positive.
    if np.sum(composite_sed) < 0:
        composite_sed *= -1.0
        composite_map *= -1.0
        
    return composite_sed, composite_map