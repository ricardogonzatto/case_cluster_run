import numpy as np
import matplotlib.pyplot as plt
import camb

directory_path = "./"

## KL Divergence
def calculate_kl_divergence(matrix):
  w, _ = np.linalg.eig(matrix)
  kl_P_assuming_Q = 0
  kl_Q_assuming_P = 0

  for eig in w:
    kl_P_assuming_Q += (np.log(np.abs(eig)) + 1/eig - 1)/2
    kl_Q_assuming_P += (-np.log(np.abs(eig)) + eig - 1)/2

  return np.real(kl_P_assuming_Q), np.real(kl_Q_assuming_P)


ell_max_list = np.arange(5, 26)

LAx_Lcircle = 0.9
cases = {
    "untilted": dict(L_circle=1.0,  x0="0_0_0"),
    "tilted":   dict(L_circle=0.714, x0="-0.1_0.35_0.0"),
}
top_list = ["E7"]
fname = "c_lmlpmp_{case}_{topology}_LA{LA:.2f}_LAy{LAy}_Ly{Ly}_L2x{L2x}_L2z{L2z}_x={x0}_lmax{ellmax}.npy"

# --- create ONCE, before the ellmax loop: one (len(ell_max_list), 2) array per case/topology
kl_TT  = {(case, top): np.zeros((len(ell_max_list), 2)) for case in cases for top in top_list}
kl_TEB = {(case, top): np.zeros((len(ell_max_list), 2)) for case in cases for top in top_list}

for j, ellmax in enumerate(ell_max_list):
    
    l_max = ellmax

    ## To compute the normalized matrix
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=67.5, ombh2=0.022, omch2=0.122, mnu=0.06, omk=0, tau=0.06)
    pars.InitPower.set_params(As=2e-9, ns=0.965, r=0.1)
    pars.set_for_lmax(l_max)
    pars.WantTensors = True

        # More accurate transfer functions. Takes longer time to run
    pars.set_accuracy(AccuracyBoost = 3, lAccuracyBoost = 3, lSampleBoost = 100)
    pars.Accuracy.IntkAccuracyBoost = 3
    pars.Accuracy.SourcekAccuracyBoost = 3

        # Get the CAMB functions and save them
    data = camb.get_transfer_functions(pars)
    results = camb.get_results(pars)
    powers = results.get_cmb_power_spectra(pars, raw_cl=True, CMB_unit='muK')['tensor']
    transfer_tensor = data.get_cmb_transfer_data(tp='tensor')

        # To get C_\ell in units of umK, we multiply by 1e6 (K to micro K) and the temperature of the CMB in K
    transfer_data = np.array(transfer_tensor.delta_p_l_k) * 1e6 * 2.7255
    print('Shape of transfer function from CAMB:', transfer_data.shape)

        # CAMB gives the transfer data for a set of k and ell. Store these values
        # and later we will use interpolation for other k/ell values.
        #k is in Mpc^{-1}
    k_list = np.array(transfer_tensor.q)
    ell_list = np.array(transfer_tensor.L)

    num_l_m = l_max * (l_max + 1) + l_max + 1 - 4     # = Sum[2 l+1, {l , l_min, l_max}], l_min = 2
    C_lmlpmp_TEB_E18 = np.zeros((3 * num_l_m, 3 * num_l_m), dtype=np.complex128) 

    # TT correlations
    for ell in range(2, l_max + 1):
        for m in range(-ell, ell + 1):
            lm_p_index = ell * (ell+1) + m  - 4
            C_lmlpmp_TEB_E18[lm_p_index, lm_p_index] = powers[ell, 0]
    # TE correlations
    for ell in range(2, l_max + 1):
        for m in range(-ell, ell + 1):
            lm_p_index = ell * (ell+1) + m  - 4
            C_lmlpmp_TEB_E18[lm_p_index + num_l_m, lm_p_index] = powers[ell, 3]
    # ET correlations
    for ell in range(2, l_max + 1):
        for m in range(-ell, ell + 1):
            lm_p_index = ell * (ell+1) + m  - 4
            C_lmlpmp_TEB_E18[lm_p_index, lm_p_index + num_l_m] = np.conjugate(powers[ell, 3])
    # EE correlations
    for ell in range(2, l_max + 1):
        for m in range(-ell, ell + 1):
            lm_p_index = ell * (ell+1) + m  - 4
            C_lmlpmp_TEB_E18[lm_p_index + num_l_m, lm_p_index + num_l_m] = powers[ell, 1]
    # BB correlations
    for ell in range(2, l_max + 1):
        for m in range(-ell, ell + 1):
            lm_p_index = ell * (ell+1) + m  - 4
            C_lmlpmp_TEB_E18[lm_p_index + 2 * num_l_m, lm_p_index + 2 * num_l_m] = powers[ell, 2]

    n = num_l_m
    C_TT_E18 = C_lmlpmp_TEB_E18[:n, :n]

    for case, p in cases.items():
        for topology in top_list:
            path = directory_path + fname.format(case=case, topology=topology, LA=LAx_Lcircle * p["L_circle"],
                                                 LAy=0.0, Ly=1.4, L2x=0.7, L2z=1, x0=p["x0"], ellmax=ellmax)
            C = np.load(path)

            # TT
            rel = np.linalg.solve(C_TT_E18, C[0])
            kl_TT[(case, topology)][j] = calculate_kl_divergence(rel)

            # TEB
            M = np.block([
                [C[0],          C[3],          C[5]],
                [C[3].conj().T, C[1],          C[4]],
                [C[5].conj().T, C[4].conj().T, C[2]],
            ])
            rel = np.linalg.solve(C_lmlpmp_TEB_E18, M)
            kl_TEB[(case, topology)][j] = calculate_kl_divergence(rel)

            print(f"lmax={ellmax} {case} {topology}: TT {kl_TT[(case, topology)][j]}, TEB {kl_TEB[(case, topology)][j]}")

# --- save AFTER the loop: one file per spectrum/case/topology, rows = ellmax 5..25
for (case, topology), arr in kl_TT.items():
    np.save(f"TT_{case}_kl_list_{topology}_LMAX5TO25.npy", arr)
for (case, topology), arr in kl_TEB.items():
    np.save(f"TEB_{case}_kl_list_{topology}_LMAX5TO25.npy", arr)
np.save("ell_max_list_LMAX5TO25.npy", ell_max_list)