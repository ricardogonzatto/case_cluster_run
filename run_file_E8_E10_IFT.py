from numba import cuda
import os, multiprocessing as mp
from src.E8 import E8
from src.E10 import E10
import numpy as np
import time


def run_topology(topology, LAx, LAy, LBx = 0.1, LBz = 0.1, LCy = 0.1, l_max = 10, l_min = 2, x0 = np.array([0.0, 0.0, 0.0]), l_range= np.array([[2,2]]), lp_range= np.array([[2,2]])):

  if topology in ('E8', 'E10'):
    import parameter_files.default_E8 as parameter_file

    param = parameter_file.parameter
    param['topology'] = topology
    param['LAx'] = LAx
    param['LAy'] = LAy
    param['LBx'] = LBx
    param['LBz'] = LBz
    param['LCy'] = LCy

  param['l_max'] = l_max
  param['l_min'] = l_min
  param['node'] = 1
  param['x0'] = x0

  if param['topology'] == 'E8':
    a = E8(param=param, make_run_folder=True)
  elif param['topology'] == 'E10':
    a = E10(param=param, make_run_folder=True)
  else:
    exit()

  c_ell = a.calculate_c_lmlpmp(
    plot_param={
      'l_ranges':l_range,
      'lp_ranges': lp_range,
    }
  )

  return c_ell


#"/share/storage5/ricardogonzatto/cov_matrices_spaces/"
l_max = 45

L_Ay = 0.0
L_Bx = 0.7
L_Bz = 1
L_Cy = 1.4

for topology in ['E8', 'E10']:

    # untilted
    L_circle = 1
    for a in np.array([0.9, 1, 1.1, 1.2, 1.3]):
        C_lmlpmp_untilted = run_topology(topology = topology, LAx = a * L_circle, LAy = L_Ay, LBx = L_Bx, LBz = L_Bz, LCy = L_Cy,
                  l_max = l_max, x0= np.array([0.0, 0.0, 0.0], dtype=np.float64),
                  l_range = np.array([[2,l_max]]), lp_range = np.array([[2,l_max]]))

        np.save(f'c_lmlpmp_untilted_{topology}_LA{a * L_circle:.2f}_LAy{L_Ay}_LBx{L_Bx}_LBz{L_Bz}_LCy{L_Cy}_x=0_0_0_lmax{l_max}', C_lmlpmp_untilted)

    # tilted
    L_circle = 0.714
    for a in np.array([0.9, 1, 1.1, 1.2, 1.3]):
        C_lmlpmp_tilted = run_topology(topology = topology, LAx = a * L_circle, LAy = L_Ay, LBx = L_Bx, LBz = L_Bz, LCy = L_Cy,
                 l_max = l_max, x0= np.array([-0.1, 0.35, 0.0], dtype=np.float64),
                 l_range = np.array([[2,l_max]]), lp_range = np.array([[2,l_max]]))
        np.save(f'c_lmlpmp_tilted_{topology}_LA{a * L_circle:.2f}_LAy{L_Ay}_LBx{L_Bx}_LBz{L_Bz}_LCy{L_Cy}_x=-0.1_0.35_0.0_lmax{l_max}', C_lmlpmp_tilted)
