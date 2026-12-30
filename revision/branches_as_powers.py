"""Check that the n-branch kernel is the n-th power of the single-branch kernel (section 4.1).

The register with 1, 2 and 3 branches is simulated with qkqi_star.unitary_Qkernel for the 30 training unitaries, for the
full evolution time tau = 1/(2J) and for shorter ones. All other scripts then use powers of the single-branch kernel.
This does not hold for the averaged kernel of section 4.3, where the average is taken over the n-branch kernels.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from common import save, training_set
from all_classes import qkqi_star

E_FACTORS = (0.25, 0.5, 0.75, 1.0)  # tau in units of 1/(2J)


def simulated_kernel(args):
    branches, e_factor = args
    star = qkqi_star(a1n=branches, a2n=branches, J1=8.7, J2=8.7, J3=1, e_factor=e_factor)
    rho_th = star.ss.specie_thermal_state_full(specie=0, beta=1 / (2.083e10 * 298))
    train = training_set()
    U = [star.input_unitary(t, a) for t, a in zip(train["theta"], train["alpha"])]
    K = np.zeros((len(U), len(U)))
    for i in range(len(U)):
        for j in range(i + 1):
            K[i, j] = K[j, i] = star.unitary_Qkernel(rho_th, U[i], U[j])
    return K / K.max()


if __name__ == "__main__":
    cases = list(product((3, 2, 1), E_FACTORS))
    with ProcessPoolExecutor(4) as pool:
        K = dict(zip(cases, pool.map(simulated_kernel, cases)))
    deviation = {n: {e: float(np.abs(K[n, e] - K[1, e] ** n).max()) for e in E_FACTORS} for n in (2, 3)}
    save("branches_as_powers", {"largest_deviation": deviation})
    print("largest deviation of the simulated n-branch kernel from the n-th power:", deviation)
    assert max(max(d.values()) for d in deviation.values()) < 1e-6
