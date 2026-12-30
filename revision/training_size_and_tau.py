"""Figure 7(a) and (b): balanced accuracy versus the number of training unitaries and versus the evolution time tau.

Simulation for 1, 2 and 3 branches. The n-branch kernel is the n-th power of the single-branch kernel, which is checked
against the simulation of the full register in branches_as_powers.py.
Intervals: 2000 resamples of the test unitaries within each class.
"""
import numpy as np

from common import balanced, family, interval, qkl_kernel, resample, save, svm_predict, test_set, training_set
from all_classes import qkqi_star

BRANCHES = (1, 2, 3)
test = test_set()
Ut, yt = family(test), test["y"]
rng = np.random.default_rng(5)
sets = [resample(rng, yt) for _ in range(2000)]


def accuracies(d, star):
    """Balanced accuracy and its interval for each number of branches."""
    U, y = family(d), d["y"]
    K, Kt = qkl_kernel(U, U, star), qkl_kernel(Ut, U, star)
    out = {}
    for n in BRANCHES:
        p = svm_predict(K ** n, Kt ** n, y)
        out[n] = [balanced(yt, p), *interval([balanced(yt[i], p[i]) for i in sets])]
    return out


register = lambda e: qkqi_star(a1n=1, a2n=1, J1=8.7, J2=8.7, J3=1, e_factor=e)
size, tau = {n: {} for n in BRANCHES}, {n: {} for n in BRANCHES}
for n_train in range(6, 62, 2):
    d = training_set(n_train)
    if len(set(d["y"])) == 2:
        for n, r in accuracies(d, register(1)).items():
            size[n][n_train] = r
for e in np.linspace(0.01, 1, 33):
    for n, r in accuracies(training_set(34), register(e)).items():
        tau[n][float(e)] = r
save("training_size_and_tau", {"training_size": size, "tau": tau})
for n in BRANCHES:
    print(n, "branches, 30 training unitaries:", size[n][30])
