"""Negative eigenvalues of the training kernel and random training sets: appendices B and E.

Taking the magnitude of the signal can produce negative eigenvalues for an odd number of branches, even without noise.
"""
import numpy as np

from common import (balanced, family, interval, label_grid, measured_kernels, project_psd, qkl_kernel, save,
                    svm_predict, symmetrize, test_set, training_set)

train, test = training_set(), test_set()
y, yt = train["y"], test["y"]
U, Ut = family(train), family(test)
simulated = qkl_kernel(U, U), qkl_kernel(Ut, U)


def analyse(K, Kt):
    w, s = np.linalg.eigvalsh(symmetrize(K)), K.max()
    f = lambda A: balanced(yt, svm_predict(A, Kt, y, s))
    return dict(negative_weight=float(-w[w < 0].sum() / np.abs(w).sum()), as_is=f(K), symmetrized=f(symmetrize(K)),
                projected=f(project_psd(K)))


out = {f"{name}_{n}_branch": analyse(np.abs(K) ** n, np.abs(Kt) ** n)
       for name, (K, Kt) in (("simulation", simulated), ("experiment", measured_kernels())) for n in (1, 2, 3)}

# 1000 random training sets of 30 unitaries from the lower half
thetas, alphas, labels = label_grid()
rng = np.random.default_rng(5)
lower = np.flatnonzero(alphas <= np.pi)
acc = {1: [], 2: [], 3: []}
for _ in range(1000):
    while True:
        i, j = rng.choice(lower, 30), rng.integers(0, 200, 30)
        yy = labels[i, j]
        if 0 < yy.sum() < 30:
            break
    V = family(dict(theta=thetas[j], alpha=alphas[i]))
    K, Kt = qkl_kernel(V, V), qkl_kernel(Ut, V)
    for n in acc:
        acc[n].append(balanced(yt, svm_predict(K ** n, Kt ** n, yy)))
for n, v in acc.items():
    out[f"random_training_sets_{n}_branch"] = dict(mean=float(np.mean(v)), range95=interval(v))
save("negative_eigenvalues", out)
for k, v in out.items():
    print(k, v)
