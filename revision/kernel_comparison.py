"""Balanced accuracy of all kernels on the single-branch task: figure 4, sections 4.1 and 4.2, appendix E.

Default hyperparameters (C = 1, Gaussian kernels on standardized features with gamma = 'scale').
Intervals: 5000 resamples of the test unitaries, drawn with replacement within each class.
The interval of the measured kernel, which includes the measurement noise, is computed in measurement_noise.py.
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import (STAR, balanced, family, interval, label_grid, measured_kernels, output_state_kernel, project_psd,
                    qkl_kernel, resample, save, svm_predict, symmetrize, test_set, training_set, upper_half)

rng = np.random.default_rng(31)
train, test = training_set(), test_set()
y, yt, up = train["y"], test["y"], upper_half(test)
U, Ut = family(train), family(test)
K_sim, Kt_sim = qkl_kernel(U, U), qkl_kernel(Ut, U)
K_exp, Kt_exp = measured_kernels()

# qkl_kernel agrees with the simulation of the kernel circuit
rho_th = STAR.ss.specie_thermal_state_full(specie=0, beta=1 / (2.083e10 * 298))
U_reg = [STAR.input_unitary(t, a) for t, a in zip(train["theta"], train["alpha"])]
K_circuit = np.array([[STAR.unitary_Qkernel(rho_th, a, b) for b in U_reg] for a in U_reg])
assert np.allclose(K_circuit / K_circuit.max(), K_sim, atol=1e-7)


def gaussian(X, Xt, y=y):
    sc = StandardScaler().fit(X)
    return SVC(kernel="rbf", C=1, gamma="scale").fit(sc.transform(X), y).predict(sc.transform(Xt))


parameters = lambda d: np.c_[d["theta"], d["alpha"]]
with_symmetry = lambda d: np.c_[d["theta"], np.cos(2 * d["alpha"]), np.sin(2 * d["alpha"])]
entries = lambda Us: np.array([np.r_[u.real.ravel(), u.imag.ravel()] for u in Us])

preds = {
    "gaussian_parameters": gaussian(parameters(train), parameters(test)),
    "gaussian_entries_of_U": gaussian(entries(U), entries(Ut)),
    "gaussian_symmetry_built_in": gaussian(with_symmetry(train), with_symmetry(test)),
    "output_state_overlap": svm_predict(output_state_kernel(U, U), output_state_kernel(Ut, U), y),
    "qkl_simulation": svm_predict(K_sim, Kt_sim, y),
    "qkl_experiment": svm_predict(K_exp, Kt_exp, y),
    "qkl_simulation_3_branches": svm_predict(K_sim ** 3, Kt_sim ** 3, y),
}

all_sets = [resample(rng, yt) for _ in range(5000)]
upper_sets = [resample(rng, yt, up) for _ in range(5000)]
out = {}
for name, p in preds.items():
    out[name] = dict(all=balanced(yt, p), all_CI95=interval([balanced(yt[i], p[i]) for i in all_sets]),
                     upper=balanced(yt[up], p[up]), upper_CI95=interval([balanced(yt[i], p[i]) for i in upper_sets]))

# paired comparison of the experiment and the simulation
pe, ps = preds["qkl_experiment"], preds["qkl_simulation"]
n_exp, n_sim = int(np.sum((pe == yt) & (ps != yt))), int(np.sum((pe != yt) & (ps == yt)))
out["experiment_minus_simulation"] = dict(
    difference=balanced(yt, pe) - balanced(yt, ps),
    CI95=interval([balanced(yt[i], pe[i]) - balanced(yt[i], ps[i]) for i in all_sets]),
    only_experiment_correct=n_exp, only_simulation_correct=n_sim,
    mcnemar_p=float(binomtest(n_exp, n_exp + n_sim, 0.5).pvalue))


def variants(K, Kt):
    """Effect of symmetrizing the training kernel and of removing its negative eigenvalues."""
    w, V = np.linalg.eigh(symmetrize(K))
    s = K.max()
    f = lambda A: balanced(yt, svm_predict(A, Kt, y, s))
    return dict(as_measured=f(K), symmetrized=f(symmetrize(K)), projected=f(project_psd(K)),
                magnitudes_of_eigenvalues=f((V * np.abs(w)) @ V.T))


out["projection_experiment"], out["projection_simulation"] = variants(K_exp, Kt_exp), variants(K_sim, Kt_sim)

# correlation of the measured and the simulated kernel (appendix D)
corr = lambda a, b: float(np.corrcoef(a.ravel(), b.ravel())[0, 1])
out["correlation_experiment_simulation"] = dict(training=corr(K_exp, K_sim), test=corr(Kt_exp, Kt_sim))

# distance in (theta, alpha) between a test unitary and the closest class of a training unitary, alpha ~ alpha + pi
d_alpha = np.abs(test["alpha"][:, None] - train["alpha"][None]) % np.pi
d_alpha = np.minimum(d_alpha, np.pi - d_alpha)
out["closest_training_class_deg"] = float(np.degrees(np.hypot(test["theta"][:, None] - train["theta"][None], d_alpha).min()))
out["fraction_entangling_test"] = float(yt.mean())

# training only on alpha mod pi < pi/2, testing only on the others (simulation, 20 random draws)
thetas, alphas, labels = label_grid()
r = {"qkl": [], "gaussian_parameters": [], "gaussian_symmetry_built_in": []}
for _ in range(20):
    d = dict(theta=rng.uniform(0, np.pi, 400), alpha=rng.uniform(0, 2 * np.pi, 400))
    yy = np.array([labels[np.abs(alphas - a).argmin(), np.abs(thetas - t).argmin()] for t, a in zip(d["theta"], d["alpha"])])
    inside = np.mod(d["alpha"], np.pi) < np.pi / 2
    i, j = np.flatnonzero(inside)[:60], np.flatnonzero(~inside)
    V = family(d)
    G = qkl_kernel(V, V)
    r["qkl"].append(balanced(yy[j], svm_predict(G[np.ix_(i, i)], G[np.ix_(j, i)], yy[i], G.max())))
    for name, f in (("gaussian_parameters", parameters), ("gaussian_symmetry_built_in", with_symmetry)):
        X = f(d)
        r[name].append(balanced(yy[j], gaussian(X[i], X[j], yy[i])))
out["classes_outside_training_range"] = {k: dict(mean=float(np.mean(v)), std=float(np.std(v))) for k, v in r.items()}

save("kernel_comparison", out)
for k, v in out.items():
    print(k, v)
