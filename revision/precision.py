"""Figure 8 and figure 5(c): precision required by the averaged kernel of section 4.3, two branches, 144 local gates.

Gaussian errors, given relative to the mean kernel value, are added either to each kernel value (single scan) or to each
of the 144 separate measurements whose average gives a kernel value. Five noise draws per level.
Also: the kernel in terms of the Bloch vector lengths r, and r for every test unitary.
"""
import numpy as np

from common import save
from generalization import LOCAL_144, Bootstrap, haar_test_set, kernel_per_gate, predict, psi, training_unitaries

DRAWS = 5
U, y = training_unitaries()
H, yh = haar_test_set()
P, Ph = psi(U), psi(H)
boot = Bootstrap(yh)
R, Rt = kernel_per_gate(P, P, LOCAL_144, 2), kernel_per_gate(Ph, P, LOCAL_144, 2)
K, Kt = R.mean(0), Rt.mean(0)
mean = float(Kt.mean())
out = {"kernel_min_max": [float(Kt.min()), float(Kt.max())], "without_errors": boot(predict(K, Kt, y)),
       "single_scan": {}, "separate_measurements": {}}
for e in (0.01, 0.02, 0.05, 0.1):
    out["single_scan"][e] = boot([predict(K + e * mean * np.random.default_rng(s).normal(size=K.shape),
                                          Kt + e * mean * np.random.default_rng(100 + s).normal(size=Kt.shape), y)
                                  for s in range(DRAWS)])
for e in (0.1, 0.2, 0.5, 1.0, 2.0):
    preds = []
    for s in range(DRAWS):
        g = np.random.default_rng(s)
        preds.append(predict((R + e * mean * g.normal(size=R.shape)).mean(0),
                             (Rt + e * mean * g.normal(size=Rt.shape)).mean(0), y))
    out["separate_measurements"][e] = boot(preds)


def bloch_length(P):
    """Length of the Bloch vector of qubit A."""
    M = P.reshape(-1, 2, 2)
    rho = np.einsum("nab,ncb->nac", M, M.conj())
    return np.sqrt(np.clip(2 * np.einsum("nab,nba->n", rho, rho).real - 1, 0, None))


r, rh = bloch_length(P), bloch_length(Ph)
model = 36 / 25 + (rh[:, None] ** 2 - 3 / 5) * (r[None] ** 2 - 3 / 5)  # below equation (30)
ratio = Kt / model
out["bloch_vector_formula_max_relative_deviation"] = float(np.abs(ratio / ratio.mean() - 1).max())
out["r_test"], out["y_test"] = rh.tolist(), yh.tolist()
save("precision", out)
for k, v in out.items():
    if k not in ("r_test", "y_test"):
        print(k, v)
