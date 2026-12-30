"""Averaged kernel of section 4.3, |<psi_i| L |psi_j>|^(2n) with |psi> = U|00>, and the Haar-random test set."""
import numpy as np
from qutip import qeye, sigmax, sigmay, sigmaz
from scipy.stats import unitary_group

from common import balanced, family, is_entangling, project_psd, svm_predict, training_set

I2, X, Y, Z = qeye(2).full(), sigmax().full(), sigmay().full(), sigmaz().full()

N_HAAR = 3000


def haar_test_set():
    rng = np.random.default_rng(2028)
    U = np.array([unitary_group.rvs(4, random_state=rng) for _ in range(N_HAAR)])
    return U, np.array([is_entangling(u) for u in U])


def training_unitaries():
    d = training_set()
    return family(d), d["y"]


def psi(Us):
    """U|00> for every unitary."""
    return np.asarray(Us)[:, :, 0]


# Single-qubit 2-design: 1, X, Y, Z times rotations by 0, 120 and 240 degrees about (1, 1, 1)
_R = (I2 - 1j * X - 1j * Y - 1j * Z) / 2
DESIGN_12 = [P @ R for P in (I2, X, Y, Z) for R in (I2, _R, _R @ _R)]
LOCAL_144 = [np.kron(a, b) for a in DESIGN_12 for b in DESIGN_12]


def kernel_per_gate(PA, PB, gates, n):
    """|<psi_i| L |psi_j>|^(2n), indexed [L, i, j]."""
    return np.array([np.abs(PA.conj() @ (L @ PB.T)) ** (2 * n) for L in gates])


def predict(K, Kt, y):
    """SVM with C = 1 on the projected training kernel."""
    return svm_predict(project_psd(K), Kt, y)


class Bootstrap:
    """Balanced accuracy with 95% interval over the test unitaries and, if there are several, over the noise draws."""

    def __init__(self, y, n=4000):
        self.y, self.n = y, n
        self.idx = np.random.default_rng(7).integers(0, len(y), (n, len(y)))

    def __call__(self, preds):
        preds = np.atleast_2d(preds)
        draw = np.random.default_rng(8).integers(0, len(preds), self.n)
        ok, one = preds == self.y, self.y == 1
        b = np.empty(self.n)
        for k in range(self.n):  # mean of the accuracies on the two classes
            i = self.idx[k]
            c, o = ok[draw[k]][i], one[i]
            b[k] = (c[o].mean() + c[~o].mean()) / 2
        value = np.mean([balanced(self.y, p) for p in preds])
        return [float(value), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
