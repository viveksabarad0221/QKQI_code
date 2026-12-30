"""Figure 5(a) and (b): trained on the 30 unitaries of the experiment, tested on 3000 Haar-random unitaries, two branches.

(a) feature map of the experiment, and the encoding of equation (29) without and with the average over 144 local gates
(b) the average taken in a single scan with field gradients, versus the number of 1H phase windings across the sample

Gradient average: on each spin L = Rz(m1 Phi) Ry(90) Rz(m2 Phi) Ry(54.74) Rz(m3 Phi) with m = (1, 5, 25). The phase Phi
is uniform over the windings, and that of 19F is scaled by the ratio of the gyromagnetic ratios. J evolution and
diffusion during the gradients are neglected. The sample average of L x L x L* x L* is computed exactly, frequency by
frequency.
"""
import numpy as np

from common import qkl_kernel, save
from generalization import LOCAL_144, Bootstrap, haar_test_set, kernel_per_gate, predict, psi, training_unitaries

N = 2                          # branches
GAMMA_F_H = 40.078 / 42.577    # gyromagnetic ratio of 19F relative to 1H
M = np.array([1, 5, 25])       # gradient areas

Ry = lambda t: np.array([[np.cos(t / 2), -np.sin(t / 2)], [np.sin(t / 2), np.cos(t / 2)]], complex)
_fourfold = lambda P: np.kron(np.kron(P, P), np.kron(P.conj(), P.conj()))
_bits = np.array([[(k >> (3 - c)) & 1 for c in range(4)] for k in range(16)])
_s = (1 - 2 * _bits) @ np.array([-1, -1, 1, 1]) / 2    # frequency of each element of L x L x L* x L* under Rz
AMP = np.einsum("ka,al->kal", _fourfold(Ry(np.pi / 2)), _fourfold(Ry(np.arccos(1 / np.sqrt(3)))))
FREQ = M[0] * _s[:, None, None] + M[1] * _s[None, :, None] + M[2] * _s[None, None, :]


def phase_average(w, phi_max):
    """Mean of exp(i w Phi) for Phi uniform on [0, phi_max]."""
    out = np.ones_like(w, dtype=complex)
    nz = np.abs(w) > 1e-12
    out[nz] = 0 if np.isinf(phi_max) else (np.exp(1j * w[nz] * phi_max) - 1) / (1j * w[nz] * phi_max)
    return out


def gradient_average(windings):
    """Sample average of (L_A x L_A x L_A* x L_A*) x (L_B x L_B x L_B* x L_B*)."""
    T = np.zeros((16, 16, 16, 16), complex)
    for a in range(16):
        for b in range(16):
            w = FREQ[:, a, :][:, None, :, None] + GAMMA_F_H * FREQ[:, b, :][None, :, None, :]
            T += AMP[:, a, :][:, None, :, None] * AMP[:, b, :][None, :, None, :] * phase_average(w, 2 * np.pi * windings)
    return T.reshape(256, 256)


def state_vectors(P, left):
    """|psi>|psi><psi|<psi|, reordered so that the four copies of qubit A come first."""
    f = "i,j,k,l->ijkl"
    v = [np.einsum(f, p.conj(), p.conj(), p, p) if left else np.einsum(f, p, p, p.conj(), p.conj()) for p in P]
    return np.array([t.reshape((2,) * 8).transpose(0, 2, 4, 6, 1, 3, 5, 7).reshape(256) for t in v])


U, y = training_unitaries()
H, yh = haar_test_set()
P, Ph = psi(U), psi(H)
boot = Bootstrap(yh)
out = {"fraction_entangling": float(yh.mean())}
out["feature_map_of_experiment"] = boot(predict(qkl_kernel(U, U) ** N, qkl_kernel(H, U) ** N, y))
one = [np.eye(4)]
out["without_average"] = boot(predict(kernel_per_gate(P, P, one, N)[0], kernel_per_gate(Ph, P, one, N)[0], y))
K, Kt = kernel_per_gate(P, P, LOCAL_144, N).mean(0), kernel_per_gate(Ph, P, LOCAL_144, N).mean(0)
out["with_average"] = boot(predict(K, Kt, y))

L_train, L_test, R = state_vectors(P, True), state_vectors(Ph, True), state_vectors(P, False)
out["gradient"] = {}
for windings in (np.inf, 1000, 300, 100, 30, 10):
    T = gradient_average(windings)
    Kg, Kgt = (L_train @ T @ R.T).real, (L_test @ T @ R.T).real
    if np.isinf(windings):  # the sequence is an exact 2-design
        assert np.abs(Kg - K).max() < 1e-12 and np.abs(Kgt - Kt).max() < 1e-12
    out["gradient"][str(windings)] = boot(predict(Kg, Kgt, y))
save("generalization_accuracy", out)
for k, v in out.items():
    print(k, v)
