"""Shared code of the revision scripts: training and test sets, measured kernels, quantum kernels and statistics.

The unitaries, the encoding and the labels come from the class qkqi_star in all_classes.py.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from qutip import Qobj
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from all_classes import qkqi_star

RESULTS = os.path.join(HERE, "results")
FIGURES = os.path.join(HERE, "figures")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(FIGURES, exist_ok=True)

N_TRAIN = 30
N_TEST_GRID = 14  # 14 x 14 = 196 test unitaries

# Single-branch register, dibromofluoromethane: C = 13C, A = 1H, B = 19F
STAR = qkqi_star(a1n=1, a2n=1, J1=224.4, J2=49.7, J3=-310.9, e_factor=1)
RHO_LABEL = STAR.thermal_state_n_qubit(beta=1.5, omega=1, n=2)  # reference state of the labels


def save(name, out):
    with open(os.path.join(RESULTS, name + ".json"), "w") as f:
        json.dump(out, f, indent=1)


def load(name):
    with open(os.path.join(RESULTS, name + ".json")) as f:
        return json.load(f)


# ---------------------------------------------------------------- training and test sets
def label_grid():
    """Entangling (1) or non-entangling (0) for U(theta, alpha) on a 200 x 200 grid; labels[alpha, theta]."""
    df = pd.read_csv(os.path.join(ROOT, "Plots&Data", "Misc", "entanglement_test_data.csv"))
    thetas = df["Theta"].values[:200]
    alphas = df["Alpha"].values[::200]
    labels = df["Entanglement Label"].values.reshape(200, 200)
    return thetas, alphas, labels


def training_set(n=N_TRAIN):
    """n training unitaries: half on the line alpha = pi/2, half on the line theta = pi/2, alpha <= pi."""
    thetas, alphas, labels = label_grid()
    a = np.concatenate((np.full(n // 2, np.pi / 2), np.linspace(0, np.pi, n // 2)))
    t = np.concatenate((np.linspace(0, np.pi, n // 2), np.full(n // 2, np.pi / 2)))
    ia = np.array([np.abs(alphas - x).argmin() for x in a])
    it = np.array([np.abs(thetas - x).argmin() for x in t])
    return dict(theta=thetas[it], alpha=alphas[ia], y=labels[ia, it])


def test_set():
    """196 test unitaries on a uniform grid over the whole parameter space."""
    thetas, alphas, labels = label_grid()
    i = np.linspace(0, 199, N_TEST_GRID, dtype=int)
    it, ia = np.tile(i, N_TEST_GRID), np.repeat(i, N_TEST_GRID)
    return dict(theta=thetas[it], alpha=alphas[ia], y=labels[ia, it])


def upper_half(d):
    """Mask of the unitaries in the untrained upper half of the parameter space, alpha > pi."""
    return d["alpha"] > np.pi + 1e-9


# ---------------------------------------------------------------- measured kernels
def read_integrals(name):
    """Fourth column (integrated signal) of a file of integrals."""
    values = []
    with open(os.path.join(ROOT, "Lab", "qkqi_DBFM", name)) as f:
        for line in f:
            c = line.split()
            if len(c) == 4:
                values.append(float(c[3]))
    return np.array(values)


def measured_blocks():
    """Measured single-branch kernel values. Each value is the sum of the integrals of the four 13C lines.

    train[0]: line alpha = pi/2 with itself, train[1]: line theta = pi/2 with itself, train[2]: first with second line.
    test[0], test[1]: the 196 test unitaries with the training unitaries on the first and on the second line.
    """
    s = lambda name: read_integrals(name).reshape(-1, 4).sum(axis=1)
    train = s("dat1.txt").reshape(3, 15, 15)
    test = s("dat2.txt")[1:].reshape(2, N_TEST_GRID ** 2, 15)  # the first entry is a test acquisition
    return train, test


def measured_kernels():
    """Measured training kernel (30 x 30) and test kernel (196 x 30).

    The block between the two training lines was measured once, for i on the first and j on the second line. Its
    transpose is used for the lower-left block.
    """
    train, test = measured_blocks()
    T = train[2]
    K = np.block([[train[0], T], [T.T, train[1]]])
    return K, np.concatenate([test[0], test[1]], axis=1)


def repeat_noise():
    """Standard deviation of the measurement noise, from K_ij and K_ji measured in separate acquisitions."""
    train, _ = measured_blocks()
    d = np.concatenate([(b - b.T)[np.triu_indices(15, 1)] for b in train[:2]])
    return float(np.std(d) / np.sqrt(2))


# ---------------------------------------------------------------- unitaries and kernels
def family(d):
    """Two-qubit unitaries U(theta, alpha) of a training or test set, as 4 x 4 matrices."""
    return np.array([STAR.input_unitary_prep(t, a).full() for t, a in zip(d["theta"], d["alpha"])])


def is_entangling(U):
    """Label: 1 if U rho U^dag has a nonzero logarithmic negativity, otherwise 0."""
    U = Qobj(U, dims=[[2, 2], [2, 2]])
    return int(STAR.logarithmic_negativity(U * RHO_LABEL * U.dag()) > 1e-12)


def gram(FA, FB):
    """Tr[A B] for all pairs of Hermitian operators."""
    return (FA.reshape(len(FA), -1) @ FB.conj().reshape(len(FB), -1).T).real


def encode(Us, star=STAR):
    """V I_z^C V^dag with the encoding V = U^dag U_e U of equation (25), on the single-branch register."""
    Iz = star.ss.Iz_sum(0)
    out = []
    for U in Us:
        V = star.qt_unitary(Qobj(np.kron(np.eye(2), U), dims=star.evolution.dims))
        out.append((V * Iz * V.dag()).full())
    return np.array(out)


def qkl_kernel(UA, UB, star=STAR):
    """Single-branch kernel for all pairs of unitaries, scaled so that k(U, U) = 1.

    Equal to star.unitary_Qkernel up to a constant factor, but each unitary is encoded only once.
    The n-branch kernel is the n-th power of the single-branch kernel (checked in branches_as_powers.py).
    """
    FA = encode(UA, star)
    FB = FA if UB is UA else encode(UB, star)
    return np.abs(gram(FA, FB)) / 2  # Tr[(I_z^C)^2] = 2


def output_state_kernel(UA, UB):
    """Overlap of output states, Tr[(U_i rho U_i^dag)(U_j rho U_j^dag)]."""
    f = lambda Us: np.array([U @ RHO_LABEL.full() @ U.conj().T for U in Us])
    return gram(f(UA), f(UB))


def svm_predict(K, Kt, y, scale=None):
    """Predictions of an SVM with C = 1. Both kernels are divided by the largest training value."""
    s = np.max(K) if scale is None else scale
    return SVC(kernel="precomputed", C=1, max_iter=200000).fit(K / s, y).predict(Kt / s)


def symmetrize(K):
    return (K + K.T) / 2


def project_psd(K):
    """Symmetrize and set the negative eigenvalues to zero."""
    w, V = np.linalg.eigh(symmetrize(K))
    return (V * np.clip(w, 0, None)) @ V.T


# ---------------------------------------------------------------- statistics
def balanced(y, pred):
    """Balanced accuracy: mean of the accuracies on the entangling and the non-entangling unitaries."""
    correct = pred == y
    return float((correct[y == 0].mean() + correct[y == 1].mean()) / 2)


def interval(values):
    """95% interval."""
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def resample(rng, y, mask=None):
    """Indices of one bootstrap resample of the test unitaries, drawn with replacement within each class."""
    idx = np.arange(len(y)) if mask is None else np.flatnonzero(mask)
    return np.concatenate([rng.choice(idx[y[idx] == c], (y[idx] == c).sum()) for c in (0, 1)])
