"""Figure 10 (appendix F): the encodings of equations (25) and (29), with and without the average over all local gates,
for 2 to 10 branches, on the two-parameter family and on the 3000 Haar-random unitaries.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from numpy.polynomial import chebyshev, legendre

from common import family, interval, qkl_kernel, save, svm_predict, test_set, training_set, upper_half
from generalization import I2, X, Y, Z, haar_test_set, psi


def averaged_kernel_25(UA, UB, n):
    """Equation (25) averaged over all local gates.

    The average over L_A of the 2n-th power of the overlap reduces to an average over directions on the sphere, taken
    on 400 nearly uniform directions. The kernel does not depend on L_B.
    """
    N = 400
    z = 1 - (2 * np.arange(N) + 1) / N
    phi = np.pi * (1 + 5 ** 0.5) * np.arange(N)
    directions = np.c_[np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z]
    S = np.array([np.kron(q, I2) for q in (X, Y, Z)])
    f = lambda U: np.einsum("nji,ajk,nkl->nail", U.conj(), S, U).reshape(len(U), 3, 16)
    FA, FB = f(UA), f(UB)
    out = []
    for c in np.array_split(FA, max(1, len(FA) // 200)):
        M = np.einsum("nax,mbx->nmab", c, FB.conj()).real / 4
        out.append((np.linalg.norm(M @ directions.T, axis=2) ** n).mean(-1) / (n + 1))
    return np.concatenate(out)


def icosahedral_group():
    """The 60 rotations of the icosahedral group, a single-qubit 5-design."""
    f = (1 + 5 ** 0.5) / 2
    rot = lambda v, t: np.cos(t / 2) * I2 - 1j * np.sin(t / 2) * (v[0] * X + v[1] * Y + v[2] * Z)
    G = [I2.astype(complex)]
    generators = rot(np.array([0, 1, f]) / np.sqrt(1 + f * f), 2 * np.pi / 5), rot(np.ones(3) / 3 ** 0.5, 2 * np.pi / 3)
    i = 0
    while i < len(G):
        for g in generators:
            c = g @ G[i]
            if not any(abs(abs(np.trace(c.conj().T @ q)) - 2) < 1e-9 for q in G):
                G.append(c)
        i += 1
    assert len(G) == 60
    return G


def averaged_kernel_29(UA, UB, n, degree=7):
    """Equation (29) averaged over all local gates.

    The average depends only on the squared Bloch vector lengths of the two states and is a polynomial in them. It is
    computed by numerical integration on a grid of lengths and interpolated exactly.
    """
    def r2(U):
        M = psi(U).reshape(-1, 2, 2)
        rho = np.einsum("nab,ncb->nac", M, M.conj())
        return np.clip(2 * np.einsum("nab,nba->n", rho, rho).real - 1, 0, 1)

    x, wx = legendre.leggauss(10)
    x, wx = (x + 1) / 2, wx / 2
    phi = 2 * np.pi * np.arange(2 * n + 2) / (2 * n + 2)
    c, s = np.sqrt(np.outer(x, x)).ravel(), np.sqrt(np.outer(1 - x, 1 - x)).ravel()
    w = np.outer(wx, wx).ravel()

    def integral(a, b):  # states with Schmidt coefficients l and m
        l, m = [(1 + np.sqrt(a)) / 2, (1 - np.sqrt(a)) / 2], [(1 + np.sqrt(b)) / 2, (1 - np.sqrt(b)) / 2]
        P = np.sqrt(l[0] * m[0]) * np.exp(1j * phi) + np.sqrt(l[1] * m[1]) * np.exp(-1j * phi)
        Q = np.sqrt(l[0] * m[1]) * np.exp(1j * phi) + np.sqrt(l[1] * m[0]) * np.exp(-1j * phi)
        return (w * (np.abs(c[:, None, None] * P[None, :, None] + s[:, None, None] * Q[None, None]) ** (2 * n))
                .mean((1, 2))).sum()

    t = (np.cos(np.pi * (np.arange(degree + 1) + 0.5) / (degree + 1)) + 1) / 2
    V = np.linalg.inv(chebyshev.chebvander(2 * t - 1, degree))
    C = V @ np.array([[integral(a, b) for b in t] for a in t]) @ V.T
    basis = lambda U: chebyshev.chebvander(2 * r2(U) - 1, degree)
    return basis(UA) @ C @ basis(UB).T


def check_29(UA, UB, n):
    """Largest difference to the average over the 60 x 60 icosahedral gates, which is exact for n <= 5."""
    a, b, G, out = psi(UA).conj(), psi(UB), icosahedral_group(), 0
    for g in G:
        for h in G:
            out = out + np.abs(a @ np.kron(g, h) @ b.T) ** (2 * n)
    return float(np.abs(averaged_kernel_29(UA, UB, n) - out / len(G) ** 2).max())


def run(args):
    n, d = args
    U, Ut, H = d["U"], d["Ut"], d["H"]
    y, yt, yh, up = d["y"], d["yt"], d["yh"], d["up"]
    if n <= 5:
        assert max(check_29(V, U, n) for V in (U, Ut, H[:300])) < 1e-10
    K25 = {id(U): d["K"], id(Ut): d["Kt"], id(H): d["Kh"]}  # single-branch kernels
    kernels = {"eq25": lambda V: K25[id(V)] ** n, "eq25_averaged": lambda V: averaged_kernel_25(V, U, n),
               "eq29": lambda V: np.abs(psi(V).conj() @ psi(U).T) ** (2 * n),
               "eq29_averaged": lambda V: averaged_kernel_29(V, U, n)}
    rng = np.random.default_rng(31)

    def result(p, t):
        c = p == t
        b = [(rng.choice(c[t == 0], (t == 0).sum()).mean() + rng.choice(c[t == 1], (t == 1).sum()).mean()) / 2
             for _ in range(5000)]
        return [float((c[t == 1].mean() + c[t == 0].mean()) / 2), *interval(b)]

    out = {}
    for name, k in kernels.items():
        K = k(U)
        p, ph = svm_predict(K, k(Ut), y), svm_predict(K, k(H), y)
        out[name] = dict(family=result(p, yt), upper=result(p[up], yt[up]), haar=result(ph, yh))
    return out


if __name__ == "__main__":
    branches = range(2, 11)
    train, test = training_set(), test_set()
    U, Ut, (H, yh) = family(train), family(test), haar_test_set()
    data = dict(U=U, Ut=Ut, H=H, y=train["y"], yt=test["y"], yh=yh, up=upper_half(test),
                K=qkl_kernel(U, U), Kt=qkl_kernel(Ut, U), Kh=qkl_kernel(H, U))
    with ProcessPoolExecutor(3) as pool:
        out = dict(zip(branches, pool.map(run, [(n, data) for n in branches])))
    save("encodings", out)
    for n, v in out.items():
        print(n, {k: [round(100 * w[s][0], 1) for s in ("family", "haar")] for k, w in v.items()})
