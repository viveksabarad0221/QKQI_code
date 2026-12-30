"""Figure 7(c): balanced accuracy of the measured and the simulated single-branch kernel raised to the power n = 1-20.

Intervals: 2000 resamples of the test unitaries within each class. For the experiment, each resample also adds a new
draw of the measurement noise to the kernel.
"""
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import (family, interval, measured_kernels, qkl_kernel, repeat_noise, save, svm_predict, test_set,
                    training_set)

RESAMPLES = 2000


def run(n):
    warnings.filterwarnings("ignore")  # for some noise draws the solver stops at max_iter
    train, test = training_set(), test_set()
    y, yt = train["y"], test["y"]
    U, Ut = family(train), family(test)
    K_sim, Kt_sim = qkl_kernel(U, U), qkl_kernel(Ut, U)
    K_exp, Kt_exp = measured_kernels()
    s = repeat_noise()
    i0, i1 = np.flatnonzero(yt == 0), np.flatnonzero(yt == 1)
    correct = lambda K, Kt: svm_predict(np.abs(K) ** n, np.abs(Kt) ** n, y) == yt
    bal = lambda c, j0, j1: float((c[j0].mean() + c[j1].mean()) / 2)
    draw = lambda: (rng.choice(i0, len(i0)), rng.choice(i1, len(i1)))
    rng = np.random.default_rng(2028 + n)
    c_exp, c_sim = correct(K_exp, Kt_exp), correct(K_sim, Kt_sim)
    b_exp = [bal(correct(K_exp + rng.normal(0, s, K_exp.shape), Kt_exp + rng.normal(0, s, Kt_exp.shape)), *draw())
             for _ in range(RESAMPLES)]
    b_sim = [bal(c_sim, *draw()) for _ in range(RESAMPLES)]
    return dict(experiment=[bal(c_exp, i0, i1), *interval(b_exp)], simulation=[bal(c_sim, i0, i1), *interval(b_sim)])


if __name__ == "__main__":
    powers = range(1, 21)
    with ProcessPoolExecutor(4) as pool:
        out = dict(zip(powers, pool.map(run, powers)))
    save("power_of_kernel", out)
    for n, v in out.items():
        print(n, {k: [round(100 * x, 1) for x in w] for k, w in v.items()})
