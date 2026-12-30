"""Measurement noise and the accuracy of the measured kernel: figures 3(g) and 4, section 4.2, appendix E.

- interval of the measured kernel and of its cube: each resample of the test unitaries (within each class) also adds a
  new draw of the measurement noise to the kernel
- simulated kernel plus noise: is the accuracy of the experiment consistent with it?
"""
import numpy as np

from common import (balanced, family, interval, measured_kernels, qkl_kernel, repeat_noise, resample, save,
                    svm_predict, test_set, training_set, upper_half)

train, test = training_set(), test_set()
y, yt, up = train["y"], test["y"], upper_half(test)
U, Ut = family(train), family(test)
K_sim, Kt_sim = qkl_kernel(U, U), qkl_kernel(Ut, U)
K_exp, Kt_exp = measured_kernels()

noise = repeat_noise()
# affine fit of the simulated to the measured kernel; the spread about it is the full deviation
A = np.c_[np.r_[K_sim.ravel(), Kt_sim.ravel()], np.ones(K_sim.size + Kt_sim.size)]
measured = np.r_[K_exp.ravel(), Kt_exp.ravel()]
(slope, offset), *_ = np.linalg.lstsq(A, measured, rcond=None)
deviation = float(np.std(measured - A @ [slope, offset]))
K_fit, Kt_fit = slope * K_sim + offset, slope * Kt_sim + offset


def predict(K, Kt, n):
    return svm_predict(np.abs(K) ** n, np.abs(Kt) ** n, y)


def noisy(K, Kt, s, n, rng):
    return predict(K + rng.normal(0, s, K.shape), Kt + rng.normal(0, s, Kt.shape), n)


def error_bar(n, rng):
    """Accuracy of the measured kernel with intervals over the test unitaries and the measurement noise."""
    p = predict(K_exp, Kt_exp, n)
    b, bu = [], []
    for _ in range(4000):
        q = noisy(K_exp, Kt_exp, noise, n, rng)
        i, iu = resample(rng, yt), resample(rng, yt, up)
        b.append(balanced(yt[i], q[i]))
        bu.append(balanced(yt[iu], q[iu]))
    return dict(all=balanced(yt, p), all_CI95=interval(b), upper=balanced(yt[up], p[up]), upper_CI95=interval(bu))


def simulation_plus_noise(n, rng, s):
    """Accuracy of the simulated kernel with added noise. s: standard deviation, or residuals to draw from."""
    exp = balanced(yt, predict(K_exp, Kt_exp, n))
    v = np.empty(2000)
    for k in range(len(v)):
        if np.ndim(s):
            q = predict(K_fit + rng.choice(s, K_fit.shape), Kt_fit + rng.choice(s, Kt_fit.shape), n)
        else:
            q = noisy(K_fit, Kt_fit, s, n, rng)
        v[k] = balanced(yt, q)
    return dict(mean=float(v.mean()), CI95=interval(v), fraction_reaching_experiment=float(np.mean(v >= exp - 1e-12)))


out = dict(noise_relative_to_largest_value=noise / float(K_exp.max()),
           deviation_relative_to_largest_value=deviation / float(K_exp.max()))
rng = np.random.default_rng(2027)
one = dict(simulation_plus_measurement_noise=simulation_plus_noise(1, rng, noise),
           simulation_plus_full_deviation=simulation_plus_noise(1, rng, deviation),
           simulation_plus_residuals=simulation_plus_noise(1, rng, measured - A @ [slope, offset]))
out["single_branch"] = {**error_bar(1, rng), **one}
rng = np.random.default_rng(2028)
out["cubed"] = error_bar(3, rng)
out["cubed"]["simulation_plus_measurement_noise"] = simulation_plus_noise(3, rng, noise)
out["cubed"]["simulation_plus_full_deviation"] = simulation_plus_noise(3, rng, deviation)
save("measurement_noise", out)
for k, v in out.items():
    print(k, v)
