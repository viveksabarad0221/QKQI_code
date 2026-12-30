"""Recomputes all results, then draws the figures. Takes a few minutes.

python run_all.py            compute everything in revision/results/ and draw the figures
python run_all.py --figures  only draw the figures from the saved results
"""
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# the scripts of one group run at the same time
RESULTS = [["branches_as_powers"], ["kernel_comparison", "measurement_noise", "negative_eigenvalues", "training_size_and_tau"],
           ["generalization_accuracy", "precision"], ["power_of_kernel"], ["encodings"]]
FIGURES = [["figures", "figure1"]]

env = dict(os.environ)
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    env.setdefault(v, "2")
for group in FIGURES if "--figures" in sys.argv else RESULTS + FIGURES:
    t = time.time()
    jobs = [subprocess.Popen([sys.executable, os.path.join("revision", s + ".py")], cwd=HERE, env=env,
                             stdout=subprocess.DEVNULL) for s in group]
    failed = [s for s, j in zip(group, jobs) if j.wait() != 0]
    print(f"{', '.join(group)}: {'FAILED ' + ', '.join(failed) if failed else 'done'} ({time.time() - t:.0f} s)", flush=True)
    if failed:
        sys.exit(1)
