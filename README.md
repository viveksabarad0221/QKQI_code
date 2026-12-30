# Experimentally extending quantum kernel learning to quantum data by NMR

Code and processed NMR data for the paper by Vivek Sabarad, Vishal Varma and T. S. Mahesh.

## Contents

| Path | Content |
|---|---|
| `all_classes.py` | Simulation of the star-topology register with QuTiP: input unitaries, entangling unitary, quantum kernel, logarithmic negativity |
| `classical_results.ipynb` | Classical inputs (section 3): kernels, regression, classification |
| `quantum_results.ipynb` | Quantum inputs (section 4): Gaussian, numerical and experimental kernels, entanglement classification |
| `revision/` | Statistical analysis, comparison of kernels and generalization to random unitaries |
| `run_all.py` | Runs all scripts in `revision/` |
| `Lab/` | Processed NMR data |
| `Plots&Data/` | Entanglement labels, simulated 1D kernel and the figures of the notebooks |

## How to run

```
pip install -r requirements.txt
python run_all.py            # results and figures of revision/, a few minutes
jupyter notebook             # then run the two notebooks from this folder
```

The figures use LaTeX for the text, so a LaTeX installation (for example TeX Live or MiKTeX) is needed.
`python run_all.py --figures` only draws the figures from the saved results.

## Figures and results

Results are saved in `revision/results/` and figures in `revision/figures/`.

| Paper | File |
|---|---|
| Figure 1 | `revision/figure1.py` |
| Figure 2(d)-(f) | `classical_results.ipynb` |
| Figure 3(e)-(g) | `quantum_results.ipynb` |
| Figure 4, sections 4.1 and 4.2 | `revision/kernel_comparison.py`, `revision/measurement_noise.py` |
| Figure 5, section 4.3 | `revision/generalization_accuracy.py` |
| Figure 6 | `classical_results.ipynb` |
| Figure 7 | `revision/training_size_and_tau.py`, `revision/power_of_kernel.py` |
| Figure 8 | `revision/precision.py` |
| Figure 9 | `quantum_results.ipynb` |
| Figure 10 | `revision/encodings.py` |
| Appendix E | `revision/kernel_comparison.py`, `revision/negative_eigenvalues.py` |

Figures 4, 5, 7, 8 and 10 are drawn by `revision/figures.py` from the saved results.

The kernel of n branches is the n-th power of the single-branch kernel. `revision/branches_as_powers.py` checks this
against the simulation of the full register, and all other scripts use the powers.

The random numbers have fixed seeds. In `measurement_noise.py`, the fractions of noise draws that reach the experimental
accuracy can still change by a few tenths of a percent between computers, because the solver does not always converge for
kernels with noise.

## Data

Each file in `Lab/` lists integrals of the NMR signal (last column), processed from the measured spectra.

| File | Content |
|---|---|
| `Lab/qkml_TMP/dat4.txt` | Trimethyl phosphite, kernel for 1D inputs |
| `Lab/qkml_TMP/dat6.txt` | Trimethyl phosphite, kernel for 2D inputs |
| `Lab/qkqi_DBFM/dat1.txt` | Dibromofluoromethane, training kernel: blocks A-A, B-B and A-B of the two halves A and B of the training set. Four integrals are summed for each kernel value |
| `Lab/qkqi_DBFM/dat2.txt` | Dibromofluoromethane, test kernel in the same format. The first experiment is not part of the kernel |
