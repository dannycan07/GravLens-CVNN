# QNN extension of the lensing regression

8-qubit quantum models of the polar/angular-harmonic lens representation
(`data_prep_lens_polar.py`), with classical controls. Everything is a noiseless
statevector simulation in PyTorch; nothing here has run on quantum hardware.

| File | What it does |
|---|---|
| `lens_qnn.py` | Models: rotation-equivariant QNN, generic QNN, equivariant quadratic classical control, CVNN, RVNN |
| `train_qnn.py` | Training harness (fixed step budget, best-validation checkpoint, seeds) |
| `evaluate_qnn.py` | BatchNorm recalibration, test metrics, finite-shot readout |
| `test_lens_qnn.py` | Unitarity, equivariance, dense-simulation and finite-difference gradient checks |

`train_qnn.py` needs `H_raw.npy` (complex, 6000 x 32 x 9) and `Y_raw.npy` (6000 x 4):
the output of `to_harmonics(to_polar(images / per-image peak))` and `labels.npy`,
both permuted with `np.random.default_rng(42).permutation(6000)`, i.e. the split of
`data_prep_lens.py`.

## Input scaling: do not reuse `lens_cv_harmonic/*.npy`

`data_prep_lens_polar.py` z-scores the log-magnitude and multiplies the phase back on.
A z-score is negative for below-average cells, and a negative magnitude is a phase
shift of pi, so the phase is not preserved. `features(..., norm="rms")` divides by the
RMS instead, which keeps it.

## Results (23 Dec 2026)

Mean MSE over 5 seeds on 6,000 lenses from a new generator seed, in the same
normalised units as the rest of the project. Range is seed min–max. 4,200 training lenses.
BatchNorm nets are recalibrated. The original 900-lens test set gives the same ordering
(`results/summary.csv`).

| Model | Params | MSE | Range |
|---|---|---|---|
| Generic QNN, 12 layers | 492 | 0.0063 | 0.0054–0.0068 |
| RVNN | 82,394 | 0.0041 | 0.0040–0.0042 |
| CVNN | 83,820 | 0.0034 | 0.0034–0.0035 |
| **Equivariant QNN, 12 layers** | **555** | **0.0031** | 0.0030–0.0032 |
| Equivariant classical (quadratic) | 419 | 0.0023 | 0.0017–0.0029 |
| Equivariant classical (quadratic) | 1,571 | 0.0015 | 0.0014–0.0017 |
| RVNN + random rotations in training | 82,394 | 0.0013 | 0.0013–0.0013 |
| CVNN + random rotations in training | 83,820 | 0.0010 | 0.0010–0.0010 |

![Error against parameters and training-set size](results/qnn_vs_classical.png)

- **The symmetry does the work, not the quantum part.** A classical model with the same
  symmetry and fewer parameters beats the equivariant QNN (error ratio 0.73, 95% bootstrap
  interval 0.61–0.86). No quantum advantage here.
- **CVNN beats RVNN in this basis**, by 17% without rotations (ratio 0.83, 0.81–0.86) and 20%
  with them (0.80, 0.77–0.83), and at all three learning rates tried. On the 2D FFT the two
  tied. The nets differ in BatchNorm type (whitening vs ordinary) and the CVNN has one
  extra small readout layer, so this is not yet a pure arithmetic effect.
- **Phase fix.** Replacing the z-score by RMS scaling cuts the full-input harmonic CVNN's
  error from 0.0093 to 0.0050.
- **Shots.** Reading out the 357-parameter equivariant QNN needs about 10,000 shots in each of
  3 measurement settings to get within 4% of its exact-expectation error; at 1,000 it is 35% worse.

Limits: simulated, noise-free images with no PSF; one training split; learning rates
tuned on one seed at one mid-size per model (the 1,571-parameter classical model was tuned
separately, because it failed to train at the shared rate); gate noise and the cost
of preparing the 256-amplitude input state are not modelled.
