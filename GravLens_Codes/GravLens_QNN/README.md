# QNN extension of the lensing regression

8-qubit quantum models of the polar/angular-harmonic lens representation
(`data_prep_lens_polar.py`), with classical controls. Everything is a noiseless
statevector simulation in PyTorch; nothing here has run on quantum hardware.

| File | What it does |
|---|---|
| `lens_qnn.py` | Models: rotation-equivariant QNN, generic QNN, equivariant quadratic classical control, CVNN, RVNN |
| `train_qnn.py` | Training harness (fixed step budget, best-validation checkpoint, seeds) |
| `evaluate_qnn.py` | BatchNorm recalibration, test metrics, finite-shot readout |
| `observe_lenses.py` | Blurred, noisy versions of the images, in the same basis |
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
  tied. These nets differ in BatchNorm type and the CVNN has an extra readout layer; the
  next section matches both.
- **Phase fix.** Replacing the z-score by RMS scaling cuts the full-input harmonic CVNN's
  error from 0.0093 to 0.0050.
- **Shots.** Reading out the 357-parameter equivariant QNN needs about 10,000 shots in each of
  3 measurement settings to get within 4% of its exact-expectation error; at 1,000 it is 35% worse.

## Matched controls, with blur and noise

Same metric, 5 seeds (`results/summary_controls.csv`). The CVNNs and RVNNs are trained with
random rotations. Blur is a Gaussian PSF of FWHM 0.1 arcsec; noise is Gaussian, as a fraction
of the image peak. Models are trained and tested at the same noise level.

| Model | Params | Clean | Blur + 2% noise | Blur + 10% noise |
|---|---|---|---|---|
| CVNN, whitening BatchNorm | 83,820 | 0.00102 | 0.00151 | 0.00422 |
| CVNN, ordinary BatchNorm | 83,628 | 0.00102 | 0.00153 | 0.00428 |
| RVNN + readout, matched parameters | 83,299 | 0.00128 | 0.00173 | 0.00454 |
| RVNN + readout, matched real width | 166,060 | 0.00095 | 0.00137 | 0.00390 |
| Equivariant QNN | 555 | 0.00309 | 0.00413 | 0.00995 |
| Equivariant classical (quadratic) | 1,571 | 0.00154 | 0.00197 | 0.00619 |

Error ratios with 95% bootstrap intervals (over seeds and lenses):

| Ratio | Clean | Blur + 2% | Blur + 10% |
|---|---|---|---|
| CVNN / RVNN, matched parameters | 0.80 (0.76–0.83) | 0.88 (0.86–0.91) | 0.94 (0.92–0.97) |
| CVNN / RVNN, matched real width | 1.07 (1.04–1.11) | 1.12 (1.09–1.15) | 1.10 (1.07–1.13) |
| Whitening / ordinary BatchNorm | 1.00 (0.97–1.03) | 0.99 (0.96–1.02) | 0.99 (0.97–1.01) |
| Equivariant classical / QNN | 0.50 (0.46–0.54) | 0.48 (0.44–0.52) | 0.62 (0.59–0.65) |

The first two rows use the CVNN with ordinary BatchNorm, so that normaliser and readout match.

- **At equal parameter count the CVNN wins, by less as noise grows:** 20%, 12%, then 6%.
- **A real net of the same real width, with twice the parameters, beats it by 7–12%.** That
  fits complex weights acting as weight sharing (fewer parameters for the same width) rather
  than giving accuracy a real net cannot reach. Only these two real widths were tried.
- **BatchNorm type makes no measurable difference.**
- **The classical symmetric model still beats the QNN** under blur and noise. It has about
  three times the QNN's parameters in this comparison.

Learning rates were carried over from the clean, unrotated tuning and not retuned here.
The blur is applied to the already pixelised image.

## Limits

Simulated images; the first results table is noise-free with no PSF; one training split; learning rates
tuned on one seed at one mid-size per model (the 1,571-parameter classical model was tuned
separately, because it failed to train at the shared rate); gate noise and the cost
of preparing the 256-amplitude input state are not modelled.
