"""
Blurred, noisy versions of the lens images for the CNN scripts: the same peak normalisation, split,
2D FFT and label scaling as data_prep_lens.py, after a PSF and pixel noise.

Run from the fire198 root:
  python cvnn/GravLens_Codes/data_prep_lens_observed.py --noise 0.02 --out prepped_data_n02
  python cvnn/GravLens_Codes/lens_train_diag.py --model cv_fft --data-dir prepped_data_n02 ...

PSF   : Gaussian, FWHM 0.1 arcsec (0.06 arcsec pixels), applied to the pixelised image
noise : Gaussian, as a fraction of each blurred image's peak. One fixed draw per image.
Writes only under --out, and refuses a folder that already exists.
"""
import argparse
import json
import os

import numpy as np
from scipy.ndimage import gaussian_filter

FWHM_ARCSEC, PIX = 0.1, 0.06


def to_fft(X):
    """log1p magnitude scaled to a peak of 1 per image, phase kept (as in data_prep_lens.py)."""
    spec = np.fft.fftshift(np.fft.fft2(X, axes=(-2, -1)), axes=(-2, -1))
    mag = np.log1p(np.abs(spec))
    mag = mag / np.maximum(mag.reshape(len(mag), -1).max(axis=1), 1e-8)[:, None, None, None]
    return (mag * np.exp(1j * np.angle(spec))).astype(np.complex64)


def observe(images, noise, seed=0):
    """Blur, scale to unit peak, add noise, scale to unit peak again."""
    peak = lambda x: np.maximum(x.reshape(len(x), -1).max(axis=1), 1e-8)[:, None, None]
    s = FWHM_ARCSEC / PIX / 2.3548
    x = gaussian_filter(images.astype(np.float32), (0, s, s))
    x = x / peak(x) + noise * np.random.default_rng(seed).standard_normal(x.shape, dtype=np.float32)
    return x / peak(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="training_data/lens")
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise", type=float, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    labels = np.load(os.path.join(a.images, "labels.npy")).astype(np.float32)
    x = observe(np.load(os.path.join(a.images, "images.npy")), a.noise, a.seed)[:, None]
    y_min, y_max = labels.min(axis=0), labels.max(axis=0)
    y = (labels - y_min) / (y_max - y_min)
    n = len(x)
    p = np.random.default_rng(42).permutation(n)  # the split of data_prep_lens.py
    x, y = x[p], y[p]
    i, j = int(0.70 * n), int(0.70 * n) + int(0.15 * n)

    os.makedirs(a.out)
    for d in ("lens_rv", "lens_cv"):
        os.makedirs(os.path.join(a.out, d))
    for name, s in (("train", slice(0, i)), ("val", slice(i, j)), ("test", slice(j, None))):
        for d, X in (("lens_rv", x[s]), ("lens_cv", to_fft(x[s]))):
            np.save(os.path.join(a.out, d, f"{name}_X.npy"), X)
            np.save(os.path.join(a.out, d, f"{name}_y.npy"), y[s])
        print(name, x[s].shape)
    with open(os.path.join(a.out, "lens_scaler.json"), "w") as f:
        json.dump({"y_min": y_min.tolist(), "y_max": y_max.tolist(),
                   "param_names": ["theta_E", "f", "eps_x", "eps_y"], "img_size": x.shape[-1],
                   "noise": a.noise, "psf_fwhm_arcsec": FWHM_ARCSEC, "noise_seed": a.seed}, f, indent=2)


if __name__ == "__main__":
    main()
