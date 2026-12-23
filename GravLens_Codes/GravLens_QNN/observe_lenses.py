"""
Blurred, noisy versions of the lens images, in the harmonic basis train_qnn.py reads.

  python observe_lenses.py IMAGES_DIR OUT_DIR TAG NOISE [--seed S] [--permute]

IMAGES_DIR : images.npy, labels.npy from generate_lens_data.py
TAG        : "raw" (train/val/test) or "fresh" (held-out set)
NOISE      : Gaussian pixel noise, as a fraction of each blurred image's peak
PSF        : Gaussian, FWHM 0.1 arcsec (0.06 arcsec pixels), applied to the pixelised image
--permute  : apply the project's seed-42 shuffle (use for TAG raw)
"""
import argparse
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from data_prep_lens_polar import to_harmonics, to_polar  # noqa: E402

FWHM_ARCSEC, PIX = 0.1, 0.06


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images")
    ap.add_argument("out")
    ap.add_argument("tag")
    ap.add_argument("noise", type=float)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--permute", action="store_true")
    a = ap.parse_args()
    im = np.load(f"{a.images}/images.npy").astype(np.float32)
    y = np.load(f"{a.images}/labels.npy")
    s = FWHM_ARCSEC / PIX / 2.3548
    im = gaussian_filter(im, (0, s, s))
    peak = im.reshape(len(im), -1).max(1)[:, None, None]
    im = im / peak + a.noise * np.random.default_rng(a.seed).standard_normal(im.shape, dtype=np.float32)
    # peak-normalise what a telescope would actually see
    im = im / im.reshape(len(im), -1).max(1)[:, None, None]
    H = to_harmonics(to_polar(im))
    if a.permute:
        p = np.random.default_rng(42).permutation(len(H))
        H, y = H[p], y[p]
    os.makedirs(a.out, exist_ok=True)
    np.save(f"{a.out}/H_{a.tag}.npy", H)
    np.save(f"{a.out}/Y_{a.tag}.npy", y)


if __name__ == "__main__":
    main()
