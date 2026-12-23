"""
Post-training evaluation of the checkpoints written by train_qnn.py.

  python evaluate_qnn.py results.jsonl DATA_DIR summary.csv shots.csv errors.npz

If DATA_DIR also holds H_fresh.npy / Y_fresh.npy (lenses from another generator seed,
used nowhere else), every model is scored on those too (columns fresh_*), and their
per-lens squared errors go to errors.npz for bootstrapping.

summary.csv : one row per run. For the BatchNorm nets (cvnn*, rvnn*) test metrics are
              recomputed after replacing the BN running statistics by exact averages
              over the run's own training set (project rule: recalibrate before evaluating);
              the as-trained number is kept as test_mse_ema. Validation is not used.
shots.csv   : qnn_eq size 6, n_train 4200, with every expectation value estimated from a
              finite number of measurements instead of the exact statevector.
              Three measurement settings, S shots each: the computational basis
              (all Z), and the eigenbases of Re and Im of the charge-2 shift.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from lens_qnn import NM, NR, ComplexBatchNorm, build
from train_qnn import N_TRAIN, N_VAL, NAMES, features, key


@torch.no_grad()
def recalibrate(model, X):
    """Exact full-batch BN statistics. Full-batch forward pass in train mode with
    momentum 1: each layer then stores the statistics of the whole training set."""
    bns = [m for m in model.modules() if isinstance(m, (ComplexBatchNorm, torch.nn.BatchNorm1d))]
    old = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 1.0
    model.train()
    model(X)
    model.eval()
    for m, o in zip(bns, old):
        m.momentum = o


def score(pred, y):
    r2 = 1 - ((pred - y) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
    return dict(test_mse=float(((pred - y) ** 2).mean()), **{f"r2_{k}": float(a) for k, a in zip(NAMES, r2)})


@torch.no_grad()
def shots_predict(model, psi, S, rng):
    phi = torch.einsum("mrs,nsm->nrm", model.unitary(), psi).to(torch.complex128).numpy()
    sr, sm = model.sr.numpy(), model.sm.numpy()

    def sample(amp):
        p = (np.abs(amp) ** 2).reshape(len(amp), -1)
        return (rng.multinomial(S, p / p.sum(1, keepdims=True)) / S).reshape(-1, NR, NM)

    c = sample(phi)
    Z = np.concatenate([c.sum(2) @ sr, c.sum(1) @ sm], 1)
    T2 = np.diag(np.ones(NM - 2), 2).astype(complex)              # |m><m+2|
    ops = np.concatenate([np.ones((NR, 1)), sr], 1)
    part = []
    for O in ((T2 + T2.T) / 2, (T2 - T2.T) / 2j):
        w, V = np.linalg.eigh(O)
        c = sample(phi @ V.conj())                                 # amplitudes <v_k|phi>
        part.append((c @ w) @ ops)
    Q = torch.from_numpy((part[0] + 1j * part[1]).astype(np.complex64))
    Z = torch.from_numpy(Z.astype(np.float32))
    return model.head(torch.cat([Z, Q.abs()], 1), Q).numpy()


def main(results, data, out_summary, out_shots, out_errors):
    H, Y = np.load(f"{data}/H_raw.npy"), np.load(f"{data}/Y_raw.npy")
    lo, hi = Y.min(0), Y.max(0)
    y = ((Y - lo) / (hi - lo))[N_TRAIN + N_VAL:]
    fresh = os.path.exists(f"{data}/H_fresh.npy")
    if fresh:    # scaled with the original training-set statistics and label range
        Hf = np.load(f"{data}/H_fresh.npy")
        yf = (np.load(f"{data}/Y_fresh.npy") - lo) / (hi - lo)
    rows, shots, cache, errors = [], [], {}, {}
    for job in map(json.loads, open(results)):
        fk = (job["norm"], job["full"])
        if fk not in cache:
            both = torch.from_numpy(features(np.concatenate([H, Hf]) if fresh else H, *fk))
            cache[fk] = both[:len(H)], both[len(H):]
        X, Xf = cache[fk]
        m = build(job["model"], job["size"], X[0].numel(), torch.tensor(lo), torch.tensor(hi))
        m.load_state_dict(torch.load(os.path.join(data, "ckpt", key(job).replace("|", "_") + ".pt")))
        m.eval()
        job["test_mse_ema"] = job["test_mse"]
        job.setdefault("aug", 0)
        te = X[N_TRAIN + N_VAL:]
        if job["model"].startswith(("cvnn", "rvnn")):
            recalibrate(m, X[:job["n_train"]])
        with torch.no_grad():
            job.update(score(m(te).numpy(), y))
            if fresh:
                pf = m(Xf).numpy()
                job.update({f"fresh_{k}": v for k, v in score(pf, yf).items()})
                errors[key(job)] = ((pf - yf) ** 2).mean(1).astype(np.float32)
        rows.append(job)
        if job["model"] == "qnn_eq" and job["size"] == 6 and job["n_train"] == N_TRAIN and job["seed"] < 5:
            rng = np.random.default_rng(job["seed"])
            for S in (100, 1000, 10_000, 100_000, 1_000_000):
                shots.append(dict(seed=job["seed"], shots=S, exact=job["test_mse"], **score(shots_predict(m, te, S, rng), y)))
    pd.DataFrame(rows).to_csv(out_summary, index=False)
    pd.DataFrame(shots).to_csv(out_shots, index=False)
    np.savez_compressed(out_errors, **errors)


if __name__ == "__main__":
    main(*sys.argv[1:])
