"""
Train / compare the models of lens_qnn.py. Every run uses the same number of
optimiser steps, the split of data_prep_lens.py, and the best-validation
checkpoint; test metrics are only read from that checkpoint.

Input files (made by data_prep_lens_polar.py's functions, already permuted with
seed 42): H_raw.npy complex (6000, 32, 9), Y_raw.npy (6000, 4) physical labels.

  python train_qnn.py jobs.json results.jsonl --data DIR --procs 4
A job is {"model","size","seed","n_train","lr","steps","norm","full","aug"}; jobs already
in results.jsonl are skipped.

norm : how |c_{r,m}| is scaled per (r, m) cell before use (phase always from c)
  "zscore" (logmag - mean)/std, as in data_prep_lens_polar.py. NOT phase
           preserving: below-average cells get a negative "magnitude" = phase + pi
  "rms"    logmag / rms, always >= 0, so the phase survives
aug  : 1 -> random image rotations during training, done exactly in this basis:
       harmonic m times exp(i m a), eps times exp(2 i a). Gives the classical nets
       the symmetry through data instead of architecture
full : 1 -> all 32x9 cells, not normalised to a state (classical models only)
       0 -> 32x8 cells, unit L2 norm = the 8-qubit amplitude encoding
"""
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

N_TRAIN, N_VAL = 4200, 900
NAMES = ["theta_E", "f", "eps_x", "eps_y"]


def features(H, norm, full):
    lm = np.log1p(np.abs(H))
    if norm == "zscore":
        z = (lm - lm[:N_TRAIN].mean(0)) / (lm[:N_TRAIN].std(0) + 1e-8)
    else:
        z = lm / (np.sqrt((lm[:N_TRAIN] ** 2).mean(0)) + 1e-8)
    X = z * np.exp(1j * np.angle(H))
    if not full:
        X = X[:, :, :8]
        X = X / np.sqrt((np.abs(X) ** 2).sum((1, 2), keepdims=True))
    return X.astype(np.complex64)


def rotate(xb, yb, lo, hi):
    """Rotate each lens in the batch by its own random angle (labels included)."""
    import torch
    a = 2 * np.pi * torch.rand(len(xb))
    m = torch.arange(xb.shape[2], dtype=torch.float32)
    xb = xb * torch.polar(torch.ones(len(xb), 1, len(m)), a[:, None, None] * m)
    p = yb * (hi - lo) + lo
    e = torch.complex(p[:, 2], p[:, 3]) * torch.polar(torch.ones(len(a)), 2 * a)
    p = torch.stack([p[:, 0], p[:, 1], e.real, e.imag], 1)
    return xb, (p - lo) / (hi - lo)


def run(job, data):
    import torch
    from lens_qnn import build, n_params
    torch.set_num_threads(1)
    H, Y = np.load(f"{data}/H_raw.npy"), np.load(f"{data}/Y_raw.npy")
    lo, hi = Y.min(0), Y.max(0)
    X = torch.from_numpy(features(H, job["norm"], job["full"]))
    y = torch.from_numpy(((Y - lo) / (hi - lo)).astype(np.float32))
    n = job["n_train"]
    tr = slice(0, n)                       # the split is already shuffled
    va, te = slice(N_TRAIN, N_TRAIN + N_VAL), slice(N_TRAIN + N_VAL, None)
    torch.manual_seed(job["seed"])
    lo_t, hi_t = torch.tensor(lo), torch.tensor(hi)
    model = build(job["model"], job["size"], X[0].numel(), lo_t, hi_t)
    opt = torch.optim.Adam(model.parameters(), lr=job["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, job["steps"])
    bs, every = min(64, n), 100
    best, state, perm, pos, t0 = np.inf, None, torch.randperm(n), 0, time.time()
    for step in range(1, job["steps"] + 1):
        if pos + bs > n:
            perm, pos = torch.randperm(n), 0
        i = perm[pos:pos + bs]
        pos += bs
        xb, yb = X[tr][i], y[tr][i]
        if job.get("aug"):
            xb, yb = rotate(xb, yb, lo_t, hi_t)
        opt.zero_grad()
        ((model(xb) - yb) ** 2).mean().backward()
        opt.step()
        sched.step()
        if step % every == 0:
            model.eval()
            with torch.no_grad():
                v = float(((model(X[va]) - y[va]) ** 2).mean())
            model.train()
            if v < best:
                best, best_step = v, step
                state = {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        pred = model(X[te]).numpy()
        trm = float(((model(X[tr]) - y[tr]) ** 2).mean())
    yt = y[te].numpy()
    r2 = 1 - ((pred - yt) ** 2).sum(0) / ((yt - yt.mean(0)) ** 2).sum(0)
    out = dict(job, n_params=n_params(model), train_mse=trm, val_mse=best, best_step=best_step,
               test_mse=float(((pred - yt) ** 2).mean()), sec=time.time() - t0)
    out.update({f"r2_{k}": float(a) for k, a in zip(NAMES, r2)})
    ck = os.path.join(data, "ckpt")
    os.makedirs(ck, exist_ok=True)
    torch.save(state, os.path.join(ck, key(job).replace("|", "_") + ".pt"))
    return out


def key(j):
    return "|".join(str(j[k]) for k in ["model", "size", "seed", "n_train", "lr", "steps", "norm", "full"]) + ("|aug" if j.get("aug") else "")


def _w(a):
    return run(*a)


def run_all(jobs, results, data, procs=4):
    done = set()
    if os.path.exists(results):
        done = {key(json.loads(l)) for l in open(results)}
    todo = [j for j in jobs if key(j) not in done]
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs) as p, open(results, "a") as f:
        for k, r in enumerate(p.imap_unordered(_w, [(j, data) for j in todo]), 1):
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"[{(time.time()-t0)/60:5.1f} min] {k}/{len(todo)} {key(r)} val {r['val_mse']:.4e}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("results")
    ap.add_argument("--data", required=True)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    run_all(json.load(open(a.jobs)), a.results, a.data, a.procs)
