"""exp34: why does LEACE beat the Gaussian label-count law? (CPU, cached activations)

Under Theorem 1 an affine-equivariant rank-one eraser cannot leave less than r1(n) in a
Gaussian model. LEACE as implemented shrinks its covariance toward a scaled identity, which
is not equivariant and acts as a prior. Compare, at each n, the residual separation R of:
  oracle        remove Sigma^{-1/2} dm_hat, Sigma = pool within-class covariance (attains r1)
  leace_s{c}    LEACE with shrinkage c toward mean_eig * I  (c = 1e-4, 1e-2 [paper], 1e-1, 0.5)
  leace_lw      LEACE with Ledoit-Wolf shrinkage
  meandiff      remove dm_hat / |dm_hat| in raw coordinates (no whitening)
against the exact law r1(n) with D^2 from the pool reference.
Writes results/exp34/<tag>_shrinkage.csv.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf

sys.path.insert(0, "experiments")
sys.path.insert(0, "paper/audit")
from exp25_atom_analysis import Ref  # noqa: E402

TAGS = {"biasbios_pythia-70m-deduped": 750, "synth_pythia-70m-deduped": 2000}
if os.environ.get("P12_TAG"):                     # e.g. a Qwen arm on Kaggle
    TAGS = {os.environ["P12_TAG"]: 750}
NS = (10, 20, 50, 100, 250, 500, 1000)
REPS = 5
os.makedirs("results/exp34", exist_ok=True)


def leace_map(Xf, sf, cov):
    """Column-form linear part of LEACE given a covariance estimate."""
    Xc = Xf - Xf.mean(0)
    zc = sf - sf.mean()
    ev, V = np.linalg.eigh(cov)
    keep = ev > 1e-6 * ev.max()
    ev, V = ev[keep], V[:, keep]
    W = V @ np.diag(ev ** -0.5) @ V.T
    Wi = V @ np.diag(ev ** 0.5) @ V.T
    u = W @ (Xc.T @ zc)
    u /= np.linalg.norm(u)
    return Wi @ (np.eye(len(u)) - np.outer(u, u)) @ W


def shrunk(Xf, c):
    Xc = Xf - Xf.mean(0)
    cov = Xc.T @ Xc / max(len(Xf) - 1, 1)
    return (1 - c) * cov + c * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])


for tag, n_probe in TAGS.items():
    z = np.load(glob.glob(f"data/exp23/{tag}_L*.npz")[0])
    X, s = z["pool_X"].astype(float), z["pool_s"].astype(int)
    N, dim = X.shape
    rows = []
    for rep in range(REPS):
        idx = np.random.default_rng(rep).permutation(N)
        rest = idx[2 * n_probe:]
        ref = Ref(X, s, X[rest])
        S = ref.S + ref.lam * np.eye(dim)
        ev, V = np.linalg.eigh(S)
        Wp, Wpi = V @ np.diag(ev ** -0.5) @ V.T, V @ np.diag(ev ** 0.5) @ V.T
        pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]
        rr = np.random.default_rng(3000 + rep)
        for n in NS:
            if n // 2 > min(len(pos), len(neg)):
                continue
            fi = np.concatenate([rr.choice(pos, n // 2, replace=False), rr.choice(neg, n // 2, replace=False)])
            Xf, sf = X[fi], s[fi].astype(float)
            dm = Xf[sf == 1].mean(0) - Xf[sf == 0].mean(0)

            def add(method, A):
                rows.append(dict(rep=rep, n=n, method=method, r=ref.mahal(A) / ref.D2))

            u = Wp @ dm
            u /= np.linalg.norm(u)
            add("oracle", Wpi @ (np.eye(dim) - np.outer(u, u)) @ Wp)
            for c in (1e-4, 1e-2, 1e-1, 0.5):
                add(f"leace_s{c:g}", leace_map(Xf, sf, shrunk(Xf, c)))
            add("leace_lw", leace_map(Xf, sf, ledoit_wolf(Xf)[0]))
            v = dm / np.linalg.norm(dm)
            add("meandiff", np.eye(dim) - np.outer(v, v))
        print(tag, "rep", rep, "done", flush=True)
    df = pd.DataFrame(rows)
    df["d"], df["D2"] = dim, ref.D2
    df.to_csv(f"results/exp34/{tag}_shrinkage.csv", index=False)
    print(df.groupby(["n", "method"]).r.mean().unstack().round(3).to_string())
