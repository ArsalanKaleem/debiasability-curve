"""exp33: test the prior-free lower bound on real activations with the population metric.

For Pythia-70M / Bias in Bios (and the synthetic corpus), whiten with the within-class
covariance of the whole pool (the population reference used to score every edit), then
compare, at each (n, k):
  bound          r1(n) (d - k)/(d - 1), with r1 measured from the rank-one edit
  construction   remove u = W dm_hat plus k-1 Haar directions orthogonal to it (attains the bound)
  random         remove k Haar directions (no labels)
Writes results/exp33/<tag>_oracle.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments")
from exp25_atom_analysis import Ref  # noqa: E402

TAGS = ["biasbios_pythia-70m-deduped", "synth_pythia-70m-deduped"]
NS = (10, 50, 250, 1000)
KS = (1, 10, 50, 100, 200, 300, 400)
REPS = 3
os.makedirs("results/exp33", exist_ok=True)

for tag in TAGS:
    z = np.load(f"data/exp23/{tag}_L3.npz")
    X, s = z["pool_X"].astype(float), z["pool_s"].astype(int)
    N, dim = X.shape
    rows = []
    for rep in range(REPS):
        idx = np.random.default_rng(rep).permutation(N)
        rest = idx[1500:] if tag.startswith("biasbios") else idx[4000:]
        ref = Ref(X, s, X[rest])
        S = ref.S + ref.lam * np.eye(dim)
        ev, V = np.linalg.eigh(S)
        W = V @ np.diag(ev ** -0.5) @ V.T
        Wi = V @ np.diag(ev ** 0.5) @ V.T
        g = np.random.default_rng(100 + rep)
        rr = np.random.default_rng(3000 + rep)
        pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]
        for n in NS:
            if n // 2 > min(len(pos), len(neg)):
                continue
            fi = np.concatenate([rr.choice(pos, n // 2, replace=False), rr.choice(neg, n // 2, replace=False)])
            u = W @ (X[fi][s[fi] == 1].mean(0) - X[fi][s[fi] == 0].mean(0))
            u /= np.linalg.norm(u)
            for k in KS:
                R = g.standard_normal((dim, k - 1))
                R -= np.outer(u, u @ R)
                Q = np.linalg.qr(np.column_stack([u, R]))[0] if k > 1 else u[:, None]
                rows.append(dict(rep=rep, n=n, k=k, method="construction",
                                 r=ref.mahal(Wi @ (np.eye(dim) - Q @ Q.T) @ W) / ref.D2))
                Qr = np.linalg.qr(g.standard_normal((dim, k)))[0]
                rows.append(dict(rep=rep, n=n, k=k, method="random",
                                 r=ref.mahal(Wi @ (np.eye(dim) - Qr @ Qr.T) @ W) / ref.D2))
        print(tag, "rep", rep, "done", flush=True)
    df = pd.DataFrame(rows)
    df["d"] = dim
    df.to_csv(f"results/exp33/{tag}_oracle.csv", index=False)
    m = df.groupby(["n", "method", "k"]).r.mean().unstack()
    print(m.round(3).to_string())
