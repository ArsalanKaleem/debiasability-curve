"""exp35: cheaper uses of the dictionary prior (E8) and a variance-matched control (E5).

CPU, cached Pythia activations (data/exp23). Same splits as exp24-26 (rng(rep) permutation,
probe sets tr/te, class-balanced fitting sets drawn from 'rest'). For each n:
  leace            baseline (rank one, null space = mean difference)
  atomspan{k}      project out the span of the top-k atoms (ranked with the n labels)
  partial{lam}     x - lam * Q Q^T (x - mu), k = 200: a softer edit
  pg1w_{k}         the same, but the restriction is done in coordinates whitened with the
                   unlabelled covariance (the metric in which R is measured)
  pg1_{k}          prior-guided rank one: remove the single direction Q Q^T dm_hat, the
                   estimated mean difference restricted to the atom span. Rank one, so its
                   cost to the model should be LEACE-like; its noise lives in k, not d,
                   dimensions
  varmatch{k}      random k-dim subspace of the top-m principal directions of unlabelled
                   data, m chosen so it removes about the same unlabelled variance as the
                   atom span (E5: is the atom span just a variance edit?)
  pcatop{k}        top-k principal directions (label-free variance edit)
Scores: residual separation R (pool reference), held-out linear leakage, retention, the
fraction of unlabelled variance removed. Writes results/exp35/<tag>_prior.csv.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "experiments")
sys.path.insert(0, "src")
from exp24_dictionary_erasure import lin_acc, orth  # noqa: E402
from exp25_atom_analysis import Ref, probe_dir, project, unit_rows  # noqa: E402

TAGS = {"biasbios_pythia-70m-deduped": 750, "synth_pythia-70m-deduped": 2000}
if os.environ.get("P12_TAG"):                     # e.g. a Qwen arm on Kaggle
    TAGS = {os.environ["P12_TAG"]: 750}
NS = (10, 50, 250, 1000)
KS = (10, 20, 50, 100, 200, 400)
REPS = 5
os.makedirs("results/exp35", exist_ok=True)


def rank_one(mu, v):
    v = v / np.linalg.norm(v)
    return np.eye(len(v)) - np.outer(v, v), mu


for tag, n_probe in TAGS.items():
    d = np.load(glob.glob(f"data/exp23/{tag}_L*.npz")[0])
    seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())
    X, s, y = d["pool_X"].astype(np.float64), d["pool_s"].astype(int), d["pool_y"].astype(int)
    N, dim = X.shape
    rows = []
    for rep in range(REPS):
        idx = np.random.default_rng(rep).permutation(N)
        tr, te, rest = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
        j = seeds[rep % len(seeds)]
        Dn = unit_rows(d[f"D{j}"].astype(np.float64))
        M = d[f"pool_M{j}"]
        U = X[rest] if len(rest) <= 5000 else X[rest[np.random.default_rng(500 + rep).choice(len(rest), 5000, False)]]
        ref = Ref(X, s, U)
        mu_u = U.mean(0)
        _, sv, pcs = np.linalg.svd(U - mu_u, full_matrices=False)
        ev = sv ** 2
        tot = ev.sum()
        g = np.random.default_rng(700 + rep)
        Su = np.cov(U, rowvar=False)
        Su += 1e-3 * np.trace(Su) / dim * np.eye(dim)
        eu, Vu = np.linalg.eigh(Su)
        Wu, Wui = Vu @ np.diag(eu ** -0.5) @ Vu.T, Vu @ np.diag(eu ** 0.5) @ Vu.T

        def score(Z):
            return dict(leak=lin_acc(Z[tr], s[tr], Z[te], s[te]), retain=lin_acc(Z[tr], y[tr], Z[te], y[te]))

        def lin(A, mu):            # column-form linear part A, applied as mu + (x - mu) A^T
            Z = mu + (X - mu) @ A.T
            return dict(**score(Z), r=ref.mahal(A) / ref.D2,
                        var_removed=float(1 - (((ref.Uc @ A.T) ** 2).sum() / ref.Ucov_tr)))

        base = dict(rep=rep, sae_seed=j)
        for k in KS:                                 # label-free controls (n = 0)
            Qp = pcs[:k].T
            rows.append(dict(base, method="pcatop", n=0, k=k, **lin(np.eye(dim) - Qp @ Qp.T, mu_u)))
        rr = np.random.default_rng(3000 + rep)
        pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]
        for n in NS:
            if n // 2 > min(len(pos), len(neg)):
                continue
            fi = np.concatenate([rr.choice(pos, n // 2, replace=False), rr.choice(neg, n // 2, replace=False)])
            Xf, sf, Mf = X[fi], s[fi], M[fi]
            mu = Xf.mean(0)
            dm = Xf[sf == 1].mean(0) - Xf[sf == 0].mean(0)
            w = probe_dir(Xf, sf)
            order = np.argsort(-(np.abs(Dn @ w) * Mf.astype(np.float64).mean(0)))
            A, c = rank_one(mu, dm)
            rows.append(dict(base, method="leace", n=n, k=1, **lin(A, c)))
            for k in KS:
                Q = orth(Dn[order[:k]])
                P = np.eye(dim) - Q @ Q.T
                st = lin(P, mu)
                rows.append(dict(base, method="atomspan", n=n, k=k, **st))
                A, c = rank_one(mu, Q @ (Q.T @ dm))
                rows.append(dict(base, method="pg1", n=n, k=k, **lin(A, c)))
                S = orth((Wu @ Q).T)                   # atom span in (unlabelled-)whitened coords
                A, c = rank_one(mu, Wui @ (S @ (S.T @ (Wu @ dm))))
                rows.append(dict(base, method="pg1w", n=n, k=k, **lin(A, c)))
                # variance-matched random subspace (E5), n = 50 only to save time
                if n == 50:
                    target = st["var_removed"] * tot
                    m = next((m for m in range(k, dim + 1) if k / m * ev[:m].sum() <= target), dim)
                    R = np.linalg.qr(g.standard_normal((m, k)))[0]
                    Qv = pcs[:m].T @ R
                    rows.append(dict(base, method="varmatch", n=n, k=k, m=m, **lin(np.eye(dim) - Qv @ Qv.T, mu_u)))
                if k == 200:
                    for lam in (0.25, 0.5, 0.75):
                        rows.append(dict(base, method=f"partial{lam:g}", n=n, k=k, **lin(np.eye(dim) - lam * Q @ Q.T, mu)))
        print(tag, "rep", rep, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"results/exp35/{tag}_prior.csv", index=False)
    g50 = df[df.n.isin([0, 50])].groupby(["method", "k"])[["r", "leak", "retain", "var_removed"]].mean()
    print(g50.round(3).to_string())
    print(df[df.method.isin(["leace", "pg1", "pg1w"])].groupby(["n", "method", "k"]).r.mean().unstack([1, 2]).round(3).to_string())
