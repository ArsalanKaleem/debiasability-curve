#!/usr/bin/env python3
"""exp23 (revision), step 2: erasure as a finite-sample problem.

    python experiments/exp23_analyze.py --set data.dataset=biasbios
    python experiments/exp23_analyze.py --set data.dataset=synth

Reads data/exp23/<dataset>_<model>_L<layer>.npz (from exp23_extract.py) and writes
results/exp23/<dataset>_<model>_{leak,ood,pooling}.csv.

Protocol (fixes the submission's evaluation): every eraser and every latent
selection is fitted on examples that the evaluation probe never sees. The probe is
trained on one set and scored on a second, disjoint set; the eraser is fitted on a
third. The submission fitted the eraser on the probe's own pool ("in-sample"),
which is also computed here for comparison, and fitted it on the balanced OOD test
set when measuring OOD accuracy; here the OOD set is never used for fitting.

A  leakage vs n_fit      held-out accuracy of a fresh gender probe (linear; MLP at
                         some n) after each eraser, as a function of how many
                         labelled examples the eraser was fitted on
B  plug-in prediction    for the rank-one erasers, the Bayes accuracy of the gender
                         signal left after projecting out the estimated direction,
                         using pool-level mean and covariance: what the n-curve
                         should look like if estimation error of the direction is
                         the whole story
C  debiasing outcome     OOD accuracy of a profession classifier trained on the
                         rho-controlled training set after each edit, eraser fitted
                         on n_fit pool examples
D  pooling               per-token trimming (exact, via mean latents) against the
                         submission's trimming of pooled vectors
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _common import setup  # noqa: E402

from p12.erasure import fit_inlp, fit_leace, fit_meandiff  # noqa: E402
from p12.utils import LOG  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def lin_acc(Xa, ya, Xb, yb, C=1.0):
    p = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
    return float(p.fit(Xa, ya).score(Xb, yb))


def mlp_acc(Xa, ya, Xb, yb, seed=0):
    p = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=400,
                                                      early_stopping=True, random_state=seed))
    return float(p.fit(Xa, ya).score(Xb, yb))


class Trim:
    """SAE trimming with exact per-token semantics: X - M[:, S] @ D[S]."""

    def __init__(self, X, s, M, D, k):
        w = LogisticRegression(C=1.0, max_iter=3000).fit(StandardScaler().fit_transform(X), s).coef_[0]
        w = w / (np.linalg.norm(w) + 1e-12)
        score = np.abs(D @ w) * M.astype(np.float32).mean(0)
        self.S = np.argsort(-score)[:k]
        self.D = D

    def apply(self, X, M):
        return X - M[:, self.S].astype(np.float32) @ self.D[self.S]


def edit(kind, Xf, sf, Mf, D, k, seed):
    if kind == "meandiff":
        er = fit_meandiff(Xf, sf)
    elif kind == "leace":
        er = fit_leace(Xf, sf)
    elif kind == "inlp":
        er = fit_inlp(Xf, sf, n_iters=10, seed=seed)
    elif kind.startswith("trim"):
        tr = Trim(Xf, sf, Mf, D, k)
        return lambda X, M: tr.apply(X, M), tr
    else:
        return (lambda X, M: X), None
    return (lambda X, M: er(X)), er


def plugin_leak(er, mu1, mu0, Sigma):
    """Bayes accuracy of the residual class-mean difference under a shared covariance."""
    P = er.P.astype(np.float64)                     # row application: x -> (x - mu) P + mu
    dlt = (mu1 - mu0) @ P
    Sr = P.T @ Sigma @ P
    m2 = float(dlt @ np.linalg.pinv(Sr, rcond=1e-6, hermitian=True) @ dlt)
    return float(norm.cdf(0.5 * np.sqrt(max(m2, 0.0))))


def main():
    cfg, _, args = setup("exp23_analyze", extra_args=[
        (("--seeds-n",), dict(type=int, default=10)),
        (("--n-probe",), dict(type=int, default=None)),
        (("--skip",), dict(nargs="*", default=[]))])
    tag = f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}"
    d = np.load(ROOT / "data" / "exp23" / f"{tag}_L{cfg.model['layer']}.npz")
    out_dir = ROOT / "results" / "exp23"
    out_dir.mkdir(parents=True, exist_ok=True)
    sae_seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())
    X, s = d["pool_X"].astype(np.float64), d["pool_s"].astype(int)
    Mall = {j: d[f"pool_M{j}"] for j in sae_seeds}
    D = {j: d[f"D{j}"] for j in sae_seeds}
    N = len(X)
    n_probe = args.n_probe or (1000 if N < 8000 else 2000)
    grid = [n for n in (50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000) if n <= N - 2 * n_probe]
    grid.append(N - 2 * n_probe)
    grid = sorted(set(grid))
    methods = [("none", 0), ("meandiff", 0), ("leace", 0), ("inlp", 0), ("trim20", 20), ("trim200", 200)]
    mu1, mu0 = X[s == 1].mean(0), X[s == 0].mean(0)
    Sigma = np.cov(np.concatenate([X[s == 1] - mu1, X[s == 0] - mu0]).T)
    LOG.info("%s: pool %d x %d, probe sets %d, n grid %s, SAE seeds %s", tag, N, X.shape[1], n_probe, grid, sae_seeds)

    # ------------------------------------------------------------------ A + B
    if "A" not in args.skip:
        rows = []
        for rep in range(args.seeds_n):
            t0 = time.time()
            rng = np.random.default_rng(rep)
            idx = rng.permutation(N)
            tr, te, rest = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
            j = sae_seeds[rep % len(sae_seeds)]
            M = Mall[j]
            for kind, k in methods:
                # submission protocol: fitted on the probe's own pool
                if kind != "none":
                    pp = np.concatenate([tr, te])
                    f, _ = edit(kind, X[pp], s[pp], M[pp], D[j], k, rep)
                    Z = f(X, M)
                    rows.append(dict(method=kind, protocol="in-sample", n_fit=len(pp), rep=rep, sae_seed=j,
                                     leak_linear=lin_acc(Z[tr], s[tr], Z[te], s[te])))
                for n in (grid if kind != "none" else [0]):
                    fi = rest[:n]
                    f, er = edit(kind, X[fi], s[fi], M[fi], D[j], k, rep)
                    Z = f(X, M)
                    row = dict(method=kind, protocol="held-out", n_fit=n, rep=rep, sae_seed=j,
                               leak_linear=lin_acc(Z[tr], s[tr], Z[te], s[te]))
                    if rep < 3 and (n in (grid[len(grid) // 2], grid[-1]) or kind == "none"):
                        row["leak_mlp"] = mlp_acc(Z[tr], s[tr], Z[te], s[te], seed=rep)
                    if kind in ("meandiff", "leace"):
                        row["leak_plugin"] = plugin_leak(er, mu1, mu0, Sigma)
                    rows.append(row)
            LOG.info("A rep %d done in %.0fs", rep, time.time() - t0)
            pd.DataFrame(rows).to_csv(out_dir / f"{tag}_leak.csv", index=False)

    # ------------------------------------------------------------------ C
    if "C" not in args.skip:
        rows = []
        Xb, yb, Mb = d["balanced_X"].astype(np.float64), d["balanced_y"].astype(int), {j: d[f"balanced_M{j}"] for j in sae_seeds}
        for rkey in sorted(k[:-2] for k in d.files if k.startswith("train_r") and k.endswith("_X")):
            Xt, yt = d[f"{rkey}_X"].astype(np.float64), d[f"{rkey}_y"].astype(int)
            for rep in range(min(args.seeds_n, 5)):
                rng = np.random.default_rng(100 + rep)
                idx = rng.permutation(N)
                j = sae_seeds[rep % len(sae_seeds)]
                Mt = d[f"{rkey}_M{j}"]
                for kind, k in methods:
                    for n in ([0] if kind == "none" else sorted({250, 1000, N})):
                        fi = idx[:min(n, N)]
                        f, _ = edit(kind, X[fi], s[fi], Mall[j][fi], D[j], k, rep)
                        Zt, Zb = f(Xt, Mt), f(Xb, Mb[j])
                        rows.append(dict(train=rkey, method=kind, n_fit=min(n, N), rep=rep, sae_seed=j,
                                         ood_acc=lin_acc(Zt, yt, Zb, yb)))
            LOG.info("C %s done", rkey)
            pd.DataFrame(rows).to_csv(out_dir / f"{tag}_ood.csv", index=False)

    # ------------------------------------------------------------------ D
    if "D" not in args.skip:
        from p12.sae import get_sae_for_run
        rows = []
        for rep, j in enumerate(sae_seeds):
            sae = get_sae_for_run(cfg, seed=j)
            rng = np.random.default_rng(200 + rep)
            idx = rng.permutation(N)
            tr, te, fi = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
            Zp_all = sae.encode(X.astype(np.float32))                 # pooled-vector encoding
            for k in (20, 200):
                tok = Trim(X[fi], s[fi], Mall[j][fi], D[j], k)
                pol = Trim(X[fi], s[fi], Zp_all[fi], D[j], k)
                for mode, tm, MM in (("per-token", tok, Mall[j]), ("pooled", pol, Zp_all)):
                    Z = tm.apply(X, MM)
                    rows.append(dict(mode=mode, k=k, sae_seed=j,
                                     leak_linear=lin_acc(Z[tr], s[tr], Z[te], s[te]),
                                     overlap=len(set(tok.S) & set(pol.S)) / k))
        pd.DataFrame(rows).to_csv(out_dir / f"{tag}_pooling.csv", index=False)
        LOG.info("D done")
    LOG.info("wrote %s/%s_*.csv", out_dir, tag)


if __name__ == "__main__":
    main()
