#!/usr/bin/env python3
"""exp24: SAE dictionaries as a label-efficient prior for concept erasure.

    python experiments/exp24_dictionary_erasure.py --set data.dataset=biasbios --n-probe 750
    python experiments/exp24_dictionary_erasure.py --set data.dataset=synth
    (Qwen on Kaggle: add --config configs/qwen05.yaml)

Reads the exp23 cache (data/exp23/<dataset>_<model>_L<layer>.npz) and writes
results/exp24/<dataset>_<model>_{leak,ood}.csv.

exp23 found a crossover: SAE trimming needs few labels but leaves most of the attribute,
linear erasure removes more but needs many labelled examples. exp24 tests whether the
dictionary can supply the subspace while the labels only rank its atoms.

Edits, each fitted on n labelled examples the evaluation never sees (exp23 protocol):
  none, meandiff, leace, inlp            linear erasers (rank 1, rank 1, rank 10)
  trim{k}                                per-token SAE trimming of the top-k latents
  atomspan{k}                            project out span of the top-k DECODER atoms
  encspan{k}                             project out span of the same k ENCODER directions
                                         (Select-and-Project, Barbalau et al. 2025)
  hybrid{k}                              atomspan{k}, then LEACE fitted on the residual
  randspan{k}, randatoms{k}              controls: random subspace / k random atoms
Atoms are ranked by |w . d_i| E[z_i] with w a logistic probe on the n examples, the
same rule as trimming, so methods differ only in what they remove.

Metrics: held-out leakage (linear probe; MLP probe on a subset), held-out retention
(profession accuracy from a fresh probe), and OOD accuracy of a profession classifier
trained on the rho-controlled set and scored on the balanced/counterfactual set.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from _common import setup  # noqa: E402

from p12.erasure import fit_inlp, fit_leace, fit_meandiff  # noqa: E402
from p12.utils import LOG  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KS = (20, 50, 100, 200, 400)


def lin_acc(Xa, ya, Xb, yb):
    p = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
    return float(p.fit(Xa, ya).score(Xb, yb))


def mlp_acc(Xa, ya, Xb, yb, seed):
    p = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-3, max_iter=400,
                                                      early_stopping=True, random_state=seed))
    return float(p.fit(Xa, ya).score(Xb, yb))


def orth(V):
    """Orthonormal basis [d, r] for the row space of V [r, d]."""
    Q, _ = np.linalg.qr(np.asarray(V, dtype=np.float64).T)
    return Q


class Projector:
    """x -> (x - mu) with span(U) removed, + mu. Linear, so pooled == per token."""

    def __init__(self, mu, U):
        self.mu, self.U = mu, U

    def __call__(self, X, M=None):
        Xc = X - self.mu
        return Xc - (Xc @ self.U) @ self.U.T + self.mu


def rank_atoms(X, s, M, Dn):
    w = LogisticRegression(C=1.0, max_iter=3000).fit(StandardScaler().fit_transform(X), s).coef_[0]
    w /= np.linalg.norm(w) + 1e-12
    return np.argsort(-(np.abs(Dn @ w) * M.astype(np.float32).mean(0)))


def build_edits(Xf, sf, Mf, D, Dn, E, rng, seed, kmax_trim):
    """All edits fitted on (Xf, sf, Mf). Returns {name: callable(X, M) -> X'}."""
    mu = Xf.mean(0)
    ed = {"none": lambda X, M: X}
    for name, fit in (("meandiff", fit_meandiff), ("leace", fit_leace)):
        er = fit(Xf, sf)
        ed[name] = (lambda e: (lambda X, M: e(X)))(er)
    inlp = fit_inlp(Xf, sf, n_iters=10, seed=seed)
    ed["inlp"] = lambda X, M: inlp(X)
    order = rank_atoms(Xf, sf, Mf, Dn)
    d = Xf.shape[1]
    for k in KS:
        if k >= d:
            continue
        S = order[:k]
        if k <= kmax_trim:
            ed[f"trim{k}"] = (lambda S: (lambda X, M: X - M[:, S].astype(np.float64) @ D[S]))(S)
        ed[f"atomspan{k}"] = Projector(mu, orth(Dn[S]))
        if E is not None:
            ed[f"encspan{k}"] = Projector(mu, orth(E[S]))
        P = ed[f"atomspan{k}"]
        er = fit_leace(P(Xf), sf)
        ed[f"hybrid{k}"] = (lambda P, er: (lambda X, M: er(P(X))))(P, er)
        ed[f"randspan{k}"] = Projector(mu, orth(rng.normal(size=(k, d))))
        ed[f"randatoms{k}"] = Projector(mu, orth(Dn[rng.choice(len(Dn), k, replace=False)]))
    return ed


def main():
    cfg, _, args = setup("exp24_dictionary_erasure", extra_args=[
        (("--reps",), dict(type=int, default=10)),
        (("--ood-reps",), dict(type=int, default=5)),
        (("--n-probe",), dict(type=int, default=None)),
        (("--skip",), dict(nargs="*", default=[])),
        (("--quick",), dict(action="store_true", help="2 reps, 2 n values: smoke test")),
        (("--tag-suffix",), dict(default="", help="read the exp23 cache built with this suffix, e.g. _saebench")),
        (("--out-dir",), dict(default=None, help="write CSVs here instead of results/exp24 (use for smoke tests)"))])
    tag = f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}{args.tag_suffix}"
    d = np.load(ROOT / "data" / "exp23" / f"{tag}_L{cfg.model['layer']}.npz")
    out = Path(args.out_dir) if args.out_dir else ROOT / "results" / "exp24"
    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())
    X, s, y = d["pool_X"].astype(np.float64), d["pool_s"].astype(int), d["pool_y"].astype(int)
    N = len(X)
    n_probe = args.n_probe or (750 if N < 8000 else 2000)
    grid = sorted({n for n in (50, 100, 250, 500, 1000, 2000, 8000) if n <= N - 2 * n_probe} | {N - 2 * n_probe})
    reps, ood_reps = args.reps, args.ood_reps
    if args.quick:
        grid, reps, ood_reps = [50, grid[-1]], 2, 1

    # encoders for Select-and-Project (optional: skipped if the SAE files are absent)
    enc = {j: d[f"E{j}"].astype(np.float64) for j in seeds if f"E{j}" in d.files}
    if not enc:
        try:
            from p12.sae import get_sae_for_run, sae_path
            for j in seeds:
                if sae_path(cfg, seed=j).exists():
                    enc[j] = get_sae_for_run(cfg, seed=j).W_enc.astype(np.float64)
        except Exception as e:  # noqa: BLE001
            LOG.warning("no encoder weights (%s): encspan skipped", e)
    LOG.info("%s: pool %d, probe sets %d, n grid %s, SAE seeds %s, encoders %s",
             tag, N, n_probe, grid, seeds, sorted(enc))

    def dict_for(j):
        D = d[f"D{j}"].astype(np.float64)
        Dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
        E = enc.get(j)
        if E is not None:
            E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
        return D, Dn, E

    # ---------------------------------------------------------- leakage + retention
    if "leak" not in args.skip:
        rows = []
        for rep in range(reps):
            t0 = time.time()
            rng = np.random.default_rng(rep)
            idx = rng.permutation(N)
            tr, te, rest = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
            j = seeds[rep % len(seeds)]
            D, Dn, E = dict_for(j)
            M = d[f"pool_M{j}"]
            for n in grid:
                fi = rest[:n]
                ed = build_edits(X[fi], s[fi], M[fi], D, Dn, E, np.random.default_rng(1000 + rep), rep, 200)
                for name, f in ed.items():
                    Z = f(X, M)
                    row = dict(method=name, n=n, rep=rep, sae_seed=j,
                               leak=lin_acc(Z[tr], s[tr], Z[te], s[te]),
                               retain=lin_acc(Z[tr], y[tr], Z[te], y[te]))
                    if rep < 3 and n in (grid[0], grid[-1]) and (name in ("none", "leace", "hybrid200", "trim200")
                                                               or name.startswith(("atomspan", "encspan"))):
                        row["leak_mlp"] = mlp_acc(Z[tr], s[tr], Z[te], s[te], rep)
                    rows.append(row)
            pd.DataFrame(rows).to_csv(out / f"{tag}_leak.csv", index=False)
            LOG.info("leak rep %d done in %.0fs", rep, time.time() - t0)

    # ---------------------------------------------------------- OOD debiasing
    if "ood" not in args.skip:
        rows = []
        bal = "balanced"
        Xb, yb = d[f"{bal}_X"].astype(np.float64), d[f"{bal}_y"].astype(int)
        keys = sorted(k[:-2] for k in d.files if k.startswith("train_r") and k.endswith("_X"))
        for rep in range(ood_reps):
            rng = np.random.default_rng(100 + rep)
            idx = rng.permutation(N)
            j = seeds[rep % len(seeds)]
            D, Dn, E = dict_for(j)
            for n in [grid[0], 250 if 250 in grid else grid[len(grid) // 2], N]:
                fi = idx[:n]
                ed = build_edits(X[fi], s[fi], d[f"pool_M{j}"][fi], D, Dn, E,
                                 np.random.default_rng(2000 + rep), rep, 200)
                for key in keys:
                    Xt, yt, Mt = d[f"{key}_X"].astype(np.float64), d[f"{key}_y"].astype(int), d[f"{key}_M{j}"]
                    Mb = d[f"{bal}_M{j}"]
                    for name, f in ed.items():
                        rows.append(dict(train=key, method=name, n=n, rep=rep, sae_seed=j,
                                         ood_acc=lin_acc(f(Xt, Mt), yt, f(Xb, Mb), yb)))
            pd.DataFrame(rows).to_csv(out / f"{tag}_ood.csv", index=False)
            LOG.info("ood rep %d done", rep)
    LOG.info("wrote %s/%s_*.csv", out, tag)


if __name__ == "__main__":
    main()
