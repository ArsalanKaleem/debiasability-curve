#!/usr/bin/env python3
"""exp28: does LEACE catch up with the atom span when it also gets the unlabelled data?

The atom span's dictionary was learned from abundant unlabelled activations; LEACE in
exp24-26 estimated everything (mean, covariance, cross-covariance) from the n labels.
LEACE's covariance needs no labels, so the fair comparison gives it the same unlabelled
data. Only the cross-covariance Sigma_xz needs labels.

    python experiments/exp28_semisup_leace.py --set data.dataset=biasbios --n-probe 750
    python experiments/exp28_semisup_leace.py --set data.dataset=synth --reps 5

Edits (fitting labels: class-balanced draws of n from the 'rest' split, as in exp26):
  leace          exp24 LEACE, all moments from the n labels (shrinkage 1e-2)
  leace_lw       same, Ledoit-Wolf shrinkage estimated from the n labels
  leace_ss_doc   mean and covariance from unlabelled pooled documents (the 'rest' split
                 plus the rho = 0.5 train/val/test_iid caches, none of them in the probe
                 sets), cross-covariance from the n labels
  leace_ss_tok   covariance from 100k unlabelled token activations (the SAE's own corpus),
                 mean from the unlabelled documents
  meandiff_ss    project out the class-mean difference, centred on the unlabelled mean
  pca_doc{k}     top-k principal directions of the unlabelled documents, ranked by
                 |w . v| with the probe direction w from the n labels (exp25 rule)
  atomspan{k}, hybrid{k} (atom span then LEACE on n), hybrid_ss{k} (atom span, then
                 semi-supervised LEACE with the projected unlabelled covariance)
  span_leace{k}  rank-one semi-supervised LEACE with Sigma_xz projected onto the atom span
  span_md{k}     project out the class-mean difference projected onto the atom span (rank one)
Writes results/exp28/<tag>_semisup.csv.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup  # noqa: E402
from exp24_dictionary_erasure import lin_acc, orth  # noqa: E402
from exp25_atom_analysis import Ref, probe_dir, project, unit_rows  # noqa: E402

from p12.activations import token_cache_path  # noqa: E402
from p12.erasure import fit_leace  # noqa: E402
from p12.sae import training_corpus_rho  # noqa: E402
from p12.utils import LOG  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
N_GRID = (6, 10, 20, 50, 100, 250, 1000)
KS = (5, 10, 20, 50, 100, 200, 400)


def leace_from_moments(mu, cov, sxz, shrinkage=1e-2, rank_tol=1e-6):
    """Column-vector LEACE map A (x -> mu + A (x - mu)) from given moments."""
    d = cov.shape[0]
    cov = (1 - shrinkage) * cov + shrinkage * float(np.trace(cov) / d) * np.eye(d)
    ev, V = np.linalg.eigh(cov)
    keep = ev > rank_tol * ev.max()
    ev, V = ev[keep], V[:, keep]
    W = V @ np.diag(ev ** -0.5) @ V.T
    Wi = V @ np.diag(ev ** 0.5) @ V.T
    u = W @ sxz
    u = u / np.linalg.norm(u)
    return Wi @ (np.eye(d) - np.outer(u, u)) @ W


def apply(X, mu, A):
    return mu + (X - mu) @ A.T


def main():
    cfg, _, args = setup("exp28_semisup_leace", extra_args=[
        (("--reps",), dict(type=int, default=10)),
        (("--n-probe",), dict(type=int, default=None)),
        (("--quick",), dict(action="store_true")),
        (("--tag-suffix",), dict(default="")),
        (("--out-dir",), dict(default=None))])
    ds = cfg.data["dataset"]
    tag = f"{ds}_{cfg.model['name'].split('/')[-1]}{args.tag_suffix}"
    layer = cfg.model["layer"]
    d = np.load(ROOT / "data" / "exp23" / f"{tag}_L{layer}.npz")
    out = Path(args.out_dir) if args.out_dir else ROOT / "results" / "exp28"
    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())
    X, s, y = d["pool_X"].astype(np.float64), d["pool_s"].astype(int), d["pool_y"].astype(int)
    N, dim = X.shape
    n_probe = args.n_probe or (750 if N < 8000 else 2000)
    reps = 1 if args.quick else args.reps

    # extra unlabelled pooled documents: the rho = 0.5 caches (disjoint from the pool)
    stem = Path(str(token_cache_path(cfg, layer, training_corpus_rho(cfg)))).name.replace("_TOKENS.npy", "")
    extra = [np.load(ROOT / "data" / "cache" / f"{stem}_{nm}.npy").astype(np.float64)
             for nm in ("train", "val", "test_iid") if (ROOT / "data" / "cache" / f"{stem}_{nm}.npy").exists()]
    Xextra = np.concatenate(extra) if extra else np.zeros((0, dim))
    T = np.load(token_cache_path(cfg, layer, training_corpus_rho(cfg)), mmap_mode="r")
    ti = np.sort(np.random.default_rng(0).choice(len(T), min(100_000, len(T)), replace=False))
    Tt = np.asarray(T[ti], dtype=np.float64)
    cov_tok = np.cov(Tt, rowvar=False)
    del Tt
    LOG.info("%s: pool %d, extra unlabelled docs %d, tokens for covariance %d, reps %d",
             tag, N, len(Xextra), len(ti), reps)

    rows = []
    for rep in range(reps):
        t0 = time.time()
        idx = np.random.default_rng(rep).permutation(N)            # identical splits to exp24-26
        tr, te, rest = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
        j = seeds[rep % len(seeds)]
        Dn = unit_rows(d[f"D{j}"].astype(np.float64))
        M = d[f"pool_M{j}"]
        U = np.concatenate([X[rest], Xextra])                       # unlabelled documents
        mu_u, cov_u = U.mean(0), np.cov(U, rowvar=False)
        pcs = np.linalg.eigh(cov_u)[1][:, ::-1].T                   # rows, by variance
        ref = Ref(X, s, X[rest] if len(rest) <= 5000 else X[rest[:5000]])
        base = dict(rep=rep, sae_seed=j, n_unlab=len(U))

        def score(Z):
            return dict(leak=lin_acc(Z[tr], s[tr], Z[te], s[te]), retain=lin_acc(Z[tr], y[tr], Z[te], y[te]))

        rows.append(dict(base, method="none", n=0, k=0, **score(X), delta2_ratio=1.0))
        rr = np.random.default_rng(3000 + rep)
        pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]
        for n in N_GRID:
            if n // 2 > min(len(pos), len(neg)):
                continue
            fi = np.concatenate([rr.choice(pos, n // 2, replace=False), rr.choice(neg, n - n // 2, replace=False)])
            Xf, sf, Mf = X[fi], s[fi], M[fi]
            mu = Xf.mean(0)
            zc = sf - sf.mean()
            w = probe_dir(Xf, sf)

            le = fit_leace(Xf, sf)
            rows.append(dict(base, method="leace", n=n, k=1, **score(le(X).astype(np.float64)),
                             **ref.map_stats(le.P.T.astype(np.float64))))
            cov_lw = LedoitWolf().fit(Xf).covariance_
            A = leace_from_moments(mu, cov_lw, (Xf - mu).T @ zc / (n - 1), shrinkage=0.0)
            rows.append(dict(base, method="leace_lw", n=n, k=1, **score(apply(X, mu, A)), **ref.map_stats(A)))
            sxz_u = (Xf - mu_u).T @ zc / (n - 1)                     # labels only enter here
            for name, C in (("leace_ss_doc", cov_u), ("leace_ss_tok", cov_tok)):
                A = leace_from_moments(mu_u, C, sxz_u)
                rows.append(dict(base, method=name, n=n, k=1, **score(apply(X, mu_u, A)), **ref.map_stats(A)))
            dm = Xf[sf == 1].mean(0) - Xf[sf == 0].mean(0)
            Q = (dm / np.linalg.norm(dm))[:, None]
            rows.append(dict(base, method="meandiff_ss", n=n, k=1, **score(project(X, mu_u, Q)), **ref.span_stats(Q)))

            order_pc = np.argsort(-np.abs(pcs @ w))
            order_at = np.argsort(-(np.abs(Dn @ w) * Mf.astype(np.float64).mean(0)))
            for k in KS:
                Q = pcs[order_pc[:k]].T
                rows.append(dict(base, method="pca_doc", n=n, k=k, **score(project(X, mu_u, Q)), **ref.span_stats(Q)))
                Q = orth(Dn[order_at[:k]])
                Za = project(X, mu, Q)
                rows.append(dict(base, method="atomspan", n=n, k=k, **score(Za), **ref.span_stats(Q)))
                P = np.eye(dim) - Q @ Q.T
                le2 = fit_leace(Za[fi], sf)
                rows.append(dict(base, method="hybrid", n=n, k=k, **score(le2(Za).astype(np.float64)),
                                 **ref.map_stats(le2.P.T.astype(np.float64) @ P)))
                A = leace_from_moments(mu_u, P @ cov_u @ P, P @ sxz_u) @ P
                rows.append(dict(base, method="hybrid_ss", n=n, k=k, **score(apply(X, mu_u, A)), **ref.map_stats(A)))
                # span-LEACE: rank-one LEACE whose cross-covariance is restricted to the atom span
                # (the dictionary denoises the direction; only one dimension is removed)
                A = leace_from_moments(mu_u, cov_u, Q @ (Q.T @ sxz_u))
                rows.append(dict(base, method="span_leace", n=n, k=k, **score(apply(X, mu_u, A)), **ref.map_stats(A)))
                v = Q @ (Q.T @ dm)
                Qv = (v / np.linalg.norm(v))[:, None]
                rows.append(dict(base, method="span_md", n=n, k=k, **score(project(X, mu_u, Qv)), **ref.span_stats(Qv)))
        pd.DataFrame(rows).to_csv(out / f"{tag}_semisup.csv", index=False)
        LOG.info("rep %d done in %.0fs", rep, time.time() - t0)
    LOG.info("wrote %s/%s_semisup.csv", out, tag)


if __name__ == "__main__":
    main()
