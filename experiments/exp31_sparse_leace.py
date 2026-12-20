#!/usr/bin/env python3
"""exp31 (prototype): sparse-dictionary LEACE.

Idea. LEACE estimates one direction in all d dimensions, so its error scales with d/n
(the exp29 law). If the attribute's class-mean difference is sparse in a dictionary of
decoder atoms, estimate it as a combination of s atoms chosen by orthogonal matching
pursuit (OMP) on the n labels, then erase only that rank-one direction with LEACE's
oblique projection. Noise then scales with s (plus a support-selection error) instead
of d, and the edit stays rank one, so its cost to the model should stay small.

Variants:
  sp_md{s}     project out the OMP-denoised mean difference (orthogonal, rank one)
  sp_leace{s}  LEACE with Sigma_xz replaced by the OMP-denoised mean difference
               (covariance from the n labels, shrinkage as in exp24)
  sp_leace_u{s} same with covariance from unlabelled documents
  sp_omp_w{s}  OMP run in the whitened space (atoms and mean difference whitened by the
               unlabelled covariance), then LEACE
    python experiments/exp31_sparse_leace.py --set data.dataset=biasbios --n-probe 750 --reps 3
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup  # noqa: E402
from exp24_dictionary_erasure import lin_acc, orth  # noqa: E402
from exp25_atom_analysis import Ref, probe_dir, project, unit_rows  # noqa: E402
from exp28_semisup_leace import apply, leace_from_moments  # noqa: E402

from p12.erasure import fit_leace  # noqa: E402
from p12.utils import LOG  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_GRID = (10, 20, 50, 100, 250)
SS = (1, 3, 5, 10, 20, 50)


def omp(D, v, s):
    """Greedy OMP: approximate v (d,) with s rows of D (m, d), unit rows. Returns the approximation."""
    r, S = v.copy(), []
    for _ in range(s):
        j = int(np.argmax(np.abs(D @ r)))
        if j in S:
            break
        S.append(j)
        A = D[S].T
        c, *_ = np.linalg.lstsq(A, v, rcond=None)
        r = v - A @ c
    return v - r


def main():
    cfg, _, args = setup("exp31_sparse_leace", extra_args=[
        (("--reps",), dict(type=int, default=3)),
        (("--n-probe",), dict(type=int, default=750)),
        (("--tag-suffix",), dict(default=""))])
    tag = f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}{args.tag_suffix}"
    d = np.load(ROOT / "data" / "exp23" / f"{tag}_L{cfg.model['layer']}.npz")
    out = ROOT / "results" / "exp31"
    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())
    X, s, y = d["pool_X"].astype(np.float64), d["pool_s"].astype(int), d["pool_y"].astype(int)
    N, dim = X.shape
    rows = []
    for rep in range(args.reps):
        t0 = time.time()
        idx = np.random.default_rng(rep).permutation(N)
        tr, te, rest = idx[:args.n_probe], idx[args.n_probe:2 * args.n_probe], idx[2 * args.n_probe:]
        j = seeds[rep % len(seeds)]
        Dn = unit_rows(d[f"D{j}"].astype(np.float64))
        M = d[f"pool_M{j}"]
        U = X[rest]
        mu_u, cov_u = U.mean(0), np.cov(U, rowvar=False)
        ev, V = np.linalg.eigh(cov_u + 1e-2 * np.trace(cov_u) / dim * np.eye(dim))
        Wh, Whi = V @ np.diag(ev ** -0.5) @ V.T, V @ np.diag(ev ** 0.5) @ V.T
        Dw = unit_rows(Dn @ Wh)                       # atoms in whitened coordinates
        ref = Ref(X, s, U)

        def score(Z):
            return dict(leak=lin_acc(Z[tr], s[tr], Z[te], s[te]), retain=lin_acc(Z[tr], y[tr], Z[te], y[te]))

        rr = np.random.default_rng(3000 + rep)
        pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]
        base = dict(rep=rep, sae_seed=j)
        rows.append(dict(base, method="none", n=0, s=0, **score(X)))
        for n in N_GRID:
            fi = np.concatenate([rr.choice(pos, n // 2, replace=False), rr.choice(neg, n - n // 2, replace=False)])
            Xf, sf = X[fi], s[fi]
            mu = Xf.mean(0)
            dm = Xf[sf == 1].mean(0) - Xf[sf == 0].mean(0)
            Xc = Xf - mu
            cov_n = Xc.T @ Xc / (n - 1)
            le = fit_leace(Xf, sf)
            rows.append(dict(base, method="leace", n=n, s=dim, **score(le(X).astype(np.float64)),
                             **ref.map_stats(le.P.T.astype(np.float64))))
            Q = orth(Dn[np.argsort(-(np.abs(Dn @ probe_dir(Xf, sf)) * M[fi].astype(np.float64).mean(0)))[:200]])
            rows.append(dict(base, method="atomspan200", n=n, s=200, **score(project(X, mu, Q)), **ref.span_stats(Q)))
            for k in SS:
                v = omp(Dn, dm, k)
                if np.linalg.norm(v) < 1e-12:
                    continue
                Qv = (v / np.linalg.norm(v))[:, None]
                rows.append(dict(base, method="sp_md", n=n, s=k, **score(project(X, mu, Qv)), **ref.span_stats(Qv)))
                A = leace_from_moments(mu, cov_n, v)
                rows.append(dict(base, method="sp_leace", n=n, s=k, **score(apply(X, mu, A)), **ref.map_stats(A)))
                A = leace_from_moments(mu_u, cov_u, v)
                rows.append(dict(base, method="sp_leace_u", n=n, s=k, **score(apply(X, mu_u, A)), **ref.map_stats(A)))
                vw = omp(Dw, Wh @ dm, k)                      # sparse fit in whitened space
                A = leace_from_moments(mu_u, cov_u, Whi @ vw)  # Sigma^{1/2} maps back to a cross-covariance
                rows.append(dict(base, method="sp_omp_w", n=n, s=k, **score(apply(X, mu_u, A)), **ref.map_stats(A)))
        pd.DataFrame(rows).to_csv(out / f"{tag}_sparse.csv", index=False)
        LOG.info("rep %d done in %.0fs", rep, time.time() - t0)


if __name__ == "__main__":
    main()
