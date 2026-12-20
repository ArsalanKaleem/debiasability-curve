#!/usr/bin/env python3
"""exp32: test the cost-of-uncertainty bound (docs/theory_cost_of_uncertainty.md).

For a rank-k eraser built without a prior, Theorem 1 says the residual separation fraction
is at least r_1(n) (d - k)/(d - 1), attained by the estimated direction plus k - 1 arbitrary
orthogonal directions in whitened space. We build exactly that eraser ("bound"): whiten with
the unlabelled covariance, take u = W (mean difference of the n labels), add k - 1 random
directions orthogonal to u, remove their span, unwhiten. Against it, at the same k and n:
  atomspan  top-k SAE decoder atoms (exp24 ranking), orthogonal projection
  atomspan_w the same atoms projected in whitened space (whitened span removed)
  randspan  k random whitened directions (no use of labels)
Reports the population residual separation (Ref.map_stats) and held-out leakage.
    python experiments/exp32_uncertainty_bound.py --set data.dataset=biasbios --n-probe 750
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
from exp25_atom_analysis import Ref, probe_dir, unit_rows  # noqa: E402
from exp28_semisup_leace import apply  # noqa: E402

from p12.utils import LOG  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_GRID = (10, 50, 250, 1000)
KS = (1, 10, 50, 100, 200, 300, 400)


def main():
    cfg, _, args = setup("exp32_uncertainty_bound", extra_args=[
        (("--reps",), dict(type=int, default=3)),
        (("--n-probe",), dict(type=int, default=None)),
        (("--tag-suffix",), dict(default=""))])
    tag = f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}{args.tag_suffix}"
    d = np.load(ROOT / "data" / "exp23" / f"{tag}_L{cfg.model['layer']}.npz")
    out = ROOT / "results" / "exp32"
    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())
    X, s = d["pool_X"].astype(np.float64), d["pool_s"].astype(int)
    N, dim = X.shape
    n_probe = args.n_probe or (750 if N < 8000 else 2000)
    rows = []
    for rep in range(args.reps):
        t0 = time.time()
        idx = np.random.default_rng(rep).permutation(N)
        tr, te, rest = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
        j = seeds[rep % len(seeds)]
        Dn = unit_rows(d[f"D{j}"].astype(np.float64))
        M = d[f"pool_M{j}"]
        U = X[rest] if len(rest) <= 6000 else X[rest[:6000]]
        mu_u = U.mean(0)
        C = np.cov(U, rowvar=False)
        C = C + 1e-2 * np.trace(C) / dim * np.eye(dim)
        ev, V = np.linalg.eigh(C)
        W, Wi = V @ np.diag(ev ** -0.5) @ V.T, V @ np.diag(ev ** 0.5) @ V.T
        ref = Ref(X, s, U)
        g = np.random.default_rng(700 + rep)

        def leak(A, mu):
            Z = apply(X, mu, A)
            return lin_acc(Z[tr], s[tr], Z[te], s[te])

        rr = np.random.default_rng(3000 + rep)
        pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]
        for n in N_GRID:
            if n // 2 > min(len(pos), len(neg)):
                continue
            fi = np.concatenate([rr.choice(pos, n // 2, replace=False), rr.choice(neg, n - n // 2, replace=False)])
            Xf, sf = X[fi], s[fi]
            mu = Xf.mean(0)
            u = W @ (Xf[sf == 1].mean(0) - Xf[sf == 0].mean(0))
            u /= np.linalg.norm(u)
            order = np.argsort(-(np.abs(Dn @ probe_dir(Xf, sf)) * M[fi].astype(np.float64).mean(0)))
            for k in KS:
                R = g.standard_normal((dim, k - 1))
                R -= np.outer(u, u @ R)
                Q = np.linalg.qr(np.column_stack([u, R]))[0] if k > 1 else u[:, None]
                A = Wi @ (np.eye(dim) - Q @ Q.T) @ W
                rows.append(dict(rep=rep, n=n, k=k, method="bound", leak=leak(A, mu_u), **ref.map_stats(A)))
                Qr = np.linalg.qr(g.standard_normal((dim, k)))[0]
                A = Wi @ (np.eye(dim) - Qr @ Qr.T) @ W
                rows.append(dict(rep=rep, n=n, k=k, method="randspan_w", leak=leak(A, mu_u), **ref.map_stats(A)))
                Qa = orth(Dn[order[:k]])
                A = np.eye(dim) - Qa @ Qa.T
                rows.append(dict(rep=rep, n=n, k=k, method="atomspan", leak=leak(A, mu), **ref.map_stats(A)))
                Qw = orth(Dn[order[:k]] @ W)                     # atom directions mapped into whitened coordinates
                A = Wi @ (np.eye(dim) - Qw @ Qw.T) @ W
                rows.append(dict(rep=rep, n=n, k=k, method="atomspan_w", leak=leak(A, mu_u), **ref.map_stats(A)))
        pd.DataFrame(rows).to_csv(out / f"{tag}_bound.csv", index=False)
        LOG.info("rep %d done in %.0fs", rep, time.time() - t0)


if __name__ == "__main__":
    main()
