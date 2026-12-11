#!/usr/bin/env python3
"""exp26: how few labels does the atom span need, and does it need labels at all?

    python experiments/exp26_low_label.py --set data.dataset=biasbios --n-probe 750
    python experiments/exp26_low_label.py --set data.dataset=biasbios --n-probe 750 --tag-suffix _saebench
    python experiments/exp26_low_label.py --set data.dataset=synth --reps 5

Writes results/exp26/<tag>_lowlabel.csv. Same splits as exp24/exp25 (rng(rep)
permutation; leakage-probe sets tr/te; fitting labels drawn from 'rest'). Fitting sets
here are class-balanced draws of n from 'rest' (n/2 per class), so that n = 6 has
both classes; n = 50 is repeated under this scheme for comparison with exp24.

Label-using edits (n in N_GRID): LEACE, atomspan{k}, hybrid{k} (atom span then LEACE).
Label-free edits (n = 0; same for every n, fitted on the unlabelled 'rest' split only):
  free_meanact{k}    top-k decoder atoms by mean latent activation E[z_i]
  free_score{k}      top-k decoder atoms by mean |<x - mu, d_i>| (the exp25 generic score
                     without the probe term)
  free_pcavar{k}     top-k principal directions by variance
  free_varatoms{k}   top-k decoder atoms by the variance of their latent across documents
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup  # noqa: E402
from exp24_dictionary_erasure import lin_acc, orth  # noqa: E402
from exp25_atom_analysis import Ref, probe_dir, project, unit_rows  # noqa: E402

from p12.erasure import fit_leace  # noqa: E402
from p12.utils import LOG  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
ROOT = Path(__file__).resolve().parents[1]
N_GRID = (6, 10, 20, 30, 50)
KS = (50, 100, 200, 400)
KS_FREE = (5, 10, 20, 50, 100, 200, 400)


def main():
    cfg, _, args = setup("exp26_low_label", extra_args=[
        (("--reps",), dict(type=int, default=10)),
        (("--n-probe",), dict(type=int, default=None)),
        (("--quick",), dict(action="store_true")),
        (("--tag-suffix",), dict(default="")),
        (("--out-dir",), dict(default=None))])
    tag = f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}{args.tag_suffix}"
    d = np.load(ROOT / "data" / "exp23" / f"{tag}_L{cfg.model['layer']}.npz")
    out = Path(args.out_dir) if args.out_dir else ROOT / "results" / "exp26"
    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())
    X, s, y = d["pool_X"].astype(np.float64), d["pool_s"].astype(int), d["pool_y"].astype(int)
    N, dim = X.shape
    n_probe = args.n_probe or (750 if N < 8000 else 2000)
    reps = 1 if args.quick else args.reps
    LOG.info("%s: pool %d, probe sets %d, reps %d", tag, N, n_probe, reps)

    rows = []
    for rep in range(reps):
        t0 = time.time()
        idx = np.random.default_rng(rep).permutation(N)            # identical splits to exp24/25
        tr, te, rest = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
        j = seeds[rep % len(seeds)]
        Dn = unit_rows(d[f"D{j}"].astype(np.float64))
        M = d[f"pool_M{j}"]
        U = X[rest] if len(rest) <= 5000 else X[rest[np.random.default_rng(500 + rep).choice(len(rest), 5000, False)]]
        ref = Ref(X, s, U)
        base = dict(rep=rep, sae_seed=j)

        def score(Z):
            return dict(leak=lin_acc(Z[tr], s[tr], Z[te], s[te]), retain=lin_acc(Z[tr], y[tr], Z[te], y[te]))

        rows.append(dict(base, method="none", n=0, k=0, **score(X), delta2_ratio=1.0,
                         lda_acc=float(norm.cdf(np.sqrt(ref.D2) / 2))))

        # ---------------------------------------------------------------- label-free (n = 0)
        Ur = rest if len(rest) <= 5000 else rest[np.random.default_rng(500 + rep).choice(len(rest), 5000, False)]
        mu_u = X[Ur].mean(0)
        Mu = M[Ur].astype(np.float64)
        orders = {
            "free_meanact": np.argsort(-Mu.mean(0)),
            "free_score": np.argsort(-np.abs((X[Ur] - mu_u) @ Dn.T).mean(0)),
            "free_varatoms": np.argsort(-Mu.var(0)),
        }
        pcs = np.linalg.svd(X[Ur] - mu_u, full_matrices=False)[2]          # rows sorted by variance
        for k in KS_FREE:
            for name, order in orders.items():
                Q = orth(Dn[order[:k]])
                rows.append(dict(base, method=name, n=0, k=k, **score(project(X, mu_u, Q)), **ref.span_stats(Q)))
            Q = pcs[:k].T
            rows.append(dict(base, method="free_pcavar", n=0, k=k, **score(project(X, mu_u, Q)), **ref.span_stats(Q)))

        # ---------------------------------------------------------------- label-using, small n
        rr = np.random.default_rng(3000 + rep)
        pos, neg = rest[s[rest] == 1], rest[s[rest] == 0]
        for n in N_GRID:
            fi = np.concatenate([rr.choice(pos, n // 2, replace=False), rr.choice(neg, n - n // 2, replace=False)])
            Xf, sf, Mf = X[fi], s[fi], M[fi]
            mu = Xf.mean(0)
            w = probe_dir(Xf, sf)
            order = np.argsort(-(np.abs(Dn @ w) * Mf.astype(np.float32).mean(0)))
            le = fit_leace(Xf, sf)
            rows.append(dict(base, method="leace", n=n, k=1, **score(le(X).astype(np.float64)),
                             **ref.map_stats(le.P.T.astype(np.float64))))
            for k in KS:
                Q = orth(Dn[order[:k]])
                Za = project(X, mu, Q)
                rows.append(dict(base, method="atomspan", n=n, k=k, **score(Za), **ref.span_stats(Q)))
                le2 = fit_leace(Za[fi], sf)
                A = le2.P.T.astype(np.float64) @ (np.eye(dim) - Q @ Q.T)
                rows.append(dict(base, method="hybrid", n=n, k=k, **score(le2(Za).astype(np.float64)),
                                 **ref.map_stats(A)))
        pd.DataFrame(rows).to_csv(out / f"{tag}_lowlabel.csv", index=False)
        LOG.info("rep %d done in %.0fs", rep, time.time() - t0)
    LOG.info("wrote %s/%s_lowlabel.csv", out, tag)


if __name__ == "__main__":
    main()
