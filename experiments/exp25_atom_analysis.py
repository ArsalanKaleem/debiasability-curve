#!/usr/bin/env python3
"""exp25: how many atoms, which basis, and why it works (E2, E3, E4 of docs/project_plan.md).

    python experiments/exp25_atom_analysis.py --set data.dataset=biasbios --n-probe 750
    python experiments/exp25_atom_analysis.py --set data.dataset=biasbios --n-probe 750 --tag-suffix _saebench
    python experiments/exp25_atom_analysis.py --set data.dataset=synth --reps 5

Reads the exp23 cache and writes results/exp25/<tag>_{kgrid,bases}.csv. Same held-out
protocol and splits as exp24 (rng(rep) permutation, disjoint leakage-probe sets).

E2  kgrid   Fine k sweep for the atom span (and hybrid, encoder span, random span), INLP
            with r directions, and LEACE: the leakage-vs-retention Pareto front at fixed n.
            Each atom-span row also stores quantities that a rule can use WITHOUT held-out
            labels: share of the probe direction inside the span (capture_w), share of
            unlabelled variance removed (var_removed), and a cross-validated leakage
            estimate computed only from the n fitting labels (cv_leak). The k-selection
            rules are applied in analysis/make_exp25_figures.py.
E3  bases   The same top-k span projection with other bases, all fitted WITHOUT labels, once
            per setting, on the 'balanced' split, which shares no text with the pool that the
            fitting and probe sets are drawn from: PCA, FastICA, k-means
            centroids, sparse dictionary learning, a random over-complete frame. Every
            basis is ranked by |b_i . w| * mean|<x - mu, b_i>| (the generic score); the
            SAE decoder is run with both its own score and the generic score. Also the
            rank-1 axes of Select-and-Project: a = E_S^T w (encoder) and D_S^T w (decoder).
E4  (both)  Subspace capture against a population reference fitted on the whole pool:
            share of the class-mean difference and of the Fisher direction Sigma^-1 delta
            inside the removed span, and the residual Mahalanobis separation after the
            edit (delta2_ratio = Delta^2_after / Delta^2_before; lda_acc = Phi(Delta/2)).
"""
from __future__ import annotations

import sys
import warnings
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA, FastICA, MiniBatchDictionaryLearning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import setup  # noqa: E402
from exp24_dictionary_erasure import lin_acc, orth  # noqa: E402

from p12.erasure import fit_inlp, fit_leace  # noqa: E402
from p12.utils import LOG  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*did not converge.*")
KF = (10, 20, 35, 50, 75, 100, 150, 200, 300, 400)   # E2 fine grid
KB = (5, 10, 20, 50, 100, 200, 400)                  # E3 grid (small k for the Pareto front)
INLP_R = (1, 2, 5, 10, 20, 50)


def unit_rows(B):
    return B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-12)


def probe_dir(X, s):
    """Same probe direction as exp24.rank_atoms (standardised-space coefficients, unit norm)."""
    w = LogisticRegression(C=1.0, max_iter=3000).fit(StandardScaler().fit_transform(X), s).coef_[0]
    return w / (np.linalg.norm(w) + 1e-12)


class Ref:
    """Population reference on the whole pool, for E4 diagnostics."""

    def __init__(self, X, s, U):
        d = X.shape[1]
        self.delta = X[s == 1].mean(0) - X[s == 0].mean(0)
        Xc = np.concatenate([X[s == 1] - X[s == 1].mean(0), X[s == 0] - X[s == 0].mean(0)])
        S = Xc.T @ Xc / (len(Xc) - 2)
        self.lam = 1e-3 * np.trace(S) / d
        self.S = S
        f = np.linalg.solve(S + self.lam * np.eye(d), self.delta)
        self.dhat, self.fhat = self.delta / np.linalg.norm(self.delta), f / np.linalg.norm(f)
        self.D2 = float(self.delta @ f)
        Uc = U - U.mean(0)
        self.Ucov_tr = float((Uc ** 2).sum())
        self.Uc = Uc

    def mahal(self, A):
        """Delta^2 after the column-form linear map A (x -> A x)."""
        dr, Sr = A @ self.delta, A @ self.S @ A.T
        return float(dr @ np.linalg.solve(Sr + self.lam * np.eye(len(dr)), dr))

    def span_stats(self, Q):
        A = np.eye(Q.shape[0]) - Q @ Q.T
        D2 = self.mahal(A)
        return dict(cap_delta=float(((Q.T @ self.dhat) ** 2).sum()), cap_fisher=float(((Q.T @ self.fhat) ** 2).sum()),
                    delta2_ratio=D2 / self.D2, lda_acc=float(norm.cdf(np.sqrt(max(D2, 0)) / 2)),
                    var_removed=float(((self.Uc @ Q) ** 2).sum() / self.Ucov_tr))

    def map_stats(self, A):
        D2 = self.mahal(A)
        return dict(delta2_ratio=D2 / self.D2, lda_acc=float(norm.cdf(np.sqrt(max(D2, 0)) / 2)))


def project(X, mu, Q):
    Xc = X - mu
    return Xc - (Xc @ Q) @ Q.T + mu


def cv_leak_curve(Xf, sf, Dn, Mf, ks, seed):
    """Leakage per k estimated from the n fitting labels alone: rank atoms on one half,
    3-fold CV probe accuracy on the other half after projection; both halves swapped."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xf))
    h = len(idx) // 2
    out = np.zeros(len(ks))
    for A, B in ((idx[:h], idx[h:]), (idx[h:], idx[:h])):
        if min(np.bincount(sf[A], minlength=2).min(), np.bincount(sf[B], minlength=2).min()) < 3:
            return np.full(len(ks), np.nan)
        w = probe_dir(Xf[A], sf[A])
        order = np.argsort(-(np.abs(Dn @ w) * Mf[A].astype(np.float32).mean(0)))
        mu = Xf[A].mean(0)
        for i, k in enumerate(ks):
            Z = project(Xf[B], mu, orth(Dn[order[:k]]))
            p = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
            cv = StratifiedKFold(3, shuffle=True, random_state=seed)
            out[i] += cross_val_score(p, Z, sf[B], cv=cv).mean() / 2
    return out


def fit_bases(U, seed, d, wide=False, dl_epochs=10):
    """Unsupervised bases [m, d] (unit rows) fitted on unlabelled U only.

    wide=True adds k-means with 4096 centroids, the SAE's width. dl_epochs sets the
    passes of dictionary learning (one pass suffices on the large token pool)."""
    Uc = U - U.mean(0)
    out = {}
    t = time.time()
    out["pca"] = PCA(n_components=min(d, len(U) - 1), random_state=seed).fit(U).components_
    nica = min(256, d, len(U) - 1)
    ica = FastICA(n_components=nica, whiten="unit-variance", max_iter=400, tol=1e-3, random_state=seed).fit(U)
    out["ica"] = ica.mixing_.T                                   # columns of the mixing matrix = atoms
    km = MiniBatchKMeans(n_clusters=min(512, len(U) // 3), random_state=seed, n_init=3, batch_size=1024).fit(Uc)
    out["kmeans"] = km.cluster_centers_
    if wide:
        out["kmeans4096"] = MiniBatchKMeans(n_clusters=4096, random_state=seed, n_init=1,
                                            batch_size=4096).fit(Uc).cluster_centers_
        LOG.info("  k-means 4096 done at %.0fs", time.time() - t)
    dl = MiniBatchDictionaryLearning(n_components=1024, alpha=1.0, batch_size=256, max_iter=dl_epochs,
                                     random_state=seed)
    if not wide:
        out["dictlearn"] = dl.fit(Uc / Uc.std()).components_
    else:                                    # large token pool: stream batches, no full copies
        mu, sd = U.mean(0), float(Uc.std())
        order = np.random.default_rng(seed).permutation(len(U))
        for ep in range(dl_epochs):
            for i in range(0, len(order), 4096):
                dl.partial_fit((U[order[i:i + 4096]] - mu) / sd)
        out["dictlearn"] = dl.components_
    out["randframe"] = np.random.default_rng(seed).normal(size=(4096, d))
    LOG.info("  bases fitted in %.0fs", time.time() - t)
    return {k: unit_rows(v.astype(np.float64)) for k, v in out.items()}


def generic_score(B, w, Uc):
    return np.abs(B @ w) * np.abs(Uc @ B.T).mean(0)


def main():
    cfg, _, args = setup("exp25_atom_analysis", extra_args=[
        (("--reps",), dict(type=int, default=10)),
        (("--n-probe",), dict(type=int, default=None)),
        (("--n-grid",), dict(type=int, nargs="*", default=None)),
        (("--skip",), dict(nargs="*", default=[])),
        (("--quick",), dict(action="store_true")),
        (("--tag-suffix",), dict(default="")),
        (("--out-dir",), dict(default=None)),
        (("--basis-data",), dict(choices=["balanced", "tokens"], default="balanced",
                                 help="fit the unsupervised bases on the balanced split (default) "
                                      "or on the token-level pool the SAE was trained on"))])
    tag = f"{cfg.data['dataset']}_{cfg.model['name'].split('/')[-1]}{args.tag_suffix}"
    d = np.load(ROOT / "data" / "exp23" / f"{tag}_L{cfg.model['layer']}.npz")
    out = Path(args.out_dir) if args.out_dir else ROOT / "results" / "exp25"
    out.mkdir(parents=True, exist_ok=True)
    seeds = sorted(int(k[1:]) for k in d.files if k.startswith("D") and k[1:].isdigit())
    X, s, y = d["pool_X"].astype(np.float64), d["pool_s"].astype(int), d["pool_y"].astype(int)
    N, dim = X.shape
    n_probe = args.n_probe or (750 if N < 8000 else 2000)
    nmax = N - 2 * n_probe
    grid = args.n_grid or sorted({50, 250, min(1000, nmax) if N >= 8000 else nmax})
    reps = 2 if args.quick else args.reps
    if args.quick:
        grid = grid[:1]

    enc = {j: d[f"E{j}"].astype(np.float64) for j in seeds if f"E{j}" in d.files}
    if not enc:
        from p12.sae import get_sae_for_run, sae_path
        for j in seeds:
            if sae_path(cfg, seed=j).exists():
                enc[j] = get_sae_for_run(cfg, seed=j).W_enc.astype(np.float64)
    LOG.info("%s: pool %d, probe sets %d, n grid %s, reps %d, encoders %s", tag, N, n_probe, grid, reps, sorted(enc))

    # Unsupervised bases: fitted once, without labels, on a split disjoint from the pool.
    Ub = d["balanced_X"].astype(np.float64)
    if "bases" in args.skip:
        bases = {}
    elif args.basis_data == "tokens":
        from p12.activations import token_cache_path
        from p12.sae import training_corpus_rho
        tp = token_cache_path(cfg, cfg.model["layer"], training_corpus_rho(cfg))
        T = np.load(tp).astype(np.float32)
        if len(T) > cfg.sae["train_tokens"]:            # same subsample rule as SAE training
            T = T[np.random.default_rng(0).choice(len(T), cfg.sae["train_tokens"], False)]
        LOG.info("fitting bases on the SAE's token pool %s: %d vectors", tp.name, len(T))
        bases = fit_bases(T, 0, dim, wide=True, dl_epochs=1)
        del T
    else:
        bases = fit_bases(Ub, 0, dim)
    Ubc = Ub - Ub.mean(0)
    rows_k, rows_b = [], []
    for rep in range(reps):
        t0 = time.time()
        rng = np.random.default_rng(rep)                   # identical splits to exp24
        idx = rng.permutation(N)
        tr, te, rest = idx[:n_probe], idx[n_probe:2 * n_probe], idx[2 * n_probe:]
        j = seeds[rep % len(seeds)]
        D = d[f"D{j}"].astype(np.float64)
        Dn = unit_rows(D)
        E = unit_rows(enc[j]) if j in enc else None
        M = d[f"pool_M{j}"]
        U = X[rest] if len(rest) <= 5000 else X[rest[np.random.default_rng(500 + rep).choice(len(rest), 5000, False)]]
        ref = Ref(X, s, U)

        def score(Z, **kw):
            return dict(leak=lin_acc(Z[tr], s[tr], Z[te], s[te]), retain=lin_acc(Z[tr], y[tr], Z[te], y[te]), **kw)

        for n in grid:
            fi = rest[:n]
            Xf, sf, Mf = X[fi], s[fi], M[fi]
            mu = Xf.mean(0)
            w = probe_dir(Xf, sf)
            sae_order = np.argsort(-(np.abs(Dn @ w) * Mf.astype(np.float32).mean(0)))
            base = dict(n=n, rep=rep, sae_seed=j)
            none = score(X)

            # ------------------------------------------------------------ E2: k grid, Pareto
            if "kgrid" not in args.skip:
                rows_k.append(dict(base, method="none", k=0, **none, delta2_ratio=1.0,
                                   lda_acc=float(norm.cdf(np.sqrt(ref.D2) / 2))))
                le = fit_leace(Xf, sf)
                rows_k.append(dict(base, method="leace", k=1, **score(le(X).astype(np.float64)),
                                   **ref.map_stats(le.P.T.astype(np.float64))))
                for r in INLP_R:
                    er = fit_inlp(Xf, sf, n_iters=r, seed=rep)
                    rows_k.append(dict(base, method="inlp", k=er.rank_removed, **score(er(X).astype(np.float64)),
                                       **ref.map_stats(er.P.T.astype(np.float64))))
                cvl = cv_leak_curve(Xf, sf, Dn, Mf, KF, 700 + rep)
                rr = np.random.default_rng(1000 + rep)
                for i, k in enumerate(KF):
                    if k >= dim:
                        continue
                    Q = orth(Dn[sae_order[:k]])
                    Za = project(X, mu, Q)
                    st = ref.span_stats(Q)
                    rows_k.append(dict(base, method="atomspan", k=k, **score(Za), **st,
                                       capture_w=float(((Q.T @ w) ** 2).sum()), cv_leak=cvl[i]))
                    le2 = fit_leace(Za[fi], sf)
                    A = le2.P.T.astype(np.float64) @ (np.eye(dim) - Q @ Q.T)
                    rows_k.append(dict(base, method="hybrid", k=k, **score(le2(Za).astype(np.float64)),
                                       **ref.map_stats(A)))
                    if E is not None:
                        Qe = orth(E[sae_order[:k]])
                        rows_k.append(dict(base, method="encspan", k=k, **score(project(X, mu, Qe)),
                                           **ref.span_stats(Qe)))
                    Qr = orth(rr.normal(size=(k, dim)))
                    rows_k.append(dict(base, method="randspan", k=k, **score(project(X, mu, Qr)),
                                       **ref.span_stats(Qr)))

            # ------------------------------------------------------------ E3: other bases
            if "bases" not in args.skip:
                cands = {"sae_dec": (Dn, sae_order), "sae_dec_generic": (Dn, np.argsort(-generic_score(Dn, w, Ubc)))}
                if E is not None:
                    cands["sae_enc"] = (E, sae_order)
                for b, B in bases.items():
                    cands[b] = (B, np.argsort(-generic_score(B, w, Ubc)))
                for b, (B, order) in cands.items():
                    for k in KB:
                        if k >= min(dim, len(B)):
                            continue
                        Q = orth(B[order[:k]])
                        rows_b.append(dict(base, basis=b, kind="span", k=k, **score(project(X, mu, Q)),
                                           **ref.span_stats(Q), capture_w=float(((Q.T @ w) ** 2).sum())))
                # Select-and-Project rank-1 axes, S = top-k by the SAE rule, weights = probe on latents
                for k in KB:
                    S = sae_order[:k]
                    Ms = StandardScaler().fit_transform(Mf[:, S].astype(np.float64))
                    try:
                        a_w = LogisticRegression(C=1.0, max_iter=3000).fit(Ms, sf).coef_[0]
                    except ValueError:
                        continue
                    for b, B in (("sp_axis_enc", E), ("sp_axis_dec", Dn)):
                        if B is None:
                            continue
                        a = B[S].T @ a_w
                        Q = (a / np.linalg.norm(a))[:, None]
                        rows_b.append(dict(base, basis=b, kind="axis", k=k, **score(project(X, mu, Q)),
                                           **ref.span_stats(Q), capture_w=float(((Q.T @ w) ** 2).sum())))
        if rows_k:
            pd.DataFrame(rows_k).to_csv(out / f"{tag}_kgrid.csv", index=False)
        if rows_b:
            pd.DataFrame(rows_b).to_csv(out / f"{tag}_bases.csv", index=False)
        LOG.info("rep %d done in %.0fs", rep, time.time() - t0)
    LOG.info("wrote %s/%s_*.csv", out, tag)


if __name__ == "__main__":
    main()
