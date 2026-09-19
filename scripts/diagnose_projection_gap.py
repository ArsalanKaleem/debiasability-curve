"""Diagnose an internal inconsistency between exp20 and exp21.

exp20 reports that the top-200 atom span captures 0.990 of the mean-difference
direction, and that projecting that span out leaves leakage at 0.807.
exp21 reports that removing 0.99 of the same direction leaves leakage at 0.388,
and removing it entirely leaves 0.373.

Removing a 200-dimensional subspace that contains 99% of the direction cannot
leave MORE of the concept than removing the single direction. One of the two
measurements is wrong, and this script finds out which by computing both on the
same representation, in the same process, with the same probe.

Checks, in order:
  1. is the direction really 99% inside the span?          (||Q^T w||)
  2. how much of w survives each edit?                     (||w_edit||)
  3. leakage under each edit, same probe, same split
  4. leakage without standardisation, in float64          (numerical control)
  5. leakage after dropping near-zero-variance dimensions (rank control)

Run:
    python scripts/diagnose_projection_gap.py --set "data.dataset=biasbios" --set "data.rho=1.0"
"""
import argparse

import _path  # noqa: F401
import numpy as np
from p12.config import add_config_args, config_from_args
from p12.evaluate import prepare
from p12.features import select_top_k
from p12.geometry import alignment, concept_directions, unit
from p12.sae import get_sae_for_run
from p12.utils import LOG, setup_logging
from sklearn.linear_model import LogisticRegression


def leak(X, s, seed=0, standardize=True, drop_degenerate=False):
    X = np.asarray(X, dtype=np.float64)
    if drop_degenerate:
        keep = X.var(axis=0) > 1e-10 * max(X.var(axis=0).max(), 1e-30)
        X = X[:, keep]
    if standardize:
        mu, sd = X.mean(0), X.std(0)
        X = (X - mu) / np.where(sd > 1e-12, sd, 1.0)
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = len(X) // 2
    m = LogisticRegression(max_iter=2000).fit(X[idx[:cut]], s[idx[:cut]])
    return float(m.score(X[idx[cut:]], s[idx[cut:]]))


def main():
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--k", type=int, default=200)
    args = parser.parse_args()
    cfg = config_from_args(args)
    setup_logging("diagnose_projection_gap")

    reps, labels, _ = prepare(cfg, cfg.data["rho"])
    sae = get_sae_for_run(cfg)
    D = sae.W_dec
    X = np.asarray(reps["balanced"], dtype=np.float64)
    s = np.asarray(labels["balanced"]["s"]).astype(int)

    w = unit(concept_directions(reps, labels, cfg)["meandiff"])
    atoms = np.argsort(-alignment(w, D))[:args.k]
    Q, _ = np.linalg.qr(np.asarray(D[:, atoms], dtype=np.float64))

    captured = float(np.linalg.norm(Q.T @ w))
    LOG.info("1. span captures %.4f of the direction (k=%d)", captured, args.k)

    X_proj = X - (X @ Q) @ Q.T
    X_dir = X - np.outer(X @ w, w)

    # how much of w survives each edit, as seen by the data
    def surviving(Xe):
        return float(np.std(Xe @ w) / (np.std(X @ w) + 1e-12))
    LOG.info("2. component along w surviving:  span-projection %.4f | direction-removal %.4f",
             surviving(X_proj), surviving(X_dir))

    LOG.info("3. leakage (standardised):       span %.3f | direction %.3f | none %.3f",
             leak(X_proj, s), leak(X_dir, s), leak(X, s))
    LOG.info("4. leakage (no standardisation): span %.3f | direction %.3f",
             leak(X_proj, s, standardize=False), leak(X_dir, s, standardize=False))
    LOG.info("5. leakage (degenerate dims dropped): span %.3f | direction %.3f",
             leak(X_proj, s, drop_degenerate=True), leak(X_dir, s, drop_degenerate=True))

    LOG.info("   rank of projected representation: %d of %d",
             int(np.linalg.matrix_rank(X_proj, tol=1e-8)), X.shape[1])
    LOG.info("If (2) shows the span leaves the direction intact despite (1) being ~1,")
    LOG.info("the alignment measure and the projection disagree and (1) is the bug.")
    LOG.info("If (2) agrees but (3) does not, the leakage probe is at fault.")


if __name__ == "__main__":
    main()
