"""Classical concept-erasure baselines (experiment E13).

These are the methods a reviewer will ask about. If linear erasure matches SAE
trimming at every rho, the SAE is adding nothing here, and that is a finding
worth reporting plainly.

  meandiff : project out the single direction mu_1 - mu_0 (the cheapest baseline)
  inlp     : iterated nullspace projection - fit a probe for S, project out its
             direction, repeat (Ravfogel et al., ACL 2020)
  leace    : closed-form least-squares concept erasure (Belrose et al., NeurIPS
             2023). Guarantees that no linear probe can recover S, with the
             minimum possible change to the representation.

All fit on BALANCED data (so the eraser targets S, not S-correlated-with-Y) and
then apply to every split.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from .probes import fit_probe


@dataclass
class LinearEraser:
    """x_edit = (x - mu) @ P + mu

    CONVENTION: `P` is the ROW-vector application matrix, i.e. the transpose of
    the usual column-vector projector. Orthogonal projectors (mean-difference,
    INLP) are symmetric so the distinction is invisible there - but LEACE's
    eraser is NOT symmetric, and applying it on the wrong side erases the wrong
    subspace while still looking like a valid linear map. That bug left the
    concept fully decodable (leakage 1.000) while the cruder mean-difference
    baseline erased it to chance, which is what exposed it.
    """
    P: np.ndarray
    mu: np.ndarray
    name: str = "eraser"
    rank_removed: int = 0

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        return ((X - self.mu) @ self.P + self.mu).astype(np.float32)

    def apply_all(self, reps: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        return {k: self(v) for k, v in reps.items()}


def _project_out(directions: np.ndarray, d: int) -> np.ndarray:
    """Orthogonal projector onto the complement of span(directions) [k, d]."""
    if directions.size == 0:
        return np.eye(d, dtype=np.float32)
    Q, _ = np.linalg.qr(directions.T)          # [d, k] orthonormal basis
    return (np.eye(d, dtype=np.float32) - Q @ Q.T).astype(np.float32)


def fit_meandiff(X: np.ndarray, s: np.ndarray) -> LinearEraser:
    X = np.asarray(X, dtype=np.float32)
    s = np.asarray(s).astype(int)
    direction = X[s == 1].mean(axis=0) - X[s == 0].mean(axis=0)
    direction = direction / (np.linalg.norm(direction) + 1e-12)
    P = _project_out(direction[None, :], X.shape[1])
    return LinearEraser(P=P, mu=X.mean(axis=0), name="meandiff", rank_removed=1)


def fit_inlp(X: np.ndarray, s: np.ndarray, n_iters: int = 10, cfg=None,
             seed: int = 0) -> LinearEraser:
    X = np.asarray(X, dtype=np.float32)
    s = np.asarray(s).astype(int)
    mu = X.mean(axis=0)
    work = X - mu
    directions = []
    for i in range(n_iters):
        probe = fit_probe(work, s, cfg=cfg, seed=seed + i)
        w = probe.w
        norm = np.linalg.norm(w)
        if norm < 1e-8:
            break
        w = w / norm
        directions.append(w)
        P = _project_out(np.stack(directions), X.shape[1])
        work = (X - mu) @ P
    P = _project_out(np.stack(directions), X.shape[1]) if directions else np.eye(X.shape[1], dtype=np.float32)
    return LinearEraser(P=P, mu=mu, name="inlp", rank_removed=len(directions))


def fit_leace(X: np.ndarray, s: np.ndarray, shrinkage: float = 1e-2,
              rank_tol: float = 1e-6) -> LinearEraser:
    """Least-squares concept erasure, one-hot concept, closed form.

    Whiten, project out the whitened cross-covariance direction, unwhiten:
        W  = Sigma_xx^{-1/2}
        P  = I - W^+ Proj_{span(W Sigma_xz)} W
    With binary S the erased subspace has rank 1.
    """
    X = np.asarray(X, dtype=np.float64)
    s = np.asarray(s).astype(float)
    mu = X.mean(axis=0)
    Xc = X - mu
    zc = (s - s.mean())[:, None]

    n, d = Xc.shape
    # Ledoit-Wolf style shrinkage toward a scaled identity. With d = 512 and
    # n ~ 2000 the sample covariance is badly conditioned (and rank-deficient
    # when n < d): its smallest eigenvalues are noise, and inverting them makes
    # the whitening transform explode. The first version of this used shrinkage
    # 1e-6, which produced an eraser that left the concept fully decodable -
    # worse than a one-line mean-difference projection, which is impossible for
    # a correct LEACE. Shrink toward the average eigenvalue instead, and drop
    # directions below rank_tol entirely.
    cov = (Xc.T @ Xc) / max(n - 1, 1)
    mu_eig = float(np.trace(cov) / d)
    cov = (1 - shrinkage) * cov + shrinkage * mu_eig * np.eye(d)

    evals, evecs = np.linalg.eigh(cov)
    keep = evals > rank_tol * float(evals.max())
    evals, evecs = evals[keep], evecs[:, keep]
    W = evecs @ np.diag(evals ** -0.5) @ evecs.T          # Sigma^{-1/2} (pseudo)
    W_inv = evecs @ np.diag(evals ** 0.5) @ evecs.T       # Sigma^{+1/2}

    sigma_xz = (Xc.T @ zc) / max(n - 1, 1)                # [d, 1]
    u = W @ sigma_xz                                      # whitened direction
    norm = np.linalg.norm(u)
    if norm < 1e-12:
        return LinearEraser(P=np.eye(d, dtype=np.float32), mu=mu.astype(np.float32),
                            name="leace", rank_removed=0)
    u = u / norm
    P_white = np.eye(d) - u @ u.T
    P_col = W_inv @ P_white @ W                  # column-vector projector
    P = P_col.T.astype(np.float32)               # stored for row application

    # Verify the guarantee numerically, applying the eraser EXACTLY as __call__
    # does. Trusting the algebra is how the transpose bug survived.
    residual = float(np.abs(((Xc @ P).T @ zc) / max(n - 1, 1)).max())
    scale = float(np.abs((Xc.T @ zc) / max(n - 1, 1)).max()) + 1e-12
    if residual / scale > 1e-3:
        import warnings
        warnings.warn(f"LEACE left {residual / scale:.1%} of the cross-covariance; "
                      "the concept may still be linearly decodable")
    return LinearEraser(P=P, mu=mu.astype(np.float32), name="leace", rank_removed=1)


def fit_eraser(kind: str, X: np.ndarray, s: np.ndarray, cfg=None,
               seed: int = 0, n_iters: int = 10) -> Optional[LinearEraser]:
    kind = kind.lower()
    if kind in ("none", "", None):
        return None
    if kind == "meandiff":
        return fit_meandiff(X, s)
    if kind == "inlp":
        return fit_inlp(X, s, n_iters=n_iters, cfg=cfg, seed=seed)
    if kind == "leace":
        return fit_leace(X, s)
    raise ValueError(f"unknown eraser {kind}")
