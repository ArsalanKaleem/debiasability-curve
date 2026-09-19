"""Geometry of a concept direction inside the SAE dictionary.

Motivation
----------
Linear erasure removes the spurious concept with a SINGLE direction. SAE feature
trimming, deleting hundreds of latents, does not. Those two facts are only
compatible if the concept direction is *not* a sparse combination of decoder
columns: if it were, deleting the handful of latents that span it would be
equivalent to the rank-1 projection.

This module measures that directly. Given a concept direction w (unit norm) and
a dictionary D (d x F, unit-norm columns), it asks:

    how many dictionary atoms are needed to reconstruct w, and how well do the
    top-k atoms - the ones SHIFT would delete - actually span it?

The answer is a property of the dictionary and the concept alone. It requires no
intervention, no probe retraining, and no accuracy measurement, so it gives an
*a priori* bound on how well any top-k latent ablation could possibly work.

Quantities
----------
alignment spectrum   |w . d_i| for every atom, sorted. The dictionary's view of
                     the concept.
k-term residual      min_a ||w - D_S a|| over the top-k atoms S (least squares,
                     not greedy): the fraction of the concept direction that
                     survives deleting those k latents. 1.0 = untouched,
                     0.0 = fully spanned.
atoms_for(tau)       smallest k whose least-squares span captures a fraction tau
                     of the direction. The headline number: "the gender
                     direction needs N of 4096 atoms to be represented".
participation ratio  (sum c_i^2)^2 / sum c_i^4, an effective count of how many
                     atoms carry the concept. Low = localised, high = smeared.
random baseline      the same statistics for random unit directions, because an
                     overcomplete dictionary spans everything to some degree and
                     the concept must be compared against that floor.

Interpretation
--------------
If the k-term residual at the feature budgets used in the literature (k <= 200)
stays near 1.0 while a rank-1 projection removes the concept entirely, then
trimming cannot work at those budgets for geometric reasons - independently of
which latents are selected, how the SAE was trained, or how the probe is refit.
That is a stronger statement than any accuracy comparison.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).ravel()
    return v / (np.linalg.norm(v) + 1e-12)


def alignment(w: np.ndarray, D: np.ndarray) -> np.ndarray:
    """|w . d_i| for every dictionary atom. D is [d, F] with unit-norm columns."""
    w = unit(w)
    Dn = D / (np.linalg.norm(D, axis=0, keepdims=True) + 1e-12)
    return np.abs(w @ Dn)


def k_term_residual(w: np.ndarray, D: np.ndarray, k: int,
                    order: Optional[np.ndarray] = None) -> float:
    """Fraction of w that survives least-squares projection onto the top-k atoms.

    Returns ||w - P_S w|| / ||w||, where P_S projects onto span(D_S). This is the
    best case for trimming: it credits the intervention with the full subspace
    spanned by the selected atoms, which is more than zero-ablation actually
    removes (ablation subtracts activation-weighted contributions, not the whole
    subspace). So the numbers here are an OPTIMISTIC bound on any top-k method.
    """
    w = unit(w)
    if k <= 0:
        return 1.0
    order = np.argsort(-alignment(w, D)) if order is None else order
    S = order[:min(k, D.shape[1])]
    A = D[:, S]
    # Least-squares projection onto span(A); lstsq handles rank deficiency.
    coef, *_ = np.linalg.lstsq(A, w, rcond=None)
    residual = w - A @ coef
    return float(np.linalg.norm(residual))


def atoms_for(w: np.ndarray, D: np.ndarray, tau: float = 0.9,
              k_max: Optional[int] = None, tol: int = 1) -> int:
    """Smallest k whose top-k span captures a fraction tau of the direction.

    Binary search on k, since the residual is monotone non-increasing in k.
    Returns -1 if even the full dictionary cannot reach tau (should not happen
    for an overcomplete dictionary, but is reported rather than hidden).
    """
    F = D.shape[1]
    k_max = F if k_max is None else min(k_max, F)
    order = np.argsort(-alignment(w, D))
    target = np.sqrt(max(1.0 - tau ** 2, 0.0))   # residual norm at capture tau

    if k_term_residual(w, D, k_max, order) > target:
        return -1
    lo, hi = 0, k_max   # lo=0 so a concept that IS a single atom reports 1
    while hi - lo > tol:
        mid = (lo + hi) // 2
        if k_term_residual(w, D, mid, order) <= target:
            hi = mid
        else:
            lo = mid
    return int(hi)


def participation_ratio(w: np.ndarray, D: np.ndarray) -> float:
    """Effective number of atoms carrying the concept.

    1 means the concept is one atom; F means it is spread evenly over the whole
    dictionary. Scale-free, so it is comparable across dictionary widths.
    """
    c = alignment(w, D) ** 2
    denom = float((c ** 2).sum())
    return float((c.sum() ** 2) / denom) if denom > 0 else float("nan")


def random_direction_baseline(D: np.ndarray, k_grid: Sequence[int],
                              n_draws: int = 20, seed: int = 0) -> Dict[str, np.ndarray]:
    """The same statistics for random unit directions.

    An overcomplete dictionary partially spans every direction, so a concept that
    needs 300 atoms is only interesting if a random direction needs a comparable
    or larger number. This is the null the concept must beat.
    """
    rng = np.random.default_rng(seed)
    d = D.shape[0]
    residuals = np.zeros((n_draws, len(k_grid)))
    prs, maxcos = np.zeros(n_draws), np.zeros(n_draws)
    for i in range(n_draws):
        w = unit(rng.normal(size=d))
        order = np.argsort(-alignment(w, D))
        for j, k in enumerate(k_grid):
            residuals[i, j] = k_term_residual(w, D, k, order)
        prs[i] = participation_ratio(w, D)
        maxcos[i] = alignment(w, D).max()
    return {"residual_mean": residuals.mean(axis=0),
            "residual_std": residuals.std(axis=0),
            "participation_ratio": float(prs.mean()),
            "max_alignment": float(maxcos.mean())}


def concept_geometry(w: np.ndarray, D: np.ndarray, k_grid: Sequence[int],
                     name: str = "concept", n_random: int = 20,
                     seed: int = 0) -> Dict[str, float]:
    """Full geometric profile of one concept direction in one dictionary."""
    w = unit(w)
    cos = alignment(w, D)
    order = np.argsort(-cos)
    null = random_direction_baseline(D, k_grid, n_random, seed)

    out: Dict[str, float] = {
        f"{name}_max_alignment": float(cos.max()),
        f"{name}_mean_alignment": float(cos.mean()),
        f"{name}_participation_ratio": participation_ratio(w, D),
        f"{name}_atoms_for_50": float(atoms_for(w, D, 0.5)),
        f"{name}_atoms_for_90": float(atoms_for(w, D, 0.9)),
        f"{name}_atoms_for_99": float(atoms_for(w, D, 0.99)),
        f"{name}_null_max_alignment": null["max_alignment"],
        f"{name}_null_participation_ratio": null["participation_ratio"],
    }
    for j, k in enumerate(k_grid):
        res = k_term_residual(w, D, k, order)
        out[f"{name}_residual_k{k}"] = res
        out[f"{name}_captured_k{k}"] = float(np.sqrt(max(1.0 - res ** 2, 0.0)))
        out[f"{name}_null_residual_k{k}"] = float(null["residual_mean"][j])
    return out


def fisher_direction(X: np.ndarray, s: np.ndarray, shrinkage: float = 1e-2) -> np.ndarray:
    """Sigma^{-1} (mu_1 - mu_0): the direction a linear probe actually uses.

    A probe's weight vector is not the mean difference; it is the mean
    difference corrected by the inverse covariance. The two differ substantially
    in anisotropic activation space (measured cosine ~0.25 here), so "the
    concept direction" is ambiguous and the choice matters for every geometric
    statement.

    Shrinkage toward the mean eigenvalue, for the same conditioning reason as in
    erasure.fit_leace: d = 512 estimated from a few thousand rows.
    """
    X = np.asarray(X, dtype=np.float64)
    s = np.asarray(s).astype(int)
    delta = X[s == 1].mean(axis=0) - X[s == 0].mean(axis=0)
    Xc = X - X.mean(axis=0)
    cov = (Xc.T @ Xc) / max(len(X) - 1, 1)
    mu_eig = float(np.trace(cov) / cov.shape[0])
    cov = (1 - shrinkage) * cov + shrinkage * mu_eig * np.eye(cov.shape[0])
    return unit(np.linalg.solve(cov, delta))


def concept_directions(reps: Dict[str, np.ndarray],
                       labels: Dict[str, Dict[str, np.ndarray]],
                       cfg=None, seed: int = 0,
                       split: str = "balanced") -> Dict[str, np.ndarray]:
    """The concept directions worth profiling, all estimated on balanced data.

    meandiff : mu(s=1) - mu(s=0), the direction the rank-1 baseline removes
    probe    : the spurious probe's weight vector
    leace    : the direction LEACE whitens away (whitened cross-covariance)
    target   : the TARGET direction, as a control - trimming should not need to
               destroy it, and its geometry says whether the dictionary treats
               the two concepts differently
    """
    from .probes import fit_probe

    X = np.asarray(reps[split], dtype=np.float64)
    s = np.asarray(labels[split]["s"]).astype(int)
    y = np.asarray(labels[split]["y"]).astype(int)

    out = {"meandiff": unit(X[s == 1].mean(axis=0) - X[s == 0].mean(axis=0)),
           "probe": unit(fit_probe(X, s, cfg=cfg, seed=seed).w),
           "target_meandiff": unit(X[y == 1].mean(axis=0) - X[y == 0].mean(axis=0))}

    # RETRACTED: an earlier version took the top singular vector of (I - P) from
    # the LEACE eraser and called it "the LEACE direction". LEACE's projector is
    # OBLIQUE - the direction it removes along is not the direction it kills - so
    # that vector erased nothing when removed (leakage 0.987 vs 0.375 for the
    # eraser itself), and any geometry measured on it was meaningless.
    #
    # The defensible object is the Fisher/LDA direction Sigma^{-1} (mu_1 - mu_0),
    # which is what a linear probe's weight vector is proportional to.
    out["fisher"] = fisher_direction(X, s)
    out["target_fisher"] = fisher_direction(X, y)
    return out
