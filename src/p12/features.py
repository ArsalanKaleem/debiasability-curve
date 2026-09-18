"""Latent scoring and selection.

Selection methods (configurable, all returning scores over latents):

  spurious_probe_attr : |w_S . d_i| * E[|z_i|], where w_S is a probe for the
                        SPURIOUS attribute trained on balanced data. This is the
                        spurious-feature-informed variant used by SAEBench's SCR,
                        and the default here.
  biased_probe_attr   : same but with the biased target probe - closer to the
                        original SHIFT pipeline, where a human then filters.
  mi_spurious         : rank by mutual information with s (no probe involved).
  random              : matched-count control.

`attribution` is a linear approximation to the effect of removing the latent's
contribution from the representation, which is exactly the edit we later apply,
so selection and intervention use the same object.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .probes import Probe, fit_probe
from .sae import SAE


def latent_stats(sae: SAE, X: np.ndarray, chunk: int = 4096) -> Dict[str, np.ndarray]:
    """Activation frequency and mean magnitude per latent, computed in chunks."""
    n_features = sae.W_dec.shape[1]
    fired = np.zeros(n_features, dtype=np.float64)
    total = np.zeros(n_features, dtype=np.float64)
    for start in range(0, len(X), chunk):
        z = sae.encode(X[start:start + chunk])
        fired += (z > 0).sum(axis=0)
        total += z.sum(axis=0)
    n = max(len(X), 1)
    return {"rate": fired / n, "mean_act": total / n,
            "mean_act_when_on": total / np.maximum(fired, 1)}


def attribution(probe: Probe, sae: SAE, mean_act: Optional[np.ndarray] = None,
                use_mean_act: bool = True) -> np.ndarray:
    """|w . d_i| (optionally scaled by the latent's mean activation)."""
    w = probe.w
    proj = np.abs(w @ sae.W_dec)          # [F]
    if use_mean_act and mean_act is not None:
        proj = proj * np.abs(mean_act)
    return proj


def mi_scores(z: np.ndarray, labels: np.ndarray, n_bins: int = 8) -> np.ndarray:
    from .entanglement import mutual_information_columns

    return mutual_information_columns(z, labels, n_bins=n_bins)


def score_latents(cfg, sae: SAE, X_biased: np.ndarray, y_biased: np.ndarray,
                  X_balanced: np.ndarray, s_balanced: np.ndarray,
                  y_balanced: Optional[np.ndarray] = None,
                  method: Optional[str] = None, seed: int = 0) -> np.ndarray:
    """Return a score per latent; higher means 'more likely to be ablated'."""
    method = method or cfg.selection["method"]
    stats = latent_stats(sae, X_balanced)
    use_mean = cfg.selection.get("attr_use_mean_act", True)

    if method == "spurious_probe_attr":
        probe = fit_probe(X_balanced, s_balanced, cfg=cfg, seed=seed)
        return attribution(probe, sae, stats["mean_act"], use_mean)
    if method == "biased_probe_attr":
        probe = fit_probe(X_biased, y_biased, cfg=cfg, seed=seed)
        return attribution(probe, sae, stats["mean_act"], use_mean)
    if method == "mi_spurious":
        z = sae.encode(X_balanced)
        return mi_scores(z, s_balanced, cfg.entanglement["n_bins"])
    if method == "random":
        rng = np.random.default_rng(seed)
        return rng.random(sae.W_dec.shape[1])
    raise ValueError(f"unknown selection method {method}")


def select_top_k(scores: np.ndarray, k: int,
                 eligible: Optional[np.ndarray] = None) -> np.ndarray:
    """Indices of the k highest-scoring latents, optionally restricted."""
    scores = np.asarray(scores, dtype=np.float64).copy()
    if eligible is not None:
        scores[~eligible] = -np.inf
    k = int(min(k, np.isfinite(scores).sum()))
    if k <= 0:
        return np.array([], dtype=int)
    return np.argsort(-scores)[:k]


def selection_overlap(a: Sequence[int], b: Sequence[int]) -> float:
    """Jaccard overlap between two selected latent sets (C4)."""
    sa, sb = set(int(i) for i in a), set(int(i) for i in b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def matched_neurons(probe: Probe, k: int) -> np.ndarray:
    """Top-k raw dimensions by |probe weight| - the neuron-ablation control."""
    return np.argsort(-np.abs(probe.w))[:k]
