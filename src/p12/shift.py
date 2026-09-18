"""The two interventions under study.

`vanilla_shift`  - score latents, take the top k, zero-ablate them. This is the
                   SHIFT / SCR pipeline as described by Marks et al. and
                   automated by Karvonen et al.

`entanglement_aware_trim` - identical selection, but each selected latent is
                   deleted, attenuated, or spared according to E(f). Two
                   hyperparameters (tau, alpha), tuned on validation only.

Both return a `TrimResult` with the selected latents and everything needed to
report the intervention, so experiments never re-implement the pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .entanglement import feature_table, set_purity
from .features import score_latents, select_top_k
from .interventions import apply_intervention, build_alphas
from .sae import SAE


@dataclass
class TrimResult:
    latents: np.ndarray
    scores: np.ndarray
    alphas: np.ndarray
    reps_edit: Dict[str, np.ndarray]
    info: Dict[str, float] = field(default_factory=dict)
    feature_df: Optional[pd.DataFrame] = None


def compute_feature_table(sae: SAE, reps: Dict[str, np.ndarray],
                          labels: Dict[str, Dict[str, np.ndarray]], cfg,
                          split: str = "balanced") -> pd.DataFrame:
    """Per-latent statistics, always estimated on balanced data."""
    if cfg.entanglement["balanced_only"] and split != "balanced":
        raise ValueError("entanglement must be estimated on balanced data "
                         "(set entanglement.balanced_only=false to override)")
    z = sae.encode(reps[split])
    return feature_table(z, labels[split]["y"], labels[split]["s"], cfg)


def rank_latents(sae: SAE, reps: Dict[str, np.ndarray],
                 labels: Dict[str, Dict[str, np.ndarray]], cfg,
                 method: Optional[str] = None, seed: int = 0) -> np.ndarray:
    return score_latents(
        cfg, sae,
        X_biased=reps["train"], y_biased=labels["train"]["y"],
        X_balanced=reps["balanced"], s_balanced=labels["balanced"]["s"],
        y_balanced=labels["balanced"]["y"], method=method, seed=seed,
    )


def vanilla_shift(sae: SAE, reps: Dict[str, np.ndarray],
                  labels: Dict[str, Dict[str, np.ndarray]], cfg, k: int,
                  scores: Optional[np.ndarray] = None,
                  feature_df: Optional[pd.DataFrame] = None,
                  seed: int = 0) -> TrimResult:
    scores = rank_latents(sae, reps, labels, cfg, seed=seed) if scores is None else scores
    latents = select_top_k(scores, k)
    alphas = np.ones(len(latents), dtype=np.float32)
    reps_edit = apply_intervention(reps, sae, latents, cfg, alphas=alphas, mode="ablate")
    info = {"k": float(len(latents)), "method": "shift"}
    if feature_df is not None:
        info.update(set_purity(feature_df, latents))
    return TrimResult(latents=latents, scores=scores, alphas=alphas,
                      reps_edit=reps_edit, info=info, feature_df=feature_df)


def entanglement_aware_trim(sae: SAE, reps: Dict[str, np.ndarray],
                            labels: Dict[str, Dict[str, np.ndarray]], cfg, k: int,
                            scores: Optional[np.ndarray] = None,
                            feature_df: Optional[pd.DataFrame] = None,
                            seed: int = 0) -> TrimResult:
    """Same candidates as SHIFT, graded removal.

    Positioning (be honest in the paper): the idea of sparing task-relevant
    structure rather than deleting a whole concept direction also appears in
    GRASP (fine-tuning gradients), SEM and Select-and-Project (vision-language).
    The contribution here is the measurement of when it matters, not the idea.
    """
    scores = rank_latents(sae, reps, labels, cfg, seed=seed) if scores is None else scores
    if feature_df is None:
        feature_df = compute_feature_table(sae, reps, labels, cfg)
    latents = select_top_k(scores, k)
    alphas = build_alphas(feature_df, latents, cfg)
    reps_edit = apply_intervention(reps, sae, latents, cfg, alphas=alphas, mode="attenuate")
    info = {"k": float(len(latents)), "method": "eat",
            "n_deleted": float((alphas >= 0.999).sum()),
            "n_attenuated": float(((alphas > 0) & (alphas < 0.999)).sum()),
            "n_spared": float((alphas <= 0).sum()),
            "effective_k": float(alphas.sum())}
    info.update(set_purity(feature_df, latents))
    return TrimResult(latents=latents, scores=scores, alphas=alphas,
                      reps_edit=reps_edit, info=info, feature_df=feature_df)


def random_trim(sae: SAE, reps: Dict[str, np.ndarray], cfg, k: int,
                seed: int = 0) -> TrimResult:
    """Matched-count random ablation (the primary negative control)."""
    rng = np.random.default_rng(seed)
    latents = rng.choice(sae.W_dec.shape[1], size=min(k, sae.W_dec.shape[1]), replace=False)
    alphas = np.ones(len(latents), dtype=np.float32)
    reps_edit = apply_intervention(reps, sae, latents, cfg, alphas=alphas, mode="ablate")
    return TrimResult(latents=latents, scores=np.zeros(sae.W_dec.shape[1]),
                      alphas=alphas, reps_edit=reps_edit,
                      info={"k": float(len(latents)), "method": "random"})


def target_trim(sae: SAE, reps: Dict[str, np.ndarray], cfg, k: int,
                feature_df: pd.DataFrame) -> TrimResult:
    """Ablate the most TARGET-informative latents: accuracy must fall.

    If it does not, the pipeline is not doing what it claims and every other
    result is suspect.
    """
    ranked = feature_df.sort_values("mi_y", ascending=False)
    latents = ranked.head(k)["latent"].to_numpy()
    alphas = np.ones(len(latents), dtype=np.float32)
    reps_edit = apply_intervention(reps, sae, latents, cfg, alphas=alphas, mode="ablate")
    return TrimResult(latents=latents, scores=feature_df["mi_y"].to_numpy(),
                      alphas=alphas, reps_edit=reps_edit,
                      info={"k": float(len(latents)), "method": "target_ablate"},
                      feature_df=feature_df)


def sweep_k(sae: SAE, reps: Dict[str, np.ndarray],
            labels: Dict[str, Dict[str, np.ndarray]], cfg,
            k_grid: Optional[Sequence[int]] = None, method: str = "shift",
            feature_df: Optional[pd.DataFrame] = None, seed: int = 0) -> List[TrimResult]:
    """Run one trimming method across the whole feature budget grid."""
    k_grid = k_grid or cfg.selection["k_grid"]
    scores = rank_latents(sae, reps, labels, cfg, seed=seed)
    if method == "eat" and feature_df is None:
        feature_df = compute_feature_table(sae, reps, labels, cfg)
    out = []
    for k in k_grid:
        if method == "shift":
            out.append(vanilla_shift(sae, reps, labels, cfg, k, scores, feature_df, seed))
        elif method == "eat":
            out.append(entanglement_aware_trim(sae, reps, labels, cfg, k, scores, feature_df, seed))
        elif method == "random":
            out.append(random_trim(sae, reps, cfg, k, seed))
        else:
            raise ValueError(f"unknown trimming method {method}")
    return out
