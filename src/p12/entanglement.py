"""Per-latent purity and entanglement.

Definitions used in the paper
-----------------------------
For latent f with activation Z_f, target label Y and spurious label S, both
estimated on BALANCED data (so that the correlation between Y and S cannot
inflate either term):

    E(f)      = I(Z_f; S) / (I(Z_f; S) + I(Z_f; Y))          in [0, 1]
                1   -> pure spurious
                0   -> pure target
                ~.5 -> shared / entangled

    purity(f) = max(I(Z_f;Y), I(Z_f;S)) / (I(Z_f;Y) + I(Z_f;S))   in [0.5, 1]
                1   -> the latent carries one concept only
                0.5 -> the latent carries both equally

    set purity = activation-weighted mean purity over the selected latents,
                 i.e. a property of the intervention rather than one latent.

Both are deliberately simple normalised information ratios. Their value comes
from validation (against planted synthetic features and against measured causal
ablation effects), not from novelty. If plain attribution magnitude predicts
ablation damage equally well, the score should be dropped - see experiments/exp18.

Estimation notes
----------------
Activations are continuous and extremely zero-inflated, so MI is estimated on a
discretisation: bin 0 is "off", the remaining bins are quantiles of the non-zero
activations. Small-sample bias is real; use `mi_bias_estimate` to subtract a
shuffle baseline when reporting absolute numbers.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd


def discretize(z: np.ndarray, n_bins: int = 8) -> np.ndarray:
    """Map a column of activations to integer bins; bin 0 is 'inactive'."""
    z = np.asarray(z, dtype=np.float64)
    out = np.zeros(len(z), dtype=np.int32)
    active = z > 0
    if active.sum() < 2:
        return out
    vals = z[active]
    qs = np.quantile(vals, np.linspace(0, 1, n_bins)[1:-1]) if n_bins > 2 else np.array([])
    out[active] = np.searchsorted(qs, vals, side="right") + 1
    return out


def mutual_information(z: np.ndarray, labels: np.ndarray, n_bins: int = 8) -> float:
    """MI in bits between a discretised activation and a discrete label."""
    zb = discretize(z, n_bins)
    y = np.asarray(labels).astype(int)
    n = len(y)
    if n == 0:
        return 0.0
    mi = 0.0
    for zv in np.unique(zb):
        pz = (zb == zv).mean()
        for yv in np.unique(y):
            py = (y == yv).mean()
            pzy = ((zb == zv) & (y == yv)).mean()
            if pzy > 0:
                mi += pzy * np.log2(pzy / (pz * py))
    return float(max(mi, 0.0))


def mutual_information_columns(Z: np.ndarray, labels: np.ndarray, n_bins: int = 8,
                               active_only: bool = True) -> np.ndarray:
    """MI of every column of Z with `labels`. Inactive columns score 0."""
    Z = np.asarray(Z)
    out = np.zeros(Z.shape[1], dtype=np.float64)
    for j in range(Z.shape[1]):
        col = Z[:, j]
        if active_only and (col > 0).sum() < 5:
            continue
        out[j] = mutual_information(col, labels, n_bins)
    return out


def mi_bias_estimate(Z: np.ndarray, labels: np.ndarray, n_bins: int = 8,
                     n_shuffles: int = 3, seed: int = 0) -> np.ndarray:
    """Mean MI under label shuffling - the finite-sample floor to subtract."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(Z.shape[1], dtype=np.float64)
    for _ in range(n_shuffles):
        acc += mutual_information_columns(Z, rng.permutation(labels), n_bins)
    return acc / max(n_shuffles, 1)


def point_biserial(Z: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """|correlation| between each column and a binary label - the cheap alternative."""
    y = np.asarray(labels).astype(float)
    y = (y - y.mean()) / (y.std() + 1e-12)
    Zc = Z - Z.mean(axis=0, keepdims=True)
    denom = Zc.std(axis=0) + 1e-12
    return np.abs((Zc * y[:, None]).mean(axis=0) / denom)


def feature_table(Z: np.ndarray, y: np.ndarray, s: np.ndarray, cfg=None,
                  n_bins: int = 8, min_rate: float = 0.005,
                  debias_mi: bool = True) -> pd.DataFrame:
    """One row per latent: activation stats, MI with both concepts, E(f), purity.

    Z must come from BALANCED data (cfg.entanglement.balanced_only enforces this
    at the call sites).
    """
    if cfg is not None:
        n_bins = cfg.entanglement["n_bins"]
        min_rate = cfg.entanglement["min_activation_rate"]

    rate = (Z > 0).mean(axis=0)
    mean_act = Z.mean(axis=0)
    mi_y = mutual_information_columns(Z, y, n_bins)
    mi_s = mutual_information_columns(Z, s, n_bins)
    if debias_mi:
        floor_y = mi_bias_estimate(Z, y, n_bins)
        floor_s = mi_bias_estimate(Z, s, n_bins)
        mi_y = np.maximum(mi_y - floor_y, 0.0)
        mi_s = np.maximum(mi_s - floor_s, 0.0)

    total = mi_y + mi_s
    with np.errstate(invalid="ignore", divide="ignore"):
        entanglement = np.where(total > 0, mi_s / np.maximum(total, 1e-12), np.nan)
        purity = np.where(total > 0, np.maximum(mi_y, mi_s) / np.maximum(total, 1e-12), np.nan)

    df = pd.DataFrame({
        "latent": np.arange(Z.shape[1]),
        "rate": rate, "mean_act": mean_act,
        "mi_y": mi_y, "mi_s": mi_s, "mi_total": total,
        "E": entanglement, "purity": purity,
        "eligible": rate >= min_rate,
    })
    df["kind"] = classify(df)
    return df


def classify(df: pd.DataFrame, pure_thresh: float = 0.75) -> pd.Series:
    """Label each latent: spurious / target / shared / inactive."""
    kind = pd.Series("inactive", index=df.index, dtype=object)
    active = df["eligible"] & df["mi_total"].gt(0)
    kind[active & (df["E"] >= pure_thresh)] = "spurious"
    kind[active & (df["E"] <= 1 - pure_thresh)] = "target"
    kind[active & df["E"].between(1 - pure_thresh, pure_thresh, inclusive="neither")] = "shared"
    return kind


def set_purity(df: pd.DataFrame, selected: Sequence[int],
               weight: str = "mean_act") -> Dict[str, float]:
    """Purity of an intervention: how cleanly the selected set targets S."""
    sel = df[df["latent"].isin(list(selected))]
    if not len(sel):
        return {"set_purity": np.nan, "set_E": np.nan, "set_mi_y": 0.0, "set_mi_s": 0.0,
                "n_shared": 0.0}
    w = sel[weight].to_numpy()
    w = w / (w.sum() + 1e-12) if w.sum() > 0 else np.ones(len(sel)) / len(sel)
    mi_y, mi_s = sel["mi_y"].to_numpy(), sel["mi_s"].to_numpy()
    return {
        "set_purity": float(np.nansum(w * sel["purity"].to_numpy())),
        "set_E": float(np.nansum(w * sel["E"].to_numpy())),
        "set_mi_y": float(mi_y.sum()),          # target information about to be destroyed
        "set_mi_s": float(mi_s.sum()),          # spurious information about to be removed
        "n_shared": float((sel["kind"] == "shared").sum()),
    }


def overlap_top_k(df: pd.DataFrame, k: int = 50) -> float:
    """Jaccard overlap of the top-k target-informative and top-k spurious-informative latents."""
    top_y = set(df.nlargest(k, "mi_y")["latent"])
    top_s = set(df.nlargest(k, "mi_s")["latent"])
    return len(top_y & top_s) / max(len(top_y | top_s), 1)


def split_half_stability(Z: np.ndarray, y: np.ndarray, s: np.ndarray, cfg=None,
                         seed: int = 0) -> float:
    """Correlation of E(f) computed on two halves - the score's own reliability."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Z))
    half = len(idx) // 2
    a = feature_table(Z[idx[:half]], y[idx[:half]], s[idx[:half]], cfg)
    b = feature_table(Z[idx[half:]], y[idx[half:]], s[idx[half:]], cfg)
    mask = a["eligible"] & b["eligible"] & a["E"].notna() & b["E"].notna()
    if mask.sum() < 3:
        return float("nan")   # too few measurable latents to correlate
    return float(np.corrcoef(a.loc[mask, "E"], b.loc[mask, "E"])[0, 1])
