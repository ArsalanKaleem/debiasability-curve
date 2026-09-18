"""Statistics: CIs, paired tests on twins, noise floors, seed aggregation.

The rule from the plan: a difference that does not clear the noise floor is not
claimed. This module produces both sides of that comparison.
"""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def bootstrap_ci(values: np.ndarray, statistic: Callable[[np.ndarray], float] = np.mean,
                 n_boot: int = 2000, ci: float = 0.95, seed: int = 0
                 ) -> Tuple[float, float, float]:
    """Percentile bootstrap over examples. Returns (point, lo, hi)."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    point = float(statistic(values))
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    draws = np.array([statistic(values[i]) for i in idx])
    alpha = (1 - ci) / 2
    return point, float(np.quantile(draws, alpha)), float(np.quantile(draws, 1 - alpha))


def accuracy_ci(pred: np.ndarray, y: np.ndarray, n_boot: int = 2000,
                ci: float = 0.95, seed: int = 0) -> Tuple[float, float, float]:
    correct = (np.asarray(pred) == np.asarray(y)).astype(float)
    return bootstrap_ci(correct, np.mean, n_boot, ci, seed)


def paired_difference(correct_a: np.ndarray, correct_b: np.ndarray,
                      n_boot: int = 2000, ci: float = 0.95, seed: int = 0
                      ) -> Dict[str, float]:
    """Paired bootstrap of (a - b) on the same examples (use for twins)."""
    a = np.asarray(correct_a, dtype=float)
    b = np.asarray(correct_b, dtype=float)
    n = min(len(a), len(b))
    diff = a[:n] - b[:n]
    point, lo, hi = bootstrap_ci(diff, np.mean, n_boot, ci, seed)
    return {"diff": point, "ci_low": lo, "ci_high": hi,
            "significant": float(lo > 0 or hi < 0)}


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> Dict[str, float]:
    """Exact-ish McNemar test for two classifiers on the same examples."""
    from scipy import stats

    a = np.asarray(correct_a).astype(bool)
    b = np.asarray(correct_b).astype(bool)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    b01 = int((a & ~b).sum())
    b10 = int((~a & b).sum())
    if b01 + b10 == 0:
        return {"b01": 0.0, "b10": 0.0, "p": 1.0}
    p = float(stats.binomtest(b01, b01 + b10, 0.5).pvalue)
    return {"b01": float(b01), "b10": float(b10), "p": p}


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for two proportions - report alongside p-values."""
    phi = lambda p: 2 * np.arcsin(np.sqrt(np.clip(p, 0, 1)))
    return float(abs(phi(p1) - phi(p2)))


def aggregate_seeds(df: pd.DataFrame, group: Sequence[str],
                    value: str = "value") -> pd.DataFrame:
    """Mean, std and normal CI across seeds for each group."""
    grouped = df.groupby(list(group))[value]
    out = grouped.agg(["mean", "std", "count"]).reset_index()
    out["sem"] = out["std"] / np.sqrt(out["count"].clip(lower=1))
    out["ci_low"] = out["mean"] - 1.96 * out["sem"]
    out["ci_high"] = out["mean"] + 1.96 * out["sem"]
    return out


def noise_floor(values: Iterable[float]) -> Dict[str, float]:
    """Spread of a metric under repetitions that should change nothing.

    Feed this the recovered fractions from the null interventions in E15
    (random latents, head refit only, reseeding). Anything smaller than
    `min_detectable` cannot be claimed as a real difference.
    """
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 2:
        return {"mean": float("nan"), "std": float("nan"), "min_detectable": float("nan")}
    std = float(arr.std(ddof=1))
    return {"mean": float(arr.mean()), "std": std,
            "p05": float(np.quantile(arr, 0.05)), "p95": float(np.quantile(arr, 0.95)),
            "min_detectable": 2.77 * std}   # ~2 * 1.96 / sqrt(2): two independent means


def correlation_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000,
                   ci: float = 0.95, seed: int = 0) -> Dict[str, float]:
    """Pearson and Spearman correlation with a bootstrap CI (used in E18)."""
    from scipy import stats

    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 5:
        return {"pearson": float("nan"), "spearman": float("nan"),
                "ci_low": float("nan"), "ci_high": float("nan"), "n": float(len(x))}
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(x), len(x))
        if np.std(x[idx]) < 1e-12 or np.std(y[idx]) < 1e-12:
            continue
        draws.append(np.corrcoef(x[idx], y[idx])[0, 1])
    alpha = (1 - ci) / 2
    return {
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "spearman": float(stats.spearmanr(x, y).statistic),
        "ci_low": float(np.quantile(draws, alpha)) if draws else float("nan"),
        "ci_high": float(np.quantile(draws, 1 - alpha)) if draws else float("nan"),
        "n": float(len(x)),
    }
