"""Metrics. Every number the paper reports is produced here.

Naming follows section 5 of the plan:

  iid_acc            target accuracy on the biased distribution (context only)
  cf_acc             target accuracy on counterfactual twins (primary outcome)
  balanced_acc       target accuracy on the balanced set (primary for real data)
  worst_group_acc    minimum accuracy over the four (y, s) cells
  recovered_fraction (A_edit - A_base) / (A_skyline - A_base)   [SHIFT/SCR score]
  residual_leakage   accuracy of a FRESH probe for s on the edited representation
  target_retention   accuracy of a fresh probe for y on the edited representation
  collateral         drop in target_retention relative to no intervention
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .probes import Probe, fit_probe, probe_accuracy


def accuracy(pred: np.ndarray, y: np.ndarray) -> float:
    return float((np.asarray(pred) == np.asarray(y)).mean())


def worst_group_accuracy(pred: np.ndarray, y: np.ndarray, s: np.ndarray) -> float:
    pred, y, s = np.asarray(pred), np.asarray(y), np.asarray(s)
    accs = []
    for yv in (0, 1):
        for sv in (0, 1):
            mask = (y == yv) & (s == sv)
            if mask.sum() >= 5:
                accs.append(float((pred[mask] == y[mask]).mean()))
    return float(min(accs)) if accs else float("nan")


def group_accuracies(pred: np.ndarray, y: np.ndarray, s: np.ndarray) -> Dict[str, float]:
    out = {}
    for yv in (0, 1):
        for sv in (0, 1):
            mask = (np.asarray(y) == yv) & (np.asarray(s) == sv)
            out[f"acc_y{yv}_s{sv}"] = (float((np.asarray(pred)[mask] == yv).mean())
                                       if mask.sum() >= 5 else float("nan"))
    return out


MIN_SKYLINE_GAP = 0.05


def recovered_fraction(a_edit: float, a_base: float, a_skyline: float,
                       min_gap: float = MIN_SKYLINE_GAP) -> float:
    """The SHIFT/SCR score: (A_edit - A_base) / (A_skyline - A_base).

    Returns NaN when the skyline barely beats the baseline. This matters: at low
    rho there is almost nothing to recover, the denominator approaches zero, and
    the normalised score explodes into meaningless values. Published SCR numbers
    are always computed at rho = 1 where the gap is large, so the instability
    never shows up there - but a rho sweep walks straight into it. Report raw
    accuracy differences alongside this score, never the score alone.
    """
    denom = a_skyline - a_base
    if not np.isfinite(denom) or abs(denom) < min_gap:
        return float("nan")
    return float((a_edit - a_base) / denom)


def accuracy_gain(a_edit: float, a_base: float) -> float:
    """Raw difference - always defined, always reported next to the ratio."""
    return float(a_edit - a_base)


def probe_logloss(X_tr, y_tr, X_te, y_te, cfg=None, seed: int = 0) -> float:
    """Cross-entropy of a fresh probe. Unlike accuracy it does not saturate.

    Why this exists: on the synthetic task the spurious attribute is perfectly
    decodable, so leakage ACCURACY sits at 1.000 and every single-latent ablation
    reads as exactly zero effect. Log-loss keeps moving after accuracy has hit
    the ceiling, which is what makes per-latent causal effects measurable.
    """
    from sklearn.metrics import log_loss

    from .probes import fit_probe

    probe = fit_probe(X_tr, y_tr, cfg=cfg, seed=seed)
    proba = probe.model.predict_proba(probe.transform(np.asarray(X_te, dtype=np.float32)))
    return float(log_loss(np.asarray(y_te).astype(int), proba, labels=[0, 1]))


def probe_auc(X_tr, y_tr, X_te, y_te, cfg=None, seed: int = 0) -> float:
    """AUC of a fresh probe - the other non-saturating readout."""
    from sklearn.metrics import roc_auc_score

    from .probes import fit_probe

    probe = fit_probe(X_tr, y_tr, cfg=cfg, seed=seed)
    scores = probe.decision(np.asarray(X_te, dtype=np.float32))
    return float(roc_auc_score(np.asarray(y_te).astype(int), scores))


def residual_leakage_logloss(reps: Dict[str, np.ndarray],
                             labels: Dict[str, Dict[str, np.ndarray]],
                             cfg=None, seed: int = 0, split: str = "balanced") -> float:
    """Leakage measured as cross-entropy. Higher = less spurious information left."""
    X, s = reps[split], labels[split]["s"]
    idx = np.random.default_rng(seed).permutation(len(X))
    cut = len(X) // 2
    return probe_logloss(X[idx[:cut]], s[idx[:cut]], X[idx[cut:]], s[idx[cut:]], cfg, seed)


def residual_leakage(reps: Dict[str, np.ndarray], labels: Dict[str, Dict[str, np.ndarray]],
                     cfg=None, seed: int = 0, fit_split: str = "balanced",
                     eval_split: Optional[str] = None) -> float:
    """Adversarial re-probing: can a NEW probe still read s after the edit?

    This is the metric SCR omits. Target accuracy can look fixed while the
    spurious attribute remains fully decodable.
    """
    eval_split = eval_split or fit_split
    X_fit, s_fit = reps[fit_split], labels[fit_split]["s"]
    n = len(X_fit)
    idx = np.random.default_rng(seed).permutation(n)
    cut = n // 2
    if eval_split == fit_split:
        return probe_accuracy(X_fit[idx[:cut]], s_fit[idx[:cut]],
                              X_fit[idx[cut:]], s_fit[idx[cut:]], cfg, seed)
    return probe_accuracy(X_fit, s_fit, reps[eval_split], labels[eval_split]["s"], cfg, seed)


def target_retention(reps: Dict[str, np.ndarray], labels: Dict[str, Dict[str, np.ndarray]],
                     cfg=None, seed: int = 0, split: str = "balanced") -> float:
    """How much target information survives the edit (probe for y on balanced data)."""
    X, y = reps[split], labels[split]["y"]
    idx = np.random.default_rng(seed + 1).permutation(len(X))
    cut = len(X) // 2
    return probe_accuracy(X[idx[:cut]], y[idx[:cut]], X[idx[cut:]], y[idx[cut:]], cfg, seed)


def evaluate_probe(probe: Probe, reps: Dict[str, np.ndarray],
                   labels: Dict[str, Dict[str, np.ndarray]],
                   splits: Sequence[str] = ("test_iid", "counterfactual", "balanced")
                   ) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for split in splits:
        if split not in reps or not len(reps[split]):
            continue
        pred = probe.predict(reps[split])
        y, s = labels[split]["y"], labels[split]["s"]
        key = {"test_iid": "iid_acc", "counterfactual": "cf_acc",
               "balanced": "balanced_acc"}.get(split, f"{split}_acc")
        out[key] = accuracy(pred, y)
        out[f"{key}_worst_group"] = worst_group_accuracy(pred, y, s)
        if split == "balanced":
            out.update(group_accuracies(pred, y, s))
    return out


def spurious_reliance(probe: Probe, reps: Dict[str, np.ndarray],
                      labels: Dict[str, Dict[str, np.ndarray]],
                      split: str = "counterfactual") -> float:
    """How often the probe's prediction follows s rather than y.

    1.0 means the classifier is a pure spurious detector; 0.5 is indifference.
    """
    if split not in reps or not len(reps[split]):
        return float("nan")
    pred = probe.predict(reps[split])
    s = labels[split]["s"]
    return float((pred == s).mean())


def twin_flip_rate(probe: Probe, reps: Dict[str, np.ndarray],
                   labels: Dict[str, Dict[str, np.ndarray]]) -> float:
    """Fraction of counterfactual twin pairs whose prediction changes.

    A perfectly debiased classifier has a flip rate of 0: flipping only the
    spurious attribute must not change the decision. Requires matched ordering
    between test_iid and counterfactual (guaranteed by the synth generator).
    """
    if "counterfactual" not in reps or not len(reps["counterfactual"]):
        return float("nan")
    n = min(len(reps["test_iid"]), len(reps["counterfactual"]))
    p1 = probe.predict(reps["test_iid"][:n])
    p2 = probe.predict(reps["counterfactual"][:n])
    return float((p1 != p2).mean())


def redundancy_index(ks: Sequence[int], leakages: Sequence[float],
                     chance: float = 0.5) -> float:
    """Normalised area under the residual-leakage curve.

    0  = the spurious signal is gone after the first latent is removed
    1  = removing latents does not reduce decodability at all
    """
    ks = np.asarray(ks, dtype=float)
    lk = np.clip((np.asarray(leakages, dtype=float) - chance) / (1 - chance), 0, 1)
    if len(ks) < 2:
        return float("nan")
    x = np.log1p(ks)
    return float(np.trapezoid(lk, x) / (x[-1] - x[0]))
