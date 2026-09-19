"""The single evaluation entry point used by every experiment.

Protocol (fixed once, here, so all experiments are comparable):

  1. Fit the BIASED probe on train (biased distribution, correlation rho).
  2. Fit the SKYLINE probe on balanced data - the upper bound.
  3. Apply an edit to every split's representations.
  4. Either refit the head on edited train data (refit_head=true) or keep the
     original probe and apply it to edited representations (SCR-style).
  5. Measure: accuracies on each split, worst-group, twin flip rate, recovered
     fraction, residual leakage, target retention.

The base (no-intervention) numbers are computed with the same code path, so
"the value of refitting the head alone" is always available as a control.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np

from .metrics import (accuracy_gain, evaluate_probe, recovered_fraction, residual_leakage,
                      residual_leakage_logloss,
                      spurious_reliance, target_retention, twin_flip_rate)
from .probes import Probe, fit_probe


@dataclass
class Baselines:
    """Reference numbers that normalise everything else."""
    base: Dict[str, float] = field(default_factory=dict)
    skyline: Dict[str, float] = field(default_factory=dict)
    base_probe: Optional[Probe] = None
    skyline_probe: Optional[Probe] = None


def resample_train(reps: Dict[str, np.ndarray], labels: Dict[str, Dict[str, np.ndarray]],
                   cfg, seed: int) -> tuple:
    """Per-seed bootstrap of the training split.

    Without this, "running 3 seeds" produces three identical numbers: the probe
    is a deterministic convex optimisation, so random_state changes nothing. The
    seed has to enter through the data. Bootstrapping the training set gives the
    sampling variability the confidence intervals are supposed to describe, and
    leaves every evaluation split untouched.
    """
    if not cfg.run.get("resample_train", False) or seed == 0:
        return reps, labels          # seed 0 is always the unresampled reference
    n = len(reps["train"])
    idx = np.random.default_rng(seed).integers(0, n, n)
    reps = dict(reps)
    labels = dict(labels)
    reps["train"] = reps["train"][idx]
    labels["train"] = {k: v[idx] for k, v in labels["train"].items() if v is not None}
    return reps, labels


def primary_key(cfg, reps: Dict[str, np.ndarray]) -> str:
    """Name of the metric that counts as the OOD outcome for this dataset.

    Synthetic data has counterfactual twins, so cf_acc is the sharpest test.
    Bias in Bios has none - flipping the gender of a real biography is not
    something we can do faithfully - so the balanced split is the OOD set.
    Hardcoding cf_acc made every Bias in Bios number NaN.
    """
    choice = cfg.eval.get("primary", "auto")
    if choice != "auto":
        return choice
    cf = reps.get("counterfactual")
    return "cf_acc" if cf is not None and len(cf) else "balanced_acc"


def fit_baselines(reps: Dict[str, np.ndarray], labels: Dict[str, Dict[str, np.ndarray]],
                  cfg, seed: int = 0) -> Baselines:
    reps, labels = resample_train(reps, labels, cfg, seed)
    base_probe = fit_probe(reps["train"], labels["train"]["y"], cfg=cfg, seed=seed,
                           X_val=reps.get("val"),
                           y_val=labels.get("val", {}).get("y"))
    base = evaluate_probe(base_probe, reps, labels)
    base["spurious_reliance"] = spurious_reliance(base_probe, reps, labels)
    base["twin_flip_rate"] = twin_flip_rate(base_probe, reps, labels)
    base["residual_leakage"] = residual_leakage(reps, labels, cfg, seed)
    base["residual_leakage_logloss"] = residual_leakage_logloss(reps, labels, cfg, seed)
    base["target_retention"] = target_retention(reps, labels, cfg, seed)

    # Skyline: same probe class, trained on balanced data (half held out).
    Xb, yb = reps["balanced"], labels["balanced"]["y"]
    idx = np.random.default_rng(seed + 5).permutation(len(Xb))
    cut = len(Xb) // 2
    sky_probe = fit_probe(Xb[idx[:cut]], yb[idx[:cut]], cfg=cfg, seed=seed)
    sky_reps = dict(reps)
    sky_reps["balanced"] = Xb[idx[cut:]]
    sky_labels = dict(labels)
    sky_labels["balanced"] = {k: v[idx[cut:]] for k, v in labels["balanced"].items()
                              if v is not None}
    skyline = evaluate_probe(sky_probe, sky_reps, sky_labels)
    return Baselines(base=base, skyline=skyline,
                     base_probe=base_probe, skyline_probe=sky_probe)


def evaluate_edit(reps_edit: Dict[str, np.ndarray],
                  labels: Dict[str, Dict[str, np.ndarray]],
                  cfg, baselines: Baselines, seed: int = 0,
                  refit_head: Optional[bool] = None) -> Dict[str, float]:
    """Metrics for one edited representation set."""
    refit = cfg.intervention["refit_head"] if refit_head is None else refit_head
    reps_edit, labels = resample_train(reps_edit, labels, cfg, seed)
    if refit:
        probe = fit_probe(reps_edit["train"], labels["train"]["y"], cfg=cfg, seed=seed,
                          X_val=reps_edit.get("val"),
                          y_val=labels.get("val", {}).get("y"))
    else:
        probe = baselines.base_probe

    out = evaluate_probe(probe, reps_edit, labels)
    out["spurious_reliance"] = spurious_reliance(probe, reps_edit, labels)
    out["twin_flip_rate"] = twin_flip_rate(probe, reps_edit, labels)

    if cfg.eval["leakage_probe"]:
        out["residual_leakage"] = residual_leakage(reps_edit, labels, cfg, seed)
        # Accuracy saturates at 1.0 whenever the spurious attribute is easy;
        # log-loss keeps resolving differences above that ceiling.
        out["residual_leakage_logloss"] = residual_leakage_logloss(reps_edit, labels, cfg, seed)
    if cfg.eval["collateral"]:
        out["target_retention"] = target_retention(reps_edit, labels, cfg, seed)
        out["collateral"] = baselines.base.get("target_retention", np.nan) - out["target_retention"]

    # Recovered fraction on both outcomes, plus aliases for whichever one is
    # primary for this dataset, so experiments and figures never have to know.
    for key in ("cf_acc", "balanced_acc"):
        if key in out and key in baselines.base and key in baselines.skyline:
            out[f"recovered_{key}"] = recovered_fraction(
                out[key], baselines.base[key], baselines.skyline[key])
            out[f"gain_{key}"] = accuracy_gain(out[key], baselines.base[key])
            out[f"skyline_gap_{key}"] = baselines.skyline[key] - baselines.base[key]

    key = primary_key(cfg, reps_edit)
    if key in out:
        out["primary_acc"] = out[key]
        out["recovered_primary"] = out.get(f"recovered_{key}", float("nan"))
        out["gain_primary"] = out.get(f"gain_{key}", float("nan"))
        out["primary_metric_is"] = float(key == "cf_acc")   # 1 = cf, 0 = balanced
    return out


def run_condition(reps: Dict[str, np.ndarray], labels: Dict[str, Dict[str, np.ndarray]],
                  cfg, edit_fn=None, seed: int = 0,
                  baselines: Optional[Baselines] = None) -> Dict[str, float]:
    """Baselines + one edit in a single call. `edit_fn` maps reps -> reps."""
    baselines = baselines or fit_baselines(reps, labels, cfg, seed)
    reps_edit = edit_fn(reps) if edit_fn is not None else {k: v.copy() for k, v in reps.items()}
    metrics = evaluate_edit(reps_edit, labels, cfg, baselines, seed)
    for name, value in baselines.base.items():
        metrics[f"base_{name}"] = value
    for name, value in baselines.skyline.items():
        metrics[f"skyline_{name}"] = value
    return metrics


def prepare(cfg, rho: Optional[float] = None, layer: Optional[int] = None,
            hook: Optional[str] = None):
    """Load cached activations and labels for one (rho, layer, hook)."""
    from .activations import load_all
    from .data import load_splits

    rho = cfg.data["rho"] if rho is None else rho
    splits = load_splits(cfg, rho)
    reps = load_all(cfg, layer=layer, rho=rho, hook=hook)
    missing = [s for s in ("train", "balanced") if s not in reps]
    if missing:
        raise FileNotFoundError(f"missing cached activations for {missing} (rho={rho})")
    labels = {name: {"y": splits[name]["y"].to_numpy(),
                     "s": splits[name]["s"].to_numpy()}
              for name in reps if name in splits}
    # Align lengths defensively (a truncated cache is a silent killer).
    for name in reps:
        n = min(len(reps[name]), len(labels[name]["y"]))
        reps[name] = reps[name][:n]
        labels[name] = {k: v[:n] for k, v in labels[name].items()}
    return reps, labels, splits
