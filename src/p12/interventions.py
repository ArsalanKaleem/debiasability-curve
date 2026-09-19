"""Edits applied to representations.

All edits act on the pooled activation x and return x_edit of the same shape,
so every downstream probe and metric is unchanged.

Latent ablation (the SHIFT edit):
    x_edit = x - sum_{i in L} alpha_i * z_i(x) * d_i
This subtracts the selected latents' decoder contributions and leaves the SAE
reconstruction error untouched (cfg.intervention.keep_sae_error = true). The
alternative - rebuilding x from the edited code and discarding the error - is
available with keep_sae_error = false, and the two differ by exactly the SAE's
'dark matter', which is worth reporting at least once.

alpha = 1 is deletion; 0 < alpha < 1 is attenuation, used by the
entanglement-aware variant.
"""
from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from .sae import SAE


def ablate_latents(X: np.ndarray, sae: SAE, latents: Sequence[int],
                   alpha: float | np.ndarray = 1.0, keep_error: bool = True,
                   chunk: int = 4096) -> np.ndarray:
    """Remove (or attenuate) the contribution of `latents` from every row of X."""
    latents = np.asarray(list(latents), dtype=int)
    X = np.asarray(X, dtype=np.float32)
    if len(latents) == 0:
        return X.copy()

    if np.isscalar(alpha):
        alphas = np.full(len(latents), float(alpha), dtype=np.float32)
    else:
        alphas = np.asarray(alpha, dtype=np.float32)
        assert len(alphas) == len(latents), "one alpha per latent"

    D = sae.W_dec[:, latents]                     # [d, |L|]
    out = np.empty_like(X)
    for start in range(0, len(X), chunk):
        xb = X[start:start + chunk]
        z = sae.encode(xb)
        contrib = (z[:, latents] * alphas) @ D.T
        if keep_error:
            out[start:start + chunk] = xb - contrib
        else:
            z_edit = z.copy()
            z_edit[:, latents] *= (1.0 - alphas)
            out[start:start + chunk] = sae.decode(z_edit)
    return out


def ablate_neurons(X: np.ndarray, dims: Sequence[int]) -> np.ndarray:
    """Zero raw activation dimensions - the matched-count neuron control."""
    out = np.asarray(X, dtype=np.float32).copy()
    out[:, np.asarray(list(dims), dtype=int)] = 0.0
    return out


def mean_patch_latents(X: np.ndarray, sae: SAE, latents: Sequence[int],
                       X_ref: Optional[np.ndarray] = None, chunk: int = 4096) -> np.ndarray:
    """Mean-ablation: replace the latents' activations with their dataset mean.

    Zero-ablation moves representations off-distribution; mean-ablation is the
    standard less-destructive alternative.

    IMPORTANT (measured, not assumed): for a REFIT linear probe, mean-ablation
    and zero-ablation give identical accuracy. The two edits differ by
    `z_mean @ D.T`, a constant vector added to every row, which a linear probe
    absorbs into its intercept (and which standardisation removes outright). The
    modes only diverge for a frozen probe (intervention.refit_head = false) or a
    nonlinear head. exp17_ablation_mode.py measures this rather than assuming it;
    do not report it as a difference when refitting.
    """
    latents = np.asarray(list(latents), dtype=int)
    if len(latents) == 0:
        return np.asarray(X, dtype=np.float32).copy()
    ref = X if X_ref is None else X_ref
    z_mean = sae.encode(ref)[:, latents].mean(axis=0)

    X = np.asarray(X, dtype=np.float32)
    D = sae.W_dec[:, latents]
    out = np.empty_like(X)
    for start in range(0, len(X), chunk):
        xb = X[start:start + chunk]
        z = sae.encode(xb)[:, latents]
        out[start:start + chunk] = xb - (z - z_mean) @ D.T
    return out


def build_alphas(feature_df, latents: Sequence[int], cfg) -> np.ndarray:
    """Entanglement-aware alphas.

    Rule (two hyperparameters only):
        E(f) >= tau                -> alpha = 1.0     (pure spurious: delete)
        band[0] <= E(f) < tau      -> alpha = a       (shared: attenuate)
        E(f) < band[0]             -> alpha = 0.0     (target-carrying: keep)
    """
    tau = cfg.entanglement["tau"]
    low = cfg.entanglement["band"][0]
    a = cfg.entanglement["attenuate_alpha"]
    lookup = feature_df.set_index("latent")["E"].to_dict()

    alphas = []
    for latent in latents:
        e = lookup.get(int(latent), np.nan)
        if np.isnan(e):
            alphas.append(1.0)          # unmeasurable latents are treated as vanilla SHIFT would
        elif e >= tau:
            alphas.append(1.0)
        elif e >= low:
            alphas.append(float(a))
        else:
            alphas.append(0.0)
    return np.asarray(alphas, dtype=np.float32)


def apply_intervention(reps: Dict[str, np.ndarray], sae: Optional[SAE], latents: Sequence[int],
                       cfg, alphas: Optional[np.ndarray] = None,
                       mode: Optional[str] = None) -> Dict[str, np.ndarray]:
    """Apply the configured edit to every split at once."""
    mode = mode or cfg.intervention["mode"]
    if mode == "none" or sae is None or len(list(latents)) == 0:
        return {k: v.copy() for k, v in reps.items()}
    keep_err = cfg.intervention["keep_sae_error"]
    if mode == "ablate":
        alpha = cfg.intervention["alpha"] if alphas is None else alphas
    elif mode == "attenuate":
        alpha = alphas if alphas is not None else cfg.intervention["alpha"]
    elif mode == "mean_patch":
        return {k: mean_patch_latents(v, sae, latents, reps.get("balanced"))
                for k, v in reps.items()}
    else:
        raise ValueError(f"unknown intervention mode {mode}")
    return {k: ablate_latents(v, sae, latents, alpha, keep_err) for k, v in reps.items()}


def single_latent_effects(reps: Dict[str, np.ndarray], sae: SAE, latents: Sequence[int],
                          labels: Dict[str, Dict[str, np.ndarray]], cfg, seed: int = 0):
    """Causal effect of ablating each latent ALONE (experiment E7).

    Returns one row per latent: change in target accuracy and in spurious
    decodability on balanced data. This licenses interventional claims only -
    not counterfactual ones. Keep the language in the paper precise.
    """
    from .metrics import residual_leakage, residual_leakage_logloss
    from .probes import fit_probe

    # The spurious probe is always fit and scored on DISJOINT halves of the
    # balanced split. Training and testing it on the same rows saturates the
    # measurement and makes every effect look like exactly zero.
    base_probe = fit_probe(reps["train"], labels["train"]["y"], cfg=cfg, seed=seed)
    base_target = base_probe.accuracy(reps["balanced"], labels["balanced"]["y"])
    base_spurious = residual_leakage_logloss(reps, labels, cfg, seed)

    rows = []
    for latent in latents:
        edited = {k: ablate_latents(v, sae, [latent], 1.0, cfg.intervention["keep_sae_error"])
                  for k, v in reps.items() if k in ("train", "balanced")}
        probe = fit_probe(edited["train"], labels["train"]["y"], cfg=cfg, seed=seed)
        target_acc = probe.accuracy(edited["balanced"], labels["balanced"]["y"])
        spurious_acc = residual_leakage_logloss(edited, labels, cfg, seed)
        rows.append({
            "latent": int(latent),
            "d_target": target_acc - base_target,
            # NOTE: log-loss, so a POSITIVE d_spurious means less spurious
            # information survives (the probe got worse). Opposite sign to d_target.
            "d_spurious": spurious_acc - base_spurious,
            "target_acc": target_acc, "spurious_acc": spurious_acc,
        })
    return rows, {"base_target": base_target, "base_spurious": base_spurious}
