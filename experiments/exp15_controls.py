"""E15: negative controls and the noise floor (C7). Run this EARLY (Day 8).

Four controls:
  refit_only     - refit the head with no ablation. Any apparent gain here is
                   not attributable to trimming.
  random_latents - matched-count random ablation.
  target_ablate  - ablate the most target-informative latents; accuracy MUST fall.
  reseed         - repeat the identical pipeline with different probe seeds.

The spread of `recovered_cf_acc` across these gives the minimum detectable
effect. Every later claim is compared against it.
"""
from _common import common_row, rho_list, setup
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.sae import get_sae_for_run
from p12.shift import compute_feature_table, random_trim, target_trim, vanilla_shift
from p12.stats import noise_floor
from p12.utils import LOG, write_metric_dict
import numpy as np


def main():
    cfg, writer, args = setup("exp15_controls")
    k = cfg.selection["k_features"]
    n_runs = cfg.stats["noise_floor_runs"]
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae_for_run(cfg)
        fdf = compute_feature_table(sae, reps, labels, cfg)
        row = common_row(cfg, experiment="exp15_controls", rho=rho, split="all",
                         n=len(reps["balanced"]))

        null_values, null_gains = [], []
        for seed in range(n_runs):
            base = fit_baselines(reps, labels, cfg, seed=seed)
            conditions = {
                "refit_only": {kk: v.copy() for kk, v in reps.items()},
                "random_latents": random_trim(sae, reps, cfg, k, seed=seed).reps_edit,
                "target_ablate": target_trim(sae, reps, cfg, k, fdf).reps_edit,
                "shift": vanilla_shift(sae, reps, labels, cfg, k, feature_df=fdf,
                                       seed=seed).reps_edit,
            }
            for name, edited in conditions.items():
                metrics = evaluate_edit(edited, labels, cfg, base, seed=seed)
                write_metric_dict(writer, metrics, method=name, k=k, seed=seed, **row)
                if name in ("refit_only", "random_latents"):
                    null_values.append(metrics.get("recovered_primary", np.nan))
                    null_gains.append(metrics.get("gain_primary", np.nan))

        # Two floors. The ratio-based one is NaN wherever the skyline barely beats
        # the baseline (low rho), which is exactly where you still need a floor -
        # so the accuracy-based one is the version that is always defined, and the
        # one figures should use.
        floor = noise_floor(null_values)
        floor_gain = noise_floor(null_gains)
        write_metric_dict(writer, {f"noise_{kk}": v for kk, v in floor.items()},
                          method="noise_floor", k=k, seed=-1, **row)
        write_metric_dict(writer, {f"noise_gain_{kk}": v for kk, v in floor_gain.items()},
                          method="noise_floor", k=k, seed=-1, **row)
        LOG.info("rho=%.2f  noise floor: recovered std=%.4f (min detectable %.4f) | "
                 "accuracy std=%.4f (min detectable %.4f)",
                 rho, floor["std"], floor["min_detectable"],
                 floor_gain["std"], floor_gain["min_detectable"])


if __name__ == "__main__":
    main()
