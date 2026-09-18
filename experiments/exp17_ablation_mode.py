"""E17: does the ablation MODE change the conclusion? (robustness)

Zero-ablation pushes representations off the data manifold: no real input ever
produces a latent that is exactly zero while every correlated latent keeps its
value. Mean-ablation replaces the latent with its dataset mean instead, which
stays closer to the distribution the probe was fit on.

Published SHIFT/SCR numbers all use zero-ablation. If the two modes disagree,
every number in the literature inherits a choice nobody has justified, and that
belongs in the paper. If they agree, one sentence and an appendix table retires
the question.

Note before you read the output: with a REFIT linear probe, mean-ablation and
zero-ablation are identical up to an intercept, so their numbers will match
exactly. That is arithmetic, not a bug. The comparison that carries information
here is keep-error vs drop-error, and the whole comparison becomes live again
when the head is frozen (--set intervention.refit_head=false).

Supports 'the choice does not matter': the modes give recovered fractions
within the noise floor at every rho.
Contradicts it: a systematic gap, in which case report both everywhere and say
which one the headline numbers use.
"""
from _common import common_row, rho_list, seed_list, setup
from p12.activations import activation_pool
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.features import select_top_k
from p12.interventions import ablate_latents, mean_patch_latents
from p12.sae import get_sae
from p12.shift import compute_feature_table, rank_latents
from p12.utils import LOG, write_metric_dict


def main():
    cfg, writer, args = setup("exp17_ablation_mode")
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae(cfg, X_train=activation_pool(cfg, rho=rho))
        fdf = compute_feature_table(sae, reps, labels, cfg)
        scores = rank_latents(sae, reps, labels, cfg)

        for seed in seed_list(cfg):
            base = fit_baselines(reps, labels, cfg, seed=seed)
            row = common_row(cfg, experiment="exp17_ablation_mode", rho=rho,
                             seed=seed, split="all", n=len(reps["balanced"]))
            for k in cfg.selection["k_grid"]:
                latents = select_top_k(scores, k)
                modes = {
                    "zero_keep_error": {kk: ablate_latents(v, sae, latents, 1.0, True)
                                        for kk, v in reps.items()},
                    "zero_drop_error": {kk: ablate_latents(v, sae, latents, 1.0, False)
                                        for kk, v in reps.items()},
                    "mean_patch": {kk: mean_patch_latents(v, sae, latents, reps["balanced"])
                                   for kk, v in reps.items()},
                }
                for mode, edited in modes.items():
                    metrics = evaluate_edit(edited, labels, cfg, base, seed=seed)
                    write_metric_dict(writer, metrics, method=mode, k=k, **row)
                LOG.info("rho=%.2f seed=%d k=%3d  zero=%.3f  drop_err=%.3f  mean=%.3f (cf acc)",
                         rho, seed, k,
                         *[evaluate_edit(e, labels, cfg, base, seed=seed).get("cf_acc", float("nan"))
                           for e in modes.values()])


if __name__ == "__main__":
    main()
