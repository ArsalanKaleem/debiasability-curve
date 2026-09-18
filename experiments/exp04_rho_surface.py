"""E4/E5: the core (rho x k) surface for vanilla SHIFT. This is contribution C1.

Hypothesis H1: recovered accuracy is non-monotone in rho - small at rho=0.5
(little to remove), largest at intermediate rho, degraded as rho -> 1.
Supports H1: a peak whose height exceeds the noise floor from exp15.
Contradicts H1: flat or monotone-increasing recovery within CIs.
Either way: the first published curve rather than a single point.
"""
from _common import common_row, rho_list, seed_list, setup
from p12.activations import activation_pool
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.sae import get_sae
from p12.shift import compute_feature_table, sweep_k
from p12.utils import LOG, write_metric_dict


def main():
    cfg, writer, args = setup("exp04_rho_surface")
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae(cfg, X_train=activation_pool(cfg, rho=rho))
        fdf = compute_feature_table(sae, reps, labels, cfg)
        for seed in seed_list(cfg):
            base = fit_baselines(reps, labels, cfg, seed=seed)
            row = common_row(cfg, experiment="exp04_rho_surface", rho=rho, seed=seed,
                             split="all", n=len(reps["balanced"]))
            write_metric_dict(writer, base.base, method="none", k=0, **row)
            for result in sweep_k(sae, reps, labels, cfg, method="shift",
                                  feature_df=fdf, seed=seed):
                metrics = evaluate_edit(result.reps_edit, labels, cfg, base, seed=seed)
                metrics.update({k: v for k, v in result.info.items()
                                if isinstance(v, float)})
                k = int(result.info["k"])
                write_metric_dict(writer, metrics, method="shift", k=k, **row)
                LOG.info("rho=%.2f seed=%d k=%3d  cf=%.3f rec=%.2f leak=%.3f purity=%.2f",
                         rho, seed, k, metrics.get("cf_acc", float("nan")),
                         metrics.get("recovered_cf_acc", float("nan")),
                         metrics.get("residual_leakage", float("nan")),
                         result.info.get("set_purity", float("nan")))


if __name__ == "__main__":
    main()
