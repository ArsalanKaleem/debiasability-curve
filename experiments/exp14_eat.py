"""E14: entanglement-aware trimming vs vanilla SHIFT at matched budget (C6, secondary).

Positioning: the idea of sparing task-relevant structure instead of deleting a
concept appears in GRASP (fine-tuning) and in SEM / Select-and-Project
(vision-language). The claim here is the measurement of when it matters at
matched feature budget, not the idea itself.
Supports: higher recovered accuracy and lower collateral at the same k.
Contradicts: no gain outside the noise floor, in which case this becomes a
one-paragraph negative result and the paper is unharmed.
"""
from _common import common_row, rho_list, seed_list, setup
from p12.activations import activation_pool
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.sae import get_sae
from p12.shift import compute_feature_table, sweep_k
from p12.utils import LOG, write_metric_dict


def main():
    cfg, writer, args = setup("exp14_eat")
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae(cfg, X_train=activation_pool(cfg, rho=rho))
        fdf = compute_feature_table(sae, reps, labels, cfg)
        for seed in seed_list(cfg):
            base = fit_baselines(reps, labels, cfg, seed=seed)
            row = common_row(cfg, experiment="exp14_eat", rho=rho, seed=seed,
                             split="all", n=len(reps["balanced"]))
            for method in ("shift", "eat"):
                for result in sweep_k(sae, reps, labels, cfg, method=method,
                                      feature_df=fdf, seed=seed):
                    metrics = evaluate_edit(result.reps_edit, labels, cfg, base, seed=seed)
                    metrics.update({kk: v for kk, v in result.info.items()
                                    if isinstance(v, float)})
                    write_metric_dict(writer, metrics, method=method,
                                      k=int(result.info["k"]), **row)
            LOG.info("rho=%.2f seed=%d done (shift vs eat over k grid)", rho, seed)


if __name__ == "__main__":
    main()
