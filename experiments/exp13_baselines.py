"""E13: matched-budget comparison against non-SAE erasure (H8).

Why: SAE probes have been shown to lose to simple baselines on probing tasks.
If LEACE or INLP matches SAE trimming at every rho, the SAE contributes nothing
here and the paper must say so.
Supports H8: linear erasure matches or beats trimming at most rho.
Contradicts H8: trimming wins somewhere outside the noise floor - which would be
the strongest positive result available at this scale.
"""
from _common import common_row, rho_list, seed_list, setup
from p12.activations import activation_pool
from p12.erasure import fit_eraser
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.features import matched_neurons
from p12.interventions import ablate_neurons
from p12.sae import get_sae
from p12.shift import random_trim, vanilla_shift
from p12.utils import LOG, write_metric_dict


def main():
    cfg, writer, args = setup("exp13_baselines")
    methods = cfg.get_path("baselines", ["none", "leace", "inlp", "meandiff",
                                         "neuron_ablate", "random_latents", "shift"])
    k = cfg.selection["k_features"]
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae(cfg, X_train=activation_pool(cfg, rho=rho))
        for seed in seed_list(cfg):
            base = fit_baselines(reps, labels, cfg, seed=seed)
            row = common_row(cfg, experiment="exp13_baselines", rho=rho, seed=seed,
                             split="all", n=len(reps["balanced"]))
            for method in methods:
                if method == "none":
                    edited = {kk: v.copy() for kk, v in reps.items()}
                elif method in ("leace", "inlp", "meandiff"):
                    eraser = fit_eraser(method, reps["balanced"], labels["balanced"]["s"],
                                        cfg=cfg, seed=seed,
                                        n_iters=cfg.get_path("inlp.n_iters", 10))
                    edited = eraser.apply_all(reps)
                elif method == "neuron_ablate":
                    dims = matched_neurons(base.base_probe, k)
                    edited = {kk: ablate_neurons(v, dims) for kk, v in reps.items()}
                elif method == "random_latents":
                    edited = random_trim(sae, reps, cfg, k, seed=seed).reps_edit
                elif method == "shift":
                    edited = vanilla_shift(sae, reps, labels, cfg, k, seed=seed).reps_edit
                else:
                    raise ValueError(method)
                metrics = evaluate_edit(edited, labels, cfg, base, seed=seed)
                write_metric_dict(writer, metrics, method=method, k=k, **row)
                LOG.info("rho=%.2f seed=%d %-14s cf=%.3f rec=%+.2f leak=%.3f ret=%.3f",
                         rho, seed, method, metrics.get("cf_acc", float("nan")),
                         metrics.get("recovered_cf_acc", float("nan")),
                         metrics.get("residual_leakage", float("nan")),
                         metrics.get("target_retention", float("nan")))


if __name__ == "__main__":
    main()
