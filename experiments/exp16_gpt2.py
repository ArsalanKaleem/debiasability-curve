"""E16: architecture-dependence check on a second model.

Why: every result in the paper comes from one 70M model. One data point from a
different architecture, tokenizer and training corpus is what separates
"we measured this in Pythia-70M" from "this is probably a property of the
method". It is not a claim of generality - say so in the limitations.

Runs the three core analyses (surface, purity, redundancy) on whatever model the
config names, so it also works for Pythia-160M or any other CPU-feasible model:

    python experiments/exp16_gpt2.py --config configs/gpt2.yaml
    python experiments/exp16_gpt2.py --set model.name=EleutherAI/pythia-160m --set model.layer=6

Supports generality: the same qualitative shape of the rho curve, the same sign
of the purity trend, and residual leakage that stays above chance.
Contradicts it: a different shape, which is a finding in its own right and moves
model-dependence from a limitation to a result (H8 territory).
"""
from _common import common_row, rho_list, seed_list, setup
from p12.activations import activation_pool
from p12.entanglement import overlap_top_k, set_purity
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.features import select_top_k
from p12.metrics import redundancy_index, residual_leakage
from p12.sae import get_sae
from p12.shift import compute_feature_table, rank_latents, sweep_k
from p12.utils import LOG, ensure_dir, write_metric_dict


def main():
    cfg, writer, args = setup("exp16_gpt2")
    model_tag = cfg.model["name"].split("/")[-1]
    LOG.info("second-model check: %s layer %d hook %s",
             model_tag, cfg.model["layer"], cfg.model["hook_point"])
    out_dir = ensure_dir("results/feature_tables")

    for rho in rho_list(cfg, args):
        try:
            reps, labels, _ = prepare(cfg, rho)
        except FileNotFoundError as exc:
            LOG.error("%s - cache it first: python scripts/cache_activations.py "
                      "--config configs/gpt2.yaml --layers %d", exc, cfg.model["layer"])
            continue

        sae = get_sae(cfg, X_train=activation_pool(cfg, rho=rho))
        fdf = compute_feature_table(sae, reps, labels, cfg)
        fdf.to_csv(out_dir / f"features_{model_tag}_{cfg.data['dataset']}_rho{int(rho*100):03d}.csv",
                   index=False)
        scores = rank_latents(sae, reps, labels, cfg)
        row = common_row(cfg, experiment="exp16_gpt2", rho=rho, split="all",
                         n=len(reps["balanced"]))

        # (a) the rho x k surface
        leakages = []
        for seed in seed_list(cfg):
            base = fit_baselines(reps, labels, cfg, seed=seed)
            write_metric_dict(writer, base.base, method="none", k=0, seed=seed, **row)
            for result in sweep_k(sae, reps, labels, cfg, method="shift",
                                  feature_df=fdf, seed=seed):
                metrics = evaluate_edit(result.reps_edit, labels, cfg, base, seed=seed)
                metrics.update({kk: v for kk, v in result.info.items() if isinstance(v, float)})
                write_metric_dict(writer, metrics, method="shift",
                                  k=int(result.info["k"]), seed=seed, **row)
                if seed == seed_list(cfg)[0]:
                    leakages.append(residual_leakage(result.reps_edit, labels, cfg, seed))

        # (b) purity and overlap
        summary = {"overlap_top50": overlap_top_k(fdf, 50),
                   "n_shared_latents": float((fdf["kind"] == "shared").sum()),
                   "mean_purity_active": float(fdf.loc[fdf["eligible"], "purity"].mean())}
        write_metric_dict(writer, summary, method="none", k=0, seed=-1, **row)
        for k in cfg.selection["k_grid"]:
            write_metric_dict(writer, set_purity(fdf, select_top_k(scores, k)),
                              method="shift", k=k, seed=-1, **row)

        # (c) redundancy
        for k, leak in zip(cfg.selection["k_grid"], leakages):
            writer.write(metric="residual_leakage", value=leak, method="shift",
                         k=k, seed=seed_list(cfg)[0], **row)
        writer.write(metric="redundancy_index",
                     value=redundancy_index(cfg.selection["k_grid"], leakages),
                     method="shift", k=-1, seed=-1, **row)
        LOG.info("rho=%.2f done on %s", rho, model_tag)


if __name__ == "__main__":
    main()
