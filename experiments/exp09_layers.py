"""E9: layer sweep (H6). Where concepts are readable vs where editing works.

Supports H6: the layer with the highest probe accuracy for s is not the layer
where ablation recovers the most counterfactual accuracy.
Contradicts H6: both peak at the same layer, which simplifies the story and
justifies a single-layer analysis for the rest of the paper.
Fixes the canonical layer used everywhere else - record the choice in the log.
"""
from _common import common_row, setup
from p12.activations import activation_pool
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.probes import probe_accuracy
from p12.sae import get_sae
from p12.shift import vanilla_shift
from p12.utils import LOG, write_metric_dict


def main():
    cfg, writer, args = setup("exp09_layers")
    rho = args.rho if args.rho is not None else cfg.data["rho"]
    k = cfg.selection["k_features"]
    for layer in cfg.model["layers_all"]:
        cfg.set_path("model.layer", layer)
        try:
            reps, labels, _ = prepare(cfg, rho, layer=layer)
        except FileNotFoundError:
            LOG.warning("layer %d not cached - skipping", layer)
            continue
        sae = get_sae(cfg, X_train=activation_pool(cfg, rho=rho, layer=layer))
        base = fit_baselines(reps, labels, cfg, seed=cfg.run["seed"])
        result = vanilla_shift(sae, reps, labels, cfg, k, seed=cfg.run["seed"])
        metrics = evaluate_edit(result.reps_edit, labels, cfg, base, seed=cfg.run["seed"])

        row = common_row(cfg, experiment="exp09_layers", rho=rho, seed=cfg.run["seed"],
                         split="balanced", n=len(reps["balanced"]))
        row["layer"] = layer
        probe_y = probe_accuracy(reps["balanced"], labels["balanced"]["y"],
                                 reps["balanced"], labels["balanced"]["y"], cfg)
        probe_s = probe_accuracy(reps["balanced"], labels["balanced"]["s"],
                                 reps["balanced"], labels["balanced"]["s"], cfg)
        write_metric_dict(writer, {"probe_target": probe_y, "probe_spurious": probe_s},
                          method="none", k=0, **row)
        write_metric_dict(writer, metrics, method="shift", k=k, **row)
        LOG.info("layer %d: probe_y=%.3f probe_s=%.3f recovered=%.2f",
                 layer, probe_y, probe_s, metrics.get("recovered_cf_acc", float("nan")))


if __name__ == "__main__":
    main()
