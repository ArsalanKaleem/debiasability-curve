"""E1/E2: biased probe and skyline, per rho. No intervention.

Why: establishes that the task has a shortcut to remove and quantifies how much
the classifier uses it. Without this, no later number is interpretable.
Supports H1 setup: counterfactual accuracy should fall as rho rises.
"""
from _common import common_row, rho_list, seed_list, setup
from p12.evaluate import fit_baselines, prepare
from p12.utils import LOG, write_metric_dict


def main():
    cfg, writer, args = setup("exp01_baseline")
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        for seed in seed_list(cfg):
            base = fit_baselines(reps, labels, cfg, seed=seed)
            row = common_row(cfg, experiment="exp01_baseline", rho=rho, seed=seed,
                             method="none", k=0, split="all",
                             n=len(reps.get("balanced", [])))
            write_metric_dict(writer, base.base, **row)
            write_metric_dict(writer, {f"skyline_{k}": v for k, v in base.skyline.items()}, **row)
            LOG.info("rho=%.2f seed=%d  iid=%.3f cf=%.3f bal=%.3f leak=%.3f",
                     rho, seed, base.base.get("iid_acc", float("nan")),
                     base.base.get("cf_acc", float("nan")),
                     base.base.get("balanced_acc", float("nan")),
                     base.base.get("residual_leakage", float("nan")))


if __name__ == "__main__":
    main()
