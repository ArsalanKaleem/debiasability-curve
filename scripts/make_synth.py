"""Generate the synthetic corpus for every rho in the grid.

    python scripts/make_synth.py --config configs/synth.yaml
"""
import argparse

import _path  # noqa: F401
from p12.config import add_config_args, config_from_args
from p12.data import build_synth, contingency, dataset_dir, save_splits
from p12.synth import audit
from p12.utils import LOG, set_seed, setup_logging


def main():
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    setup_logging("make_synth", cfg.run["log_dir"])
    set_seed(cfg.run["seed"])

    for rho in cfg.data["rho_grid"]:
        splits = build_synth(cfg, rho)
        out_dir = dataset_dir(cfg, rho)
        save_splits(splits, out_dir)
        stats = audit(splits)
        LOG.info("rho=%.2f -> %s", rho, out_dir)
        LOG.info("   train n=%d empirical rho=%.3f | template overlap=%d | text overlap=%d",
                 len(splits["train"]), stats["train_rho"],
                 int(stats["template_overlap"]), int(stats["text_overlap"]))
        LOG.info("   contingency (train):\n%s", contingency(splits["train"]))
    LOG.info("done. next: python scripts/cache_activations.py")


if __name__ == "__main__":
    main()
