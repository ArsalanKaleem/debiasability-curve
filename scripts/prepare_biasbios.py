"""Build rho-controlled Bias in Bios splits.

    python scripts/prepare_biasbios.py --config configs/biasbios.yaml
    python scripts/prepare_biasbios.py --config configs/civil.yaml   (CivilComments)

Needs network access on first run (HuggingFace datasets). The raw filtered frame
is cached to data/biasbios/raw.parquet so later runs are offline.
"""
import argparse

import _path  # noqa: F401
import pandas as pd
from p12.config import REPO_ROOT, add_config_args, config_from_args
from p12.data import build_biasbios, contingency, dataset_dir, load_biasbios_raw, save_splits
from p12.utils import LOG, set_seed, setup_logging


def main():
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    args = parser.parse_args()
    cfg = config_from_args(args)
    setup_logging("prepare_biasbios", cfg.run["log_dir"])
    set_seed(cfg.run["seed"])

    raw_path = REPO_ROOT / cfg.paths["data"] / cfg.data["dataset"] / "raw.parquet"
    if raw_path.exists():
        raw = pd.read_parquet(raw_path)
        LOG.info("loaded cached raw frame: %d rows", len(raw))
    elif cfg.data["dataset"] != "biasbios":
        raise FileNotFoundError(f"{raw_path} is missing; it is built once from the source data "
                                "(see the dataset's config file)")
    else:
        raw = load_biasbios_raw(cfg)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(raw_path, index=False)
        LOG.info("downloaded and cached %d rows to %s", len(raw), raw_path)
    LOG.info("cell counts:\n%s", contingency(raw))

    for rho in cfg.data["rho_grid"]:
        splits = build_biasbios(cfg, rho, raw=raw)
        save_splits(splits, dataset_dir(cfg, rho))
        emp = float((splits["train"]["y"] == splits["train"]["s"]).mean())
        LOG.info("rho=%.2f target | empirical=%.3f | train n=%d | balanced n=%d",
                 rho, emp, len(splits["train"]), len(splits["balanced"]))


if __name__ == "__main__":
    main()
