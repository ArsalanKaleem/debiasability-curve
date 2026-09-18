"""DEV ONLY: fill the activation cache with synthetic vectors so the pipeline can
be exercised without downloading a model. Never use for real results.

    python scripts/fake_cache.py --set data.rho_grid='[0.5,0.9,1.0]'
"""
import argparse

import _path  # noqa: F401
import numpy as np
from p12.activations import cache_path
from p12.config import add_config_args, config_from_args
from p12.data import load_splits
from p12.utils import LOG, setup_logging


def main():
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--dim", type=int, default=64)
    args = parser.parse_args()
    cfg = config_from_args(args)
    setup_logging("fake_cache", cfg.run["log_dir"])
    rng = np.random.default_rng(0)
    d = args.dim

    for rho in cfg.data["rho_grid"]:
        splits = load_splits(cfg, rho)
        for name, df in splits.items():
            y = df["y"].to_numpy()
            s = df["s"].to_numpy()
            n = len(df)
            X = (rng.normal(size=(n, d)) * 0.5).astype(np.float32)
            X[:, 0] += 2.0 * y            # target direction
            X[:, 1] += 2.0 * s            # spurious direction
            X[:, 2] += 1.0 * y + 1.0 * s  # entangled direction
            X[:, 3] += 1.2 * s            # redundant spurious copy
            path = cache_path(cfg, name, cfg.model["layer"], rho)
            if path.exists() and np.load(path).shape[1] != d:
                raise SystemExit(
                    f"REFUSING to overwrite {path.name}: it has "
                    f"{np.load(path).shape[1]} dims, not {d}. That looks like a REAL "
                    "activation cache. Delete data/cache yourself if you meant to.")
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, X.astype(np.float16))
            LOG.info("fake cache %s (%d x %d)", path.name, n, d)


if __name__ == "__main__":
    main()
