"""Cache pooled activations. The only expensive step in the project.

    python scripts/cache_activations.py --layers 3
    python scripts/cache_activations.py --layers 0 1 2 3 4 5 --set data.dataset=biasbios

One layer at a time, float16 on disk. Re-runs are no-ops unless --overwrite.
"""
import argparse
import time

import _path  # noqa: F401
from p12.activations import build_cache, release_model
from p12.config import add_config_args, config_from_args
from p12.utils import LOG, peak_ram_mb, set_seed, set_threads, setup_logging


def main():
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--layers", type=int, nargs="*", default=None)
    parser.add_argument("--rhos", type=float, nargs="*", default=None)
    parser.add_argument("--hooks", nargs="*", default=None,
                        choices=["resid", "mlp", "attn"],
                        help="hook points to cache (default: model.hook_point)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = config_from_args(args)
    setup_logging("cache_activations", cfg.run["log_dir"])
    set_threads(cfg.model["threads"])
    set_seed(cfg.run["seed"])

    rhos = args.rhos if args.rhos else cfg.data["rho_grid"]
    layers = args.layers if args.layers else [cfg.model["layer"]]
    hooks = args.hooks if args.hooks else [cfg.model["hook_point"]]
    for rho in rhos:
        for layer in layers:
            for hook in hooks:
                start = time.time()
                build_cache(cfg, rho=rho, layers=[layer], overwrite=args.overwrite, hook=hook)
                LOG.info("rho=%.2f layer=%d hook=%s cached in %.1fs (peak RAM %.0f MB)",
                         rho, layer, hook, time.time() - start, peak_ram_mb())
    release_model()        # free the GPU before the process exits
    LOG.info("done. next: python experiments/exp01_baseline.py")


if __name__ == "__main__":
    main()
