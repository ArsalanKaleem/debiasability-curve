"""Train the SAE grid (E10) and the corpus-correlation variants (E11).

    python scripts/train_saes.py --config configs/sae_grid.yaml
    python scripts/train_saes.py --config configs/sae_grid.yaml --set grid.train_corpus_rho='[0.0,0.5,1.0]'

Smallest configurations are trained first so partial results are always usable.
Existing SAEs are skipped unless --force.
"""
import argparse
import itertools
import time

import _path  # noqa: F401
import pandas as pd
from p12.activations import activation_pool
from p12.config import add_config_args, config_from_args
from p12.sae import get_sae, sae_name, sae_path
from p12.utils import LOG, ResultWriter, save_table, set_seed, set_threads, setup_logging


def main():
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = config_from_args(args)
    setup_logging("train_saes", cfg.run["log_dir"])
    set_threads(cfg.model["threads"])
    set_seed(cfg.run["seed"])

    grid = cfg.get_path("grid", {})
    widths = sorted(grid.get("width", [cfg.sae["width"]]))
    ks = sorted(grid.get("k", [cfg.sae["k"]]))
    seeds = grid.get("seed", [cfg.sae["seed"]])
    corpora = grid.get("train_corpus_rho", [cfg.sae.get("train_corpus_rho")])
    archs = grid.get("arch", [cfg.sae["arch"]])

    writer = ResultWriter(cfg.run["out_csv"], config_hash=cfg.hash, tag="sae_grid")
    rows = []
    for width, k, arch, corpus_rho, seed in itertools.product(widths, ks, archs, corpora, seeds):
        cfg.set_path("sae.width", width)
        cfg.set_path("sae.k", k)
        cfg.set_path("sae.arch", arch)
        cfg.set_path("sae.seed", seed)
        cfg.set_path("sae.train_corpus_rho", corpus_rho)
        name = sae_name(cfg, seed)
        if sae_path(cfg, seed).exists() and not args.force:
            LOG.info("skip existing %s", name)
            continue
        pool_rho = corpus_rho if corpus_rho is not None else cfg.data["rho"]
        X = activation_pool(cfg, rho=pool_rho, max_rows=cfg.sae["train_tokens"])
        start = time.time()
        sae = get_sae(cfg, X_train=X, seed=seed, force_train=args.force)
        diag = sae.diagnostics(X[:5000])
        elapsed = time.time() - start
        LOG.info("%s  l0=%.1f nmse=%.3f dead=%.2f  (%.0fs)",
                 name, diag["l0"], diag["normalized_mse"], diag["dead_fraction"], elapsed)
        rows.append({"sae": name, "width": width, "k": k, "arch": arch, "seed": seed,
                     "train_corpus_rho": corpus_rho, "seconds": elapsed, **diag})
        for metric, value in diag.items():
            writer.write(experiment="sae_grid", dataset=cfg.data["dataset"],
                         model=cfg.model["name"].split("/")[-1], layer=cfg.model["layer"],
                         sae=name, sae_seed=seed, method="train", k=k,
                         seed=seed, split="train", metric=metric, value=value)
    if rows:
        save_table(pd.DataFrame(rows), "t_sae_grid.csv")


if __name__ == "__main__":
    main()
