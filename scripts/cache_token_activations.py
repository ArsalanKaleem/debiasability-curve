"""Cache token-level activations for SAE training.

    python scripts/cache_token_activations.py --set "data.dataset=biasbios"

Same forward passes as scripts/cache_activations.py, but keeps every non-padding
token instead of one pooled vector per document. Only the SAE's training data
changes; probes and evaluation still use pooled representations.
"""
import argparse
import time

import _path  # noqa: F401
from p12.activations import build_token_cache
from p12.config import add_config_args, config_from_args
from p12.sae import training_corpus_rho
from p12.utils import LOG, set_seed, set_threads, setup_logging


def main():
    parser = argparse.ArgumentParser()
    add_config_args(parser)
    parser.add_argument("--max-vectors", type=int, default=400_000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    cfg = config_from_args(args)
    setup_logging("cache_token_activations", cfg.run["log_dir"])
    set_threads(cfg.model["threads"])
    set_seed(cfg.run["seed"])

    rho = training_corpus_rho(cfg)     # only the reference corpus trains the SAE
    start = time.time()
    path = build_token_cache(cfg, rho=rho, max_vectors=args.max_vectors,
                             overwrite=args.overwrite)
    LOG.info("token pool cached to %s in %.0fs", path.name, time.time() - start)
    LOG.info("next: delete saes/ and re-run exp15/exp04 - dictionaries will "
             "retrain on tokens and land under new '_tok_' filenames")


if __name__ == "__main__":
    main()
