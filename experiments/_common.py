"""Shared bootstrap for every experiment entry point.

Usage inside an experiment:

    from _common import setup
    cfg, writer, args = setup("exp04_rho_surface")

Every experiment then writes rows through `writer` and nothing else. Keeping IO
in one place is what makes `scripts/make_figures.py` possible.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from p12.config import add_config_args, config_from_args  # noqa: E402
from p12.utils import LOG, ResultWriter, describe_env, set_seed, set_threads, setup_logging  # noqa: E402


def setup(name: str, extra_args=None):
    parser = argparse.ArgumentParser(description=name)
    add_config_args(parser)
    parser.add_argument("--rho", type=float, default=None, help="single rho (default: sweep the grid)")
    parser.add_argument("--layer", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    for spec in (extra_args or []):
        parser.add_argument(*spec[0], **spec[1])
    args = parser.parse_args()

    cfg = config_from_args(args)
    if args.rho is not None:
        cfg.set_path("data.rho", args.rho)
        cfg.set_path("data.rho_grid", [args.rho])
    if args.layer is not None:
        cfg.set_path("model.layer", args.layer)
    if args.seeds:
        cfg.set_path("run.seeds", list(args.seeds))
    cfg.set_path("run.tag", cfg.get_path("run.tag") or name)

    setup_logging(name, cfg.run["log_dir"])
    set_threads(cfg.model["threads"])
    set_seed(cfg.run["seed"])
    LOG.info("=== %s === config %s", name, cfg.hash)
    LOG.info("env: %s", describe_env())
    cfg.save(REPO_ROOT / "logs" / f"{name}_{cfg.hash}.yaml")

    writer = ResultWriter(cfg.run["out_csv"], config_hash=cfg.hash, tag=cfg.run["tag"])
    return cfg, writer, args


def rho_list(cfg, args):
    return [args.rho] if args.rho is not None else list(cfg.data["rho_grid"])


def seed_list(cfg):
    return list(cfg.run["seeds"])


def common_row(cfg, **kwargs):
    row = {
        "dataset": cfg.data["dataset"],
        "model": cfg.model["name"].split("/")[-1],
        "layer": cfg.model["layer"],
        "sae": f"{cfg.sae['arch']}_w{cfg.sae['width']}_k{cfg.sae['k']}",
        "sae_seed": cfg.sae["seed"],
    }
    row.update(kwargs)
    return row
