"""E12: does the debiasing DECISION reproduce across SAE seeds? (C4, H5)

Why this matters: SAEs trained on the same data with different seeds learn
different features. Nobody has checked whether the downstream intervention -
which latents get ablated, and how much accuracy is recovered - is stable.
Supports H5: low Jaccard overlap between selected sets, with outcome variance
smaller than selection variance (many latent sets, one effect).
Contradicts H5: near-identical selections, which would mean published
single-SAE numbers are reproducible in principle.
"""
from itertools import combinations

from _common import common_row, rho_list, setup
from p12.evaluate import evaluate_edit, fit_baselines, prepare
from p12.features import selection_overlap
from p12.sae import get_sae_for_run
from p12.shift import compute_feature_table, vanilla_shift
from p12.utils import LOG
import numpy as np


def main():
    cfg, writer, args = setup("exp12_seed_stability",
                              extra_args=[(["--sae-seeds"], {"type": int, "nargs": "*",
                                                            "default": [0, 1, 2]})])
    k = cfg.selection["k_features"]
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        base = fit_baselines(reps, labels, cfg, seed=cfg.run["seed"])
        row = common_row(cfg, experiment="exp12_seed_stability", rho=rho,
                         split="balanced", n=len(reps["balanced"]))

        selections, recoveries = {}, {}
        for sae_seed in args.sae_seeds:
            cfg.set_path("sae.seed", sae_seed)
            sae = get_sae_for_run(cfg, seed=sae_seed)
            fdf = compute_feature_table(sae, reps, labels, cfg)
            result = vanilla_shift(sae, reps, labels, cfg, k, feature_df=fdf,
                                   seed=cfg.run["seed"])
            metrics = evaluate_edit(result.reps_edit, labels, cfg, base, seed=cfg.run["seed"])
            selections[sae_seed] = result.latents
            # Use the RAW gain, not the ratio: the ratio is undefined wherever the
            # skyline barely beats the baseline, which made the seed spread NaN
            # at exactly the low-rho levels we wanted to compare.
            recoveries[sae_seed] = metrics.get("gain_primary", np.nan)
            writer.write(metric="gain_primary", value=recoveries[sae_seed],
                         method="shift", k=k, seed=sae_seed, sae_seed=sae_seed,
                         **{kk: vv for kk, vv in row.items() if kk != "sae_seed"})

        overlaps = [selection_overlap(selections[a], selections[b])
                    for a, b in combinations(args.sae_seeds, 2)]
        spread = float(np.nanstd(list(recoveries.values())))
        writer.write(metric="selection_overlap_mean", value=float(np.mean(overlaps)),
                     method="shift", k=k, seed=-1, **row)
        writer.write(metric="gain_std_across_sae_seeds", value=spread,
                     method="shift", k=k, seed=-1, **row)
        LOG.info("rho=%.2f  mean Jaccard overlap=%.3f  accuracy-gain spread=%.3f",
                 rho, float(np.mean(overlaps)), spread)


if __name__ == "__main__":
    main()
