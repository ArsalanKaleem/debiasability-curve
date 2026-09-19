"""E19: is the spurious concept sparse in the SAE dictionary? (novel)

Why this experiment exists
--------------------------
Two measured facts sit in tension: a rank-1 linear projection removes the
spurious concept almost completely, while ablating 200 SAE latents does not.
Those are only compatible if the concept direction is not a sparse combination
of decoder atoms. This experiment measures that geometry directly - no probe
retraining, no accuracy, no intervention - and so gives an a priori bound on how
well ANY top-k latent ablation could work, whatever the selection rule.

Hypothesis (H9): the spurious direction requires far more dictionary atoms than
the feature budgets used in the SHIFT/SCR literature (k <= 200), and its
residual at those budgets is close to the random-direction null.

Supports H9: k-term residual near 1.0 at k <= 200 and atoms_for_90 in the
hundreds, while a rank-1 projection removes the concept. The failure of trimming
is then geometric, not a matter of picking better latents.

Contradicts H9: the direction is captured by tens of atoms. Then trimming SHOULD
work at literature budgets, and its failure is about selection or about
activation-weighting - a different and equally publishable story.

Control: the TARGET direction is profiled identically. If both concepts are
equally smeared, the dictionary simply is not aligned with either, which is a
statement about SAEs rather than about this concept pair.
"""
from _common import common_row, rho_list, setup
from p12.evaluate import prepare
from p12.geometry import concept_directions, concept_geometry
from p12.sae import get_sae_for_run
from p12.utils import LOG, write_metric_dict


def main():
    cfg, writer, args = setup("exp19_concept_geometry",
                              extra_args=[(["--n-random"], {"type": int, "default": 20})])
    k_grid = list(cfg.selection["k_grid"])

    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae_for_run(cfg)
        directions = concept_directions(reps, labels, cfg, seed=cfg.run["seed"])

        row = common_row(cfg, experiment="exp19_concept_geometry", rho=rho,
                         seed=cfg.run["seed"], split="balanced", method="geometry",
                         k=0, n=sae.W_dec.shape[1])
        for name, w in directions.items():
            stats = concept_geometry(w, sae.W_dec, k_grid, name=name,
                                     n_random=args.n_random, seed=cfg.run["seed"])
            write_metric_dict(writer, stats, **row)
            LOG.info("rho=%.2f %-15s maxcos=%.3f (null %.3f)  PR=%.0f  "
                     "atoms50=%d atoms90=%d  residual@k=%d: %.3f (null %.3f)",
                     rho, name,
                     stats[f"{name}_max_alignment"], stats[f"{name}_null_max_alignment"],
                     stats[f"{name}_participation_ratio"],
                     int(stats[f"{name}_atoms_for_50"]), int(stats[f"{name}_atoms_for_90"]),
                     k_grid[-1],
                     stats.get(f"{name}_residual_k{k_grid[-1]}", float("nan")),
                     stats.get(f"{name}_null_residual_k{k_grid[-1]}", float("nan")))
        # The dictionary does not depend on rho (one fixed reference SAE), so one
        # pass is enough unless the SAE itself is varied; later rho rows are kept
        # for a uniform results schema.


if __name__ == "__main__":
    main()
