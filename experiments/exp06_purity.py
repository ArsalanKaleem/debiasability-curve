"""E6: per-latent statistics, purity, entanglement, and their trend in rho (C2, H2).

Supports H2: set purity of the selected latents falls as rho rises.
Contradicts H2: purity is flat, which would mean failures are not an
entanglement phenomenon and would redirect the mechanism story to redundancy.
Also writes the full feature table per rho for the appendix.
"""
from _common import common_row, rho_list, setup
from p12.activations import activation_pool
from p12.entanglement import overlap_top_k, set_purity, split_half_stability
from p12.evaluate import prepare
from p12.sae import get_sae
from p12.shift import compute_feature_table, rank_latents
from p12.features import select_top_k
from p12.utils import LOG, ensure_dir, write_metric_dict


def main():
    cfg, writer, args = setup("exp06_purity")
    out_dir = ensure_dir("results/feature_tables")
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae(cfg, X_train=activation_pool(cfg, rho=rho))
        fdf = compute_feature_table(sae, reps, labels, cfg)
        fdf.to_csv(out_dir / f"features_{cfg.data['dataset']}_rho{int(rho*100):03d}.csv", index=False)

        scores = rank_latents(sae, reps, labels, cfg)
        row = common_row(cfg, experiment="exp06_purity", rho=rho, seed=cfg.run["seed"],
                         split="balanced", n=len(reps["balanced"]))
        summary = {
            "n_active": float(fdf["eligible"].sum()),
            "n_spurious_latents": float((fdf["kind"] == "spurious").sum()),
            "n_target_latents": float((fdf["kind"] == "target").sum()),
            "n_shared_latents": float((fdf["kind"] == "shared").sum()),
            "overlap_top50": overlap_top_k(fdf, 50),
            "mean_purity_active": float(fdf.loc[fdf["eligible"], "purity"].mean()),
            "split_half_stability": split_half_stability(
                sae.encode(reps["balanced"]), labels["balanced"]["y"],
                labels["balanced"]["s"], cfg),
        }
        write_metric_dict(writer, summary, method="none", k=0, **row)
        for k in cfg.selection["k_grid"]:
            sel = select_top_k(scores, k)
            write_metric_dict(writer, set_purity(fdf, sel), method="shift", k=k, **row)
        LOG.info("rho=%.2f  active=%d shared=%d overlap50=%.2f stability=%.2f",
                 rho, int(summary["n_active"]), int(summary["n_shared_latents"]),
                 summary["overlap_top50"], summary["split_half_stability"])


if __name__ == "__main__":
    main()
