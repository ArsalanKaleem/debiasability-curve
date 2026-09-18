"""E8: redundancy - how much spurious signal survives trimming (C5, H3).

Procedure: remove the top-k latents, then train a FRESH probe for s on what
remains. SCR never does this, so incomplete erasure is invisible in the
published numbers.
Supports H3: residual leakage stays well above chance for k far beyond the
values used in the literature, and the redundancy index is high.
Contradicts H3: leakage collapses to chance after a handful of latents, which
would mean the spurious concept is localised and trimming is well-posed.
"""
from _common import common_row, rho_list, setup
from p12.activations import activation_pool
from p12.evaluate import prepare
from p12.metrics import redundancy_index, residual_leakage
from p12.sae import get_sae
from p12.shift import compute_feature_table, sweep_k
from p12.utils import LOG


def main():
    cfg, writer, args = setup("exp08_redundancy")
    k_grid = cfg.selection["k_grid"]
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae(cfg, X_train=activation_pool(cfg, rho=rho))
        fdf = compute_feature_table(sae, reps, labels, cfg)
        row = common_row(cfg, experiment="exp08_redundancy", rho=rho,
                         seed=cfg.run["seed"], split="balanced", n=len(reps["balanced"]))

        leakages = []
        for result in sweep_k(sae, reps, labels, cfg, k_grid=k_grid, method="shift",
                              feature_df=fdf, seed=cfg.run["seed"]):
            leak = residual_leakage(result.reps_edit, labels, cfg, seed=cfg.run["seed"])
            leakages.append(leak)
            k = int(result.info["k"])
            writer.write(metric="residual_leakage", value=leak, method="shift", k=k, **row)
            LOG.info("rho=%.2f k=%3d  residual leakage=%.3f", rho, k, leak)
        writer.write(metric="redundancy_index",
                     value=redundancy_index(k_grid, leakages), method="shift", k=-1, **row)


if __name__ == "__main__":
    main()
