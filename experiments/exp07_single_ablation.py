"""E7: causal effect of ablating each top latent alone (C2, and input to E18).

Why: attribution and mutual information are associational. Ablation gives an
interventional measurement of what each latent is doing for each concept.
Supports the four-quadrant picture: some latents move only spurious
decodability, some only target accuracy, some both.
Language discipline: this licenses interventional claims, not counterfactual ones.
"""
from _common import common_row, rho_list, setup
from p12.activations import activation_pool
from p12.evaluate import prepare
from p12.features import select_top_k
from p12.interventions import single_latent_effects
from p12.sae import get_sae
from p12.shift import compute_feature_table, rank_latents
from p12.utils import LOG, ensure_dir
import pandas as pd


def main():
    cfg, writer, args = setup("exp07_single_ablation",
                             extra_args=[(["--top"], {"type": int, "default": 40})])
    out_dir = ensure_dir("results/causal")
    for rho in rho_list(cfg, args):
        reps, labels, _ = prepare(cfg, rho)
        sae = get_sae(cfg, X_train=activation_pool(cfg, rho=rho))
        fdf = compute_feature_table(sae, reps, labels, cfg)
        scores = rank_latents(sae, reps, labels, cfg)
        top = select_top_k(scores, args.top)

        rows, base = single_latent_effects(reps, sae, top, labels, cfg, seed=cfg.run["seed"])
        df = pd.DataFrame(rows).merge(
            fdf[["latent", "E", "purity", "mi_y", "mi_s", "rate", "kind"]], on="latent", how="left")
        df["attribution"] = scores[df["latent"].to_numpy()]
        df["rho"] = rho
        df.to_csv(out_dir / f"causal_{cfg.data['dataset']}_rho{int(rho*100):03d}.csv", index=False)

        row = common_row(cfg, experiment="exp07_single_ablation", rho=rho,
                         seed=cfg.run["seed"], split="balanced", n=len(top))
        writer.write(metric="base_target_acc", value=base["base_target"], method="none", k=0, **row)
        writer.write(metric="base_spurious_acc", value=base["base_spurious"], method="none", k=0, **row)
        for _, r in df.iterrows():
            writer.write(metric="d_target", value=r["d_target"], method=f"ablate_latent_{int(r['latent'])}",
                         k=1, **row)
            writer.write(metric="d_spurious", value=r["d_spurious"],
                         method=f"ablate_latent_{int(r['latent'])}", k=1, **row)
        LOG.info("rho=%.2f  mean d_target=%+.4f  mean d_spurious=%+.4f",
                 rho, df["d_target"].mean(), df["d_spurious"].mean())


if __name__ == "__main__":
    main()
