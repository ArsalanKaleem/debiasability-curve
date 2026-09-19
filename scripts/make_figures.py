"""Regenerate every figure and table from results/results.csv.

    python scripts/make_figures.py

Figures never recompute anything: if a number is not in the results CSV it does
not appear in the paper. Missing experiments are skipped with a warning.
"""
import argparse
import warnings
from pathlib import Path

import _path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from p12.config import REPO_ROOT
from p12.stats import aggregate_seeds
from p12.utils import LOG, ensure_dir, save_table, setup_logging

FIGDIR = REPO_ROOT / "figures"


def _load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - run some experiments first")
    df = pd.read_csv(path)
    for col in ("rho", "value", "k", "seed"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _pick(df, experiment, metric, method=None):
    sub = df[(df.experiment == experiment) & (df.metric == metric)]
    if method is not None:
        sub = sub[sub.method == method]
    return sub


def fig_rho_curve(df):
    """F1: the curve, in two panels.

    Left panel is the RAW accuracy gain, which is defined at every rho. Right
    panel is the normalised recovered fraction, which is NaN wherever the skyline
    barely beats the baseline. The paper leads with the left panel for exactly
    that reason - the field's standard score cannot draw the low-rho half of its
    own curve.
    """
    gain = _pick(df, "exp04_rho_surface", "gain_primary")
    if gain.empty:
        gain = _pick(df, "exp04_rho_surface", "gain_cf_acc")
    ratio = _pick(df, "exp04_rho_surface", "recovered_primary")
    if ratio.empty:
        ratio = _pick(df, "exp04_rho_surface", "recovered_cf_acc")
    if gain.empty and ratio.empty:
        return LOG.warning("F1 skipped: no exp04 rows")

    floor_gain = _pick(df, "exp15_controls", "noise_gain_min_detectable")
    if not gain.empty and "dataset" in gain.columns and gain["dataset"].nunique() > 1:
        LOG.warning("F1 mixes datasets; filter results/results.csv by dataset first")
    floor_ratio = _pick(df, "exp15_controls", "noise_min_detectable")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [
        (axes[0], gain, floor_gain, "counterfactual accuracy gain", "Raw gain (always defined)"),
        (axes[1], ratio, floor_ratio, "recovered fraction", "Normalised (undefined at low rho)"),
    ]
    tables = []
    for ax, sub, floor, ylabel, title in panels:
        if sub.empty:
            ax.text(0.5, 0.5, "no data", ha="center", va="center")
            ax.set_title(title)
            continue
        best = sub.groupby(["rho", "seed"])["value"].max().reset_index()
        agg = aggregate_seeds(best.dropna(subset=["value"]), ["rho"])
        tables.append(agg.assign(metric=ylabel))
        ax.errorbar(agg["rho"], agg["mean"],
                    yerr=[agg["mean"] - agg["ci_low"], agg["ci_high"] - agg["mean"]],
                    marker="o", capsize=3, label="SHIFT (best k)")
        band = float(floor["value"].mean()) if not floor.empty else None
        if band is not None and np.isfinite(band):
            ax.axhspan(-band, band, color="grey", alpha=0.2, label="noise floor")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel("training correlation rho")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(fontsize=8)
    fig.suptitle("Correlation-debiasability curve")
    fig.tight_layout()
    fig.savefig(FIGDIR / "f1_rho_curve.png", dpi=300)
    plt.close(fig)
    if tables:
        save_table(pd.concat(tables, ignore_index=True), "t1_rho_curve.csv")


def fig_rho_k_heatmap(df):
    """F2: the full (rho, k) surface."""
    sub = _pick(df, "exp04_rho_surface", "recovered_cf_acc")
    if sub.empty:
        return LOG.warning("F2 skipped")
    pivot = sub.pivot_table(index="k", columns="rho", values="value", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(pivot.values, aspect="auto", origin="lower", cmap="RdBu_r",
                   vmin=-np.nanmax(np.abs(pivot.values)), vmax=np.nanmax(np.abs(pivot.values)))
    ax.set_xticks(range(len(pivot.columns)), [f"{c:g}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), pivot.index)
    ax.set_xlabel("rho")
    ax.set_ylabel("latents removed (k)")
    ax.set_title("Recovered fraction")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGDIR / "f2_rho_k_surface.png", dpi=300)
    plt.close(fig)


def fig_methods(df):
    """F3: all methods at matched budget, per rho."""
    sub = _pick(df, "exp13_baselines", "primary_acc")
    if sub.empty:
        sub = _pick(df, "exp13_baselines", "cf_acc")
    if sub.empty:
        return LOG.warning("F3 skipped")
    agg = aggregate_seeds(sub, ["rho", "method"])
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for method, grp in agg.groupby("method"):
        grp = grp.sort_values("rho")
        ax.errorbar(grp["rho"], grp["mean"],
                    yerr=[grp["mean"] - grp["ci_low"], grp["ci_high"] - grp["mean"]],
                    marker="o", capsize=2, label=method)
    ax.set_xlabel("rho")
    ax.set_ylabel("counterfactual accuracy")
    ax.set_title("Matched-budget comparison")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "f3_methods.png", dpi=300)
    plt.close(fig)
    save_table(agg, "t2_methods.csv")


def fig_feature_scatter():
    """F4: target vs spurious information, one point per latent."""
    files = sorted((REPO_ROOT / "results/feature_tables").glob("features_*.csv"))
    if not files:
        return LOG.warning("F4 skipped: no feature tables")
    fig, axes = plt.subplots(1, min(3, len(files)), figsize=(4 * min(3, len(files)), 3.6),
                             squeeze=False)
    for ax, path in zip(axes[0], files[-3:]):
        fdf = pd.read_csv(path)
        act = fdf[fdf["eligible"]]
        for kind, colour in [("target", "tab:blue"), ("spurious", "tab:red"),
                             ("shared", "tab:purple")]:
            part = act[act["kind"] == kind]
            ax.scatter(part["mi_y"], part["mi_s"], s=8, alpha=0.6, label=kind, c=colour)
        ax.set_xlabel("I(z; y)")
        ax.set_ylabel("I(z; s)")
        ax.set_title(path.stem.replace("features_", ""))
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "f4_feature_scatter.png", dpi=300)
    plt.close(fig)


def fig_purity_vs_rho(df):
    """F5: set purity of the selected latents as rho rises."""
    sub = _pick(df, "exp06_purity", "set_purity")
    if sub.empty:
        return LOG.warning("F5 skipped")
    agg = sub.groupby(["rho", "k"])["value"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, grp in agg.groupby("k"):
        ax.plot(grp["rho"], grp["value"], marker="o", label=f"k={int(k)}")
    ax.set_xlabel("rho")
    ax.set_ylabel("set purity of selected latents")
    ax.set_title("Does the selected set get less pure as correlation rises?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "f5_purity_vs_rho.png", dpi=300)
    plt.close(fig)


def fig_redundancy(df):
    """F7: residual spurious decodability after removing k latents."""
    sub = _pick(df, "exp08_redundancy", "residual_leakage")
    if sub.empty:
        return LOG.warning("F7 skipped")
    fig, ax = plt.subplots(figsize=(6, 4))
    for rho, grp in sub.groupby("rho"):
        grp = grp.sort_values("k")
        ax.plot(grp["k"], grp["value"], marker="o", label=f"rho={rho:g}")
    ax.axhline(0.5, color="black", ls="--", lw=0.8, label="chance")
    ax.set_xscale("log")
    ax.set_xlabel("latents removed (k)")
    ax.set_ylabel("spurious accuracy of a fresh probe")
    ax.set_title("Residual leakage: how distributed is the spurious concept?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "f7_redundancy.png", dpi=300)
    plt.close(fig)


def fig_causal_quadrants():
    """F6: per-latent causal effects, four quadrants."""
    files = sorted((REPO_ROOT / "results/causal").glob("causal_*.csv"))
    if not files:
        return LOG.warning("F6 skipped")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sc = ax.scatter(df["d_spurious"], df["d_target"], c=df["E"], cmap="coolwarm",
                    s=22, vmin=0, vmax=1)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("change in spurious decodability")
    ax.set_ylabel("change in target accuracy")
    ax.set_title("Single-latent ablation effects (colour = E(f))")
    fig.colorbar(sc, ax=ax, label="E(f)")
    fig.tight_layout()
    fig.savefig(FIGDIR / "f6_causal_quadrants.png", dpi=300)
    plt.close(fig)


def fig_layers(df):
    """F11: probing vs editing across layers."""
    probe_y = _pick(df, "exp09_layers", "probe_target")
    probe_s = _pick(df, "exp09_layers", "probe_spurious")
    rec = _pick(df, "exp09_layers", "recovered_cf_acc")
    if probe_y.empty:
        return LOG.warning("F11 skipped")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(probe_y["layer"], probe_y["value"], marker="o", label="probe: target")
    ax.plot(probe_s["layer"], probe_s["value"], marker="s", label="probe: spurious")
    if not rec.empty:
        ax2 = ax.twinx()
        ax2.plot(rec["layer"], rec["value"], marker="^", color="tab:green",
                 label="recovered fraction")
        ax2.set_ylabel("recovered fraction")
    ax.set_xlabel("layer")
    ax.set_ylabel("probe accuracy")
    ax.set_title("Best probing layer is not necessarily the best editing layer")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIGDIR / "f11_layers.png", dpi=300)
    plt.close(fig)


def fig_seed_stability(df):
    """F8: reproducibility of the debiasing decision across SAE seeds."""
    overlap = _pick(df, "exp12_seed_stability", "selection_overlap_mean")
    spread = _pick(df, "exp12_seed_stability", "recovered_std_across_sae_seeds")
    if overlap.empty:
        return LOG.warning("F8 skipped")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(overlap["rho"], overlap["value"], marker="o", label="selection overlap (Jaccard)")
    if not spread.empty:
        ax.plot(spread["rho"], spread["value"], marker="s",
                label="std of recovered fraction across SAE seeds")
    ax.set_xlabel("rho")
    ax.set_ylabel("value")
    ax.set_title("Is the debiasing decision reproducible?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "f8_seed_stability.png", dpi=300)
    plt.close(fig)


def fig_ablation_modes(df):
    """F9: does the ablation mode change the conclusion? (exp17)"""
    sub = _pick(df, "exp17_ablation_mode", "cf_acc")
    if sub.empty:
        return LOG.warning("F9 skipped")
    agg = sub.groupby(["rho", "k", "method"])["value"].mean().reset_index()
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for (method), grp in agg.groupby("method"):
        grp = grp.sort_values("k")
        for rho, g2 in grp.groupby("rho"):
            ax.plot(g2["k"], g2["value"], marker="o",
                    label=f"{method} (rho={rho:g})", alpha=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("latents removed (k)")
    ax.set_ylabel("counterfactual accuracy")
    ax.set_title("Ablation mode: zero vs mean vs dropping the SAE error")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGDIR / "f9_ablation_modes.png", dpi=300)
    plt.close(fig)


def fig_second_model(df):
    """F10: the same curve on a second architecture (exp16)."""
    primary = _pick(df, "exp04_rho_surface", "recovered_cf_acc")
    second = _pick(df, "exp16_gpt2", "recovered_cf_acc")
    if second.empty:
        return LOG.warning("F10 skipped")
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, sub in [("primary model", primary), ("second model", second)]:
        if sub.empty:
            continue
        best = sub.groupby(["rho", "seed"])["value"].max().reset_index()
        agg = aggregate_seeds(best, ["rho"])
        ax.errorbar(agg["rho"], agg["mean"],
                    yerr=[agg["mean"] - agg["ci_low"], agg["ci_high"] - agg["mean"]],
                    marker="o", capsize=3, label=name)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("rho")
    ax.set_ylabel("recovered fraction")
    ax.set_title("Architecture dependence")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGDIR / "f10_second_model.png", dpi=300)
    plt.close(fig)


def fig_prediction():
    """F12: which pre-intervention quantity predicts ablation damage?"""
    path = REPO_ROOT / "tables/t_prediction.csv"
    if not path.exists():
        return LOG.warning("F12 skipped: run exp18_prediction.py")
    tab = pd.read_csv(path)
    tab = tab[tab["rho"] == "all"]
    if tab.empty:
        return LOG.warning("F12 skipped: no pooled rows")
    fig, ax = plt.subplots(figsize=(6.5, 4))
    outcomes = tab["outcome"].unique()
    width = 0.8 / max(len(outcomes), 1)
    predictors = tab["predictor"].unique()
    x = np.arange(len(predictors))
    for i, outcome in enumerate(outcomes):
        sub = tab[tab["outcome"] == outcome].set_index("predictor").reindex(predictors)
        err = [sub["pearson"] - sub["ci_low"], sub["ci_high"] - sub["pearson"]]
        ax.bar(x + i * width, sub["pearson"], width, yerr=err, capsize=3, label=outcome)
    ax.set_xticks(x + width * (len(outcomes) - 1) / 2, predictors, rotation=20)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Pearson r with measured ablation effect")
    ax.set_title("Pre-intervention predictors (does E(f) beat attribution?)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "f12_prediction.png", dpi=300)
    plt.close(fig)


def fig_concept_geometry(df):
    """F13: how much of the concept direction the top-k atoms actually span."""
    sub = df[(df.experiment == "exp19_concept_geometry")]
    if sub.empty:
        return LOG.warning("F13 skipped: run exp19_concept_geometry.py")
    rows = []
    for _, r in sub.iterrows():
        name = str(r["metric"])
        if "_residual_k" not in name:
            continue
        concept, k = name.split("_residual_k")
        rows.append({"concept": concept.replace("_null", " (null)"),
                     "k": int(k), "residual": r["value"]})
    if not rows:
        return LOG.warning("F13 skipped: no residual rows")
    tab = pd.DataFrame(rows).groupby(["concept", "k"])["residual"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for concept, grp in tab.groupby("concept"):
        grp = grp.sort_values("k")
        style = "--" if "null" in concept else "-"
        ax.plot(grp["k"], grp["residual"], style, marker="o", label=concept)
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("dictionary atoms available to the intervention (k)")
    ax.set_ylabel("fraction of the concept direction remaining")
    ax.set_title("Is the concept sparse in the SAE dictionary?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGDIR / "f13_concept_geometry.png", dpi=300)
    plt.close(fig)
    save_table(tab, "t_concept_geometry.csv")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results/results.csv")
    args = parser.parse_args()
    setup_logging("make_figures")
    ensure_dir("figures")
    ensure_dir("tables")
    df = _load(REPO_ROOT / args.results)
    LOG.info("loaded %d result rows from %d experiments", len(df), df.experiment.nunique())

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig_rho_curve(df)
        fig_rho_k_heatmap(df)
        fig_methods(df)
        fig_feature_scatter()
        fig_purity_vs_rho(df)
        fig_causal_quadrants()
        fig_redundancy(df)
        fig_layers(df)
        fig_seed_stability(df)
        fig_ablation_modes(df)
        fig_second_model(df)
        fig_prediction()
        fig_concept_geometry(df)
    LOG.info("figures written to %s", FIGDIR)


if __name__ == "__main__":
    main()
