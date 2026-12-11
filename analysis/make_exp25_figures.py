#!/usr/bin/env python3
"""Figures and tables for exp25 (E2 k rule and Pareto front, E3 other bases, E4 capture).

    python analysis/make_exp25_figures.py [--res results/exp25]

Writes figures/exp25/*.{pdf,png} and tables/exp25/*.{csv,md}.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures" / "exp25"
TAB = ROOT / "tables" / "exp25"
SETTINGS = [
    ("biasbios_pythia-70m-deduped", "Pythia-70M, Bias in Bios (our SAEs)"),
    ("biasbios_pythia-70m-deduped_saebench", "Pythia-70M, Bias in Bios (SAEBench SAEs)"),
    ("synth_pythia-70m-deduped", "Pythia-70M, synthetic (our SAEs)"),
]
LABEL = dict(SETTINGS)
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed categorical order
GRAY = "#8a8a8a"
BUDGETS = (1.0, 2.5, 5.0)   # retention cost budgets, points of profession accuracy

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.5,
    "lines.markersize": 3.5, "pdf.fonttype": 42, "savefig.dpi": 200,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def md(df, name, floatfmt=".3f"):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / f"{name}.csv", index=False)

    def cell(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else format(x, floatfmt)
        return str(x)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(x) for x in r) + " |" for r in df.itertuples(index=False)]
    (TAB / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def with_cost(df, key):
    """Add retention cost (points) relative to the unedited row of the same rep and n."""
    base = df[df[key] == "none"][["rep", "n", "retain"]].rename(columns={"retain": "retain0"})
    out = df.merge(base, on=["rep", "n"], how="left")
    out["cost"] = (out["retain0"] - out["retain"]) * 100
    return out


# ----------------------------------------------------------------------------- E2
def k_rules(kg):
    """Choose k per (rep, n) from label-only quantities; report held-out outcome."""
    a = kg[kg.method == "atomspan"]
    rows = []
    for (rep, n), g in a.groupby(["rep", "n"]):
        g = g.sort_values("k")
        pick = {}
        for t in (0.7, 0.8, 0.9):
            ok = g[g.capture_w >= t]
            pick[f"capture_w >= {t}"] = ok.k.min() if len(ok) else g.k.max()
        if g.cv_leak.notna().all():
            m = g.cv_leak.min()
            pick["cv: smallest k within 0.02 of min cv leak"] = g[g.cv_leak <= m + 0.02].k.min()
        d = 512
        kk = g.k.to_numpy()
        pick["k = d/4 (nearest grid)"] = kk[np.argmin(np.abs(kk - d / 4))]
        pick["fixed k = 200"] = 200
        for b in BUDGETS:   # oracle: uses held-out profession labels, reference only
            ok = g[g.cost <= b]
            pick[f"oracle: min leak, cost <= {b}"] = ok.loc[ok.leak.idxmin(), "k"] if len(ok) else np.nan
        for rule, k in pick.items():
            r = g[g.k == k]
            if len(r):
                rows.append(dict(rep=rep, n=n, rule=rule, k=k, leak=r.leak.iloc[0], cost=r.cost.iloc[0]))
    return pd.DataFrame(rows)


def pareto_front(df, key, families, n):
    """Per family: mean leak and mean cost per k at fixed n."""
    d = df[(df.n == n) & df[key].isin(families)]
    return d.groupby([key, "k"])[["leak", "cost"]].mean().reset_index()


def best_under_budget(front, key):
    rows = []
    for fam, g in front.groupby(key):
        r = dict(family=fam)
        for b in BUDGETS:
            ok = g[g.cost <= b]
            r[f"leak, cost<={b}"] = ok.leak.min() if len(ok) else np.nan
            r[f"k, cost<={b}"] = ok.loc[ok.leak.idxmin(), "k"] if len(ok) else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def fig_pareto(data, key, fams, name, title, n=50):
    fig, axes = plt.subplots(1, len(data), figsize=(7.2, 2.5), sharey=True)
    for ax, (tag, df) in zip(np.atleast_1d(axes), data.items()):
        fr = pareto_front(df, key, [f for f, *_ in fams], n)
        for f, lab, col, ls, mk in fams:
            g = fr[fr[key] == f].sort_values("k")
            if len(g):
                ax.plot(g.cost, g.leak, color=col, ls=ls, marker=mk, label=lab)
        none = df[(df[key] == "none") & (df.n == n)].leak.mean() if (df[key] == "none").any() else None
        if none is not None:
            ax.axhline(none, color="#4a4a4a", lw=0.9, ls="-.", label="Unedited")
        ax.axhline(0.5, color="#bdbdbd", lw=0.8)
        ax.set_xlim(-1, 12)
        ax.set_title(LABEL[tag].replace(", ", ",\n", 1))
        ax.set_xlabel("retention cost (points)")
    np.atleast_1d(axes)[0].set_ylabel(f"held-out leakage at n={n}")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, y=1.12, fontsize=8)
    save(fig, name)


# ----------------------------------------------------------------------------- E4
def fig_capture(kgs):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    ax = axes[0]
    allr = []
    for i, (tag, kg) in enumerate(kgs.items()):
        g = kg[kg.method != "none"].groupby(["method", "k", "n"])[["leak", "delta2_ratio"]].mean().reset_index()
        g["setting"] = tag
        allr.append(g)
        r = spearmanr(g.delta2_ratio, g.leak).statistic
        ax.scatter(g.delta2_ratio, g.leak, s=7, color=PAL[i], alpha=0.7, label=f"{LABEL[tag]} (rho {r:.2f})",
                   edgecolor="none")
    allr = pd.concat(allr)
    rho = spearmanr(allr.delta2_ratio, allr.leak).statistic
    ax.set_xscale("log")
    ax.set_xlabel("residual Mahalanobis separation\n(after edit / before, population reference)")
    ax.set_ylabel("held-out leakage")
    ax.set_title(f"Every edit, k and n: mean over reps (Spearman, pooled {rho:.2f})")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax = axes[1]
    tag = SETTINGS[0][0]
    kg = kgs.get(tag)
    if kg is not None:
        for (m, k, lab, col, mk) in (("leace", 1, "LEACE", PAL[0], "o"), ("atomspan", 200, "Atom span (k=200)", PAL[1], "s"),
                                     ("hybrid", 200, "Atom span + LEACE", PAL[2], "D"),
                                     ("encspan", 200, "Encoder span (k=200)", PAL[3], "^"),
                                     ("randspan", 200, "Random subspace (k=200)", GRAY, "x")):
            g = kg[(kg.method == m) & (kg.k == k)].groupby("n")["delta2_ratio"].mean()
            ax.plot(g.index, g.values, color=col, marker=mk, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("labelled examples n")
        ax.set_ylabel("residual Mahalanobis separation")
        ax.set_title(LABEL[tag])
        ax.legend(frameon=False, fontsize=6, loc="lower left")
    save(fig, "fig7_capture")
    return allr, rho


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(ROOT / "results" / "exp25"))
    res = Path(ap.parse_args().res)
    kgs, bss = {}, {}
    for tag, _ in SETTINGS:
        if (res / f"{tag}_kgrid.csv").exists():
            kgs[tag] = with_cost(pd.read_csv(res / f"{tag}_kgrid.csv"), "method")
        if (res / f"{tag}_bases.csv").exists():
            b = pd.read_csv(res / f"{tag}_bases.csv")
            none = kgs[tag][kgs[tag].method == "none"][["rep", "n", "retain", "leak"]] if tag in kgs else None
            if none is not None:
                b = pd.concat([b, none.assign(basis="none", kind="none", k=0)], ignore_index=True)
                bss[tag] = with_cost(b, "basis")

    # E2: k rules
    out = []
    for tag, kg in kgs.items():
        r = k_rules(kg).groupby(["n", "rule"])[["k", "leak", "cost"]].mean().reset_index()
        r.insert(0, "setting", LABEL[tag])
        out.append(r)
    if out:
        md(pd.concat(out), "tab_k_rules")

    # E2: Pareto front of the SAE family and linear erasers
    fams2 = [("atomspan", "Atom span (k)", PAL[1], "-", "s"), ("hybrid", "Atom span + LEACE", PAL[2], "-", "D"),
             ("encspan", "Encoder span (k)", PAL[3], "-", "^"), ("inlp", "INLP (r directions)", PAL[4], "--", "v"),
             ("leace", "LEACE", PAL[0], "", "o"), ("randspan", "Random subspace (k)", GRAY, ":", "x")]
    for n in (50, 250):
        if kgs:
            fig_pareto(kgs, "method", fams2, f"fig5_pareto_n{n}",
                       f"Leakage vs retention cost, edits fitted on n = {n} labels (points: k or r)", n)
    rows = []
    for tag, kg in kgs.items():
        for n in sorted(kg.n.unique()):
            b = best_under_budget(pareto_front(kg, "method", [f for f, *_ in fams2], n), "method")
            b.insert(0, "n", n)
            b.insert(0, "setting", LABEL[tag])
            rows.append(b)
    if rows:
        md(pd.concat(rows), "tab_pareto_methods")

    # E3: other bases
    fams3 = [("sae_dec", "SAE decoder (SAE score)", PAL[1], "-", "s"),
             ("sae_dec_generic", "SAE decoder (generic score)", PAL[1], "--", "s"),
             ("pca", "PCA", PAL[0], "-", "o"), ("ica", "ICA", PAL[2], "-", "D"),
             ("kmeans", "k-means centroids", PAL[4], "-", "v"), ("dictlearn", "Sparse dict. learning", PAL[5], "-", "P"),
             ("sae_enc", "SAE encoder", PAL[3], "-", "^"), ("randframe", "Random frame (ranked)", GRAY, ":", "x")]
    if bss:
        fig_pareto(bss, "basis", fams3, "fig6_bases_n50", "Top-k span of each basis, same ranking, n = 50 labels", 50)
    rows = []
    for tag, b in bss.items():
        for n in sorted(b.n.unique()):
            r = best_under_budget(pareto_front(b, "basis", [f for f, *_ in fams3] + ["sp_axis_enc", "sp_axis_dec"], n),
                                  "basis")
            r.insert(0, "n", n)
            r.insert(0, "setting", LABEL[tag])
            rows.append(r)
        ax = b[b.kind == "axis"].groupby(["basis", "k", "n"])[["leak", "cost"]].mean().reset_index()
        ax.insert(0, "setting", LABEL[tag])
        md(ax, f"tab_sp_axis_{tag}")
    if rows:
        md(pd.concat(rows), "tab_pareto_bases")

    # E4: capture and residual separation
    if kgs:
        allr, rho = fig_capture(kgs)
        rows = []
        for tag, kg in kgs.items():
            g = kg[(kg.k.isin([0, 1, 200])) & kg.method.isin(["none", "leace", "atomspan", "hybrid", "encspan",
                                                                 "randspan"])]
            g = g.groupby(["method", "n"])[["leak", "cap_delta", "cap_fisher", "delta2_ratio", "lda_acc",
                                            "var_removed"]].mean().reset_index()
            g.insert(0, "setting", LABEL[tag])
            rows.append(g)
        t = pd.concat(rows)
        md(t, "tab_capture_k200")
        (TAB / "capture_spearman.txt").write_text(f"Spearman(delta2_ratio, leak) over all edit/k/n means: {rho:.3f}\n")
    print("wrote", FIG, TAB)


if __name__ == "__main__":
    main()
