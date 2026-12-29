"""Figures added in v2: the prior-free bound against measurements, and the in-model cost.

Run from the repo root. Writes figures/v2/fig_bound.pdf and figures/v2/fig_model_cost.pdf.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

os.makedirs("figures/v2", exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8.5, "legend.fontsize": 7, "legend.frameon": False})
C = {"bound": "#444444", "construction": "#2a6fb0", "random": "#9a9a9a", "atom": "#c2410c"}

# ---- bound
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4), sharey=True)
for ax, (tag, title) in zip(axes, [("biasbios_pythia-70m-deduped", "Pythia-70M, Bias in Bios"),
                                   ("synth_pythia-70m-deduped", "Pythia-70M, synthetic")]):
    o = pd.read_csv(f"results/exp33/{tag}_oracle.csv")
    d = int(o.d.iloc[0])
    a = pd.read_csv(f"results/exp32/{tag}_bound.csv")
    for n, alpha in [(50, 1.0), (250, 0.45)]:
        m = o[o.n == n].groupby(["method", "k"]).r.mean()
        r1 = m[("construction", 1)]
        ks = sorted(o.k.unique())
        ax.plot(ks, [r1 * (d - k) / (d - 1) for k in ks], color=C["bound"], ls="--", lw=1, alpha=alpha,
                label="lower bound, no prior" if n == 50 else None)
        ax.plot(ks, [m[("construction", k)] for k in ks], "o", ms=3, color=C["construction"], alpha=alpha,
                label="best prior-free eraser" if n == 50 else None)
        am = a[(a.method == "atomspan") & (a.n == n)].groupby("k").delta2_ratio.mean()
        ax.plot(am.index, am.values, "s-", ms=3, lw=1, color=C["atom"], alpha=alpha,
                label="SAE atom span (prior)" if n == 50 else None)
        ax.annotate(f"n={n}", (ks[1], r1 * (d - ks[1]) / (d - 1)), xytext=(4, 4), textcoords="offset points",
                    fontsize=7, color=C["bound"], alpha=alpha)
    mr = o[o.n == 50].groupby(["method", "k"]).r.mean()["random"]
    ax.plot(mr.index, mr.values, "^", ms=3, color=C["random"], label="random subspace")
    ax.set_title(title)
    ax.set_xlabel("dimensions removed, k")
    ax.set_ylim(0, 1.02)
axes[0].set_ylabel("residual separation R")
axes[0].legend(loc="upper right")
fig.tight_layout()
fig.savefig("figures/v2/fig_bound.pdf")
fig.savefig("figures/v2/fig_bound.png", dpi=200)

# ---- in-model cost
sets = [("biasbios_pythia-70m-deduped", "Pythia, Bias in Bios"), ("civil_pythia-70m-deduped", "Pythia, CivilComments"),
        ("biasbios_Qwen2.5-0.5B", "Qwen, Bias in Bios"), ("civil_Qwen2.5-0.5B", "Qwen, CivilComments")]
fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.2), sharey=True)
lab = {"atomspan": ("SAE atom span", C["atom"], "s"), "pca_top": ("top PCA directions", "#7c3aed", "D"),
       "randspan": ("random subspace", C["random"], "^"), "span_leace": ("LEACE inside atom span", C["construction"], "o")}
for ax, (tag, title) in zip(axes, sets):
    d = pd.read_csv(f"results/exp30/{tag}_model_cost.csv")
    g = d.groupby(["method", "k"]).dCE.mean()
    for meth, (name, col, mk) in lab.items():
        if meth in g.index.get_level_values(0):
            s = g[meth]
            ax.plot(s.index, s.values, marker=mk, ms=3, lw=1, color=col, label=name)
    ax.axhline(g[("leace", 1)], color="black", lw=0.8, ls=":", label="LEACE (rank 1)")
    ax.set_title(title, fontsize=7.5)
    ax.set_xlabel("k")
axes[0].set_ylabel("added next-token loss\n(nats/token)")
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=6.5)
fig.savefig("figures/v2/fig_model_cost.pdf")
fig.savefig("figures/v2/fig_model_cost.png", dpi=200)
print("ok")
