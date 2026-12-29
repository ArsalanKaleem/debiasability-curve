#!/usr/bin/env python3
"""Every number and the figure for the larger-model section of the paper, from results/exp35-37.

  python experiments/exp37_paper_numbers.py [figure.pdf]
Writes results/exp37/paper_numbers.json.
"""
import glob
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def read(pat):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RES / pat)))])


d = read("exp37/*_main.csv")
CELL = ["model", "pair", "attribute"]
out = {}

# law: LEACE cells are pure predictions from n, d, N and D2
g = d[d.method == "leace"].groupby(CELL + ["n"])[["r", "law"]].mean().reset_index()
g["e"] = g.law - g.r
rng = np.random.default_rng(0)
per = [x.e.abs().to_numpy() for _, x in g.groupby(CELL)]
boot = [np.concatenate([per[i] for i in rng.integers(len(per), size=len(per))]).mean() for _ in range(5000)]
out["law"] = dict(points=len(g), settings=len(per), mae=g.e.abs().mean(), max=g.e.abs().max(), bias=g.e.mean(),
                  ci=list(np.quantile(boot, [.025, .975])), corr=g.r.corr(g.law),
                  by_model={m: dict(mae=x.e.abs().mean(), max=x.e.abs().max(), bias=x.e.mean()) for m, x in g.groupby("model")})
out["D2"] = {f"{m}/{a}": [x.D2.min(), x.D2.max()] for (m, a), x in d.groupby(["model", "attribute"])}

# bound: measured rank-one residual times (d - k)/(d - 1)
r1 = d[d.method == "leace"][CELL + ["rep", "n", "r"]].rename(columns={"r": "r1"})
s = d[d.method.isin(["bound_construction", "atomspan", "varmatch", "kmeans"])].merge(r1, on=CELL + ["rep", "n"])
s["bound"] = s.r1 * (s.d - s.k) / (s.d - 1)
c = s[s.method == "bound_construction"].groupby(CELL + ["n", "k"])[["r", "bound"]].mean()
gap = (c.r - c.bound).abs()
out["bound_gap"] = dict(cells=len(gap), max=gap.max(), median=gap.median())
a = s[(s.n == 50) & (s.k == 200)]
out["reps_below_bound"] = {f"{m}/{at}/{me}": [int((x.r < x.bound).sum()), len(x)]
                           for (m, at, me), x in a[a.method != "bound_construction"].groupby(["model", "attribute", "method"])}
w = a.pivot_table(index=CELL + ["rep"], columns="method", values="r").dropna()
out["varmatch_below_atomspan"] = [int((w.varmatch < w.atomspan).sum()), len(w)]
t = d[(d.n.isin([0, 50])) & (d.k.isin([0, 1, 200]))].groupby(["model", "attribute", "method"])[["r", "leak", "retain", "var_removed"]].mean()
t.loc[:, "bound"] = a[a.method == "atomspan"].groupby(["model", "attribute"]).bound.mean().reindex(t.index.droplevel(2)).to_numpy()
out["table"] = {"/".join(k): v for k, v in t.round(4).to_dict("index").items()}
o = d[(d.method == "atomspan") & (d.n == 50)].groupby(["model", "attribute", "k"]).r.mean()
out["atomspan_by_k"] = {f"{m}/{at}/{k}": v for (m, at, k), v in o.items()}

# nonlinear probe, against the linear probe in the same repetitions
m = read("exp37/*_mlp.csv").merge(d[CELL + ["rep", "method", "n", "k", "leak"]], on=CELL + ["rep", "method", "n", "k"])
out["mlp"] = {"/".join(map(str, k)): v for k, v in m.groupby(["model", "attribute", "method", "n"])[["leak", "mlp"]].mean().round(4).to_dict("index").items()}
cost = pd.read_csv(RES / "exp37/gemma2b_professor-physician_cost.csv")
out["gemma_cost"] = {"/".join(map(str, k)): v for k, v in cost.groupby(["method", "n", "k"]).dCE.mean().items()}
out["gemma_base_ce"] = cost.base_ce.mean()

# variance-matched control in the paper's original settings
out["exp35"] = {}
for f in sorted(glob.glob(str(RES / "exp35/*.csv"))):
    x = pd.read_csv(f)
    x = x[(x.n == 50) & (x.k == 200) & x.method.isin(["atomspan", "varmatch"])]
    out["exp35"][Path(f).stem] = x.groupby("method")[["r", "leak", "retain", "var_removed"]].mean().round(4).to_dict("index")
json.dump(out, open(RES / "exp37/paper_numbers.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != "mlp"}, indent=1, default=lambda v: round(float(v), 4)))

if len(sys.argv) > 1:
    INK, SEC, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": SEC, "axes.labelcolor": INK, "xtick.color": SEC, "ytick.color": SEC,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "font.family": "sans-serif"})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.55), constrained_layout=True)
    for (mod, lab), col, mk in zip([("pythia70m", "Pythia-70M"), ("qwen05b", "Qwen2.5-0.5B"), ("gemma2b", "Gemma-2-2B")],
                                   ["#257de0", "#f47230", "#00b894"], "os^"):
        x = g[g.model == mod]
        ax[0].scatter(x.law, x.r, s=20, c=col, marker=mk, edgecolors="white", linewidths=.5, label=lab, zorder=3)
    ax[0].plot([.015, 1], [.015, 1], color=SEC, lw=.8, zorder=1)
    ax[0].set(xscale="log", yscale="log", xlabel="predicted residual", ylabel="measured residual", title="(a) LEACE, 90 predictions")
    ax[0].legend(frameon=False, fontsize=7, loc="upper left", handletextpad=.2, labelcolor=INK)
    for i, at in enumerate(["gender", "profession"], 1):
        x = s[(s.model == "gemma2b") & (s.attribute == at) & (s.n == 50)]
        b = x[x.method == "bound_construction"].groupby("k").bound.mean()
        ax[i].plot(b.index, b, color=INK, lw=1.4, ls="--", label="lower bound")
        for me, lab, col, mk in [("atomspan", "SAE atom span", "#257de0", "o"), ("varmatch", "variance-matched\nrandom", "#f47230", "s")]:
            y = x[x.method == me].groupby("k").r.mean()
            ax[i].plot(y.index, y, color=col, marker=mk, ms=4.5, lw=1.6, markeredgecolor="white", markeredgewidth=.5, label=lab)
        ax[i].set(ylim=(0, 1), xlabel="dimensions removed, k", title=f"({'abc'[i]}) Gemma-2-2B, {at}")
    ax[1].set_ylabel("residual separation, n = 50")
    ax[1].legend(frameon=False, fontsize=7, loc="upper right", labelcolor=INK)
    for q in ax:
        q.grid(color=GRID, lw=.5); q.set_axisbelow(True); q.title.set_fontsize(8.5); q.title.set_color(INK)
    fig.savefig(sys.argv[1])
    fig.savefig(sys.argv[1].replace(".pdf", ".png"), dpi=170)
