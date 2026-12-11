#!/usr/bin/env python3
"""Figures and tables for the dictionary-erasure paper, from results/exp24/*.csv.

    python analysis/make_exp24_figures.py

Writes figures/exp24/*.{pdf,png} and tables/exp24/*.{csv,md}. Reads only the result
CSVs, plus the cached latents in data/exp23 (if present) for the dead-latent audit.

Figures
  fig1_leak_vs_n        held-out leakage vs number of labels, per setting, with controls
  fig2_k_sweep          leakage and retention cost vs number of atoms k, at n = 50
  fig3_ood              OOD profession accuracy, fully biased training set, n = 50
  fig4_dictionaries     atom-span leakage at n = 50 per dictionary (SAE seed level)
Tables
  tab_main              leakage / retention at small, middle and full n
  tab_label_equiv       labels LEACE needs to match atomspan200 / hybrid200 at n = 50
  tab_paired            paired (same rep) differences vs LEACE at n = 50, with 95% CI
  tab_mlp               MLP-probe leakage at the smallest and largest n
  tab_ood               OOD accuracy for every training rho and n
  tab_dictionaries      dictionary audit (dead fraction, width) next to the n = 50 result
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "exp24"
FIG = ROOT / "figures" / "exp24"
TAB = ROOT / "tables" / "exp24"

SETTINGS = [  # (file tag, short label)
    ("biasbios_pythia-70m-deduped", "Pythia-70M, Bias in Bios\n(our SAEs)"),
    ("biasbios_pythia-70m-deduped_saebench", "Pythia-70M, Bias in Bios\n(SAEBench SAEs)"),
    ("biasbios_Qwen2.5-0.5B", "Qwen2.5-0.5B, Bias in Bios\n(our SAEs)"),
    ("synth_pythia-70m-deduped", "Pythia-70M, synthetic\n(our SAEs)"),
]
ONE_LINE = {t: l.replace("\n", " ") for t, l in SETTINGS}

# Fixed categorical order (validated reference palette, light mode). Controls are gray.
C = {"leace": "#257de0", "atomspan": "#f47230", "hybrid": "#00b894", "encspan": "#f2a600",
     "trim": "#ee7fac", "ctrl": "#8a8a8a", "none": "#4a4a4a"}
MAIN = [  # (method, label, color, linestyle, marker)
    ("leace", "LEACE", C["leace"], "-", "o"),
    ("atomspan200", "Atom span (k=200)", C["atomspan"], "-", "s"),
    ("hybrid200", "Atom span + LEACE", C["hybrid"], "-", "D"),
    ("encspan200", "Encoder span (k=200, S&P)", C["encspan"], "-", "^"),
    ("trim50", "Trim top-50 latents", C["trim"], "--", "v"),
    ("randspan200", "Random subspace (k=200)", C["ctrl"], ":", "x"),
    ("randatoms200", "Random atoms (k=200)", C["ctrl"], "--", "+"),
]
KS = [20, 50, 100, 200, 400]

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.6,
    "lines.markersize": 4, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 200,
})


def load(kind):
    out = {}
    for tag, _ in SETTINGS:
        p = RES / f"{tag}_{kind}.csv"
        if p.exists():
            out[tag] = pd.read_csv(p)
    return out


def summ(df, col):
    g = df.groupby(["method", "n"])[col]
    return pd.DataFrame({"mean": g.mean(), "se": g.std(ddof=1) / np.sqrt(g.count()), "count": g.count()})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def md(df, path, floatfmt=".3f"):
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(f"{path}.csv", index=False)
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else format(x, floatfmt)
        return str(x)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(x) for x in row) + " |" for row in df.itertuples(index=False)]
    Path(f"{path}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- figures
def fig1_leak_vs_n(leak):
    fig, axes = plt.subplots(1, len(leak), figsize=(7.2, 2.4), sharey=True)
    for ax, (tag, df) in zip(np.atleast_1d(axes), leak.items()):
        s = summ(df, "leak")
        none = s.loc["none", "mean"].mean()
        ax.axhline(none, color=C["none"], lw=0.9, ls="-.", label="Unedited")
        ax.axhline(0.5, color="#bdbdbd", lw=0.8, ls="-")
        for m, lab, col, ls, mk in MAIN:
            if m not in s.index.get_level_values(0):
                continue
            r = s.loc[m]
            ax.errorbar(r.index, r["mean"], yerr=1.96 * r["se"], color=col, ls=ls, marker=mk, label=lab,
                        capsize=0, elinewidth=0.8)
        ax.set_xscale("log")
        ax.set_title(dict(SETTINGS)[tag])
        ax.set_xlabel("labelled examples n")
    np.atleast_1d(axes)[0].set_ylabel("held-out gender leakage\n(linear probe accuracy)")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.text(0.5, -0.30, "Chance = 0.5 (gray line). Bars: 95% CI over 10 repetitions (3 SAE seeds).",
             ha="center", fontsize=6.5, color="#555555")
    save(fig, "fig1_leak_vs_n")


def fig2_k_sweep(leak, n=50):
    fams = [("atomspan", "Atom span", C["atomspan"], "-", "s"), ("hybrid", "Atom span + LEACE", C["hybrid"], "-", "D"),
            ("encspan", "Encoder span (S&P)", C["encspan"], "-", "^"), ("randatoms", "Random atoms", C["ctrl"], "--", "+"),
            ("randspan", "Random subspace", C["ctrl"], ":", "x")]
    fig, axes = plt.subplots(2, len(leak), figsize=(7.2, 3.8), sharex=True, sharey="row")
    for j, (tag, df) in enumerate(leak.items()):
        d = df[df.n == n]
        base = d[d.method == "none"]
        for row, col in ((0, "leak"), (1, "retain")):
            ax = axes[row, j]
            if row == 0:
                ax.axhline(d[d.method == "leace"]["leak"].mean(), color=C["leace"], lw=1.0, ls="-",
                           label=f"LEACE (n={n})")
                ax.axhline(base["leak"].mean(), color=C["none"], lw=0.9, ls="-.", label="Unedited")
            for f, lab, cc, ls, mk in fams:
                ys, es = [], []
                for k in KS:
                    v = d[d.method == f"{f}{k}"]
                    if row == 0:
                        x = v["leak"].to_numpy()
                    else:  # retention cost: unedited minus edited, paired by rep
                        mm = v.merge(base[["rep", "retain"]], on="rep", suffixes=("", "_0"))
                        x = (mm["retain_0"] - mm["retain"]).to_numpy() * 100
                    ys.append(x.mean() if len(x) else np.nan)
                    es.append(1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan)
                ax.errorbar(KS, ys, yerr=es, color=cc, ls=ls, marker=mk, label=lab, elinewidth=0.8)
            ax.set_xscale("log")
            ax.set_xticks(KS, [str(k) for k in KS])
            ax.minorticks_off()
            if row == 0:
                ax.set_title(dict(SETTINGS)[tag])
            else:
                ax.axhline(0, color="#bdbdbd", lw=0.8)
                ax.set_xlabel("atoms removed k")
    axes[0, 0].set_ylabel(f"leakage at n={n}")
    axes[1, 0].set_ylabel("retention cost\n(profession acc., points)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig2_k_sweep")


def fig3_ood(ood, n=50, train="train_r100"):
    meth = [("none", "Unedited", C["none"]), ("leace", "LEACE", C["leace"]),
            ("atomspan200", "Atom span", C["atomspan"]), ("hybrid200", "Atom span + LEACE", C["hybrid"]),
            ("encspan200", "Encoder span (S&P)", C["encspan"]), ("randspan200", "Random subspace", C["ctrl"])]
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    w = 0.8 / len(meth)
    tags = list(ood)
    for i, (m, lab, col) in enumerate(meth):
        ys, es = [], []
        for tag in tags:
            v = ood[tag]
            v = v[(v.train == train) & (v.n == n) & (v.method == m)]["ood_acc"]
            ys.append(v.mean())
            es.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
        x = np.arange(len(tags)) + (i - (len(meth) - 1) / 2) * w
        ax.bar(x, ys, w * 0.92, yerr=es, color=col, label=lab, error_kw=dict(elinewidth=0.8, ecolor="#333333"))
    ax.set_xticks(np.arange(len(tags)), [dict(SETTINGS)[t] for t in tags])
    ax.set_ylabel("profession accuracy on\nbalanced / counterfactual set")
    ax.set_ylim(0.0, 1.0)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=6, frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.42))
    ax.set_title(f"Classifier trained on a fully gender-confounded set (rho = 1.0); edits fitted on n = {n} labels")
    save(fig, "fig3_ood")


def dict_audit():
    """Dead fraction (never active on the pooled evaluation texts) and width per dictionary."""
    rows = []
    for tag, label in SETTINGS:
        npz = ROOT / "data" / "exp23" / f"{tag}_L3.npz"
        diag = ROOT / "results" / "exp23" / f"{tag}_sae_diag.json"
        dj = json.loads(diag.read_text()) if diag.exists() else {}
        d = np.load(npz) if npz.exists() else None
        for j in range(3):
            r = dict(setting=ONE_LINE[tag], sae_seed=j)
            if d is not None and f"pool_M{j}" in d.files:
                M = d[f"pool_M{j}"]
                r["width"] = int(M.shape[1])
                r["dead_on_eval_pool"] = float((M.max(0) == 0).mean())
            if str(j) in dj:
                r["width"] = r.get("width") or None
                r["dead_token_audit"] = dj[str(j)]["dead_fraction"]
                r["explained_var_token_audit"] = dj[str(j)]["explained_variance"]
            rows.append(r)
    return pd.DataFrame(rows)


def fig4_dictionaries(leak, n=50):
    tags = [t for t, _ in SETTINGS if t.startswith("biasbios") and t in leak]
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for i, tag in enumerate(tags):
        d = leak[tag][leak[tag].n == n]
        for m, col, off, mk in (("leace", C["leace"], -0.18, "o"), ("atomspan200", C["atomspan"], 0.0, "s"),
                                ("hybrid200", C["hybrid"], 0.18, "D")):
            per_seed = d[d.method == m].groupby("sae_seed")["leak"].mean()
            ax.scatter(np.full(len(per_seed), i + off), per_seed.values, color=col, marker=mk, s=16,
                       label=m if i == 0 else None, zorder=3, edgecolor="white", linewidth=0.6)
        ax.scatter([i], [d[d.method == "none"]["leak"].mean()], marker="_", s=200, color=C["none"],
                   label="unedited" if i == 0 else None)
    ax.set_xticks(range(len(tags)), [dict(SETTINGS)[t].replace(", Bias in Bios", "") for t in tags])
    ax.set_ylabel(f"leakage at n={n}\n(one point per SAE seed)")
    names = {"leace": "LEACE", "atomspan200": "Atom span (k=200)", "hybrid200": "Atom span + LEACE",
             "unedited": "Unedited"}
    h, lab = ax.get_legend_handles_labels()
    ax.legend(h, [names[x] for x in lab], frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.grid(axis="x", visible=False)
    save(fig, "fig4_dictionaries")


# ----------------------------------------------------------------------------- tables
def tab_main(leak):
    rows = []
    for tag, df in leak.items():
        ns = sorted(df.n.unique())
        pick = [ns[0], 250 if 250 in ns else ns[len(ns) // 2], ns[-1]]
        g = df.groupby(["method", "n"])[["leak", "retain"]].mean()
        for m, lab, *_ in [("none", "Unedited")] + [(a, b) for a, b, *_ in MAIN] + [("meandiff", "Mean difference"),
                                                                                   ("inlp", "INLP (10 it.)")]:
            r = dict(setting=ONE_LINE[tag], method=lab)
            for n in pick:
                if (m, n) in g.index:
                    r[f"leak n={n}"] = g.loc[(m, n), "leak"]
                    r[f"retain n={n}"] = g.loc[(m, n), "retain"]
            rows.append(r)
    out = pd.DataFrame(rows)
    for tag in leak:
        md(out[out.setting == ONE_LINE[tag]].dropna(axis=1, how="all"), TAB / f"tab_main_{tag}")
    return out


def label_equivalent(curve, target):
    """Smallest n at which LEACE's mean leakage reaches `target` (log-linear interpolation)."""
    ns, ys = np.array(curve.index, float), curve.values
    if ys[0] <= target:
        return f"<= {int(ns[0])}"
    for i in range(1, len(ns)):
        if ys[i] <= target:
            t = (ys[i - 1] - target) / (ys[i - 1] - ys[i])
            return f"{np.exp(np.log(ns[i - 1]) + t * (np.log(ns[i]) - np.log(ns[i - 1]))):.0f}"
    return f"> {int(ns[-1])} (LEACE min {ys.min():.3f})"


def tab_label_equiv(leak, n=50):
    rows = []
    for tag, df in leak.items():
        lc = df[df.method == "leace"].groupby("n")["leak"].mean()
        for m in ("atomspan200", "hybrid200", "atomspan100", "encspan200"):
            t = df[(df.method == m) & (df.n == n)]["leak"].mean()
            rows.append(dict(setting=ONE_LINE[tag], method=m, leak_at_n50=t, leace_at_n50=lc.loc[n],
                             leace_labels_needed=label_equivalent(lc, t)))
    md(pd.DataFrame(rows), TAB / "tab_label_equiv")


def tab_paired(leak, n=50, B=10000):
    rows, rng = [], np.random.default_rng(0)
    for tag, df in leak.items():
        d = df[df.n == n].pivot_table(index="rep", columns="method", values="leak")
        for m in ("atomspan200", "hybrid200", "encspan200", "randspan200", "randatoms200"):
            diff = (d[m] - d["leace"]).to_numpy()
            bs = rng.choice(diff, size=(B, len(diff)), replace=True).mean(1)
            rows.append(dict(setting=ONE_LINE[tag], method=m, mean_minus_leace=diff.mean(),
                             ci_lo=np.quantile(bs, 0.025), ci_hi=np.quantile(bs, 0.975),
                             reps_better=int((diff < 0).sum()), reps=len(diff)))
    md(pd.DataFrame(rows), TAB / "tab_paired_vs_leace_n50")


def tab_mlp(leak):
    rows = []
    for tag, df in leak.items():
        d = df.dropna(subset=["leak_mlp"])
        g = d.groupby(["method", "n"])["leak_mlp"].agg(["mean", "count"]).reset_index()
        g = g[g.method.isin(["none", "leace", "atomspan200", "hybrid200", "encspan200", "trim200"])]
        g.insert(0, "setting", ONE_LINE[tag])
        rows.append(g)
    md(pd.concat(rows), TAB / "tab_mlp")


def tab_ood(ood):
    rows = []
    for tag, df in ood.items():
        g = df[df.method.isin(["none", "leace", "atomspan200", "hybrid200", "encspan200", "randspan200", "trim50"])]
        g = g.groupby(["train", "n", "method"])["ood_acc"].mean().unstack("method").reset_index()
        g.insert(0, "setting", ONE_LINE[tag])
        rows.append(g)
    md(pd.concat(rows), TAB / "tab_ood")


def tab_dictionaries(leak, audit, n=50):
    rows = []
    for tag, df in leak.items():
        if not tag.startswith("biasbios"):
            continue
        d = df[df.n == n]
        for j in sorted(d.sae_seed.unique()):
            v = d[d.sae_seed == j].groupby("method")["leak"].mean()
            a = audit[(audit.setting == ONE_LINE[tag]) & (audit.sae_seed == j)]
            r = dict(setting=ONE_LINE[tag], sae_seed=j, leace=v["leace"], atomspan200=v["atomspan200"],
                     hybrid200=v["hybrid200"], encspan200=v["encspan200"])
            if len(a):
                r.update({k: a.iloc[0][k] for k in a.columns if k not in ("setting", "sae_seed")})
            rows.append(r)
    md(pd.DataFrame(rows), TAB / "tab_dictionaries")


def main():
    leak, ood = load("leak"), load("ood")
    fig1_leak_vs_n(leak)
    fig2_k_sweep(leak)
    fig3_ood(ood)
    fig4_dictionaries(leak)
    tab_main(leak)
    tab_label_equiv(leak)
    tab_paired(leak)
    tab_mlp(leak)
    tab_ood(ood)
    audit = dict_audit()
    md(audit, TAB / "dictionary_audit")
    tab_dictionaries(leak, audit)
    print("wrote", FIG, "and", TAB)


if __name__ == "__main__":
    main()
