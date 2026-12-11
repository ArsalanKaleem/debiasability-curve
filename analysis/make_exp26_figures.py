#!/usr/bin/env python3
"""Figure and tables for exp26 (few labels, label-free rankings).

    python analysis/make_exp26_figures.py

Writes figures/exp26/fig8_low_label.{pdf,png} and tables/exp26/*.{csv,md}.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "exp26"
FIG = ROOT / "figures" / "exp26"
TAB = ROOT / "tables" / "exp26"
SETTINGS = [
    ("biasbios_pythia-70m-deduped", "Pythia-70M, Bias in Bios (our SAEs)"),
    ("biasbios_pythia-70m-deduped_saebench", "Pythia-70M, Bias in Bios (SAEBench SAEs)"),
    ("synth_pythia-70m-deduped", "Pythia-70M, synthetic (our SAEs)"),
]
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
GRAY = "#8a8a8a"
FREE = [("free_score", "No labels: atoms by mean |projection|", PAL[3], "--"),
        ("free_meanact", "No labels: atoms by mean activation", PAL[4], "--"),
        ("free_varatoms", "No labels: atoms by activation variance", PAL[5], "--"),
        ("free_pcavar", "No labels: top-variance PCA directions, costs 25-34 points", GRAY, ":")]
BUDGETS = (1.0, 2.5)

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "lines.linewidth": 1.5,
    "lines.markersize": 3.5, "pdf.fonttype": 42, "savefig.dpi": 200,
})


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


def load(tag):
    df = pd.read_csv(RES / f"{tag}_lowlabel.csv")
    r0 = df[df.method == "none"][["rep", "retain"]].rename(columns={"retain": "retain0"})
    df = df.merge(r0, on="rep")
    df["cost"] = (df.retain0 - df.retain) * 100
    return df


def best_under(g, b):
    """g: mean rows over k for one method/n. Lowest leakage with mean cost <= b."""
    ok = g[g.cost <= b]
    return (ok.leak.min(), ok.loc[ok.leak.idxmin(), "k"]) if len(ok) else (np.nan, np.nan)


def main():
    data = {t: load(t) for t, _ in SETTINGS if (RES / f"{t}_lowlabel.csv").exists()}
    rows = []
    for tag, df in data.items():
        m = df.groupby(["method", "n", "k"])[["leak", "cost", "delta2_ratio", "var_removed"]].mean().reset_index()
        for (meth, n), g in m.groupby(["method", "n"]):
            if meth == "none":
                continue
            r = dict(setting=dict(SETTINGS)[tag], method=meth, n=n)
            k200 = g[g.k == 200]
            if len(k200):
                r["leak k=200"], r["cost k=200"] = k200.leak.iloc[0], k200.cost.iloc[0]
            if meth == "leace":
                r["leak k=200"], r["cost k=200"] = g.leak.iloc[0], g.cost.iloc[0]
            for b in BUDGETS:
                r[f"best leak, cost<={b}"], r[f"k, cost<={b}"] = best_under(g, b)
            rows.append(r)
    tab = pd.DataFrame(rows)
    md(tab, "tab_low_label")

    fig, axes = plt.subplots(1, len(data), figsize=(7.2, 2.6), sharey=True)
    for ax, (tag, df) in zip(np.atleast_1d(axes), data.items()):
        m = df.groupby(["method", "n", "k"])["leak"].agg(["mean", "std", "count"]).reset_index()
        m["ci"] = 1.96 * m["std"] / np.sqrt(m["count"])
        for meth, k, lab, col, mk in (("leace", 1, "LEACE", PAL[0], "o"), ("atomspan", 200, "Atom span (k=200)", PAL[1], "s"),
                                      ("hybrid", 200, "Atom span + LEACE", PAL[2], "D")):
            g = m[(m.method == meth) & (m.k == k)].sort_values("n")
            ax.errorbar(g.n, g["mean"], yerr=g.ci, color=col, marker=mk, label=lab, elinewidth=0.8)
        for meth, lab, col, ls in FREE:
            g = m[(m.method == meth) & (m.k == 200)]
            if len(g):
                ax.axhline(g["mean"].iloc[0], color=col, ls=ls, lw=1.1, label=lab + " (k=200)")
        ax.axhline(df[df.method == "none"].leak.mean(), color="#4a4a4a", lw=0.9, ls="-.", label="Unedited")
        ax.axhline(0.5, color="#bdbdbd", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks([6, 10, 20, 30, 50], ["6", "10", "20", "30", "50"])
        ax.minorticks_off()
        ax.set_xlabel("labelled examples n")
        ax.set_title(dict(SETTINGS)[tag].replace(", ", ",\n", 1))
    np.atleast_1d(axes)[0].set_ylabel("held-out leakage")
    h, lab = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig8_low_label.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", FIG, TAB)


if __name__ == "__main__":
    main()
