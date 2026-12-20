#!/usr/bin/env python3
"""exp29: a parameter-free law for label efficiency (no new training; reads exp25/exp26).

Model. Whiten with the within-class covariance, so the class-mean difference is delta with
|delta|^2 = D^2. A balanced fitting set of n gives delta_hat = delta + eps, eps ~ N(0, 4/n I_d).
A rank-one eraser along delta_hat leaves the separation D^2 sin^2(theta), and
    E[sin^2 theta] ~= (4d/n) / (D^2 + 4d/n) = 1 / (1 + n D^2 / (4 d))          (LEACE)
A fixed subspace prior that leaves the fraction r_A of the separation, followed by LEACE in
the remaining d - k dimensions, leaves
    r_H(n) = r_A / (1 + n r_A D^2 / (4 (d - k)))                                (hybrid)
Consequences: (i) the prior alone matches LEACE at n* = 4 d (1/r_A - 1) / D^2;
(ii) r_H(n) < r_LEACE(n) for every n whenever r_A < 1 and k < d.
D^2 comes from the unedited pool (exp26 'none' row, lda_acc = Phi(D/2)); r_A is measured.

    python experiments/exp29_coverage_law.py
Writes results/exp29/coverage_law.csv and figures/fig_coverage_law.pdf.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETS = [("biasbios_pythia-70m-deduped", "Pythia, Bias in Bios", 512),
        ("biasbios_pythia-70m-deduped_saebench", "Pythia, SAEBench SAEs", 512),
        ("synth_pythia-70m-deduped", "Pythia, synthetic", 512),
        ("civil_pythia-70m-deduped", "Pythia, CivilComments", 512),
        ("civil_Qwen2.5-0.5B", "Qwen, CivilComments", 896),
        ("biasbios_Qwen2.5-0.5B", "Qwen, Bias in Bios", 896)]


def load(tag):
    a = ROOT / "results" / "exp25" / f"{tag}_kgrid.csv"
    b = ROOT / "results" / "exp26" / f"{tag}_lowlabel.csv"
    if not (a.exists() and b.exists()):
        return None, None
    A, B = pd.read_csv(a), pd.read_csv(b)
    lda = float(B[B.method == "none"].lda_acc.mean())
    D2 = (2 * norm.ppf(min(lda, 1 - 1e-12))) ** 2
    cols = ["n", "method", "k", "delta2_ratio", "leak"]
    return pd.concat([A[cols], B[B.method.isin(["leace", "atomspan", "hybrid"])][cols]]), D2


def main():
    out = ROOT / "results" / "exp29"
    out.mkdir(parents=True, exist_ok=True)
    rows, avail = [], []
    for tag, label, d in SETS:
        df, D2 = load(tag)
        if df is None:
            continue
        avail.append((tag, label, d, df, D2))
        le = df[df.method == "leace"].groupby("n").delta2_ratio.mean()
        for n, r in le.items():
            rows.append(dict(setting=label, method="leace", k=1, n=n, measured=r, predicted=1 / (1 + n * D2 / (4 * d)), D2=D2))
        for k in sorted(df[df.method == "hybrid"].k.unique()):
            at = df[(df.method == "atomspan") & (df.k == k)].groupby("n").delta2_ratio.mean()
            hy = df[(df.method == "hybrid") & (df.k == k)].groupby("n").delta2_ratio.mean()
            for n in hy.index:
                rA = at.loc[n]
                rows.append(dict(setting=label, method="hybrid", k=k, n=n, measured=hy.loc[n],
                                 predicted=rA / (1 + n * rA * D2 / (4 * (d - k))), D2=D2, r_A=rA))
            if 50 in at.index:
                rA = at.loc[50]
                x, y = np.log(le.index.values), le.values
                emp = float(np.exp(np.interp(-rA, -y, x))) if y.min() < rA else np.nan
                rows.append(dict(setting=label, method="crossover", k=k, n=50, r_A=rA, D2=D2,
                                 predicted=4 * d * (1 / rA - 1) / D2, measured=emp))
    res = pd.DataFrame(rows)
    res.to_csv(out / "coverage_law.csv", index=False)
    cur = res[res.method != "crossover"]
    err = (cur.measured - cur.predicted).abs()
    print(f"curve points {len(cur)}: median |err| {err.median():.3f}, max {err.max():.3f}, "
          f"corr {np.corrcoef(cur.measured, cur.predicted)[0, 1]:.4f}")
    print(res[res.method == "crossover"][["setting", "k", "r_A", "predicted", "measured"]].round(3).to_string(index=False))

    fig, axes = plt.subplots(1, len(avail) + 1, figsize=(3.3 * (len(avail) + 1), 3.0))
    for ax, (tag, label, d, df, D2) in zip(axes, avail):
        ng = np.logspace(np.log10(5), np.log10(25000), 200)
        le = df[df.method == "leace"].groupby("n").delta2_ratio.mean()
        ax.plot(ng, 1 / (1 + ng * D2 / (4 * d)), "k-", lw=1, label="LEACE, law")
        ax.plot(le.index, le.values, "ko", ms=4, label="LEACE, measured")
        for k, c in ((100, "C0"), (200, "C1"), (400, "C2")):
            at = df[(df.method == "atomspan") & (df.k == k)].groupby("n").delta2_ratio.mean()
            hy = df[(df.method == "hybrid") & (df.k == k)].groupby("n").delta2_ratio.mean()
            if hy.empty:
                continue
            rA = float(at.loc[50])
            ax.plot(ng, rA / (1 + ng * rA * D2 / (4 * (d - k))), "-", c=c, lw=1)
            ax.plot(hy.index, hy.values, "s", c=c, ms=4, label=f"hybrid k={k}")
            ax.axhline(rA, c=c, ls=":", lw=0.8)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("labelled examples n"); ax.set_title(label, fontsize=9)
    axes[0].set_ylabel("residual separation (fraction)")
    axes[0].legend(fontsize=6, loc="lower left")
    ax = axes[-1]
    for lab, g in cur.groupby("setting"):
        ax.plot(g.predicted, g.measured, ".", ms=5, label=lab)
    lim = [max(cur[["measured", "predicted"]].min().min(), 1e-3), 1]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("predicted"); ax.set_ylabel("measured"); ax.set_title("all edits", fontsize=9)
    ax.legend(fontsize=6)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "fig_coverage_law.pdf")
    fig.savefig(ROOT / "figures" / "fig_coverage_law.png", dpi=150)
    print("wrote", out / "coverage_law.csv", "and figures/fig_coverage_law.pdf")


if __name__ == "__main__":
    main()
